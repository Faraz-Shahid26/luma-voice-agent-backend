"""The Luma Bistro booking agent and its tools.

Tools are thin. All correctness lives below them (domain.py, reservations.py,
state.py) so that the guarantees hold regardless of how the model behaves.

Two conventions used throughout:

* ToolError is raised for anything the *caller* can fix by saying something
  different. It is returned to the model as a message rather than crashing the
  turn, so the agent re-asks naturally.
* Times are returned to the model already formatted for speech, so that offering
  an alternative is a matter of reading a string the API produced rather than
  reformatting one — which is where invented availability creeps in.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from livekit.agents import Agent, RunContext, ToolError, function_tool
from livekit.plugins import deepgram

from domain import (
    PartyTooLargeError,
    ValidationError,
    normalize_phone,
    resolve_relative_date,
    speakable_date,
    speakable_time,
    validate_party_size,
    validate_slot,
)
from errors import ApiFailure
from handoff import HumanAgent
from prompts import booking_instructions
from state import SessionState

log = logging.getLogger("luma.agent")

BOOKING_VOICE = "aura-2-andromeda-en"

# Only speak a holding phrase if a tool is actually slow. Against the local mock
# API nothing reaches this, which is the point: an unconditional filler becomes a
# verbal tic within three turns. It fires under real latency or fault injection.
FILLER_THRESHOLD_S = 0.4


async def _with_filler(ctx: RunContext, coro, filler: str):
    """Await a tool call, speaking a holding phrase only if it runs long."""
    task = asyncio.ensure_future(coro)
    done, _ = await asyncio.wait({task}, timeout=FILLER_THRESHOLD_S)
    if not done:
        ctx.session.say(filler, add_to_chat_ctx=False)
    return await task


def _speakable_alternatives(alts: list[dict]) -> list[str]:
    """Format the API's alternatives for speech, preserving them exactly."""
    return [speakable_time(a["time"]) for a in alts if a.get("time")]


def _describe(res: dict) -> str:
    return (
        f"{res.get('name')}, party of {res.get('party_size')}, "
        f"{speakable_date(res['date'])} at {speakable_time(res['time'])}, "
        f"confirmation {res.get('confirmation_code')}"
    )


class LumaAgent(Agent):
    def __init__(self) -> None:
        # No tts= here: this agent uses the session default voice. HumanAgent
        # overrides it, which is what makes the transfer audible. It also means
        # the text-only eval harness needs no TTS at all.
        super().__init__(instructions=booking_instructions())

    # ---------------------------------------------------------------- helpers

    def _state(self, ctx: RunContext) -> SessionState:
        return ctx.userdata.state

    def _client(self, ctx: RunContext):
        return ctx.userdata.client

    async def _run_tool(self, ctx: RunContext, name: str, args: dict, coro,
                        filler: str | None = None) -> Any:
        """Execute a tool call, timing it and recording it for the handoff payload."""
        st = self._state(ctx)
        started = time.perf_counter()
        try:
            result = (
                await _with_filler(ctx, coro, filler) if filler else await coro
            )
            st.record(name, args, True, "ok", (time.perf_counter() - started) * 1000)
            return result
        except ApiFailure as exc:
            st.record(name, args, False, f"{exc.code}", (time.perf_counter() - started) * 1000)
            raise
        except Exception as exc:  # noqa: BLE001 - recorded then re-raised
            st.record(name, args, False, type(exc).__name__,
                      (time.perf_counter() - started) * 1000)
            raise

    # ------------------------------------------------------------------ tools

    @function_tool()
    async def check_availability(
        self, ctx: RunContext, date: str, time: str, party_size: int
    ) -> dict:
        """Check whether a table is free at a specific date and time.

        Must be called before creating a reservation.

        Args:
            date: Date in YYYY-MM-DD format.
            time: 24-hour time in HH:MM format, e.g. "19:30".
            party_size: Number of people.
        """
        st = self._state(ctx)
        date = resolve_relative_date(date) or date

        try:
            validate_party_size(party_size)
            validate_slot(date, time)
        except PartyTooLargeError:
            return {
                "available": False,
                "requires_handoff": True,
                "reason": f"party of {party_size} is above the maximum of 8",
            }
        except ValidationError as exc:
            raise ToolError(str(exc)) from exc

        try:
            body = await self._run_tool(
                ctx, "check_availability",
                {"date": date, "time": time, "party_size": party_size},
                self._client(ctx).check_availability(date, time, party_size),
                filler="Let me check that for you.",
            )
        except ApiFailure as exc:
            # The retry budget is already spent inside the client. Report the
            # failure honestly rather than letting the model guess an answer.
            raise ToolError(
                "The booking system is not responding right now. Tell the caller "
                "you're having trouble reaching the system, and offer to transfer "
                "them to a colleague."
            ) from exc

        available = bool(body.get("available"))
        alts = body.get("alternatives", []) or []
        st.last_alternatives = alts

        if available:
            st.mark_verified(date, time, party_size)
            # Keep the draft in step so the read-back matches what was checked.
            st.draft.date, st.draft.time = date, time
            st.draft.party_size = party_size

        return {
            "available": available,
            "requested": f"{speakable_date(date)} at {speakable_time(time)} "
                         f"for {party_size}",
            # Read these back verbatim. Do not offer any time not in this list.
            "alternative_times": _speakable_alternatives(alts),
        }

    @function_tool()
    async def find_reservation(
        self, ctx: RunContext,
        phone: str | None = None,
        confirmation_code: str | None = None,
    ) -> dict:
        """Look up an existing reservation by phone number or confirmation code.

        Args:
            phone: The caller's phone number, any format.
            confirmation_code: A code like "LUMA-4821".
        """
        if not phone and not confirmation_code:
            raise ToolError("Ask the caller for their phone number or confirmation code.")

        st = self._state(ctx)
        try:
            results = await self._run_tool(
                ctx, "find_reservation",
                {"phone": phone, "confirmation_code": confirmation_code},
                self._client(ctx).search(phone=phone, confirmation_code=confirmation_code),
                filler="One moment while I pull that up.",
            )
        except ValidationError as exc:
            raise ToolError(str(exc)) from exc
        except ApiFailure as exc:
            raise ToolError(
                "I couldn't reach the booking system. Offer to transfer the caller."
            ) from exc

        if not results:
            return {"found": False,
                    "hint": "No live booking under those details. Offer to check the "
                            "other identifier, or to book a new table."}

        res = results[0]
        st.active_reservation = res
        if not st.draft.name:
            st.draft.name = res.get("name")
            st.draft.phone_e164 = res.get("phone")

        return {"found": True, "reservation": _describe(res),
                "current_party_size": res.get("party_size")}

    @function_tool()
    async def create_reservation(
        self, ctx: RunContext, name: str, phone: str, date: str, time: str,
        party_size: int, notes: str | None = None,
    ) -> dict:
        """Create the reservation. Only call after check_availability succeeded
        and the caller has verbally confirmed the details.

        Args:
            name: Caller's full name.
            phone: Caller's phone number, any format.
            date: Date in YYYY-MM-DD format.
            time: 24-hour time in HH:MM format.
            party_size: Number of people.
            notes: Optional seating note.
        """
        st = self._state(ctx)
        date = resolve_relative_date(date) or date

        try:
            validate_party_size(party_size)
            validate_slot(date, time)
            phone_e164 = normalize_phone(phone)
        except PartyTooLargeError:
            return {"created": False, "requires_handoff": True,
                    "reason": f"party of {party_size} is above the maximum of 8"}
        except ValidationError as exc:
            raise ToolError(str(exc)) from exc

        # Gate 1: never write a slot the API has not confirmed free this session.
        if not st.is_verified(date, time, party_size):
            raise ToolError(
                "Call check_availability for this exact date, time and party size first."
            )

        # Gate 2: one live booking per call. Blocks a repeated tool call from
        # producing a second record even before the idempotency key is consulted.
        if st.has_live_booking:
            existing = st.created
            return {"created": True, "duplicate_suppressed": True,
                    "reservation": _describe(existing),
                    "hint": "This booking already exists. Confirm it rather than "
                            "creating another."}

        st.draft.name, st.draft.phone_e164 = name, phone_e164
        st.draft.date, st.draft.time = date, time
        st.draft.party_size, st.draft.notes = party_size, notes

        try:
            res = await self._run_tool(
                ctx, "create_reservation",
                {"name": name, "phone": phone_e164, "date": date,
                 "time": time, "party_size": party_size},
                self._client(ctx).create(
                    name=name, phone_e164=phone_e164, date=date, time_hhmm=time,
                    party_size=party_size, notes=notes),
                filler="Booking that in for you now.",
            )
        except ApiFailure as exc:
            if exc.code == "SLOT_UNAVAILABLE":
                st.last_alternatives = exc.alternatives
                return {"created": False, "reason": "that time was just taken",
                        "alternative_times": _speakable_alternatives(exc.alternatives)}
            raise ToolError(
                "The booking didn't go through and I couldn't confirm it. Tell the "
                "caller it failed, and offer to transfer them."
            ) from exc

        st.created = res
        return {"created": True, "confirmation_code": res.get("confirmation_code"),
                "reservation": _describe(res)}

    @function_tool()
    async def modify_reservation(
        self, ctx: RunContext, date: str | None = None, time: str | None = None,
        party_size: int | None = None, notes: str | None = None,
    ) -> dict:
        """Change the reservation already found via find_reservation. Only call
        after the caller has confirmed the change.

        Args:
            date: New date in YYYY-MM-DD format, if changing.
            time: New 24-hour time in HH:MM format, if changing.
            party_size: New party size, if changing.
            notes: New seating note, if changing.
        """
        st = self._state(ctx)
        target = st.active_reservation or st.created
        if not target:
            raise ToolError("Use find_reservation first to locate the booking.")

        new_date = resolve_relative_date(date) or date or target["date"]
        new_time = time or target["time"]
        new_party = party_size or target["party_size"]

        try:
            validate_party_size(new_party)
            validate_slot(new_date, new_time)
        except PartyTooLargeError:
            return {"modified": False, "requires_handoff": True,
                    "reason": f"party of {new_party} is above the maximum of 8"}
        except ValidationError as exc:
            raise ToolError(str(exc)) from exc

        try:
            res = await self._run_tool(
                ctx, "modify_reservation",
                {"id": target["reservation_id"], "date": new_date,
                 "time": new_time, "party_size": new_party},
                self._client(ctx).modify(
                    target["reservation_id"], date=new_date, time=new_time,
                    party_size=new_party, notes=notes),
                filler="Updating that now.",
            )
        except ApiFailure as exc:
            if exc.code == "SLOT_UNAVAILABLE":
                st.last_alternatives = exc.alternatives
                return {"modified": False, "reason": "that time isn't free",
                        "alternative_times": _speakable_alternatives(exc.alternatives)}
            if exc.code == "ALREADY_CANCELLED":
                return {"modified": False,
                        "reason": "that booking was already cancelled"}
            raise ToolError(
                "I couldn't apply the change. Offer to transfer the caller."
            ) from exc

        st.active_reservation = res
        return {"modified": True, "reservation": _describe(res)}

    @function_tool()
    async def cancel_reservation(self, ctx: RunContext) -> dict:
        """Cancel the reservation already found via find_reservation. Only call
        after the caller has explicitly confirmed they want it cancelled."""
        st = self._state(ctx)
        target = st.active_reservation or st.created
        if not target:
            raise ToolError("Use find_reservation first to locate the booking.")

        try:
            res = await self._run_tool(
                ctx, "cancel_reservation", {"id": target["reservation_id"]},
                self._client(ctx).cancel(target["reservation_id"]),
                filler="Cancelling that now.",
            )
        except ApiFailure as exc:
            raise ToolError(
                "I couldn't cancel it. Offer to transfer the caller."
            ) from exc

        st.cancelled_ids.add(target["reservation_id"])
        st.active_reservation = None
        return {"cancelled": True,
                "confirmation_code": res.get("confirmation_code")}

    @function_tool()
    async def transfer_to_human(self, ctx: RunContext, reason: str,
                                summary: str) -> tuple[Agent, str]:
        """Transfer the call to a human host, preserving everything collected.

        Use for parties above 8, or when a tool has failed and you cannot finish.

        Args:
            reason: Short reason for the transfer.
            summary: One or two sentences on what the caller wanted and what happened.
        """
        st = self._state(ctx)
        st.handoff_reason = reason
        payload = st.handoff_payload(reason, summary)

        # Best-effort: the handoff must happen even if logging it upstream fails.
        try:
            await self._run_tool(
                ctx, "transfer_to_human", {"reason": reason},
                self._client(ctx).handoff(
                    reason=reason,
                    customer_phone=st.draft.phone_e164,
                    # The API's schema only has three string fields and silently
                    # drops extras, so the structure goes inside the summary.
                    conversation_summary=json.dumps(payload, default=str),
                ),
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("handoff endpoint failed, transferring anyway: %s", exc)

        return (
            HumanAgent(payload=payload, chat_ctx=self.chat_ctx),
            "Transferring you to a colleague now — one moment.",
        )
