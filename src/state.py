"""Per-session state and the write gates.

Design note, because this is the part worth defending:

Duplicate prevention and never-invent-availability are enforced *mechanically*
here and in the idempotency key — not by asking the prompt nicely. The brief
lists "repeated tool calls" as an expected failure mode, which is a way of
saying the model is expected to misbehave, so the guarantees cannot live in
the model's instructions.

What is NOT mechanically enforceable is whether the agent actually spoke a
read-back before writing. No tool signature can prove that a sentence was
uttered — a `caller_confirmed: bool` argument would just be set True every
time. So verbal confirmation is prompt-enforced and *verified in the eval
suite* by asserting a read-back message precedes the write event. That split
is deliberate and is called out in DECISIONS.md rather than papered over.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from domain import speakable_date, speakable_time, spoken_phone


@dataclass
class BookingDraft:
    """Details collected so far for a new reservation."""

    name: str | None = None
    phone_e164: str | None = None
    date: str | None = None
    time: str | None = None
    party_size: int | None = None
    notes: str | None = None

    def missing(self) -> list[str]:
        wanted = {
            "name": self.name, "phone number": self.phone_e164,
            "date": self.date, "time": self.time, "party size": self.party_size,
        }
        return [k for k, v in wanted.items() if v in (None, "")]

    @property
    def complete(self) -> bool:
        return not self.missing()

    def readback(self) -> str:
        """One compact confirmation line, not a five-field recital."""
        return (
            f"{self.name}, party of {self.party_size}, "
            f"{speakable_date(self.date)} at {speakable_time(self.time)}, "
            f"phone {spoken_phone(self.phone_e164)}"
            + (f", note: {self.notes}" if self.notes else "")
        )


@dataclass
class ToolRecord:
    name: str
    args: dict
    ok: bool
    detail: str
    duration_ms: float


@dataclass
class SessionState:
    draft: BookingDraft = field(default_factory=BookingDraft)

    # (date, time, party_size) tuples confirmed available by the API this session.
    verified_slots: set[tuple[str, str, int]] = field(default_factory=set)
    # Alternatives from the most recent availability check, verbatim from the API.
    last_alternatives: list[dict] = field(default_factory=list)

    created: dict | None = None          # reservation we wrote this session
    active_reservation: dict | None = None  # reservation found via search
    cancelled_ids: set[str] = field(default_factory=set)

    tool_history: list[ToolRecord] = field(default_factory=list)
    handoff_reason: str | None = None
    started_at: float = field(default_factory=time.time)

    # ------------------------------------------------------------------- gates

    def mark_verified(self, date: str, time_hhmm: str, party_size: int) -> None:
        self.verified_slots.add((date, time_hhmm, party_size))

    def is_verified(self, date: str, time_hhmm: str, party_size: int) -> bool:
        return (date, time_hhmm, party_size) in self.verified_slots

    @property
    def has_live_booking(self) -> bool:
        """True if we already wrote a reservation that hasn't since been cancelled."""
        if not self.created:
            return False
        return self.created.get("reservation_id") not in self.cancelled_ids

    def record(self, name: str, args: dict, ok: bool, detail: str,
               duration_ms: float) -> None:
        self.tool_history.append(
            ToolRecord(name=name, args=args, ok=ok, detail=detail,
                       duration_ms=round(duration_ms, 1))
        )

    # --------------------------------------------------------------- handoff

    def handoff_payload(self, reason: str, summary: str) -> dict[str, Any]:
        """Structured context carried across the transfer.

        The API's /handoff schema only accepts reason, customer_phone and
        conversation_summary, and Pydantic silently drops anything else — so this
        whole structure is serialised into conversation_summary and also logged
        locally, rather than being sent as extra fields that would vanish.
        """
        return {
            "reason": reason,
            "summary": summary,
            "collected": {
                "name": self.draft.name,
                "phone": self.draft.phone_e164,
                "date": self.draft.date,
                "time": self.draft.time,
                "party_size": self.draft.party_size,
                "notes": self.draft.notes,
            },
            "still_missing": self.draft.missing(),
            "existing_reservation": self.active_reservation,
            "created_reservation": self.created,
            "attempted_tools": [
                {"tool": t.name, "ok": t.ok, "detail": t.detail, "ms": t.duration_ms}
                for t in self.tool_history
            ],
            "session_seconds": round(time.time() - self.started_at, 1),
        }
