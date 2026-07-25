"""Simulated warm transfer to a human host.

Uses the 1.x multi-agent primitive: a tool returns an Agent instance, and the
framework swaps the active agent while the session, room and audio I/O stay up.
Passing chat_ctx forward is what makes it a *warm* transfer — the second agent
can see the whole conversation, so the caller does not repeat themselves.

The second agent deliberately uses a different Aura-2 voice. Proving context
preservation audibly is worth far more in a demo than proving it in a log line.
"""

from __future__ import annotations

import json
import logging

from livekit.agents import Agent
from livekit.plugins import deepgram

from prompts import handoff_instructions

log = logging.getLogger("luma.handoff")

# Distinct from the booking agent's voice so the transfer is audible.
HUMAN_VOICE = "aura-2-thalia-en"


def summarize_for_human(payload: dict) -> str:
    """Flatten the structured payload into something the second agent can read."""
    c = payload.get("collected", {})
    lines = [f"Reason for transfer: {payload.get('reason')}"]

    known = [f"{k}: {v}" for k, v in c.items() if v not in (None, "")]
    if known:
        lines.append("Caller details already collected — " + "; ".join(known))

    if payload.get("still_missing"):
        lines.append("Still missing: " + ", ".join(payload["still_missing"]))

    if payload.get("existing_reservation"):
        r = payload["existing_reservation"]
        lines.append(
            f"Existing booking {r.get('confirmation_code')} on {r.get('date')} "
            f"at {r.get('time')} for {r.get('party_size')}."
        )
    if payload.get("created_reservation"):
        r = payload["created_reservation"]
        lines.append(f"Already created booking {r.get('confirmation_code')}.")

    failed = [t for t in payload.get("attempted_tools", []) if not t["ok"]]
    if failed:
        lines.append("Failed attempts: " + "; ".join(
            f"{t['tool']} ({t['detail']})" for t in failed
        ))

    if payload.get("summary"):
        lines.append(f"What happened: {payload['summary']}")

    return "\n".join(lines)


class HumanAgent(Agent):
    """'Sarah' — the senior host the call is transferred to."""

    def __init__(self, payload: dict, chat_ctx=None) -> None:
        self.payload = payload
        summary = summarize_for_human(payload)

        log.info("handoff_payload %s", json.dumps(payload, default=str))

        super().__init__(
            instructions=handoff_instructions(summary),
            # Carrying chat_ctx forward is what makes this warm rather than a
            # cold restart. The caller does not repeat themselves.
            chat_ctx=chat_ctx,
            tts=deepgram.TTS(model=HUMAN_VOICE, mip_opt_out=True),
        )

    async def on_enter(self) -> None:
        """Speak first on arrival, demonstrating we already hold the context."""
        self.session.generate_reply(
            instructions=(
                "Greet the caller as Sarah, state their name and the specific booking "
                "details you already have, and say you'll take it from here. "
                "One or two sentences. Do not ask them to repeat anything."
            )
        )
