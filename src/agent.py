"""Worker entrypoint for the Luma Bistro voice agent.

Run locally against your own microphone (no room, no browser):
    uv run python src/agent.py console

Run as a worker joining LiveKit rooms:
    uv run python src/agent.py dev

Portability note: LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET are the only
Cloud-specific configuration in this process. Pointing them at a self-hosted
livekit-server runs this same container unchanged. Nothing here depends on a
Cloud-only feature — in particular Krisp/BVC noise cancellation is deliberately
not enabled, because it would hard-fail against a self-hosted server.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Allow `python src/agent.py` and `python -m src.agent` to resolve siblings.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from livekit.agents import (  # noqa: E402
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    WorkerOptions,
    cli,
)
from livekit.plugins import deepgram, google, silero  # noqa: E402
from livekit.plugins.turn_detector.english import EnglishModel  # noqa: E402

import embedded_api  # noqa: E402
from booking_agent import BOOKING_VOICE, LumaAgent  # noqa: E402
from obs import TurnLogger, configure_logging  # noqa: E402
from reservations import ReservationClient  # noqa: E402
from state import SessionState  # noqa: E402

log = logging.getLogger("luma")

# Pinned to an explicit version rather than a `-latest` alias so the submission
# is reproducible. Chosen by measurement: of the flash-lite class this had the
# lowest round-trip and emitted correct tool arguments first time.
LLM_MODEL = os.getenv("LUMA_LLM_MODEL", "gemini-3.1-flash-lite")

# Domain vocabulary for Nova-3 keyterm prompting. "Luma" and "Bistro" are the
# tokens observed to fail: a round-trip through Aura-2 came back as "Wuma
# Bistro" and "Luma Vistro". Honest caveat — in that small sample keyterms did
# not measurably fix it, so this is cheap insurance rather than a proven win.
# Deepgram's smart_format is deliberately left off: it rendered the spoken code
# "LUMA 4821" as "Luma4800And21", which is worse than the unformatted text.
# Spoken codes are repaired in domain.normalize_confirmation_code instead.
KEYTERMS = ["Luma", "Luma Bistro", "Bistro", "reservation", "confirmation code"]

GREETING = "Thanks for calling Luma Bistro. How can I help you?"


@dataclass
class Userdata:
    """Per-session context reachable from any tool via RunContext.userdata."""

    state: SessionState
    client: ReservationClient


def prewarm(proc: JobProcess) -> None:
    """Load models once per worker process, not once per call.

    Without this, the first caller of each process pays VAD and turn-detector
    load time inside their first turn.
    """
    proc.userdata["vad"] = silero.VAD.load()
    log.info("prewarm: silero VAD loaded")


def build_session(vad, userdata: Userdata) -> AgentSession:
    return AgentSession(
        userdata=userdata,
        vad=vad,
        stt=deepgram.STT(model="nova-3", language="en-US", keyterm=KEYTERMS),
        llm=google.LLM(model=LLM_MODEL, temperature=0.3),
        # Session default voice; HumanAgent overrides it so the transfer is audible.
        tts=deepgram.TTS(model=BOOKING_VOICE, mip_opt_out=True),
        turn_handling={
            # Semantic end-of-turn detection rather than raw silence. Keeps
            # endpointing under our control and measurable, which delegating EOT
            # to the STT vendor would not.
            "turn_detection": EnglishModel(),
            # Default is 0.5s. Reservation callers are purposeful rather than
            # chatty, so a shorter floor is safe and is the single largest
            # latency lever available. max_delay is the backstop for trailing off.
            "endpointing": {"min_delay": 0.25, "max_delay": 3.0},
            "interruption": {"enabled": True, "min_duration": 0.4},
        },
    )


async def entrypoint(ctx: JobContext) -> None:
    configure_logging()

    client = ReservationClient()
    state = SessionState()
    userdata = Userdata(state=state, client=client)

    session = build_session(ctx.proc.userdata["vad"], userdata)

    turns = TurnLogger(session, state, run_id=ctx.room.name[-8:] if ctx.room else None)
    turns.attach()
    log.info("turn log -> %s", turns.path)

    async def _cleanup() -> None:
        await client.aclose()

    ctx.add_shutdown_callback(_cleanup)

    await ctx.connect()
    await session.start(agent=LumaAgent(), room=ctx.room)

    # Fixed greeting rather than a generated one: one less LLM round trip before
    # the caller hears anything, and it makes the demo's opening deterministic.
    session.say(GREETING)


if __name__ == "__main__":
    configure_logging()
    # Deployed demo only (LUMA_EMBED_API=1): co-locate the mock reservation
    # fixture so the worker has something to call. No-op locally.
    embedded_api.start_if_enabled()

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        )
    )
