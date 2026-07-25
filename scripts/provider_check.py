"""Verify provider credentials and the audio legs before running the agent.

Synthesises a line with each Aura-2 voice, feeds the audio back through Nova-3,
and prints time-to-first-byte for each. Catches the usual setup failures — bad
key, wrong voice id, blocked region — in seconds rather than mid-demo.

    uv run python scripts/provider_check.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from livekit import rtc  # noqa: E402
from livekit.agents.utils import http_context  # noqa: E402
from livekit.plugins import deepgram  # noqa: E402

from booking_agent import BOOKING_VOICE  # noqa: E402
from handoff import HUMAN_VOICE  # noqa: E402

LINE = "Thanks for calling Luma Bistro. I have a table for four at seven thirty."


async def synth(voice: str) -> tuple[rtc.AudioFrame, float, float]:
    tts = deepgram.TTS(model=voice, mip_opt_out=True)
    started = time.perf_counter()
    ttfb = None
    frames: list[rtc.AudioFrame] = []

    stream = tts.synthesize(LINE)
    async for chunk in stream:
        if ttfb is None:
            ttfb = (time.perf_counter() - started) * 1000
        frames.append(chunk.frame)
    await stream.aclose()

    combined = rtc.combine_audio_frames(frames)
    duration = combined.samples_per_channel / combined.sample_rate
    return combined, ttfb or -1.0, duration


async def transcribe(frame: rtc.AudioFrame) -> str:
    stt = deepgram.STT(model="nova-3", language="en-US")
    ev = await stt.recognize(buffer=frame)
    return ev.alternatives[0].text if ev.alternatives else ""


async def main() -> int:
    ok = True
    # The plugins resolve their aiohttp session from the job context. Outside the
    # worker (scripts, tests) that context has to be opened explicitly, otherwise
    # the plugin reports a bare "Connection error" that looks like a network fault.
    async with http_context.open():
        for label, voice in (("booking", BOOKING_VOICE), ("handoff", HUMAN_VOICE)):
            try:
                frame, ttfb, dur = await synth(voice)
                print(f"TTS  {label:8s} {voice:24s} ttfb={ttfb:6.0f}ms  audio={dur:.2f}s")
                text = await transcribe(frame)
                print(f"STT  round-trip -> {text!r}")
                if "luma" not in text.lower():
                    print("     WARNING: transcript does not contain 'Luma'")
            except Exception as exc:  # noqa: BLE001
                ok = False
                print(f"FAIL {label} ({voice}): {type(exc).__name__}: {exc}")

    print("\nOK" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
