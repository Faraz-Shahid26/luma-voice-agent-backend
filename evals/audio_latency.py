"""Tier-2: end-to-end latency over the real audio path, without a microphone.

Synthesises each user utterance with TTS, feeds it into the session as
real-time-paced 20 ms frames, and timestamps the first agent audio frame that
reaches the output sink. Everything in between is the production path: Silero
VAD, Deepgram Nova-3, the semantic turn detector, Gemini, Deepgram Aura-2.

Why this rather than summing metrics: the headline number the brief asks for is
end-of-user-speech to first-agent-audio, and summing `llm_ttft + tts_ttfb`
quietly omits VAD, endpointing, STT finalisation and output-pipeline overhead.
This measures the wall-clock gap directly:

    t0  wall clock of the LAST frame of user speech pushed into the session
        (the true acoustic end of the utterance)
    t1  wall clock of the FIRST agent audio frame arriving at the sink

The framework's own per-stage metrics are captured alongside, so the total can
be attributed rather than just reported.

    uv run python evals/audio_latency.py console

Run via the `console` subcommand rather than as a plain script: the semantic
turn detector resolves its inference executor from the job context, so it only
works inside a real worker job. Running it this way also guarantees we measure
the *shipped* configuration — the session is built by agent.build_session(),
not a copy that could drift.

STATUS: indicative, not the headline number.

Synthetic input turns out not to exercise turn-taking representatively. Feeding
TTS speech followed by digital silence produces endpointing measurements that
are erratic and occasionally exceed the configured `max_delay` of 3.0 s, which
a real utterance cannot do. The likely cause is that Aura-2 output carries its
own leading/trailing silence and has none of the breath, room tone or level
variation that Silero VAD and the turn detector are tuned against.

The LLM and TTS stage figures this produces are trustworthy — they come from the
framework's own metrics and match the text tier. The endpointing and therefore
the end-to-end totals are not. The reported end-to-end number in
EVALUATION_RESULTS.md comes from a `python src/agent.py console` session with a
real microphone instead.

Kept in the repo because it is a genuine harness that drives the full pipeline
without a microphone, and because knowing *why* it under-delivers is worth more
than deleting it.
"""

from __future__ import annotations


import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

import os  # noqa: E402

os.environ.setdefault("LUMA_NOW", "2026-08-13T15:00:00-07:00")

from livekit import rtc  # noqa: E402
from livekit.agents import JobContext, WorkerOptions, cli  # noqa: E402
from livekit.agents.voice import io as agent_io  # noqa: E402
from livekit.plugins import deepgram  # noqa: E402

from agent import Userdata, build_session, prewarm  # noqa: E402
from booking_agent import LumaAgent  # noqa: E402
from reservations import ReservationClient  # noqa: E402
from state import SessionState  # noqa: E402

SAMPLE_RATE = 16000
FRAME_MS = 20
SAMPLES_PER_FRAME = SAMPLE_RATE * FRAME_MS // 1000

# A different voice from the agent's, so the STT isn't fed audio identical to
# what the agent produces.
USER_VOICE = "aura-2-orion-en"

SCRIPT = [
    "Hi, I'd like to book a table for four on Friday at six PM.",
    "Jordan Lee. My number is three one zero, five five five, zero one nine nine.",
    "No notes, thank you.",
    "Yes, please confirm that.",
]


def _silence(seconds: float) -> list[rtc.AudioFrame]:
    n = int(SAMPLE_RATE * seconds) // SAMPLES_PER_FRAME
    blank = b"\x00\x00" * SAMPLES_PER_FRAME
    return [
        rtc.AudioFrame(data=blank, sample_rate=SAMPLE_RATE, num_channels=1,
                       samples_per_channel=SAMPLES_PER_FRAME)
        for _ in range(n)
    ]


async def _synthesize(text: str) -> list[rtc.AudioFrame]:
    """Render an utterance to 20 ms, 16 kHz mono frames."""
    tts = deepgram.TTS(model=USER_VOICE, sample_rate=SAMPLE_RATE)
    frames: list[rtc.AudioFrame] = []
    stream = tts.synthesize(text)
    async for chunk in stream:
        frames.append(chunk.frame)
    await stream.aclose()

    combined = rtc.combine_audio_frames(frames)
    raw = bytes(combined.data)
    stride = SAMPLES_PER_FRAME * 2
    out = []
    for off in range(0, len(raw) - stride + 1, stride):
        out.append(rtc.AudioFrame(
            data=raw[off:off + stride], sample_rate=SAMPLE_RATE,
            num_channels=1, samples_per_channel=SAMPLES_PER_FRAME))
    return out


class ScriptedAudioInput(agent_io.AudioInput):
    """Pushes queued frames at real-time pace, recording when speech ends."""

    def __init__(self) -> None:
        super().__init__(label="scripted")
        # (frame, is_final_speech_frame)
        self._queue: asyncio.Queue[tuple[rtc.AudioFrame, bool]] = asyncio.Queue()
        self.last_speech_at: float | None = None
        self._next_due: float | None = None

    async def push_utterance(self, frames: list[rtc.AudioFrame]) -> None:
        for idx, f in enumerate(frames):
            await self._queue.put((f, idx == len(frames) - 1))

    async def push_silence(self, seconds: float) -> None:
        for f in _silence(seconds):
            await self._queue.put((f, False))

    async def __anext__(self) -> rtc.AudioFrame:
        frame, is_last_speech = await self._queue.get()

        # Deadline-based pacing. asyncio.sleep() overshoots by a millisecond or
        # two, which compounds over hundreds of frames and would push the
        # apparent end of speech later than it really is — inflating both the
        # measured endpointing and the end-to-end figure.
        now = time.perf_counter()
        if self._next_due is None:
            self._next_due = now
        delay = self._next_due - now
        if delay > 0:
            await asyncio.sleep(delay)
        self._next_due += FRAME_MS / 1000

        # t0 is taken here, on the consumer side, at the moment the final frame
        # of speech actually enters the pipeline.
        if is_last_speech:
            self.last_speech_at = time.perf_counter()
        return frame

    def __aiter__(self):
        return self


class CapturingAudioOutput(agent_io.AudioOutput):
    """Timestamps the first agent audio frame of each response."""

    def __init__(self) -> None:
        super().__init__(
            label="capture",
            capabilities=agent_io.AudioOutputCapabilities(pause=False),
            sample_rate=None,
        )
        self.first_frame_at: float | None = None
        self.last_frame_at: float = 0.0
        self._audio_seconds = 0.0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        now = time.perf_counter()
        if self.first_frame_at is None:
            self.first_frame_at = now
        self.last_frame_at = now
        self._audio_seconds += frame.samples_per_channel / frame.sample_rate

    async def wait_until_quiet(self, quiet_for: float = 1.5,
                               timeout: float = 30.0) -> None:
        """Block until no agent audio has arrived for `quiet_for` seconds.

        Without this the next turn starts while the previous response is still
        being emitted, and the first frame captured belongs to the old turn —
        which produces a negative measurement.
        """
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if time.perf_counter() - self.last_frame_at > quiet_for:
                return
            await asyncio.sleep(0.05)

    def flush(self) -> None:
        super().flush()
        self.on_playback_finished(playback_position=self._audio_seconds,
                                  interrupted=False)
        self._audio_seconds = 0.0

    def clear_buffer(self) -> None:
        self._audio_seconds = 0.0

    def reset(self) -> None:
        self.first_frame_at = None


async def run(ctx, turns: list[str]) -> list[dict]:
    results: list[dict] = []

    if True:
        api = ReservationClient()
        await api.reset()
        state = SessionState()

        # Reuse the production session builder so this measures the shipped
        # configuration rather than a copy that could drift out of sync.
        session = build_session(ctx.proc.userdata["vad"],
                                Userdata(state=state, client=api))

        audio_in = ScriptedAudioInput()
        audio_out = CapturingAudioOutput()
        session.input.audio = audio_in
        session.output.audio = audio_out

        # Per-turn stage metrics, so the total can be attributed.
        stages: dict[str, float] = {}

        @session.on("conversation_item_added")
        def _on_item(ev):  # noqa: ANN001
            m = getattr(ev.item, "metrics", None) or {}
            for k in ("end_of_turn_delay", "transcription_delay",
                      "llm_node_ttft", "tts_node_ttfb"):
                if m.get(k) is not None:
                    stages[k] = float(m[k]) * 1000

        await session.start(agent=LumaAgent())
        # Re-assert our streams: session.start() attaches its own room/console IO.
        session.input.audio = audio_in
        session.output.audio = audio_out
        await asyncio.sleep(1.0)  # let the pipeline settle

        for i, text in enumerate(turns, 1):
            # Synthesise first so TTS time isn't counted, then wait for the
            # agent to fall silent before the clock starts.
            frames = await _synthesize(text)
            await audio_out.wait_until_quiet()
            stages.clear()
            audio_out.reset()
            audio_in.last_speech_at = None
            await audio_in.push_utterance(frames)
            await audio_in.push_silence(6.0)

            # t0 is stamped by the input when it consumes the final speech
            # frame, so just wait for both ends of the measurement to land.
            deadline = time.perf_counter() + 30
            while time.perf_counter() < deadline:
                if audio_in.last_speech_at and audio_out.first_frame_at:
                    break
                await asyncio.sleep(0.02)

            if audio_out.first_frame_at is None:
                print(f"  turn {i}: NO AGENT AUDIO (timeout)")
                continue

            e2e = (audio_out.first_frame_at - audio_in.last_speech_at) * 1000

            # Assistant-side metrics (llm_node_ttft, tts_node_ttfb) are attached
            # when the assistant message is committed, which happens after the
            # agent stops speaking — so read them only once the turn is over.
            await audio_out.wait_until_quiet()
            await asyncio.sleep(0.5)

            row = {
                "turn": i,
                "user_text": text,
                "e2e_from_speech_end_ms": round(e2e, 1),
                "endpointing_ms": round(stages.get("end_of_turn_delay", 0), 1) or None,
                "transcription_ms": round(stages.get("transcription_delay", 0), 1) or None,
                "llm_ttft_ms": round(stages.get("llm_node_ttft", 0), 1) or None,
                "tts_ttfb_ms": round(stages.get("tts_node_ttfb", 0), 1) or None,
            }
            results.append(row)
            print(f"  turn {i}: e2e={row['e2e_from_speech_end_ms']}ms "
                  f"(endpointing={row['endpointing_ms']} "
                  f"llm={row['llm_ttft_ms']} tts={row['tts_ttfb_ms']})")

        await session.aclose()
        await api.aclose()

    return results


def _report(rows: list[dict]) -> None:
    if not rows:
        print("\nNO MEASUREMENTS CAPTURED")
        return

    vals = [r["e2e_from_speech_end_ms"] for r in rows]
    out = ROOT / "docs" / "audio_latency.json"
    out.write_text(json.dumps(rows, indent=2))

    print(f"\n=== end-of-speech -> first agent audio ===")
    print(f"n={len(vals)}  p50={statistics.median(vals):.0f}ms  "
          f"mean={statistics.fmean(vals):.0f}ms  "
          f"min={min(vals):.0f}ms  max={max(vals):.0f}ms")
    print(f"wrote {out.relative_to(ROOT)}")


async def entrypoint(ctx: JobContext) -> None:
    n = int(os.getenv("LUMA_LATENCY_TURNS", str(len(SCRIPT))))
    print(f"\nAudio-tier latency: {n} turns through the full pipeline\n")
    rows = await run(ctx, SCRIPT[:n])
    _report(rows)
    # The measurement is the whole job; don't linger waiting for a caller.
    os._exit(0 if rows else 1)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
