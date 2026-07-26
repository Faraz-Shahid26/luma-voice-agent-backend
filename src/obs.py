"""Per-turn structured logging and latency attribution.

Latency is taken from `ChatMessage.metrics`, which the framework populates per
turn. (`metrics_collected` is deprecated for this purpose in 1.5.x; it is still
used here for connection-reuse and token counts, which are not on ChatMessage.)

The reported figure is end-of-user-speech to first agent audio, decomposed. Two
defensible definitions of t-zero exist and both are recorded, because quoting
only the second flatters the number by hiding our own endpointing cost:

  t0_vad     last speech frame from VAD — the true acoustic end of the utterance
  t0_commit  the turn detector's decision to end the turn

  response_from_commit = llm_node_ttft + tts_node_ttfb
  response_from_vad    = end_of_turn_delay + response_from_commit

Measurement boundary, stated honestly: these are server-side numbers. The
framework's own `playback_latency` is self-reported when the frame is pushed to
the track and explicitly "doesn't account for network delivery to the client",
so true mouth-to-ear adds one-way network plus the browser jitter buffer,
roughly 40-80 ms. ITU-T G.114 puts the comfortable one-way budget at 150 ms.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

log = logging.getLogger("luma.turns")


def _ms(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value) * 1000, 1)
    except (TypeError, ValueError):
        return None


class TurnLogger:
    """Emits one JSON line per completed agent turn."""

    def __init__(self, session, state, run_id: str | None = None,
                 log_dir: str = "logs") -> None:
        self.session = session
        self.state = state
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.turn_index = 0

        self._pending_user: dict[str, Any] = {}
        self._tools_seen = 0
        # Supplementary, from the plugin-level metrics events.
        self._conn: dict[str, Any] = {}
        self._tokens: dict[str, Any] = {}

        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(log_dir) / f"turns-{self.run_id}.jsonl"

    # ------------------------------------------------------------------ wiring

    def attach(self) -> None:
        self.session.on("conversation_item_added", self._on_item)
        self.session.on("metrics_collected", self._on_metrics)

    def _on_metrics(self, ev) -> None:
        m = ev.metrics
        kind = type(m).__name__
        # connection_reused is the direct evidence that provider websockets are
        # persistent across turns rather than being re-established each turn.
        if kind == "STTMetrics":
            self._conn["stt_connection_reused"] = getattr(m, "connection_reused", None)
        elif kind == "TTSMetrics":
            self._conn["tts_connection_reused"] = getattr(m, "connection_reused", None)
        elif kind == "LLMMetrics":
            self._tokens = {
                "prompt_tokens": getattr(m, "prompt_tokens", None),
                "cached_tokens": getattr(m, "prompt_cached_tokens", None),
                "completion_tokens": getattr(m, "completion_tokens", None),
            }

    def _on_item(self, ev) -> None:
        item = ev.item
        role = getattr(item, "role", None)
        metrics = getattr(item, "metrics", None) or {}

        if role == "user":
            self._pending_user = {
                "transcript": item.text_content or "",
                "endpointing_ms": _ms(metrics.get("end_of_turn_delay")),
                "transcription_ms": _ms(metrics.get("transcription_delay")),
                "on_turn_cb_ms": _ms(metrics.get("on_user_turn_completed_delay")),
            }
            return

        if role != "assistant":
            return

        self._emit(item, metrics)

    # ------------------------------------------------------------------- emit

    def _emit(self, item, metrics: dict) -> None:
        self.turn_index += 1

        tool_records = self.state.tool_history[self._tools_seen:]
        self._tools_seen = len(self.state.tool_history)

        endpointing = self._pending_user.get("endpointing_ms")
        llm_ttft = _ms(metrics.get("llm_node_ttft"))
        tts_ttfb = _ms(metrics.get("tts_node_ttfb"))

        from_commit = None
        if llm_ttft is not None and tts_ttfb is not None:
            from_commit = round(llm_ttft + tts_ttfb, 1)

        from_vad = None
        if from_commit is not None and endpointing is not None:
            from_vad = round(from_commit + endpointing, 1)

        record = {
            "run_id": self.run_id,
            "turn": self.turn_index,
            "ts": round(time.time(), 3),

            "user_transcript": self._pending_user.get("transcript", ""),
            "agent_text": item.text_content or "",
            "interrupted": bool(getattr(item, "interrupted", False)),

            "has_tool_call": bool(tool_records),
            "tool_count": len(tool_records),
            "tools": [t.name for t in tool_records],
            "tool_ms": round(sum(t.duration_ms for t in tool_records), 1),
            "tool_ok": all(t.ok for t in tool_records) if tool_records else None,

            # Latency decomposition.
            "endpointing_ms": endpointing,
            "transcription_ms": self._pending_user.get("transcription_ms"),
            "llm_ttft_ms": llm_ttft,
            "tts_ttfb_ms": tts_ttfb,
            "playback_latency_ms": _ms(metrics.get("playback_latency")),
            "response_from_commit_ms": from_commit,
            "response_from_vad_ms": from_vad,

            **self._conn,
            **self._tokens,
        }

        blob = json.dumps(record)

        # Structured line to stdout. This is the one that matters in a
        # container: a JSONL file inside the image is unreachable once
        # deployed, and this is what `lk agent logs` (or any log shipper)
        # picks up. scripts/measure.py can parse it back out of a log dump.
        log.info("TURNLOG %s", blob)

        # Local file as well, for the console/dev loop.
        try:
            with self.path.open("a") as fh:
                fh.write(blob + "\n")
        except OSError as exc:  # read-only filesystem in some deployments
            log.debug("turn log file unavailable (%s); stdout only", exc)

        log.info(
            "turn=%d tool=%s e2e_from_vad=%sms (endpointing=%s llm_ttft=%s tts_ttfb=%s)",
            record["turn"], record["tools"] or "-", from_vad,
            endpointing, llm_ttft, tts_ttfb,
        )

        self._pending_user = {}
        self._conn = {}
        self._tokens = {}


def configure_logging() -> None:
    level = os.getenv("LUMA_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s %(name)-14s %(message)s",
        datefmt="%H:%M:%S",
    )
    # The framework is chatty at DEBUG; keep our own lines readable.
    logging.getLogger("livekit").setLevel(logging.WARNING)
    logging.getLogger("aiohttp").setLevel(logging.WARNING)
