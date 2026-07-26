"""Aggregate per-turn logs into docs/results.csv.

    uv run python scripts/measure.py [logs/turns-*.jsonl]

Percentiles are reported SPLIT BY tool-call vs non-tool-call turns. Blending them
hides the only interesting result: a turn that has to call the reservation API is
structurally slower than one that does not, and averaging the two produces a
number that describes neither.

Both definitions of t-zero are carried through:

  response_from_vad_ms     from the last speech frame — what the caller experiences
  response_from_commit_ms  from the turn-detector's commit — excludes our endpointing

Reporting only the second would flatter the figure by hiding a cost we chose.
"""

from __future__ import annotations

import csv
import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STAGES = [
    ("endpointing_ms", "endpointing (VAD end -> turn commit)"),
    ("transcription_ms", "STT finalisation"),
    ("llm_ttft_ms", "LLM first token"),
    ("tts_ttfb_ms", "TTS first byte"),
    ("response_from_commit_ms", "TOTAL from turn commit"),
    ("response_from_vad_ms", "TOTAL from end of speech"),
]


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 1)
    ordered = sorted(values)
    # Nearest-rank; with the small samples a demo produces this is more honest
    # than interpolating between two points that were never measured.
    idx = min(len(ordered) - 1, max(0, round(p / 100 * len(ordered) + 0.5) - 1))
    return round(ordered[idx], 1)


def load(patterns: list[str]) -> list[dict]:
    """Read turn records from .jsonl files or from a captured log dump.

    Accepts both, so the same tool works on local console runs and on output
    saved from `lk agent logs` against the deployed worker:

        lk agent logs > /tmp/deployed.log
        python scripts/measure.py /tmp/deployed.log
    """
    rows: list[dict] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path, errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    if "TURNLOG " in line:  # structured line from stdout
                        line = line.split("TURNLOG ", 1)[1]
                    if not line.startswith("{"):
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return rows


def summarise(rows: list[dict], label: str) -> list[dict]:
    out = []
    for key, human in STAGES:
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            continue
        out.append({
            "group": label,
            "stage": human,
            "field": key,
            "n": len(vals),
            "p50_ms": pct(vals, 50),
            "p95_ms": pct(vals, 95),
            "mean_ms": round(statistics.fmean(vals), 1),
            "max_ms": round(max(vals), 1),
        })
    return out


def main(argv: list[str]) -> int:
    patterns = argv[1:] or [str(ROOT / "logs" / "turns-*.jsonl")]
    rows = load(patterns)
    if not rows:
        print(f"no turn logs matched {patterns}\n"
              f"Run a conversation first:  uv run python src/agent.py console")
        return 1

    # Separate the tiers. Text-tier turns (from `pytest evals/`) have an LLM leg
    # but no audio, so blending them into the audio numbers inflates the LLM
    # sample and makes the totals describe neither tier.
    audio = [r for r in rows if r.get("tts_ttfb_ms") is not None]
    text = [r for r in rows if r.get("tts_ttfb_ms") is None]

    if not audio:
        print("no audio-tier turns found; run `python src/agent.py console` first")

    summary = (
        summarise(audio, "audio: all turns")
        + summarise([r for r in audio if not r.get("has_tool_call")], "audio: no tool call")
        + summarise([r for r in audio if r.get("has_tool_call")], "audio: with tool call")
        + summarise(text, "text tier (LLM only)")
    )

    # A handful of turns stall for many seconds on a provider socket. They are
    # real, but at these sample sizes one stall becomes the p95, so the spread
    # is reported explicitly rather than buried in a percentile.
    stalls = [r for r in audio
              if (r.get("response_from_vad_ms") or 0) > 3000
              or (r.get("tts_ttfb_ms") or 0) > 3000
              or (r.get("transcription_ms") or 0) > 3000]
    clean = [r for r in audio if r not in stalls]
    if stalls and clean:
        summary += summarise(clean, "audio: excluding provider stalls")

    out = ROOT / "docs" / "results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["group", "stage", "field", "n", "p50_ms", "p95_ms",
                            "mean_ms", "max_ms"])
        writer.writeheader()
        writer.writerows(summary)

    width = max(len(s["stage"]) for s in summary) + 2
    current = None
    print(f"\n{len(audio)} audio turns, {len(text)} text-only turns\n")
    for s in summary:
        if s["group"] != current:
            current = s["group"]
            print(f"-- {current} " + "-" * max(4, width + 30 - len(current)))
            print(f"   {'stage':<{width}}{'n':>4}{'p50':>9}{'p95':>9}{'max':>9}")
        print(f"   {s['stage']:<{width}}{s['n']:>4}{s['p50_ms']:>9}"
              f"{s['p95_ms']:>9}{s['max_ms']:>9}")

    if stalls:
        print(f"\n{len(stalls)} provider stall(s) >3s — excluded from the "
              f"'excluding provider stalls' group:")
        for r in stalls:
            cause = ("STT" if (r.get("transcription_ms") or 0) > 3000
                     else "TTS" if (r.get("tts_ttfb_ms") or 0) > 3000 else "other")
            print(f"   turn {r['turn']:>2}  {cause} stall  "
                  f"stt={r.get('transcription_ms')} tts={r.get('tts_ttfb_ms')}  "
                  f"{(r.get('user_transcript') or '')[:40]!r}")

    if len(audio) < 20:
        print(f"\nNOTE: n={len(audio)} audio turns. p95 is effectively the "
              f"single worst turn at this sample size — read p50 and max.")

    reused = [r for r in rows if r.get("tts_connection_reused") is not None]
    if reused:
        n = sum(1 for r in reused if r["tts_connection_reused"])
        print(f"\nTTS websocket reused on {n}/{len(reused)} turns "
              f"(evidence that provider connections persist across turns)")

    interrupted = sum(1 for r in rows if r.get("interrupted"))
    if interrupted:
        print(f"{interrupted} turn(s) were interrupted mid-speech (barge-in)")

    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
