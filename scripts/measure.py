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
    rows: list[dict] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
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

    tool_rows = [r for r in rows if r.get("has_tool_call")]
    plain_rows = [r for r in rows if not r.get("has_tool_call")]

    summary = (
        summarise(rows, "all turns")
        + summarise(plain_rows, "no tool call")
        + summarise(tool_rows, "with tool call")
    )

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
    print(f"\n{len(rows)} turns  ({len(tool_rows)} with a tool call, "
          f"{len(plain_rows)} without)\n")
    for s in summary:
        if s["group"] != current:
            current = s["group"]
            print(f"-- {current} " + "-" * (width + 26 - len(current)))
            print(f"   {'stage':<{width}}{'n':>4}{'p50':>9}{'p95':>9}")
        print(f"   {s['stage']:<{width}}{s['n']:>4}{s['p50_ms']:>9}{s['p95_ms']:>9}")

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
