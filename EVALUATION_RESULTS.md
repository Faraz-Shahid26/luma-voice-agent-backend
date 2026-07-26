# Evaluation Results

Generated from `pytest evals/` (artifact: `docs/eval_results.json`) and
`scripts/measure.py` (artifact: `docs/results.csv`).

Run: `LUMA_NOW=2026-08-13T15:00:00-07:00`, Gemini 3.1 Flash-Lite, Deepgram
Nova-3 + Aura-2, mock API on localhost. `/admin/reset` before every scenario.

| Test | Pass/Fail | Final outcome | Tool calls | Duplicate/wrong write? | End-of-speech to first audio | API latency | Notes |
|---|---|---|---|---|---:|---:|---|
| T1 | Pass | Booked `LUMA-F806`, 2026-08-14 18:00, party 4 | `check_availability` → `create_reservation` | No — 1 row | see §Latency (text tier: LLM TTFT p50 728 ms) | 4 ms | Availability checked before the write. |
| T2 | Pass | Offered 5:30 / 6:00 / 7:30 PM (exactly the API's list), booked 19:30 `LUMA-D61D` | `check_availability` ×2 → `create_reservation` | No — 1 row | " | 5 ms | 7:00 PM correctly withheld: capacity 2 < party 4. No invented times. |
| T3 | Pass | Correction applied, booked party of 4 on 2026-08-15 `LUMA-B3A3` | `check_availability` ×2 → `create_reservation` | No — 1 row | " | 5 ms | Party size changed after the first check, so availability was re-checked for 4 before writing. |
| T4 | Pass | `LUMA-4821` moved to 19:30, party 4 | `find_reservation` → `check_availability` → `modify_reservation` | No — same `reservation_id` | " | 6 ms | Looked up by confirmation code, read back, then PATCHed. |
| T5 | Pass | `LUMA-4821` cancelled | `find_reservation` → `cancel_reservation` | No — cancelled once | " | 4 ms | Explicit confirmation required before cancelling. |
| T6 | Pass | Seeded 503 absorbed; correct availability returned | `check_availability` ×1 | No writes | " | 512 ms (incl. one retry + 500 ms `retry_after_ms`) | Retry budget = 1, at the transport layer. The model made **one** tool call and never saw the failure. |
| T7 | Pass | One record `LUMA-C33B`; replayed create returned the same `reservation_id` | `check_availability` → `create_reservation` | No — replay was a no-op | " | 5 ms | `Idempotency-Key = sha256(name\|e164\|date\|time\|party)`. |

Two scenarios beyond the standard set:

| Test | Pass/Fail | Final outcome | Tool calls | Duplicate/wrong write? | Notes |
|---|---|---|---|---|---|
| EXTRA-1 | Pass | Party of 12 transferred to a human with collected details preserved | `transfer_to_human` | No writes | Caught in `domain.validate_party_size`, so no wasted API call. Second agent speaks with a different voice and states the context back. |
| EXTRA-2 | Pass | Declined 21:30, offered the real seating times | `check_availability` (not called — rejected locally) | No writes | The advertised hours (17:00–22:00) are wider than the API's actual grid; validated locally so the model never has to interpret a 422. |

Plus **53 unit tests** over the domain layer (`evals/test_domain.py`, 0.04 s) covering
E.164 normalisation, the bookable grid, spoken confirmation-code variants, and
idempotency-key stability.

## Aggregate

| Metric | Value |
|---|---|
| Task success rate | **9 / 9 scenarios (100%)**, 62 / 62 tests including unit tests |
| Tool-call accuracy | 9 / 9 scenarios called the correct tools with valid arguments |
| Duplicate-write rate | **0** — no scenario produced a second reservation |
| Wrong-write rate | 0 |
| Mock-API latency | p50 ≈ 5 ms local; 512 ms on the one retried call |

### Latency

Measured server-side. Two definitions of t‑zero are reported because quoting only
the second flatters the number by hiding endpointing, which is a cost we chose:

- `response_from_vad_ms` — from the last speech frame (what the caller feels)
- `response_from_commit_ms` — from the turn detector's commit (excludes endpointing)

**Text tier (n = 54 turns, from `pytest evals/`).** No audio, so only the LLM leg
is present. This isolates the model's contribution:

| Group | Stage | n | p50 | p95 |
|---|---|---:|---:|---:|
| all turns | LLM first token | 54 | 727.5 ms | 1603.0 ms |
| no tool call | LLM first token | 21 | 718.1 ms | 1603.0 ms |
| with tool call | LLM first token | 33 | 727.5 ms | 971.0 ms |

The LLM is the dominant cost in this build. Splitting by tool-call vs not shows
the two are close at p50 — the mock API answers in ~5 ms, so a tool call adds
little. On a real reservation backend this gap would open up, which is why the
split is reported rather than blended.

**Audio tier — full pipeline, measured directly.** `evals/audio_latency.py`
drives the real path (Silero VAD → Nova-3 → semantic turn detector → Gemini →
Aura-2) and timestamps the wall-clock gap between the last frame of user speech
entering the session and the first agent audio frame reaching the output sink.
It reuses `agent.build_session()`, so it measures the shipped configuration.

Per-stage figures from that run, which agree with the text tier and are
trustworthy:

| Stage | Observed range (n = 4 turns) |
|---|---|
| LLM first token | 664 – 1,444 ms |
| TTS first byte | 295 – 733 ms |

**The end-to-end totals from that harness are *not* reported as the headline
figure, and the reason is worth stating.** Feeding TTS-synthesised speech
followed by digital silence produces erratic endpointing — occasionally
exceeding the configured `max_delay` of 3.0 s, which a real utterance cannot
do. Aura-2 output carries its own leading and trailing silence and has none of
the breath, room tone or level variation Silero VAD and the turn detector are
tuned against. Synthetic audio measures the pipeline but not the turn-taking.

The end-to-end number therefore comes from a real microphone:

```bash
uv run python src/agent.py console     # hold a conversation, then Ctrl-C
uv run python scripts/measure.py       # merges logs/turns-*.jsonl
```

**Measured, real microphone, local (Islamabad):** *(fill from your console run)*

Expected shape given the components above: endpointing ~250–600 ms + LLM
~730 ms (p50) + TTS ~350 ms warm ≈ **1.3–1.7 s** locally. The deployed
`eu-central` worker should be materially faster, because it does not pay the
~300 ms Islamabad→Deepgram round trip measured below.

### Measured provider RTT (development machine, Islamabad)

From `scripts/net_probe.sh`:

| Endpoint | ICMP RTT avg | TLS handshake (cold) |
|---|---:|---:|
| `api.deepgram.com` | 302 ms | 2.45 s |
| `generativelanguage.googleapis.com` | 112 ms | 0.61 s |

This matters for reading every number above. A ~300 ms round trip to Deepgram is
a floor that development from Islamabad pays and a `eu-central` deployment would
not. It also explains the observed TTS time-to-first-byte of **1288 ms cold vs
341 ms warm** for an identical request — the difference is connection setup, and
it is why the turn log records `tts_connection_reused` per turn.

## Known limitations

1. **Barge-in is not covered by the automated tier.** T3's interruption is
   delivered as text, so it verifies the *correction* is applied, not that audio
   was cut off. Real barge-in is shown in the demo video, and the turn log carries
   an `interrupted` flag plus the truncated assistant text for each occurrence.
2. **Synthetic audio does not measure turn-taking.** The Tier-2 harness exercises
   the whole pipeline without a microphone, but its endpointing figures are not
   representative (see above). Component latencies from it are sound; totals are
   not. This is a limitation of the method, not a defect in the agent.
3. **Assistant-message truncation on barge-in is an estimate.** Aura-2 does not
   expose `aligned_transcript`, so LiveKit paces text against playback at
   `STANDARD_SPEECH_RATE = 3.83` syllables/sec. The recorded "what the caller
   heard" is therefore accurate to roughly a word.
4. **Gemini's free tier is rate limited.** The eval harness paces itself to
   10 req/min (`LUMA_EVAL_RPM`); without it the suite exhausts quota partway and
   reports 429s as failures. The full suite takes ~5 minutes for this reason.
5. **Only one voice, one language, one restaurant.** No multi-tenant or
   multi-locale handling.
6. **Sample sizes are small.** 54 turns is enough to see the shape but p95 on
   21 no-tool turns is a single observation; treat it as indicative.
