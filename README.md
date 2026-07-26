# Luma Bistro — real-time voice agent

A voice agent that takes, changes and cancels restaurant reservations over a
browser WebRTC call, built against the supplied mock reservation API.

Three workflows: check availability and book; find and modify or cancel; and
handle interruptions, corrections, API failures, bad tool arguments, repeated
tool calls, silence and human handoff.

### Live demo

**https://luma-voice-agent.vercel.app/?code=hy1v80lz2iwn14tcbbi5**

Click, allow the microphone, and talk. Worker runs on LiveKit Cloud in
`eu-central`; frontend on Vercel.

Measured on that deployment: **1455 ms p50** from end of user speech to first
agent audio (max 1706 ms, n=10). Breakdown in
[`EVALUATION_RESULTS.md`](EVALUATION_RESULTS.md).

The `?code=` is required — the token route refuses to mint room-join tokens
without it (see [`DECISIONS.md`](DECISIONS.md#11)). Rotate it any time by
changing `ROOM_ACCESS_CODE` in Vercel. First connect after an idle period takes
3–5s while the free-tier worker cold-starts.

- **Decisions and trade-offs:** [`DECISIONS.md`](DECISIONS.md) — also answers the
  twelve questions in `docs/ARCHITECTURE_QUESTIONS.md` in order.
- **Test results:** [`EVALUATION_RESULTS.md`](EVALUATION_RESULTS.md)

## Architecture

```
browser ──getUserMedia──► AEC / NS / AGC ──Opus 20ms──► SRTP ──► LiveKit SFU
                                                                      │ (forwards, no transcode)
                                                                      ▼
                                                          agent worker (room participant)
                                                                      │
                        Opus decode → PCM → resample ──┬──► Silero VAD ──┐
                                                       └──► Deepgram Nova-3 (WS)
                                                                         ▼
                                                        semantic turn detector (EnglishModel)
                                                                         │ commit
                                                                         ▼
                                              Gemini 3.1 Flash-Lite (stream + tool calls)
                                                                         │
                                                     clause-boundary chunking
                                                                         ▼
                                              Deepgram Aura-2 (WS) → PCM → Opus
                                                                         │
                                        published track ──► SFU ──► jitter buffer ──► playout
```

A **cascade** (STT → LLM → TTS), not a speech-to-speech model. The brief scores
"streaming STT and TTS" as its own capability, and the cascade is what gives
per-stage latency attribution and a text transcript to assert against.
Reasoning in [`DECISIONS.md`](DECISIONS.md).

| Layer | Choice |
|---|---|
| Orchestration | LiveKit Agents 1.5.17 (Python 3.11) |
| Transport | LiveKit Cloud WebRTC (`eu-central`) |
| STT | Deepgram Nova-3, streaming, keyterm prompting |
| LLM | Gemini 3.1 Flash-Lite |
| TTS | Deepgram Aura-2 (`andromeda` host, `thalia` for the human handoff) |
| VAD / turn-taking | Silero VAD + LiveKit semantic turn detector |

### Code map

| File | Responsibility |
|---|---|
| `src/agent.py` | Worker entrypoint, session wiring, prewarm |
| `src/booking_agent.py` | The agent and its six tools |
| `src/domain.py` | Pure logic: E.164, slot grid, spoken codes, idempotency key |
| `src/reservations.py` | API client: retry policy, error mapping |
| `src/state.py` | Session state and the write gates |
| `src/handoff.py` | Warm transfer to a second agent with a different voice |
| `src/faults.py` | Env-var fault injection |
| `src/obs.py` | Per-turn structured logging and latency attribution |

**Correctness lives below the model, not in the prompt.** The brief lists
"repeated tool calls" as an expected failure mode, which is a way of saying the
model is expected to misbehave — so the guarantees cannot be instructions.

## Setup

Requires Python 3.11+ and Docker (or just Python, to run the mock API directly).

```bash
git clone <repo> && cd luma-voice-agent
cp .env.example .env          # fill in DEEPGRAM_API_KEY, GOOGLE_API_KEY, LIVEKIT_*
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 && uv pip install -e ".[dev]"
uv run python src/agent.py download-files    # VAD + turn-detector weights
```

Start the mock reservation API (port 8000):

```bash
docker compose -f mock_api/docker-compose.yml up --build
# or: uv run python -m uvicorn app:app --port 8000 --app-dir mock_api
```

Verify credentials and both audio legs before anything else:

```bash
uv run python scripts/provider_check.py
```

### Talk to it

**Terminal (fastest loop — local mic and speakers, no browser, no room):**

```bash
uv run python src/agent.py console
```

> Use headphones. `console` mode has no acoustic echo cancellation — AEC lives in
> the browser. On speakers the agent will hear itself and barge in on its own
> voice. That is the correct behaviour of the stack, not a bug; see
> [`DECISIONS.md`](DECISIONS.md).

**Browser:**

```bash
uv run python src/agent.py dev        # worker joins rooms
```

Then connect any LiveKit client to the same project — e.g.
[`agent-starter-react`](https://github.com/livekit-examples/agent-starter-react)
with `LIVEKIT_URL`/`LIVEKIT_API_KEY`/`LIVEKIT_API_SECRET` from your `.env`.

## Tests

```bash
uv run pytest evals/                    # 62 tests
uv run pytest evals/test_domain.py      # 53 unit tests, no LLM, 0.04s
uv run python scripts/measure.py        # -> docs/results.csv
```

`evals/test_scenarios.py` drives the real LLM and real tools through the seven
scenarios in `mock_api/standard_test_cases.json`, using LiveKit's own
`session.run()` / `RunResult` harness. Assertions are on tool arguments **and**
final API state, not on what the agent said. `/admin/reset` runs before each.

The suite paces itself to 10 req/min (`LUMA_EVAL_RPM`) because Gemini's free tier
is rate limited; without pacing it reports 429s as failures. Expect ~5 minutes.

### Fault injection

The package's built-in failure is narrow — only `/availability`, only
`2026-08-16`, only the first call after a reset. To exercise the other modes
deterministically:

```bash
LUMA_FAULT=http500  LUMA_FAULT_TARGET=create   uv run python src/agent.py console
LUMA_FAULT=latency  LUMA_FAULT_LATENCY_MS=1500 uv run python src/agent.py console
LUMA_FAULT=timeout  LUMA_FAULT_COUNT=5         uv run python src/agent.py console
```

Faults fire `LUMA_FAULT_COUNT` times then stop, mirroring the built-in
fire-once-then-succeed shape. Set the count above the retry budget (1) to
exercise the exhausted-retries handoff path.

## Known limitations

1. **Barge-in is not in the automated tests.** T3 delivers the interruption as
   text, so it verifies the correction is applied, not that audio was cut. Real
   barge-in is in the demo video; the turn log carries an `interrupted` flag.
2. **Truncation on barge-in is an estimate.** Aura-2 does not expose
   `aligned_transcript`, so LiveKit paces text against playback at 3.83
   syllables/sec. "What the caller heard" is accurate to about a word.
3. **Same-date alternatives only.** The API's `alternatives` never span dates, so
   a fully-booked day cannot suggest the next one.
4. **Pinned clock.** The seed data covers one weekend in August 2026, so
   `LUMA_NOW` fixes the reference date. With a real wall clock, "Friday" resolves
   outside the seeded window and every booking 422s.
5. **In-memory API.** Restarting the mock API resets all state; it is
   single-worker by construction.
6. **English only, one voice, one restaurant.** No multi-tenant or locale handling.
7. **Free-tier deployment limits.** 1,000 agent-session minutes/month and 5
   concurrent sessions; the worker cold-starts in 3–5s after idling. Fine for a
   demo, not a capacity plan.
8. **The reservation API is co-hosted with the worker** in the deployed demo
   (`LUMA_EMBED_API=1`). It is a test fixture, not part of the architecture —
   `LUMA_API_BASE` repoints it at a real backend with no code change.

## Scaling

The worker is stateless per call; session state lives in `SessionState` for the
duration of a room. Scaling is therefore horizontal — more worker processes, each
handling N concurrent sessions bounded by CPU (VAD and the turn detector run
locally per session).

- **10 concurrent:** one container. Comfortable.
- **100:** several containers behind LiveKit's job dispatch; move the reservation
  client onto a shared connection pool; provider rate limits become the binding
  constraint before CPU does.
- **1,000:** regional worker pools co-located with the SFU to keep media local;
  dedicated provider capacity rather than shared tiers; per-tenant quotas.

What breaks first is not CPU — it is **provider concurrency and rate limits**,
then LLM tail latency. See [`DECISIONS.md`](DECISIONS.md) for the 400-concurrent
walkthrough.

### Portability off LiveKit Cloud

`LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` are the only
Cloud-specific configuration in the process. Point them at a self-hosted
`livekit-server` and the same container runs unchanged. Nothing here depends on a
Cloud-only feature — in particular Krisp/BVC noise cancellation is deliberately
**not** enabled, because it hard-fails against a self-hosted server. That was a
constraint, not an accident.

## AI assistance disclosure

Built with **Claude Code** (Claude Fable 5) as a pair-programming assistant: it
read the LiveKit source to establish current 1.x API behaviour, drafted
implementation and tests, and helped write these documents. Every architectural
decision, the failure analysis, and all trade-offs in `DECISIONS.md` were
reviewed and are owned by me. `mock_api/` is the assessment's supplied package,
vendored unchanged so the repo runs standalone.
