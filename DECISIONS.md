# Decisions and trade-offs

Answers to `docs/ARCHITECTURE_QUESTIONS.md` in order, then the harder follow-ups.
Numbers quoted here were measured on this build; where something is an estimate
or unverified it says so.

---

## 1. Why this voice framework, STT, LLM, TTS and transport?

**Framework — LiveKit Agents 1.5.17.** It owns the piece that is genuinely hard:
turn-taking with correct interruption semantics, including truncating the
assistant's context to what was actually heard (§3). Writing that correctly is
days of work, and getting it subtly wrong produces an agent that "feels off" in a
way that is hard to debug. It also ships a first-party eval harness
(`session.run()` → `RunResult`) which became the entire Tier-1 suite.

**Pipecat** was the main alternative and is a reasonable choice — arguably a
cleaner pipeline abstraction. I chose LiveKit because the transport and the agent
runtime are the same project, so the SFU, the worker's job dispatch and the
barge-in path are designed against each other rather than integrated. The cost is
a heavier dependency and an opinionated worker lifecycle.

**STT — Deepgram Nova-3, streaming.** Strong on US-English phone-register speech,
and `keyterm` prompting lets me bias toward domain vocabulary.

**TTS — Deepgram Aura-2.** The decisive factor was operational, not acoustic: it
shares one credit pool and one vendor with STT, which halves the number of things
that can fail and makes cost-per-call trivial to compute. Cartesia Sonic sounds
better and has lower TTFA, but its free tier is ~27 minutes of audio per month —
a real risk of running dry mid-build for a marginal quality gain.

The interesting trade-off I gave up: **ElevenLabs is the only plugin here that
sets `aligned_transcript`**, which would give real per-word timings and therefore
*exact* barge-in truncation instead of the 3.83-syllables/sec estimate (§3). If
truncation fidelity mattered more than vendor consolidation, that flips the
decision.

**LLM — Gemini 3.1 Flash-Lite.** Chosen by measurement, not reputation: of the
flash-lite class reachable on a free key, it had the lowest round trip (1430 ms
non-streaming vs 1841/1854/2149 ms for the alternatives) and emitted correct tool
arguments first time. For this workload, first-token latency and schema adherence
matter; reasoning depth does not — the hard logic is in code.

Honest caveats: it is the **dominant latency cost** in this build (LLM TTFT p50
728 ms, p95 1603 ms), the free tier is rate limited (§ below), and free-tier
prompts may be used to improve Google's models — which is why a production
deployment would move to a paid tier with data-use terms.

**Transport — browser WebRTC via LiveKit Cloud.** Browser gives real AEC, real
Opus and wideband audio for free. A phone number was deliberately not built: a
Twilio trial plays an announcement and restricts callers, which would have made
the demo worse, and the interesting engineering is identical. What SIP would add
is in §"Why not raw SIP/RTP".

## 2. How is session and reservation state stored?

Session state is **in-process, per-room**: a `SessionState` dataclass on
`AgentSession.userdata`, reachable from any tool via `RunContext.userdata`. It
holds the booking draft, the set of `(date, time, party_size)` tuples the API has
confirmed available this session, tool history, and the created/found
reservations. It dies with the call.

Reservation state is **not** ours — it lives in the reservation API, and it is
the only thing treated as authoritative. The agent never reports a booking that a
tool did not confirm.

That split is deliberate: session state is cheap to lose (the call is over), while
reservation state must survive. It also means the worker is stateless between
calls and scales horizontally without coordination. For production I would add a
short-lived external store (Redis, keyed by room) so an in-call worker crash could
resume rather than drop, and to make the handoff payload durable.

## 3. How do you cancel generation during barge-in?

The most important mechanism here, so with references into the installed source
(`.venv/.../livekit/agents/voice/`).

**Detection.** Silero VAD flags speech while the agent is speaking.
`agent_activity.py::_interrupt_by_audio_activity` gates it on
`interruption.min_duration` (default 0.5 s; set to **0.4 s** here) and optionally
`min_words`. It also refuses to interrupt during AEC warm-up, which prevents the
agent's own first syllables from cutting itself off.

**Cancellation.** `SpeechHandle.interrupt()` → `_cancel()` resolves an
`_interrupt_fut`. Everything awaiting it unwinds: the LLM stream, the TTS stream
and the text-forwarding task are cancelled via `cancel_and_wait(*all_tasks)`.
A 5-second timeout force-cancels anything that does not stop cleanly.

**Flushing.** `audio_output.clear_buffer()` drops frames queued but not yet sent,
then `wait_for_playout()` returns a `PlaybackFinishedEvent` carrying
`playback_position` and `synchronized_transcript`.

**Context truncation — the part that matters.** TTS text and audio both pass
through a `TranscriptSynchronizer`. `synchronizer.py::_main_task` releases the
text word by word, *paced against real playback*, accumulating
`_text_data.forwarded_text`. Pacing uses, in priority order: real per-word timings
from the provider (`annotated_rate`, only if the TTS sets `aligned_transcript`);
an audio-derived speaking-rate estimate; and failing both,
`STANDARD_SPEECH_RATE = 3.83` **syllables** per second — syllables, because they
track speech duration far better than characters do.

`synchronized_transcript` then returns `forwarded_text` if interrupted, or the
full `pushed_text` if playback completed. `agent_activity.py:2414-2452` takes that
value and writes it to the chat context with `interrupted=True`:

```python
if playback_ev.synchronized_transcript is not None:
    forwarded_text = playback_ev.synchronized_transcript
...
msg = self._agent._chat_ctx.add_message(
    role="assistant", content=forwarded_text, interrupted=speech_handle.interrupted)
```

There is a guard worth knowing: if `first_frame_fut` never resolved — no audio
ever reached the room — `forwarded_text` is set to `""` and the message is
dropped entirely, rather than recording something the caller never heard.

**So: the model's next turn sees what the caller heard, not what was generated.**
Without this the agent re-confirms details it never actually spoke, which is the
classic barge-in bug.

Because Aura-2 does not expose `aligned_transcript`, this build uses the
syllable-rate estimate — accurate to roughly a word. I would rather state that
precisely than claim frame-accuracy I do not have.

**Speech-to-speech contrast:** with a Realtime model the same code path
additionally calls `_rt_session.truncate(audio_end_ms=…)` to push truncation to
the provider's server-side conversation state. In a cascade, context is local and
truncation is exact-by-construction; with S2S you are trusting a round trip.

## 4. How are tool arguments validated?

Three layers, deliberately not in the prompt:

1. **Schema** — `@function_tool` derives a JSON schema from type hints, so the
   model cannot pass a string where an int belongs.
2. **Domain validation** (`domain.py`) — E.164 normalisation, the bookable grid,
   party size, spoken confirmation codes. Failures raise `ValidationError`, which
   the tool converts to `ToolError`. That returns a corrective *message* to the
   model instead of crashing the turn, so the agent re-asks naturally: "That
   number has 9 digits and I need 10 — could you repeat it?"
3. **State gates** (§5).

The grid check is the one that earns its keep. The README advertises 17:00–22:00
but the API's capacity map only contains 17:30–20:00 on three dates; anything else
is a 422. Validating locally means the model never has to interpret an error it
could have avoided, and the caller hears a real seating time instead of an
apology.

## 5. How are duplicate writes prevented?

Two independent layers, because the brief names "repeated tool calls" as an
expected failure mode — which is a way of saying the model *will* misbehave.

**Layer 1 — content-derived idempotency key.**
`sha256(name|e164|date|time|party_size)`, not a per-attempt UUID. This matters
because the API checks its idempotency cache *before* validating: a random key
would let a corrected booking be written twice, while a *fixed* key would return
the stale reservation after a correction. Content-derivation gets both right — a
genuine repeat collapses, a genuine change does not.

**Layer 2 — session gate.** `state.has_live_booking` blocks a second write
outright and returns the existing reservation with `duplicate_suppressed: True`.

This is not theoretical. During evaluation the model **did** emit
`create_reservation` twice with identical arguments; the gate absorbed it and the
API ended with one row. That is why the test asserts on row count rather than
tool-call count — the invariant is one *write*, and repeated calls are the
anticipated input, not a failure.

**What is not mechanically enforced:** whether the agent actually *spoke* a
read-back before writing. No tool signature can prove a sentence was uttered — a
`caller_confirmed: bool` argument would simply be set `True` every time. So verbal
confirmation is prompt-enforced and verified in the eval suite. I would rather
name that boundary than imply a guarantee I do not have.

## 6. Which failures are retried?

Retries live in the client (`reservations.py`), never in the model.

| Condition | Retried? |
|---|---|
| 5xx, connection error, timeout | Yes — **once** |
| Malformed JSON | Yes — mapped to a retryable 502 |
| 409 `SLOT_UNAVAILABLE` | No — a fact, returned with alternatives |
| 422 validation, 404 | No — retrying cannot help |

Budget is **one** retry, honouring `retry_after_ms`. T6 asks for "retry at most
once", and it is also the right production default: unbounded retries against a
struggling upstream deepen the outage.

Putting retries below the tool boundary means the model sees one clean tool call.
The T6 test asserts exactly this — `len(checks) <= 2` — because a model that
re-calls a failing tool itself burns turns and confuses the caller. When the
budget is spent, the tool raises `ToolError` instructing the agent to explain the
failure and offer a transfer. It never guesses.

## 7. How is context preserved during handoff?

`transfer_to_human` builds a structured payload — collected fields, what is still
missing, the existing/created reservation, the full tool history with failure
reasons and timings, and an LLM-written summary — then returns
`(HumanAgent(chat_ctx=self.chat_ctx), "Transferring you now…")`. Returning an
`Agent` from a tool is the 1.x handoff primitive (`generation.py:767-801`); the
session, room and audio stay up while the active agent swaps.

Two things make it a *warm* transfer rather than a cold restart:

- `chat_ctx` carries the entire conversation, so the caller never repeats
  themselves.
- The second agent uses a **different voice** (`aura-2-thalia-en` vs
  `andromeda`) and opens by stating what it already knows. Demonstrating
  preservation *audibly* is worth more than demonstrating it in a log line.

The payload is also POSTed to `/handoff`. That endpoint only accepts `reason`,
`customer_phone` and `conversation_summary`, and Pydantic silently drops unknown
fields — so the structure is serialised **into** `conversation_summary` rather
than sent as extra fields that would vanish. The POST is best-effort: if it
fails, the transfer still happens.

## 8. Which production metrics and logs matter?

One JSON line per turn (`obs.py`), because per-turn is the unit a caller
experiences. Each line carries the latency decomposition —
`endpointing_ms`, `transcription_ms`, `llm_ttft_ms`, `tts_ttfb_ms`,
`playback_latency_ms` — plus `has_tool_call`, tool names, tool duration,
`interrupted`, and token counts.

The headline metric is **end of user speech → first agent audio**, reported
against both definitions of t-zero:

- from the VAD's last speech frame — what the caller actually feels
- from the turn detector's commit — which *excludes* our own endpointing

Reporting only the second flatters the number by hiding a cost we chose. So the
report is: total, of which endpointing, of which pipeline.

**What the numbers turned out to be**, deployed in `eu-central`: 1455 ms p50 end
of speech → first agent audio, max 1706 ms over 10 turns. Decomposed: endpointing
573 ms, STT finalisation 321 ms, LLM first token 518 ms, TTS first byte 373 ms.

Two findings from that data I would not have predicted:

*Geography removed the tail, not the median.* Running the identical build from
Islamabad instead of Frankfurt changed p50 by 36 ms — noise — but every maximum
halved or better, and four multi-second Deepgram stalls disappeared entirely.
The lesson is that the 302 ms round trip did not make each turn proportionally
slower; it made occasional turns catastrophically slower. For a voice agent
that distinction matters more than the average, because a caller notices one
eleven-second pause far more than a uniformly slower agent.

*Endpointing is STT-bound, not detector-bound.* Across every turn,
`endpointing − STT finalisation = 251 ms`, against a configured
`min_endpointing_delay` of 250 ms. The semantic turn detector is not the cost —
waiting for Deepgram's final transcript is, and our floor is added on top. So
lowering `min_delay` below ~250 ms would buy nothing while STT finalisation runs
at 321 ms. Going faster means acting on interim transcripts, not turning a dial.
I would have tuned the wrong parameter without measuring this.

Two fields earn their place beyond the obvious:

- **`connection_reused`** (STT and TTS) — direct evidence that provider
  websockets persist across turns. Measured cold-vs-warm TTS TTFB on this build:
  **1288 ms vs 341 ms** for an identical request. That gap *is* connection setup.
- **`interrupted`** plus the truncated assistant text — makes barge-in auditable
  after the fact.

For production I would add: task-success rate, tool-error rate by code,
handoff rate with reasons, p95 by region, and cost per call. Alert on p95 latency
and handoff rate, not on averages.

Measurement boundary, stated honestly: these are **server-side** numbers. The
framework's own `playback_latency` is self-reported when the frame is pushed to
the track and, per its docstring, "doesn't account for network delivery to the
client". True mouth-to-ear adds one-way network plus the browser jitter buffer,
roughly 40–80 ms. ITU-T G.114 puts the comfortable one-way budget at 150 ms; a
conversational agent is judged against roughly 800 ms end-to-end before it feels
sluggish.

## 9. How would the system change at 10, 100 and 1,000 concurrent calls?

The worker is stateless between calls, so this is horizontal scaling. What
changes is *what breaks first*.

**10** — a single container. Silero VAD and the turn detector run on CPU per
session; that is the local bound. Nothing interesting happens.

**100** — several workers behind LiveKit's job dispatch. **Provider limits bind
before CPU does**: Deepgram streaming concurrency, TTS concurrency, and LLM
requests-per-minute. This build already hit exactly that wall — Gemini's free tier
429'd mid-suite and the eval harness needed a 10 req/min pacer to be
reproducible. At 100 calls that is a capacity conversation with vendors, not a
code change. I would also add a shared connection pool for the reservation client
and per-tenant quotas.

**1,000** — regional worker pools co-located with the SFU so media stays local;
dedicated provider capacity rather than shared tiers; autoscaling on
`num_idle_processes` with pre-warmed pools, because a cold start inside a
caller's first turn is unacceptable. Session state moves to Redis so a worker
crash degrades one call rather than dropping it.

**What breaks first at 400 concurrent**, concretely, in order:

1. **LLM rate limits and tail latency.** p95 TTFT is already 1603 ms here.
   Under load, tail latency is what callers feel, and it degrades before
   throughput does.
2. **STT/TTS provider concurrency caps** — usually a contractual number, not an
   engineering one.
3. **CPU on the workers** from per-session VAD and turn-detector inference. ~400
   sessions is where you start counting cores properly.
4. **The reservation API** — the supplied one is a single-worker in-memory
   process and would fall over long before this; see §10.

Notably *not* the SFU: it forwards Opus without transcoding, which is the whole
point of an SFU and why media scales differently from compute.

## 10. What would you improve in the supplied API?

1. **Normalise phone numbers to E.164 server-side.** The current helper strips to
   digits and `+` but never adds a country code, so the seeded `+13105550147`
   cannot be found by a caller saying "310-555-0147" (stored as `3105550147`).
   Two formats coexist in one table. This is the single sharpest edge in the
   package and it silently returns "no booking found".
2. **Validate the idempotency key against the payload.** Today the cache is
   checked *before* validation and keyed on the header alone, so reusing a key
   with different details returns the wrong reservation instead of a 409.
3. **One error shape.** Hand-written errors are `{"detail": {"code": …}}` and
   Pydantic failures are `{"detail": [...]}`. Every client has to handle both.
4. **A "list openings for a day" endpoint.** Alternatives only appear on failure,
   so "what do you have Friday?" cannot be answered without probing slot by slot.
5. **Make the advertised hours match the data** — the README says 17:00–22:00,
   the capacity map has 17:30–20:00.
6. **Alternatives that can cross dates**, so a fully-booked day can suggest the
   next one.
7. **A status filter on search**, so cancelled rows do not need client-side
   filtering.

## 11. How would you protect PII, recordings, transcripts and secrets?

**What this build already does.** Secrets come from the environment and `.env` is
gitignored — no key is committed. Deepgram is called with `mip_opt_out=True` so
audio is excluded from the vendor's model-improvement programme. Nothing is
persisted except turn logs, and those are gitignored.

**What is honestly not production-ready.** Turn logs currently contain the
caller's name, phone number and full transcript in plaintext on local disk. The
handoff payload is logged in full. That is fine for an assessment and not fine for
real callers.

**One real finding from deploying.** The frontend starter's `/api/token` route
*hard-throws in production* with "THIS API ROUTE IS INSECURE". That is not a
misconfiguration — the route mints a LiveKit room-join token to anyone who POSTs
to it, so an open endpoint lets a stranger consume the project's minutes. The
tempting fix is `IS_VERCEL_PREVIEW=true`, which just silences the warning and
leaves the hole.

Instead the route is gated on a shared `ROOM_ACCESS_CODE` passed as `?code=…` —
a capability URL, compared in constant time. The reviewer still clicks one link;
an anonymous scanner gets a 403. This is deliberately modest and I would not
call it authentication: it is a demo access gate. A real deployment would mint
tokens only for an authenticated session, scope the grant to a single room, and
rate-limit per user.

**Production.** Name, phone and confirmation code are PII; recorded audio is
biometric-adjacent and attracts a higher bar. I would:

- Redact at the edge — Deepgram's `redact` parameter can strip numbers before the
  transcript ever leaves the vendor; log a `phone_hash` instead of the number.
- Encrypt at rest, short retention (30–90 days), with deletion actually
  implemented rather than promised.
- Treat recording as opt-in with a spoken notice at call start. Under UK GDPR the
  lawful basis for recording is not the same as for taking a booking, and
  two-party-consent jurisdictions require the announcement regardless.
- Keep an append-only audit log of reservation writes — who, when, which
  confirmation code, which idempotency key — separate from the conversational log
  and retained longer.
- Secrets in a managed store with rotation, not env vars baked into an image.
- Data residency: Deepgram and Google both offer EU endpoints; for UK callers the
  processing region should be pinned rather than left to anycast.

## 12. Estimate cost per five-minute call

Assumptions: caller and agent split the audio; the agent speaks ~2 of the 5
minutes (~1,800 characters); ~25 LLM calls at a **measured** 1,367 prompt tokens
each (system prompt + tool schemas), ~20 output tokens each.

| Component | Basis | Cost |
|---|---|---|
| Deepgram Nova-3 STT | 5 min × $0.0048/min | $0.024 |
| Deepgram Aura-2 TTS | ~1,800 chars × $0.030/1k | $0.054 |
| Gemini Flash-Lite | ~34k in / ~0.5k out tokens | ~$0.005 |
| LiveKit Cloud | ~5 agent-session min | ~$0.01–0.03 |
| **Total** | | **≈ $0.09–0.11** |

**TTS is the single largest line item** — larger than STT and LLM combined. That
is a genuinely useful finding, because it means the same change that improves
latency (shorter agent responses) also cuts the dominant cost. Prompt caching
would help the LLM line but it is already the cheapest component; optimising it
would be effort spent in the wrong place.

Free-tier note: this build ran at **$0**. Deepgram's $200 new-account credit
covers both STT and TTS, Gemini's free tier covers the LLM, and LiveKit's Build
tier includes 1,000 agent-session minutes.

---

# Follow-up questions

## Why cascade over speech-to-speech? Why not the Realtime API?

Speech-to-speech wins on latency — it removes two network hops and the
text bottleneck — and on prosody, because it hears tone rather than a
transcript.

I chose cascade for four reasons specific to this brief:

1. **The brief scores "streaming STT and TTS" as its own capability.** S2S
   collapses that into a black box.
2. **Per-stage latency attribution.** I can say the LLM contributes 728 ms at p50
   and endpointing is separately measurable. With S2S there is one number and no
   way to attribute it — which would have made most of §8 impossible.
3. **Tool-calling determinism.** Reservation writes must be exact. Text-in/text-out
   with a JSON schema is the most reliable tool-calling surface available, and it
   let me build a text-driven eval suite that runs in seconds. Auditing an S2S
   agent's tool calls means replaying audio.
4. **Cost and swappability.** Each stage is one line to replace, and I could pick
   a free LLM tier.

**When I would switch:** if interruption latency were the product — very short
exchanges, or emotionally-loaded conversation where prosody carries meaning. For
a reservation line where the caller is reading a phone number, transcript
accuracy and auditability matter more than 200 ms.

## Why LiveKit over Pipecat? Cloud over self-hosted? Migration path?

**Over Pipecat:** covered in §1 — transport and agent runtime co-designed, and
the barge-in truncation semantics are the hard part I did not want to own.
Pipecat is a legitimate choice with a cleaner pipeline abstraction; this is a
preference backed by a reason, not a claim that Pipecat is worse.

**Cloud over self-hosted:** for a time-boxed assessment, a global SFU with TURN
that works behind every corporate NAT is not where the interesting work is. The
free tier also covers the whole build.

**As deployed:** worker on LiveKit Cloud Agents in `eu-central` (closest region
to a UK reviewer), frontend on Vercel, both on free tiers with no card. The
reservation fixture is co-hosted in the worker process (`LUMA_EMBED_API=1`) —
a deployed worker cannot reach a reviewer's localhost, and the free hosts that
would take a throwaway fixture sleep after ~15 minutes, which would put a
30–60s cold start inside the caller's first tool call.

One bug this surfaced that local runs never would: `download-files` executes as
root during the image build and cached the turn-detector weights to
`/root/.cache`, but the container runs as uid 10001 and could not read them —
so the model was silently re-downloaded during the first call. `HF_HOME` now
lives under `/app` and is chowned. Worth stating because it is exactly the class
of problem that only appears once you actually run the image.

**Migration path — deliberately preserved.** `LIVEKIT_URL`, `LIVEKIT_API_KEY`,
`LIVEKIT_API_SECRET` are the only Cloud-specific configuration in the process.
The same container runs against a self-hosted `livekit-server` with no code
change. The one thing that would break that is Krisp/BVC noise cancellation,
which is Cloud-only and hard-fails elsewhere — so it is **not enabled**, and that
was a constraint I designed to rather than a feature I forgot.

What you actually take on when self-hosting is not the SFU process — it is TURN
relays, regional capacity and the on-call rota for media quality.

## Why not raw SIP/RTP or Asterisk? When *would* that be right?

I have built Asterisk/ARI and aiortc systems, so this is the honest crossover
rather than a dismissal.

**When raw SIP/Asterisk is right:**

- **Regulatory placement.** If media must not leave a jurisdiction or must
  terminate on your own hardware, an SFU vendor is a non-starter.
- **Cost at volume.** Per-minute SFU pricing dominates once you are at
  thousands of concurrent calls; a self-run SIP edge on commodity hardware is
  dramatically cheaper. The crossover is roughly where a full-time media
  engineer is cheaper than the platform bill — order 1,000+ concurrent.
- **PSTN-native features** — supervised transfer, DTMF-driven IVR, call
  recording obligations, carrier-level failover.
- **Existing telephony estate.** If there is already a SIP trunk and a dial plan,
  bridging into it beats a parallel stack.

**What it costs you:** G.711 narrowband at 8 kHz measurably raises WER versus
browser-grade wideband Opus; there is no client-side AEC, so echo control moves
to your side; and you own jitter buffering, packet loss concealment and NAT
traversal. That is a real team, not an afternoon.

**For this brief** the reviewer needs to click a link and talk. Browser WebRTC is
strictly better for that. The SIP path I would add is: inbound trunk → LiveKit SIP
endpoint → dispatch rule → the *same* agent worker, unchanged.

## Why a semantic turn detector over raw VAD? What does a false cutoff cost?

Raw VAD measures silence, and silence is not the same as being finished. "My
number is three one zero…" contains pauses that a pure silence threshold reads as
end-of-turn. The semantic detector reads the transcript and asks whether the
utterance is *complete*, which is the actual question.

**The asymmetry is the point.** A false cutoff — interrupting a caller
mid-sentence — is far more damaging than 200 ms of extra delay. It forces them to
repeat themselves, it usually happens while they are reading out a phone number
or a confirmation code, and it makes the agent feel rude. Added endpointing delay
is merely a slightly slower agent.

So the tuning is asymmetric: `min_delay` **0.25 s** (down from the 0.5 s default)
because reservation callers are purposeful rather than chatty, with `max_delay`
3.0 s as the backstop for someone trailing off. Endpointing is reported as its own
line in the latency breakdown precisely because it is a cost I chose and should
be held to.

**Why not Deepgram Flux**, which has model-integrated end-of-turn detection: it
would move endpointing inside the vendor, where I can neither tune it nor measure
it separately. That would undercut the latency-attribution story that is the
strongest part of this submission. One mechanism, under my control, measured — not
two overlapping ones.

Note also that `preemptive_generation` is **on by default** in 1.5.x: the LLM
starts generating against the interim transcript before the turn is committed,
and retries if the transcript changes. Some of the apparent responsiveness is
that, not my tuning, and it is worth being precise about which is which.

## Jitter buffer, Opus, packet loss

The SFU **forwards** Opus; it does not transcode. So codec, bitrate and packet
loss concealment are negotiated end-to-end and the SFU adds one hop of latency,
not a decode/encode cycle. This is why media scales differently from compute
(§9).

Opus at 20 ms frames is the default. On the browser side the jitter buffer is
adaptive — it trades depth against latency and will grow under jitter, which is
why *client-observed* latency can exceed my server-side numbers by 40–80 ms even
when the pipeline is unchanged.

Packet loss is concealed by Opus PLC, and in-band FEC can reconstruct a lost
frame from redundancy carried in the next one — at a bitrate cost. Loss hurts the
agent asymmetrically: concealed audio is *plausible* rather than correct, so
moderate loss degrades WER before a human would notice anything wrong, and the
first symptom is the agent mishearing digits rather than the audio sounding bad.

Where I would go deeper with real users: `RTCStatsReport` from the client
(`jitterBufferDelay`, `packetsLost`, `concealedSamples`) correlated against WER
and against handoff rate. That turns "the audio was bad" into a measurement.

## Where this build is weakest

Being direct, since these are the things I would probe:

- **The audio path has no automated coverage.** Tier-1 is text; barge-in is
  verified by eye in the video. A scripted-audio tier was scoped and cut for time.
- **Truncation fidelity is an estimate**, not real word timings, because of the
  TTS choice (§1, §3).
- **Sample sizes are small** — 54 turns. Enough to see shape, not enough for a
  confident p95.
- **The LLM is the latency bottleneck and it is on a free tier.** The honest fix
  is a paid tier or a faster host, not more prompt engineering.
- **The deployed demo co-hosts the reservation fixture** in the worker process.
  Defensible for a fixture, but it does mean the deployed topology is not
  identical to the local one.
- **Free-tier deployment constraints are real**: 1,000 agent-session minutes per
  month, 5 concurrent sessions, and a 3–5s cold start after idle.
