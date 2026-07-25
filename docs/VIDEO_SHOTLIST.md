# Demo video shot list (≤ 5 minutes)

Five required scenarios, ~55 seconds each. Record as five separate takes and cut
them together — one continuous run risks a fumble at minute four and gives you no
control over the API-failure timing.

**Before each take:** `curl -X POST localhost:8000/admin/reset`
This matters most for take 5: the seeded 503 fires only on the *first*
`/availability` call for 2026-08-16 after a reset.

**Setup for all takes**
- Two terminals visible: the agent (turn logs scrolling) and the mock API.
- Browser client for takes 1–5. **Headphones** for takes 1–4.
- Say up front: "reference date is pinned to Thursday 14 August 2026, because the
  seed data covers one weekend."

---

### 1. Successful reservation (~50s)
"Table for four on Friday the fourteenth at six PM." → Jordan Lee,
310-555-0199 → confirm.

**Point at:** `check_availability` fires *before* `create_reservation`; the
confirmation code read back digit by digit; exactly one row in the API.

### 2. Unavailable time → real alternatives (~55s)
"Four people Friday at six thirty."

**Point at:** the agent offers 5:30 / 6:00 / 7:30 — and *not* 7:00, because
7:00 only has capacity 2 and the API excluded it. Show the tool output next to
what was spoken. This is the "never invent availability" proof.

### 3. Barge-in and correction (~60s)
Start booking for two, then **interrupt mid-sentence** with "sorry, make that
four people."

**Point at:** audio stops mid-word; the turn log shows `"interrupted": true` and
the assistant text truncated to what you actually *heard*, not what was
generated. Then the agent re-checks availability for four before booking —
a table confirmed free for two is not confirmed free for four.

This is the highest-value 30 seconds in the video. Show the JSON.

### 4. Modify or cancel (~45s)
"I need to change reservation LUMA-4821." → move to 7:30, party of four.

**Point at:** lookup by confirmation code, read-back before the write, PATCH
against the correct `reservation_id`.

### 5. API failure → recovery → handoff (~60s)
Part A — real seeded failure: "Do you have anything Sunday the sixteenth at six?"
The first `/availability` returns 503; the client retries once and succeeds. Show
the `retrying ... TEMPORARY_UPSTREAM_FAILURE` log line and note the model only
ever saw **one** tool call.

Part B — deterministic hard failure, restart the agent with:
```bash
LUMA_FAULT=http500 LUMA_FAULT_TARGET=create LUMA_FAULT_COUNT=5 uv run python src/agent.py dev
```
Retries exhaust → `transfer_to_human` → **different voice** picks up and states
the caller's name, party size and time back without asking again.

**Point at:** the structured handoff payload on screen, and the voice change.

---

### If you have 15 seconds spare
Do take 1 again on **speakers instead of headphones** to show browser AEC
working — the agent does not interrupt itself. Then mention that `console` mode
has no AEC at all, because AEC lives in the browser.

### Closing line
"Nine of nine scenarios pass, zero duplicate writes, LLM first-token p50 728 ms —
and the numbers are decomposed per stage in EVALUATION_RESULTS.md."
