"""Tier-1 eval fixtures.

These drive the real LLM and the real tool layer over text turns, with no audio.
That makes them fast, deterministic enough to run in CI, and cheap. What they do
NOT cover is the audio path — barge-in, endpointing and TTS are proven in the
demo video and in the latency logs instead. That split is called out in
EVALUATION_RESULTS.md rather than left implicit.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import pytest
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

# Pin the reference date for every eval run regardless of the ambient .env,
# so scenario expectations stay stable.
os.environ["LUMA_NOW"] = "2026-08-13T15:00:00-07:00"

from livekit.agents import AgentSession  # noqa: E402
from livekit.plugins import google  # noqa: E402

from agent import LLM_MODEL, Userdata  # noqa: E402
from booking_agent import LumaAgent  # noqa: E402
from obs import TurnLogger  # noqa: E402
from reservations import ReservationClient  # noqa: E402
from state import SessionState  # noqa: E402

RESULTS: list[dict] = []
SCENARIOS = json.loads((ROOT / "mock_api" / "standard_test_cases.json").read_text())


class _RateLimiter:
    """Sliding-window limiter for the Gemini free tier.

    The free tier is requests-per-minute capped, and a single user turn can cost
    several LLM calls (the tool call, the follow-up that consumes the tool
    result, plus any internal retry). Without pacing the suite exhausts quota
    partway through and reports failures that are really 429s — which would make
    the eval numbers meaningless. Pacing keeps the suite reproducible.
    """

    def __init__(self, rpm: int, cost: int = 2) -> None:
        self.rpm = rpm
        self.cost = cost
        self._hits: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            for _ in range(self.cost):
                while True:
                    now = time.monotonic()
                    while self._hits and now - self._hits[0] > 60.0:
                        self._hits.popleft()
                    if len(self._hits) < self.rpm:
                        self._hits.append(now)
                        break
                    await asyncio.sleep(60.0 - (now - self._hits[0]) + 0.25)


LIMITER = _RateLimiter(rpm=int(os.getenv("LUMA_EVAL_RPM", "10")))


def scenario(test_id: str) -> dict:
    for s in SCENARIOS:
        if s["id"] == test_id:
            return s
    raise KeyError(test_id)


@pytest.fixture
async def api() -> ReservationClient:
    """A client against the running mock API, reset to seed state."""
    client = ReservationClient()
    await client.reset()
    yield client
    await client.aclose()


@pytest.fixture
async def harness(api):
    """A text-only AgentSession wired to the real agent and real tools."""
    state = SessionState()
    session = AgentSession(
        userdata=Userdata(state=state, client=api),
        llm=google.LLM(model=LLM_MODEL, temperature=0.0),
    )

    # Capture the LLM leg from the text tier too. There is no audio here, so
    # endpointing and TTS fields stay null — those come from console/room runs.
    # Tagged separately so the two are never blended in the reported figures.
    turns = TurnLogger(session, state, run_id="evaltext", log_dir=str(ROOT / "logs"))
    turns.attach()

    await session.start(agent=LumaAgent())
    try:
        yield _Harness(session, state, api)
    finally:
        await session.aclose()


class _Harness:
    def __init__(self, session: AgentSession, state: SessionState,
                 api: ReservationClient) -> None:
        self.session = session
        self.state = state
        self.api = api
        self.runs: list = []

    async def say(self, text: str):
        """Send one user turn and wait for the agent to finish responding."""
        await LIMITER.acquire()
        run = self.session.run(user_input=text)
        await run
        self.runs.append(run)
        return run

    async def script(self, turns: list[str]):
        for t in turns:
            await self.say(t)
        return self.runs

    # ------------------------------------------------------------- inspection

    def tool_calls(self, name: str | None = None) -> list:
        out = []
        for run in self.runs:
            for ev in run.events:
                if ev.type == "function_call" and (name is None or ev.item.name == name):
                    out.append(ev.item)
        return out

    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls()]

    def args_of(self, name: str) -> list[dict]:
        return [json.loads(c.arguments) for c in self.tool_calls(name)]

    def agent_said(self) -> str:
        parts = []
        for run in self.runs:
            for ev in run.events:
                if ev.type == "message" and ev.item.role == "assistant":
                    parts.append(ev.item.text_content or "")
        return " ".join(parts)

    def handoffs(self) -> list:
        return [ev for run in self.runs for ev in run.events
                if ev.type == "agent_handoff"]


def record(test_id: str, name: str, passed: bool, outcome: str, tools: list[str],
           bad_write: str, notes: str, api_ms: float | None = None) -> None:
    """Collect a row for EVALUATION_RESULTS.md."""
    RESULTS.append({
        "id": test_id, "name": name, "pass": passed, "outcome": outcome,
        "tool_calls": tools, "bad_write": bad_write, "notes": notes,
        "api_ms": api_ms,
    })


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ARG001
    if RESULTS:
        out = ROOT / "docs" / "eval_results.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(RESULTS, indent=2))
