"""Env-var driven fault injection around the reservation API.

Why this exists: the package's built-in failure is real but extremely narrow —
it fires only on GET /availability, only for 2026-08-16, and only on the first
call after a reset. That covers T6 and nothing else.

This injector makes the other failure modes reproducible so that:
  - the demo video's API-failure segment is deterministic rather than a matter of
    catching a 500 on take six, and
  - the eval suite can assert on retry and handoff behaviour as a fixture.

Faults fire LUMA_FAULT_COUNT times and then stop, mirroring the built-in 503's
fire-once-then-succeed shape. Set the count above the retry budget to exercise
the exhausted-retries handoff path instead.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from errors import ApiFailure

log = logging.getLogger("luma.faults")

MODES = {"off", "latency", "http500", "malformed", "timeout"}


class FaultInjector:
    def __init__(self) -> None:
        self.mode = os.getenv("LUMA_FAULT", "off").strip().lower()
        self.target = os.getenv("LUMA_FAULT_TARGET", "availability").strip().lower()
        self.budget = int(os.getenv("LUMA_FAULT_COUNT", "1"))
        self.latency_ms = int(os.getenv("LUMA_FAULT_LATENCY_MS", "1500"))
        self._fired = 0

        if self.mode not in MODES:
            log.warning("unknown LUMA_FAULT=%r, disabling", self.mode)
            self.mode = "off"
        if self.mode != "off":
            log.warning("fault injection ACTIVE: mode=%s target=%s count=%d",
                        self.mode, self.target, self.budget)

    @property
    def active(self) -> bool:
        return self.mode != "off" and self._fired < self.budget

    def _should_fire(self, endpoint: str) -> bool:
        if not self.active:
            return False
        return self.target in ("all", endpoint)

    async def before_request(self, endpoint: str) -> None:
        if not self._should_fire(endpoint):
            return

        if self.mode == "latency":
            # Consumes budget but still lets the request through — this is the
            # mode that makes the conditional tool-call filler actually fire.
            self._fired += 1
            log.warning("fault: injecting %dms latency on %s", self.latency_ms, endpoint)
            await asyncio.sleep(self.latency_ms / 1000)
            return

        if self.mode == "http500":
            self._fired += 1
            log.warning("fault: injecting HTTP 500 on %s", endpoint)
            raise ApiFailure(code="TEMPORARY_UPSTREAM_FAILURE", status=500,
                             retryable=True, detail="injected fault",
                             retry_after_ms=300)

        if self.mode == "timeout":
            self._fired += 1
            log.warning("fault: injecting timeout on %s", endpoint)
            raise asyncio.TimeoutError("injected fault")

    def corrupt_body(self, endpoint: str, text: str) -> Any:
        """Parse the response, optionally corrupting it first."""
        if self.mode == "malformed" and self._should_fire(endpoint):
            self._fired += 1
            log.warning("fault: injecting malformed JSON on %s", endpoint)
            text = '{"results": [{"unclosed": '

        try:
            return json.loads(text) if text else {}
        except json.JSONDecodeError as exc:
            # A malformed upstream response must not crash the worker; it becomes
            # an ordinary retryable failure so the agent can recover or hand off.
            raise ApiFailure(code="MALFORMED_RESPONSE", status=502, retryable=True,
                             detail=str(exc)[:120]) from exc
