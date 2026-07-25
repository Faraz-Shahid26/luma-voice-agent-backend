"""Async client for the Luma Bistro mock reservation API.

Owns everything that must be correct regardless of what the model does:
normalisation, idempotency, error-shape mapping, and the retry policy.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

import aiohttp

from domain import idempotency_key, normalize_confirmation_code, normalize_phone
from errors import ApiFailure
from faults import FaultInjector

log = logging.getLogger("luma.api")

# T6 requires "retry at most once". One retry is also the right production default
# for a non-idempotent-looking write: our keys make creates safe to repeat, but
# unbounded retries against a struggling upstream just deepen the outage.
MAX_RETRIES = 1
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=8.0)


def _parse_error(status: int, body: Any) -> ApiFailure:
    """Map both error shapes onto ApiFailure.

    The API returns hand-written errors as {"detail": {"code": ...}} but Pydantic
    validation failures as {"detail": [ {...}, ... ]}. party_size > 8 arrives as
    the second shape, so both must be handled or the large-party handoff breaks.
    """
    detail = body.get("detail") if isinstance(body, dict) else None

    if isinstance(detail, dict):
        return ApiFailure(
            code=detail.get("code", "UNKNOWN"),
            status=status,
            retryable=status >= 500,
            alternatives=detail.get("alternatives", []) or [],
            detail=str(detail),
            retry_after_ms=int(detail.get("retry_after_ms", 0) or 0),
        )

    if isinstance(detail, list):  # Pydantic validation error
        fields = ", ".join(".".join(str(p) for p in e.get("loc", [])[1:]) for e in detail)
        return ApiFailure(
            code="VALIDATION_ERROR", status=status, retryable=False,
            detail=f"invalid fields: {fields}",
        )

    return ApiFailure(code="UNKNOWN", status=status, retryable=status >= 500,
                      detail=str(body)[:200])


class ReservationClient:
    def __init__(self, base_url: str | None = None,
                 session: aiohttp.ClientSession | None = None) -> None:
        self.base = (base_url or os.getenv("LUMA_API_BASE", "http://localhost:8000")).rstrip("/")
        self._session = session
        self._owns_session = session is None
        self.faults = FaultInjector()
        # Per-call timings, drained by the observability layer each turn.
        self.last_call_ms: float = 0.0
        self.call_count: int = 0

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            # One session for the worker's lifetime: keeps the TCP connection to
            # the API warm so we aren't paying connection setup on every tool call.
            self._session = aiohttp.ClientSession(timeout=REQUEST_TIMEOUT)
            self._owns_session = True
        return self._session

    async def aclose(self) -> None:
        if self._owns_session and self._session and not self._session.closed:
            await self._session.close()

    async def _request(self, method: str, path: str, *, endpoint: str,
                       params: dict | None = None, json_body: dict | None = None,
                       headers: dict | None = None) -> Any:
        session = await self._ensure_session()
        url = f"{self.base}{path}"
        attempt = 0
        started = time.perf_counter()

        while True:
            try:
                await self.faults.before_request(endpoint)

                async with session.request(method, url, params=params,
                                           json=json_body, headers=headers) as resp:
                    text = await resp.text()
                    body = self.faults.corrupt_body(endpoint, text)

                    if resp.status >= 400:
                        raise _parse_error(resp.status, body)

                    self.last_call_ms = (time.perf_counter() - started) * 1000
                    self.call_count += 1
                    return body

            except (ApiFailure, asyncio.TimeoutError, aiohttp.ClientError) as exc:
                retryable = (
                    isinstance(exc, (asyncio.TimeoutError, aiohttp.ClientError))
                    or (isinstance(exc, ApiFailure) and exc.retryable)
                )
                if not retryable or attempt >= MAX_RETRIES:
                    self.last_call_ms = (time.perf_counter() - started) * 1000
                    self.call_count += 1
                    if isinstance(exc, ApiFailure):
                        raise
                    raise ApiFailure(code="UPSTREAM_UNREACHABLE", status=0,
                                     retryable=True, detail=type(exc).__name__) from exc

                attempt += 1
                backoff = 0.5
                if isinstance(exc, ApiFailure) and exc.retry_after_ms:
                    backoff = exc.retry_after_ms / 1000
                log.warning("retrying %s %s after %s (attempt %d)",
                            method, endpoint, exc, attempt)
                await asyncio.sleep(backoff)

    # ------------------------------------------------------------------ endpoints

    async def check_availability(self, date: str, time_hhmm: str, party_size: int) -> dict:
        return await self._request(
            "GET", "/availability", endpoint="availability",
            params={"date": date, "time": time_hhmm, "party_size": party_size},
        )

    async def search(self, *, phone: str | None = None,
                     confirmation_code: str | None = None) -> list[dict]:
        params: dict[str, str] = {}
        if phone:
            params["phone"] = normalize_phone(phone)
        if confirmation_code:
            # Spoken codes arrive in several shapes ("four eight two one",
            # "forty eight twenty one"). Fall back to the raw string so a code
            # we fail to parse still gets tried rather than silently dropped.
            params["confirmation_code"] = (
                normalize_confirmation_code(confirmation_code)
                or confirmation_code.strip().upper()
            )

        body = await self._request("GET", "/reservations/search",
                                   endpoint="search", params=params)
        results = body.get("results", []) if isinstance(body, dict) else []
        # The API has no status filter, so cancelled rows come back too. A caller
        # asking to "change my booking" means the live one.
        return [r for r in results if r.get("status") != "cancelled"]

    async def create(self, *, name: str, phone_e164: str, date: str, time_hhmm: str,
                     party_size: int, notes: str | None = None) -> dict:
        key = idempotency_key(name, phone_e164, date, time_hhmm, party_size)
        return await self._request(
            "POST", "/reservations", endpoint="create",
            json_body={
                "name": name, "phone": phone_e164, "date": date,
                "time": time_hhmm, "party_size": party_size, "notes": notes,
            },
            headers={"Idempotency-Key": key},
        )

    async def modify(self, reservation_id: str, **changes: Any) -> dict:
        payload = {k: v for k, v in changes.items() if v is not None}
        return await self._request("PATCH", f"/reservations/{reservation_id}",
                                   endpoint="modify", json_body=payload)

    async def cancel(self, reservation_id: str) -> dict:
        return await self._request("POST", f"/reservations/{reservation_id}/cancel",
                                   endpoint="cancel", json_body=None)

    async def handoff(self, *, reason: str, customer_phone: str | None,
                      conversation_summary: str) -> dict:
        return await self._request(
            "POST", "/handoff", endpoint="handoff",
            json_body={
                "reason": reason,
                "customer_phone": customer_phone,
                "conversation_summary": conversation_summary,
            },
        )

    async def reset(self) -> dict:
        """Test-only. Restores seed state; used between eval scenarios."""
        return await self._request("POST", "/admin/reset", endpoint="reset")
