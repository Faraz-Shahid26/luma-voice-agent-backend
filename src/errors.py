"""Shared error types. Separate module so the client and the fault injector can
both use ApiFailure without a circular import."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ApiFailure(Exception):
    """One internal failure type, mapped from the API's two different error shapes."""

    code: str
    status: int
    retryable: bool = False
    alternatives: list[dict] = field(default_factory=list)
    detail: str = ""
    retry_after_ms: int = 0

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        return f"{self.code}({self.status}) {self.detail}"
