"""Optionally run the mock reservation API inside the worker process.

Enabled with LUMA_EMBED_API=1. Off by default — local development runs the API
separately, exactly as the assessment package intends.

Why this exists: the mock API is a **test fixture standing in for a real
reservation system**, not part of this architecture. A deployed worker cannot
reach a reviewer's localhost, and hosting a throwaway fixture on a free tier that
sleeps after 15 minutes would put a 30-60s cold start inside the caller's first
tool call — which reads as a broken agent.

Co-locating it keeps the deployed demo self-contained and keeps the measured
tool latency honest (no cross-region hop to a fixture). The architecture is
unchanged: LUMA_API_BASE is still just an env var, and pointing it at a real
backend is a config change, not a code change.

It is started in the *main* worker process, not per job process, so that all job
processes share one instance — matching the fixture's single-worker in-memory
design. Job processes reach it over loopback.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger("luma.embedded_api")

DEFAULT_PORT = 8000
_MOCK_DIR = Path(__file__).resolve().parent.parent / "mock_api"


def _enabled() -> bool:
    return os.getenv("LUMA_EMBED_API", "0").strip().lower() in ("1", "true", "yes")


def _serve(port: int) -> None:
    import uvicorn

    sys.path.insert(0, str(_MOCK_DIR))
    from app import app  # type: ignore[import-not-found]

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def _wait_until_ready(base: str, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=1) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    return False


def start_if_enabled() -> str | None:
    """Start the fixture if LUMA_EMBED_API is set. Returns its base URL, or None.

    Also exports LUMA_API_BASE so job processes spawned by the worker inherit it.
    """
    if not _enabled():
        return None

    port = int(os.getenv("LUMA_EMBED_API_PORT", str(DEFAULT_PORT)))
    base = f"http://127.0.0.1:{port}"

    thread = threading.Thread(target=_serve, args=(port,), daemon=True,
                              name="embedded-reservation-api")
    thread.start()

    if not _wait_until_ready(base):
        # Fail loudly: an agent whose only tool is unreachable is worse than one
        # that refuses to start.
        raise RuntimeError(f"embedded reservation API did not become ready on {base}")

    os.environ["LUMA_API_BASE"] = base
    log.info("embedded reservation API listening on %s", base)
    return base
