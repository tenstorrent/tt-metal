# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Shared JSON HTTP and health-polling helpers for remote HTTP GRPO rollouts."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


class HttpStatusError(RuntimeError):
    """Raised by :func:`http_json` when the server responds with an unexpected HTTP status."""

    def __init__(self, message: str, *, status: int, body: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.body = body


def _direct_opener() -> urllib.request.OpenerDirector:
    """Open URLs without ``HTTP_PROXY``. Cluster runners proxy loopback and return 403."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    method: str = "POST",
    timeout_s: float = 120.0,
    expected_status: int = 200,
    strict_json: bool = False,
) -> Dict[str, Any]:
    """Send an HTTP request with an optional JSON body and decode a JSON object response.

    Raises :class:`HttpStatusError` (a :class:`RuntimeError` subclass carrying
    ``.status`` and ``.body``) on non-``expected_status`` responses, and
    :class:`RuntimeError` on transport errors, non-object JSON payloads, or
    (when ``strict_json=True``) invalid JSON.
    """
    method_norm = str(method).strip().upper()
    if not method_norm:
        raise ValueError(f"HTTP method must be non-empty, got {method!r}")
    timeout_f = float(timeout_s)
    if timeout_f <= 0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")

    data = json.dumps(payload).encode("utf-8") if payload is not None else (b"{}" if method_norm == "POST" else None)
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method_norm)
    try:
        with _direct_opener().open(req, timeout=timeout_f) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = int(resp.status)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise HttpStatusError(
            f"HTTP {exc.code} from {method_norm} {url}: {body}",
            status=int(exc.code),
            body=body,
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"{method_norm} {url} transport error: {exc}") from exc

    if status != int(expected_status):
        raise HttpStatusError(
            f"Unexpected HTTP {status} (expected {expected_status}) from {method_norm} {url}: {raw}",
            status=status,
            body=raw,
        )

    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        if strict_json:
            raise RuntimeError(f"{method_norm} {url} returned invalid JSON (HTTP {status}): {raw[:200]!r}") from exc
        return {"raw": raw.strip()}

    if not isinstance(parsed, dict):
        raise RuntimeError(f"{method_norm} {url} returned non-object JSON (HTTP {status}): {parsed!r}")
    return parsed


def wait_for_http_health(
    base_url: str,
    *,
    service_name: str = "service",
    timeout_s: float = 120.0,
    poll_interval_s: float = 0.25,
) -> Dict[str, Any]:
    """Poll ``GET {base_url}/health`` until HTTP 200."""
    timeout_f = float(timeout_s)
    poll_f = float(poll_interval_s)
    if timeout_f < 0:
        raise ValueError(f"timeout_s must be >= 0, got {timeout_s!r}")
    if poll_f < 0:
        raise ValueError(f"poll_interval_s must be >= 0, got {poll_interval_s!r}")

    base = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_f
    last_err: Optional[str] = None

    while True:
        remaining = deadline - time.monotonic()
        probe_timeout = min(5.0, max(0.01, remaining)) if timeout_f > 0 else 5.0
        try:
            with _direct_opener().open(f"{base}/health", timeout=probe_timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    if not body.strip():
                        return {"status": "ok"}
                    try:
                        parsed = json.loads(body)
                    except json.JSONDecodeError:
                        return {"status": body.strip()}
                    return parsed if isinstance(parsed, dict) else {"status": parsed}
                last_err = f"HTTP {resp.status}: {body}"
        except http.client.InvalidURL:
            raise
        except (urllib.error.URLError, OSError, http.client.BadStatusLine, http.client.IncompleteRead) as exc:
            last_err = str(exc)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_f, remaining))

    raise TimeoutError(f"{service_name} at {base} did not become healthy within {timeout_s}s (last error: {last_err})")
