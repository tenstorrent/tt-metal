# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Shared JSON HTTP and health-polling helpers for disaggregated GRPO rollout."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    method: str = "POST",
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    """Send an HTTP request with an optional JSON body and decode the JSON response."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else (b"{}" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {method} {url}: {body}") from exc
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw": raw.strip()}


def wait_for_http_health(
    base_url: str,
    *,
    service_name: str = "service",
    timeout_s: float = 120.0,
    poll_interval_s: float = 0.25,
) -> Dict[str, Any]:
    """Poll ``GET {base_url}/health`` until HTTP 200."""
    base = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    last_err: Optional[str] = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    try:
                        return json.loads(body) if body.strip() else {"status": "ok"}
                    except json.JSONDecodeError:
                        return {"status": body.strip()}
                last_err = f"HTTP {resp.status}: {body}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(poll_interval_s)
    raise TimeoutError(f"{service_name} at {base} did not become healthy within {timeout_s}s (last error: {last_err})")
