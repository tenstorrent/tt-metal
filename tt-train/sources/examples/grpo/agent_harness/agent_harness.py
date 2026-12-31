#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Container-shaped HTTP Agent Harness service (calculator environment reference).

Defines the production HTTP boundary intended to map 1:1 onto isolated
Kubernetes Pod / Docker container sandboxes later, backed here by an in-process
safe AST-evaluated arithmetic calculator for fast bringup:

  - ``GET    /health``
  - ``POST   /v1/sessions``                    -> create isolated episode session
  - ``POST   /v1/sessions/{session_id}/step``  -> execute one tool call / env step
  - ``DELETE /v1/sessions/{session_id}``       -> destroy session / release pod

Keeping this service strictly behind an HTTP boundary guarantees zero coupling
between tool execution and either ``GRPOTrainer`` or the TT inference engine.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import operator
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("agent_harness")

_MAX_AST_NODES = 64
_MAX_EXPONENT = 100
_MAX_POW_RESULT_BITS = 256
_BIN_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_calc(expression: str) -> str:
    """Safely evaluate a pure arithmetic expression via Python's AST (no ``eval``)."""
    expr = expression.strip()
    if not expr:
        raise ValueError("empty expression")
    if len(expr) > 256:
        raise ValueError("expression exceeds 256 characters")
    tree = ast.parse(expr, mode="eval")
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError(f"expression too complex ({node_count} AST nodes > {_MAX_AST_NODES})")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value) if isinstance(node.value, float) else int(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > _MAX_EXPONENT:
                    raise ValueError(f"exponent {right} exceeds limit {_MAX_EXPONENT}")
                if isinstance(left, int) and isinstance(right, int) and right > 0 and left not in (-1, 0, 1):
                    if left.bit_length() * right > _MAX_POW_RESULT_BITS:
                        raise ValueError("exponentiation result exceeds magnitude limit")
            out = _BIN_OPS[type(node.op)](left, right)
            if isinstance(out, complex):
                raise ValueError("expression produced a complex result")
            if isinstance(out, float) and not math.isfinite(out):
                raise ValueError("expression produced a non-finite result")
            return out
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    result = _eval(tree)
    if isinstance(result, complex):
        raise ValueError("expression produced a complex result")
    if isinstance(result, float):
        if not math.isfinite(result):
            raise ValueError("expression produced a non-finite result")
        if result.is_integer():
            return str(int(result))
        return f"{result:.10g}"
    return str(result)


@dataclass
class _HarnessSession:
    session_id: str
    env_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)
    last_active_at: float = field(default_factory=time.monotonic)
    step_count: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)


class AgentHarnessRuntime:
    """Thread-safe session manager implementing the K8s-pod-compatible harness API."""

    TOOLS_BY_ENV: Dict[str, List[Dict[str, Any]]] = {
        "calc": [
            {
                "name": "calculator",
                "description": "Evaluate an arithmetic expression (e.g. '15 * 27 + 4').",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            }
        ]
    }

    def __init__(self, *, session_ttl_s: float = 3600.0, max_sessions: int = 1024) -> None:
        if float(session_ttl_s) <= 0:
            raise ValueError(f"session_ttl_s must be > 0, got {session_ttl_s!r}")
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
            raise ValueError(f"max_sessions must be an int >= 1, got {max_sessions!r}")
        self._lock = threading.Lock()
        self._sessions: Dict[str, _HarnessSession] = {}
        self._session_ttl_s = float(session_ttl_s)
        self._max_sessions = max_sessions

    def _reap_sessions_locked(self, now: float) -> None:
        expired = [sid for sid, sess in self._sessions.items() if now - sess.last_active_at > self._session_ttl_s]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) >= self._max_sessions:
            oldest_sid = min(self._sessions, key=lambda sid: self._sessions[sid].last_active_at)
            self._sessions.pop(oldest_sid, None)

    @property
    def active_sessions(self) -> int:
        with self._lock:
            return len(self._sessions)

    def create_session(self, *, env_id: str = "calc", metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if env_id not in self.TOOLS_BY_ENV:
            raise ValueError(f"unknown env_id {env_id!r}; supported: {sorted(self.TOOLS_BY_ENV)}")
        sid = uuid.uuid4().hex
        now = time.monotonic()
        sess = _HarnessSession(
            session_id=sid,
            env_id=env_id,
            metadata=dict(metadata or {}),
            created_at=now,
            last_active_at=now,
        )
        with self._lock:
            self._reap_sessions_locked(now)
            self._sessions[sid] = sess
        return {
            "session_id": sid,
            "env_id": env_id,
            "tools": self.TOOLS_BY_ENV[env_id],
        }

    def step_session(
        self,
        session_id: str,
        *,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        raw_call: str = "",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError(f"unknown session_id {session_id!r}")
            sess.step_count += 1
            sess.last_active_at = time.monotonic()
            step_idx = sess.step_count

        args = dict(arguments or {})
        error: Optional[str] = None
        observation = ""
        if sess.env_id == "calc":
            if tool_name not in ("calculator", "calc"):
                error = f"unknown tool {tool_name!r} for env 'calc'"
                observation = f"Error: {error}"
            else:
                expr = str(args.get("expression", "") or raw_call).strip()
                try:
                    observation = safe_eval_calc(expr)
                except Exception as exc:  # noqa: BLE001
                    error = str(exc)
                    observation = f"Error: {error}"
        else:
            error = f"unsupported env_id {sess.env_id!r}"
            observation = f"Error: {error}"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        record = {
            "step_index": step_idx,
            "tool_name": tool_name,
            "arguments": args,
            "observation": observation,
            "error": error,
            "latency_ms": latency_ms,
        }
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id].history.append(record)
        return {
            "session_id": session_id,
            "step_index": step_idx,
            "observation": observation,
            "done": False,
            "reward": None,
            "error": error,
            "latency_ms": latency_ms,
        }

    def close_session(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            sess = self._sessions.pop(session_id, None)
        if sess is None:
            raise KeyError(f"unknown session_id {session_id!r}")
        # Reward-producing harnesses should return a finite float ``"reward"`` here on
        # session termination so every episode in a batch (including 0-tool-call episodes)
        # yields an explicit float; the reference calculator env leaves scoring to host
        # reward_funcs by returning ``reward=None``.
        return {"status": "closed", "session_id": session_id, "steps": sess.step_count, "reward": None}


def make_harness_handler(runtime: AgentHarnessRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            logger.debug("HARNESS HTTP %s - " + fmt, self.address_string(), *args)

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            if not body.strip():
                return {}
            try:
                parsed = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON request body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"request body must be a JSON object, got {type(parsed).__name__}")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "envs": sorted(runtime.TOOLS_BY_ENV),
                        "active_sessions": runtime.active_sessions,
                    },
                )
            else:
                self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
                if self.path == "/v1/sessions":
                    res = runtime.create_session(
                        env_id=str(body.get("env_id", "calc")),
                        metadata=body.get("metadata"),
                    )
                    self._send_json(201, res)
                    return
                parts = [p for p in self.path.split("/") if p]
                if len(parts) == 4 and parts[0] == "v1" and parts[1] == "sessions" and parts[3] == "step":
                    sid = parts[2]
                    res = runtime.step_session(
                        sid,
                        tool_name=str(body.get("tool_name", "calculator")),
                        arguments=body.get("arguments"),
                        raw_call=str(body.get("raw_call", "")),
                    )
                    self._send_json(200, res)
                    return
                self._send_json(404, {"error": f"unknown path {self.path}"})
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                logger.exception("HARNESS POST %s failed", self.path)
                self._send_json(500, {"error": str(exc)})

        def do_DELETE(self) -> None:  # noqa: N802
            try:
                parts = [p for p in self.path.split("/") if p]
                if len(parts) == 3 and parts[0] == "v1" and parts[1] == "sessions":
                    res = runtime.close_session(parts[2])
                    self._send_json(200, res)
                    return
                self._send_json(404, {"error": f"unknown path {self.path}"})
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})

    return Handler


class AgentHarnessClient:
    """Thin HTTP client for any harness implementing ``/v1/sessions`` (local mock or K8s pod service)."""

    def __init__(self, base_url: str, *, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _req(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"AgentHarness HTTP {exc.code} on {method} {path}: {body}") from exc

    def health(self) -> Dict[str, Any]:
        return self._req("GET", "/health")

    def create_session(self, *, env_id: str = "calc", metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self._req("POST", "/v1/sessions", {"env_id": env_id, "metadata": metadata or {}})

    def step(
        self,
        session_id: str,
        *,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        raw_call: str = "",
    ) -> Dict[str, Any]:
        return self._req(
            "POST",
            f"/v1/sessions/{session_id}/step",
            {"tool_name": tool_name, "arguments": arguments or {}, "raw_call": raw_call},
        )

    def close_session(self, session_id: str) -> Dict[str, Any]:
        return self._req("DELETE", f"/v1/sessions/{session_id}")


def start_harness_server(
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    session_ttl_s: float = 3600.0,
    max_sessions: int = 1024,
) -> Tuple[ThreadingHTTPServer, AgentHarnessRuntime]:
    runtime = AgentHarnessRuntime(session_ttl_s=session_ttl_s, max_sessions=max_sessions)
    server = ThreadingHTTPServer((host, port), make_harness_handler(runtime))
    return server, runtime


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("GRPO_LOGLEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    p = argparse.ArgumentParser(description="Container-shaped HTTP Agent Harness service (calculator reference)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=31000)
    args = p.parse_args()

    server, _runtime = start_harness_server(args.host, args.port)

    def _shutdown(signum, _frame):
        logger.info("Received signal %d, shutting down agent_harness", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    logger.info("[agent_harness] listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
