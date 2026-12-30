#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Inference-side multi-turn Agent Rollout Orchestrator for remote HTTP GRPO.

Sits on the **inference side** (serving-stack-agnostic) between
:class:`HttpRolloutClient` / :class:`AsyncHttpRolloutClient` and:
  1. The serving frontend (SGLang ``POST /generate`` or OpenAI-compatible
     ``POST /v1/completions``) via token-in/token-out generation with
     exact sampler token IDs and per-token log-probs.
  2. An external containerized-style Agent Harness service
     (:mod:`.agent_harness`, K8s-pod-compatible ``/v1/sessions`` HTTP API).

Design guarantees:
  - **Zero TT chip stalling during tool I/O**: each turn completes its
    generation call and frees the TT decode slot before dispatching to the
    external harness.
  - **Zero retokenization drift**: accumulates raw ``output_ids`` across turns
    and tokenizes each tool observation once, appending ``loss_mask=1.0`` for
    assistant tokens and ``loss_mask=0.0`` for tool-observation tokens.
  - **Episode-boundary weight-swap coordination**: ``POST /pause_episodes``
    drains active episodes before weight commit and ``POST /resume_episodes``
    resumes admission; per-turn ``weight_version`` is also recorded so
    async rollouts can track ``min(turn_weight_versions)`` for staleness.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .agent_harness import AgentHarnessClient
except ImportError:  # pragma: no cover - direct script execution
    from agent_harness import AgentHarnessClient

from ttml.trainers.grpo_trainer.remote_rollout.http_rollout_codec import generate_tokens

logger = logging.getLogger("agent_orchestrator")

_TOOL_CALL_RE = re.compile(
    r"<(?P<tag>tool_call|calc)>(?P<body>.*?)</(?P=tag)>",
    re.DOTALL,
)


def parse_first_tool_call(text: str) -> Optional[Tuple[str, Dict[str, Any], str, int]]:
    """Extract the first ``<tool_call>...</tool_call>`` or ``<calc>...</calc>`` span.

    Returns ``(tool_name, arguments, raw_body, end_char_idx)`` or ``None``.
    """
    m = _TOOL_CALL_RE.search(text)
    if m is None:
        return None
    tag = m.group("tag")
    body = m.group("body").strip()
    end_idx = m.end()
    if tag == "calc":
        return "calculator", {"expression": body}, body, end_idx
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            name = str(parsed.get("name", parsed.get("tool", "calculator")))
            args = parsed.get("arguments", parsed.get("args", {}))
            if isinstance(args, str):
                args = {"expression": args}
            elif not isinstance(args, dict):
                args = {"expression": str(args)}
            return name, args, body, end_idx
    except json.JSONDecodeError:
        pass
    return "calculator", {"expression": body}, body, end_idx


def _truncate_ids_to_char_offset(
    token_ids: List[int],
    logprobs: List[float],
    decode_fn: Callable[[List[int]], str],
    target_char_end: int,
) -> Tuple[List[int], List[float]]:
    """Return the shortest prefix of ``token_ids`` whose decoded text reaches ``target_char_end``."""
    # Binary search monotonic decoded length for O(log T) truncation without retokenizing.
    lo, hi = 1, len(token_ids)
    best = len(token_ids)
    while lo <= hi:
        mid = (lo + hi) // 2
        if len(decode_fn(token_ids[:mid])) >= target_char_end:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return token_ids[:best], logprobs[:best]


class AgentOrchestratorRuntime:
    """Thread-safe multi-turn rollout orchestrator talking to the inference frontend + agent harness."""

    def __init__(
        self,
        *,
        inference_url: str,
        harness_url: str,
        encode_fn: Callable[[str], List[int]],
        decode_fn: Callable[[List[int]], str],
        request_timeout_s: float = 600.0,
        harness_timeout_s: float = 30.0,
        protocol: str = "auto",
        model_name: Optional[str] = None,
    ) -> None:
        self.inference_url = inference_url.rstrip("/")
        self.harness_url = harness_url.rstrip("/")
        self.harness = AgentHarnessClient(self.harness_url, timeout_s=harness_timeout_s)
        self._encode = encode_fn
        self._decode = decode_fn
        self._request_timeout_s = float(request_timeout_s)
        self._protocol = protocol
        self._model_name = model_name

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._paused = False
        self._active_episodes = 0

    @property
    def active_episodes(self) -> int:
        with self._lock:
            return self._active_episodes

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause_episodes(self) -> Dict[str, Any]:
        """Block new episodes and drain all currently active multi-turn episodes."""
        t0 = time.perf_counter()
        with self._lock:
            self._paused = True
            while self._paused and self._active_episodes > 0:
                self._cond.wait(timeout=0.05)
            remaining = self._active_episodes
        return {"status": "ok", "drain_s": time.perf_counter() - t0, "active_episodes": remaining}

    def resume_episodes(self) -> Dict[str, Any]:
        with self._lock:
            self._paused = False
            self._cond.notify_all()
        return {"status": "ok"}

    def _generate_turn(
        self,
        input_ids: List[int],
        *,
        max_new_tokens: int,
        sampling_params: Dict[str, Any],
    ) -> Tuple[List[int], List[float], int]:
        sp = dict(sampling_params)
        sp["max_new_tokens"] = int(max_new_tokens)
        sp.setdefault("n", 1)
        return generate_tokens(
            self.inference_url,
            input_ids,
            sp,
            protocol=self._protocol,
            model_name=self._model_name,
            timeout_s=self._request_timeout_s,
        )

    def run_episode(
        self,
        *,
        prompt_ids: List[int],
        sampling_params: Dict[str, Any],
        env_id: str = "calc",
        max_turns: int = 4,
        max_completion_length: int = 256,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            while self._paused:
                self._cond.wait(timeout=0.05)
            self._active_episodes += 1

        session_id: Optional[str] = None
        try:
            sess = self.harness.create_session(env_id=env_id, metadata=metadata)
            session_id = str(sess["session_id"])

            traj_ids: List[int] = []
            traj_lps: List[float] = []
            traj_mask: List[float] = []
            turn_versions: List[int] = []
            tool_calls: List[Dict[str, Any]] = []
            env_reward: Optional[float] = None
            turns_executed = 0

            for _turn in range(max(1, int(max_turns))):
                remaining = int(max_completion_length) - len(traj_ids)
                if remaining <= 0:
                    break
                turn_ids, turn_lps, wver = self._generate_turn(
                    prompt_ids + traj_ids,
                    max_new_tokens=remaining,
                    sampling_params=sampling_params,
                )
                turns_executed += 1
                turn_versions.append(wver)
                if not turn_ids:
                    break

                turn_text = self._decode(turn_ids)
                parsed = parse_first_tool_call(turn_text)
                if parsed is None:
                    # Final assistant turn (no tool call)
                    traj_ids.extend(turn_ids[:remaining])
                    traj_lps.extend(turn_lps[:remaining])
                    traj_mask.extend([1.0] * min(len(turn_ids), remaining))
                    break

                tool_name, tool_args, raw_body, end_char = parsed
                kept_ids, kept_lps = _truncate_ids_to_char_offset(turn_ids, turn_lps, self._decode, end_char)
                kept_ids = kept_ids[:remaining]
                kept_lps = kept_lps[:remaining]
                traj_ids.extend(kept_ids)
                traj_lps.extend(kept_lps)
                traj_mask.extend([1.0] * len(kept_ids))

                # Dispatch tool call to external containerized harness (TT slot is completely free!)
                step_resp = self.harness.step(
                    session_id,
                    tool_name=tool_name,
                    arguments=tool_args,
                    raw_call=raw_body,
                )
                obs = str(step_resp.get("observation", ""))
                if step_resp.get("reward") is not None:
                    env_reward = float(step_resp["reward"])
                tool_calls.append(
                    {
                        "turn": turns_executed,
                        "tool_name": tool_name,
                        "arguments": tool_args,
                        "observation": obs,
                        "error": step_resp.get("error"),
                        "latency_ms": step_resp.get("latency_ms"),
                    }
                )

                rem_after_asst = int(max_completion_length) - len(traj_ids)
                if rem_after_asst <= 0:
                    break
                obs_text = f"\n<tool_response>{obs}</tool_response>\n"
                env_ids = [int(t) for t in self._encode(obs_text)][:rem_after_asst]
                traj_ids.extend(env_ids)
                traj_lps.extend([0.0] * len(env_ids))
                traj_mask.extend([0.0] * len(env_ids))

                if bool(step_resp.get("done", False)):
                    break

            return {
                "output_ids": traj_ids,
                "logprobs": traj_lps,
                "loss_mask": traj_mask,
                "weight_version": min(turn_versions) if turn_versions else 0,
                "turn_weight_versions": turn_versions,
                "turns": turns_executed,
                "tool_calls": tool_calls,
                "env_reward": env_reward,
            }
        finally:
            if session_id is not None:
                try:
                    self.harness.close_session(session_id)
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to close harness session %s", session_id, exc_info=True)
            with self._lock:
                self._active_episodes -= 1
                self._cond.notify_all()


def make_orchestrator_handler(runtime: AgentOrchestratorRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            logger.debug("ORCH HTTP %s - " + fmt, self.address_string(), *args)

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
                        "inference_url": runtime.inference_url,
                        "harness_url": runtime.harness_url,
                        "paused": runtime.paused,
                        "active_episodes": runtime.active_episodes,
                    },
                )
            else:
                self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
                if self.path == "/v1/rollout/episode":
                    input_ids = body.get("input_ids")
                    if not isinstance(input_ids, list) or not input_ids:
                        self._send_json(400, {"error": "input_ids must be a non-empty list of ints"})
                        return
                    res = runtime.run_episode(
                        prompt_ids=[int(t) for t in input_ids],
                        sampling_params=dict(body.get("sampling_params") or {}),
                        env_id=str(body.get("env_id", "calc")),
                        max_turns=int(body.get("max_turns", 4)),
                        max_completion_length=int(body.get("max_completion_length", 256)),
                        metadata=body.get("metadata"),
                    )
                    self._send_json(200, res)
                    return
                if self.path == "/pause_episodes":
                    self._send_json(200, runtime.pause_episodes())
                    return
                if self.path == "/resume_episodes":
                    self._send_json(200, runtime.resume_episodes())
                    return
                self._send_json(404, {"error": f"unknown path {self.path}"})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                logger.exception("ORCH POST %s failed", self.path)
                self._send_json(500, {"error": str(exc)})

    return Handler


def start_orchestrator_server(
    *,
    inference_url: str,
    harness_url: str,
    encode_fn: Callable[[str], List[int]],
    decode_fn: Callable[[List[int]], str],
    host: str = "127.0.0.1",
    port: int = 0,
) -> Tuple[ThreadingHTTPServer, AgentOrchestratorRuntime]:
    runtime = AgentOrchestratorRuntime(
        inference_url=inference_url,
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
    )
    server = ThreadingHTTPServer((host, port), make_orchestrator_handler(runtime))
    return server, runtime


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("GRPO_LOGLEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    p = argparse.ArgumentParser(description="Inference-side multi-turn Agent Rollout Orchestrator")
    p.add_argument("--inference-url", required=True, help="Inference frontend URL (/generate or /v1/completions)")
    p.add_argument("--harness-url", required=True, help="Containerized agent harness HTTP URL")
    p.add_argument("--tokenizer", required=True, help="HuggingFace model/tokenizer path or repo id")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30500)
    args = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    server, _runtime = start_orchestrator_server(
        inference_url=args.inference_url,
        harness_url=args.harness_url,
        encode_fn=lambda text: tok.encode(text, add_special_tokens=False),
        decode_fn=lambda ids: tok.decode(ids, skip_special_tokens=False),
        host=args.host,
        port=args.port,
    )

    def _shutdown(signum, _frame):
        logger.info("Received signal %d, shutting down agent_orchestrator", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    logger.info(
        "[agent_orchestrator] listening on http://%s:%d (inference=%s, harness=%s)",
        args.host,
        args.port,
        args.inference_url,
        args.harness_url,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
