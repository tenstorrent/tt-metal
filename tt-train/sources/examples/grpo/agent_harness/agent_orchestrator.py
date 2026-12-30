#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Standalone inference-side multi-turn Agent Rollout Orchestrator for HTTP GRPO.

Runs with **zero ``ttml`` / ``ttnn`` dependency** (Python stdlib + optional
``transformers`` tokenizer on the inference host), sitting between
``HttpRolloutClient`` / ``AsyncHttpRolloutClient`` and:
  1. The serving frontend (SGLang ``POST /generate`` or OpenAI-compatible
     ``POST /v1/completions`` with RL vendor extensions) via token-in/token-out
     generation with exact sampler token IDs and per-token log-probs.
  2. An external containerized-style Agent Harness service
     (:mod:`.agent_harness`, K8s-pod-compatible ``/v1/sessions`` HTTP API).

Design guarantees:
  - **Zero TT chip stalling during tool I/O**: each turn completes its
    generation call and frees the TT decode slot before dispatching to the
    external harness.
  - **Zero retokenization drift**: accumulates raw ``output_ids`` across turns
    and formats tool observations via ``tokenizer.chat_template`` (tool role)
    when available (falling back to ``\\n<tool_response>...</tool_response>\\n``
    only when no chat template is configured), appending ``loss_mask=1.0`` for
    assistant tokens and ``loss_mask=0.0`` for tool-observation tokens.
  - **Per-turn weight-swap coordination**: ``POST /pause_episodes`` gates new
    model generation turns and drains only in-flight generation calls (not
    whole multi-turn episodes), keeping sync stalls bounded to one generation
    turn; ``POST /resume_episodes`` is idempotent and resumes admission.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .agent_harness import AgentHarnessClient
except ImportError:  # pragma: no cover - direct script execution
    from agent_harness import AgentHarnessClient

logger = logging.getLogger("agent_orchestrator")

_VALID_PROTOCOLS = ("auto", "sglang", "openai")

_TOOL_CALL_RE = re.compile(
    r"<(?P<tag>tool_call|calc)>(?P<body>.*?)</(?P=tag)>",
    re.DOTALL,
)


def _direct_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_post_json(url: str, payload: Dict[str, Any], *, timeout_s: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _direct_opener().open(req, timeout=float(timeout_s)) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from POST {url}: {err_body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"POST {url} transport error: {exc}") from exc
    try:
        parsed = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"POST {url} returned invalid JSON: {text[:200]!r}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"POST {url} returned non-object JSON: {parsed!r}")
    return parsed


def _parse_int_not_bool(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise RuntimeError(f"Expected integer for {field_name}, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise RuntimeError(f"Expected integer for {field_name}, got {value!r}") from exc
    raise RuntimeError(f"Expected integer for {field_name}, got {value!r}")


def _parse_token_id(tok: Any) -> int:
    if isinstance(tok, bool):
        raise RuntimeError(f"Cannot parse bool as token id: {tok!r}")
    if isinstance(tok, int):
        return tok
    if isinstance(tok, str):
        s = tok.strip()
        try:
            return int(s.split(":", 1)[1]) if s.startswith("token_id:") else int(s)
        except ValueError as exc:
            raise RuntimeError(f"Cannot parse integer token id from {tok!r}") from exc
    raise RuntimeError(f"Cannot parse integer token id from {tok!r}")


def _generate_tokens(
    worker_url: str,
    input_ids: Sequence[int],
    sampling_params: Dict[str, Any],
    *,
    protocol: str = "auto",
    model_name: Optional[str] = None,
    timeout_s: float = 300.0,
) -> Tuple[List[int], List[float], int]:
    """Self-contained stdlib HTTP completion call (SGLang ``/generate`` or OpenAI ``/v1/completions``)."""
    base = str(worker_url).rstrip("/")
    if base.endswith("/v1/chat/completions"):
        raise ValueError(
            f"Unsupported worker_url={worker_url!r}: /v1/chat/completions is not supported; "
            "pass the service root URL or /v1/completions."
        )
    kind = str(protocol).lower().strip()
    if kind not in _VALID_PROTOCOLS:
        raise ValueError(f"Unsupported protocol={protocol!r}; expected one of {_VALID_PROTOCOLS}")
    resolved = (
        ("openai" if base.endswith("/v1/completions") or base.endswith("/v1") else "sglang") if kind == "auto" else kind
    )

    if resolved == "sglang":
        url = base if base.endswith("/generate") else f"{base}/generate"
        payload: Dict[str, Any] = {
            "input_ids": [int(t) for t in input_ids],
            "sampling_params": dict(sampling_params),
            "return_logprob": True,
            "stream": False,
        }
        resp = _http_post_json(url, payload, timeout_s=timeout_s)
        if "output_ids" not in resp or not isinstance(resp["output_ids"], list):
            raise RuntimeError(f"/generate response missing list field 'output_ids': {resp!r}")
        output_ids = [_parse_int_not_bool(t, field_name="output_ids[]") for t in resp["output_ids"]]
        meta = resp.get("meta_info") or {}
        if not isinstance(meta, dict):
            raise RuntimeError(f"/generate response 'meta_info' must be a dict, got {type(meta).__name__}")
        raw_lps = meta.get("output_token_logprobs")
        if not isinstance(raw_lps, list) or len(raw_lps) != len(output_ids):
            raise RuntimeError(f"/generate logprobs missing or length mismatch: {resp!r}")
        logprobs: List[float] = []
        for idx, item in enumerate(raw_lps):
            if isinstance(item, (list, tuple)):
                if len(item) < 1 or item[0] is None or isinstance(item[0], bool):
                    raise RuntimeError(f"/generate invalid logprob entry at index {idx}: {item!r}")
                if len(item) >= 2 and item[1] is not None:
                    tok_id = _parse_int_not_bool(item[1], field_name=f"output_token_logprobs[{idx}][1]")
                    if tok_id != output_ids[idx]:
                        raise RuntimeError(f"/generate token_id mismatch at index {idx}: {tok_id} != {output_ids[idx]}")
                logprobs.append(float(item[0]))
            else:
                if item is None or isinstance(item, bool):
                    raise RuntimeError(f"/generate invalid scalar logprob at index {idx}: {item!r}")
                logprobs.append(float(item))
        raw_ver = meta.get("weight_version")
        if raw_ver is None:
            raw_ver = resp.get("weight_version")
        version = _parse_int_not_bool(raw_ver, field_name="meta_info.weight_version")
        return output_ids, logprobs, version

    # OpenAI-compatible `/v1/completions` with RL vendor extensions.
    if base.endswith("/v1/completions"):
        url = base
    elif base.endswith("/v1"):
        url = f"{base}/completions"
    else:
        url = f"{base}/v1/completions"
    max_tokens = int(sampling_params.get("max_new_tokens", sampling_params.get("max_tokens", 128)))
    payload = {
        "model": model_name or "policy",
        "prompt": [int(t) for t in input_ids],
        "max_tokens": max_tokens,
        "temperature": float(sampling_params.get("temperature", 1.0)),
        "top_p": float(sampling_params.get("top_p", 1.0)),
        "n": int(sampling_params.get("n", 1)),
        "logprobs": 1,
        "stream": False,
        "return_tokens_as_token_ids": True,
        "nvext": {
            "return_tokens_as_token_ids": True,
            "return_weight_version": True,
            "extra_fields": ["engine_data"],
        },
    }
    if "top_k" in sampling_params and sampling_params["top_k"] is not None:
        payload["top_k"] = int(sampling_params["top_k"])
    resp = _http_post_json(url, payload, timeout_s=timeout_s)
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"/v1/completions response missing choices[0]: {resp!r}")
    choice = choices[0]
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        raise RuntimeError(f"/v1/completions response missing choices[0].logprobs: {resp!r}")
    if isinstance(choice.get("token_ids"), list):
        output_ids = [_parse_int_not_bool(t, field_name="token_ids[]") for t in choice["token_ids"]]
    elif isinstance(lp_obj.get("token_ids"), list):
        output_ids = [_parse_int_not_bool(t, field_name="logprobs.token_ids[]") for t in lp_obj["token_ids"]]
    elif isinstance(lp_obj.get("tokens"), list):
        output_ids = [_parse_token_id(t) for t in lp_obj["tokens"]]
    else:
        raise RuntimeError(f"/v1/completions response missing token IDs: {resp!r}")
    raw_token_lps = lp_obj.get("token_logprobs")
    if not isinstance(raw_token_lps, list) or len(raw_token_lps) != len(output_ids):
        raise RuntimeError(f"/v1/completions token_logprobs missing or length mismatch: {resp!r}")
    logprobs = [float(x) for x in raw_token_lps]

    meta = resp.get("meta_info") if isinstance(resp.get("meta_info"), dict) else {}
    nvext = resp.get("nvext") if isinstance(resp.get("nvext"), dict) else choice.get("nvext")
    nvext = nvext if isinstance(nvext, dict) else {}
    engine_data = nvext.get("engine_data") if isinstance(nvext.get("engine_data"), dict) else resp.get("engine_data")
    engine_data = engine_data if isinstance(engine_data, dict) else {}
    rl_meta = engine_data.get("rl") if isinstance(engine_data.get("rl"), dict) else {}
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    raw_ver = None
    for container in (rl_meta, nvext, choice, meta, usage, resp):
        if container.get("weight_version") is not None:
            raw_ver = container["weight_version"]
            break
    version = _parse_int_not_bool(raw_ver, field_name="weight_version")
    return output_ids, logprobs, version


def format_tool_observation_text(
    obs: str,
    *,
    tool_name: str = "tool",
    tokenizer: Optional[Any] = None,
) -> str:
    """Format a tool observation using ``tokenizer.chat_template`` (tool role) when present.

    Falls back to ``\\n<tool_response>...</tool_response>\\n`` only when no chat
    template is configured on ``tokenizer``.
    """
    if (
        tokenizer is not None
        and getattr(tokenizer, "chat_template", None)
        and hasattr(tokenizer, "apply_chat_template")
    ):
        call = {"type": "function", "function": {"name": tool_name, "arguments": {}}}
        turn = [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ]
        try:
            prefix = tokenizer.apply_chat_template(turn, tokenize=False)
            full = tokenizer.apply_chat_template(
                turn + [{"role": "tool", "name": tool_name, "content": obs}],
                add_generation_prompt=True,
                tokenize=False,
            )
            if isinstance(prefix, str) and isinstance(full, str) and full.startswith(prefix):
                return full[len(prefix) :]
        except Exception:  # noqa: BLE001
            simple_turn = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "x"}]
            prefix = tokenizer.apply_chat_template(simple_turn, tokenize=False)
            full = tokenizer.apply_chat_template(
                simple_turn + [{"role": "tool", "name": tool_name, "content": obs}],
                add_generation_prompt=True,
                tokenize=False,
            )
            if isinstance(prefix, str) and isinstance(full, str) and full.startswith(prefix):
                return full[len(prefix) :]
    return f"\n<tool_response>{obs}</tool_response>\n"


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
        tokenizer: Optional[Any] = None,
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
        self._tokenizer = tokenizer
        self._request_timeout_s = float(request_timeout_s)
        self._protocol = protocol
        self._model_name = model_name

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._paused = False
        self._active_episodes = 0
        self._active_generations = 0

    @property
    def active_episodes(self) -> int:
        with self._lock:
            return self._active_episodes

    @property
    def active_generations(self) -> int:
        with self._lock:
            return self._active_generations

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause_episodes(self) -> Dict[str, Any]:
        """Gate new model generation turns and drain only currently in-flight generation calls."""
        t0 = time.perf_counter()
        with self._lock:
            self._paused = True
            while self._paused and self._active_generations > 0:
                self._cond.wait(timeout=0.05)
            remaining_gen = self._active_generations
            remaining_ep = self._active_episodes
        return {
            "status": "ok",
            "drain_s": time.perf_counter() - t0,
            "active_generations": remaining_gen,
            "active_episodes": remaining_ep,
        }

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
        with self._lock:
            while self._paused:
                self._cond.wait(timeout=0.05)
            self._active_generations += 1
        try:
            return _generate_tokens(
                self.inference_url,
                input_ids,
                sp,
                protocol=self._protocol,
                model_name=self._model_name,
                timeout_s=self._request_timeout_s,
            )
        finally:
            with self._lock:
                self._active_generations -= 1
                self._cond.notify_all()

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
                obs_text = format_tool_observation_text(obs, tool_name=tool_name, tokenizer=self._tokenizer)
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
                        "active_generations": runtime.active_generations,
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
    tokenizer: Optional[Any] = None,
    host: str = "127.0.0.1",
    port: int = 0,
) -> Tuple[ThreadingHTTPServer, AgentOrchestratorRuntime]:
    runtime = AgentOrchestratorRuntime(
        inference_url=inference_url,
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
        tokenizer=tokenizer,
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
        tokenizer=tok,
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
