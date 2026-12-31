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
import math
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

_COMMON_EOT_TOKENS = ("<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "</s>", "<|endoftext|>")
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)

_TOOL_CALL_RE = re.compile(
    r"<(?P<tag>tool_call|calc)>(?P<body>.*?)</(?P=tag)>",
    re.DOTALL,
)


def _candidate_eot_tokens(tokenizer: Optional[Any]) -> List[str]:
    cands: List[str] = []
    if tokenizer is not None:
        eos = getattr(tokenizer, "eos_token", None)
        if isinstance(eos, str) and eos:
            cands.append(eos)
    for tok in _COMMON_EOT_TOKENS:
        if tok not in cands:
            cands.append(tok)
    return cands


def _parse_optional_reward(value: Any, *, field_name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"Expected finite float or None for {field_name}, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise RuntimeError(f"Expected finite float for {field_name}, got {value!r}")
    return out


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
) -> Tuple[List[int], List[float], int, List[float]]:
    """Self-contained stdlib HTTP completion call (SGLang ``/generate`` or OpenAI ``/v1/completions``).

    Returns ``(output_ids, logprobs, weight_version, loss_mask)``. Tokens whose
    serving backend returns ``null`` for their logprob (forced or rewritten
    non-sampled tokens) are mapped to ``(logprob=0.0, loss_mask=0.0)``; sampled
    tokens receive ``loss_mask=1.0``.
    """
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
        loss_mask: List[float] = []
        for idx, item in enumerate(raw_lps):
            if isinstance(item, (list, tuple)):
                if len(item) < 1 or isinstance(item[0], bool):
                    raise RuntimeError(f"/generate invalid logprob entry at index {idx}: {item!r}")
                if len(item) >= 2 and item[1] is not None:
                    tok_id = _parse_int_not_bool(item[1], field_name=f"output_token_logprobs[{idx}][1]")
                    if tok_id != output_ids[idx]:
                        raise RuntimeError(f"/generate token_id mismatch at index {idx}: {tok_id} != {output_ids[idx]}")
                if item[0] is None:
                    logprobs.append(0.0)
                    loss_mask.append(0.0)
                else:
                    logprobs.append(float(item[0]))
                    loss_mask.append(1.0)
            else:
                if isinstance(item, bool):
                    raise RuntimeError(f"/generate invalid scalar logprob at index {idx}: {item!r}")
                if item is None:
                    logprobs.append(0.0)
                    loss_mask.append(0.0)
                else:
                    logprobs.append(float(item))
                    loss_mask.append(1.0)
        raw_ver = meta.get("weight_version")
        if raw_ver is None:
            raw_ver = resp.get("weight_version")
        version = _parse_int_not_bool(raw_ver, field_name="meta_info.weight_version")
        return output_ids, logprobs, version, loss_mask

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
    if sampling_params.get("stop"):
        payload["stop"] = list(sampling_params["stop"])
    if sampling_params.get("stop_token_ids"):
        payload["stop_token_ids"] = [int(t) for t in sampling_params["stop_token_ids"]]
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
    logprobs = []
    loss_mask = []
    for idx, x in enumerate(raw_token_lps):
        if isinstance(x, bool):
            raise RuntimeError(f"/v1/completions invalid logprob at index {idx}: {x!r}")
        if x is None:
            logprobs.append(0.0)
            loss_mask.append(0.0)
        else:
            logprobs.append(float(x))
            loss_mask.append(1.0)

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
    return output_ids, logprobs, version, loss_mask


def format_tool_observation_text(
    obs: str,
    *,
    tool_name: str = "tool",
    tokenizer: Optional[Any] = None,
    include_assistant_eot: bool = False,
) -> str:
    """Format a tool observation using ``tokenizer.chat_template`` (tool role) when present.

    When ``include_assistant_eot`` is ``True`` (e.g. when the model's turn was
    truncated right after ``</tool_call>`` before emitting an assistant EOT
    token), prefixes the assistant turn's closing EOT token before the tool
    header so the resulting sequence stays aligned with the chat template.

    Falls back to ``\\n<tool_response>...</tool_response>\\n`` when no usable
    chat template is configured or the template rejects/ignores ``role="tool"``.
    """
    if (
        tokenizer is not None
        and getattr(tokenizer, "chat_template", None)
        and hasattr(tokenizer, "apply_chat_template")
    ):
        call = {"type": "function", "function": {"name": tool_name, "arguments": {}}}
        candidate_turns = (
            # Non-empty <think> block matches Qwen3's template whether followed by a tool message or not.
            [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "<think>\nr\n</think>\n\n", "tool_calls": [call]},
            ],
            [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "x"},
            ],
        )
        eot_candidates = _candidate_eot_tokens(tokenizer)
        for turn in candidate_turns:
            try:
                prefix = tokenizer.apply_chat_template(turn, tokenize=False)
                full = tokenizer.apply_chat_template(
                    turn + [{"role": "tool", "name": tool_name, "content": obs}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
            except Exception:  # noqa: BLE001
                continue
            if not (isinstance(prefix, str) and isinstance(full, str) and full.startswith(prefix)):
                continue
            raw_suffix = full[len(prefix) :]
            if obs:
                if obs not in raw_suffix and json.dumps(obs) not in raw_suffix:
                    continue
            else:
                probe = "__OBS_PROBE__"
                try:
                    full_probe = tokenizer.apply_chat_template(
                        turn + [{"role": "tool", "name": tool_name, "content": probe}],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                except Exception:  # noqa: BLE001
                    continue
                if not (isinstance(full_probe, str) and full_probe.startswith(prefix)):
                    continue
                probe_suffix = full_probe[len(prefix) :]
                if probe not in probe_suffix and json.dumps(probe) not in probe_suffix:
                    continue

            stripped = prefix.rstrip()
            matched_eot = ""
            for cand in eot_candidates:
                if stripped.endswith(cand):
                    matched_eot = cand
                    break
            if matched_eot:
                if include_assistant_eot:
                    return full[len(stripped) - len(matched_eot) :]
                return full[len(stripped) :]
            return raw_suffix
    return f"\n<tool_response>{obs}</tool_response>\n"


def parse_first_tool_call(text: str) -> Optional[Tuple[str, Dict[str, Any], str, int]]:
    """Extract the first ``<tool_call>...</tool_call>`` or ``<calc>...</calc>`` span outside ``<think>...</think>``.

    Returns ``(tool_name, arguments, raw_body, end_char_idx)`` or ``None``.
    """
    searchable = text
    close_pos = searchable.find("</think>")
    open_pos = searchable.find("<think>")
    if close_pos != -1 and (open_pos == -1 or close_pos < open_pos):
        # Prompt already opened <think>; mask everything through the first </think>.
        end_close = close_pos + len("</think>")
        searchable = (" " * end_close) + searchable[end_close:]
    searchable = _THINK_BLOCK_RE.sub(lambda m: " " * len(m.group(0)), searchable)

    m = _TOOL_CALL_RE.search(searchable)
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
    loss_mask: List[float],
    decode_fn: Callable[[List[int]], str],
    target_char_end: int,
) -> Tuple[List[int], List[float], List[float]]:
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
    return token_ids[:best], logprobs[:best], loss_mask[:best]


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

    def pause_episodes(self, *, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """Gate new model generation turns and drain only currently in-flight generation calls."""
        if timeout_s is None:
            effective_timeout = self._request_timeout_s
        else:
            if (
                isinstance(timeout_s, bool)
                or not isinstance(timeout_s, (int, float))
                or not math.isfinite(float(timeout_s))
                or float(timeout_s) <= 0
            ):
                raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
            effective_timeout = float(timeout_s)

        t0 = time.perf_counter()
        deadline = t0 + effective_timeout
        with self._lock:
            self._paused = True
            while self._paused and self._active_generations > 0:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(0.05, remaining))
            paused_now = self._paused
            remaining_gen = self._active_generations
            remaining_ep = self._active_episodes
        drain_s = time.perf_counter() - t0
        if not paused_now:
            return {
                "status": "interrupted",
                "error": "pause_episodes was interrupted by concurrent resume_episodes before drain completed",
                "drain_s": drain_s,
                "active_generations": remaining_gen,
                "active_episodes": remaining_ep,
            }
        if remaining_gen > 0:
            return {
                "status": "timeout",
                "error": f"pause_episodes timed out after {effective_timeout:.3f}s with {remaining_gen} active generation(s)",
                "drain_s": drain_s,
                "active_generations": remaining_gen,
                "active_episodes": remaining_ep,
            }
        return {
            "status": "ok",
            "drain_s": drain_s,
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
    ) -> Tuple[List[int], List[float], int, List[float]]:
        sp = dict(sampling_params)
        sp["max_new_tokens"] = int(max_new_tokens)
        sp["n"] = 1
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
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError(f"max_turns must be an int >= 1, got {max_turns!r}")
        if (
            isinstance(max_completion_length, bool)
            or not isinstance(max_completion_length, int)
            or max_completion_length < 1
        ):
            raise ValueError(f"max_completion_length must be an int >= 1, got {max_completion_length!r}")

        with self._lock:
            self._active_episodes += 1

        session_id: Optional[str] = None
        try:
            sess = self.harness.create_session(env_id=env_id, metadata=metadata)
            session_id = str(sess["session_id"])
            produces_reward = bool(sess.get("produces_reward", False))

            traj_ids: List[int] = []
            traj_lps: List[float] = []
            traj_mask: List[float] = []
            turn_versions: List[int] = []
            tool_calls: List[Dict[str, Any]] = []
            env_reward: Optional[float] = None
            turns_executed = 0
            eot_candidates = _candidate_eot_tokens(self._tokenizer)

            for _turn in range(max_turns):
                remaining = max_completion_length - len(traj_ids)
                if remaining <= 0:
                    break
                turn_ids, turn_lps, wver, turn_mask = self._generate_turn(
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
                    traj_mask.extend(turn_mask[:remaining])
                    break

                tool_name, tool_args, raw_body, end_char = parsed
                # Preserve an immediately following assistant EOT token (e.g. <|im_end|> / <|eot_id|>)
                # when emitted by the model so it keeps its real logprob and loss_mask.
                matched_eot = ""
                truncate_char_end = end_char
                tail = turn_text[end_char:]
                tail_stripped = tail.lstrip()
                leading_ws = len(tail) - len(tail_stripped)
                for eot in eot_candidates:
                    if tail_stripped.startswith(eot):
                        matched_eot = eot
                        truncate_char_end = end_char + leading_ws + len(eot)
                        break

                kept_ids, kept_lps, kept_mask = _truncate_ids_to_char_offset(
                    turn_ids, turn_lps, turn_mask, self._decode, truncate_char_end
                )
                if len(kept_ids) > remaining:
                    kept_ids = kept_ids[:remaining]
                    kept_lps = kept_lps[:remaining]
                    kept_mask = kept_mask[:remaining]
                    assistant_has_eot = bool(matched_eot) and self._decode(kept_ids).rstrip().endswith(matched_eot)
                else:
                    assistant_has_eot = bool(matched_eot)
                traj_ids.extend(kept_ids)
                traj_lps.extend(kept_lps)
                traj_mask.extend(kept_mask)

                # Dispatch tool call to external containerized harness (TT slot is completely free!)
                step_resp = self.harness.step(
                    session_id,
                    tool_name=tool_name,
                    arguments=tool_args,
                    raw_call=raw_body,
                )
                obs = str(step_resp.get("observation", ""))
                step_rw = _parse_optional_reward(step_resp.get("reward"), field_name="step.reward")
                if step_rw is not None:
                    env_reward = step_rw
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

                rem_after_asst = max_completion_length - len(traj_ids)
                if rem_after_asst <= 0:
                    break
                obs_text = format_tool_observation_text(
                    obs,
                    tool_name=tool_name,
                    tokenizer=self._tokenizer,
                    include_assistant_eot=not assistant_has_eot,
                )
                env_ids = [int(t) for t in self._encode(obs_text)][:rem_after_asst]
                traj_ids.extend(env_ids)
                traj_lps.extend([0.0] * len(env_ids))
                traj_mask.extend([0.0] * len(env_ids))

                if bool(step_resp.get("done", False)):
                    break

            # Close the harness session before returning so reward-producing environments can
            # score every episode at session termination (including 0-tool-call episodes).
            close_resp = self.harness.close_session(session_id)
            session_id = None
            close_rw = _parse_optional_reward(close_resp.get("reward"), field_name="close_session.reward")
            if close_rw is not None:
                env_reward = close_rw
            elif produces_reward and env_reward is None:
                env_reward = 0.0

            if not turn_versions:
                raise RuntimeError("Episode executed zero generation turns; cannot determine weight_version")

            return {
                "output_ids": traj_ids,
                "logprobs": traj_lps,
                "loss_mask": traj_mask,
                "weight_version": min(turn_versions),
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
                    if (
                        not isinstance(input_ids, list)
                        or not input_ids
                        or any(isinstance(t, bool) or not isinstance(t, int) for t in input_ids)
                    ):
                        self._send_json(400, {"error": "input_ids must be a non-empty list of ints"})
                        return
                    raw_max_turns = body.get("max_turns", 4)
                    raw_max_comp = body.get("max_completion_length", 256)
                    res = runtime.run_episode(
                        prompt_ids=list(input_ids),
                        sampling_params=dict(body.get("sampling_params") or {}),
                        env_id=str(body.get("env_id", "calc")),
                        max_turns=raw_max_turns,
                        max_completion_length=raw_max_comp,
                        metadata=body.get("metadata"),
                    )
                    self._send_json(200, res)
                    return
                if self.path == "/pause_episodes":
                    res = runtime.pause_episodes(timeout_s=body.get("timeout_s"))
                    status = res.get("status")
                    code = 200 if status == "ok" else (409 if status == "interrupted" else (504 if status == "timeout" else 500))
                    self._send_json(code, res)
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
    protocol: str = "auto",
    model_name: Optional[str] = None,
    request_timeout_s: float = 600.0,
    harness_timeout_s: float = 30.0,
    host: str = "127.0.0.1",
    port: int = 0,
) -> Tuple[ThreadingHTTPServer, AgentOrchestratorRuntime]:
    runtime = AgentOrchestratorRuntime(
        inference_url=inference_url,
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
        tokenizer=tokenizer,
        protocol=protocol,
        model_name=model_name,
        request_timeout_s=request_timeout_s,
        harness_timeout_s=harness_timeout_s,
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
    p.add_argument(
        "--protocol",
        default="auto",
        choices=_VALID_PROTOCOLS,
        help="Inference HTTP protocol ('auto', 'sglang', or 'openai')",
    )
    p.add_argument(
        "--model-name",
        default=None,
        help="Served model name for OpenAI /v1/completions requests (defaults to --tokenizer if omitted)",
    )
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
        protocol=args.protocol,
        model_name=args.model_name or args.tokenizer,
        host=args.host,
        port=args.port,
    )

    def _shutdown(signum, _frame):
        logger.info("Received signal %d, shutting down agent_orchestrator", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    logger.info(
        "[agent_orchestrator] listening on http://%s:%d (inference=%s, protocol=%s, model=%s, harness=%s)",
        args.host,
        args.port,
        args.inference_url,
        args.protocol,
        args.model_name or args.tokenizer,
        args.harness_url,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
