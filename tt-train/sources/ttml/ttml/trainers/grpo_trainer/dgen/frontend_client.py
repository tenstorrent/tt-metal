# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Serving-stack-agnostic rollout generation HTTP helpers for disaggregated GRPO.

Supports both serving frontends identically so the trainer and multi-turn
agent orchestrator remain decoupled from the inference frontend:

* ``"sglang"`` — SGLang-compatible ``POST /generate``.
* ``"dynamo"`` — NVIDIA Dynamo / ``tt-d-gen`` OpenAI-compatible ``POST /v1/completions``
  (e.g. disaggregated ``meta-llama/Llama-3.1-8B-Instruct`` with ``tt-metal``
  ``llama_3p1_8b_d_p`` prefill and ``tt-blaze`` ``llama_3p1_8b`` reload decode),
  accepting raw integer token IDs and returning per-token logprobs + ``weight_version``.
* ``"auto"`` — Infers ``"dynamo"`` when the URL ends with ``/v1/completions``
  (or ``/v1``), otherwise ``"sglang"``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .http_client import http_json

VALID_FRONTEND_KINDS = ("auto", "sglang", "dynamo")


def resolve_frontend_kind(worker_url: str, frontend_kind: str = "sglang") -> str:
    kind = str(frontend_kind).lower().strip()
    if kind not in VALID_FRONTEND_KINDS:
        raise ValueError(f"Unsupported frontend_kind={frontend_kind!r}; expected one of {VALID_FRONTEND_KINDS}")
    if kind != "auto":
        return kind
    trimmed = worker_url.rstrip("/")
    if trimmed.endswith("/v1/completions") or trimmed.endswith("/v1"):
        return "dynamo"
    return "sglang"


def build_generate_endpoint_and_payload(
    worker_url: str,
    input_ids: Sequence[int],
    sampling_params: Dict[str, Any],
    *,
    frontend_kind: str = "sglang",
    frontend_model: Optional[str] = None,
) -> Tuple[str, Dict[str, Any], str]:
    """Build ``(url, json_payload, resolved_kind)`` for SGLang or Dynamo."""
    resolved = resolve_frontend_kind(worker_url, frontend_kind)
    base = worker_url.rstrip("/")

    if resolved == "sglang":
        url = base if base.endswith("/generate") else f"{base}/generate"
        payload = {
            "input_ids": [int(t) for t in input_ids],
            "sampling_params": dict(sampling_params),
            "return_logprob": True,
            "stream": False,
        }
        return url, payload, resolved

    # Dynamo OpenAI-compatible `/v1/completions` accepts integer token-ID prompts
    # directly (`prompt: list[int]`) so there is zero retokenization drift.
    if base.endswith("/v1/completions"):
        url = base
    elif base.endswith("/v1"):
        url = f"{base}/completions"
    else:
        url = f"{base}/v1/completions"

    max_tokens = int(sampling_params.get("max_new_tokens", sampling_params.get("max_tokens", 128)))
    payload = {
        "model": frontend_model or "tt-dgen-policy",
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
    return url, payload, resolved


def _parse_token_id_entry(tok: Any) -> int:
    if isinstance(tok, int):
        return int(tok)
    if isinstance(tok, str):
        s = tok.strip()
        if s.startswith("token_id:"):
            return int(s.split(":", 1)[1])
        return int(s)
    raise RuntimeError(f"Cannot parse integer token id from Dynamo response entry: {tok!r}")


def parse_generate_response(
    resp: Dict[str, Any],
    *,
    frontend_kind: str = "sglang",
) -> Tuple[List[int], List[float], int]:
    """Parse an SGLang or Dynamo completion response into ``(output_ids, logprobs, weight_version)``.

    Raises :class:`RuntimeError` if logprobs or ``weight_version`` are missing.
    """
    if frontend_kind == "sglang" or "output_ids" in resp:
        output_ids = [int(t) for t in resp.get("output_ids", [])]
        meta = resp.get("meta_info", {}) or {}
        raw_lps = meta.get("output_token_logprobs")
        if raw_lps is None:
            raw_lps = resp.get("logprobs")
        if raw_lps is None:
            raise RuntimeError(
                "SGLang /generate response missing meta_info.output_token_logprobs; "
                "ensure return_logprob=True is enabled on the rollout worker."
            )
        logprobs: List[float] = []
        for entry in raw_lps:
            if isinstance(entry, (list, tuple)) and len(entry) >= 1:
                logprobs.append(float(entry[0]))
            else:
                logprobs.append(float(entry))
        if len(logprobs) != len(output_ids):
            raise RuntimeError(
                f"SGLang /generate response length mismatch: len(output_ids)={len(output_ids)} != "
                f"len(logprobs)={len(logprobs)}"
            )
        version = meta.get("weight_version", resp.get("weight_version"))
        if version is None:
            raise RuntimeError(f"SGLang /generate response missing meta_info.weight_version: {resp!r}")
        return output_ids, logprobs, int(version)

    # Dynamo / OpenAI `/v1/completions` response format
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"Dynamo completion response missing 'choices': {resp!r}")
    choice = choices[0] or {}
    lp_obj = choice.get("logprobs") or {}

    raw_token_ids = choice.get("token_ids") or lp_obj.get("token_ids")
    if raw_token_ids is None:
        raw_tokens = lp_obj.get("tokens")
        if raw_tokens is None:
            raise RuntimeError(
                "Dynamo completion response missing token_ids and logprobs.tokens; "
                "ensure nvext.return_tokens_as_token_ids=True is supported."
            )
        output_ids = [_parse_token_id_entry(t) for t in raw_tokens]
    else:
        output_ids = [int(t) for t in raw_token_ids]

    raw_token_lps = lp_obj.get("token_logprobs")
    if raw_token_lps is None:
        raise RuntimeError(
            "Dynamo completion response missing choices[0].logprobs.token_logprobs; "
            "ensure logprobs=1 is supported by the Dynamo decode engine."
        )
    logprobs = [float(x) for x in raw_token_lps]
    if len(logprobs) != len(output_ids):
        raise RuntimeError(
            f"Dynamo completion length mismatch: len(output_ids)={len(output_ids)} != " f"len(logprobs)={len(logprobs)}"
        )

    meta = resp.get("meta_info") or {}
    nvext = resp.get("nvext") or choice.get("nvext") or {}
    engine_data = nvext.get("engine_data") or resp.get("engine_data") or {}
    rl_meta = engine_data.get("rl") if isinstance(engine_data, dict) else {}
    if not isinstance(rl_meta, dict):
        rl_meta = {}
    usage = resp.get("usage") or {}
    version = rl_meta.get(
        "weight_version",
        nvext.get(
            "weight_version",
            choice.get(
                "weight_version",
                meta.get("weight_version", usage.get("weight_version", resp.get("weight_version"))),
            ),
        ),
    )
    if version is None:
        raise RuntimeError(f"Dynamo completion response missing weight_version: {resp!r}")
    return output_ids, logprobs, int(version)


def generate_tokens(
    worker_url: str,
    input_ids: Sequence[int],
    sampling_params: Dict[str, Any],
    *,
    frontend_kind: str = "sglang",
    frontend_model: Optional[str] = None,
    timeout_s: float = 300.0,
) -> Tuple[List[int], List[float], int]:
    """Call either SGLang ``/generate`` or Dynamo ``/v1/completions`` and return normalized results."""
    url, payload, resolved = build_generate_endpoint_and_payload(
        worker_url,
        input_ids,
        sampling_params,
        frontend_kind=frontend_kind,
        frontend_model=frontend_model,
    )
    resp = http_json(url, payload, method="POST", timeout_s=timeout_s)
    return parse_generate_response(resp, frontend_kind=resolved)
