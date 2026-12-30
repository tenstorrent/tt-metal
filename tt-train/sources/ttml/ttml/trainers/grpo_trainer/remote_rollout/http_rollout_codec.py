# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Serving-stack-agnostic HTTP generation codec for remote GRPO rollouts.

Translates token-ID prompts and sampling parameters into HTTP request/response
payloads for supported inference frontends without coupling the rollout client
to a single serving stack:

* ``"sglang"`` — ``POST /generate`` returning ``output_ids`` and
  ``meta_info.{output_token_logprobs, weight_version}``.
* ``"openai"`` — OpenAI-compatible ``POST /v1/completions`` accepting integer
  token-ID prompts (``prompt: list[int]``) and returning token IDs, per-token
  logprobs, and ``weight_version``. Note: a stock OpenAI ``/v1/completions``
  server does **not** return integer token IDs or ``weight_version``; this
  protocol requires a serving backend that implements the RL vendor extensions
  (``return_tokens_as_token_ids=True`` and ``weight_version`` reported in
  ``nvext.engine_data.rl.weight_version``, ``nvext.weight_version``,
  ``choices[0].weight_version``, ``meta_info.weight_version``,
  ``usage.weight_version``, or top-level ``weight_version``).
* ``"auto"`` — Infers ``"openai"`` when ``worker_url`` ends with
  ``/v1/completions`` or ``/v1``, otherwise ``"sglang"``. ``/v1/chat/completions``
  URLs are rejected because this codec sends token-ID prompts rather than chat
  messages.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .http_client import http_json

VALID_PROTOCOLS = ("auto", "sglang", "openai")

_GENERATION_ENDPOINT_SUFFIXES = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1",
    "/generate",
)


def service_root_url(url: str) -> str:
    """Strip a known generation endpoint suffix to recover the service root URL."""
    base = str(url).rstrip("/")
    for suffix in _GENERATION_ENDPOINT_SUFFIXES:
        if base.endswith(suffix):
            return base[: -len(suffix)].rstrip("/")
    return base


def resolve_protocol(worker_url: str, protocol: str = "auto") -> str:
    """Resolve ``protocol`` to ``"sglang"`` or ``"openai"``."""
    trimmed = str(worker_url).rstrip("/")
    if trimmed.endswith("/v1/chat/completions"):
        raise ValueError(
            f"Unsupported worker_url={worker_url!r}: /v1/chat/completions is not supported because "
            "this codec sends token-ID prompts to /generate or /v1/completions. "
            "Pass the service root URL or /v1/completions instead."
        )
    kind = str(protocol).lower().strip()
    if kind not in VALID_PROTOCOLS:
        raise ValueError(f"Unsupported protocol={protocol!r}; expected one of {VALID_PROTOCOLS}")
    if kind != "auto":
        return kind
    if trimmed.endswith("/v1/completions") or trimmed.endswith("/v1"):
        return "openai"
    return "sglang"


def build_generate_request(
    worker_url: str,
    input_ids: Sequence[int],
    sampling_params: Dict[str, Any],
    *,
    protocol: str = "auto",
    model_name: Optional[str] = None,
) -> Tuple[str, Dict[str, Any], str]:
    """Build ``(url, json_payload, resolved_protocol)`` for a single-sequence request."""
    resolved = resolve_protocol(worker_url, protocol)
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

    # OpenAI-compatible `/v1/completions` with integer token-ID prompts avoids retokenization drift.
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
    return url, payload, resolved


def _parse_int_not_bool(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise RuntimeError(f"Expected integer for {field_name}, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        try:
            return int(s)
        except ValueError as exc:
            raise RuntimeError(f"Expected integer for {field_name}, got {value!r}") from exc
    raise RuntimeError(f"Expected integer for {field_name}, got {value!r}")


def _parse_token_id_entry(tok: Any) -> int:
    if isinstance(tok, bool):
        raise RuntimeError(f"Cannot parse bool as token id: {tok!r}")
    if isinstance(tok, int):
        return tok
    if isinstance(tok, str):
        s = tok.strip()
        try:
            if s.startswith("token_id:"):
                return int(s.split(":", 1)[1])
            return int(s)
        except ValueError as exc:
            raise RuntimeError(
                f"Cannot parse integer token id from completion response entry {tok!r}; "
                "ensure return_tokens_as_token_ids=True is supported by the serving backend."
            ) from exc
    raise RuntimeError(
        f"Cannot parse integer token id from completion response entry {tok!r}; "
        "ensure return_tokens_as_token_ids=True is supported by the serving backend."
    )


def parse_generate_response_with_mask(
    resp: Dict[str, Any],
    *,
    protocol: str = "sglang",
) -> Tuple[List[int], List[float], int, Optional[List[float]]]:
    """Parse an HTTP completion response into ``(output_ids, logprobs, weight_version, loss_mask)``.

    Tokens whose serving backend returned ``null`` for their logprob (for
    example, forced or rewritten non-sampled tokens) are mapped to
    ``logprob=0.0`` with ``loss_mask=0.0`` so they are excluded from the policy
    gradient; sampled tokens receive ``loss_mask=1.0``. When every token has a
    valid logprob, ``loss_mask`` is ``None``.
    """
    return _parse_generate_response_impl(resp, protocol=protocol, mask_null_logprobs=True)


def parse_generate_response(
    resp: Dict[str, Any],
    *,
    protocol: str = "sglang",
) -> Tuple[List[int], List[float], int]:
    """Parse an HTTP completion response into ``(output_ids, logprobs, weight_version)``.

    Strictly validates required fields, token-ID alignment when logprob tuples
    carry token IDs, non-null logprobs, and non-null ``weight_version``.
    """
    output_ids, logprobs, version, _ = _parse_generate_response_impl(resp, protocol=protocol, mask_null_logprobs=False)
    return output_ids, logprobs, version


def _parse_generate_response_impl(
    resp: Dict[str, Any],
    *,
    protocol: str = "sglang",
    mask_null_logprobs: bool = False,
) -> Tuple[List[int], List[float], int, Optional[List[float]]]:
    if not isinstance(resp, dict):
        raise RuntimeError(f"Expected JSON object response, got {type(resp).__name__}")

    if protocol == "sglang":
        if "output_ids" not in resp or not isinstance(resp["output_ids"], list):
            raise RuntimeError(f"/generate response missing list field 'output_ids': {resp!r}")
        output_ids = [_parse_int_not_bool(t, field_name="output_ids[]") for t in resp["output_ids"]]

        meta = resp.get("meta_info")
        if meta is None:
            meta = {}
        if not isinstance(meta, dict):
            raise RuntimeError(f"/generate response 'meta_info' must be a JSON object, got {type(meta).__name__}")

        raw_lps = meta.get("output_token_logprobs")
        if not isinstance(raw_lps, list):
            raise RuntimeError(f"/generate response missing list field 'meta_info.output_token_logprobs': {resp!r}")
        if len(raw_lps) != len(output_ids):
            raise RuntimeError(f"/generate returned {len(raw_lps)} logprobs for {len(output_ids)} output_ids")

        logprobs: List[float] = []
        loss_mask: List[float] = []
        has_masked = False
        for idx, item in enumerate(raw_lps):
            if isinstance(item, (list, tuple)):
                if len(item) < 1 or isinstance(item[0], bool):
                    raise RuntimeError(f"/generate invalid logprob entry at index {idx}: {item!r}")
                if len(item) >= 2 and item[1] is not None:
                    tok_id = _parse_int_not_bool(item[1], field_name=f"output_token_logprobs[{idx}][1]")
                    if tok_id != output_ids[idx]:
                        raise RuntimeError(
                            f"/generate token_id mismatch at index {idx}: logprob token {tok_id} != output_ids[{idx}] {output_ids[idx]}"
                        )
                if item[0] is None:
                    if not mask_null_logprobs:
                        raise RuntimeError(
                            f"/generate received null logprob at token index {idx} "
                            "(forced or rewritten non-sampled token); cannot train on unmasked null logprobs"
                        )
                    logprobs.append(0.0)
                    loss_mask.append(0.0)
                    has_masked = True
                else:
                    logprobs.append(float(item[0]))
                    loss_mask.append(1.0)
            else:
                if isinstance(item, bool):
                    raise RuntimeError(f"/generate invalid scalar logprob at index {idx}: {item!r}")
                if item is None:
                    if not mask_null_logprobs:
                        raise RuntimeError(
                            f"/generate received null logprob at token index {idx} "
                            "(forced or rewritten non-sampled token); cannot train on unmasked null logprobs"
                        )
                    logprobs.append(0.0)
                    loss_mask.append(0.0)
                    has_masked = True
                else:
                    logprobs.append(float(item))
                    loss_mask.append(1.0)

        raw_ver = meta.get("weight_version")
        if raw_ver is None:
            raw_ver = resp.get("weight_version")
        version = _parse_int_not_bool(raw_ver, field_name="meta_info.weight_version")
        return output_ids, logprobs, version, (loss_mask if has_masked else None)

    # OpenAI-compatible `/v1/completions` response format
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"/v1/completions response missing non-empty list 'choices': {resp!r}")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise RuntimeError(f"/v1/completions response choices[0] must be an object, got {type(choice).__name__}")
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        raise RuntimeError(f"/v1/completions response missing object 'choices[0].logprobs': {resp!r}")

    token_id_sources: List[Tuple[str, List[int]]] = []
    if choice.get("token_ids") is not None:
        raw_choice_ids = choice["token_ids"]
        if not isinstance(raw_choice_ids, list):
            raise RuntimeError(
                f"/v1/completions response 'choices[0].token_ids' must be a list, got {type(raw_choice_ids).__name__}"
            )
        token_id_sources.append(
            ("choices[0].token_ids", [_parse_int_not_bool(t, field_name="token_ids[]") for t in raw_choice_ids])
        )
    if lp_obj.get("token_ids") is not None:
        raw_lp_ids = lp_obj["token_ids"]
        if not isinstance(raw_lp_ids, list):
            raise RuntimeError(
                f"/v1/completions response 'logprobs.token_ids' must be a list, got {type(raw_lp_ids).__name__}"
            )
        token_id_sources.append(
            ("logprobs.token_ids", [_parse_int_not_bool(t, field_name="logprobs.token_ids[]") for t in raw_lp_ids])
        )

    raw_tokens = lp_obj.get("tokens")
    if isinstance(raw_tokens, list):
        if not token_id_sources:
            token_id_sources.append(("logprobs.tokens", [_parse_token_id_entry(t) for t in raw_tokens]))
        elif raw_tokens and all(
            (isinstance(t, int) and not isinstance(t, bool))
            or (isinstance(t, str) and t.strip().startswith("token_id:"))
            for t in raw_tokens
        ):
            token_id_sources.append(("logprobs.tokens", [_parse_token_id_entry(t) for t in raw_tokens]))

    if not token_id_sources:
        raise RuntimeError(
            "/v1/completions response missing token_ids and logprobs.tokens; "
            "ensure return_tokens_as_token_ids=True is supported."
        )

    first_name, output_ids = token_id_sources[0]
    for other_name, other_ids in token_id_sources[1:]:
        if other_ids != output_ids:
            raise RuntimeError(
                f"/v1/completions contradictory token IDs between {first_name} ({output_ids[:8]}) "
                f"and {other_name} ({other_ids[:8]})"
            )

    raw_token_lps = lp_obj.get("token_logprobs")
    if not isinstance(raw_token_lps, list):
        raise RuntimeError(f"/v1/completions response missing list 'choices[0].logprobs.token_logprobs': {resp!r}")
    if len(raw_token_lps) != len(output_ids):
        raise RuntimeError(
            f"/v1/completions length mismatch: len(output_ids)={len(output_ids)} != len(logprobs)={len(raw_token_lps)}"
        )
    logprobs = []
    loss_mask = []
    has_masked = False
    for idx, x in enumerate(raw_token_lps):
        if isinstance(x, bool):
            raise RuntimeError(f"/v1/completions invalid logprob at index {idx}: {x!r}")
        if x is None:
            if not mask_null_logprobs:
                raise RuntimeError(
                    f"/v1/completions received null logprob at token index {idx} "
                    "(forced or rewritten non-sampled token); cannot train on unmasked null logprobs"
                )
            logprobs.append(0.0)
            loss_mask.append(0.0)
            has_masked = True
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
    if raw_ver is None:
        raise RuntimeError(
            "/v1/completions response missing 'weight_version'. Stock OpenAI-compatible servers do not "
            "include weight_version; the 'openai' protocol requires a backend implementing RL vendor "
            "extensions returning weight_version in nvext.engine_data.rl.weight_version, "
            "nvext.weight_version, choices[0].weight_version, meta_info.weight_version, "
            "usage.weight_version, or top-level weight_version."
        )
    version = _parse_int_not_bool(raw_ver, field_name="weight_version")
    return output_ids, logprobs, version, (loss_mask if has_masked else None)


def generate_tokens_with_mask(
    worker_url: str,
    input_ids: Sequence[int],
    sampling_params: Dict[str, Any],
    *,
    protocol: str = "auto",
    model_name: Optional[str] = None,
    timeout_s: float = 300.0,
) -> Tuple[List[int], List[float], int, Optional[List[float]]]:
    """Send one completion request and parse ``(output_ids, logprobs, weight_version, loss_mask)``."""
    url, payload, resolved = build_generate_request(
        worker_url,
        input_ids,
        sampling_params,
        protocol=protocol,
        model_name=model_name,
    )
    resp = http_json(url, payload, method="POST", timeout_s=timeout_s, strict_json=True)
    return parse_generate_response_with_mask(resp, protocol=resolved)


def generate_tokens(
    worker_url: str,
    input_ids: Sequence[int],
    sampling_params: Dict[str, Any],
    *,
    protocol: str = "auto",
    model_name: Optional[str] = None,
    timeout_s: float = 300.0,
) -> Tuple[List[int], List[float], int]:
    """Send one completion request and parse ``(output_ids, logprobs, weight_version)``."""
    url, payload, resolved = build_generate_request(
        worker_url,
        input_ids,
        sampling_params,
        protocol=protocol,
        model_name=model_name,
    )
    resp = http_json(url, payload, method="POST", timeout_s=timeout_s, strict_json=True)
    return parse_generate_response(resp, protocol=resolved)
