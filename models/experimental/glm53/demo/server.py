# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible HTTP server on the full GLM-5.3 traced decode pipeline.

The GLM-5.3 twin of ``deepseek_v41_flash/demo/server.py``'s HTTP surface, on the model
``tests/decode/test_full_model_decode_demo.py`` builds (:func:`build_decoder`: the same ``GLM53_*`` settings, by default
78 layers + the MTP head over 8 TP8 stages on two Galaxies). The model loads once and stays resident; a turn is the
prompt replayed through the traced decode step (the cache rows its conversation already has kept), then one step after
another, the token loop closed here, until a stop token, ``max_tokens``, a ``stop`` string, a cancel or a
lost client.

* ``GET    /v1/models``, ``GET /models``   -- the served model (:func:`model_record`)
* ``POST   /v1/chat/completions``           -- chat completions (``stream=true`` for SSE)
* ``POST   /v1/completions``                -- legacy completions (the prompt as one user message, as V4.1 does)
* ``POST   /v1/chat/completions/<id>/cancel`` -- stop one completion (also ``/v1/completions/<id>/cancel``; the
  ``id`` is the first streamed chunk's, also the ``X-Request-Id`` header)
* ``GET    /v1/sessions``                   -- conversations seen, and what each cache slot holds (extension)
* ``DELETE /v1/sessions/<user>``            -- forget one, freeing its cache slots (extension)
* ``POST   /v1/sessions/<user>/cancel``     -- stop every completion of ``user`` (extension)
* ``GET    /health``                        -- liveness
* ``GET    /metrics``                       -- counters in Prometheus' text format (:class:`Metrics`)

Requests: ``messages`` (string or text-part contents; assistant ``tool_calls`` and ``tool`` results as OpenAI sends
them), ``tools``, ``tool_choice`` (``auto`` / ``none``: nothing here can force a call, so the others are refused),
``max_tokens`` / ``max_completion_tokens``, ``ignore_eos`` (generate past the stop tokens, which are left out of the
text but counted, up to ``max_tokens`` or a full context), ``temperature`` (0: greedy), ``top_p``, ``top_k``, ``seed``
(the same seed and prompt give the same text, up to the device's own rounding), ``stop``, ``stream``,
``stream_options.include_usage``, ``user`` (the session key), ``reasoning_effort`` (``low`` / ``high`` / ``max``;
``minimal`` and ``medium`` map to the nearest, also read from ``chat_template_kwargs``) and ``thinking`` (``true`` /
``false`` or ``{"type": "enabled" | "disabled"}``; disabled closes the template's ``<think>`` at once, as an earlier
turn whose reasoning was cleared renders). Replies carry ``reasoning_content`` (the ``<think>`` block) apart from
``content``, ``tool_calls`` (``finish_reason`` ``tool_calls``) parsed from GLM's ``<tool_call>`` blocks, and DeepSeek's
``usage`` (``prompt_cache_hit_tokens``: prompt tokens already in the cache; ``prompt_cache_miss_tokens``: those fed this
turn).

What the GLM decode pipeline imposes on serving:

* One turn at a time, first come first served (a request waits, it is not refused), but several conversations in the
  cache (``--slots``). A turn that continues one of them feeds only its new messages; any other takes an empty slot, or
  the one unused longest.
* Sampling on device (``tt/decode/sampler.py``) among each chip's 32 likeliest tokens, 256 on a TP8 stage, so ``top_k``
  past 32 is approximate. The MTP head's drafts are greedy: the higher the temperature, the fewer are accepted.
* Prompt replay. A prompt is fed through the traced decode step, two tokens a step with the MTP verify step, not a
  prefill model; a long first prompt takes a while. A cancel stops it at the next step.
* Context. ``GLM53_MAX_SEQ`` (default 4096) rows a conversation, prompt and reply.
* Multi-host. Under ``tt-run`` (``demo/run_multihost_decode.sh --serve``) every rank builds its stages; rank 0 serves
  HTTP and closes the token loop; the others post their stages' part of the coming steps, a few ahead. Rank 0
  must drive the first and the last stage (the default layout wraps the pipeline around it).

Run (one Galaxy, as the demo test's settings say; with fewer than all layers the text is not meaningful)::

    GLM53_TP=8 GLM53_DECODE_LAYERS=78 GLM53_MODEL_STAGES=4 python -m models.experimental.glm53.demo.server

Two Galaxies::

    PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --serve

Settings (flags, or the environment, which ``tt-run`` forwards to every rank): ``--port`` / ``GLM53_SERVE_PORT`` (8000),
``--host`` / ``GLM53_SERVE_HOST`` (0.0.0.0), ``--max-new-tokens`` / ``GLM53_SERVE_MAX_TOKENS`` (the default and the cap
of ``max_tokens``; unset, a reply may fill the context), ``--ahead`` / ``GLM53_SERVE_AHEAD`` (steps the other ranks post
in advance, 8), ``--prompt-ahead`` / ``GLM53_SERVE_PROMPT_AHEAD`` (prompt steps in the pipeline at once: by default one
a stage, or 1 with the MoE servers, which have not been run with two requests at once), ``--slots`` /
``GLM53_SERVE_SLOTS`` (conversations in the cache, 4; 1 with the DFlash 2 drafter), ``--temperature`` /
``GLM53_SERVE_TEMPERATURE`` and ``--top-p`` / ``GLM53_SERVE_TOP_P`` (for requests that name none: the checkpoint's 1.0
and 0.95), ``--greedy`` / ``GLM53_SERVE_GREEDY=1`` (no sampler: every reply is the argmax), ``--reasoning-effort`` /
``GLM53_SERVE_EFFORT`` (the default effort; the template's own is ``max``), ``--model-id`` / ``GLM53_SERVE_MODEL_ID``
(``glm-5.3``).
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import itertools
import json
import os
import queue
import secrets
import signal
import socket
import struct
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from urllib.parse import unquote, urlparse

from loguru import logger

from models.experimental.glm53.tt.sampling import CHECKPOINT_DEFAULT, GREEDY, SamplingParams

ENV = os.environ.get
_VENDOR = "zai-org"
_MODEL_NAME = "GLM-5.3"
_DEFAULT_USER = "default"
_CLIENT_POLL_SECONDS = 0.5
_MAX_BODY_BYTES = 64 << 20
_MAX_STOP_STRINGS = 4
_MAX_TEMPERATURE = 2.0
_MIN_TEMPERATURE = 1e-2  # below: greedy
# reasoning_effort -> the template's (it knows low / high, and renders anything else as max)
_EFFORTS = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "max": "max", "xhigh": "max"}
DEFAULT_SLOTS = 4
THINK_END = "</think>"
TOOL_CALL = "<tool_call>"


# --------------------------------------------------------------------------------------------------------- requests
class RequestError(Exception):
    """A client-side error, sent as an OpenAI error envelope."""

    def __init__(self, status: int, message: str, err_type: Optional[str] = None):
        super().__init__(message)
        self.status, self.message = status, message
        self.err_type = err_type or ("invalid_request_error" if status < 500 else "server_error")


def error_parts(exc: Exception) -> tuple[int, str, str]:
    if isinstance(exc, RequestError):
        return exc.status, exc.message, exc.err_type
    return 500, f"internal server error: {exc}", "server_error"


def _content_text(content, index: int) -> str:
    """A message's ``content``: a string or text parts (this model takes text only)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError(400, f"messages[{index}].content must be a string or an array of content parts")
    text = []
    for part in content:
        if isinstance(part, str):
            text.append(part)
        elif isinstance(part, dict) and part.get("type", "text") == "text" and isinstance(part.get("text"), str):
            text.append(part["text"])
        else:
            kind = part.get("type", "<no type>") if isinstance(part, dict) else type(part).__name__
            raise RequestError(400, f"messages[{index}] carries a {kind!r} content part; this server takes text only")
    return "".join(text)


def _tool_call_for_template(call, index: int) -> dict:
    """An OpenAI assistant ``tool_calls`` entry -> the template's (``arguments`` an object, not a JSON string)."""
    if not isinstance(call, dict):
        raise RequestError(400, f"messages[{index}].tool_calls entries must be objects")
    fn = call.get("function", call)
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
        raise RequestError(400, f"messages[{index}].tool_calls entries need function.name")
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as e:
            raise RequestError(400, f"messages[{index}].tool_calls: arguments is not JSON: {e}") from e
    if not isinstance(args, dict):
        raise RequestError(400, f"messages[{index}].tool_calls: arguments must be a JSON object")
    return {"name": fn["name"], "arguments": args}


def normalized_messages(body: dict) -> list[dict]:
    """``body["messages"]`` -> the chat template's messages (validated)."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError(400, "messages must be a non-empty array")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise RequestError(400, f"messages[{i}] must be an object")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise RequestError(400, f"messages[{i}].role {role!r}: system, user, assistant or tool")
        msg: dict[str, Any] = {"role": role, "content": _content_text(m.get("content"), i)}
        if role == "assistant":
            reasoning = m.get("reasoning_content")
            if isinstance(reasoning, str):
                msg["reasoning_content"] = reasoning
            calls = m.get("tool_calls")
            if calls:
                if not isinstance(calls, list):
                    raise RequestError(400, f"messages[{i}].tool_calls must be an array")
                msg["tool_calls"] = [_tool_call_for_template(c, i) for c in calls]
        if role == "tool" and m.get("tool_call_id") is not None:
            msg["tool_call_id"] = str(m["tool_call_id"])
        out.append(msg)
    return out


def normalized_tools(body: dict) -> Optional[list[dict]]:
    tools, choice = body.get("tools"), body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise RequestError(400, f"tool_choice {choice!r} is not supported: auto or none (a call cannot be forced)")
    if tools is None or choice == "none":
        return None
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise RequestError(400, "tools must be an array of objects")
    return tools or None


def reasoning_effort(body: dict, default: Optional[str]) -> Optional[str]:
    kwargs = body.get("chat_template_kwargs") or {}
    value = body.get("reasoning_effort", kwargs.get("reasoning_effort") if isinstance(kwargs, dict) else None)
    if value is None:
        return default
    if not isinstance(value, str) or value.lower() not in _EFFORTS:
        raise RequestError(400, f"reasoning_effort must be one of {sorted(_EFFORTS)}")
    return _EFFORTS[value.lower()]


def thinking_requested(body: dict) -> bool:
    value = body.get("thinking", True)
    kwargs = body.get("chat_template_kwargs") or {}
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        value = kwargs["enable_thinking"]
    if isinstance(value, bool):
        return value
    if isinstance(value, dict) and value.get("type") in ("enabled", "disabled"):
        return value["type"] == "enabled"
    raise RequestError(400, 'thinking must be a boolean or {"type": "enabled"|"disabled"}')


def ignore_eos(body: dict) -> bool:
    value = body.get("ignore_eos")
    if value is None:
        return False
    if not isinstance(value, bool):
        raise RequestError(400, f"ignore_eos must be a boolean, but got {value!r}")
    return value


def sampling_params(body: dict, default: SamplingParams) -> SamplingParams:
    """The request's ``temperature`` / ``top_p`` / ``top_k`` (0 or -1: off) / ``seed``, ``default``'s where absent; one
    that samples always gets a seed, a random one if the request has none."""

    def number(name: str, kinds, fallback):
        value = body.get(name)
        if value is None:
            return fallback
        if isinstance(value, bool) or not isinstance(value, kinds):
            raise RequestError(400, f"{name} must be {'an integer' if kinds is int else 'a number'}, but got {value!r}")
        return value

    temperature = number("temperature", (int, float), default.temperature)
    top_p = number("top_p", (int, float), default.top_p)
    top_k = number("top_k", int, default.top_k or 0)
    seed = number("seed", int, None)
    if not 0 <= temperature <= _MAX_TEMPERATURE:
        raise RequestError(400, f"temperature must be between 0 and {_MAX_TEMPERATURE:g}, but got {temperature}")
    if not 0 < top_p <= 1:
        raise RequestError(400, f"top_p must be above 0 and at most 1, but got {top_p}")
    if top_k < -1:
        raise RequestError(400, f"top_k must be positive, or 0 or -1 for none, but got {top_k}")
    if temperature < _MIN_TEMPERATURE or top_k == 1:
        return GREEDY
    seed = secrets.randbits(63) if seed is None else seed
    return SamplingParams(float(temperature), top_k if top_k > 0 else None, float(top_p), seed)


def max_tokens_of(body: dict, cap: int) -> int:
    value = body.get("max_completion_tokens", body.get("max_tokens"))
    if value is None:
        return cap
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RequestError(400, "max_tokens must be a positive integer")
    return min(value, cap)


def stop_strings(body: dict) -> list[str]:
    stop = body.get("stop")
    if stop is None:
        return []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise RequestError(400, "stop must be a non-empty string or an array of them")
    if len(stop) > _MAX_STOP_STRINGS:
        raise RequestError(400, f"stop takes at most {_MAX_STOP_STRINGS} strings")
    return stop


def check_request(body: dict) -> None:
    """Raises the :class:`RequestError` of a malformed request, before a stream commits to a 200."""
    normalized_messages(body)
    normalized_tools(body)
    thinking_requested(body)
    reasoning_effort(body, None)
    max_tokens_of(body, 1)
    ignore_eos(body)
    stop_strings(body)
    sampling_params(body, GREEDY)
    if body.get("n") not in (None, 1):
        raise RequestError(400, "n must be 1")


def prompt_ids(tok, messages: list[dict], tools, effort: Optional[str], thinking: bool) -> list[int]:
    """The turn's prompt: the rendered conversation, ending in ``<|assistant|><think>``, and with thinking off a
    ``</think>`` right after it."""
    try:
        ids = tok.encode_chat(messages, tools=tools, reasoning_effort=effort)
    except (ValueError, TypeError) as e:
        raise RequestError(400, f"the chat template refused the conversation: {e}") from e
    if not thinking:
        ids.append(tok.token_to_id(THINK_END))
    return ids


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ------------------------------------------------------------------------------------------------------ the reply
class ReplyParser:
    """Generated ids -> streamed ``reasoning_content`` / ``content`` deltas, the way the template splits a turn: the
    ``<think>`` block (the prompt opened it) up to ``</think>``, then content, whose ``<tool_call>`` blocks become
    ``tool_calls`` at the end (nothing from the first one on is streamed as content). ``stop`` strings cut the content
    (a tail that could start one is held back until it can no longer)."""

    def __init__(self, tok, thinking: bool, stop: list[str]):
        self.tok, self.stop, self.thinking = tok, stop, thinking
        self.think_end = tok.token_to_id(THINK_END)
        self.in_reasoning = thinking
        self.reason_ids: list[int] = []
        self.content_ids: list[int] = []
        self.sent_reasoning = self.sent_content = 0
        self.stopped = False  # a stop string ended the content
        self._content = ""  # the content so far (a stop string cut, tool calls not)

    def _text(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False) if ids else ""

    def feed(self, ids: list[int]) -> tuple[str, str]:
        """More generated ids (stop tokens excluded) -> the ``(reasoning, content)`` text to send now."""
        if self.stopped:
            return "", ""
        for t in ids:
            if self.in_reasoning and t == self.think_end:
                self.in_reasoning = False
            elif self.in_reasoning:
                self.reason_ids.append(t)
            else:
                self.content_ids.append(t)
        return self._deltas(final=False)

    def _deltas(self, final: bool) -> tuple[str, str]:
        reasoning = self._text(self.reason_ids)
        if not final:  # a character still being spelled out over several byte tokens
            reasoning = reasoning.rstrip("\ufffd")
        r_delta = reasoning[self.sent_reasoning :]
        self.sent_reasoning = max(self.sent_reasoning, len(reasoning))
        content = self._text(self.content_ids).lstrip()
        cut = content.find(TOOL_CALL)
        visible = content if cut < 0 else content[:cut]
        hits = [visible.find(s) for s in self.stop if s in visible]
        if hits:
            visible, self.stopped = visible[: min(hits)], True
        self._content = visible
        hold = 0
        if not final and not self.stopped:
            visible = visible.rstrip("\ufffd")
            for s in self.stop:  # a tail that may be the start of a stop string waits
                for k in range(min(len(s) - 1, len(visible)), 0, -1):
                    if visible.endswith(s[:k]):
                        hold = max(hold, k)
                        break
        shown = visible[: len(visible) - hold]
        c_delta = shown[self.sent_content :] if len(shown) > self.sent_content else ""
        self.sent_content = max(self.sent_content, len(shown))
        return r_delta, c_delta

    def finish(self) -> tuple[str, str, Optional[str], list[dict]]:
        """``(last reasoning delta, last content delta, reasoning_content, tool_calls)`` once the turn is over."""
        r_delta, c_delta = self._deltas(final=True)
        calls = []
        if not self.stopped:
            text = self._text(self.content_ids)
            if TOOL_CALL in text:
                parsed = self.tok.parse_assistant(THINK_END + text)
                calls = [
                    {
                        "id": "call_" + uuid.uuid4().hex[:24],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)},
                    }
                    for c in parsed.tool_calls
                ]
        reasoning = self._text(self.reason_ids) if self.thinking else None
        return r_delta, c_delta, reasoning, calls

    @property
    def content(self) -> str:
        return self._content.strip()

    @property
    def reasoning_tokens(self) -> int:
        return len(self.reason_ids) + (1 if self.thinking and not self.in_reasoning else 0)


# ------------------------------------------------------------------------------------------------- ranks and engine
class RankLink:
    """Rank 0 -> the other ranks of a ``tt-run`` job: each command rank 0 takes, as a length-prefixed JSON message
    over MPI (``ttnn.distributed_context_send_bytes``), sent and received on the ranks' main threads only."""

    TAG = 53

    def __init__(self):
        import ttnn

        self.ttnn = ttnn
        init = ttnn.distributed_context_is_initialized()
        self.world = int(ttnn.distributed_context_get_size()) if init else 1
        self.rank = int(ttnn.distributed_context_get_rank()) if self.world > 1 else 0

    def send(self, cmd: dict) -> None:
        if self.world == 1:
            return
        data = json.dumps(cmd, separators=(",", ":")).encode()
        for r in range(1, self.world):
            self.ttnn.distributed_context_send_bytes(struct.pack("<Q", len(data)), r, self.TAG)
            self.ttnn.distributed_context_send_bytes(data, r, self.TAG)

    def recv(self) -> dict:
        (n,) = struct.unpack("<Q", bytes(self.ttnn.distributed_context_recv_bytes(8, 0, self.TAG)))
        return json.loads(bytes(self.ttnn.distributed_context_recv_bytes(n, 0, self.TAG)))


def follow(dec, link: RankLink) -> None:
    """A rank other than 0: posts its stages' part of the steps rank 0 is about to submit, until ``exit``. The steps
    are all the same to it: the packet that reaches its stages says which conversation and which tokens."""
    while True:
        cmd = link.recv()
        op = cmd["op"]
        if op == "post":
            dec.post(cmd["n"])
        elif op == "exit":
            return
        else:
            raise RuntimeError(f"unknown command {cmd!r}")


class Cancelled(Exception):
    """A turn stopped before it started (cancelled while waiting, or its client went)."""


class Metrics:
    """The server's counters, written by the engine and request threads and read by ``GET /metrics``."""

    PREFIX = "glm53_"
    TTFT_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0)
    COUNTERS = {
        "prompt_tokens_fed_total": "Prompt tokens fed through the model",
        "prompt_tokens_cached_total": "Prompt tokens already in the KV cache",
        "completion_tokens_total": "Tokens generated",
        "prefill_seconds_total": "Time spent feeding prompts",
        "decode_steps_total": "Decode steps read back",
        "decode_seconds_total": "Time spent in decode steps",
        "draft_tokens_total": "Speculative tokens checked",
        "draft_tokens_accepted_total": "Speculative tokens accepted",
    }

    def __init__(self):
        self._lock = threading.Lock()
        self._counts: dict[str, float] = dict.fromkeys(self.COUNTERS, 0)
        self._turns = dict.fromkeys(("stop", "length", "tool_calls", "cancelled", "error"), 0)
        self._http_errors: dict[int, int] = {}
        self._ttft = [0] * (len(self.TTFT_BUCKETS) + 1)  # the last: past every bucket
        self._ttft_sum = 0.0

    def add(self, **counts: float) -> None:
        with self._lock:
            for name, n in counts.items():
                self._counts[name] += n

    def turn_ended(self, outcome: str) -> None:
        with self._lock:
            self._turns[outcome] += 1

    def http_error(self, status: int) -> None:
        with self._lock:
            self._http_errors[status] = self._http_errors.get(status, 0) + 1

    def first_token(self, seconds: float) -> None:
        with self._lock:
            self._ttft[bisect.bisect_left(self.TTFT_BUCKETS, seconds)] += 1
            self._ttft_sum += seconds

    def render(self, gauges: dict[str, tuple[str, float]]) -> str:
        """Prometheus' text format; ``gauges``: name -> (help, value now)."""
        out = []

        def metric(name: str, kind: str, text: str, samples) -> None:
            name = self.PREFIX + name
            out.extend((f"# HELP {name} {text}", f"# TYPE {name} {kind}"))
            out.extend(f"{name}{suffix} {value}" for suffix, value in samples)

        with self._lock:
            for name, text in self.COUNTERS.items():
                metric(name, "counter", text, [("", self._counts[name])])
            turns = [(f'{{outcome="{k}"}}', n) for k, n in self._turns.items()]
            metric("turns_total", "counter", "Completions ended, by outcome", turns)
            errors = [(f'{{code="{k}"}}', n) for k, n in sorted(self._http_errors.items())]
            metric("http_errors_total", "counter", "Error replies, by status", errors)
            counts = list(itertools.accumulate(self._ttft))
            hist = [(f'_bucket{{le="{le}"}}', n) for le, n in zip((*self.TTFT_BUCKETS, "+Inf"), counts)]
            hist += [("_sum", self._ttft_sum), ("_count", counts[-1])]
            metric("time_to_first_token_seconds", "histogram", "From a request's arrival to its first token", hist)
        for name, (text, value) in gauges.items():
            metric(name, "gauge", text, [("", value)])
        return "\n".join(out) + "\n"


@dataclass
class Turn:
    """One completion: the engine's input, and the events it sends back to the request's thread."""

    request_id: str
    user: str
    prompt: list[int]
    max_tokens: int
    stop_ids: frozenset
    sampling: SamplingParams = GREEDY  # with a seed, unless greedy
    events: "queue.Queue[tuple[str, Any]]" = field(default_factory=queue.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)
    enqueued: float = field(default_factory=time.perf_counter)


@dataclass
class Slot:
    """One conversation's rows in the caches: ``tokens[p]`` is the token whose row is at position ``p``."""

    index: int
    tokens: list[int] = field(default_factory=list)
    prompt_len: int = 0  # the last turn's prompt; what follows is its reply
    owner: Optional[str] = None  # the last turn's user
    last_used: float = 0.0

    def clear(self) -> None:
        self.tokens, self.prompt_len, self.owner = [], 0, None

    def continued_by(self, prompt: list[int]) -> int:
        """The tokens of ``prompt`` this slot holds if ``prompt`` continues its conversation, else 0: it shares the last
        turn's whole prompt (or what a cancel left of it), but for its last token, as a prompt's end may render
        differently once the turn is history. Sharing less -- a system prompt -- is another conversation."""
        n = common_prefix(self.tokens, prompt)
        return n if n > 0 and n >= min(self.prompt_len, len(self.tokens)) - 1 else 0


class Engine:
    """Runs turns on the decoder, one at a time, on the thread that calls :meth:`run` (the main thread: the decoder's
    device calls and the rank messages stay on one thread).

    The token loop closes here: a reply's next step is submitted once its last one is read, so a stop or a cancel takes
    effect at the next step, and a prompt's steps, whose tokens are known, up to ``prompt_ahead`` at once.

    The caches hold ``dec.slots`` conversations. A turn runs in the slot whose conversation it continues, else in an
    empty one, else in the one unused longest, and keeps the rows its prompt shares with what the slot holds (at least
    its last token is fed again, to give the first reply token).

    ``link``: the other ranks, which post their stages' part of the steps up to ``ahead`` in advance (``credit``: the
    steps they have posted that no submitted step has used)."""

    def __init__(self, dec, link: Optional[RankLink], ahead: int, prompt_ahead: int = 1):
        assert ahead >= 1 and prompt_ahead >= 1, (ahead, prompt_ahead)
        self.dec, self.link, self.ahead, self.prompt_ahead = dec, link, ahead, prompt_ahead
        self.credit = 0
        self.per_step = dec.per_step
        self.max_pos = dec.max_pos
        self.slots = [Slot(i) for i in range(dec.slots)]
        self.pending: "deque[Turn]" = deque()
        self.lock = threading.Condition()
        self.running: Optional[Turn] = None
        self.stopping = False
        self.served = 0
        self.metrics = Metrics()

    # -- the request side (HTTP threads) --
    def submit(self, turn: Turn) -> None:
        if len(turn.prompt) + self.per_step > self.max_pos:
            raise RequestError(
                400,
                f"the prompt is {len(turn.prompt)} tokens; a conversation holds {self.max_pos} in all (GLM53_MAX_SEQ)",
                "context_length_exceeded",
            )
        with self.lock:
            self.pending.append(turn)
            self.lock.notify()

    def forget(self, user: str) -> None:
        """Empties ``user``'s slots (the next turn re-feeds its prompt)."""
        with self.lock:
            self.pending.appendleft(Turn("forget", user, [], 0, frozenset()))
            self.lock.notify()

    def turns(self) -> list[Turn]:
        with self.lock:
            turns = ([self.running] if self.running else []) + list(self.pending)
        return [t for t in turns if t.request_id != "forget"]

    def cached_tokens(self) -> int:
        return sum(len(s.tokens) for s in self.slots)

    def stop(self) -> None:
        """Ends :meth:`run` once the running reply has stopped, at its next step."""
        self.stopping = True  # no lock: a signal handler calls this on the thread that may hold it
        running = self.running
        if running is not None:
            running.cancel.set()

    # -- the engine thread --
    def run(self) -> None:
        while True:
            with self.lock:
                while not self.pending and not self.stopping:
                    self.lock.wait(0.5)
                if self.stopping:
                    return
                turn = self.pending.popleft()
                self.running = turn
            try:
                if turn.request_id == "forget":
                    for slot in self.slots:
                        if slot.owner == turn.user:
                            slot.clear()
                elif turn.cancel.is_set():
                    turn.events.put(("error", Cancelled()))
                else:
                    turn.events.put(("done", self._turn(turn)))
            except Exception as e:  # noqa: BLE001 -- the request gets it; a broken pipeline stops the server
                logger.exception(f"turn {turn.request_id} failed")
                turn.events.put(("error", e))
                raise
            finally:
                with self.lock:
                    self.running = None

    def close(self) -> None:
        """Before the ranks part: uses up the steps the others have posted, then sends them home."""
        self.dec.flush(self.credit)
        self.credit = 0
        if self.link is not None:
            self.link.send({"op": "exit"})

    def _step(self, tokens: list[int], pos: int, slot: Slot, **kw) -> None:
        if self.link is not None:
            if self.credit <= self.ahead // 2:
                n = self.ahead - self.credit
                self.link.send({"op": "post", "n": n})
                self.credit += n
            self.credit -= 1
        self.dec.submit(tokens, pos, slot=slot.index, **kw)

    def _pick_slot(self, prompt: list[int]) -> Slot:
        best = max(self.slots, key=lambda s: s.continued_by(prompt))
        if best.continued_by(prompt):
            return best
        # empty slots were never used, or not since they were cleared: before any other
        return min(self.slots, key=lambda s: (bool(s.tokens), s.last_used))

    def _feed_prompt(self, turn: Turn, slot: Slot):
        """Feeds the prompt from ``len(slot.tokens)`` on -> its last step's result, or None if cancelled before all of
        it was submitted (the slot then keeps what was fed)."""
        prompt, at, in_flight, result = turn.prompt, len(slot.tokens), deque(), None
        while True:
            while at < len(prompt) and len(in_flight) < self.prompt_ahead and not turn.cancel.is_set():
                chunk = prompt[at : at + self.per_step]
                end = at + len(chunk)
                last = end == len(prompt)
                self._step(
                    chunk,
                    at,
                    slot,
                    forced=len(chunk) - 1,
                    following=None if last else prompt[end],
                    sampling=turn.sampling if last else None,
                )
                in_flight.append(chunk)
                at = end
            if not in_flight:
                return result if at == len(prompt) else None
            result = self.dec.poll()
            slot.tokens += in_flight.popleft()

    def _turn(self, turn: Turn) -> dict:
        prompt = turn.prompt
        t0 = time.perf_counter()
        slot = self._pick_slot(prompt)
        start = min(common_prefix(slot.tokens, prompt), len(prompt) - 1)
        # the rows from start on are overwritten as the new tokens arrive (attention reads none past its own position)
        slot.tokens, slot.prompt_len, slot.owner = prompt[:start], len(prompt), turn.user
        try:
            result = self._feed_prompt(turn, slot)
            now = time.perf_counter()
            t_prefill = now - t0
            fed = len(slot.tokens) - start
            self.metrics.add(
                prompt_tokens_fed_total=fed, prompt_tokens_cached_total=start, prefill_seconds_total=t_prefill
            )
            reply, finish, cancelled, steps = 0, "stop", True, 0
            if result is not None:
                self.metrics.first_token(now - turn.enqueued)
                turn.events.put(("start", {"cached": start, "fed": fed, "seconds": t_prefill}))
                reply, finish, cancelled, steps = self._reply(turn, slot, result)
        finally:
            slot.last_used = time.time()
        dt = time.perf_counter() - now
        self.served += 1
        logger.info(
            f"{turn.request_id} ({turn.user}): slot {slot.index}, prompt {len(prompt)} ({start} cached, {fed} fed in "
            f"{t_prefill:.2f} s), reply {reply} tokens in {steps} steps, {dt:.2f} s ({reply / max(dt, 1e-9):.1f} tok/s), "
            f"{'cancelled' if cancelled else finish}"
        )
        return {
            "finish_reason": finish,
            "cancelled": cancelled,
            "cached_tokens": start,
            "prompt_tokens": len(prompt) - start,
            "completion_tokens": reply,
            "prefill_seconds": t_prefill,
            "decode_seconds": dt,
            "steps": steps,
        }

    def _reply(self, turn: Turn, slot: Slot, result) -> tuple[int, str, bool, int]:
        """Generates from the prompt's last step's ``result`` -> ``(tokens sent, finish reason, cancelled, steps)``."""
        sent = steps = 0

        def take(tokens: list[int]) -> Optional[str]:
            """Sends a step's tokens, up to a stop token or the limit -> the finish reason, if that ends the reply."""
            nonlocal sent
            out, finish = [], None
            for t in tokens:
                if t in turn.stop_ids:
                    finish = "stop"
                    break
                out.append(t)
                if sent + len(out) >= turn.max_tokens:
                    finish = "length"
                    break
            sent += len(out)
            if out:
                self.metrics.add(completion_tokens_total=len(out))
                turn.events.put(("tokens", out))
            return finish

        # every token a step commits but its last is in the cache
        slot.tokens += result.tokens[:-1]
        finish = take(result.tokens)
        t = time.perf_counter()
        while finish is None:
            if turn.cancel.is_set():
                return sent, "stop", True, steps
            pos = len(slot.tokens)
            if pos + self.per_step >= self.max_pos:
                return sent, "length", False, steps  # the slot is full
            last = result.tokens[-1]
            self._step([last, *result.drafts], pos, slot, sampling=turn.sampling)
            result = self.dec.poll()
            steps += 1
            slot.tokens += [last, *result.tokens[:-1]]
            t, before = time.perf_counter(), t
            self.metrics.add(
                decode_steps_total=1,
                decode_seconds_total=t - before,
                draft_tokens_total=self.per_step - 1,
                draft_tokens_accepted_total=len(result.tokens) - 1,
            )
            finish = take(result.tokens)
        return sent, finish, False, steps


# ------------------------------------------------------------------------------------------------------------- API
class GenerationServer:
    """The request side: turns requests into :class:`Turn`\\ s for the :class:`Engine` and relays the replies."""

    def __init__(
        self,
        tok,
        engine: Engine,
        model_id: str,
        max_new_tokens: Optional[int],
        effort: Optional[str],
        sampling: Optional[SamplingParams] = GREEDY,
    ):
        """``sampling``: what a request that names no sampling parameters gets; None: every reply is greedy, whatever
        the request says (a decoder built without its sampler)."""
        self.tok, self.engine, self.model_id = tok, engine, model_id
        self.sampling = sampling
        # the default and the cap of max_tokens: without one, whatever the context holds (the engine stops there)
        self.max_new_tokens = min(max_new_tokens or engine.max_pos, engine.max_pos)
        self.effort = effort
        self.created = int(time.time())
        self.stop_ids = frozenset(tok.stop_token_ids)
        self.sessions: dict[str, dict] = {}
        self.lock = threading.Lock()

    def model_record(self) -> dict:
        return model_record(self)

    def generate(self, user: str, body: dict, on_delta, request_id: str, client_gone: Callable[[], bool]) -> dict:
        """Runs one completion; ``on_delta(reasoning, content)`` gets the streamed text. Returns the reply and its
        usage numbers."""
        check_request(body)
        messages = normalized_messages(body)
        tools = normalized_tools(body)
        thinking = thinking_requested(body)
        ids = prompt_ids(self.tok, messages, tools, reasoning_effort(body, self.effort), thinking)
        sampling = GREEDY if self.sampling is None else sampling_params(body, self.sampling)
        stop = stop_strings(body)
        stop_ids = frozenset() if ignore_eos(body) else self.stop_ids
        turn = Turn(request_id, user, ids, max_tokens_of(body, self.max_new_tokens), stop_ids, sampling)
        parser = ReplyParser(self.tok, thinking, stop)
        self.engine.submit(turn)
        started = None
        try:
            while True:
                try:
                    kind, value = turn.events.get(timeout=_CLIENT_POLL_SECONDS)
                except queue.Empty:
                    if client_gone():
                        turn.cancel.set()
                    continue
                if kind == "start":
                    started = value
                elif kind == "tokens":
                    # with ignore_eos, the stop tokens it ran through are not text
                    r, c = parser.feed([t for t in value if t not in self.stop_ids])
                    if r or c:
                        on_delta(r, c)
                    if parser.stopped:
                        turn.cancel.set()
                elif kind == "error":
                    if not isinstance(value, Cancelled):
                        raise value
                    stats = {"finish_reason": "stop", "cached_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
                    stats["cancelled"] = True
                    break
                else:
                    stats = value
                    break
        except BaseException as e:
            turn.cancel.set()  # e.g. the client went mid-stream: the engine stops posting steps
            gone = isinstance(e, (BrokenPipeError, ConnectionResetError))
            self.engine.metrics.turn_ended("cancelled" if gone else "error")
            raise
        r, c, reasoning, calls = parser.finish()
        finish = "tool_calls" if calls else stats["finish_reason"]
        self.engine.metrics.turn_ended("cancelled" if stats.get("cancelled") and not parser.stopped else finish)
        if r or c:
            on_delta(r, c)
        with self.lock:
            s = self.sessions.setdefault(user, {"turns": 0, "prompt_tokens": 0, "completion_tokens": 0})
            s["turns"] += 1
            s["prompt_tokens"] += stats["prompt_tokens"] + stats["cached_tokens"]
            s["completion_tokens"] += stats["completion_tokens"]
            s["context_tokens"] = len(ids) + stats["completion_tokens"]
            s["last_used"] = int(time.time())
        return {
            **stats,
            "finish_reason": finish,
            "content": parser.content,
            "reasoning_content": reasoning,
            "tool_calls": calls,
            "reasoning_tokens": parser.reasoning_tokens if thinking else 0,
            "prefill": started,
        }

    def metrics_text(self) -> str:
        engine = self.engine
        turns = engine.turns()
        running = sum(t is engine.running for t in turns)
        return engine.metrics.render(
            {
                "turns_running": ("Turns being served", running),
                "turns_queued": ("Turns waiting", len(turns) - running),
                "context_tokens": ("Tokens the KV cache holds", engine.cached_tokens()),
                "context_tokens_max": ("Tokens the KV cache has room for", engine.max_pos * len(engine.slots)),
                "slots": ("Conversations the KV cache has room for", len(engine.slots)),
                "slots_used": ("Conversations the KV cache holds", sum(bool(s.tokens) for s in engine.slots)),
                "uptime_seconds": ("Seconds since the server started", time.time() - self.created),
            }
        )

    def cancel(self, request_id: str) -> bool:
        hit = [t for t in self.engine.turns() if t.request_id == request_id]
        for t in hit:
            t.cancel.set()
        return bool(hit)

    def cancel_user(self, user: str) -> int:
        hit = [t for t in self.engine.turns() if t.user == user]
        for t in hit:
            t.cancel.set()
        return len(hit)

    def reset_user(self, user: str) -> None:
        with self.lock:
            self.sessions.pop(user, None)
        self.engine.forget(user)

    def session_rows(self) -> list[dict]:
        held = [s.owner for s in self.engine.slots if s.tokens]
        with self.lock:
            return [
                {"id": u, "object": "session", "resident": u in held, **s} for u, s in sorted(self.sessions.items())
            ]

    def slot_rows(self) -> list[dict]:
        return [
            {"slot": s.index, "user": s.owner, "tokens": len(s.tokens), "last_used": int(s.last_used)}
            for s in self.engine.slots
        ]


def model_record(api: GenerationServer) -> dict:
    """``GET /models``'s model object (DeepSeek's list-models record, as the V4.1 server returns it)."""
    return {
        "id": api.model_id,
        "object": "model",
        "created": api.created,
        "owned_by": _VENDOR,
        "name": _MODEL_NAME,
        "context_window": api.engine.max_pos,
        "max_output_tokens": api.max_new_tokens,
        "input_modalities": ["text"],
        "output_modalities": ["text"],
        "effort": {"supported_levels": ["low", "high", "max"], "default_level": api.effort or "max"},
    }


class Handler(BaseHTTPRequestHandler):
    """One HTTP connection on its own thread; it does no device work (the :class:`Engine` does)."""

    protocol_version = "HTTP/1.1"
    server_version = "GLM53/1.0"

    @property
    def api(self) -> GenerationServer:
        return self.server.api  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args) -> None:
        logger.info(f"{self.address_string()} {fmt % args}")

    def _send_json(self, obj: dict, status: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, exc: Exception) -> None:
        status, message, err_type = error_parts(exc)
        logger.warning(f"{self.command} {self.path} -> {status} {err_type}: {message}")
        self.api.engine.metrics.http_error(status)
        self._send_json({"error": {"message": message, "type": err_type, "code": status}}, status)

    def _client_gone(self) -> bool:
        try:
            return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True

    def _sse(self, obj) -> None:
        data = b"[DONE]" if obj is None else json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.wfile.write(b"data: " + data + b"\n\n")
        self.wfile.flush()

    def _read_json(self) -> dict:
        length = self.headers.get("Content-Length")
        n = int(length) if length and length.isdigit() else 0
        if n > _MAX_BODY_BYTES:
            raise RequestError(413, "request body too large")
        raw = self.rfile.read(n) if n else b""
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise RequestError(400, f"malformed JSON body: {e}") from e
        if not isinstance(body, dict):
            raise RequestError(400, "the body must be a JSON object")
        return body

    @staticmethod
    def _usage(stats: dict) -> dict:
        hit, miss = stats["cached_tokens"], stats["prompt_tokens"]
        return {
            "completion_tokens": stats["completion_tokens"],
            "prompt_tokens": hit + miss,
            "prompt_tokens_details": {"cached_tokens": hit},
            "prompt_cache_hit_tokens": hit,
            "prompt_cache_miss_tokens": miss,
            "total_tokens": hit + miss + stats["completion_tokens"],
            "completion_tokens_details": {"reasoning_tokens": stats["reasoning_tokens"]},
        }

    def _completion(self, body: dict, chat: bool) -> None:
        if chat:
            completion_id = "chatcmpl-" + uuid.uuid4().hex
            object_kind, chunk_kind = "chat.completion", "chat.completion.chunk"
        else:
            prompt = body.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise RequestError(400, "prompt must be a non-empty string")
            body = {**body, "messages": [{"role": "user", "content": prompt}]}
            completion_id = "cmpl-" + uuid.uuid4().hex
            object_kind = chunk_kind = "text_completion"
        check_request(body)  # a malformed request gets its status before a stream commits to 200
        stream = bool(body.get("stream"))
        options = body.get("stream_options") or {}
        if not isinstance(options, dict):
            raise RequestError(400, "stream_options must be an object")
        include_usage = bool(options.get("include_usage"))
        created = int(time.time())
        model = str(body.get("model") or self.api.model_id)
        user = str(body.get("user") or _DEFAULT_USER)

        def frame(delta: dict, finish) -> dict:
            if chat:
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": delta.get("text", ""), "logprobs": None, "finish_reason": finish}
            chunk = {"id": completion_id, "object": chunk_kind, "created": created, "model": model, "choices": [choice]}
            if include_usage:
                chunk["usage"] = None
            return chunk

        if not stream:
            try:
                stats = self.api.generate(user, body, lambda r, c: None, completion_id, self._client_gone)
            except Exception as e:  # noqa: BLE001
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self._send_error_json(e)
                return
            if chat:
                message = {"role": "assistant", "content": stats["content"]}
                if stats["reasoning_content"] is not None:
                    message["reasoning_content"] = stats["reasoning_content"]
                if stats["tool_calls"]:
                    message["tool_calls"] = stats["tool_calls"]
                choices = [{"index": 0, "message": message, "finish_reason": stats["finish_reason"]}]
            else:
                choices = [
                    {"index": 0, "text": stats["content"], "logprobs": None, "finish_reason": stats["finish_reason"]}
                ]
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self._send_json(
                    {
                        "id": completion_id,
                        "object": object_kind,
                        "created": created,
                        "model": model,
                        "choices": choices,
                        "usage": self._usage(stats),
                    }
                )
            return

        self.send_response(200)
        self.send_header("X-Request-Id", completion_id)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.close_connection = True
        try:
            if chat:  # at once, so the client has the id to cancel with while the prompt is fed
                self._sse(frame({"role": "assistant", "content": ""}, None))

            def on_delta(reasoning: str, content: str) -> None:
                if chat:
                    delta = {}
                    if reasoning:
                        delta["reasoning_content"] = reasoning
                    if content:
                        delta["content"] = content
                else:
                    delta = {"text": reasoning + content}
                self._sse(frame(delta, None))

            try:
                stats = self.api.generate(user, body, on_delta, completion_id, self._client_gone)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as e:  # noqa: BLE001
                status, message, err_type = error_parts(e)
                logger.warning(f"{self.command} {self.path} -> {status} {err_type}: {message}")
                self.api.engine.metrics.http_error(status)
                self._sse({"error": {"message": message, "type": err_type, "code": status}})
                self._sse(None)
                return
            if chat and stats["tool_calls"]:
                self._sse(frame({"tool_calls": [{"index": i, **c} for i, c in enumerate(stats["tool_calls"])]}, None))
            last = frame({}, stats["finish_reason"])
            last["usage"] = self._usage(stats)
            self._sse(last)
            self._sse(None)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path in ("/health", "/healthz"):
                engine = self.api.engine
                self._send_json(
                    {
                        "status": "ok",
                        "model": self.api.model_id,
                        "sessions": len(self.api.sessions),
                        "active_turns": len(engine.turns()),
                        "served": engine.served,
                        "context_tokens": engine.cached_tokens(),
                        "slots": len(engine.slots),
                        "uptime": time.time() - self.api.created,
                    }
                )
            elif path == "/metrics":
                self._send(self.api.metrics_text().encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8")
            elif path in ("/v1/models", "/models"):
                self._send_json({"object": "list", "data": [self.api.model_record()]})
            elif path == "/v1/sessions":
                self._send_json({"object": "list", "data": self.api.session_rows(), "slots": self.api.slot_rows()})
            else:
                raise RequestError(404, f"unknown endpoint: GET {path}")
        except Exception as e:  # noqa: BLE001
            self._send_error_json(e)

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        try:
            if not path.startswith("/v1/sessions/"):
                raise RequestError(404, f"unknown endpoint: DELETE {path}")
            user = unquote(path[len("/v1/sessions/") :])
            if not user:
                raise RequestError(400, "missing user in path")
            self.api.reset_user(user)
            self._send_json({"object": "session", "id": user, "deleted": True})
        except Exception as e:  # noqa: BLE001
            self._send_error_json(e)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/v1/chat/completions":
                self._completion(body, chat=True)
            elif path == "/v1/completions":
                self._completion(body, chat=False)
            elif path.startswith(("/v1/chat/completions/", "/v1/completions/")) and path.endswith("/cancel"):
                request_id = unquote(path.rsplit("/", 2)[1])
                if not self.api.cancel(request_id):
                    raise RequestError(404, f"no running completion {request_id!r}")
                self._send_json({"id": request_id, "object": "completion.cancel", "cancelled": True})
            elif path.startswith("/v1/sessions/") and path.endswith("/cancel"):
                user = unquote(path[len("/v1/sessions/") : -len("/cancel")])
                if not user:
                    raise RequestError(400, "missing user in path")
                self._send_json({"object": "session", "id": user, "cancelled": self.api.cancel_user(user)})
            else:
                raise RequestError(404, f"unknown endpoint: POST {path}")
        except Exception as e:  # noqa: BLE001
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self._send_error_json(e)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()


class ModelHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024

    def __init__(self, address, api: GenerationServer):
        super().__init__(address, Handler)
        self.api = api

    def handle_error(self, request, client_address) -> None:
        import sys

        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return  # a client that hung up
        super().handle_error(request, client_address)


def start_http(api: GenerationServer, host: str, port: int) -> ModelHTTPServer:
    httpd = ModelHTTPServer((host, port), api)
    threading.Thread(target=httpd.serve_forever, name="http", daemon=True).start()
    return httpd


# ------------------------------------------------------------------------------------------------------------ main
def parse_args(argv=None) -> argparse.Namespace:
    default = CHECKPOINT_DEFAULT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=ENV("GLM53_SERVE_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(ENV("GLM53_SERVE_PORT", 8000)))
    p.add_argument("--max-new-tokens", type=int, default=int(ENV("GLM53_SERVE_MAX_TOKENS") or 0) or None)
    p.add_argument("--ahead", type=int, default=int(ENV("GLM53_SERVE_AHEAD", 8)))
    p.add_argument("--prompt-ahead", type=int, default=int(ENV("GLM53_SERVE_PROMPT_AHEAD") or 0) or None)
    p.add_argument("--slots", type=int, default=int(ENV("GLM53_SERVE_SLOTS") or 0) or None)
    p.add_argument("--temperature", type=float, default=float(ENV("GLM53_SERVE_TEMPERATURE") or default.temperature))
    p.add_argument("--top-p", type=float, default=float(ENV("GLM53_SERVE_TOP_P") or default.top_p))
    p.add_argument("--greedy", action="store_true", default=ENV("GLM53_SERVE_GREEDY", "0") == "1")
    p.add_argument("--reasoning-effort", default=ENV("GLM53_SERVE_EFFORT"), choices=[None, *_EFFORTS])
    p.add_argument("--model-id", default=ENV("GLM53_SERVE_MODEL_ID", "glm-5.3"))
    args = p.parse_args(argv)
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        p.error("--max-new-tokens must be at least 1")
    for name in ("slots", "prompt_ahead"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be at least 1")
    try:
        args.sampling = None
        if not args.greedy:
            args.sampling = sampling_params({"temperature": args.temperature, "top_p": args.top_p, "seed": 0}, GREEDY)
    except RequestError as e:
        p.error(e.message)
    args.reasoning_effort = _EFFORTS.get(args.reasoning_effort) if args.reasoning_effort else None
    return args


def open_stages():
    """This rank's mesh (the demo fixtures': a 2D fabric and a trace region) and its TP stage submeshes."""
    import ttnn

    from models.experimental.glm53.tests.conftest import FABRIC, MESH_SHAPE, open_galaxy
    from models.experimental.glm53.tests.decode.test_full_model_decode_demo import TP

    ttnn.set_fabric_config(FABRIC)
    mesh = open_galaxy()
    rows, cols = MESH_SHAPE
    if TP == 4:
        stages = [mesh.create_submesh(ttnn.MeshShape(1, cols), ttnn.MeshCoordinate(r, 0)) for r in range(rows)]
    else:
        stages = [mesh.create_submesh(ttnn.MeshShape(rows, 1), ttnn.MeshCoordinate(0, c)) for c in range(cols)]
    return mesh, stages


def serve(mesh, stages, link: RankLink, args) -> None:
    """Builds the model on ``stages`` of ``mesh`` (with ``GLM53_PMOE_LAYERS``, the persistent MoE server beside them) and serves it (rank 0) or follows rank 0 (the others) until shut down. Every
    object holding a socket of the decoder is local here, so they are all gone once this returns -- before the mesh
    closes (a socket outliving its mesh crashes in its destructor)."""
    import ttnn

    from models.experimental.glm53.tests.decode import test_full_model_decode_demo as demo
    from models.experimental.glm53.tests.helpers import SNAPSHOT
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer

    moe_service = None
    if demo.PMOE_LAYERS and link.rank in demo.PMOE_RANKS:
        moe_service, stages = demo.make_moe_service(mesh, stages)
    slots = args.slots or (1 if demo.DRAFTER else DEFAULT_SLOTS)
    built = demo.build_decoder(stages, demo.MAX_SEQ, moe_service, slots=slots, sampling=args.sampling is not None)
    dec = built.dec
    multi = link.world > 1
    try:
        if link.rank != 0:
            logger.info(f"rank {link.rank}: following rank 0")
            # a stop reaches every rank: rank 0 ends the reply, uses up the posted steps, then sends the others home
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            follow(dec, link)
            return
        assert built.is_last and dec.first is not None, (
            f"rank 0 must drive the first and the last stage (stage ranks {built.stage_ranks}): it feeds the prompts "
            "and reads the tokens"
        )
        tok = load_tokenizer(SNAPSHOT)
        assert (
            args.sampling is None or dec.head is not None
        ), "rank 0 must drive the stage with the LM head to sample (or serve with --greedy)"
        # with MoE servers, a prompt step at a time: more would have two stages request one server at once
        prompt_ahead = args.prompt_ahead or (1 if demo.PMOE_LAYERS else built.n_stages)
        engine = Engine(dec, link if multi else None, args.ahead, prompt_ahead)
        api = GenerationServer(
            tok, engine, args.model_id, args.max_new_tokens, args.reasoning_effort, sampling=args.sampling
        )
        httpd = start_http(api, args.host, args.port)
        logger.info(
            f"serving {args.model_id} on http://{args.host}:{args.port} ({built.n_stages} stages, stage ranks "
            f"{built.stage_ranks}, {slots} conversations of {engine.max_pos} tokens, up to {engine.per_step} token(s) a "
            f"step, {prompt_ahead} prompt step(s) at once, default sampling {args.sampling or 'greedy only'})"
        )
        signal.signal(signal.SIGTERM, lambda *_: engine.stop())
        try:
            engine.run()
        except KeyboardInterrupt:
            pass
        finally:
            logger.info("shutting down")
            httpd.shutdown()
            httpd.server_close()
            httpd.api = None
            engine.close()
            engine.dec = None
    finally:
        dec.release()
        if moe_service is not None:
            moe_service.stop()
        if multi:
            ttnn.distributed_context_barrier()  # no rank closes its mesh while a peer's last socket send is in flight


def main(argv=None) -> int:
    args = parse_args(argv)
    import gc

    import ttnn

    from models.experimental.glm53.tests.helpers import SNAPSHOT
    from models.experimental.glm53.tt.decode.model import MAX_AHEAD

    for name, n in (("--ahead", args.ahead), ("--prompt-ahead", args.prompt_ahead or 1)):
        assert 0 < n <= MAX_AHEAD, f"{name} {n}: 1 .. {MAX_AHEAD}"
    if SNAPSHOT is None:
        raise SystemExit("the GLM-5.3 checkpoint is not available")
    mesh, stages = open_stages()
    try:
        serve(mesh, stages, RankLink(), args)
    finally:
        gc.collect()  # the decoder's sockets and traces go while the mesh is still open
        del stages
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    logger.info("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
