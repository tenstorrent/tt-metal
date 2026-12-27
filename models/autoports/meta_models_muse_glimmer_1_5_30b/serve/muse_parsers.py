# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Served reasoning and tool parsers (`--reasoning-parser-plugin`, `--tool-parser-plugin`), name `muse_served`.
The two work as a pair: serve with both (serve/launch.sh does).

Reading a reply. The model writes messages, `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>`; the prompt already
holds the first `<|start|>assistant`, and with thinking off and no tools also ` to=user<|message|>`. One state machine
(`Reader`) splits the text, and a complete reply is one delta to it, so a stream adds up to the complete reply however it
is cut, in time linear in its length:
  to=self          reasoning; several blocks are joined with a newline
  to=user          content, whatever it quotes; also text with no header at all
  to=commentary    content (user-visible, sent before a tool call; the chat template renders it back to this channel)
  to=<a tool>      a tool call per complete <atem:invoke>, if the request takes calls. Anything else in there (a call cut
                   by max_tokens or malformed, a call under tool_choice "none") is left out and logged, never shown
Not told apart: a framing marker (`<|eom|>`, ...) that the model spells out in ordinary characters is read as the marker.

Constraining a reply (response_format, structured_outputs, tool_choice "required" or a named tool). `constrain` turns the
request's constraint into one grammar over the whole reply, headers and free reasoning included, that applies from the
first token; so nothing has to find the end of the reasoning. /v1/responses cannot take that: there vLLM starts the
request's own grammar at the first token of the answer, which is_reasoning_end and is_reasoning_end_streaming tell it
from the token ids. What xgrammar cannot enforce is refused: vLLM would fall back to another backend, but one server
process works with one backend, the first it needs. /v1/completions does not come through here: serve with
--structured-outputs-config.backend xgrammar, or one such request there, as the server's first with a constraint, makes
guidance the backend, which knows no structural tags: every constrained chat request then fails with a 500.
"""

from __future__ import annotations

import json
from dataclasses import replace

import regex as re

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.parser.abstract_parser import _xgrammar_supports, structured_outputs_to_format
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser, ReasoningParserManager
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
from vllm.tool_parsers.muse_glimmer_tool_parser import _NAME_RE, _PARAM_RE, MuseGlimmerToolParser
from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar

logger = init_logger("vllm.muse_parsers")

START, MESSAGE, EOM, EOT = MARKERS = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
_MARKER = re.compile("|".join(map(re.escape, MARKERS)))
_TO = re.compile(r"\s?to=([^\s<]+)$")  # what stands right before <|message|>
_BARE = re.compile(r"(?:<\|start\|>|^)\s*(?:assistant)?\s*$")  # a header without a recipient: a message to the user
_FIRST = re.compile(r"\s*(?:<\|start\|>\s*assistant)?\s*(?:to=[^\s<]+)?<\|message\|>")
_HELD = re.compile(r"(?:(?:^|\s)t|\s?to|\s?to=[^\s<]*)$")  # may grow into a header that no <|start|> announces
_CALLS, _CALLS_END = "<atem:function_calls>", "</atem:function_calls>"
_INVOKE, _INVOKE_END = "<atem:invoke", "</atem:invoke>"


def takes_calls(request) -> bool:
    return bool(getattr(request, "tools", None)) and getattr(request, "tool_choice", None) != "none"


def thinking_off(request) -> bool:
    """As serve/chat_template.jinja: only the request turns thinking off."""
    kw = getattr(request, "chat_template_kwargs", None) or {}
    efforts = (
        kw.get("reasoning_effort"),
        getattr(request, "reasoning_effort", None),
        getattr(getattr(request, "reasoning", None), "effort", None),
    )
    return kw.get("enable_thinking") is False or "none" in efforts


def answer_open(request) -> bool:
    """The prompt ends inside a message to the user: the reply starts without a header."""
    if getattr(request, "continue_final_message", False):
        return True
    generates = getattr(request, "add_generation_prompt", True)
    return thinking_off(request) and not getattr(request, "tools", None) and generates


# ---- reading


class Reader:
    """Text in, (reasoning, content, bodies of complete <atem:invoke> blocks) out. One per reply."""

    def __init__(self, request):
        self.calls = takes_calls(request)
        # A grammar that starts at the answer leaves the commentary free: it is no part of the structured output.
        whole = getattr(request, "_grammar_from_parser", False)
        self.commentary = whole or not (getattr(request, "extract_structured_outputs", lambda: None)())
        self.to = "user" if answer_open(request) else None  # recipient of the open message; None: between messages
        self.first = self.to is None  # nothing read yet: text without a header would be the answer
        self.buf = ""  # not classified yet
        self.xml = ""  # of the open tool message, from its last complete call on
        self.lost = False  # it held something that is no tool call, or one nobody asked for
        self.thought = self.said = self.called = False  # what the reply has so far
        self.gap = False  # the next reasoning text starts another block
        self.blank = ""  # white space before the first word of the content

    def feed(self, text: str, final: bool = False) -> tuple[str, str, list[str]]:
        self.buf += text
        self.out = [], [], []
        while self._step(final):
            pass
        reasoning, content, calls = self.out
        self.called = self.called or bool(calls)
        if final and self.blank and not self.called:  # beside a tool call, white space alone is no content
            content.append(self.blank)
        return "".join(reasoning), "".join(content), calls

    def _step(self, final: bool) -> bool:
        """Consume the buffer up to and including one marker; False: nothing more to do before more text comes."""
        if self.to is None:
            return self._header()
        m = _MARKER.search(self.buf)
        if m is None:
            keep = len(self.buf) if final else self._settled(self.buf)
            self._emit(self.buf[:keep])
            self.buf = self.buf[keep:]
            if final:
                self._close()
            return False
        body, marker = self.buf[: m.start()], m.group()
        to = _TO.search(body) if marker == MESSAGE else None
        self._emit(body[: to.start()] if to else body)
        self.buf = self.buf[m.start() if marker == START else m.end() :]
        if marker != MESSAGE or to:  # a stray <|message|> is only dropped
            self._close()
            if to:  # the model sometimes leaves a message without closing it, by the next one's header alone
                self._open(to.group(1))
        return True

    def _header(self) -> bool:
        if self.first:
            m = _FIRST.match(self.buf, partial=True)
            if m is not None and m.partial:
                return False
            if m is None:
                start = self.buf.lstrip()
                if self.calls and any(tag.startswith(start) for tag in (_CALLS, _INVOKE)):
                    return False
                self.first = False
                self._open("" if self.calls and start.startswith((_CALLS, _INVOKE)) else "user")
                return True
            self.first = False
        end = self.buf.find(MESSAGE)
        if end == -1:
            self.buf = self.buf[-512:]
            return False
        head = self.buf[:end]
        to = _TO.search(head)
        self.buf = self.buf[end + len(MESSAGE) :]
        self._open(to.group(1) if to else "user" if _BARE.search(head) else "nobody")
        return True

    @staticmethod
    def _settled(text: str) -> int:
        """How much of an open message can no longer turn out to be framing."""
        n = len(text)
        if (at := text.rfind("<", -len(MESSAGE))) != -1 and any(m.startswith(text[at:]) for m in MARKERS):
            n = at
        held = _HELD.search(text, max(0, n - 256), n)
        return held.start() if held else n

    def _open(self, to: str):
        self.to, self.xml, self.lost = to, "", False
        self.gap = to == "self" and self.thought

    def _close(self):
        if self.lost or self.xml.replace(_CALLS, "").replace(_CALLS_END, "").strip():
            text = self.xml.strip()  # empty: complete calls that nobody asked for
            logger.warning(
                "left out of the reply: a message to %r that is no complete, wanted tool call: %d characters, %r ... %r",
                self.to, len(text), text[:300], text[-300:],
            )  # fmt: skip
        self.to = None

    def _emit(self, text: str):
        if not text:
            return
        reasoning, content, calls = self.out
        if self.to == "self":
            reasoning.append("\n" + text if self.gap else text)
            self.thought, self.gap = True, False
        elif self.to == "user" or (self.to == "commentary" and self.commentary):
            self.said = self.said or not text.isspace()
            if self.said:
                content.append(self.blank + text)
                self.blank = ""
            else:
                self.blank += text
        elif self.to not in ("commentary", "nobody"):
            seen = max(0, len(self.xml) - len(_INVOKE_END))
            self.xml += text
            while (end := self.xml.find(_INVOKE_END, seen)) != -1:
                end += len(_INVOKE_END)
                begin = self.xml.find(_INVOKE)
                if self.calls and 0 <= begin < end:
                    calls.append(self.xml[begin:end])
                else:
                    self.lost = True
                self.xml, seen = self.xml[end:], 0


class _Answer(str):
    """The content of a complete reply, on its way to the tool parser with the tool calls found beside it."""

    calls: list[str] = []


class MuseServedReasoningParser(ReasoningParser):
    # vLLM's protocol for parsers that keep their own state: it passes each delta alone, not the whole text again. The
    # first delta ends the "reasoning phase", so the tool parser, which alone is given the request, reads the stream.
    engine_based_streaming = True

    def __init__(self, tokenizer, *args, **kwargs) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self._marker_ids = ids = [tokenizer.convert_tokens_to_ids(m) for m in MARKERS]
        self._start_id, self._message_id = ids[:2]
        self._closers = {ids[0], *ids[2:]}
        self._self_ids = {tokenizer.encode(p + "to=self", add_special_tokens=False)[-1] for p in ("", " ")}
        self._count = (0, 0, False, None)
        self._end_id = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
        self._chat = "chat_template_kwargs" in kwargs  # the engine gives none for /v1/completions

    def adjust_request(self, request):
        request.skip_special_tokens = False
        if request.tools and request.tool_choice is None:
            request.tool_choice = "auto"  # an explicit null, which vLLM's complete reply would take for "none"
        return constrain(request, _Messages(self._marker_ids, self._end_id))

    # ---- the engine's questions, for a grammar that covers the answer alone. Pure functions of the token ids.
    def _opens_answer(self, ids, at: int) -> bool:
        """ids[at] is the <|message|> of a message to the user."""
        head = list(ids[max(0, at - 16) : at])
        if self._start_id in head:
            head = head[len(head) - head[::-1].index(self._start_id) :]
        text = self.model_tokenizer.decode(head)
        to = _TO.search(text)
        return to.group(1) == "user" if to else text.strip() == "assistant"

    def is_reasoning_end(self, input_ids) -> bool:
        if not self._chat:
            return True  # a raw completion has no reasoning: its grammar holds from the first token on
        for i in range(len(input_ids) - 1, -1, -1):
            if input_ids[i] in self._closers:
                return False
            if input_ids[i] == self._message_id:
                return self._opens_answer(input_ids, i)
        return False

    def is_reasoning_end_streaming(self, input_ids, delta_ids) -> bool:
        delta = list(delta_ids)
        base = len(input_ids) - len(delta)
        return any(t == self._message_id and self._opens_answer(input_ids, base + i) for i, t in enumerate(delta))

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        return input_ids

    def count_reasoning_tokens(self, token_ids) -> int:
        # A stream (one parser per choice) is recounted on every chunk with its whole history: go on from last time.
        seen, n, inside, before = self._count
        if not 0 < seen <= len(token_ids) or token_ids[seen - 1] != before:
            seen, n, inside, before = 0, 0, False, None
        for t in token_ids[seen:]:
            if t in self._closers:
                inside = False
            elif t == self._message_id:
                inside = before in self._self_ids
            else:
                n += inside
            before = t
        self._count = (len(token_ids), n, inside, before)
        return n

    # ---- replies
    def extract_reasoning(self, model_output, request):
        reasoning, content, calls = Reader(request).feed(model_output, final=True)
        answer = _Answer(content)
        answer.calls = calls
        return reasoning or None, answer if content or calls else None

    def extract_reasoning_streaming(
        self, previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids
    ):
        return DeltaMessage(content=delta_text)

    def has_engine_confirmed_reasoning_end(self) -> bool:
        return True

    def finish_streaming(self):
        return None


class MuseServedToolParser(MuseGlimmerToolParser):
    engine_based_streaming = True  # see above

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._reader = self._request = None
        self._sent = 0

    @classmethod
    def _call(cls, xml: str, request) -> ToolCall | None:
        if not (name := _NAME_RE.search(xml)):
            logger.warning("a tool call without a name was left out of the reply")
            return None
        name = cls._normalize_name(name.group(1), cls._registered_names(request))
        # A grammar made of the tool's schema keeps its types: digits given for a string stay a string.
        strings = _string_parameters(request, name) if getattr(request, "_grammar_from_parser", False) else ()
        args = {}
        for p in _PARAM_RE.finditer(xml):
            key, value = p.group("key", "value")
            args[key] = value if key in strings else _json_or_text(value)
        return ToolCall(function=FunctionCall(name=name, arguments=json.dumps(args, ensure_ascii=False)))

    def extract_tool_calls(self, model_output, request):
        calls = [c for xml in getattr(model_output, "calls", ()) if (c := self._call(xml, request))]
        return ExtractedToolCallInformation(
            tools_called=bool(calls), tool_calls=calls, content=str(model_output) or None
        )

    def extract_tool_calls_streaming(
        self, previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
    ):
        if self._reader is None:
            self._reader, self._request = Reader(request), request
        return self._message(delta_text)

    def finish_streaming(self):
        return self._message("", final=True) if self._reader else None

    def _message(self, text: str, final: bool = False) -> DeltaMessage | None:
        reasoning, content, calls = self._reader.feed(text, final)
        out = DeltaMessage()
        if reasoning:
            out.reasoning = reasoning
        if content:
            out.content = content
        for call in filter(None, (self._call(xml, self._request) for xml in calls)):
            fn = DeltaFunctionCall(name=call.function.name, arguments=call.function.arguments)
            out.tool_calls = [
                *out.tool_calls,
                DeltaToolCall(index=self._sent, type="function", id=make_tool_call_id(), function=fn),
            ]
            self._sent += 1
        return out if reasoning or content or out.tool_calls else None


def _json_or_text(value: str):
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return value


# ---- constraining: xgrammar structural tags


def _text(value: str) -> dict:
    return {"type": "const_string", "value": value}


def _seq(*parts) -> dict:
    return {"type": "sequence", "elements": list(parts)}


def _any_of(options: list) -> dict:
    return options[0] if len(options) == 1 else {"type": "or", "elements": options}


def _star(part) -> dict:
    return {"type": "star", "content": part}


class _Messages:
    """The framing around the parts, by token id."""

    def __init__(self, marker_ids: list[int], end_id: int):
        self.start, self.message, self.eom, _ = ({"type": "token", "token": i} for i in marker_ids)
        self.free = {"type": "any_tokens", "exclude_tokens": [*marker_ids, end_id]}
        self.next = _seq(self.eom, self.start, _text("assistant"))  # closes a message and starts another

    def to(self, recipient: str, body) -> dict:
        return _seq(_text(f" to={recipient}"), self.message, body)

    def then(self, message: dict) -> dict:
        return _seq(message, self.next)


def _as_format(so: StructuredOutputsParams) -> dict:
    out = structured_outputs_to_format(so).model_dump()
    if out["type"] == "json_schema":
        out["max_whitespace_cnt"] = 64  # indentation, not white space without end
        if not re.search(r'"(?:min|max)Length"', json.dumps(out["json_schema"])):
            # xgrammar does not know this vocabulary's special tokens: to it a string may hold the token <|eom|>, which
            # would end the message. (Its `excludes` drops length bounds, so a schema with those goes without.)
            out["excludes"] = list(MARKERS)
    return out


def constrain(request, write: _Messages):
    """Make the request's constraint hold for the reply as this model writes it, or refuse the request."""
    constraint = request.extract_structured_outputs()
    forced = bool(request.tools) and request.tool_choice not in (None, "none", "auto")
    if constraint is None and not forced:
        return request
    if constraint is not None:
        validate_xgrammar_grammar(
            SamplingParams(structured_outputs=replace(constraint))
        )  # raises; may rewrite its copy
    if not isinstance(request, ChatCompletionRequest):
        if forced:
            raise VLLMValidationError(
                "tool_choice other than 'auto' or 'none' cannot be enforced for this model here; "
                "use /v1/chat/completions.",
                parameter="tool_choice",
            )
        return request  # the engine asks is_reasoning_end: the grammar starts at the answer
    inside = answer_open(request)
    if forced:
        if inside:
            raise VLLMValidationError(
                "A tool call cannot be enforced where the prompt ends inside a message to the user "
                "(continue_final_message).",
                parameter="tool_choice",
            )
        if constraint is not None:
            logger.warning_once("structured outputs are ignored where tool_choice forces a tool call.")
        answer = None
    else:
        answer = _as_format(constraint)

    if inside:
        reply = answer
    else:
        think = [] if thinking_off(request) else [write.to("self", write.free)]
        options = []
        if answer:
            options.append(_seq(*(_star(write.then(m)) for m in think), write.to("user", answer)))
        if takes_calls(request):
            before = _star(write.then(_any_of([*think, write.to("commentary", write.free)])))
            options.append(_calls(request, write, before))
        reply = _any_of(options)
    tag = {"type": "structural_tag", "format": reply}
    request.structured_outputs = StructuredOutputsParams(structural_tag=json.dumps(tag, ensure_ascii=False))
    request.response_format = None
    request._grammar_from_parser = True  # vLLM: the grammar holds from the first generated token on
    return request


def _calls(request, write: _Messages, before: dict) -> dict:
    """One tool call, or several where the request allows it, in the form of the chat template's `render_atem`."""
    named = getattr(getattr(request.tool_choice, "function", None), "name", None)
    tools = [t.function for t in request.tools if named in (None, t.function.name)]
    call = _seq(before, _any_of([write.to(fn.name, _call_body(fn)) for fn in tools]))
    if named or request.parallel_tool_calls is False:
        return call
    return _seq(call, _star(_seq(write.next, call)))


def _call_body(fn) -> dict:
    schema = fn.parameters or {}
    props, required = schema.get("properties") or {}, schema.get("required") or []
    for name in (fn.name, *props, *required):
        if not re.fullmatch(r'[^"<>&\n]+', name):
            raise VLLMValidationError(
                f"Tool calls cannot be enforced here: this model's format for them cannot hold the name {name!r}.",
                parameter="tools",
            )
    # The required parameters in the schema's order, then the others in any order.
    order = [k for k in props if k in required] + [k for k in required if k not in props]
    parts = [_parameter(_text(k), _value(props.get(k), schema)) for k in order]
    more = [_parameter(_text(k), _value(p, schema)) for k, p in props.items() if k not in required]
    if schema.get("additionalProperties") or (schema and not props and "type" not in schema):
        more.append(_parameter({"type": "regex", "pattern": r'[^"<>&\n]+'}, _value(None, schema)))
    if more:
        parts.append(_star(_any_of(more)))
    return _seq(_text(f'{_CALLS}\n{_INVOKE} name="{fn.name}">\n'), *parts, _text(f"{_INVOKE_END}\n{_CALLS_END}"))


def _parameter(name, value) -> dict:
    return _seq(
        _text('<atem:parameter name="'),
        name,
        {"type": "tag", "begin": '">', "content": value, "end": "</atem:parameter>\n"},
    )


def _resolve(prop, schema):
    """`prop` behind its local references."""
    for _ in range(16):
        ref = prop.get("$ref") if isinstance(prop, dict) else None
        if not isinstance(ref, str) or not ref.startswith("#/"):
            break
        prop = schema
        for part in ref[2:].split("/"):
            prop = prop.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(prop, dict) else None
    return prop if isinstance(prop, dict) else {}


def _string_options(prop: dict) -> list[str]:
    options = [prop["const"]] if "const" in prop else prop.get("enum") or []
    return options if all(isinstance(o, str) for o in options) else []


def _value(prop, schema) -> dict:
    """A parameter's value: strings as they are, everything else as JSON."""
    free = {"type": "any_text", "excludes": list(MARKERS)}
    prop = _resolve(prop, schema)
    if options := _string_options(prop):
        return _any_of([_text(o) for o in options])
    if prop.get("type") not in ("integer", "number", "boolean", "null", "array", "object"):
        return free  # a string (its pattern and length are not enforced), or one of several types
    whole = {**{k: schema[k] for k in ("$defs", "definitions") if k in schema}, **prop}
    constraint = StructuredOutputsParams(json=whole)
    return _as_format(
        constraint if _xgrammar_supports(constraint) else StructuredOutputsParams(json={"type": prop["type"]})
    )


def _string_parameters(request, name: str) -> set[str]:
    schema = next((t.function.parameters for t in request.tools or () if t.function.name == name), None) or {}
    props = {k: _resolve(p, schema) for k, p in (schema.get("properties") or {}).items()}
    return {k for k, p in props.items() if p.get("type") == "string" or _string_options(p)}


ReasoningParserManager.register_module("muse_served", True, MuseServedReasoningParser)
ToolParserManager.register_module("muse_served", True, MuseServedToolParser)
