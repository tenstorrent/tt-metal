# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Served reasoning and tool parsers (`--reasoning-parser-plugin`, `--tool-parser-plugin`), name `muse_served`.

vLLM's own muse_glimmer parsers, with what serving needs on top:
  * thinking off (serve/chat_template.jinja): the prompt already ends in `to=user<|message|>`, so the reply carries no
    channel header. The stock parser then streams nothing at all; here the header is put back before parsing.
  * streaming cost: the stock parser decodes every output token and rescans the whole text on each delta (quadratic in
    the reply's length, on the API server's event loop). Here one state machine consumes only the new text.
  * reasoning tokens are counted (usage.completion_tokens_details); the stock parser reports 0.
  * `to=commentary` text (user-visible, sent before a tool call) is returned as message content. The chat template
    renders content + tool_calls back to exactly that channel; the stock parser loses it.
Without streaming the split of reasoning and answer is the stock parser's.
"""
from __future__ import annotations

import regex as re

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
from vllm.reasoning.muse_glimmer_reasoning_parser import (
    _CHANNEL_HEADER_RE,
    _EOM,
    _EOT,
    _STRIP_REASONING_RE,
    MuseGlimmerReasoningParser,
    _trim_open_body,
)
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser

USER_HEADER = "to=user<|message|>"
_COMMENTARY_RE = re.compile(
    r"(?:<\|start\|>assistant\s*)?to=commentary<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|(?=<\|start\|>)|$)", re.DOTALL
)
_TEXT_CHANNELS = ("user", "commentary")
_INVOKE = ("<atem:function_calls>", "<atem:invoke")


def _split_commentary(text: str) -> tuple[str, str]:
    """(commentary text, `text` without its commentary messages)"""
    parts = _COMMENTARY_RE.findall(text)
    return "".join(parts), _COMMENTARY_RE.sub("", text) if parts else text


class MuseServedReasoningParser(MuseGlimmerReasoningParser):
    def __init__(self, tokenizer, *args, **kwargs) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self._start_id = tokenizer.convert_tokens_to_ids("<|start|>")
        self._user_tail = tokenizer.encode("<|start|>assistant " + USER_HEADER, add_special_tokens=False)
        self._streaming, self._count = False, (0, 0, False, None)
        self._message_id = tokenizer.convert_tokens_to_ids("<|message|>")
        self._closers = {self._start_id, *(tokenizer.convert_tokens_to_ids(m) for m in (_EOM, _EOT))}
        self._self_ids = {tokenizer.encode(p + "to=self", add_special_tokens=False)[-1] for p in ("", " ")}
        self._buf = ""  # text not classified yet
        self._body: str | None = None  # the open message's recipient; None: looking for a header
        self._muted = False  # the open answer turned out to hold tool XML
        self._tool_text: str | None = None  # everything from the first tool header on
        self._handed_off = False

    # ---- thinking off
    @staticmethod
    def _headerless(request) -> bool:
        kw = getattr(request, "chat_template_kwargs", None) or {}
        off = kw.get("enable_thinking") is False or "none" in (
            kw.get("reasoning_effort"),
            getattr(request, "reasoning_effort", None),
        )
        return off and not getattr(request, "tools", None) and getattr(request, "add_generation_prompt", True)

    def adjust_initial_state_from_prompt(self, prompt_token_ids) -> None:
        n = len(self._user_tail)
        if list(prompt_token_ids[-n:]) == self._user_tail:
            self._body = "user"

    def is_reasoning_end(self, input_ids) -> bool:
        # Only the text after the last `<|start|>` can decide it: decode that, not a whole 100K-token prompt.
        ids = list(input_ids)
        for i in range(len(ids) - 1, -1, -1):
            if ids[i] == self._start_id:
                ids = ids[i:]
                break
        return super().is_reasoning_end(ids)

    def count_reasoning_tokens(self, token_ids) -> int:
        # A stream (one parser per choice) is recounted on every chunk with its whole history: go on from last time.
        seen, n, inside, before = self._count if self._streaming else (0, 0, False, None)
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

    # ---- complete replies
    def extract_reasoning(self, model_output, request):
        if self._headerless(request):
            model_output = USER_HEADER + model_output
        reasoning, content = super().extract_reasoning(model_output, request)
        if content and any(m in content for m in _INVOKE):
            return reasoning, content  # the tool parser takes the commentary out of it
        said, _ = _split_commentary(model_output)
        return reasoning, (said + (content or "")) or None

    # ---- streams
    def _feed(self, delta: str) -> tuple[str, str]:
        """Consume new text -> (reasoning, content) to emit now."""
        if self._tool_text is not None:
            self._tool_text += delta
        buf = self._buf + delta
        reasoning, content = [], []

        def emit(text):
            if self._body == "self":
                reasoning.append(text)
            elif self._body in _TEXT_CHANNELS and not self._muted:
                content.append(text)

        while buf:
            header = _CHANNEL_HEADER_RE.search(buf)
            if self._body is None:
                if header is None:
                    break
                self._body, self._muted = header.group("recipient"), False
                if self._body not in ("self", *_TEXT_CHANNELS) and self._tool_text is None:
                    self._tool_text = buf[header.start() :]
                buf = buf[header.end() :]
                continue
            ends = [(p, len(m)) for m in (_EOM, _EOT) if (p := buf.find(m)) != -1]
            if header is not None:
                ends.append((header.start(), 0))
            end, skip = min(ends) if ends else (None, 0)
            text = buf[:end] if ends else _trim_open_body(buf)
            if self._body == "user" and not self._muted:
                cut = min((p for m in _INVOKE if (p := text.find(m)) != -1), default=-1)
                if cut != -1:  # tool XML quoted in an answer is never shown
                    emit(text[:cut])
                    self._muted, text = True, ""
                elif not ends and (p := text.rfind("<")) != -1 and any(m.startswith(text[p:]) for m in _INVOKE):
                    text = text[:p]
            emit(text)
            if not ends:
                buf = buf[len(text) :] if not self._muted else buf[len(_trim_open_body(buf)) :]
                break
            buf, self._body = buf[end + skip :], None
        self._buf = buf
        return "".join(reasoning), "".join(content)

    def extract_reasoning_streaming(
        self, previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids
    ):
        self._streaming = True
        reasoning, content = self._feed(delta_text)
        if not self._handed_off and self._tool_text and any(m in self._tool_text for m in _INVOKE):
            self._handed_off = True
            # parse_delta rebuilds the tool parser's text from this message's content; what was said before the
            # call in this same delta goes along as a commentary message (the tool parser returns it as content).
            head = f"to=commentary<|message|>{content}<|eom|><|start|>assistant " if content else ""
            return DeltaMessage(
                reasoning=reasoning or None, content=head + _STRIP_REASONING_RE.sub("", self._tool_text)
            )
        if reasoning or content:
            return DeltaMessage(reasoning=reasoning or None, content=content or None)
        return None

    def is_reasoning_end_streaming(self, input_ids, delta_ids) -> bool:
        return self._handed_off

    def get_streaming_fallback_content(self, previous_text, request):
        # The stream ended: a held-back tail of an answer that looked like the start of a marker is plain text.
        tail, self._buf = self._buf, ""
        return tail if tail and self._body in _TEXT_CHANNELS and not self._muted else None


class MuseServedToolParser(MuseGlimmerToolParser):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._said = 0
        self._in_call = False  # the stream's open message is a tool call

    def extract_tool_calls(self, model_output, request):
        said, rest = _split_commentary(model_output)
        out = super().extract_tool_calls(rest, request)
        if said:
            out.content = said + (out.content or "")
        return out

    def extract_tool_calls_streaming(
        self, previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
    ):
        # Inside a call nothing is emitted until it closes: do not rescan a long one on every delta.
        new = current_text[max(0, len(previous_text) - 16) :]
        if previous_text and self._in_call and "<|" not in new and "</atem:invoke>" not in new:
            return None
        last = None
        for last in _CHANNEL_HEADER_RE.finditer(current_text):
            pass
        self._in_call = (
            last is not None
            and last.group("recipient") not in ("self", *_TEXT_CHANNELS)
            and "<|" not in current_text[last.end() :]
        )
        said, rest = _split_commentary(current_text)
        if not said:
            return super().extract_tool_calls_streaming(
                previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
            )
        said = _trim_open_body(said)
        out = super().extract_tool_calls_streaming(
            _split_commentary(previous_text)[1], rest, delta_text, previous_token_ids, current_token_ids,
            delta_token_ids, request,
        )  # fmt: skip
        new, self._said = said[self._said :], max(self._said, len(said))
        if new:
            out = out or DeltaMessage()
            out.content = new + (out.content or "")
        return out


ReasoningParserManager.register_module("muse_served", True, MuseServedReasoningParser)
ToolParserManager.register_module("muse_served", True, MuseServedToolParser)
