"""Tokenization for the reference: mistral_common with the checkpoint's tekken.json, standard ChatCompletionRequest.

encode_chat(messages, tools=None) -> list[int] encodes a chat exactly as the server's request encoder does
(reasoning_effort "high", the card's default, set explicitly). Messages are dicts in OpenAI form
({"role": "system"|"user"|"assistant"|"tool", "content": ..., "tool_calls": [...], "tool_call_id": ...}).
"""
from __future__ import annotations

import os
from functools import lru_cache

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from .model import CKPT


@lru_cache(None)
def tokenizer() -> MistralTokenizer:
    return MistralTokenizer.from_file(os.path.join(CKPT, "tekken.json"))


def encode_chat(messages, tools=None, reasoning_effort="high", continue_final=False):
    req = {"messages": messages, "reasoning_effort": reasoning_effort}
    if tools:
        req["tools"] = tools
    r = ChatCompletionRequest.model_validate(req)
    if continue_final:
        r = ChatCompletionRequest.model_validate({**req, "continue_final_message": True})
    return tokenizer().encode_chat_completion(r).tokens


def encode_text(text: str, bos=True):
    t = tokenizer().instruct_tokenizer.tokenizer
    return t.encode(text, bos=bos, eos=False)


def decode(ids, special=True):
    t = tokenizer().instruct_tokenizer.tokenizer
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    return t.decode(list(ids), special_token_policy=SpecialTokenPolicy.KEEP if special else SpecialTokenPolicy.IGNORE)


def piece(i):
    return decode([i])
