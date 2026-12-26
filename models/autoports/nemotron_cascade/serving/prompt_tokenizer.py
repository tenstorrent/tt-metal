# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reuse the unchanged, fully rendered prefix of a Cascade chat request."""

from array import array
from collections import OrderedDict
from copy import copy
from functools import wraps
from threading import RLock
from time import monotonic

MARKER = "<think>"
MAX_BYTES = 512 * 1024
MAX_IDS = 131072
LIFETIME = 300
ALLOWED = {
    "conversation",
    "chat_template",
    "tools",
    "documents",
    "tokenize",
    "return_dict",
    "continue_final_message",
    "add_generation_prompt",
    "enable_thinking",
    "truncate_history_thinking",
}


def cacheable(kwargs, template, *, tokenized):
    return not (
        kwargs.keys() - ALLOWED
        or kwargs.get("tokenize") is not tokenized
        or kwargs.get("return_dict") is not False
        or kwargs.get("add_generation_prompt") is not True
        or kwargs.get("continue_final_message")
        or kwargs.get("documents") is not None
        or kwargs.get("enable_thinking", True) is not True
        or kwargs.get("truncate_history_thinking", False) is not False
        or kwargs.get("chat_template") not in (None, template)
    )


def settings(tokenizer):
    # Capture mutable tokenization options, including the exact added-token
    # rules that fence a cached prefix from any BPE merge in the suffix.
    backend = tokenizer.backend_tokenizer
    model = backend.model
    return (
        backend,
        backend.get_vocab_size(),
        backend.encode_special_tokens,
        repr(backend.get_added_tokens_decoder()),
        repr(backend.normalizer),
        repr(backend.pre_tokenizer),
        repr(backend.post_processor),
        repr(backend.truncation),
        repr(backend.padding),
        model.byte_fallback,
        model.continuing_subword_prefix,
        model.dropout,
        model.end_of_word_suffix,
        model.fuse_unk,
        model.ignore_merges,
        model.unk_token,
        tokenizer.chat_template,
        tokenizer.split_special_tokens,
        tokenizer.model_max_length,
        tokenizer.truncation_side,
        tokenizer.padding_side,
    )


def eligible(tokenizer):
    raw = tokenizer.backend_tokenizer
    if type(raw.model).__name__ != "BPE" or raw.model.dropout is not None or raw.normalizer is not None:
        return False
    if raw.get_vocab_size() != 131072 or raw.padding or raw.truncation or raw.encode_special_tokens:
        return False
    added = raw.get_added_tokens_decoder()
    marker = added.get(12)
    return (
        marker is not None
        and marker.content == MARKER
        and not (marker.lstrip or marker.rstrip or marker.normalized or marker.single_word)
        and not any(MARKER in t.content for k, t in added.items() if k != 12)
        and tokenizer.encode(MARKER, add_special_tokens=False) == [12]
    )


def with_template_cache(tokenizer, capacity=16):
    """Decorate only this tokenizer instance. A serialized copy starts empty."""
    if not 1 <= capacity <= 16:
        raise ValueError("A chat cache holds between one and sixteen prefixes")
    if not eligible(tokenizer):
        return tokenizer
    original = settings(tokenizer)

    def unchanged(current):
        try:
            return settings(current) == original
        except (AttributeError, TypeError, ValueError):
            # A replacement backend may have a different model API.
            return False

    entries = OrderedDict()
    lock = RLock()
    hits = 0
    reused_ids = 0
    template = tokenizer.chat_template

    class HistoryTokenizer(type(tokenizer)):
        def __reduce__(self):
            return with_template_cache, (tokenizer, capacity)

        def cascade_cache_info(self):
            with lock:
                return dict(entries=len(entries), hits=hits, reused_ids=reused_ids)

        @wraps(type(tokenizer).apply_chat_template)
        def apply_chat_template(self, conversation, *args, **kwargs):
            plain = super().apply_chat_template
            if (
                args
                or not isinstance(conversation, list)
                or not conversation
                or not isinstance(conversation[0], dict)
                or not cacheable(kwargs, template, tokenized=True)
                or not unchanged(self)
            ):
                return plain(conversation, *args, **kwargs)

            # Always render the entire chat. No messages, tools, template
            # variables or user-supplied IDs are inferred from cache state.
            render = {k: v for k, v in kwargs.items() if k not in ("tokenize", "return_dict")}
            text = plain(conversation, tokenize=False, **render)
            ids = self.cascade_rendered_ids(text)
            return ids if ids is not None else plain(conversation, **kwargs)

        def cascade_rendered_ids(self, text):
            nonlocal hits, reused_ids
            if not isinstance(text, str) or not text.endswith(MARKER) or not unchanged(self):
                return None
            data = text.encode("utf-8")
            if len(data) > MAX_BYTES:
                return None

            with lock:
                now = monotonic()
                for key in list(entries):
                    if now - entries[key][0] >= LIFETIME:
                        del entries[key]
                # Compare every input byte. Prefix length, hashes and
                # caller-supplied cache keys never authorize a hit.
                match = max((k for k in entries if data.startswith(k)), key=len, default=None)
                if match is not None:
                    saved = entries[match][1]
                    entries.move_to_end(match)
            identical = match is not None and len(match) == len(data)
            if match is None:
                ids = self.encode(text, add_special_tokens=False)
            elif identical:
                # An exact hit already ended with the verified delimiter.
                # Do not re-tokenize it or refresh the retention clock.
                ids = saved.tolist()
                ids.append(12)
            else:
                # Re-encode the delimiter so the suffix sees exactly the
                # same tokenizer boundary as in a full call.
                suffix = data[len(match) - len(MARKER) :].decode("utf-8")
                tail = self.encode(suffix, add_special_tokens=False)
                if not tail or tail[0] != 12:
                    return None
                ids = saved.tolist()
                ids.extend(tail)

            if not unchanged(self) or not ids or ids[-1] != 12:
                return None
            with lock:
                if match is not None:
                    hits += 1
                    reused_ids += len(saved) + int(identical)
                if not identical and len(ids) <= MAX_IDS:
                    # A fresh array is independent of the returned list.
                    entries[data] = monotonic(), array("I", ids[:-1])
                    entries.move_to_end(data)
                    if len(entries) > capacity:
                        entries.popitem(last=False)
            return ids

    decorated = copy(tokenizer)
    decorated.__class__ = HistoryTokenizer
    return decorated


class CascadeTokenizer:
    @classmethod
    def from_pretrained(cls, path, *args, **kwargs):
        from vllm.tokenizers.hf import CachedHfTokenizer

        return with_template_cache(CachedHfTokenizer.from_pretrained(path, *args, **kwargs))
