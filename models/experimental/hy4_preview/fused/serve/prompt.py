# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host work of a request: chat template, tokenising (whole and incremental), the block chains the stores are
searched with, and the detokeniser of a stream. Tokenizer and template of Hy4-preview (``tokenizer.json``,
``chat_template.jinja``); no torch, no ttnn.

Incremental tokenising. A prompt is 97 % the previous prompt of its conversation, and the whole tokenisation is
about 2 us per token (190 ms at 94K tokens, 1.7 s at 700K: ``bench_host.py``). The rendered text is cut at the
template's turn-start token: a special token is taken out of the text before the BPE sees it (``normalized:
false``), so the ids of everything before one do not depend on what follows it. Per conversation the host keeps
the rendered text, its ids and the (character, token) position of every turn start; a new prompt is rendered,
its longest common prefix with a stored text is found through a chain of text-block digests, and only the text
from the last turn start that lies whole inside the common prefix is tokenised. ``tests/test_prompt.py`` holds
the result against the whole tokenisation on consecutive turns captured from the AgentX client.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from tokenizers import Tokenizer

from models.experimental.hy4_preview.fused.serve.scheduler import block_chain

TEXT_BLOCK = 8192  # characters of a text block of the digest chain
HASH_PIECE = 2047  # bytes a hash update takes at once (hashlib keeps the GIL below 2,048)


def compile_template(source: str):
    """The chat template as transformers compiles it (``chat_template_utils._compile_jinja_template``)."""
    import jinja2
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt):
        from datetime import datetime

        return datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env.from_string(source)


def text_chain(text: str, reuse: Optional[list] = None, reuse_blocks: int = 0, stop=None) -> list:
    """Digest chain over blocks of ``TEXT_BLOCK`` characters. ``stop(digest)``: end at the first digest for which
    it returns True (the caller looks digests up as they come and stops at the first unknown one)."""
    out = list(reuse[:reuse_blocks]) if reuse else []
    h = out[-1] if out else b""
    for k in range(len(out), len(text) // TEXT_BLOCK):
        m = hashlib.blake2b(h, digest_size=16)
        # (in pieces under 2,048 bytes: hashlib releases the GIL for a larger buffer, and a host thread that gives
        # the GIL up waits a switch interval (1 ms) for it while the device thread spins: 0.7 ms a block, 40 ms of a
        # 440K-character prompt's lookup in r21. The digest is the same: update is a stream)
        data = memoryview(text[k * TEXT_BLOCK : (k + 1) * TEXT_BLOCK].encode("utf-8", "surrogatepass"))
        for at in range(0, len(data), HASH_PIECE):
            m.update(data[at : at + HASH_PIECE])
        h = m.digest()
        if stop is not None and stop(h):
            break
        out.append(h)
    return out


def common_prefix_chars(a: str, b: str, start: int = 0, block: int = 65536) -> int:
    """Length of the common prefix of two strings that are known to agree on [0, start)."""
    n = min(len(a), len(b))
    k = start
    while k < n and a[k : min(k + block, n)] == b[k : min(k + block, n)]:
        k += block
    if k >= n:
        return n
    lo, hi = k, min(k + block, n)  # a[lo:hi] != b[lo:hi]: the first difference is inside
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass
class Entry:
    """What the host keeps of a conversation's last prompt. Never modified after it is made."""

    text: str
    ids: np.ndarray  # int32
    turn_chars: np.ndarray  # character offset of every turn-start token
    turn_tokens: np.ndarray  # its index in ids
    tchain: list  # text-block digests
    kchain: list  # 4096-token block digests (the KV store's PrefixIndex chain)


@dataclass
class Encoded:
    ids: np.ndarray
    kchain: list
    reused_tokens: int = 0  # ids taken from a stored prompt
    encoded_chars: int = 0  # characters that went through the tokenizer
    timing: dict = field(default_factory=dict)  # seconds: template, lookup, encode, chain


class PromptEncoder:
    def __init__(self, model_dir: str, incremental: bool = True, cache_entries: int = 256, chunk: int = 4096):
        d = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        cfg = json.loads((d / "tokenizer_config.json").read_text())
        self.special = {k: v for k, v in cfg.items() if k.endswith("_token") and isinstance(v, str)}
        self.template = compile_template((d / "chat_template.jinja").read_text())
        gen = json.loads((d / "generation_config.json").read_text())
        self.eos_id = gen.get("eos_token_id")
        self.turn_token = cfg["bos_token"]  # the template opens every turn with it
        self.turn_id = self.tokenizer.token_to_id(self.turn_token)
        assert self.turn_id is not None
        self.incremental, self.cache_entries, self.chunk = incremental, cache_entries, chunk
        self._lock = threading.Lock()
        self._entries: OrderedDict = OrderedDict()  # entry id -> Entry, least recently used first
        self._owner = {}  # text-block digest -> (entry id, blocks)
        self._next = 0
        self.stats = {"whole": 0, "incremental": 0, "fallback": 0, "reused_tokens": 0, "encoded_tokens": 0}

    # ---- template --------------------------------------------------------------------------------------------------
    def render(self, body: dict) -> str:
        kw = dict(body.get("chat_template_kwargs") or {})
        for k in ("reasoning_effort",):
            if k in body:
                kw.setdefault(k, body[k])
        return self.template.render(
            messages=body["messages"], tools=body.get("tools"), documents=body.get("documents"),
            add_generation_prompt=True, **self.special, **kw,
        )  # fmt: skip

    # ---- tokenising ------------------------------------------------------------------------------------------------
    def encode_whole(self, text: str) -> np.ndarray:
        # encode_batch_fast releases the GIL and computes no offsets; encode() holds the GIL for the whole
        # tokenisation (1.6 s at 700K tokens), which would stop the device thread (bench_host.py)
        return np.asarray(self.tokenizer.encode_batch_fast([text], add_special_tokens=False)[0].ids, dtype=np.int32)

    def _turns(self, text: str, ids: np.ndarray, char0: int = 0, tok0: int = 0):
        """(character, token) positions of the turn-start tokens of ``text`` (= ``ids``), or None when the two
        counts differ (then the positions cannot be paired and the prompt is not reused)."""
        chars, at, step = [], text.find(self.turn_token), len(self.turn_token)
        while at >= 0:
            chars.append(at)
            at = text.find(self.turn_token, at + step)
        toks = np.nonzero(ids == self.turn_id)[0]
        if len(chars) != len(toks):
            return None
        return np.asarray(chars, dtype=np.int64) + char0, toks.astype(np.int64) + tok0

    def _lookup(self, text: str):
        """The stored prompt with the longest common text prefix: (entry id, entry, whole text blocks shared)."""
        best = [None, 0]

        def stop(h):
            hit = self._owner.get(h)
            if hit is None:
                return True
            best[0], best[1] = hit[0], hit[1]
            return False

        with self._lock:
            text_chain(text, stop=stop)
            eid = best[0]
            entry = self._entries.get(eid) if eid is not None else None
            if entry is not None:
                self._entries.move_to_end(eid)
        return eid, entry, (best[1] if entry is not None else 0)

    def _store(self, entry: Entry, replace: Optional[int]) -> None:
        with self._lock:
            if replace is not None and replace in self._entries:
                self._drop(replace)
            self._next += 1
            eid = self._next
            self._entries[eid] = entry
            for blocks, h in enumerate(entry.tchain, start=1):
                self._owner[h] = (eid, blocks)
            while len(self._entries) > self.cache_entries:
                self._drop(next(iter(self._entries)))

    def _drop(self, eid: int) -> None:
        entry = self._entries.pop(eid)
        for h in entry.tchain:
            if self._owner.get(h, (None,))[0] == eid:
                del self._owner[h]

    def encode(self, text: str) -> Encoded:
        """ids of a rendered prompt, through the stored prompts when ``incremental``."""
        t = {}
        t0 = time.perf_counter()
        eid = entry = None
        blocks = 0
        if self.incremental:
            eid, entry, blocks = self._lookup(text)
        cut_char = cut_tok = 0
        if entry is not None:
            lcp = common_prefix_chars(entry.text, text, start=blocks * TEXT_BLOCK)
            # the last turn start whose token lies whole inside the common prefix
            j = int(np.searchsorted(entry.turn_chars, lcp - len(self.turn_token), side="right")) - 1
            if j >= 0:
                cut_char, cut_tok = int(entry.turn_chars[j]), int(entry.turn_tokens[j])
        t["lookup"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tail = self.encode_whole(text[cut_char:]) if cut_char else self.encode_whole(text)
        t["encode"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        turns = self._turns(text[cut_char:], tail, cut_char, cut_tok)
        if cut_tok and turns is not None:
            ids = np.concatenate([entry.ids[:cut_tok], tail])
            j = int(np.searchsorted(entry.turn_tokens, cut_tok, side="left"))
            turn_chars = np.concatenate([entry.turn_chars[:j], turns[0]])
            turn_tokens = np.concatenate([entry.turn_tokens[:j], turns[1]])
            kchain = block_chain(ids, self.chunk, reuse=entry.kchain, reuse_tokens=cut_tok)
            tchain = text_chain(text, reuse=entry.tchain, reuse_blocks=blocks)
            mode = "incremental"
        else:
            if cut_tok:  # the turn tokens of the tail could not be paired with the text: tokenise it whole
                t1 = time.perf_counter()
                tail = self.encode_whole(text)
                t["encode"] += time.perf_counter() - t1
                turns = self._turns(text, tail)
                cut_char = cut_tok = 0
                mode = "fallback"
            else:
                mode = "whole"
            ids = tail
            kchain = block_chain(ids, self.chunk)
            tchain = text_chain(text)
            turn_chars, turn_tokens = turns if turns is not None else (np.zeros(0, np.int64), np.zeros(0, np.int64))
        t["chain"] = time.perf_counter() - t0
        self.stats[mode] += 1
        self.stats["reused_tokens"] += cut_tok
        self.stats["encoded_tokens"] += len(tail)
        if self.incremental:
            # the new prompt takes the place of the stored one it continues (half of its blocks or more shared)
            replace = eid if entry is not None and 2 * blocks >= len(entry.tchain) else None
            self._store(Entry(text, ids, turn_chars, turn_tokens, tchain, kchain), replace)
        return Encoded(ids=ids, kchain=kchain, reused_tokens=cut_tok, encoded_chars=len(text) - cut_char, timing=t)

    def prepare(self, body: dict) -> Encoded:
        """Template + ids of a chat-completion body."""
        t0 = time.perf_counter()
        text = self.render(body)
        t_template = time.perf_counter() - t0
        enc = self.encode(text)
        enc.timing["template"] = t_template
        return enc

    # ---- output ----------------------------------------------------------------------------------------------------
    def detokenizer(self) -> "Detokenizer":
        return Detokenizer(self.tokenizer)

    def split_detokenizer(self, thinking: bool) -> "SplitDetokenizer | None":
        """The detokenizer that tells reasoning from content, or None when the tokenizer has no think tokens."""
        ids = think_ids(self.tokenizer)
        return None if ids is None else SplitDetokenizer(self.tokenizer, thinking, ids)


class Detokenizer:
    """Text of a stream of ids, one id at a time; holds back what is not a whole character yet."""

    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool = True):
        from tokenizers.decoders import DecodeStream

        self._tok = tokenizer
        self._stream = DecodeStream(skip_special_tokens=skip_special_tokens)

    def step(self, token_id: int) -> str:
        return self._stream.step(self._tok, token_id) or ""


THINK_START, THINK_END = "<think:opensource>", "</think:opensource>"


def think_ids(tokenizer: Tokenizer):
    """(think-start id, think-end id) of the tokenizer, or None when it has no think tokens."""
    ids = (tokenizer.token_to_id(THINK_START), tokenizer.token_to_id(THINK_END))
    return None if None in ids else ids


class SplitDetokenizer:
    """Text of a stream of ids in two kinds, as vLLM's ``hy_v4`` reasoning parser gives it (and decode_server.py's
    TextStream, the server of the GPQA record of 2026-11-23): ("reasoning", piece) for every id up to the think-end
    id when the request thinks (the template ended the prompt with the think-start token), ("content", piece) after
    it. The think ids themselves give no text and are not reasoning tokens. ``step`` returns None for them."""

    def __init__(self, tokenizer: Tokenizer, thinking: bool, ids: tuple):
        from tokenizers.decoders import DecodeStream

        self._tok, self._new = tokenizer, lambda: DecodeStream(skip_special_tokens=True)
        self._stream = self._new()
        self.kind = "reasoning" if thinking else "content"
        self.start_id, self.end_id = ids
        self.reasoning_tokens = 0

    def step(self, token_id: int):
        """(kind, piece) for one more id; None for a think id (the end one turns the kind to "content")."""
        if token_id in (self.start_id, self.end_id):
            if token_id == self.end_id and self.kind == "reasoning":
                self.kind, self._stream = "content", self._new()
            return None
        if self.kind == "reasoning":
            self.reasoning_tokens += 1
        return self.kind, self._stream.step(self._tok, token_id) or ""
