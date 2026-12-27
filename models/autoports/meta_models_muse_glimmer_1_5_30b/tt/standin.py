# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A toy model behind the vLLM adapter: implements tt/MODEL_API.md on the host and checks the caller's side of it.

Each KV cell holds (token, position, hash of the text so far, reply state). The next token is a function of the hash in
the previous cell, read through the page table as attention would. So a wrong block, position, prefix hit, resume or
token feedback raises here, or changes the text, instead of passing silently. The text is a well-formed Muse reply
(reasoning, then an answer made of words), so parsers, stop tokens, sampling parameters and usage counts work.

  MUSE_STANDIN_STEP_MS       device time of a decode step (default 0)
  MUSE_STANDIN_PREFILL_TPS   prefill tokens/s (default 0: instant)
  MUSE_STANDIN_CYCLE_MS      device time of a speculation cycle (default 0)
  MUSE_STANDIN_ACCEPT        chance that a draft is right (default 0.8)
  MUSE_STANDIN_WORDS         mean length of the reasoning and of the answer (default 24)
"""
from __future__ import annotations

import glob
import os
import time

import numpy as np
from loguru import logger

from . import sampling_ref as ref
from .packing import chunks

START, MESSAGE, EOM, EOT, EOS = 200022, 200023, 200007, 200008, 200001
ASSISTANT, TO, SELF, USER = 140680, 328, 19669, 76976
# reply states
TEXT, OPENED, HEAD, RECIPIENT, TO_SELF, TO_USER, THINK, ANSWER, CLOSED = range(9)
M64 = (1 << 64) - 1


def mix(h: int, token: int) -> int:
    h = ((h ^ token) * 0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03) & M64
    return h ^ (h >> 29)


def next_state(state: int, token: int) -> int:
    """(what the text so far is waiting for) -> after one more token. Bits: mode | thought << 4 | count << 8."""
    mode, thought, count = state & 15, (state >> 4) & 1, state >> 8
    if token == START:
        return OPENED | thought << 4
    if mode == OPENED:
        return HEAD | thought << 4 if token == ASSISTANT else TEXT
    if mode == HEAD and token == TO:
        return RECIPIENT | thought << 4
    if mode == RECIPIENT and token in (SELF, USER):
        return (TO_SELF if token == SELF else TO_USER) | thought << 4
    if mode in (TO_SELF, TO_USER) and token == MESSAGE:
        return THINK if mode == TO_SELF else ANSWER | thought << 4
    if token == EOM:
        return CLOSED | (1 << 4 if mode == THINK else thought << 4)
    if mode in (THINK, ANSWER) and token != EOT:
        return mode | thought << 4 | (count + 1) << 8
    return TEXT


def token_seed(token) -> int:
    return int(token) & 0x7FFFFFFF


class _Ready:
    """A finished-at time standing in for a device event."""

    def __init__(self, at):
        self.at = at

    def wait(self):
        time.sleep(max(0.0, self.at - time.monotonic()))


def _fabric():
    import ttnn

    if getattr(ttnn, "IS_FAKE", False):
        return None
    from .device import FABRIC  # on the boards the mesh opens as the model's does

    return FABRIC


class Generator:
    decode_batch_sizes = (1, 4, 8, 16)
    prefill_align = 128  # as tt/generator.py
    spec_lanes = {r: {g: ((0, ms),) for g in groups} for r, groups, ms in ((32, (8, 16), 27.0), (16, (1, 2, 4, 8), 21.5), (8, (1, 2), 17.4))}
    fabric_config = _fabric()

    @classmethod
    def build(cls, hf_config, mesh_device, *, max_batch, max_seq_len):
        self = cls()
        self.max_batch, self.max_seq_len = max_batch, max_seq_len
        self.step_s = float(os.environ.get("MUSE_STANDIN_STEP_MS", 0)) / 1e3
        self.cycle_s = float(os.environ.get("MUSE_STANDIN_CYCLE_MS", 0)) / 1e3
        self.prefill_tps = float(os.environ.get("MUSE_STANDIN_PREFILL_TPS", 0))
        self.mean = int(os.environ.get("MUSE_STANDIN_WORDS", 24))
        self.busy_until = 0.0
        words, self.copy_after = self._vocabulary()
        self.favourites, self.words = words[:3], words[3:]
        self.checked = dict.fromkeys(
            "prefix_tokens reload_tokens decode_rows steady_steps unaligned_ends shared_rows spec_cycles single_tokens prefill_chunks shared_chunks".split(), 0
        )
        self._warm, self._said = set(), time.monotonic()
        return self

    @staticmethod
    def _vocabulary():
        from transformers import AutoTokenizer

        snap = glob.glob(os.environ["HF_HOME"] + "/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*")[0]
        tok = AutoTokenizer.from_pretrained(snap)
        words = [i for i in range(1000, 9000) if (w := tok.decode([i])).startswith(" ") and w[1:].isalpha()]
        return np.array(words[:600]), tok.encode(" commentary:", add_special_tokens=False)

    def allocate_kv(self, num_blocks, block, table_width):
        self.block, self.num_blocks = block, num_blocks
        self.tok = np.full((num_blocks + 2, block), -1, np.int32)
        self.pos = np.full((num_blocks + 2, block), -1, np.int64)
        self.hash = np.zeros((num_blocks + 2, block), np.uint64)
        self.state = np.zeros((num_blocks + 2, block), np.int64)
        self.table = np.zeros((self.max_batch, table_width), np.int32)
        self.token_in = np.zeros(self.max_batch, np.int32)
        self.position = np.full(self.max_batch, -1, np.int64)
        self.params = [None] * self.max_batch
        self.seed = [0] * self.max_batch
        self.resident = None  # batch size whose inputs the device holds

    def warmup_prefill(self, trace):
        self._warm.add(("prefill", trace))

    def warmup_decode(self, trace):
        self._warm.add(("decode", trace))

    # ---- the toy
    def _write(self, block, off, token, position, h, state):
        assert 0 < block < self.num_blocks, f"KV write to block {block} (0 is the null block) at position {position}"
        self.tok[block, off], self.pos[block, off] = token, position
        self.hash[block, off], self.state[block, off] = h, state

    def _read_back(self, blocks, n, tokens=None):
        """The row's KV [0, n) through its blocks must be that text, position by position."""
        if n == 0:
            return
        b = blocks[: -(-n // self.block)]
        assert (b > 0).all() and (b < self.num_blocks).all(), f"unallocated block in {b[:8]}.. for {n} tokens"
        assert len(np.unique(b)) == len(b), "a block appears twice in one row"
        at = np.flatnonzero(self.pos[b].reshape(-1)[:n] != np.arange(n))
        assert not at.size, f"KV holds position {self.pos[b].reshape(-1)[at[0]]} at {at[0]} ({at.size} of {n} wrong)"
        if tokens is not None:
            at = np.flatnonzero(self.tok[b].reshape(-1)[:n] != tokens[:n])
            assert not at.size, f"KV holds another request's token at {at[0]} ({at.size} of {n} wrong)"

    def _candidates(self, blocks, p):
        """ids, values of the next-token logits after position p (best first); every other id is at -30."""
        cell = blocks[p // self.block], p % self.block
        h, state = int(self.hash[cell]), int(self.state[cell])
        mode, thought, count = state & 15, (state >> 4) & 1, state >> 8
        forced = {
            OPENED: ASSISTANT,
            HEAD: TO,
            RECIPIENT: USER if thought else SELF,
            TO_SELF: MESSAGE,
            TO_USER: MESSAGE,
            CLOSED: START,
        }.get(mode)  # raw text, thinking, an answer: words
        if mode == ANSWER and p < 2000:
            text = self.tok[blocks[: p // self.block + 1]].reshape(-1)[: p + 1]
            n = len(self.copy_after)
            at = [i for i in np.flatnonzero(text[: p + 1 - n] == self.copy_after[0])
                  if (text[i : i + n] == self.copy_after).all()]  # fmt: skip
            if at:
                forced = int(text[at[-1] + n + count])
        # Thinking ends by chance after half the mean; an answer has a fixed length, so word statistics compare.
        if mode == ANSWER and forced is None and count >= self.mean:
            forced = EOT
        if mode == THINK and count > self.mean // 2 and (h >> 40) % max(1, self.mean // 2) == 0:
            forced = EOM
        r = np.random.Generator(np.random.PCG64(h))
        ids = r.choice(self.words, 200, replace=False)
        values = np.sort(r.gumbel(size=200))[::-1].astype(np.float32) * 1.5
        # Three words it cannot stop saying: repetition for the penalties to reduce.
        ids = np.concatenate([r.permutation(self.favourites), ids])
        values = np.concatenate([values[0] + np.array([1, 0.7, 0.4], np.float32), values])
        if forced is not None:
            ids, values = np.concatenate([[forced], ids]), np.concatenate([[np.float32(20)], values - 10])
        return ids, values

    def _answer(self, blocks, p, params, seed):
        ids, values = self._candidates(blocks, p)
        if params is None:
            out = np.full(ref.VOCAB, -30, np.float32)
            out[ids] = values
            return out
        t, k, top_p = params
        assert t == 0 or 1 <= k <= ref.MAX_TOP_K, f"top_k {k} sent to the device sampler"
        par = ref.RowParams.make(t, k, top_p, seed, softcap=None)
        if par.k == 1:
            return int(ids[0])
        w = ref.weights(values[: ref.MAX_TOP_K], par, softcap=None)
        return int(ids[ref.draw(w, ref.uniform(par.seed, p + 1))])

    # ---- speculation: the device's side of tt/speculator.py
    def spec_start(self, size, tokens, positions, leaders, starts, table, params):
        n = len(tokens)
        assert n // size in self.spec_lanes[n] and len(table) == len(params) == n and (leaders == np.arange(n) // size * size).all()
        self.s_size, self.s_table, self.s_params = size, table.copy(), list(params)
        self.s_pos = positions.astype(np.int64)
        self.s_tok = np.full(n, 201818, np.int64)
        for r in range(0, n, size):
            if self.s_pos[r] >= 0:
                assert (np.diff(self.s_pos[r : r + size]) == 1).all() and 0 <= starts[r] <= self.s_pos[r]
                self._read_back(self.s_table[r], int(self.s_pos[r]))
                self.s_tok[r] = tokens[r]
                self._draft(r)
        self.resident = "spec"

    def spec_table(self, table):
        assert self.resident == "spec"
        self.s_table = table.copy()

    def _draft(self, r):
        """the text's own next tokens, each right with a chance, computed in two scratch blocks"""
        p, blocks = int(self.s_pos[r]), self.s_table[r].copy()
        i, params = p // self.block, self.s_params[r]
        scratch = [self.num_blocks, self.num_blocks + 1]
        for x in (self.tok, self.pos, self.hash, self.state):
            x[scratch[0]] = x[blocks[i]]
        blocks[i : i + 2] = scratch[: len(blocks[i : i + 2])]
        token, luck = int(self.s_tok[r]), np.random.default_rng([p, token_seed(self.s_tok[r])])
        for j in range(self.s_size - 1):
            self._put(blocks, p + j, token)
            token = self._answer(blocks, p + j, params[:3], params[3])
            if luck.random() > float(os.environ.get("MUSE_STANDIN_ACCEPT", 0.8)):
                token = int(luck.integers(1000, 9000))
            self.s_tok[r + j + 1] = token

    def _put(self, blocks, p, token):
        h = state = 0
        if p:
            prev = blocks[(p - 1) // self.block], (p - 1) % self.block
            assert self.pos[prev] == p - 1, f"KV before {p} holds position {self.pos[prev]}"
            h, state = int(self.hash[prev]), int(self.state[prev])
        cell = int(blocks[p // self.block]), p % self.block
        assert 0 < cell[0] < self.num_blocks + 2, f"a cycle writes block {cell[0]} at position {p}"
        self.tok[cell], self.pos[cell], self.hash[cell], self.state[cell] = token, p, mix(h, token), next_state(state, token)

    def one_token(self, token, position, blocks, params):
        self._read_back(blocks, position)
        self._put(blocks, position, token)
        self.resident = None
        self.checked["single_tokens"] += 1
        return self._answer(blocks, position, params[:3], params[3])

    def spec_cycle(self):
        assert self.resident == "spec", "a cycle on a state another program has disturbed"
        n, size = len(self.s_pos), self.s_size
        f = max(n, 16)  # places of a field of the record (tt/spec.py)
        rec = np.zeros(4 * f, np.int32)
        rec[2 * f : 3 * f], rec[3 * f :] = -1, 201818
        for r in range(0, n, size):
            p = int(self.s_pos[r])
            if p < 0:
                continue
            assert p + size <= self.max_seq_len
            for i in range(size):
                self._put(self.s_table[r], p + i, int(self.s_tok[r + i]))
                rec[r + i] = self._answer(self.s_table[r], p + i, self.s_params[r][:3], self.s_params[r][3])
            m = next((i for i in range(size - 1) if self.s_tok[r + i + 1] != rec[r + i]), size - 1)
            rec[f + r] = m + 1
            self.s_pos[r : r + size] = p + m + 1 + np.arange(size)
            self.s_tok[r] = rec[r + m]
            if p + m + size < self.max_seq_len - 1:
                self._draft(r)
            rec[2 * f + r : 2 * f + r + size], rec[3 * f + r : 3 * f + r + size] = self.s_pos[r : r + size], self.s_tok[r : r + size]
        self.checked["spec_cycles"] += 1
        return rec, self._occupy(self.cycle_s)

    # ---- MODEL_API
    def prefill(self, rows, device_sampling):
        out, writing = [], {}
        for i, r in enumerate(rows):
            assert r.start % self.prefill_align == 0 and r.start < r.end == len(r.tokens)
            assert len(r.blocks) == -(-r.end // self.block)
            assert (r.tokens >= 0).all() and (r.tokens < ref.VOCAB).all(), "placeholder token in a prefill"
            self.checked["prefix_tokens"] += r.start
            self.checked["unaligned_ends"] += r.end % self.prefill_align != 0
            for b in r.blocks[r.start // self.block :]:
                assert writing.setdefault(int(b), i) == i, f"block {b} written by two rows of one prefill"
        # chunk by chunk, as tt/generator.py: the parts of a chunk find what the chunks before it wrote, and only that
        for parts in chunks([(r.start, r.end, r.blocks) for r in rows], 4 * self.block, self.block):
            assert sum(-(-(p.end - p.start) // self.block) for p in parts) <= 4
            self.checked["prefill_chunks"] += 1
            self.checked["shared_chunks"] += len(parts) > 1
            before = []
            for p in parts:
                r, h, state = rows[p.row], 0, 0
                self._read_back(r.blocks, p.start, r.tokens)
                if p.start:
                    cell = r.blocks[(p.start - 1) // self.block], (p.start - 1) % self.block
                    h, state = int(self.hash[cell]), int(self.state[cell])
                before.append((h, state))
            for p, (h, state) in zip(parts, before):
                r = rows[p.row]
                for q in range(p.start, p.end):
                    t = int(r.tokens[q])
                    h, state = mix(h, t), next_state(state, t)
                    self._write(r.blocks[q // self.block], q % self.block, t, q, h, state)
        for r in rows:
            self._read_back(r.blocks, r.end, r.tokens)
        for r in rows:
            assert (r.params is not None) == device_sampling
            out.append(self._answer(r.blocks, r.end - 1, r.params, r.seed) if r.sample else None)
        self.resident = None  # the plugin reloads after a prefill
        if self.prefill_tps:
            self._occupy(sum(r.end - r.start for r in rows) / self.prefill_tps).wait()
        self._report()
        return out

    def _occupy(self, seconds):
        self.busy_until = max(self.busy_until, time.monotonic()) + seconds
        return _Ready(self.busy_until)

    def decode(self, step):
        n = step.batch
        assert n in self.decode_batch_sizes and ("decode", True) in self._warm
        for row, a, b in step.dirty:
            self.table[row, a:b] = step.table[row, a:b]
        if step.inputs is not None:
            self.position[:] = -1
            self.token_in[:n], self.position[:n] = step.inputs
            for row in np.flatnonzero(self.position >= 0):
                assert 0 <= self.token_in[row] < ref.VOCAB, f"token {self.token_in[row]} loaded in row {row}"
                self._read_back(self.table[row], int(self.position[row]))
                self.checked["reload_tokens"] += int(self.position[row])
        else:
            assert self.resident == n, f"steady decode of {n} rows, but the device holds {self.resident}"
            assert step.device_sampling, "a host-sampled step without inputs"
            self.checked["steady_steps"] += 1
        if step.sampling is not None:
            s = step.sampling
            self.params[:n] = [(float(t), int(k), float(p)) for t, k, p in zip(s.temperature, s.top_k, s.top_p)]
            self.seed[:n] = [int(x) for x in s.seed]
        live = [int(r) for r in np.flatnonzero(self.position[:n] >= 0)]
        assert live, "a decode step without a live row"
        cells = {}
        for row in live:  # write every row first: a block written by two rows shows below
            p, t, blocks = int(self.position[row]), int(self.token_in[row]), self.table[row]
            assert p < self.max_seq_len
            h = state = 0
            if p:
                prev = blocks[(p - 1) // self.block], (p - 1) % self.block
                assert self.pos[prev] == p - 1, f"row {row}: KV before {p} holds position {self.pos[prev]}"
                h, state = int(self.hash[prev]), int(self.state[prev])
            b = int(blocks[p // self.block])
            other = cells.setdefault(b, row)
            assert other == row, f"rows {other} and {row} write block {b}"
            for r2 in live:
                if r2 != row:
                    used = self.table[r2, : int(self.position[r2]) // self.block + 1]
                    assert b not in used, f"row {row} writes block {b}, which row {r2} reads"
            self._write(b, p % self.block, t, p, mix(h, t), next_state(state, t))
        out = np.zeros(n, np.int64) if step.device_sampling else np.full((n, ref.VOCAB), -30, np.float32)
        for row in live:
            p = int(self.position[row])
            out[row] = self._answer(
                self.table[row], p, self.params[row] if step.device_sampling else None, self.seed[row]
            )
            if step.device_sampling:
                self.token_in[row] = out[row]
            self.position[row] = p + 1
        self.checked["decode_rows"] += len(live)
        self.resident = n if step.device_sampling else None
        self._report()
        return out, self._occupy(self.step_s)

    def read_start(self, handle):
        import ttnn

        out, ready = handle
        return handle, [ready] if getattr(ttnn, "IS_FAKE", False) else []

    def read_finish(self, handle):
        out, ready = handle
        ready.wait()
        return out

    def _report(self, force=False):
        now = time.monotonic()
        if force or now - self._said > 10:
            self._said = now
            logger.info("STANDIN checks passed: {}", self.checked)

    def close(self):
        self._report(force=True)
