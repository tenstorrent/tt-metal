# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Host stand-in for the device model: checks every invariant of serve/CONTRACT.md section 9 and raises on a violation.

Each "latent" at position p stores the token, p and a hash of all tokens up to p, in the paged pool (reached only through
the page table) and in the slot's ring. The next-token logits are a function of that hash, so a wrong read anywhere
in the history changes the text; the stored positions and hashes are also checked on every call. Text is random words.

Times are simulated on one device queue (milliseconds, environment):
  HY41_FAKE_CHUNK_MS + HY41_FAKE_CHUNK_MS_PER_1K per prefill call, HY41_FAKE_DECODE_MS="1:20,16:40" per step and bucket,
  HY41_FAKE_SWITCH_MS between prefill and decode, HY41_FAKE_SNAPSHOT_MS per snapshot copy.
HY41_FAKE_FULL_CHECK=0 skips the scan of the whole history on reloads and chunks (window, order, n-gram and write checks
stay), for timing runs: with 16 long histories the scan itself costs tens of ms.
Sizes: HY41_FAKE_CHUNK (C), HY41_FAKE_POOL_TOKENS, HY41_FAKE_SNAPSHOTS, HY41_FAKE_BUCKETS="1,16".
"""

import os
import re
import threading
import time
from collections import Counter

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID, WINDOW, Backend, BackendPlan

U64 = np.uint64
MULT = 0x9E3779B97F4A7C15 | 1
MULT_INV = pow(MULT, -1, 1 << 64)
MASK64 = (1 << 64) - 1
CELL = np.dtype([("chain", U64), ("pos", np.int32), ("tok", np.int32), ("think", np.uint8)])
WORDS = 4096


class InvariantError(RuntimeError):
    pass


def check(ok, message):
    if not ok:
        raise InvariantError(f"INVARIANT: {message}")


def mix(x):
    """splitmix64 finaliser on uint64 arrays."""
    x = np.asarray(x, U64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
    return x ^ (x >> U64(31))


def uniform(bits):
    return ((bits >> U64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def _powers(base, n):
    out = np.empty(n, U64)
    out[0] = 1
    have = 1
    with np.errstate(over="ignore"):
        while have < n:
            take = min(have, n - have)
            out[have : have + take] = out[:take] * U64(pow(base, have, 1 << 64))
            have += take
    return out


def chain_of(prev, toks):
    """h_i = h_{i-1} * MULT + tok_i + 1 (mod 2^64), vectorised."""
    n = len(toks)
    with np.errstate(over="ignore"):
        terms = np.cumsum((toks.astype(np.int64) + 1).astype(U64) * _powers(MULT_INV, n), dtype=U64)
        return _powers(MULT, n) * (terms + U64(prev) * U64(MULT))


def _env(name, default, kind=float):
    return kind(os.environ.get(name, default))


class FakeBackend(Backend):
    @classmethod
    def plan(cls, text_config, num_chips, max_len, slots):
        buckets = tuple(int(x) for x in os.environ.get("HY41_FAKE_BUCKETS", "1,16").split(","))
        buckets = tuple(b for b in buckets if b < slots) + (slots,)
        return BackendPlan(
            slots=slots,
            kv_block=256,
            pool_tokens=max(max_len, _env("HY41_FAKE_POOL_TOKENS", 1 << 21, int)),
            max_len=max_len,
            prefill_chunk=_env("HY41_FAKE_CHUNK", 2048, int),
            decode_buckets=buckets,
            ring=1024,
            snapshots=_env("HY41_FAKE_SNAPSHOTS", 64, int),
            vocab=text_config["vocab_size"],
        )

    def __init__(self, mesh, model_path, text_config, plan):
        self.plan_ = p = plan
        self.max_blocks = p.max_len // p.kv_block
        self.ring = np.zeros((p.slots, p.ring), CELL)
        self.table = np.zeros((p.slots, self.max_blocks), np.int32)
        self.next = np.full(p.slots, -1, np.int64)  # next position to write; -1 = free slot
        self.snaps = {}
        self.sampled = {}  # slot -> (position, token) the "device" sampled last
        self.resident = None  # decode state on the device
        self.lock = threading.Lock()
        self.outstanding = []
        self.counts = Counter()
        self._times()
        self._language(model_path)

    def _times(self):
        self.t_chunk, self.t_1k = _env("HY41_FAKE_CHUNK_MS", 20), _env("HY41_FAKE_CHUNK_MS_PER_1K", 40)
        steps = os.environ.get("HY41_FAKE_DECODE_MS", "1:20,16:40")
        self.t_decode = {int(k): float(v) for k, v in (x.split(":") for x in steps.split(","))}
        self.full_check = _env("HY41_FAKE_FULL_CHECK", 1, int)
        self.t_switch, self.t_snap = _env("HY41_FAKE_SWITCH_MS", 1), _env("HY41_FAKE_SNAPSHOT_MS", 0.1)
        self.busy_until, self.last_kind = 0.0, None

    def _queue(self, kind, ms):
        """Append work to the simulated device queue; returns its completion time."""
        if kind != self.last_kind and "copy" not in (kind, self.last_kind) and self.last_kind:
            ms += self.t_switch
        if kind != "copy":
            self.last_kind = kind
        self.busy_until = max(self.busy_until, time.monotonic()) + ms / 1e3
        self.counts[f"{kind}_ms"] += ms
        return self.busy_until

    @staticmethod
    def _wait(until):
        left = until - time.monotonic()
        if left > 0:
            time.sleep(left)

    # ---- the "language": Zipf-weighted common words, reweighted by the history hash ----

    def _language(self, model_path):
        from tokenizers import Tokenizer

        vocab = Tokenizer.from_file(os.path.join(model_path, "tokenizer.json")).get_vocab()
        words = sorted((i for t, i in vocab.items() if re.fullmatch("Ġ[a-z]{2,9}", t)))[: WORDS - 2]
        self.think, self.end_think = vocab["<think:opensource>"], vocab["</think:opensource>"]
        self.eos = vocab["<｜hy_end:opensource｜>"]
        self.cand = np.array(words + [self.end_think, self.eos], np.int64)
        self.base = np.log(1.0 / (np.arange(len(self.cand)) + 3.0))
        self.base[-2:] = -40.0
        self.salt = mix(np.arange(len(self.cand), dtype=U64) + U64(0x1234567))

    def _logits(self, cell):
        """Logits of the candidates; every other id sits at -60."""
        h = U64(cell["chain"])
        out = self.base + 2.5 * uniform(mix(self.salt ^ h))
        if int(mix(h) >> U64(8)) % 120 == 0:  # about 120 tokens, then the turn or the thinking ends
            out[-2 if cell["think"] else -1] = 40.0
        return out

    def _full(self, cell):
        out = np.full(self.plan_.vocab, -60.0, np.float32)
        out[self.cand] = self._logits(cell)
        return out

    def _sample(self, cell, sampling):
        logits = self._logits(cell)
        if sampling.temperature > 0:
            with np.errstate(over="ignore"):
                key = mix(U64(sampling.seed & MASK64)) + U64(int(cell["pos"]) + 1) * U64(MULT)
            logits = logits / sampling.temperature - np.log(-np.log(uniform(mix(mix(key) ^ self.salt))))
        return int(self.cand[int(np.argmax(logits))])

    # ---- memory ----

    def allocate(self, num_blocks):
        need = self.plan_.pool_tokens // self.plan_.kv_block
        check(num_blocks >= need, f"{num_blocks} blocks allocated, the plan needs {need}")
        self.pool = np.zeros((num_blocks, self.plan_.kv_block), CELL)
        self.pool["pos"] = -1

    def warmup(self, trace):
        self.counts[f"warmup_trace_{trace}"] += 1

    def write_pages(self, slot, first_col, blocks):
        check(0 <= first_col and first_col + len(blocks) <= self.max_blocks, f"table columns {first_col}+{len(blocks)}")
        check(blocks.min() >= 0 and blocks.max() < len(self.pool), f"block ids {blocks.min()}..{blocks.max()}")
        self.table[slot, first_col : first_col + len(blocks)] = blocks

    def _history(self, slot, n):
        """All n written cells through the page table, verified (invariants 1 and 2)."""
        block = self.plan_.kv_block
        if not self.full_check:
            where = np.arange(max(0, n - 2), n)
            return self.pool[self.table[slot, where // block], where % block]
        cols = -(-n // block)
        ids = self.table[slot, :cols]
        check((ids > 0).all(), f"slot {slot}: table column {int(np.argmin(ids))} of {cols} is the null block")
        check(len(np.unique(ids)) == cols, f"slot {slot}: a block appears twice in the table")
        cells = self.pool[ids].reshape(-1)[:n]
        bad = np.flatnonzero(cells["pos"] != np.arange(n))
        check(
            not len(bad),
            f"slot {slot}: position {bad[0] if len(bad) else 0} read before it was written (holds "
            f"{cells['pos'][bad[0]] if len(bad) else 0})",
        )
        with np.errstate(over="ignore"):
            want = cells["chain"][:-1] * U64(MULT) + (cells["tok"][1:].astype(np.int64) + 1).astype(U64)
        bad = np.flatnonzero(cells["chain"][1:] != want)
        check(not len(bad), f"slot {slot}: history changes at position {bad[0] + 1 if len(bad) else 0}: foreign block")
        return cells

    def _window(self, slot, pos):
        """Ring cells [pos-511, pos), verified against the pool."""
        lo = max(0, pos - WINDOW)
        where = np.arange(lo, pos)
        cells = self.ring[slot, where % self.plan_.ring]
        check((cells["pos"] == where).all(), f"slot {slot}: ring does not hold window [{lo}, {pos})")
        pool = self.pool[self.table[slot, where // self.plan_.kv_block], where % self.plan_.kv_block]
        check((cells == pool).all(), f"slot {slot}: ring and paged latents disagree in [{lo}, {pos})")
        return cells

    def _write(self, slot, start, toks):
        block = self.plan_.kv_block
        end = start + len(toks)
        check(self.next[slot] == start, f"slot {slot}: write at {start}, next unwritten position is {self.next[slot]}")
        check(end <= self.plan_.max_len, f"slot {slot}: write ends at {end}, past the maximum length")
        where = np.arange(start, end)
        ids = self.table[slot, where // block]
        check((ids > 0).all(), f"slot {slot}: write [{start}, {end}) goes to the null block")
        for col in range(start // block, (end - 1) // block + 1):
            others = [
                s
                for s in np.flatnonzero((self.table[:, :] == self.table[slot, col]).any(axis=1)) if s != slot and self.next[s] >= 0
            ]
            check(not others, f"slot {slot}: writes block {self.table[slot, col]}, also mapped by slots {others}")
        if start:
            prev = self.pool[self.table[slot, (start - 1) // block], (start - 1) % block]
            check(prev["pos"] == start - 1, f"slot {slot}: position {start - 1} is missing")
            chain, think = int(prev["chain"]), int(prev["think"])
        else:
            chain, think = 0, 0
        cells = np.empty(len(toks), CELL)
        cells["chain"], cells["pos"], cells["tok"] = chain_of(chain, toks), where, toks
        marks = np.where(toks == self.think, 1, np.where(toks == self.end_think, 0, -1))
        last = np.maximum.accumulate(np.where(marks >= 0, np.arange(len(toks)), -1))
        cells["think"] = np.where(last >= 0, marks[last], think)
        self.pool[ids, where % block] = cells
        tail = cells[-self.plan_.ring :]
        self.ring[slot, tail["pos"] % self.plan_.ring] = tail
        self.next[slot] = end
        return cells[-1]

    # ---- programs ----

    def prefill(self, slot, tokens, start, end, want, sampling):
        p = self.plan_
        check(start % p.kv_block == 0 and 0 < end - start <= p.prefill_chunk, f"prefill chunk [{start}, {end})")
        check(len(tokens) == end - start + 2, f"{len(tokens)} ids for chunk [{start}, {end})")
        check(want in ("none", "token", "logits"), f"want={want}")
        if start == 0:
            check(self.next[slot] == -1, f"slot {slot}: seated again without release")
            self.next[slot] = 0
            check((tokens[:2] == PAD_ID).all(), f"slot {slot}: n-gram history before position 0 is {tokens[:2]}")
        else:
            check(self.next[slot] == start, f"slot {slot}: chunk at {start}, slot holds {self.next[slot]} positions")
            hist = self._history(slot, start)
            self._window(slot, start)
            check(
                (tokens[:2] == hist["tok"][-2:]).all(),
                f"slot {slot}: n-gram history {tokens[:2]} at {start}, written ids are {hist['tok'][-2:]}",
            )
        cell = self._write(slot, start, tokens[2:])
        self.resident = None
        self.sampled.pop(slot, None)
        done = self._queue("prefill", self.t_chunk + self.t_1k * (end - start) / 1024)
        self.counts["prefills"] += 1
        self._wait(done)
        if want == "none":
            return None
        if want == "logits":
            return self._full(cell)
        token = self._sample(cell, sampling)
        self.sampled[slot] = (end, token)
        return token

    def decode(self, step):
        p = self.plan_
        check(step.bucket in p.decode_buckets, f"decode bucket {step.bucket}")
        check(len(self.outstanding) < 2, "a third decode step was submitted")
        if step.reload is None:
            check(self.resident is not None, "steady step without resident state")
            check(self.resident["bucket"] == step.bucket, "steady step changes the bucket")
            check(self.resident["want"] == step.want == "token", "steady step after or for host sampling")
        else:
            self._load_resident(step)
        rows = self.resident["rows"]
        out = np.zeros(step.bucket, np.int32) if step.want == "token" else np.zeros((step.bucket, p.vocab), np.float32)
        for i, row in enumerate(rows):
            if row is None:
                continue
            slot, pos, token, sampling = row
            check(self.next[slot] >= 0, f"row {i}: slot {slot} was released")
            if pos:
                self._window(slot, pos)
                old = int(mix(U64(self.counts["decodes"] * 64 + i)) % U64(pos))  # one random older position per step
                got = self.pool[self.table[slot, old // p.kv_block], old % p.kv_block]["pos"]
                check(got == old, f"slot {slot}: position {old} was overwritten (holds {got})")
            cell = self._write(slot, pos, np.array([token], np.int32))
            if step.want == "token":
                out[i] = nxt = self._sample(cell, sampling)
                rows[i] = (slot, pos + 1, nxt, sampling)
                self.sampled[slot] = (pos + 1, nxt)
            else:
                out[i] = self._full(cell)
                self.sampled.pop(slot, None)
        self.counts["decodes"] += 1
        handle = dict(out=out, done=self._queue("decode", self.t_decode.get(step.bucket, 40.0)), state="submitted")
        with self.lock:
            self.outstanding.append(handle)
        return handle

    def _load_resident(self, step):
        r, n = step.reload, step.bucket
        check(len(r.slot_index) == len(r.position) == len(r.last3) == len(r.sampling) == n, "reload is not row-aligned")
        live = r.slot_index[r.position >= 0]
        check(len(set(live.tolist())) == len(live) > 0, f"slots {live} in one batch")
        rows = []
        for i in range(n):
            slot, pos = int(r.slot_index[i]), int(r.position[i])
            if pos < 0:
                rows.append(None)
                continue
            check(self.next[slot] == pos, f"row {i} slot {slot}: decode at {pos}, slot holds {self.next[slot]}")
            hist = self._history(slot, pos)["tok"][-2:] if pos else np.zeros(0, np.int32)
            hist = np.concatenate([np.full(2 - len(hist), PAD_ID, np.int32), hist])
            check((r.last3[i, :2] == hist).all(), f"slot {slot}: n-gram history {r.last3[i]}, written ids {hist}")
            token = int(r.last3[i, 2])
            if slot in self.sampled:
                check(self.sampled[slot] == (pos, token), f"slot {slot}: reload ({pos}, {token}), sampled {self.sampled[slot]}")
            rows.append((slot, pos, token, r.sampling[i]))
        self.resident = dict(bucket=n, want=step.want, rows=rows)
        self.counts["reloads"] += 1

    def read_begin(self, handle):
        check(handle["state"] == "submitted", f"read_begin on a {handle['state']} step")
        handle["state"] = "reading"
        return handle, []

    def read_end(self, handle):
        if handle["state"] == "submitted":  # synchronous path
            handle["state"] = "reading"
        check(handle["state"] == "reading", f"read_end on a {handle['state']} step")
        with self.lock:
            check(self.outstanding and self.outstanding[0] is handle, "decode results read out of order")
        self._wait(handle["done"])
        with self.lock:
            self.outstanding.pop(0)
        handle["state"] = "read"
        return handle["out"]

    # ---- snapshots and lifecycle ----

    def snapshot_save(self, slot, pos, snap):
        check(0 <= snap < self.plan_.snapshots, f"snapshot entry {snap}")
        check(pos % self.plan_.kv_block == 0 and 0 < pos <= self.next[slot], f"snapshot at {pos} of {self.next[slot]}")
        self.snaps[snap] = (pos, self._window(slot, pos).copy())
        self._queue("copy", self.t_snap)
        self.counts["snapshot_saves"] += 1

    def snapshot_load(self, snap, slot, pos):
        check(snap in self.snaps and self.snaps[snap][0] == pos, f"entry {snap} does not hold a snapshot at {pos}")
        check(self.next[slot] == -1, f"slot {slot}: snapshot loaded into a seated slot")
        cells = self.snaps[snap][1]
        self.ring[slot]["pos"] = -1
        self.ring[slot, cells["pos"] % self.plan_.ring] = cells
        self.next[slot] = pos
        self._history(slot, pos)
        self._window(slot, pos)
        self._queue("copy", self.t_snap)
        self.counts["snapshot_loads"] += 1

    def release(self, slot):
        check(self.next[slot] >= 0, f"slot {slot} released twice")
        self.next[slot] = -1
        self.ring[slot]["pos"] = -1
        self.sampled.pop(slot, None)

    def stats(self):
        return dict(self.counts)

    def close(self):
        self.counts["closed"] += 1
