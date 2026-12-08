# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host fakes for the server adapter tests (no device, no chips): a per-lane toy 'main model', the V2 round / commit contract, the SP4 driver, and a plugin simulator (slot allocation, slot_remap,
front packing, greedy accept walk, finish / join), written after vllm_tt_plugin.model_runner (_alloc_prefill_state_slots, _decode_state_slot_remap) and spec_decode.accept_greedy_drafts.

The toy model has a per-lane recurrent state (like GDN): a mix-up of lanes, a missed or wrong commit or a wrong position changes the token stream, so the streams of the adapter-driven requests equal
the reference chain only if the plumbing (lane table, forced-reject first round, commit with accepted_counts, PLE contexts) is right."""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

PLACEHOLDER = -1
VOCAB = 997


def ensure_spec_decode():
    """Keep the real plugin module when vllm_tt_plugin is installed (the serving venv); else register a minimal stand-in with the same names."""
    # a stand-in already in sys.modules has __spec__ None, which makes find_spec raise: a second call (second test file in one session) must be a no-op
    if "vllm_tt_plugin.spec_decode" in sys.modules or importlib.util.find_spec("vllm_tt_plugin") is not None:
        return
    mod = types.ModuleType("vllm_tt_plugin.spec_decode")

    @dataclass(frozen=True)
    class SpecPlan:
        effective_k: int
        lanes_per_request: int
        extra_bytes_per_seq: int
        extra_bytes_per_token: int
        accept_modes: tuple
        drafter_state: str
        supports_narrow_decode: bool = False

    @dataclass(frozen=True)
    class SpecReject:
        reason: str
        supported_k: tuple = ()

    @dataclass(frozen=True)
    class DraftOutput:
        draft_token_ids: object
        num_valid: object = None
        draft_scores: object = None

    @dataclass(frozen=True)
    class VerifyOutput:
        spec_mode: str
        argmax_ids: object = None
        logits: object = None
        accepted_token_ids: object = None
        accepted_counts: object = None
        hidden: object = None

    def check_spec_side_tensors(nv, ac, rows, k, call="verify"):
        for name, t, lo, hi in (("num_valid_drafts", nv, 0, k), ("accepted_counts", ac, 1, 1 + k)):
            assert t is not None and tuple(t.shape) == (rows,) and t.dtype == torch.int32, (name, call)
            if bool(((t < lo) | (t > hi)).any()):
                raise ValueError(f"{call} {name} entries must lie in [{lo}, {hi}]")

    mod.__dict__.update(
        SpecPlan=SpecPlan,
        SpecReject=SpecReject,
        DraftOutput=DraftOutput,
        VerifyOutput=VerifyOutput,
        check_spec_side_tensors=check_spec_side_tensors,
    )
    pkg = types.ModuleType("vllm_tt_plugin")
    pkg.spec_decode = mod
    sys.modules["vllm_tt_plugin"], sys.modules["vllm_tt_plugin.spec_decode"] = pkg, mod


def upd(s, tok):
    return (s * 1000003 + (tok + 1) * 7919 + 13) % (1 << 31)


def nxt(s):
    return (s * 31 + 7) % VOCAB


def guess(s):
    """The drafter's guess of nxt(s): right on 2 of 3 states (both accepts and rejects happen)."""
    t = nxt(s)
    return t if s % 3 else (t + 1) % VOCAB


def prompt_state(prompt):
    s = 0
    for t in prompt:
        s = upd(s, t)
    return s


def chain(prompt, n):
    """Reference greedy stream: n tokens after ``prompt`` (the first is the SP4 first token)."""
    s, out = prompt_state(prompt), []
    for _ in range(n):
        t = nxt(s)
        out.append(t)
        s = upd(s, t)
    return out


@dataclass
class RoundOut:
    y0: torch.Tensor
    y1: torch.Tensor
    d0: torch.Tensor
    d1: torch.Tensor


class FakeMtp:
    """The V2 model surface the adapter touches: round(x, d, pos) -> (RoundOut, ctx_after), commit(pos, acc), reset_state, close, uses_ple, parts.ple_host.contexts."""

    def __init__(self, B, context=8192):
        self.B, self.opts = B, SimpleNamespace(context=context, live=B)
        self.s = np.zeros(B, dtype=np.int64)
        self.uses_ple = True
        self.parts = SimpleNamespace(ple_host=SimpleNamespace(contexts=np.zeros((B, 2), dtype=np.int64)))
        self.pending, self.closed, self.rounds, self.commits, self.resets = False, False, [], [], 0
        self._s1 = self._s2 = None

    def round(self, x, d, pos):
        if self.pending:
            raise RuntimeError("round before commit")
        assert x.numel() == self.B and d.numel() == self.B and len(pos) == self.B
        assert int(np.max(pos)) + 2 <= self.opts.context
        x, d = x.numpy().astype(np.int64), d.numpy().astype(np.int64)
        s1 = upd(self.s, x)
        y0 = nxt(s1)
        s2 = upd(s1, d)
        y1 = nxt(s2)
        d0 = np.array(
            [guess(int(a)) for a in upd(s1, y0)]
        )  # next x = y0 (advanced 1): the draft for the token after it
        d1 = np.array([guess(int(a)) for a in upd(s2, y1)])  # next x = y1 (advanced 2)
        ctx = np.zeros((self.B, 3, 2), dtype=np.int64)
        ctx[:, 1, 1], ctx[:, 2, 0], ctx[:, 2, 1] = x, x, d  # PLE contexts after 1 / 2 consumed tokens
        self._s1, self._s2, self.pending = s1, s2, True
        self.rounds.append((x.copy(), d.copy(), np.asarray(pos).copy()))
        t = torch.from_numpy
        return RoundOut(t(y0), t(y1), t(d0), t(d1)), ctx

    def commit(self, pos, acc):
        assert self.pending, "commit without a round"
        self.s = np.where(np.asarray(acc), self._s2, self._s1)
        self.commits.append((np.asarray(pos).copy(), np.asarray(acc).copy()))
        self.pending = False

    def reset_state(self):
        self.s[:] = 0
        self.parts.ple_host.contexts[:] = 0
        self.resets += 1

    def close(self):
        self.closed = True


class FakeDriver:
    """SP4 PrefillDriver surface: prefill_forward(ids, tag, user=lane) -> .first_token, release(tag).  A lane that is still bound is busy (SlotBusy)."""

    def __init__(self, model):
        self.model, self.bound, self.log = model, {}, []

    def prefill_forward(self, ids, tag, user=None):
        if user in self.bound.values():
            raise RuntimeError(f"SlotBusy: lane {user}")
        self.model.s[user] = prompt_state(ids)
        self.model.parts.ple_host.contexts[user] = ([0, 0] + list(ids))[-2:]
        self.bound[tag] = user
        self.log.append((tag, user, len(ids)))
        return SimpleNamespace(first_token=nxt(int(self.model.s[user])))

    def release(self, tag):
        self.bound.pop(tag)


@dataclass
class Req:
    prompt: list
    max_new: int
    out: list = None
    x: int = 0
    d: int | None = None
    pos: int = 0
    prev_count: int = 1
    slot: int = -1  # the device state slot as of the last accepted decode
    done: bool = False


class PluginSim:
    """The slice of vllm_tt_plugin the adapter sees, front-packed: prefill (slot allocation as ``_alloc_prefill_state_slots``), decode rows + ``slot_remap`` (``_decode_state_slot_remap``), the greedy accept walk,
    ``propose_draft_tokens`` after each commit, ``release_request`` for finished requests."""

    def __init__(self, adapter):
        self.a, self.B = adapter, adapter.B
        self.reqs: list[Req] = []  # decode order = rows

    def _slot_for_new(self):
        held = {r.slot for r in self.reqs}
        return next(s for s in range(self.B) if s not in held)

    def prefill(self, prompt, max_new):
        r = Req(prompt=list(prompt), max_new=max_new)
        r.slot = self._slot_for_new()
        toks = torch.tensor([prompt], dtype=torch.int64)
        res = self.a.prefill_forward(
            toks, None, None, prompt_lens=np.array([len(prompt)]), start_pos=np.array([0]), empty_slots=[r.slot]
        )
        ids = res[0] if isinstance(res, tuple) else res
        r.x, r.pos, r.out = int(ids[0, 0]), len(prompt), [int(ids[0, 0])]
        self.reqs.append(r)
        return r

    def step(self, shuffle=None):
        """One decode step for every live request.  ``shuffle``: a callable reordering the rows (the plugin's batch order can change between steps)."""
        a, B = self.a, self.B
        if shuffle is not None:
            self.reqs = shuffle(self.reqs)
        want = [r.slot for r in self.reqs]
        remap = want + [s for s in range(B) if s not in want]
        tokens = torch.zeros(B, 2, dtype=torch.int32)
        sp = torch.full((B, 2), -1, dtype=torch.int32)
        nv, ac = torch.zeros(B, dtype=torch.int32), torch.ones(B, dtype=torch.int32)
        for i, r in enumerate(self.reqs):
            tokens[i, 0], sp[i, 0], ac[i] = r.x, r.pos, r.prev_count
            tokens[i, 1] = PLACEHOLDER if r.d is None else r.d
            if r.d is not None:
                sp[i, 1], nv[i] = r.pos + 1, 1
        out = a.decode_forward(
            tokens, sp, slot_remap=None if remap == list(range(B)) else remap, spec_mode="argmax_ids", num_valid_drafts=nv, accepted_counts=ac,
            reload_inputs=True, reload_page_table=False, read_from_device=False,
        )  # fmt: skip
        for i, r in enumerate(self.reqs):  # the remap is accepted: slot numbering follows the rows
            r.slot = i
        ids = out.argmax_ids
        counts = torch.ones(B, dtype=torch.int32)
        for i, r in enumerate(self.reqs):
            y0, y1 = int(ids[i, 0]), int(ids[i, 1])
            commit = [y0, y1] if (r.d is not None and y0 == r.d) else [y0]
            counts[i] = len(commit)
            r.out.extend(commit)
            r.x, r.pos, r.prev_count = commit[-1], r.pos + len(commit), len(commit)
            if len(r.out) >= r.max_new:
                r.out, r.done = r.out[: r.max_new], True
        committed, cpos = torch.zeros(B, 2, dtype=torch.int32), torch.zeros(B, 2, dtype=torch.int32)
        dr = a.propose_draft_tokens(1, committed, cpos, counts)
        for i, r in enumerate(self.reqs):
            r.d = int(dr.draft_token_ids[i, 0]) if int(dr.num_valid[i]) else None
        for r in [r for r in self.reqs if r.done]:
            a.release_request(r.slot)
        self.reqs = [r for r in self.reqs if not r.done]
