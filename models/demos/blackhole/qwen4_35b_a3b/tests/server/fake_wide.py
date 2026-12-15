# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host fakes of the K-draft (QWEN4_DFL_K, K-F) adapter tests: the model-side interface the adapter expects of K-B / K-A / K-H (``round_wide`` / ``commit_wide`` / ``wide_widths``), stub drafters
(the K-E interface), and ``PluginSimK``, a plugin simulator for the ``[B, 1 + K]`` verify written after vllm_tt_plugin.model_runner (``_spec_row_state``, ``_spec_candidate_block``, ``_committed_positions``,
``_propose_model_drafts``, ``_apply_committed_spec_tokens_to_state``) and spec_decode (``accept_greedy_drafts``, ``SpecPlan.draft_cap``).

The toy target is fake_mtp's per-lane recurrent chain (state s, token nxt(s), s' = upd(s, tok)): a wrong lane, a wrong commit length, a wrong position or a placeholder reaching the model changes a stream or trips an assert in
the fake, so a stream equal to ``fk.chain`` proves the plumbing for any drafter quality (greedy verify is lossless).

``spec_module(real)`` gives the plugin's spec_decode: the REAL file (``QWEN4_PLUGIN_SRC``, the serving checkout) or a transcribed stand-in; ``test_standin_equals_the_real_plugin`` keeps the transcription honest."""

import importlib.util
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

PLACEHOLDER = -1
VOCAB = fk.VOCAB
PLUGIN_SRC = Path(os.environ.get("QWEN4_PLUGIN_SRC", "/home/ttuser/ssinghal/serving/vllm-tt-plugin/src/vllm_tt_plugin"))


# ---------------------------------------------------------------------------------------------------------------------------- the plugin's contract module
_REAL = []


def real_spec_decode():
    """The plugin's own spec_decode.py loaded by path (it imports nothing from vllm); None when the checkout is absent."""
    if _REAL:
        return _REAL[0]
    f, name = PLUGIN_SRC / "spec_decode.py", "vllm_tt_plugin.spec_decode"
    mod = None
    if f.is_file():
        spec = importlib.util.spec_from_file_location(name, f)
        mod, prev = importlib.util.module_from_spec(spec), sys.modules.get(name)
        sys.modules[name] = mod  # @dataclass resolves its string annotations through sys.modules[cls.__module__]
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(name, None) if prev is None else sys.modules.__setitem__(name, prev)
    _REAL.append(mod)
    return mod


def standin_spec_decode():
    """The slice of vllm_tt_plugin.spec_decode the adapter and the simulator use, transcribed from the plugin at 13da14a (SpecPlan with ``k_by_rows`` / ``draft_cap``, ``accept_greedy_drafts``)."""
    from dataclasses import dataclass as dc

    mod = types.ModuleType("vllm_tt_plugin.spec_decode")
    mod.PLACEHOLDER_TOKEN_ID = PLACEHOLDER

    @dc(frozen=True)
    class SpecPlan:
        effective_k: int
        lanes_per_request: int
        extra_bytes_per_seq: int
        extra_bytes_per_token: int
        accept_modes: tuple
        drafter_state: str
        drafter_target_cache_requires: tuple = ()
        supports_narrow_decode: bool = False
        k_by_rows: tuple = ()

        def __post_init__(self):
            if self.effective_k < 1 or self.lanes_per_request < 1:
                raise ValueError("SpecPlan.effective_k / lanes_per_request must be at least 1")
            prev = 0
            for rows, k in (tuple(e) for e in self.k_by_rows):
                if rows <= prev or not 1 <= k <= self.effective_k:
                    raise ValueError(f"SpecPlan.k_by_rows {self.k_by_rows!r}")
                prev = rows
            if self.k_by_rows and max(k for _, k in self.k_by_rows) != self.effective_k:
                raise ValueError("SpecPlan.k_by_rows never reaches effective_k")

        @property
        def accepted_counts_range(self):
            return (1, 1 + self.effective_k)

        @property
        def block_width(self):
            return 1 + self.effective_k

        def draft_cap(self, live_rows):
            if not self.k_by_rows:
                return self.effective_k
            for rows, k in self.k_by_rows:
                if live_rows <= rows:
                    return k
            raise ValueError(f"k_by_rows {self.k_by_rows!r} does not cover {live_rows} live rows")

    @dc(frozen=True)
    class SpecReject:
        reason: str
        supported_k: tuple = ()

    @dc(frozen=True)
    class DraftOutput:
        draft_token_ids: object
        num_valid: object = None
        draft_scores: object = None

    @dc(frozen=True)
    class VerifyOutput:
        spec_mode: str
        argmax_ids: object = None
        logits: object = None
        accepted_token_ids: object = None
        accepted_counts: object = None
        hidden: object = None

        def __post_init__(self):
            if self.spec_mode == "argmax_ids" and self.argmax_ids is None:
                raise ValueError("VerifyOutput for spec_mode 'argmax_ids' must carry ['argmax_ids']")

    def check_spec_side_tensors(nv, ac, rows, k, call="verify"):
        for name, t, lo, hi in (("num_valid_drafts", nv, 0, k), ("accepted_counts", ac, 1, 1 + k)):
            if t is None or tuple(t.shape) != (rows,) or t.dtype != torch.int32:
                raise ValueError(f"{call} {name} must be int32 [{rows}]")
            if bool(((t < lo) | (t > hi)).any()):
                raise ValueError(f"{call} {name} entries must lie in [{lo}, {hi}]")

    def accept_greedy_drafts(argmax_ids, draft_token_ids, num_valid_drafts):
        rows, width = argmax_ids.shape
        k = width - 1
        ids = argmax_ids.to(torch.int32)
        if k == 0:
            return ids, torch.ones(rows, dtype=torch.int32)
        matched = ids[:, :k] == draft_token_ids.to(torch.int32)
        valid = torch.arange(k).unsqueeze(0) < num_valid_drafts.unsqueeze(1)
        if bool((draft_token_ids.eq(PLACEHOLDER) & valid).any()):
            raise ValueError(
                "accept_greedy_drafts was given PLACEHOLDER_TOKEN_ID as a draft inside a row's num_valid_drafts prefix"
            )
        rejected = valid & ~matched
        first = rejected.to(torch.int8).argmax(dim=1)
        counts = torch.where(rejected.any(dim=1), first + 1, num_valid_drafts.to(torch.int64) + 1).to(torch.int32)
        cols = torch.arange(width).unsqueeze(0).expand(rows, width)
        committed = torch.where(cols < counts.to(torch.int64).unsqueeze(1), ids, torch.full_like(ids, PLACEHOLDER))
        return committed, counts

    mod.__dict__.update(SpecPlan=SpecPlan, SpecReject=SpecReject, DraftOutput=DraftOutput, VerifyOutput=VerifyOutput,
                        check_spec_side_tensors=check_spec_side_tensors, accept_greedy_drafts=accept_greedy_drafts)  # fmt: skip
    return mod


def install(monkeypatch, mod):
    """Make ``from vllm_tt_plugin import spec_decode`` (the adapter's ``_spec()``) return ``mod`` for this test only."""
    pkg = types.ModuleType("vllm_tt_plugin")
    pkg.spec_decode = mod
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin", pkg)
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin.spec_decode", mod)


# ---------------------------------------------------------------------------------------------------------------------------- the toy model and drafters
def vnxt(s):
    return (np.asarray(s, dtype=np.int64) * 31 + 7) % VOCAB


def vupd(s, tok):
    return (np.asarray(s, dtype=np.int64) * 1000003 + (np.asarray(tok, dtype=np.int64) + 1) * 7919 + 13) % (1 << 31)


def vguess(s):
    s = np.asarray(s, dtype=np.int64)
    t = vnxt(s)
    return np.where(s % 3 != 0, t, (t + 1) % VOCAB)


def chain_from(s_c, K, accept=None):
    """The drafts after a commit that left the lane state ``s_c`` (next x = nxt(s_c)): d_j = guess of the state after x, d_0 .. d_{j-1} (``accept`` [B] = the first ``accept`` drafts are the TRUE tokens, the rest are wrong)."""
    s = vupd(s_c, vnxt(s_c))
    out = []
    for j in range(K):
        t = vnxt(s)
        g = vguess(s) if accept is None else np.where(j < np.asarray(accept), t, (t + 1) % VOCAB)
        out.append(g)
        s = vupd(s, g)
    return np.stack(out, axis=1)


class FakeWide:
    """The K-draft model surface: ``wide_widths``, ``round_wide(x, d, pos, width[, commit, feed]) -> WideOut``, ``commit_wide(pos, adv)``, reset_state, close, uses_ple, parts.ple_host.contexts.  Asserts what the real model would
    index / overflow on: token ids in [0, VOCAB) (a PLACEHOLDER must never reach an embedding), positions inside the context, the commit length in [1, width], an unbound lane advancing exactly one row.
    Optional capabilities (the adapter feature-detects them): ``folds`` (the previous commit rides in the next round: ``commit=(pos, adv)``), ``split`` (``launch_wide`` / ``read_wide`` with a host window between), ``feeds`` (the packed
    block: every field is checked against the inputs, one upload per round instead of three), ``prefetch`` (the candidate tables of the next round are built in the window and checked against the actual positions),
    ``device_adv`` (the model's own verdict, honouring num_valid from the feed).  ``events`` / ``commit_calls`` / ``folded`` / ``uploads`` record what happened.
    """

    def __init__(
        self,
        B,
        K,
        widths=None,
        context=8192,
        inround=False,
        folds=False,
        split=False,
        feeds=False,
        prefetch=False,
        device_adv=False,
        commit_live=False,
    ):
        self.B, self.K, self.context, self.inround = B, K, context, inround
        self.commit_live = commit_live  # K-A G-A1: the commit carries the round's live-lane mask (``commit_wide(pos, adv, live)`` / ``commit=(pos, adv, live)``)
        self.wide_widths = tuple(widths or (1 + K,))
        self.commit_folds, self.split_round, self.takes_feed, self.dev_adv = folds, split, feeds, device_adv
        if prefetch:
            self.prefetch_candidates = self._prefetch
        self.opts = SimpleNamespace(context=context, live=B)
        self.s = np.zeros(B, dtype=np.int64)
        self.uses_ple = True
        self.parts = SimpleNamespace(ple_host=SimpleNamespace(contexts=np.zeros((B, 2), dtype=np.int64)))
        self.pending, self.closed, self.rounds, self.commits, self.resets = None, False, [], [], 0
        self.events, self.commit_calls, self.folded, self.uploads, self.prefetch_used = [], 0, 0, 0, 0
        self.bound = lambda: None  # a callable -> the set of bound lanes (the harness sets it), None = not checked
        self.drafter = None

    def round_wide(self, x, d, pos, width, commit=None, feed=None):
        return self._read(self._launch(x, d, pos, width, commit, feed))

    def launch_wide(self, x, d, pos, width, commit=None, feed=None):
        return self._launch(x, d, pos, width, commit, feed)

    def read_wide(self, handle):
        return self._read(handle)

    def _prefetch(self, stage):
        self.events.append(("prefetch",))
        assert stage.cand_pos is not None and stage.cand_pos.shape == (stage.width, self.B)
        return stage.cand_pos.copy()  # [width, B]: the candidate "tables" (positions stand in) of every commit length

    def _launch(self, x, d, pos, width, commit, feed):
        if commit is not None:
            assert self.commit_folds, "a commit was folded into a round of a model that does not fold"
            self._commit(commit[0], commit[1], folded=True, live=commit[2] if len(commit) > 2 else None)
        assert self.pending is None, "round before commit"
        assert width in self.wide_widths, (width, self.wide_widths)
        x, d, pos = x.numpy().astype(np.int64), d.numpy().astype(np.int64), np.asarray(pos)
        assert x.shape == (self.B,) and d.shape == (self.B, width - 1) and pos.shape == (self.B,)
        assert ((x >= 0) & (x < VOCAB)).all() and (
            (d >= 0) & (d < VOCAB)
        ).all(), "a token id outside [0, VOCAB) reached the model (a PLACEHOLDER?)"
        assert int(pos.max()) + 2 <= self.context
        toks = np.concatenate([x[:, None], d], axis=1)  # [B, width]: the tokens consumed by rows 0 .. width - 1
        S, s = [], self.s
        for j in range(width):
            s = vupd(s, toks[:, j])
            S.append(s)
        S = np.stack(S, axis=1)  # [B, width]: the state after consuming row j
        y = vnxt(S)
        hist = np.concatenate(
            [self.parts.ple_host.contexts, toks], axis=1
        )  # the committed context, then this round's tokens
        ctx = np.stack(
            [hist[:, n : n + 2] for n in range(width + 1)], axis=1
        )  # the PLE context after n consumed tokens
        by_adv = None
        if self.inround:  # drafts for every commit length: next x = nxt(S[adv - 1])
            by_adv = np.stack([chain_from(S[:, n], self.K) for n in range(width)], axis=1)
        dadv = None
        self.uploads += 1 if feed is not None else 3  # one packed block vs ids + lane tables + flags
        if feed is not None:
            pk = np.asarray(feed.packed)
            assert pk.shape == (self.B, 5 + width - 1) and feed.width == width and pk.dtype == np.int32
            assert (
                (pk[:, 0] == x).all() and (pk[:, 1] == pos).all() and (pk[:, 5:] == d).all()
            ), "packed feed != the round's inputs"
            want_prev = np.ones(self.B, dtype=np.int64) if commit is None else np.asarray(commit[1])
            assert (pk[:, 2] == want_prev).all(), "the packed adv_prev is not the commit this round starts with"
            nv = pk[:, 4].astype(np.int64)
            assert ((nv >= 0) & (nv <= width - 1)).all()
            if feed.prefetched is not None:
                ok, adv = np.asarray(feed.prefetched_ok), np.asarray(feed.prefetched_adv)
                for l in np.flatnonzero(ok):
                    assert (
                        feed.prefetched[adv[l] - 1, l] == pos[l]
                    ), f"prefetched table of lane {l} is candidate {adv[l]}'s, not this round's position"
                self.prefetch_used += int(ok.sum())
            if self.dev_adv:
                valid = np.arange(width - 1)[None, :] < nv[:, None]
                rej = valid & (y[:, : width - 1] != d)
                dadv = np.where(rej.any(axis=1), rej.argmax(axis=1) + 1, nv + 1)
        self.pending = SimpleNamespace(
            S=S, width=width, bound=self.bound()
        )  # the lanes bound when the round ran: a folded commit lands after a release
        self.rounds.append(SimpleNamespace(x=x.copy(), d=d.copy(), pos=pos.copy(), width=width))
        self.events.append(("launch", width))
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

        return wide.WideOut(
            y=y,
            width=width,
            ctx_after=ctx if not self.takes_feed else None,
            taps=S,
            drafts_by_adv=by_adv,
            device_adv=dadv,
        )

    def _read(self, ro):
        self.events.append(("read",))
        return ro

    def commit_wide(self, pos, adv, live=None):
        self._commit(pos, adv, folded=False, live=live)

    def _commit(self, pos, adv, folded, live=None):
        assert self.pending is not None, "commit without a round"
        assert (
            live is not None
        ) == self.commit_live, "the live mask rides the commit exactly when the model asks for it (commit_live)"
        adv, w = np.asarray(adv, dtype=np.int64), self.pending.width
        assert adv.shape == (self.B,) and ((adv >= 1) & (adv <= w)).all(), (adv.tolist(), w)
        bound = self.pending.bound
        if live is not None:
            live = np.asarray(live)
            assert live.shape == (self.B,) and live.dtype == bool, (live.shape, live.dtype)
            assert bound is None or set(np.flatnonzero(live).tolist()) <= set(bound), (live.tolist(), sorted(bound))
        if bound is not None:
            assert all(
                adv[l] == 1 for l in range(self.B) if l not in bound
            ), f"an idle lane advanced {adv.tolist()} (bound {sorted(bound)})"
        self.s = self.pending.S[np.arange(self.B), adv - 1]
        self.commits.append(
            SimpleNamespace(
                pos=np.asarray(pos).copy(), adv=adv.copy(), folded=folded, live=None if live is None else live.copy()
            )
        )
        self.folded += folded
        self.commit_calls += not folded
        self.pending = None

    def reset_state(self):
        self.s[:] = 0
        self.parts.ple_host.contexts[:] = 0
        self.resets += 1

    def close(self):
        self.closed = True


class ToyDrafter:
    """A drafter that sees only the round output (``taps`` = the per-row states) and the commit length: guesses the continuation (right on 2 of 3 states).  ``script(lane, call)`` -> a: the first ``a`` drafts of a lane are the
    TRUE continuation, the rest wrong (every commit length 1 .. K + 1 on demand); ``nvs`` (callable lane, call) -> offered count (None = K).
    """

    def __init__(self, script=None, nvs=None):
        self.script, self.nvs, self.calls = script, nvs, 0

    def propose(self, ro, adv, live, K):
        B = adv.shape[0]
        s_c = np.asarray(ro.taps)[np.arange(B), np.asarray(adv) - 1]
        acc = None if self.script is None else np.array([self.script(l, self.calls) for l in range(B)])
        ids = chain_from(s_c, K, acc)
        nv = None if self.nvs is None else np.array([self.nvs(l, self.calls) for l in range(B)], dtype=np.int64)
        self.calls += 1
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

        return wide.DraftResult(ids=ids, num_valid=nv)


# ---------------------------------------------------------------------------------------------------------------------------- the plugin simulator
@dataclass
class ReqK:
    prompt: list
    max_new: int
    out: list
    x: int
    pos: int
    slot: int
    drafts: list = field(default_factory=list)
    count: int = 1
    done: bool = False
    nvs: list = field(default_factory=list)  # num_valid of each of this request's verifies
    counts: list = field(default_factory=list)  # committed counts of each


class PluginSimK:
    """The slice of the plugin the adapter sees for K drafts.  ``layout`` 'front': live rows packed first + ``slot_remap`` (single-process / DP batch); 'slots': a request's row is its slot, padding rows between (lane mode).
    ``trim`` True: the scheduler's budget (a request never verifies more drafts than max_new - output - 1) and ``max_model_len`` room, as vLLM / the runner do.
    """

    def __init__(self, adapter, spec, layout="front", trim=True):
        self.a, self.B, self.K, self.spec, self.layout, self.trim = (
            adapter,
            adapter.B,
            adapter._wide.K,
            spec,
            layout,
            trim,
        )
        self.plan = type(adapter).spec_plan(None, adapter.B, adapter._wide.K)
        assert isinstance(self.plan, spec.SpecPlan), self.plan
        self.reqs: list[ReqK] = []
        self.steps = 0
        if hasattr(adapter.model, "bound"):
            adapter.model.bound = lambda: set(adapter.driver.bound.values())

    def _slot_for_new(self):
        held = {r.slot for r in self.reqs}
        return next(s for s in range(self.B) if s not in held)

    def prefill(self, prompt, max_new, **kw):
        r = ReqK(prompt=list(prompt), max_new=max_new, out=[], x=0, pos=0, slot=self._slot_for_new())
        res = self.a.prefill_forward(
            torch.tensor([prompt], dtype=torch.int64), None, None, prompt_lens=np.array([len(prompt)]), start_pos=np.array([0]), empty_slots=[r.slot], **kw
        )  # fmt: skip
        ids = res[0] if isinstance(res, tuple) else res
        r.x, r.pos, r.out = int(ids[0, 0]), len(prompt), [int(ids[0, 0])]
        self.reqs.append(r)
        return r

    def step(self, shuffle=None, propose=True):
        a, B, K, spec = self.a, self.B, self.K, self.spec
        W = 1 + K
        if shuffle is not None:
            self.reqs = shuffle(self.reqs)
        if self.layout == "front":
            want = [r.slot for r in self.reqs]
            remap = want + [s for s in range(B) if s not in want]
            row_of = {id(r): i for i, r in enumerate(self.reqs)}
        else:
            remap, row_of = None, {id(r): r.slot for r in self.reqs}
        cap = self.plan.draft_cap(len(self.reqs))
        tokens, positions = torch.zeros(B, W, dtype=torch.int32), torch.full((B, W), -1, dtype=torch.int32)
        drafts = torch.full((B, K), PLACEHOLDER, dtype=torch.int32)
        nv, ac = torch.zeros(B, dtype=torch.int32), torch.ones(B, dtype=torch.int32)
        for r in self.reqs:
            row = row_of[id(r)]
            sched = r.drafts[: max(0, r.max_new - len(r.out) - 1)] if self.trim else r.drafts
            dr = sched[:cap]
            tokens[row, 0], positions[row, 0], ac[row] = r.x, r.pos, r.count
            tokens[row, 1:] = PLACEHOLDER
            for j, t in enumerate(dr):
                tokens[row, 1 + j], positions[row, 1 + j], drafts[row, j] = t, r.pos + 1 + j, t
            nv[row] = len(dr)
            r.nvs.append(len(dr))
        out = a.decode_forward(
            tokens, positions, slot_remap=None if remap is None or remap == list(range(B)) else remap, spec_mode="argmax_ids", num_valid_drafts=nv,
            accepted_counts=ac, reload_inputs=True, reload_page_table=False, read_from_device=False,
        )  # fmt: skip
        need = 1 + max(
            [
                len(r.drafts[: max(0, r.max_new - len(r.out) - 1)][:cap]) if self.trim else len(r.drafts[:cap])
                for r in self.reqs
            ]
            or [0]
        )  # (r.out has not moved yet)
        widths = a._wide.widths
        assert a._pending["width"] == min(w for w in widths if w >= need), (
            a._pending["width"],
            need,
            widths,
        )  # the narrowest compiled width that holds every offered draft: not narrower (drafts lost), not wider (rows wasted)
        if remap is not None:
            for i, r in enumerate(self.reqs):  # the remap is accepted: slot numbering follows the rows
                r.slot = i
        ids = out.argmax_ids
        assert tuple(ids.shape) == (B, W) and ids.dtype == torch.int32
        committed, counts = spec.accept_greedy_drafts(ids, drafts[:, : int(ids.shape[1]) - 1], nv)
        for r in self.reqs:
            row = row_of[id(r)]
            block = [int(t) for t in committed[row, : int(counts[row])]]
            block = block[: r.max_new - len(r.out)]  # the length cap truncates what the request publishes
            r.counts.append(len(block))
            r.out.extend(block)
            r.x, r.pos, r.count = block[-1], r.pos + len(block), max(len(block), 1)
            if len(r.out) >= r.max_new:
                r.done = True
        first = positions[:, 0].to(torch.int32)
        cpos = (first.unsqueeze(1) + torch.arange(1, W + 1, dtype=torch.int32)).masked_fill(
            (first < 0).unsqueeze(1), -1
        )
        if propose:
            d = a.propose_draft_tokens(K, committed, cpos, counts, hidden=None)
            assert isinstance(d, spec.DraftOutput)
            ids_d, offered = d.draft_token_ids, d.num_valid
            assert ids_d.dtype == torch.int32 and tuple(ids_d.shape) == (B, K), (ids_d.dtype, ids_d.shape)
            assert offered is None or (
                offered.dtype == torch.int32
                and tuple(offered.shape) == (B,)
                and not bool(((offered < 0) | (offered > K)).any())
            )
            for r in self.reqs:
                row = row_of[id(r)]
                n = K if offered is None else int(offered[row])
                if n and not bool(((ids_d[row, :n] >= 0) & (ids_d[row, :n] < VOCAB)).all()):
                    raise ValueError("draft id outside the vocabulary")
                room = a.context - (len(r.prompt) + len(r.out)) if self.trim else n
                r.drafts = [int(t) for t in ids_d[row, : max(0, min(n, room))]]
        for r in [r for r in self.reqs if r.done]:
            a.release_request(r.slot)
        self.reqs = [r for r in self.reqs if not r.done]
        self.steps += 1
        return committed, counts

    def run(self, max_steps=100000):
        n = 0
        while self.reqs:
            self.step()
            n += 1
            assert n < max_steps, "a request never finished"
