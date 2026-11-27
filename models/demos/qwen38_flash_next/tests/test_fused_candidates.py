# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused sampling candidates (TEN-115 2A, run_config QWEN38_FUSED_CANDIDATES) wired into the model, on the host
with fakes: on, Qwen38FlashNextModel._candidates_device hands back the LM-head candidate programs' (index, value)
(tt/lm_head_topk.py LMCandidatesOp, built once, its greedy pair freed) and runs none of the old ops; off, the old chain
(typecast, pad, bf16 top-k, typecast, untilize, gather) runs as before; the traces' warm-up runs the programs, so a
sampled step after the capture compiles nothing new (ensure_warm). The device run: tests/test_galaxy_lm_candidates.py
and test_galaxy_slots with the switch on and off. Also the per-user on / off comparison those Galaxy tests use
(tests/fused_candidates_compare.py) on fake step outputs: it passes when the modes agree, checks a fallback against
the full logits, and fails on a wrong candidate."""

from types import SimpleNamespace

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.fused_candidates_compare import ModeComparison, compare_modes, step_requests
from models.demos.qwen38_flash_next.tt import model as model_module
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.sampling import (
    CANDIDATES_PER_CHIP,
    PATH_CANDIDATES,
    PATH_FULL_TIES,
    PATH_GREEDY,
    UserParams,
)

OLD_OPS = ("typecast", "pad", "topk", "to_layout", "gather")


def _record_old_ops(monkeypatch, calls):
    def op(name):
        def run(*a, **kw):
            calls.append(name)
            if name == "topk":
                return SimpleNamespace(name="top_val"), SimpleNamespace(name="topk_idx", dtype=ttnn.uint16)
            return SimpleNamespace(name=name, shape=[1, 1, 4, 62080], dtype=ttnn.uint32)

        return run

    for name in OLD_OPS:
        monkeypatch.setattr(ttnn, name, op(name))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: calls.append(f"free {getattr(t, 'name', t)}"))


def test_on_the_programs_give_the_candidates(monkeypatch):
    calls = []
    _record_old_ops(monkeypatch, calls)
    m = SimpleNamespace(fused_candidates=True, _candidates_program=lambda logits: ("idx", "val", logits))
    assert Qwen38FlashNextModel._candidates_device(m, "logits", "logits_rm") == ("idx", "val", "logits")
    assert not calls, f"old ops ran: {calls}"


def test_off_the_old_ops_run(monkeypatch):
    calls = []
    _record_old_ops(monkeypatch, calls)
    m = SimpleNamespace(fused_candidates=False, _candidates_program=None)
    idx, val = Qwen38FlashNextModel._candidates_device(m, "logits", "logits_rm")
    assert [c for c in calls if not c.startswith("free")] == [
        "typecast",
        "pad",
        "topk",
        "typecast",
        "to_layout",
        "gather",
    ]
    assert (idx.name, val.name) == ("to_layout", "gather")


class _FakeOp:
    built = []

    def __init__(self, mesh, users, width, k):
        _FakeOp.built.append((mesh, users, width, k))
        self.calls = []

    def __call__(self, logits):
        self.calls.append(logits)
        return tuple(SimpleNamespace(name=n) for n in ("idx", "val", "greedy_idx", "greedy_val"))


def test_the_program_is_built_once_and_its_greedy_pair_freed(monkeypatch):
    _FakeOp.built = []
    freed = []
    monkeypatch.setattr(model_module, "LMCandidatesOp", _FakeOp)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t.name))
    m = SimpleNamespace(_candidate_op=None, mesh="mesh", cols=4, vocab=248_320)
    for step in range(2):
        idx, val = Qwen38FlashNextModel._candidates_program(m, f"logits {step}")
        assert (idx.name, val.name) == ("idx", "val")
    assert _FakeOp.built == [("mesh", 4, 62_080, CANDIDATES_PER_CHIP)]
    assert m._candidate_op.calls == ["logits 0", "logits 1"]
    assert freed == ["greedy_idx", "greedy_val"] * 2


def test_the_warm_up_runs_the_programs_before_the_capture(monkeypatch):
    """warm_sampling_candidates (the traces' warm-up) runs _candidates_device, so with the switch on it runs the
    programs and marks them warm; a sampled step after the capture then passes ensure_warm and runs them again."""
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    ran = []
    m = SimpleNamespace(_warm_shapes=set(), decode_trace=None, fused_candidates=True)
    m.ensure_warm = lambda keys: Qwen38FlashNextModel.ensure_warm(m, keys)
    m._mark_warm = lambda keys: Qwen38FlashNextModel._mark_warm(m, keys)
    m._program_count = lambda: 0
    m._has_slot_prefill_trace = lambda: Qwen38FlashNextModel._has_slot_prefill_trace(m)  # none captured
    m._check_no_new_programs = lambda programs, what: None
    m._candidates_program = lambda logits: ran.append(logits) or ("idx", "val")
    m._candidates_device = lambda logits, logits_rm: Qwen38FlashNextModel._candidates_device(m, logits, logits_rm)
    m._candidates_host = lambda idx, val: (idx, val)
    Qwen38FlashNextModel.warm_sampling_candidates(m, logits="warm logits", logits_rm=None)
    m.decode_trace = SimpleNamespace(traces={128: object()})  # captured
    assert Qwen38FlashNextModel.sampling_candidates(m, logits="step logits", logits_rm=None) == ("idx", "val")
    assert ran == ["warm logits", "step logits"]


# ------------------------------------------------------------------------------- the per-user on / off comparison
# tests/fused_candidates_compare.py (the Galaxy tests' compare_modes) on fake step outputs: 2 x 2 users, 4 chips each.
ROWS = COLS = 2
CHIPS = 4
VOCAB = CHIPS * 1024
SAMPLED = UserParams(temperature=1.0, top_k=20, top_p=0.95)


class _FakeOutputs:
    """A step's outputs: full logits [rows, cols, vocab]; candidates() as the model returns them for the mode the fake
    model is in (on: each chip's exact top-64; off: the same unless `off_candidates` replaces a user's)."""

    def __init__(self, model, logits, off_candidates=None):
        self.model, self.full, self.off = model, logits, off_candidates or {}

    def logits(self):
        return self.full

    def greedy(self):
        return self.full.argmax(-1)

    def candidates(self):
        part = VOCAB // CHIPS
        ids = torch.zeros(ROWS, COLS, CHIPS, CANDIDATES_PER_CHIP, dtype=torch.long)
        vals = torch.zeros(ROWS, COLS, CHIPS, CANDIDATES_PER_CHIP)
        for r in range(ROWS):
            for c in range(COLS):
                for chip in range(CHIPS):
                    x = self.full[r, c, chip * part : (chip + 1) * part]
                    order = torch.argsort(x, descending=True, stable=True)[:CANDIDATES_PER_CHIP]
                    ids[r, c, chip], vals[r, c, chip] = order + chip * part, x[order]
                if not self.model.fused_candidates and (r, c) in self.off:
                    ids[r, c], vals[r, c] = self.off[(r, c)]
        return ids, vals


def _fake_step(seed):
    g = torch.Generator().manual_seed(seed)
    model = SimpleNamespace(fused_candidates=True, vocab=VOCAB)
    logits = torch.randn(ROWS, COLS, VOCAB, generator=g) * 3
    params = {
        (r, c): (r * COLS + c, UserParams() if (r + c) % 2 == 0 else SAMPLED) for r in range(ROWS) for c in range(COLS)
    }
    return model, logits, params


def test_compare_modes_passes_when_both_modes_agree():
    model, logits, params = _fake_step(1)
    stats = ModeComparison()
    for step in range(3):
        compare_modes(model, _FakeOutputs(model, logits), step_requests(params, step, ROWS * COLS), "step", stats)
    assert stats.user_steps == 12 and stats.same_path == 12 and stats.equal_tokens == 12 and stats.covered == 12
    assert stats.paths[True] == {PATH_GREEDY: 6, PATH_CANDIDATES: 6} and model.fused_candidates


def test_compare_modes_checks_each_fallback_against_the_full_logits():
    """User (1, 0) is sampled; with the switch off its candidates hold ties at the cut (one chip's list all at the
    top_k-th largest value), so the off run reads the full logits and the on run the candidates: the paths differ for
    that user only, its off token is checked against the reference draw on the full logits, the others still per
    user."""
    model, logits, params = _fake_step(2)
    kth = torch.sort(logits[1, 0], descending=True).values[SAMPLED.top_k - 1]
    ids = torch.arange(CHIPS * CANDIDATES_PER_CHIP).reshape(CHIPS, CANDIDATES_PER_CHIP)
    good = _FakeOutputs(model, logits).candidates()
    off_ids, off_vals = good[0][1, 0].clone(), good[1][1, 0].clone()
    off_ids[3], off_vals[3] = ids[3] + 3 * (VOCAB // CHIPS), kth
    stats = ModeComparison()
    outputs = _FakeOutputs(model, logits, {(1, 0): (off_ids, off_vals)})
    compare_modes(model, outputs, step_requests(params, 0, ROWS * COLS), "step", stats)
    assert stats.paths[False][PATH_FULL_TIES] == 1 and stats.paths[True][PATH_FULL_TIES] == 0
    assert stats.same_path == 3 and stats.fallback_checked == 1 and stats.covered == 3


def test_compare_modes_fails_on_a_wrong_candidate(expect_error):
    """The on run drops a user's best logit from its candidates: the per-user check against the full logits fails."""
    model, logits, params = _fake_step(3)

    class _Broken(_FakeOutputs):
        def candidates(self):
            ids, vals = super().candidates()
            if self.model.fused_candidates:
                best = int(vals[0, 1].reshape(-1).argmax())
                vals[0, 1].view(-1)[best] = float("-inf")
            return ids, vals

    with expect_error(AssertionError, r"user \(0, 1\)"):
        compare_modes(model, _Broken(model, logits), step_requests(params, 0, ROWS * COLS), "step", ModeComparison())
    assert model.fused_candidates, "the switch is restored"


def test_step_requests_seed_every_sampled_user_per_step():
    _, _, params = _fake_step(4)
    a, b = step_requests(params, 0, 4), step_requests(params, 1, 4)
    sampled = [chip for chip, (_, p) in params.items() if not p.greedy]
    assert all(a[chip].params.seed is None for chip in params if chip not in sampled)
    seeds = {a[chip].params.seed for chip in sampled} | {b[chip].params.seed for chip in sampled}
    assert len(seeds) == 2 * len(sampled), "one seed per (step, slot)"
