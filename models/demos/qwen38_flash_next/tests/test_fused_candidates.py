# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused sampling candidates (TEN-115 2A, run_config QWEN38_FUSED_CANDIDATES) wired into the model, on the host
with fakes: on, Qwen38FlashNextModel._candidates_device hands back the LM-head candidate programs' (index, value)
(tt/lm_head_topk.py LMCandidatesOp, built once, its greedy pair freed) and runs none of the old ops; off, the old chain
(typecast, pad, bf16 top-k, typecast, untilize, gather) runs as before; the traces' warm-up runs the programs, so a
sampled step after the capture compiles nothing new (ensure_warm). The device run: tests/test_galaxy_lm_candidates.py
and test_galaxy_slots with the switch on and off."""

from types import SimpleNamespace

import ttnn
from models.demos.qwen38_flash_next.tt import model as model_module
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.sampling import CANDIDATES_PER_CHIP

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
    m._check_no_new_programs = lambda programs, what: None
    m._candidates_program = lambda logits: ran.append(logits) or ("idx", "val")
    m._candidates_device = lambda logits, logits_rm: Qwen38FlashNextModel._candidates_device(m, logits, logits_rm)
    m._candidates_host = lambda idx, val: (idx, val)
    Qwen38FlashNextModel.warm_sampling_candidates(m, logits="warm logits", logits_rm=None)
    m.decode_trace = SimpleNamespace(traces={128: object()})  # captured
    assert Qwen38FlashNextModel.sampling_candidates(m, logits="step logits", logits_rm=None) == ("idx", "val")
    assert ran == ["warm logits", "step logits"]
