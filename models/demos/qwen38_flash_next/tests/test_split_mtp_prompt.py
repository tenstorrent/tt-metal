# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The MTP head's prompt pass inside a row-split prefill (Qwen38FlashNextModel._split_runs_mtp, _prefill_split_step,
Qwen38MtpHead.prefill_split, RowSplitStep.mtp_row_ids): host tests on stand-ins, no device.

A slot prefill runs the MTP head over the prompt (_mtp_prefill_pass), so the head drafts with the prompt as context. A
row split used to run the main layers only, so a row-split request was drafted with another request's (or no) prompt
context in the head's caches. Now each split step also runs the head on the step's final residual and the next tokens:
- the head's pairs: position t takes token t + 1, the prompt's last position the pad token (its next token is the
  first output token, not known during the split), across step and row boundaries;
- the head runs after the main layers, on their output, with the step and the main layers' chunk size and RoPE, and
  only with the head loaded, one user per chip and mtp_split_prompt (on by default);
- its host effects (the indexer's running position) are a split trace replay's too, and its prefill caches are freed
  with the main layers'; the warm-up runs it at the step's start, so its programs exist before any capture.
The device side (the head's KV / QSA state over the prompt after a row split): test_galaxy_mtp.py
test_row_split_fills_the_mtp_heads_prompt_context, Galaxy only.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt import model as model_module
from models.demos.qwen38_flash_next.tt import mtp as mtp_module
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.mtp import Qwen38MtpHead
from models.demos.qwen38_flash_next.tt.row_split import RowSplitStep, plan_row_split
from models.demos.qwen38_flash_next.tt.split_trace import SplitStepTrace

ROWS = 8


@pytest.mark.parametrize("n, chunk, budget", [(300, 128, None), (2109, 128, 1024)])
def test_mtp_row_ids_pair_each_position_with_the_next_token(n, chunk, budget):
    """Every step's [rows, chunk] ids: position p holds token p + 1 (also at a row's or a step's last column, whose
    next token is the next row's / step's first), the prompt's last position and the padding the pad id."""
    tokens = torch.arange(100, 100 + n)
    plans = plan_row_split(n, ROWS, chunk, dense_limit=budget)
    seen = {}
    for i, plan in enumerate(plans):
        step = RowSplitStep(None, plan, n, is_first=i == 0, is_last=i == len(plans) - 1, tokens=tokens)
        ids, positions = step.mtp_row_ids(pad_id=0), step.positions()
        assert ids.shape == (ROWS, step.chunk)
        for p, t in zip(positions.flatten().tolist(), ids.flatten().tolist()):
            seen[p] = t
    assert [seen[p] for p in range(n - 1)] == tokens[1:].tolist()
    assert seen[n - 1] == 0 and all(seen[p] == 0 for p in seen if p >= n)


class _Layer:
    def __init__(self, log, name, linear=False):
        self.log, self.name, self.is_linear, self.ple = log, name, linear, None
        self.attention = SimpleNamespace(indexer=SimpleNamespace(_pos=-1, _rope_offset=0, _rope={}))

    def forward(self, h, **kwargs):
        self.log.append((self.name, h, kwargs["split"], kwargs["chunk_size"]))
        return f"{h}>{self.name}"

    def split_host_effects(self, step):
        self.log.append(("host", self.name))


class _Step:
    def __init__(self):
        self.inputs = {}

    def row_ids(self):
        return torch.arange(ROWS * 4).reshape(ROWS, 4)

    def mtp_row_ids(self):
        return self.row_ids() + 1

    def input(self, name, make, dtype, layout=None):
        self.inputs[name] = make(self)
        return f"input {name}"


def _model(log, mtp=True, slots=True, on=True):
    model = SimpleNamespace(
        layers=[_Layer(log, "L0", linear=True), _Layer(log, "L1")],
        slots=object() if slots else None,
        mtp_split_prompt=on,
        has_attention=False,
        _embed=lambda tokens, ids=None: "h",
    )
    if mtp:
        head = _Layer(log, "head")
        model.mtp = SimpleNamespace(
            layer=head,
            prefill_split=lambda h, tokens, ids, step, chunk_size, rope: log.append(
                ("mtp", h, tokens, ids, step, chunk_size, rope)
            ),
        )
    else:
        model.mtp = None
    for name in ("_split_runs_mtp", "_split_layers", "_split_attention", "_prefill_split_step"):
        setattr(model, name, getattr(Qwen38FlashNextModel, name).__get__(model))
    return model


def test_a_split_step_runs_the_head_on_the_final_residual(monkeypatch):
    monkeypatch.setattr(model_module.ttnn, "deallocate", lambda t: None)
    log, step = [], _Step()
    model = _model(log)
    assert model._prefill_split_step(step) == "h>L0>L1"  # the main residual, unchanged by the head
    assert [e[0] for e in log] == ["L0", "L1", "mtp"]
    _, h, tokens, ids, got_step, chunk, rope = log[-1]
    assert h == "h>L0>L1" and got_step is step and chunk == PREFILL_CHUNK and rope == {}
    assert torch.equal(tokens, step.mtp_row_ids()) and ids == "input mtp_token_ids"
    assert torch.equal(step.inputs["mtp_token_ids"], step.mtp_row_ids().to(torch.int32))
    assert [layer.name for layer in model._split_layers()] == ["L0", "L1", "head"]
    assert len(model._split_attention()) == 2  # L1's and the head's (L0 is a GDN layer)


@pytest.mark.parametrize("mtp, slots, on", [(False, True, True), (True, False, True), (True, True, False)])
def test_no_head_pass_without_the_head_slots_or_the_switch(monkeypatch, mtp, slots, on):
    monkeypatch.setattr(model_module.ttnn, "deallocate", lambda t: None)
    log = []
    model = _model(log, mtp=mtp, slots=slots, on=on)
    model._prefill_split_step(_Step())
    assert [e[0] for e in log] == ["L0", "L1"]
    assert [layer.name for layer in model._split_layers()] == ["L0", "L1"]


def test_the_switch_is_on_by_default_with_its_reason():
    """mtp_split_prompt ships on (the repo rule for an optimization), its reason next to it, and a model built without
    __init__ (a stand-in) has it off."""
    import inspect

    source = inspect.getsource(Qwen38FlashNextModel.__init__)
    block = source[source.index("each row-split prefill step also runs the head") : source.index("mtp_split_prompt = ")]
    assert "On by default" in block
    assert "self.mtp_split_prompt = True" in source
    assert not Qwen38FlashNextModel._split_runs_mtp(SimpleNamespace(mtp=object(), slots=object()))


def test_the_head_pass_is_its_decoder_layer_on_the_split_step(monkeypatch):
    """Qwen38MtpHead.prefill_split: the fuse of the residual and the next tokens, then the decoder layer in prefill mode
    on the split step with the main layers' chunk size and RoPE; both freed (only the head's caches change)."""
    freed, calls = [], []
    monkeypatch.setattr(mtp_module.ttnn, "deallocate", freed.append)
    layer = SimpleNamespace(forward=lambda x, **kw: calls.append((x, kw)) or "out")
    head = SimpleNamespace(fuse=lambda h, tokens, ids: calls.append(("fuse", h, tokens, ids)) or "x", layer=layer)
    step, rope = object(), {"cos": "c", "sin": "s"}
    Qwen38MtpHead.prefill_split(head, "h", "tokens", "ids", step, 128, rope)
    assert calls[0] == ("fuse", "h", "tokens", "ids")
    assert calls[1] == ("x", {"mode": "prefill", "chunk_size": 128, "split": step, "cos": "c", "sin": "s"})
    assert freed == ["x", "out"]


def test_a_split_trace_replay_advances_the_heads_indexer(monkeypatch):
    """SplitStepTrace's host effects and saved host state cover the head's layer when it runs in the split."""
    log = []
    model = _model(log)
    tracer = SplitStepTrace(model)
    tracer.host_effects("step")
    assert log == [("host", "L0"), ("host", "L1"), ("host", "head")]
    head_indexer = model.mtp.layer.attention.indexer
    assert any(obj is head_indexer and name == "_pos" for obj, name in tracer.host_state())
    off = _model([], on=False)
    head_indexer = off.mtp.layer.attention.indexer
    assert not any(obj is head_indexer for obj, _ in SplitStepTrace(off).host_state())


def test_the_split_warm_up_runs_the_head_from_the_steps_start(monkeypatch):
    """_warm_split_step: the head's indexer continues from each warmed step's start, as the main layers' (the steps in
    between are skipped), and its prefill caches are freed with theirs."""
    monkeypatch.setattr(model_module.ttnn, "deallocate", lambda t: None)
    freed = []
    monkeypatch.setattr(model_module, "_free_prefill_caches", lambda attention: freed.append(list(attention)))
    log, seen = [], []
    model = _model(log)
    plans = plan_row_split(2109, ROWS, 128, dense_limit=1024)
    model._row_split_plan = lambda n: plans
    model._row_split_mesh = lambda: None
    model._row_split = None
    model._warm_layer_count = lambda: 2
    model._split_variant = lambda plan: None
    model._end_slot_split = lambda layers, c, completed: []
    model._split_last_token = lambda h, step: "last"
    model._logits = lambda last: None
    for layer in model.layers:
        layer.begin_slot_split = lambda c: None

    def step_run(step, n_layers):
        seen.append((step.start, model.layers[1].attention.indexer._pos, model.mtp.layer.attention.indexer._pos))
        return "h"

    model._prefill_split_step = step_run
    monkeypatch.setattr(model_module.RowSplitStep, "close", lambda self: None)
    Qwen38FlashNextModel._warm_split_step(model, 2109, 2)
    assert seen == [(0, 0, 0), (plans[2].start,) * 3]
    assert freed and model.mtp.layer.attention in freed[-1]
