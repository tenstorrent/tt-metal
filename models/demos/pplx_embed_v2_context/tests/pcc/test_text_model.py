# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""12-layer text stack (embedding -> 12 decoder layers -> final norm) vs HF fp32 last_hidden_state.

Also: determinism (same input twice -> bit-identical output) and a runtime fallback audit (no torch
call, no ttnn.from_torch / to_torch / host transfer inside TextModel.forward).
"""

import pytest
import torch
from torch.overrides import TorchFunctionMode

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import (
    BATCH2_LENS,
    PCC_BAR,
    SEQ_LENS,
    report,
    valid_pcc,
    valid_rows,
)
from models.demos.pplx_embed_v2_context.tt.text_model import TextModel

CASES = [[n] for n in SEQ_LENS] + [BATCH2_LENS]


@pytest.fixture(scope="module")
def text_model(pplx_device, text_cfg, text_state, precision):
    model = TextModel.from_state_dict(text_state, text_cfg, pplx_device, precision, max_positions=16384)
    model.load_device_weights()
    return model


def _run(model, ref):
    inputs = model.prepare_inputs(ref.input_ids, ref.attention_mask)
    out = model(inputs)
    host = TextModel.to_torch(out, inputs)
    ttnn.deallocate(out)
    inputs.deallocate()
    return host


@pytest.mark.parametrize("lengths", CASES, ids=lambda x: "x".join(map(str, x)))
def test_text_model(lengths, text_model, reference_for):
    ref = reference_for(lengths)
    tt = _run(text_model, ref)
    value = valid_pcc(tt, ref.last_hidden, lengths)
    err = (valid_rows(tt, lengths) - valid_rows(ref.last_hidden, lengths)).abs()
    cos = torch.nn.functional.cosine_similarity(
        valid_rows(tt, lengths).double(), valid_rows(ref.last_hidden, lengths).double(), dim=-1
    )
    report(
        "text_stack/12_layers+final_norm",
        value,
        lengths,
        f"max_abs={err.max():.3e} mean_abs={err.mean():.3e} min_token_cos={cos.min():.6f}",
    )
    assert value >= PCC_BAR


@pytest.mark.parametrize("lengths", [[2048], BATCH2_LENS], ids=lambda x: "x".join(map(str, x)))
def test_text_model_determinism(lengths, text_model, reference_for):
    ref = reference_for(lengths)
    a = _run(text_model, ref)
    b = _run(text_model, ref)
    max_diff = (a - b).abs().max().item()
    report("text_stack/determinism", 1.0 if torch.equal(a, b) else 0.0, lengths, f"max_diff={max_diff:.3e}")
    assert torch.equal(a, b), f"repeat run differs, max diff {max_diff}"


class _TorchCallRecorder(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls.append(getattr(func, "__name__", str(func)))
        return func(*args, **(kwargs or {}))


def test_text_model_fallback_audit(text_model, reference_for, monkeypatch):
    """Inputs are prepared and uploaded before, and read back after, the forward; inside it no torch
    function runs and no host<->device conversion happens."""
    ref = reference_for(BATCH2_LENS)
    inputs = text_model.prepare_inputs(ref.input_ids, ref.attention_mask)
    text_model(inputs)  # warm-up: lazy weights already loaded; compile programs

    host_calls = []

    def spy(name, fn):
        def wrapped(*a, **k):
            host_calls.append(name)
            return fn(*a, **k)

        return wrapped

    for name in ("from_torch", "to_torch", "as_tensor"):
        monkeypatch.setattr(ttnn, name, spy(name, getattr(ttnn, name)))
    monkeypatch.setattr(ttnn.Tensor, "cpu", spy("Tensor.cpu", ttnn.Tensor.cpu))
    monkeypatch.setattr(ttnn.Tensor, "to_torch", spy("Tensor.to_torch", ttnn.Tensor.to_torch))

    rec = _TorchCallRecorder()
    with rec:
        out = text_model(inputs)
    monkeypatch.undo()
    report(
        "text_stack/fallback_audit",
        1.0 if not (rec.calls or host_calls) else 0.0,
        BATCH2_LENS,
        f"torch_calls={len(rec.calls)} host_conversions={len(host_calls)}",
    )
    assert not rec.calls, f"torch calls inside forward: {sorted(set(rec.calls))}"
    assert not host_calls, f"host conversions inside forward: {host_calls}"
    tt = TextModel.to_torch(out, inputs)
    assert valid_pcc(tt, ref.last_hidden, BATCH2_LENS) >= PCC_BAR
