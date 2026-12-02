# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""12-layer text stack (embedding -> 12 decoder layers -> final norm) vs HF fp32 last_hidden_state.

Gates per case: stack PCC >= 0.995 and, per sequence, min over non-overlapping 64-token windows of
cosine(mean-pooled TT hidden, mean-pooled HF hidden) >= 0.99 (tests/common.py window_cosines).
Also: chunked == unchunked (token chunking is exact), determinism, and a runtime fallback audit (no
torch call, no ttnn.from_torch / to_torch / host transfer inside TextModel.forward) on the chunked path.
Lengths >= 16384 live in test_text_model_long.py.
"""

import pytest
import torch
from torch.overrides import TorchFunctionMode

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import (
    BATCH2_LENS,
    PCC_BAR,
    SEQ_LENS,
    WINDOW_COS_BAR,
    format_metrics,
    report,
    stack_metrics,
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


def _run(model, ref, token_chunk="default"):
    inputs = model.prepare_inputs(ref.input_ids, ref.attention_mask, token_chunk=token_chunk)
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
    rows = [stack_metrics(tt[b, :n], ref.last_hidden[b, :n]) for b, n in enumerate(lengths)]
    min_window = min(m["min_window_cos"] for m in rows)
    report(
        "text_stack/12_layers+final_norm",
        value,
        lengths,
        f"max_abs={err.max():.3e} mean_abs={err.mean():.3e} | " + " | ".join(format_metrics(m) for m in rows),
    )
    assert value >= PCC_BAR
    assert min_window >= WINDOW_COS_BAR


@pytest.mark.parametrize(
    "lengths, token_chunk", [([8192], 2048), (BATCH2_LENS, 128)], ids=["8192_c2048", "333x128_c128"]
)
def test_text_model_chunked_equals_unchunked(lengths, token_chunk, text_model, reference_for):
    """Token chunking (GDN state + conv history carry, MLP row blocks) reproduces the one-step run."""
    ref = reference_for(lengths)
    whole = _run(text_model, ref, token_chunk=None)
    chunked = _run(text_model, ref, token_chunk=token_chunk)
    value = valid_pcc(chunked, whole, lengths)
    max_diff = (valid_rows(chunked, lengths) - valid_rows(whole, lengths)).abs().max().item()
    identical = torch.equal(valid_rows(chunked, lengths), valid_rows(whole, lengths))
    report(
        f"text_stack/chunked_c{token_chunk}_vs_unchunked",
        value,
        lengths,
        f"identical={identical} max_diff={max_diff:.3e}",
    )
    assert value >= 0.9999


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
    function runs and no host<->device conversion happens. token_chunk=128 makes the forward take the
    chunked paths (GDN chunk loop with state + conv carry, MLP row blocks, per-row matmul attention
    with key-padding bias)."""
    ref = reference_for(BATCH2_LENS)
    inputs = text_model.prepare_inputs(ref.input_ids, ref.attention_mask, token_chunk=128)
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
        f"token_chunk=128 torch_calls={len(rec.calls)} host_conversions={len(host_calls)}",
    )
    assert not rec.calls, f"torch calls inside forward: {sorted(set(rec.calls))}"
    assert not host_calls, f"host conversions inside forward: {host_calls}"
    tt = TextModel.to_torch(out, inputs)
    assert valid_pcc(tt, ref.last_hidden, BATCH2_LENS) >= PCC_BAR
