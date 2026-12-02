# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Long-context 12-layer text stack vs HF fp32 last_hidden_state, batch 1, up to the advertised 262144.

Gates per length: stack PCC >= 0.995 and min over non-overlapping 64-token windows of
cosine(mean-pooled TT, mean-pooled HF) >= 0.99. Per-token cosine p50/p1/min and the peak DRAM sampled
at every ttnn.deallocate are logged (informational).

Default run: 16384 and 32768. Set PPLX_LONG_CONTEXT=1 to add 65536, 100003 (not tile-aligned), 131072,
262144 and the 65536 determinism check. Cost on one P150a (measured 2026-12-02, see
doc/functional_text/README.md): TT forward 6 s / 6 s / 22 s / 62 s / 94 s / 372 s for 16384 ... 262144
(about 10.5 min for the opt-in set plus model load); the HF fp32 CPU references are cached after the
first run (first run: 27 s, 68 s, 3.5 min, 7 min, 13 min, 46 min; host max RSS 32.7 GB at 262144).
262144 currently fails the window gate (0.987 < 0.99, kernel-limited; README "What limits precision").
"""

import os
import time

import pytest
import torch

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import PCC_BAR, WINDOW_COS_BAR, format_metrics, stack_metrics
from models.demos.pplx_embed_v2_context.tt.text_model import TextModel

LONG = os.environ.get("PPLX_LONG_CONTEXT", "0") == "1"
needs_long = pytest.mark.skipif(not LONG, reason="set PPLX_LONG_CONTEXT=1 for lengths >= 65536")

LENGTHS = [16384, 32768] + [pytest.param(n, marks=needs_long) for n in (65536, 100003, 131072, 262144)]


@pytest.fixture(scope="module")
def long_model(pplx_device, text_cfg, text_state, precision):
    model = TextModel.from_state_dict(text_state, text_cfg, pplx_device, precision)  # RoPE table: 262144 rows
    model.load_device_weights()
    return model


@pytest.fixture(scope="module")
def long_reference(hf_model_fn):
    """last_hidden-only HF reference (per-layer captures would be 1 GiB per tensor at 262144)."""
    from models.demos.pplx_embed_v2_context.reference.hf_reference import cached_reference

    def get(n):
        return cached_reference(hf_model_fn, [n], capture_layers=(), capture_sublayers=(), capture_misc=False)

    return get


def _run(model, ref, device):
    """Forward once; returns (host [L, H] float32, seconds, peak DRAM bytes sampled at deallocations)."""
    peak = [0]
    dealloc = ttnn.deallocate

    def sampling_dealloc(t, *a, **k):
        v = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        peak[0] = max(peak[0], v.total_bytes_allocated_per_bank * v.num_banks)
        return dealloc(t, *a, **k)

    inputs = model.prepare_inputs(ref.input_ids, ref.attention_mask)
    ttnn.deallocate = sampling_dealloc
    try:
        t0 = time.time()
        out = model(inputs)
        ttnn.synchronize_device(device)
        seconds = time.time() - t0
    finally:
        ttnn.deallocate = dealloc
    host = TextModel.to_torch(out, inputs)[0]
    ttnn.deallocate(out)
    inputs.deallocate()
    return host, seconds, peak[0]


@pytest.mark.timeout(4 * 3600)  # repo default is 300 s; 262144 needs ~6.5 min TT and ~46 min HF on first run
@pytest.mark.parametrize("seq_len", LENGTHS)
def test_text_model_long(seq_len, long_model, long_reference, pplx_device):
    ref = long_reference(seq_len)
    tt, seconds, peak = _run(long_model, ref, pplx_device)
    m = stack_metrics(tt, ref.last_hidden[0])
    from loguru import logger

    logger.info(
        f"LONG text_stack L={seq_len}: {format_metrics(m)} tt_forward_s={seconds:.1f} "
        f"peak_dram_sampled_GiB={peak / 2**30:.2f}"
    )
    assert m["pcc"] >= PCC_BAR
    assert m["min_window_cos"] >= WINDOW_COS_BAR


@pytest.mark.timeout(3600)
@needs_long
def test_text_model_long_determinism(long_model, long_reference, pplx_device):
    ref = long_reference(65536)
    a = _run(long_model, ref, pplx_device)[0]
    b = _run(long_model, ref, pplx_device)[0]
    from loguru import logger

    logger.info(
        f"LONG text_stack/determinism L=65536: identical={torch.equal(a, b)} max_diff={(a - b).abs().max():.3e}"
    )
    assert torch.equal(a, b)
