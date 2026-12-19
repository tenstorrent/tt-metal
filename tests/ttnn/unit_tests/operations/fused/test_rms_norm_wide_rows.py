# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn.rms_norm on rows too wide for the full-width single-read buffers.

An interleaved RMS norm (no residual, TILE weight) whose full-width buffers do not fit L1 keeps the single-read kernel
with a block-sized x^2 buffer and a one-tile accumulator (the block-squared plan) when that fits, instead of the
streaming kernel that reads every row twice. The x^2 row sums keep the streaming kernel's reduction order and
accumulator, so the output is bit-identical to the streaming kernel's on the same rows (a zero residual keeps an RMS
norm on the streaming kernel, and x + 0 is x); the tests check that and the PCC against torch.
"""

import pytest
import torch
from loguru import logger

import ttnn

EPS = 1e-5
PCC_VS_TORCH = 0.999

# (rows, width, input dtype, compute config, block-squared plan on Blackhole); width 8192 takes the block-squared plan
# on Blackhole, width 12288 is too wide for its buffers as well and stays streaming
CASES = [
    (32, 8192, "bfloat16", "default", True),
    (4096, 8192, "bfloat16", "default", True),
    (4096, 8192, "bfloat16", "hifi4_fp32", True),
    (1024, 12288, "bfloat16", "hifi4_fp32", False),
    (4096, 8192, "bfloat8_b", "hifi4_fp32", True),
]
CASE_IDS = [f"r{r}-w{w}-{dt}-{ck}" for r, w, dt, ck, _ in CASES]


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


def _inputs(rows, width, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 1, rows, width, generator=g) * 3.0 + torch.randn(1, 1, 1, width, generator=g)
    w = (1.0 + 0.5 * torch.randn(width, generator=g)).bfloat16()
    return x, w


def _compute_config(device, ck):
    if ck != "hifi4_fp32":
        return None
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def holds_full_rows(tx, tw, compute, **kwargs):
    """Whether an rms_norm call allocates a buffer of at least a full row of tiles (one byte per element): the
    single-read kernels keep x for the whole row, the streaming kernel only blocks of it. Graph capture without
    dispatch records the program's buffer allocations."""
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        ttnn.rms_norm(tx, epsilon=EPS, weight=tw, compute_kernel_config=compute, **kwargs)
    finally:
        graph = ttnn.graph.end_graph_capture()
    sizes = [int(n["params"]["size"]) for n in graph if n["node_type"] == "dataflow_buffer_allocate"]
    assert sizes, "graph capture recorded no buffer allocations"
    return max(sizes) >= tx.shape[-1] * 32


def run_case(device, rows, width, dt, ck):
    """(input as stored, weight, block-squared output, streaming output, repeat of the block-squared call)."""
    x, w = _inputs(rows, width, seed=rows + width)
    tx = ttnn.from_torch(x, dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=device)
    tw = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    zero = ttnn.from_torch(torch.zeros_like(x), dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=device)
    compute = _compute_config(device, ck)
    out = ttnn.to_torch(ttnn.rms_norm(tx, epsilon=EPS, weight=tw, compute_kernel_config=compute))
    again = ttnn.to_torch(ttnn.rms_norm(tx, epsilon=EPS, weight=tw, compute_kernel_config=compute))
    streaming = ttnn.to_torch(
        ttnn.rms_norm(tx, epsilon=EPS, weight=tw, residual_input_tensor=zero, compute_kernel_config=compute)
    )
    return ttnn.to_torch(tx).float(), w, out, streaming, again


@pytest.mark.parametrize("rows, width, dt, ck, _", CASES, ids=CASE_IDS)
def test_rms_norm_wide_rows(device, rows, width, dt, ck, _):
    x, w, out, streaming, again = run_case(device, rows, width, dt, ck)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
    a, b = out.float(), streaming.float()
    pcc, pcc_s, pcc_vs_s = _pcc(a, ref), _pcc(b, ref), _pcc(a, b)
    n_diff = int((a != b).sum())
    logger.info(
        f"rows {rows} width {width} {dt} {ck}: PCC vs torch {pcc:.6f} (streaming {pcc_s:.6f}); vs streaming PCC "
        f"{pcc_vs_s:.7f}, {n_diff} of {a.numel()} elements differ, max |diff| {(a - b).abs().max().item():.4g}"
    )
    assert torch.equal(out, again), "a repeated call changed the output"
    assert pcc >= PCC_VS_TORCH, f"PCC vs torch {pcc}"
    assert n_diff == 0, f"{n_diff} elements differ from the streaming kernel"


@pytest.mark.parametrize("rows, width, dt, ck, block_sq", CASES, ids=CASE_IDS)
def test_rms_norm_wide_rows_plan(device, rows, width, dt, ck, block_sq):
    """The outputs cannot tell the block-squared plan from the streaming one (same bits), so check the plan itself:
    on Blackhole the eligible calls keep full rows in L1, the too-wide one streams; a zero residual always streams."""
    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("the cases are sized to Blackhole L1")
    x, w = _inputs(rows, width, seed=rows + width)
    tx = ttnn.from_torch(x, dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=device)
    tw = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    zero = ttnn.from_torch(torch.zeros_like(x), dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=device)
    compute = _compute_config(device, ck)
    assert holds_full_rows(tx, tw, compute) == block_sq, f"block-squared plan expected: {block_sq}"
    assert not holds_full_rows(tx, tw, compute, residual_input_tensor=zero), "the residual call did not stream"
