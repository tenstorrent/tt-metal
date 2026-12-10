# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of how scaled_dot_product_attention splits its work over clusters, NEOs and threads.

- the thread plan read off the program, and a call where every NEO owns distinct rows, every row checked;
- the op in one device session after a program of tt-metal's own and before one (`to_layout` to row-major);
- deal-pinned calls on a small grid: causal pairs, an odd S_t, a padded chunk, a segment switch on one
  cluster, grouped heads across segments, one compute thread, a q_block_tiles > 1 with a short last block;
- the refusal of a call whose keys and values do not fit a cluster;
- which thread exponentiates (the math thread or TRISC3), and the TRISC3 kernel's prescale on any scale.
"""

import math
import struct

import pytest
import torch

import ttnn

from ttnn.operations.generated.scaled_dot_product_attention import scaled_dot_product_attention
from ttnn.operations.generated.scaled_dot_product_attention import (
    scaled_dot_product_attention_program_artifacts as artifacts,
)
from ttnn.operations.generated.scaled_dot_product_attention.scaled_dot_product_attention import (
    resolve_compute_kernel_config,
)


def _inputs(q_shape, kv_shape, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(q_shape).to(torch.bfloat16)
    k = torch.randn(kv_shape).to(torch.bfloat16)
    v = torch.randn(kv_shape).to(torch.bfloat16)
    return q, k, v


def _to_device(device, *tensors):
    return [ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in tensors]


def _reference(q, k, v, is_causal, scale):
    """softmax(scale * Q Kᵀ + mask) V in float64. Query head h uses key/value head h // (Hq // Hkv)."""
    q, k, v = q.double(), k.double(), v.double()
    tokens, head_dim = q.shape[2], q.shape[3]
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(head_dim) if scale is None else scale)
    if is_causal:  # token i attends tokens 0 to i
        scores = scores.masked_fill(torch.ones(tokens, tokens, dtype=torch.bool).triu(1), float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def _check(out, q, k, v, is_causal, scale):
    """Every output tile-row against the reference: a row a NEO did not compute cannot pass."""
    expected = _reference(q, k, v, is_causal, scale)
    got = out.double()
    B, H, S, D = expected.shape
    err = (got - expected).abs().reshape(B, H, S // 32, 32 * D).amax(dim=-1)
    bad = (err > 0.06).nonzero().tolist()
    assert not bad, f"tile-rows (b, h, qt) off the reference: {bad[:8]} (max err {err.max().item():.4f})"
    pcc = torch.corrcoef(torch.stack([got.flatten(), expected.flatten()]))[0, 1].item()
    assert pcc > 0.9999, pcc


def _run(device, q_shape, kv_shape, is_causal, scale=None):
    q, k, v = _inputs(q_shape, kv_shape)
    tq, tk, tv = _to_device(device, q, k, v)
    out = ttnn.to_torch(scaled_dot_product_attention(tq, tk, tv, is_causal=is_causal, scale=scale))
    _check(out, q, k, v, is_causal, scale)


def test_thread_plan_is_built(device):
    """The plan read off the program: four NEOs, one reader (queries), one keys reader, one values reader, one
    writer, one constants hart."""
    q, k, v = _inputs((1, 1, 64, 64), (1, 1, 64, 64))
    tq, tk, tv = _to_device(device, q, k, v)
    out = ttnn.allocate_tensor_on_device(tq.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        tq, tk, tv, out, is_causal=True, scale=0.125, compute_config=resolve_compute_kernel_config(None)
    )
    threads = {kernel.unique_id: kernel.num_threads for kernel in spec.kernels}
    assert threads == {"reader": 1, "k_reader": 1, "v_reader": 1, "compute": 4, "writer": 1, "constants": 1}, threads
    assert artifacts.THREAD_PLAN["compute"] == 4


@pytest.mark.parametrize("is_causal", [False, True])
def test_every_neo_owns_distinct_rows(device, is_causal):
    """512 tokens on the full grid: 16 tile-rows, a chunk of 4 rows per cluster, one distinct row per NEO."""
    _run(device, (1, 1, 512, 64), (1, 1, 512, 64), is_causal, 0.125)


def test_session_after_and_before_tt_metal_programs(device):
    """A tt-metal program before the op and one after it, in one device session."""
    q, k, v = _inputs((1, 2, 64, 128), (1, 1, 64, 128))
    tq, tk, tv = _to_device(device, q, k, v)
    before = ttnn.to_torch(ttnn.to_layout(tq, ttnn.ROW_MAJOR_LAYOUT))  # an untilize of tt-metal's, before
    assert torch.equal(before, q)
    out = scaled_dot_product_attention(tq, tk, tv, is_causal=True, scale=0.08838834764831845)
    after = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))  # and one after
    _check(after, q, k, v, True, 0.08838834764831845)
    out = scaled_dot_product_attention(tq, tk, tv, is_causal=False)  # and the op once more
    _check(ttnn.to_torch(out), q, k, v, False, None)


# (grid, q shape, kv shape, causal, what the deal does there)
PINNED = [
    ((1, 1), (1, 1, 256, 32), (1, 1, 256, 32), True, "pair_rows: one causal pair (2 rows) per NEO"),
    ((1, 1), (1, 1, 224, 32), (1, 1, 224, 32), True, "pair_rows, odd S_t: the middle pair (3, 3) computed twice"),
    (
        (1, 1),
        (1, 1, 160, 32),
        (1, 1, 160, 32),
        False,
        "a chunk of 5 units dealt strided: NEOs 1, 2 and 3 recompute unit 4",
    ),
    ((1, 1), (1, 2, 64, 32), (1, 2, 64, 32), False, "two segments on one cluster: a K/V reload"),
    ((1, 1), (1, 4, 96, 64), (1, 2, 96, 64), True, "grouped heads, two segments on one cluster, causal"),
    ((2, 1), (1, 1, 256, 64), (1, 1, 256, 64), True, "pair_rows on two clusters"),
    ((3, 1), (1, 2, 128, 64), (1, 1, 128, 64), False, "grouped heads, one segment split over clusters"),
]


@pytest.mark.parametrize("grid,q_shape,kv_shape,is_causal,what", PINNED, ids=[p[-1] for p in PINNED])
def test_pinned_deal(device, monkeypatch, grid, q_shape, kv_shape, is_causal, what):
    monkeypatch.setattr(artifacts, "GRID_OVERRIDE", grid)
    _run(device, q_shape, kv_shape, is_causal)


@pytest.mark.parametrize("compute_threads", [1, 2])
def test_fewer_compute_threads(device, monkeypatch, compute_threads):
    """The kernels at one and two compute threads (the raw matmul / reduce indexing scales by the ring stride)."""
    monkeypatch.setattr(artifacts, "THREAD_PLAN", {**artifacts.THREAD_PLAN, "compute": compute_threads})
    monkeypatch.setattr(artifacts, "GRID_OVERRIDE", (1, 1))
    _run(device, (1, 2, 128, 64), (1, 1, 128, 64), True, 0.125)


@pytest.mark.parametrize("is_causal", [False, True])
def test_q_block_tiles_knob(device, monkeypatch, is_causal):
    """q_block_tiles = 2 with 3 rows per NEO: a full block, then a short block padded to the nominal window."""
    monkeypatch.setattr(artifacts, "Q_BLOCK_TILES", 2)
    monkeypatch.setattr(artifacts, "GRID_OVERRIDE", (1, 1))
    _run(device, (1, 1, 384, 64), (1, 1, 384, 64), is_causal)


def test_resident_fits_refusal(device, expect_error):
    """A row of 64 score tiles at four NEOs needs a 1 MiB cb_scores: refused, naming the regime it would need."""
    q, k, v = _inputs((1, 1, 2048, 32), (1, 1, 2048, 32))
    tq, tk, tv = _to_device(device, q, k, v)
    with expect_error(NotImplementedError, "kv-chunked"):
        scaled_dot_product_attention(tq, tk, tv, is_causal=False)


def test_device_compute_config_and_program_config(device):
    """tt-metal's device compute config is taken as it is, and a program config of any value (a grid larger than
    the device's, a chunk size of 0) changes nothing."""
    q, k, v = _inputs((1, 2, 64, 128), (1, 1, 64, 128))
    tq, tk, tv = _to_device(device, q, k, v)
    device_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(64, 64),
        q_chunk_size=0,
        k_chunk_size=32,
        exp_approx_mode=True,
        max_cores_per_head_batch=16,
    )
    scale = 0.08838834764831845
    out = scaled_dot_product_attention(
        tq, tk, tv, is_causal=True, scale=scale, program_config=program_config, compute_kernel_config=device_config
    )
    _check(ttnn.to_torch(out), q, k, v, True, scale)
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM


# Which thread exponentiates (knob `exp_on_trisc3`): the TRISC3 kernel takes a call whose NEOs have two rows or
# more of a chunk (and q_block_tiles = 1, and its rings fit); a call with one row a NEO keeps the kernel whose math
# thread exponentiates in DEST. (grid, q shape, kv shape, causal, the knob, what the call is)
EXP_THREAD = [
    ((1, 1), (1, 1, 128, 64), (1, 1, 128, 64), False, 0, "one row a NEO: the math thread exponentiates"),
    ((1, 1), (1, 1, 256, 64), (1, 1, 256, 64), False, 1, "two rows a NEO: TRISC3"),
    ((1, 1), (1, 2, 256, 96), (1, 1, 256, 96), True, 1, "causal pairs, grouped heads, D_t 3: TRISC3"),
    ((2, 1), (1, 4, 512, 64), (1, 2, 512, 64), False, 1, "grouped heads on two clusters, scale not a power of two"),
]


@pytest.mark.parametrize("grid,q_shape,kv_shape,is_causal,t3,what", EXP_THREAD, ids=[p[-1] for p in EXP_THREAD])
def test_exp_thread_is_selected(device, monkeypatch, grid, q_shape, kv_shape, is_causal, t3, what):
    """The knob read off the plan and off the program (the compute kernel's source), then the call checked row by row."""
    monkeypatch.setattr(artifacts, "GRID_OVERRIDE", grid)
    q, k, v = _inputs(q_shape, kv_shape)
    tq, tk, tv = _to_device(device, q, k, v)
    _, _, _, knobs = artifacts.plan_call(tq, tk, is_causal, True)
    assert knobs["exp_on_trisc3"] == t3, knobs
    assert (knobs["t3_group"] > 0) == bool(t3), knobs
    out = ttnn.allocate_tensor_on_device(tq.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        tq, tk, tv, out, is_causal=is_causal, scale=0.1, compute_config=resolve_compute_kernel_config(None)
    )
    source = next(kernel.source for kernel in spec.kernels if kernel.unique_id == "compute")
    assert str(source).endswith("_compute_t3.cpp" if t3 else "_compute.cpp"), source
    result = ttnn.to_torch(scaled_dot_product_attention(tq, tk, tv, is_causal=is_causal, scale=0.1))
    _check(result, q, k, v, is_causal, 0.1)


def test_trisc3_session_after_and_before_tt_metal_programs(device, monkeypatch):
    """The TRISC3 kernel (two rows a NEO) after a program of tt-metal's own and before one, twice, in one session."""
    monkeypatch.setattr(artifacts, "GRID_OVERRIDE", (1, 1))
    q, k, v = _inputs((1, 1, 256, 64), (1, 1, 256, 64))
    tq, tk, tv = _to_device(device, q, k, v)
    assert torch.equal(ttnn.to_torch(ttnn.to_layout(tq, ttnn.ROW_MAJOR_LAYOUT)), q)
    for is_causal in (False, True):
        out = scaled_dot_product_attention(tq, tk, tv, is_causal=is_causal, scale=0.125)
        after = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
        _check(after, q, k, v, is_causal, 0.125)


@pytest.mark.parametrize("scale", [-0.08838834764831843, 0.05, 0.3, 1.7], ids=["neg_inv_sqrt128", "0.05", "0.3", "1.7"])
@pytest.mark.parametrize("is_causal", [False, True])
def test_trisc3_fpu_prescale_any_scale(device, monkeypatch, scale, is_causal):
    """The TRISC3 kernel's prescale on the FPU: q x scale as three exact bfloat16 parts of the float32 scale
    (scale_parts), on scales that are not 1 / sqrt(D) (any float is taken, negative included) and with the diagonal's
    mask added by an M x I product; one cluster, two causal pairs a NEO, so the call takes the TRISC3 kernel. Checked
    row by row against the reference."""
    monkeypatch.setattr(artifacts, "GRID_OVERRIDE", (1, 1))
    q, k, v = _inputs((1, 2, 256, 128), (1, 1, 256, 128), seed=3)
    tq, tk, tv = _to_device(device, q, k, v)
    _, _, _, knobs = artifacts.plan_call(tq, tk, is_causal, True)
    assert knobs["exp_on_trisc3"] == 1, knobs
    parts = artifacts.scale_parts(scale)
    as_float = lambda bits: struct.unpack("<f", struct.pack("<I", bits))[0]
    assert sum(as_float(p) for p in parts) == struct.unpack("<f", struct.pack("<f", scale))[0], parts
    result = ttnn.to_torch(scaled_dot_product_attention(tq, tk, tv, is_causal=is_causal, scale=scale))
    _check(result, q, k, v, is_causal, scale)
