# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for gen_empty_like (verifier).

gen_empty_like returns a tensor whose values are UNSPECIFIED (torch.empty_like), so
there is no numerical output to compare against a reference: a PCC of
uninitialized memory is noise. What *is* measurable is that the allocated buffer is
a faithful container for x's spec: data written into the result reads back
bit-exact (PCC 1, zero abs error, zero relative RMS, got/true ratio exactly 1),
and x is untouched. That is the "precision" of a creation op.

The test also prints the host-visible cost per call next to the stock incumbent
(ttnn.empty_like) and the bound (a bare ttnn.allocate_tensor_on_device from x's
spec) -- printed only, timing is not asserted (host jitter).

Shapes: the four contracted cases (BB-22: nothing beyond the contract).
"""

import time

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.gen_empty_like import gen_empty_like
from eval.sharding import auto_shard_config

DTYPE = ttnn.bfloat16
LAYOUT = ttnn.TILE_LAYOUT

CASES = [
    ((1, 1, 1, 5120), "DRAM/INTERLEAVED"),
    ((1, 8, 1, 1280), "DRAM/INTERLEAVED"),
    ((1, 1, 16, 5120), "DRAM/INTERLEAVED"),
    ((1, 1, 32, 20480), "L1/WIDTH_SHARDED"),
]
CASE_IDS = ["c1_dram", "c2_dram", "c3_dram", "c4_l1_width_sharded"]


def _memory_config(memory, shape, device):
    if memory == "DRAM/INTERLEAVED":
        return ttnn.DRAM_MEMORY_CONFIG
    return auto_shard_config(shape, ttnn.ShardStrategy.WIDTH, layout=LAYOUT, dtype=DTYPE, device=device)


def _median_ns(fn, n=500):
    samples = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        out = fn()
        samples.append(time.perf_counter_ns() - t0)
        ttnn.deallocate(out)
    samples.sort()
    return samples[n // 2]


@pytest.mark.parametrize("shape, memory", CASES, ids=CASE_IDS)
def test_gen_empty_like_precision_baseline(device, shape, memory):
    torch.manual_seed(0)
    torch_x = torch.randn(shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        torch_x, dtype=DTYPE, layout=LAYOUT, device=device, memory_config=_memory_config(memory, shape, device)
    )
    x_bits = ttnn.to_torch(x).contiguous().view(torch.int16).clone()

    y = gen_empty_like(x)
    assert y.buffer_address() != x.buffer_address()

    # Write-through fidelity of the new buffer.
    payload = torch.randn(shape, dtype=torch.bfloat16) * 4.0 + 1.0
    host = ttnn.from_torch(payload, dtype=DTYPE, layout=LAYOUT, memory_config=y.memory_config())
    ttnn.copy_host_to_device_tensor(host, y)
    got = ttnn.to_torch(y)

    passed, pcc = comp_pcc(payload, got, 0.99999)
    _, allclose_msg = comp_allclose(payload, got)
    err = got.float() - payload.float()
    max_abs = err.abs().max().item()
    mean_abs = err.abs().mean().item()
    rel_rms = (err.pow(2).mean().sqrt() / payload.float().std()).item()
    ref = payload.float()
    mask = ref != 0
    ratio = got.float()[mask] / ref[mask]
    r_med = ratio.median().item()
    r_p5, r_p95 = torch.quantile(ratio, torch.tensor([0.05, 0.95])).tolist()

    stock_ns = _median_ns(lambda: ttnn.empty_like(x))
    bound_ns = _median_ns(lambda: ttnn.allocate_tensor_on_device(x.spec, x.device()))
    op_ns = _median_ns(lambda: gen_empty_like(x))

    print(
        f"\n[baseline] {shape} {memory}: PCC={pcc} max_abs={max_abs} mean_abs={mean_abs} rel_rms={rel_rms} "
        f"ratio median={r_med} p5={r_p5} p95={r_p95} | {allclose_msg}\n"
        f"[host-ns]  op={op_ns} stock_empty_like={stock_ns} bound_alloc={bound_ns} "
        f"op/stock={op_ns / stock_ns:.2f} op/bound={op_ns / bound_ns:.2f}"
    )

    assert passed
    assert max_abs == 0.0 and rel_rms == 0.0
    assert r_p5 == r_med == r_p95 == 1.0
    assert torch.equal(ttnn.to_torch(x).contiguous().view(torch.int16), x_bits), "input_tensor changed"

    ttnn.deallocate(y)
    ttnn.deallocate(x)


def test_gen_empty_like_refusal_is_stable(device, expect_error):
    """validate() caches per-cell verdicts and the last spec. A call the native op refuses
    (BFLOAT8_B with ROW_MAJOR) must be refused on every call with the same exception type,
    even right after the same input was answered through the fast path."""
    x = ttnn.from_torch(
        torch.randn(1, 1, 1, 5120),
        dtype=ttnn.float32,
        layout=LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(3):
        y = gen_empty_like(x)
        assert y.dtype == ttnn.float32
        ttnn.deallocate(y)
        with expect_error(RuntimeError, ""):
            gen_empty_like(x, dtype=ttnn.bfloat8_b, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(x)
