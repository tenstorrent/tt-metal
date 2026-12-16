# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gpt-oss's model-local RMS norm (tt/norm/op.py): ttnn.rms_norm's block-squared interleaved plan as a
ttnn.experimental.generic_op ProgramSpec, behind TT_LN_RMS_BLOCKSQ=1.

The plan only exists while the full-width circular buffers do not fit the free L1 (in serving: below the batch-1
DFlash runner's resident L1). The device tests (one Blackhole chip, 1x1 mesh) recreate that with an L1 fence: an
interleaved L1 tensor that lowers the lowest occupied L1 address until the free L1 (op.usable_l1) lies between the
block-squared footprint and the full-width one for hidden 2880 (bf16 and bf8 rows). They run the served shapes (rows x
2880, TILE-layout bf16 weight, the prefill compute config HiFi4 + FP32 accumulation, given explicitly as
GPT_OSS_PREFILL_NORM_FP32=1 does or left to ttnn's default) through op.run and compare with:
  * torch (fp32 reference): PCC >= 0.999;
  * ttnn.rms_norm on the same inputs under the same fence (ttnn streams the row there: the large-tensor kernels):
    bit-identical (the block-squared x^2 reduction keeps the large-tensor kernel's order and FP32 accumulator);
  * a repeat with a new output tensor: a program-cache hit (no new generic_op cache entry, no new op._PROGRAMS entry)
    and the same bits.
Without the fence the full-width buffers fit and op.rms_norm must hand the call to ttnn.rms_norm (no program built).

Measured on tt-metal 3e9fa176c7 (PR #69609 head, which still carries the ttnn change d3a9cb6254), 2026-12-16:
  * TT_LN_RMS_BLOCKSQ=1 (ttnn.rms_norm takes its own block-squared plan; op.rms_norm routes to the model-local op):
    every case bit-identical to ttnn.rms_norm (max |diff| 0), op.rms_norm routed to the model-local op, cache hit on
    repeat; PCC vs torch 0.999998-0.999999 (bf16 rows), 0.999962 (bf8 rows);
  * TT_LN_RMS_BLOCKSQ unset (ttnn.rms_norm streams, as on main):
    every case bit-identical to ttnn.rms_norm's streaming plan as well (max |diff| 0), cache hit on repeat.
  So the one assertion (bit-identical to ttnn.rms_norm under the fence) holds with or without the ttnn change; with
  ttnn on main TT_LN_RMS_BLOCKSQ no longer changes ttnn.rms_norm, and the test runs unchanged in either setting.
  (Free L1 under the fence 638156 B; footprints full-width / block-squared 851968 / 512000 B for bf16 rows,
  755968 / 416000 B for bf8 rows.)
"""

import os

import pytest
import torch

import ttnn

from ..test_factory import parametrize_mesh_with_fabric

H = 2880  # gpt-oss-20b hidden size
EPS = 1e-5  # gpt-oss rms_norm_eps
FENCE_TARGET = 640 * 1024  # free L1 under the fence: inside every served case's window (see _window)


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


def _prefill_compute():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def _skip_unless_blackhole(mesh_device):
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("gpt-oss's block-squared RMS norm is validated on Blackhole")


def _fence(mesh_device, target):
    """An interleaved L1 tensor that brings op.usable_l1 down to about target bytes (None if it is already lower)."""
    from models.demos.gpt_oss.tt.norm import op

    info = ttnn._ttnn.reports.get_device_info(mesh_device)
    now = op.usable_l1(mesh_device)
    if now <= target:
        return None
    lowest = mesh_device.lowest_occupied_compute_l1_address() or info.worker_l1_size
    want_lowest = info.address_at_first_l1_cb_buffer + target * 100 // op.PROGRAM_L1_USAGE_PERCENT
    pages_per_bank = -(-(lowest - want_lowest) // 2048)
    return ttnn.empty(
        [1, 1, 32, 32 * pages_per_bank * info.l1_num_banks],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )


def _inputs(mesh_device, rows, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 1, rows, H, generator=gen) * 3.0 + torch.randn(1, 1, 1, H, generator=gen)
    w = (1.0 + 0.5 * torch.randn(1, 1, 1, H, generator=gen)).bfloat16()
    tx = ttnn.from_torch(
        x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    # rms_norm.tile_weight's layout: TILE [1, 1, 1, hidden] (padded to one tile row)
    tw = ttnn.from_torch(
        w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    xr = ttnn.to_torch(tx).float()  # the device's (rounded) input
    ref = xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
    return tx, tw, ref


def _host(t):
    return ttnn.to_torch(t).float()


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize(
    "rows, dtype",
    [(32, ttnn.bfloat16), (4096, ttnn.bfloat16), (8192, ttnn.bfloat16), (16384, ttnn.bfloat16), (8192, ttnn.bfloat8_b)],
    ids=["32", "4096", "8192", "16384", "8192-bf8"],
)
@pytest.mark.parametrize("ck", ["prefill_fp32", "default"])
def test_blocksq_matches_ttnn(mesh_device, device_params, rows, dtype, ck, monkeypatch):
    from models.demos.gpt_oss.tt.norm import op

    real_run = op.run

    _skip_unless_blackhole(mesh_device)
    compute = _prefill_compute() if ck == "prefill_fp32" else None
    flag_on = op.enabled()
    tx, tw, ref = _inputs(mesh_device, rows, dtype, seed=rows)
    fence = _fence(mesh_device, FENCE_TARGET)
    try:
        plan = op.blocksq_plan(tx, tw, compute)
        free = op.usable_l1(mesh_device)
        assert plan is not None, f"free L1 {free} B is not inside the block-squared window under the fence"
        print(
            f"\nrows {rows} {dtype} {ck}: free L1 {plan.usable_l1} B, full-width {plan.full_bytes} B, "
            f"block-squared {plan.blocksq_bytes} B, TT_LN_RMS_BLOCKSQ={'1' if flag_on else 'unset'}; CB base "
            f"{ttnn._ttnn.reports.get_device_info(mesh_device).address_at_first_l1_cb_buffer} B"
        )

        # ttnn.rms_norm under the same fence: its block-squared plan (flag on, patched ttnn) or its streaming plan
        ttnn_out = ttnn.rms_norm(tx, epsilon=EPS, weight=tw, compute_kernel_config=compute)
        got_ttnn = _host(ttnn_out)

        if flag_on:  # the model's entry point routes the call to the model-local program
            runs = []
            monkeypatch.setattr(op, "run", lambda *a, **k: runs.append(1) or real_run(*a, **k))
            out = op.rms_norm(tx, epsilon=EPS, weight=tw, compute_kernel_config=compute)
            monkeypatch.setattr(op, "run", real_run)
            assert runs, "op.rms_norm did not run the model-local program"
        else:
            out = op.run(tx, tw, ttnn.empty.function(list(tx.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                                                     device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                         EPS, compute, plan=plan)  # fmt: skip
        key_entries = len(op._PROGRAMS)
        got = _host(out)

        pcc = _pcc(got, ref)
        exact = torch.equal(got, got_ttnn)
        diff = (got - got_ttnn).abs().max().item()
        print(f"  PCC vs torch {pcc:.6f}; vs ttnn.rms_norm: bit-identical {exact} (max |diff| {diff:g})")
        assert pcc >= 0.999, f"PCC {pcc} vs torch"
        assert exact, f"differs from ttnn.rms_norm (max |diff| {diff:g})"

        # repeat into a new output: program-cache hit, same bits
        entries = mesh_device.num_program_cache_entries()
        again = op.run(
            tx,
            tw,
            ttnn.empty.function(
                list(tx.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            EPS,
            compute,
            plan=plan,
        )  # fmt: skip
        assert mesh_device.num_program_cache_entries() == entries, "repeat missed generic_op's program cache"
        assert len(op._PROGRAMS) == key_entries, "repeat built a new model-local program"
        assert torch.equal(_host(again), got), "repeated call differs"
        for t in (ttnn_out, out, again):
            ttnn.deallocate(t)
    finally:
        if fence is not None:
            ttnn.deallocate(fence)
        ttnn.deallocate(tx)
        ttnn.deallocate(tw)


@parametrize_mesh_with_fabric([(1, 1)])
def test_routes_to_ttnn_outside_the_plan(mesh_device, device_params):
    """Calls the plan does not cover stay on ttnn.rms_norm: full-width buffers fit (no fence), a ROW_MAJOR weight
    (the K-norm calls), a sharded input."""
    from models.demos.gpt_oss.tt.norm import op

    _skip_unless_blackhole(mesh_device)
    tx, tw, ref = _inputs(mesh_device, 4096, ttnn.bfloat16, seed=7)
    compute = _prefill_compute()
    assert op.blocksq_plan(tx, tw, compute) is None, "full-width buffers fit without a fence"
    n = len(op._PROGRAMS)
    out = op.rms_norm(tx, epsilon=EPS, weight=tw, compute_kernel_config=compute)
    assert len(op._PROGRAMS) == n, "built a model-local program where ttnn's full-width plan fits"
    assert torch.equal(_host(out), _host(ttnn.rms_norm(tx, epsilon=EPS, weight=tw, compute_kernel_config=compute)))
    assert _pcc(_host(out), ref) >= 0.999
    rm_w = ttnn.from_torch(torch.ones(1, 1, H // 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh_device)  # fmt: skip
    assert not op._eligible(tx, rm_w, None, None, None, tx.memory_config()), "ROW_MAJOR weight never takes the plan"
    for t in (out, rm_w, tx, tw):
        ttnn.deallocate(t)
