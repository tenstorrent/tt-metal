# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time bench: the PERF FOCUS loose cases (feature_spec._PERF_CASES), the generated op next to native
ttnn.group_norm on the same configs (not collected by default: leading underscore). Refinement 20 records the
Wormhole numbers with it; it runs on any arch.

    scripts/run_safe_pytest.sh --profile --no-py-zones \
        tests/ttnn/unit_tests/operations/groupnorm_sc_N_1_HW_C_b/_perf_focus_native_bench.py

Each case dispatches the generated op once, then native once (one op row each in the ops_perf_results CSV; the
generated op is the GenericOp row, native the GroupNorm row). Native runs with its model arguments: DRAM through
dram_group_norm_params_from_torch (input_mask + packed gamma / beta on its expected grid), sharded through
create_group_norm_input_mask / create_group_norm_weight_bias_rm with C across the grid's x (ROW_MAJOR shard
orientation) and core_grid = the shard grid; when that does not fit L1, the negative-mask variant, as the SDXL
model does for 16384 x 640 / 768 / 960. The row order (case, op, ran / failed + reason) is appended to
GN_BENCH_ORDER_FILE (default: generated/gn_perf_focus_order.txt). No correctness check (the golden suite owns it).
"""

import os

import pytest
import torch
import ttnn

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.feature_spec import _PERF_CASES
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

BF16, TILE, RM = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
ORDER_FILE = os.environ.get("GN_BENCH_ORDER_FILE", "generated/gn_perf_focus_order.txt")


def _log(name, op, status):
    os.makedirs(os.path.dirname(ORDER_FILE) or ".", exist_ok=True)
    with open(ORDER_FILE, "a") as f:
        f.write(f"{name}\t{op}\t{status}\n")


def _placement(inputs):
    return inputs[2] if len(inputs) > 2 else None


def _input(device, x, inputs, layout):
    p = _placement(inputs)
    if isinstance(p, tuple):
        mem = block_shard_memory_config(tuple(x.shape), p, layout=layout, dtype=BF16, device=device)
    else:
        mem = L1 if p == "L1" else DRAM
    return ttnn.from_torch(x, dtype=BF16, layout=layout, device=device, memory_config=mem), mem


def _to_dev(device, t, dtype, layout):
    t = ttnn.to_torch(t) if isinstance(t, ttnn.Tensor) else t
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=DRAM)


def _run_generated(device, x, gamma, beta, inputs, layout, in_place, eps):
    C = x.shape[-1]
    tx, mem = _input(device, x, inputs, layout)
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tb = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    out_mem = L1 if _placement(inputs) == "L1" else None
    out = groupnorm_sc_N_1_HW_C_b(tx, inputs[1], gamma=tg, beta=tb, eps=eps, in_place=in_place, memory_config=out_mem)
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    if not in_place:
        out.deallocate()
    tx.deallocate()


def _run_native(device, x, gamma, beta, inputs, layout, in_place, eps):
    N, _, HW, C = x.shape
    G = inputs[1]
    p = _placement(inputs)
    if isinstance(p, tuple):
        gx, gy = p
        tx, mem = _input(device, x, inputs, layout)
        tg = _to_dev(device, ttnn.create_group_norm_weight_bias_rm(gamma.float(), C, gx), BF16, RM)
        tb = _to_dev(device, ttnn.create_group_norm_weight_bias_rm(beta.float(), C, gx), BF16, RM)
        mask = _to_dev(device, ttnn.create_group_norm_input_mask(C, G, gx), ttnn.bfloat8_b, TILE)
        kw = dict(
            num_groups=G,
            input_mask=mask,
            weight=tg,
            bias=tb,
            epsilon=eps,
            memory_config=mem,
            core_grid=ttnn.CoreGrid(y=gy, x=gx),
            inplace=in_place,
            output_layout=layout,
        )
        try:
            out = ttnn.group_norm(tx, **kw)
            variant = "mask"
        except RuntimeError:
            neg = _to_dev(device, ttnn.create_group_norm_input_negative_mask(C, G, gx), ttnn.bfloat8_b, TILE)
            out = ttnn.group_norm(tx, negative_mask=neg, **kw)
            variant = "negative_mask"
    else:
        grid = ttnn.determine_expected_group_norm_dram_grid_size(
            device=device, num_channels=C, num_groups=G, input_nhw=N * HW, num_batches=N
        )
        [tg, tb], mask = ttnn.dram_group_norm_params_from_torch(
            [gamma, beta], C, G, device, core_grid=grid, return_mask=True
        )
        # Native takes TILE only on an interleaved input; from_torch zero-pads HW % 32 != 0 like
        # tilize_with_zero_padding does.
        mem = L1 if p == "L1" else DRAM
        tx = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=mem)
        out = ttnn.group_norm(
            tx, num_groups=G, epsilon=eps, input_mask=mask, weight=tg, bias=tb, memory_config=mem, inplace=False
        )
        variant = "dram_params"
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    if not in_place:
        out.deallocate()
    tx.deallocate()
    return variant


@pytest.mark.parametrize(
    "name, inputs, layout, in_place, eps", _PERF_CASES, ids=[c[0] for c in _PERF_CASES]
)
def test_perf_focus_vs_native(device, name, inputs, layout, in_place, eps):
    torch.manual_seed(0)
    shape = inputs[0]
    C = shape[-1]
    x = torch.randn(shape, dtype=torch.bfloat16)
    gamma, beta = torch.randn(C, dtype=torch.bfloat16), torch.randn(C, dtype=torch.bfloat16)
    try:
        _run_generated(device, x, gamma, beta, inputs, layout, in_place, eps)
        _log(name, "generated", "ran")
    except Exception as e:  # recorded, not raised: the bench measures what runs
        _log(name, "generated", f"failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
    try:
        variant = _run_native(device, x, gamma, beta, inputs, layout, in_place, eps)
        _log(name, "native", f"ran ({variant})")
    except Exception as e:
        msg = " | ".join(l for l in str(e).splitlines() if l.strip() and "---" not in l)
        _log(name, "native", f"failed: {type(e).__name__}: {msg[:300]}")
