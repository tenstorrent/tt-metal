# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4 bench: the Qwen3.8 decode dram_sharded family (PERF FOCUS 2 = MLP down, 1 x 4352 x 5120) at its golden
config (bf16 x bfp4 -> bf16, LoFi, fp32 DEST; A L1 width-sharded over K, B DRAM width-sharded one column shard per bank,
output L1 width-sharded on the op's own spec), one dispatch per case, for
`scripts/run_safe_pytest.sh --profile --no-py-zones` (DEVICE KERNEL DURATION of the GenericOpDeviceOperation rows).

Knob overrides: G1_KNOBS="NAME=value,NAME=value" sets module globals of g1_linear_program_descriptor for the test's
duration (python literals, e.g. G1_KNOBS="DS_CORES_PER_BANK=5"). The plan is printed per case. Correctness: the golden
soft gate LOW_FIDELITY_TOLERANCES[(bf16, True)] (PCC >= 0.9995, relative RMS <= 0.02), skipped under ABLATE_DEFINES."""

from __future__ import annotations

import ast
import math
import os

import pytest
import torch
import ttnn

from ttnn.operations.g1_linear import g1_linear
from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

TILE = 32
BF16, BFP4 = ttnn.bfloat16, ttnn.bfloat4_b
_ML = ttnn.TensorMemoryLayout


def _knobs():
    out = {}
    for item in filter(None, os.environ.get("G1_KNOBS", "").split(",")):
        name, val = item.split("=", 1)
        try:
            out[name.strip()] = ast.literal_eval(val.strip())
        except (ValueError, SyntaxError):
            out[name.strip()] = val.strip()
    return out


@pytest.fixture
def knobs(monkeypatch):
    for name, val in _knobs().items():
        assert hasattr(pd, name), name
        monkeypatch.setattr(pd, name, val)


def _check(got, ref):
    got, ref = got.flatten().double(), ref.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    return pcc, rms


def _decode_inputs(device, m, k, n, cores, granule):
    grid = device.compute_with_storage_grid_size()
    if isinstance(cores, tuple):
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores[0] - 1, cores[1] - 1))})
        ncores = cores[0] * cores[1]
    else:
        crs = ttnn.num_cores_to_corerangeset(cores, grid, True)
        ncores = cores
    a_mc = ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, [TILE * -(-m // TILE), k // ncores], ttnn.ShardOrientation.ROW_MAJOR),
    )
    banks = device.dram_grid_size().x
    width = -(-n // (granule * banks)) * granule
    bgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    b_mc = ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(bgrid, [k, width], ttnn.ShardOrientation.ROW_MAJOR)
    )
    torch.manual_seed(0)
    A = torch.randn(1, 1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.to_memory_config(ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device), a_mc)
    b = ttnn.to_memory_config(ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device), b_mc)
    return A, a, b


@pytest.mark.parametrize(
    "m,k,n,cores,granule",
    [
        pytest.param(1, 4352, 5120, 8, 32, id="down"),  # PERF FOCUS 2
        pytest.param(32, 4352, 5120, 8, 32, id="down_b32"),
        pytest.param(1, 5120, 4608, 10, 32, id="in_proj"),
        pytest.param(1, 5120, 3584, 10, 32, id="qkvg"),
        pytest.param(1, 1536, 5120, 8, 32, id="out_proj"),
        pytest.param(16, 1536, 5120, 8, 32, id="out_proj_b16"),
        pytest.param(1, 5120, 9216, (10, 4), 32, id="gate_up"),
        pytest.param(32, 5120, 9216, (10, 4), 32, id="gate_up_b32"),
        pytest.param(1, 5120, 16384, 8, 64, id="lm_head"),
        pytest.param(1, 5120, 12928, 8, 64, id="lm_last"),
    ],
)
def test_decode(device, knobs, m, k, n, cores, granule):
    A, a, b = _decode_inputs(device, m, k, n, cores, granule)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out = g1_linear(a, b, dtype=BF16, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, compute_kernel_config=cfg)
    out_probe = out
    geom, topo, blk = pd.plan_dram_sharded(a, b, out_probe, True, math_fidelity=ttnn.MathFidelity.LoFi)
    print(
        f"\nPLAN {m}x{k}x{n}: C={topo.cores_per_bank} cw={topo.core_n_tiles} sw={topo.bank_n_tiles} "
        f"workers={len(topo.workers)} shards={topo.num_shards} kw={topo.shard_k_tiles}\n  {blk}"
    )
    ref = A.float() @ ttnn.to_torch(b).float()
    pcc, rms = _check(ttnn.to_torch(out).float()[..., :n], ref)
    print(f"ACC {m}x{k}x{n}: pcc={pcc:.6f} rel_rms={rms:.5f}")
    if not pd.ABLATE_DEFINES:
        assert pcc >= 0.9995 and rms <= 0.02


@pytest.mark.parametrize(
    "m,k,n,cores,granule,tail",
    [
        pytest.param(1, 4352, 5120, 8, 32, 2, id="down_tail_bound"),  # PERF FOCUS 2: last K-block 17 x 5 at 1 x 1
        pytest.param(1, 5120, 16384, 8, 64, 2, id="lm_head_tail_bound"),
        pytest.param(1, 1536, 5120, 8, 32, 1, id="out_proj_round_bound"),  # 6 x 4: the extra A round would cost more
        pytest.param(1, 5120, 9216, (10, 4), 32, 1, id="gate_up_round_bound"),  # 4 x 12
    ],
)
def test_tail_plan(device, m, k, n, cores, granule, tail):
    """Refinement 4 pin: the compute-tail levers (raw walk, K tail split, A ring depth) on tail-bound R4 walks only."""
    _, a, b = _decode_inputs(device, m, k, n, cores, granule)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, n]), BF16, ttnn.TILE_LAYOUT, device, pd.dram_sharded_output_memory_config(a, b)
    )
    geom, topo, blk = pd.plan_dram_sharded(a, b, out, True, math_fidelity=ttnn.MathFidelity.LoFi)
    assert pd.ds_tail_bound(geom, blk) == (tail > 1)
    assert pd.ds_k_tail(geom, blk) == tail
    budget = pd.l1_cb_budget(device, [a, b, out])
    depth_act, _ = pd.ds_ring_depths(geom, topo, blk, budget)
    assert depth_act == (pd.DS_TAIL_DEPTH_ACT if tail > 1 else pd.DEPTH_ACT)
