# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""weighted_split bench: the real g6_permute op with its unit split swapped (weighted_split.install).
One case = one fresh-cache dispatch, bit-exact against torch. Run one case per profiled process:
  scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k <id>
"""

import importlib

import pytest
import ttnn

from ttnn.operations.g6_permute import g6_permute

op_module = importlib.import_module("ttnn.operations.g6_permute.g6_permute")
blocks_module = importlib.import_module("ttnn.operations.g6_permute.g6_permute_blocks_rm_gather")
ws = importlib.import_module("ttnn.operations.g6_permute.perf_experiments.weighted_split.weighted_split")

BLOCKS = (0, 1, 4, 2, 5, 3)
SHAPES = {
    "f74": ((1, 64, 128, 32, 2, 2), BLOCKS, ttnn.ROW_MAJOR_LAYOUT),
    "f73": ((1, 32, 64, 32, 2, 2), BLOCKS, ttnn.ROW_MAJOR_LAYOUT),
    # Domain probes of the same regime: a W*I not a multiple of 8 banks (no direct gather), larger units.
    "f74x2": ((1, 128, 128, 32, 2, 2), BLOCKS, ttnn.ROW_MAJOR_LAYOUT),
    "blk_w64": ((1, 32, 64, 64, 2, 2), BLOCKS, ttnn.ROW_MAJOR_LAYOUT),
    "blk_i4": ((1, 32, 64, 32, 4, 2), BLOCKS, ttnn.ROW_MAJOR_LAYOUT),
    "f74l1": ((1, 64, 128, 32, 2, 2), BLOCKS, ttnn.ROW_MAJOR_LAYOUT),
}
L1_SHAPES = {"f74l1"}
ALPHAS = {"a0": 0.0, "a025": 0.25, "a05": 0.5, "a075": 0.75, "a1": 1.0, "a05g19": 0.5}
# Attribution arms: the weighted split with the write groups pinned to the equal split's (F73: 19 units, 1 buffer).
EXTRA_KNOBS = {"a05g19": {"WRITE_GROUP_UNITS": 19, "WRITE_GROUP_DEPTH": 1}}


@pytest.mark.parametrize("alpha_id", list(ALPHAS))
@pytest.mark.parametrize("shape_id", list(SHAPES))
def test_ws(shape_id, alpha_id, device, monkeypatch):
    import torch

    shape, dims, layout = SHAPES[shape_id]
    alpha = ALPHAS[alpha_id]
    op_module._PROGRAM_CACHE.clear()
    ws.install(monkeypatch, blocks_module, device, alpha)
    for name, value in EXTRA_KNOBS.get(alpha_id, {}).items():
        monkeypatch.setattr(blocks_module, name, value)
    torch.manual_seed(5)
    torch_input = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    tt_in = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG if shape_id in L1_SHAPES else ttnn.DRAM_MEMORY_CONFIG,
    )
    plan = op_module.g6_permute_plan(tt_in, dims)
    out = g6_permute(tt_in, dims)
    actual = ttnn.to_torch(out)
    op_module._PROGRAM_CACHE.clear()
    counts = [n for _, _, n in getattr(plan, "assignment", [])]
    if counts:
        print(
            f"WS_PLAN {shape_id} {alpha_id} regime={plan.regime} cores={len(counts)} max={max(counts)} "
            f"min={min(counts)} block_h={plan.block_h} wg={plan.write_group_units}x{plan.write_group_depth}"
        )
        for c, s, n in plan.assignment:
            vc = device.worker_core_from_logical_core(c)
            print(f"WS_CORE {vc.x} {vc.y} {n}")
    expected = torch.permute(torch_input, dims).contiguous()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
