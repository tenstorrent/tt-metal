# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4 plan pins of the small (decode-size) L1 paths, each checked bit-exact over two launches.

- Push from L1 shards on >= PUSH_BANK_PLAN_MIN_ROWS core rows into L1 interleaved: a NoC per page (noc_plan, two
  movers); one-row owners keep one mover.
- Planned L1-shard -> L1-shard pulls cap runs at NOC_PLAN_FANOUT_RUN_PAGES on fan-out (more target owners than
  source owners) and keep whole runs on fan-in.
- Bank walks (pull_bank / push_bank) take their L1 bank id from the host (BANK_HINT).
"""

import pytest
import torch
import ttnn

import ttnn.operations.gen_to_memory_config.gen_to_memory_config_program_descriptor as descriptor_module
from eval.golden_tests.gen_to_memory_config.feature_spec import CASES
from eval.golden_tests.gen_to_memory_config.helpers import build_memory_config
from ttnn.operations.gen_to_memory_config import gen_to_memory_config, plan_of

# case: (noc_plan, movers_per_owner, run_cap_pages)
EXPECTED = {
    ("Qwen", 2162): (True, 2, 0),  # 36 owners on 4 rows -> L1 interleaved
    ("Qwen", 2063): (False, 1, 0),  # 10 owners on one row -> L1 interleaved
    ("Panoptic", 36): (True, 2, 0),  # bf8b, owners on 10 rows -> L1 interleaved
    ("Qwen", 2163): (True, 2, 1),  # 8 -> 40 cores: fan-out
    ("Qwen", 2073): (True, 2, 0),  # 40 -> 8 cores: fan-in
    ("Qwen", 2177): (False, 2, 0),  # pull_bank
}


@pytest.mark.parametrize("key", list(EXPECTED), ids=[f"{m}{n}" for m, n in EXPECTED])
def test_decode_plan_exact(device, key):
    scenario = CASES[key][0]
    torch.manual_seed(0)
    tt_input = ttnn.from_torch(
        torch.randn(scenario["shape"], dtype=torch.float32),
        dtype=scenario["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=build_memory_config(scenario["in_memory"]),
    )
    out_config = build_memory_config(scenario["out_memory"])
    plan = plan_of(tt_input, out_config)
    noc_plan, movers, run_cap = EXPECTED[key]
    assert (plan["noc_plan"], plan["movers_per_owner"], plan["run_cap_pages"]) == (noc_plan, movers, run_cap)
    if plan["regime"] in ("pull_bank", "push_bank"):
        # Every grid core carries the allocator's bank id of its own L1 bank.
        core_args = descriptor_module.build_plan(tt_input, out_config)["core_args"][0]
        hints = sorted(args[0] for args in core_args.values())
        assert hints == list(range(len(hints)))
        assert descriptor_module.BANK_HINT

    expected = ttnn.to_torch(tt_input)
    for _ in range(2):
        output = gen_to_memory_config(tt_input, out_config)
        assert output.memory_config() == out_config
        assert torch.equal(ttnn.to_torch(output), expected)
