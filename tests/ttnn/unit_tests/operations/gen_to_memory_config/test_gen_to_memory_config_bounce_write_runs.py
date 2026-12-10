# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bounce knobs of the DRAM -> DRAM path: write runs, assignment order, bank stagger, read staging, NoC swap.

`BOUNCE_WRITE_RUN_PAGES` coalesces pages contiguous in the target into one NoC write (1 = one write per
page, 0 = the whole run, N = runs capped at N). `BOUNCE_TARGET_ORDER` assigns movers contiguous ranges of a
sharded target's storage order instead of page-id ranges. `BOUNCE_BANK_STAGGER` rotates each mover's walk so
movers start on different target shards. `BOUNCE_READ_COALESCE` / `BOUNCE_STAGE_BELOW_PAGE_BYTES` /
`BOUNCE_STAGE_PAGES` read an interleaved source one run per bank into cb_bounce_stage and reorder it in L1;
`BOUNCE_NOC_SWAP` moves part of the grid's reads to NoC1 and writes to NoC0. `BOUNCE_CLAIM_PAGES` /
`BOUNCE_CLAIM_DEPTH` make a staged bounce claim BOUNCE_CLAIM_PAGES-page blocks from a shared counter (dynamic
split) instead of a static page range per core. A knob may change speed, never
values: every variant is checked bit-exact, including ragged edge shards of DRAM width-, height- and
block-sharded targets.
"""

import pytest
import torch
import ttnn

import ttnn.operations.gen_to_memory_config.gen_to_memory_config_program_descriptor as descriptor_module
from eval.golden_tests.gen_to_memory_config.feature_spec import CASES
from eval.golden_tests.gen_to_memory_config.helpers import build_memory_config
from ttnn.operations.gen_to_memory_config import gen_to_memory_config, plan_of

SCENARIOS = {
    # bf4b DRAM interleaved -> DRAM width sharded on 8 banks; last shard holds 40 of 52 tile columns.
    "qwen2184": CASES[("Qwen", 2184)][0],
    "qwen2178": CASES[("Qwen", 2178)][0],
    # A target with no run longer than a page.
    "bf16_interleaved": {
        "shape": [16, 128, 1536],
        "dtype": ttnn.bfloat16,
        "in_memory": {"buffer": "dram", "scheme": "interleaved"},
        "out_memory": {"buffer": "dram", "scheme": "interleaved"},
    },
    # 32 padded tile rows in shards of 5: the last of 7 shards holds 2 rows.
    "dram_height_ragged": {
        "shape": [1, 1, 1000, 512],
        "dtype": ttnn.bfloat16,
        "in_memory": {"buffer": "dram", "scheme": "interleaved"},
        "out_memory": {
            "buffer": "dram",
            "scheme": "height_sharded",
            "grid": [[0, 0, 7, 0]],
            "shard_shape": [160, 512],
            "orientation": "row_major",
        },
    },
    # 32 tile columns in shards of 7: the last of 5 shards holds 4 columns.
    "dram_block_ragged": {
        "shape": [2, 64, 1024],
        "dtype": ttnn.bfloat8_b,
        "in_memory": {"buffer": "dram", "scheme": "interleaved"},
        "out_memory": {
            "buffer": "dram",
            "scheme": "block_sharded",
            "grid": [[0, 0, 4, 0]],
            "shard_shape": [128, 224],
            "orientation": "row_major",
        },
    },
}

_DEFAULTS = {
    "BOUNCE_WRITE_RUN_PAGES": 0,
    "BOUNCE_TARGET_ORDER": False,
    "BOUNCE_BANK_STAGGER": False,
    "BOUNCE_READ_COALESCE": True,
    "BOUNCE_STAGE_BELOW_PAGE_BYTES": 1024,
    "BOUNCE_STAGE_PAGES": 0,
    "BOUNCE_NOC_SWAP": "none",
    "BOUNCE_CLAIM_PAGES": 16,
    "BOUNCE_CLAIM_DEPTH": 3,
}

# variant: knob overrides on top of _DEFAULTS
VARIANTS = {
    "per_page": {"BOUNCE_WRITE_RUN_PAGES": 1},
    "runs": {},
    "runs_capped": {"BOUNCE_WRITE_RUN_PAGES": 5},
    "stagger": {"BOUNCE_BANK_STAGGER": True},
    "target_order": {"BOUNCE_TARGET_ORDER": True},
    "per_page_reads": {"BOUNCE_READ_COALESCE": False},
    # Stage every page size, in chunks of 5 pages: ragged chunks and runs of one page per bank.
    "staged_all": {"BOUNCE_STAGE_BELOW_PAGE_BYTES": 1 << 20, "BOUNCE_STAGE_PAGES": 5},
    "noc_swap": {"BOUNCE_NOC_SWAP": "checker"},
    # Staged bounce on the static split (the dynamic split's default is 16-page claims).
    "static_split": {"BOUNCE_CLAIM_PAGES": 0},
    # Dynamic split with odd 5-page claims (units cut across banks and target runs; ragged last unit), depth 2.
    "claims_small": {"BOUNCE_CLAIM_PAGES": 5, "BOUNCE_CLAIM_DEPTH": 2},
}


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case", list(SCENARIOS))
def test_bounce_knobs_exact(device, monkeypatch, case, variant):
    knobs = {**_DEFAULTS, **VARIANTS[variant]}
    for name, value in knobs.items():
        monkeypatch.setattr(descriptor_module, name, value)
    scenario = SCENARIOS[case]
    dram_grid = device.dram_grid_size()
    for _, _, ex, ey in scenario["out_memory"].get("grid", []):
        if ex >= dram_grid.x or ey >= dram_grid.y:
            pytest.skip(f"shard grid end ({ex},{ey}) outside this device's DRAM grid")

    torch.manual_seed(1234)
    tt_input = ttnn.from_torch(
        torch.randn(scenario["shape"], dtype=torch.float32),
        dtype=scenario["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=build_memory_config(scenario["in_memory"]),
    )
    out_config = build_memory_config(scenario["out_memory"])

    plan = plan_of(tt_input, out_config)
    assert plan["regime"] == "bounce"
    assert plan["bounce_write_run_pages"] == knobs["BOUNCE_WRITE_RUN_PAGES"]
    sharded_target = out_config.is_sharded()
    assert plan["bounce_order"] == ("target_storage" if knobs["BOUNCE_TARGET_ORDER"] and sharded_target else "page")
    staged = knobs["BOUNCE_READ_COALESCE"] and plan["page_size"] < knobs["BOUNCE_STAGE_BELOW_PAGE_BYTES"]
    assert (plan["bounce_stage_pages"] > 0) == staged
    dynamic = knobs["BOUNCE_CLAIM_PAGES"] > 0 and staged and plan["bounce_order"] == "page"
    if dynamic:
        expected_depth = knobs["BOUNCE_CLAIM_DEPTH"] or descriptor_module.BOUNCE_STAGED_DEPTH
        assert plan["bounce_block_pages"] == knobs["BOUNCE_CLAIM_PAGES"]
        assert plan["bounce_units"] == -(-plan["num_pages"] // plan["bounce_block_pages"])
    else:
        expected_depth = descriptor_module.BOUNCE_STAGED_DEPTH if staged else descriptor_module.BOUNCE_DEPTH
        assert plan["bounce_units"] == 0
    assert plan["bounce_depth"] == expected_depth
    assert plan["cb_bounce_pages"] == expected_depth * plan["bounce_block_pages"]
    assert plan["bounce_noc_swap"] == knobs["BOUNCE_NOC_SWAP"]

    expected = ttnn.to_torch(tt_input)
    # Twice: the second launch reuses the cached program, so the claim counter must start over at 0.
    for _ in range(2):
        output = gen_to_memory_config(tt_input, out_config)
        assert output.memory_config() == out_config
        assert torch.equal(ttnn.to_torch(output), expected)
