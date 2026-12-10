"""bounce_write_path correctness: every write-path variant of the g6b copy, bit-exact against the input, on the
bounce scenarios of test_gen_to_memory_config_bounce_write_runs.py and the Qwen DRAM -> DRAM width-sharded cases.

The output's allocator slot is poisoned first (a tensor of 7.0 in the same placement, freed just before the call),
so a variant whose writes go astray cannot pass on stale data of an earlier variant.

Run (tt-metal root):
    scripts/run_safe_pytest.sh --run-all \
        ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/bounce_write_path/test_bw_exact.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

torch = importlib.import_module("torch")
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6b  # noqa: E402

SPEC = importlib.import_module("eval.golden_tests.gen_to_memory_config.feature_spec")
HELPERS = importlib.import_module("eval.golden_tests.gen_to_memory_config.helpers")

SCENARIOS = {
    "q2178": SPEC.CASES[("Qwen", 2178)][0],
    "q2180": SPEC.CASES[("Qwen", 2180)][0],
    "q2184": SPEC.CASES[("Qwen", 2184)][0],
    "q2183": SPEC.CASES[("Qwen", 2183)][0],
    "bf16_interleaved": {
        "shape": [16, 128, 1536],
        "dtype": ttnn.bfloat16,
        "in_memory": {"buffer": "dram", "scheme": "interleaved"},
        "out_memory": {"buffer": "dram", "scheme": "interleaved"},
    },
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

VARIANTS = [
    "base",
    "claims_small",
    "acc_other",
    "acc_other+claims_small",
    "acc_other+staged_all",
    "acc_other+static",
    "port_other",
    "port_other+claims_small",
    "rot+port_other",
]

pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(1200)]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("case", list(SCENARIOS))
def test_bw_exact(device, case, variant):
    scenario = SCENARIOS[case]
    g6b.set_variant(variant)
    torch.manual_seed(1234)
    tt_input = ttnn.from_torch(
        torch.randn(scenario["shape"], dtype=torch.float32),
        dtype=scenario["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=HELPERS.build_memory_config(scenario["in_memory"]),
    )
    expected = ttnn.to_torch(tt_input)
    out_config = HELPERS.build_memory_config(scenario["out_memory"])
    plan = g6b.plan_of(tt_input, out_config)
    assert plan["regime"] == "bounce"
    for launch in range(2):  # the second launch reuses the cached program (claim counter restarts at 0)
        poison = ttnn.from_torch(
            torch.full(scenario["shape"], 7.0),
            dtype=scenario["dtype"],
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=out_config,
        )
        poison_addr = poison.buffer_address()
        ttnn.deallocate(poison)
        out = g6b.gen_to_memory_config(tt_input, out_config)
        got = ttnn.to_torch(out)
        print(
            f"\nBW_EXACT case={case} variant={variant} launch={launch} units={plan['bounce_units']} "
            f"poisoned={out.buffer_address() == poison_addr}",
            flush=True,
        )
        assert torch.equal(got, expected), f"{case}/{variant} launch {launch}: output differs"
        if out.buffer_address() != tt_input.buffer_address():
            ttnn.deallocate(out)
