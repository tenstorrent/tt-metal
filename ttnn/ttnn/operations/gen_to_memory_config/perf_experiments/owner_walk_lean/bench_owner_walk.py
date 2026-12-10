"""owner_walk_lean bench: one production case of gen_to_memory_config, several owner-walk variants, one process.

Each variant (and optionally stock ttnn.to_memory_config) is dispatched BENCH_LAUNCHES times on the same input; the
suite's own run_scenario checks launch 1 bit-exactly against the reference, and every later launch is checked
bit-exactly against launch 1. Variants have distinct program hashes, so ops_csv.py summary --skip-first 1 gives one
median per variant (launches 2..N). The hash -> variant map is printed as BENCH_VARIANT lines.

Env:
    BENCH_CASE      one case id: q<idx> (Qwen), p<idx> (Panoptic), f<idx> (FLUX)
    BENCH_VARIANTS  comma list, in run order, of: baseline, lean, lean_inc, coalesce, lean_coalesce, stock
    BENCH_LAUNCHES  dispatches per variant (default 12)

Run (from the tt-metal root):
    BENCH_CASE=q2121 BENCH_VARIANTS=baseline,lean_inc scripts/run_safe_pytest.sh --profile --no-py-zones \
        ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/owner_walk_lean/bench_owner_walk.py
"""

from __future__ import annotations

import importlib
import os
import random
import sys
import zlib
from pathlib import Path

import pytest

# ttnn/ttnn forbids a module-level torch import statement (scripts/validate_no_global_torch_imports.py).
torch = importlib.import_module("torch")
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6x  # noqa: E402
from g6x import op as g6x_op  # noqa: E402

SPEC = importlib.import_module("eval.golden_tests.gen_to_memory_config.feature_spec")
HELPERS = importlib.import_module("eval.golden_tests.gen_to_memory_config.helpers")

PREFIX = {"q": "Qwen", "p": "Panoptic", "f": "FLUX"}
CASE = os.environ.get("BENCH_CASE", "q2158")
VARIANTS = [v.strip() for v in os.environ.get("BENCH_VARIANTS", "baseline,lean_inc").split(",") if v.strip()]
LAUNCHES = int(os.environ.get("BENCH_LAUNCHES", "12"))


# Synthetic correctness cells (not production): multi-row owned shards, ragged in both dims, both remote kinds.
# [1,1,200,320] = 7 x 10 tiles; BS shard [64,96] = 2 x 3 tiles -> 4 x 4 shards, last row 1 tile high, last col 1 wide.
_SYN_BS = {
    "buffer": "l1",
    "scheme": "block_sharded",
    "grid": [[0, 0, 3, 3]],
    "shard_shape": [64, 96],
    "orientation": "row_major",
}
SYNTHETIC = {
    # pull, DRAM interleaved remote, 2D ragged multi-row target shards
    "syn1": {
        "shape": [1, 1, 200, 320],
        "dtype": ttnn.bfloat16,
        "layout": ttnn.TILE_LAYOUT,
        "in_memory": {"buffer": "dram", "scheme": "interleaved"},
        "out_memory": _SYN_BS,
    },
    # pull, L1 height-sharded remote (7 owners < 16): runs cross remote shard rows
    "syn2": {
        "shape": [1, 1, 200, 320],
        "dtype": ttnn.bfloat16,
        "layout": ttnn.TILE_LAYOUT,
        "in_memory": {
            "buffer": "l1",
            "scheme": "height_sharded",
            "grid": [[0, 5, 6, 5]],
            "shard_shape": [32, 320],
            "orientation": "row_major",
        },
        "out_memory": _SYN_BS,
    },
    # push (16 owners > 4), L1 height-sharded remote target, 2D ragged multi-row source shards, bf8b pages
    "syn3": {
        "shape": [1, 1, 200, 320],
        "dtype": ttnn.bfloat8_b,
        "layout": ttnn.TILE_LAYOUT,
        "in_memory": _SYN_BS,
        "out_memory": {
            "buffer": "l1",
            "scheme": "height_sharded",
            "grid": [[0, 6, 3, 6]],
            "shard_shape": [64, 320],
            "orientation": "row_major",
        },
    },
}


def _scenario(case_id):
    if case_id in SYNTHETIC:
        return SYNTHETIC[case_id]
    return SPEC.CASES[(PREFIX[case_id[0]], int(case_id[1:]))][0]


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(3000)]


@pytest.mark.parametrize("variant", VARIANTS)
def test_owner_walk(variant, device):
    seed = zlib.crc32(CASE.encode()) & 0x7FFFFFFF
    torch.manual_seed(seed)
    random.seed(seed)
    scenario = _scenario(CASE)

    if variant == "stock":
        real_op = ttnn.to_memory_config
    else:
        assert variant.removesuffix("_m2") in g6x.op.descriptor_module.G6X_WALK, variant

        def real_op(t, cfg):
            return g6x.gen_to_memory_config(t, cfg, variant)

    def repeated(tt_input, out_config):
        first = real_op(tt_input, out_config)
        ttnn.synchronize_device(device)
        reference = ttnn.to_torch(first)
        for number in range(2, LAUNCHES + 1):
            result = real_op(tt_input, out_config)
            ttnn.synchronize_device(device)
            again = ttnn.to_torch(result)
            assert torch.equal(again, reference), f"{variant}: launch {number} differs from launch 1"
            if (
                result.buffer_address() != first.buffer_address()
                and result.buffer_address() != tt_input.buffer_address()
            ):
                ttnn.deallocate(result)
        if variant != "stock":
            in_cfg = tt_input.memory_config()
            key = g6x_op._cache_key(tt_input, out_config, variant)
            plan = g6x_op._plan_cache[key]
            print(
                f"\nBENCH_VARIANT case={CASE} variant={variant} hash={g6x_op._program_hash(key)} "
                f"regime={plan['regime']} kernel_cores={plan['kernel_cores']} in={in_cfg.memory_layout} "
                f"out={out_config.memory_layout}",
                flush=True,
            )
        else:
            print(f"\nBENCH_VARIANT case={CASE} variant=stock", flush=True)
        return first

    if variant.endswith("_walkonly"):
        # Ablation: transfers stubbed, the output is not checked (and not meaningful).
        in_config = HELPERS.build_memory_config(scenario["in_memory"])
        out_config = HELPERS.build_memory_config(scenario["out_memory"])
        torch_input = HELPERS.make_torch_input(scenario["shape"], scenario["dtype"])
        tt_input = HELPERS.create_ttnn_input_tensor(
            torch_input, device, dtype=scenario["dtype"], layout=scenario["layout"], memory_config=in_config
        )
        first = real_op(tt_input, out_config)
        ttnn.synchronize_device(device)
        for _ in range(2, LAUNCHES + 1):
            result = real_op(tt_input, out_config)
            ttnn.synchronize_device(device)
            ttnn.deallocate(result)
        key = g6x_op._cache_key(tt_input, out_config, variant)
        print(f"\nBENCH_VARIANT case={CASE} variant={variant} hash={g6x_op._program_hash(key)}", flush=True)
        print(f"BENCH_ABLATION case={CASE} variant={variant} launches={LAUNCHES} output not checked", flush=True)
        return
    HELPERS.run_scenario(scenario, device, dtype=scenario["dtype"], layout=scenario["layout"], op=repeated)
    print(f"BENCH_OK case={CASE} variant={variant} launches={LAUNCHES} all bit-exact", flush=True)
