"""valid_face_rows bench: one case of gen_to_memory_config, several variants, one process.

Variants (each its own program hash, launched BENCH_LAUNCHES times on the same input):
    baseline       the op as it is (whole pages), the copy with VALID_FACE_ROWS = False
    vfr            only the face rows holding logical rows move (VALID_FACE_ROWS = True)
    base_walkonly / vfr_walkonly   ablation: transfers stubbed (G6_ABLATE_READ + G6_ABLATE_WRITE), output not checked
    stock          ttnn.to_memory_config
Launch 1 of each checked variant goes through the suite's run_scenario (exact on the logical values); every later
launch must equal launch 1. BENCH_PAD=1 also reports whether the target's padded tiles equal the source's.

Env: BENCH_CASE (q<idx> | p<idx> | syn ids below), BENCH_VARIANTS (comma list), BENCH_LAUNCHES (default 12).
Run from the tt-metal root:
    BENCH_CASE=q2163 BENCH_VARIANTS=baseline,vfr scripts/run_safe_pytest.sh --profile --no-py-zones \
        ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/valid_face_rows/bench_vfr.py
"""

from __future__ import annotations

import importlib
import os
import random
import sys
import zlib
from pathlib import Path

import pytest

torch = importlib.import_module("torch")
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6v_redirect  # noqa: E402,F401  (ttnn.operations.gen_to_memory_config -> g6v/)

OPMOD = sys.modules["ttnn.operations.gen_to_memory_config.gen_to_memory_config"]
DESC = sys.modules["ttnn.operations.gen_to_memory_config.gen_to_memory_config_program_descriptor"]
SPEC = importlib.import_module("eval.golden_tests.gen_to_memory_config.feature_spec")
HELPERS = importlib.import_module("eval.golden_tests.gen_to_memory_config.helpers")

PREFIX = {"q": "Qwen", "p": "Panoptic", "f": "FLUX"}
CASE = os.environ.get("BENCH_CASE", "q2163")
VARIANTS = [v.strip() for v in os.environ.get("BENCH_VARIANTS", "baseline,vfr").split(",") if v.strip()]
LAUNCHES = int(os.environ.get("BENCH_LAUNCHES", "12"))
PAD = os.environ.get("BENCH_PAD", "0") == "1"

_WS8 = {
    "buffer": "l1",
    "scheme": "width_sharded",
    "grid": [[0, 0, 7, 0]],
    "shard_shape": [32, 640],
    "orientation": "row_major",
}
_WS40 = {
    "buffer": "l1",
    "scheme": "width_sharded",
    "grid": [[0, 0, 9, 3]],
    "shard_shape": [32, 128],
    "orientation": "row_major",
}
_DI = {"buffer": "dram", "scheme": "interleaved"}
_LI = {"buffer": "l1", "scheme": "interleaved"}


def _syn(shape, dtype, src, dst):
    return {"shape": shape, "dtype": dtype, "layout": ttnn.TILE_LAYOUT, "in_memory": src, "out_memory": dst}


# Synthetic correctness cells: every regime the walks take, bfp formats, H crossing into the bottom faces.
SYNTHETIC = {}
for _tag, _dt in (("bf16", ttnn.bfloat16), ("bf8", ttnn.bfloat8_b), ("bf4", ttnn.bfloat4_b)):
    for _h in (1, 5, 16, 20, 31):
        SYNTHETIC[f"s_{_tag}_h{_h}_ws8_ws40"] = _syn([1, 1, _h, 5120], _dt, _WS8, _WS40)  # pull_shard, sharded remote
        SYNTHETIC[f"s_{_tag}_h{_h}_dram_ws40"] = _syn([1, 1, _h, 5120], _dt, _DI, _WS40)  # pull_shard, DRAM remote
        SYNTHETIC[f"s_{_tag}_h{_h}_ws8_dram"] = _syn([1, 1, _h, 5120], _dt, _WS8, _DI)  # push_shard -> DRAM
        SYNTHETIC[f"s_{_tag}_h{_h}_ws40_l1i"] = _syn([1, 1, _h, 5120], _dt, _WS40, _LI)  # push_shard -> L1 interleaved
        SYNTHETIC[f"s_{_tag}_h{_h}_dram_l1i"] = _syn([1, 3, _h, 5120], _dt, _DI, _LI)  # pull_bank
        SYNTHETIC[f"s_{_tag}_h{_h}_l1i_dram"] = _syn([1, 3, _h, 5120], _dt, _LI, _DI)  # push_bank


def _scenario(case_id):
    if case_id in SYNTHETIC:
        return SYNTHETIC[case_id]
    return SPEC.CASES[(PREFIX[case_id[0]], int(case_id[1:]))][0]


def _padded(t):
    """The tensor's padded tiles as a host torch tensor (pad rows included)."""
    return ttnn.from_device(t).to_torch_with_padded_shape()


def _set_variant(variant):
    base = variant.removesuffix("_walkonly")
    DESC.VALID_FACE_ROWS = base.startswith("vfr")
    DESC.VALID_SEGMENT_STATE = base in ("vfr_state", "vfr_span_state")
    DESC.VALID_SEGMENT_SPAN = base in ("vfr_span", "vfr_span_state")
    DESC.ABLATE_DEFINES = ("G6_ABLATE_READ", "G6_ABLATE_WRITE") if variant.endswith("_walkonly") else ()


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(3000)]


@pytest.mark.parametrize("variant", VARIANTS)
def test_vfr(variant, device):
    seed = zlib.crc32(CASE.encode()) & 0x7FFFFFFF
    torch.manual_seed(seed)
    random.seed(seed)
    scenario = _scenario(CASE)
    if variant == "stock":
        real_op = ttnn.to_memory_config
    else:
        _set_variant(variant)
        real_op = OPMOD.gen_to_memory_config

    def describe(tt_input, out_config):
        if variant == "stock":
            print(f"\nBENCH_VARIANT case={CASE} variant=stock", flush=True)
            return
        key = OPMOD._cache_key(tt_input, out_config)
        plan = OPMOD._plan_cache[key]
        print(
            f"\nBENCH_VARIANT case={CASE} variant={variant} hash={OPMOD._program_hash(key)} regime={plan['regime']} "
            f"movers={plan['movers_per_owner']} noc_plan={plan['noc_plan']} segs={plan['valid_segments']} "
            f"state={DESC.VALID_SEGMENT_STATE} cap={plan['run_cap_pages']}",
            flush=True,
        )

    if variant.endswith("_walkonly"):
        in_config = HELPERS.build_memory_config(scenario["in_memory"])
        out_config = HELPERS.build_memory_config(scenario["out_memory"])
        x = HELPERS.make_torch_input(scenario["shape"], scenario["dtype"])
        tt_input = HELPERS.create_ttnn_input_tensor(
            x, device, dtype=scenario["dtype"], layout=scenario["layout"], memory_config=in_config
        )
        for _ in range(LAUNCHES):
            result = real_op(tt_input, out_config)
            ttnn.synchronize_device(device)
            ttnn.deallocate(result)
        describe(tt_input, out_config)
        return

    def repeated(tt_input, out_config):
        dirty_address = None
        if PAD:
            # Leave non-zero bytes where the result will be allocated: a padded-shape tensor of 7s in the target
            # placement, freed just before launch 1, so stale pad rows show.
            padded_shape = list(scenario["shape"][:-2]) + [32 * -(-scenario["shape"][-2] // 32), scenario["shape"][-1]]
            dirty = ttnn.from_torch(
                torch.full(padded_shape, 7.0),
                dtype=scenario["dtype"],
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=out_config,
            )
            dirty_address = dirty.buffer_address()
            ttnn.deallocate(dirty)
        first = real_op(tt_input, out_config)
        if PAD:
            print(f"BENCH_PAD_ALLOC dirty={dirty_address} result={first.buffer_address()}", flush=True)
        ttnn.synchronize_device(device)
        reference = ttnn.to_torch(first)
        for number in range(2, LAUNCHES + 1):
            result = real_op(tt_input, out_config)
            ttnn.synchronize_device(device)
            assert torch.equal(ttnn.to_torch(result), reference), f"{variant}: launch {number} differs from launch 1"
            if result.buffer_address() != first.buffer_address():
                ttnn.deallocate(result)
        describe(tt_input, out_config)
        if PAD:
            src, dst = _padded(tt_input), _padded(first)
            h = scenario["shape"][-2]
            same_logical = torch.equal(src[..., :h, :], dst[..., :h, :])
            same_pad = torch.equal(src[..., h:, :], dst[..., h:, :])
            differ = int((src[..., h:, :] != dst[..., h:, :]).sum())
            print(
                f"BENCH_PAD case={CASE} variant={variant} padded={list(src.shape)} logical_rows_equal={same_logical} "
                f"pad_rows_equal={same_pad} pad_values_differing={differ} src_pad_nonzero={int((src[..., h:, :] != 0).sum())}",
                flush=True,
            )
        return first

    HELPERS.run_scenario(scenario, device, dtype=scenario["dtype"], layout=scenario["layout"], op=repeated)
    print(f"BENCH_OK case={CASE} variant={variant} launches={LAUNCHES} all bit-exact", flush=True)
