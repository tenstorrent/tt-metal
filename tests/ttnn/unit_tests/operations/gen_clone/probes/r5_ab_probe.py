# Refinement 5 A/B probe (copy of new_paths_ab_probe.py): device kernel time of gen_clone's new paths against stock ttnn.clone on the
# same input. Run under the profiler; each case dispatches LAUNCHES gen_clone then LAUNCHES ttnn.clone,
# in CASES order (op codes GenericOp / CloneOperation), so the CSV rows group sequentially:
#   TT_METAL_HOME=$PWD TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones \
#       tests/ttnn/unit_tests/operations/gen_clone/probes/new_paths_ab_probe.py
import pytest
import torch
import ttnn

from ttnn.operations.gen_clone import gen_clone

LAUNCHES = 6
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


def _sharded(shape, strategy):
    return ttnn.create_sharded_memory_config(shape=shape, core_grid=ttnn.CoreGrid(y=8, x=8), strategy=strategy)


CASES = [
    # Refinement 5: bfloat4_b (test_moe_fused_swiglu weights) and the integer conversions.
    ("bf4_dram", [2, 7168, 256], ttnn.bfloat4_b, ttnn.TILE_LAYOUT, DRAM, {}),
    ("bf4_l1", [1, 3, 320, 384], ttnn.bfloat4_b, ttnn.TILE_LAYOUT, L1, {}),
    ("bf4_height_sharded", [1, 1, 2048, 2048], ttnn.bfloat4_b, ttnn.TILE_LAYOUT, "h", {}),
    ("bf16_to_bf4_dram", [1, 3, 320, 384], ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, {"dtype": ttnn.bfloat4_b}),
    ("bf4_to_bf16_dram", [1, 3, 320, 384], ttnn.bfloat4_b, ttnn.TILE_LAYOUT, DRAM, {"dtype": ttnn.bfloat16}),
    ("f32_to_i32_dram", [1, 3, 320, 384], ttnn.float32, ttnn.TILE_LAYOUT, DRAM, {"dtype": ttnn.int32}),
    ("bf16_to_u16_dram", [1, 3, 320, 384], ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, {"dtype": ttnn.uint16}),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_ab(device, case):
    _, shape, dtype, layout, in_mc, kwargs = case
    if in_mc == "h":
        in_mc = _sharded(shape, ttnn.ShardStrategy.HEIGHT)
    elif in_mc == "b":
        in_mc = _sharded(shape, ttnn.ShardStrategy.BLOCK)
    kwargs = dict(kwargs)
    if kwargs.get("sub_core_grids") == "grid":
        kwargs["sub_core_grids"] = ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(2, 3)),
                ttnn.CoreRange(ttnn.CoreCoord(4, 0), ttnn.CoreCoord(4, 1)),
            ]
        )
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=layout, device=device, memory_config=in_mc)
    for op in (gen_clone, ttnn.clone):
        for _ in range(LAUNCHES):
            out = op(x, **kwargs)
            ttnn.synchronize_device(device)
            ttnn.deallocate(out)
    print("CASE_DONE", case[0])
