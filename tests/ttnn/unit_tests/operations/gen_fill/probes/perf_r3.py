# Refinement 3 perf probe: gen_fill vs ttnn.fill on the new paths (run with --profile).
import pytest, torch, ttnn
from ttnn.operations.gen_fill import gen_fill


def _hs(cores_x, cores_y, sh, w):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores_x - 1, cores_y - 1))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [sh, w], ttnn.ShardOrientation.ROW_MAJOR),
    )


CASES = {
    "hs64_4096x1024": ((1, 1, 4096, 1024), _hs(8, 8, 64, 1024), None),
    "hs4_64x256_t16": ((1, 1, 64, 256), _hs(4, 1, 16, 256), (16, 32)),
    "dram_t16_1024x1024": ((1, 1, 1024, 1024), ttnn.DRAM_MEMORY_CONFIG, (16, 32)),
    "l1_t8_256x256": ((1, 1, 256, 256), ttnn.L1_MEMORY_CONFIG, (8, 32)),
}


@pytest.mark.parametrize("which", ["gen", "stock"])
@pytest.mark.parametrize("case", list(CASES))
def test_perf(device, case, which):
    shape, mc, tile = CASES[case]
    kw = {} if tile is None else {"tile": ttnn.Tile(tile)}
    x = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc, **kw
    )
    fn = gen_fill if which == "gen" else ttnn.fill
    fn(x, 3.0, output_tensor=x)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(x), torch.full(shape, 3.0, dtype=torch.bfloat16))
