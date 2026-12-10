# Refinement 8: every TILE dtype pair, [1024, 1024] DRAM interleaved -> L1 interleaved (plus an L1 -> DRAM and a
# height-sharded target per pair when GRID_PLACEMENTS=all), stock then ours, 3 launches each. Run under --profile.
import os

import pytest
import ttnn

from ttnn.operations.gen_to_memory_config import gen_to_memory_config

D = [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32, ttnn.uint32, ttnn.int32, ttnn.uint16, ttnn.uint8]
PAIRS = [(s, d) for s in D for d in D if s != d]
if os.environ.get("GRID_PAIRS"):  # e.g. "FLOAT32-BFLOAT8_B,INT32-UINT8"
    wanted = set(os.environ["GRID_PAIRS"].split(","))
    PAIRS = [(s, d) for s, d in PAIRS if f"{str(s).split('.')[-1]}-{str(d).split('.')[-1]}" in wanted]
REPS = int(os.environ.get("GRID_REPS", "3"))


def _input(device, dtype, shape, cfg):
    import torch  # local: no global torch import under ttnn/

    if dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32):
        x = torch.randn(shape)
    else:
        x = torch.randint(0, 200, shape, dtype=torch.uint8 if dtype == ttnn.uint8 else torch.int32)
    return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=cfg)


PLACEMENTS = {"dram_to_l1": (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)}
if os.environ.get("GRID_PLACEMENTS") == "l1_to_dram":
    PLACEMENTS = {}
if os.environ.get("GRID_PLACEMENTS") in ("all", "l1_to_dram"):
    PLACEMENTS["l1_to_dram"] = (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)
if os.environ.get("GRID_PLACEMENTS") == "all":
    PLACEMENTS["dram_to_dram_hs"] = (
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))]),
                (32, 1024),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        ),
    )


@pytest.mark.parametrize("placement", list(PLACEMENTS))
@pytest.mark.parametrize("src,dst", PAIRS, ids=lambda d: str(d).split(".")[-1])
def test_grid(device, src, dst, placement):
    in_cfg, out_cfg = PLACEMENTS[placement]
    t = _input(device, src, [1024, 1024], in_cfg)
    for _ in range(REPS):
        ttnn.to_memory_config(t, out_cfg, dtype=dst).deallocate()
    for _ in range(REPS):
        gen_to_memory_config(t, out_cfg, dtype=dst).deallocate()
    ttnn.ReadDeviceProfiler(device)
