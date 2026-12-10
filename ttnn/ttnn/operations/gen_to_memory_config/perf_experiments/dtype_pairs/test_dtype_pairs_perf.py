# Refinement 8 A/B: ours vs ttnn.to_memory_config on int -> float conversions. Run under
# scripts/run_safe_pytest.sh --profile --no-py-zones; each case launches stock then ours, 4 times each, on one input.
import pytest
import ttnn

from ttnn.operations.gen_to_memory_config import gen_to_memory_config

L1 = ttnn.L1_MEMORY_CONFIG
HS = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))]),
        (128, 1024),
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
CASES = [
    ("sample_int32_32x64", [32, 64], ttnn.int32, ttnn.bfloat16, L1),
    ("uint32_1k_x_1k", [1024, 1024], ttnn.uint32, ttnn.bfloat16, L1),
    ("uint16_8k_x_1k_hs", [8192, 1024], ttnn.uint16, ttnn.bfloat16, HS),
    ("uint8_1k_x_1k", [1024, 1024], ttnn.uint8, ttnn.float32, L1),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_ab(device, case):
    import torch  # local: no global torch import under ttnn/

    _, shape, src, dst, cfg = case
    x = torch.randint(0, 200, shape, dtype=torch.int32 if src != ttnn.uint8 else torch.uint8)
    t = ttnn.from_torch(x, dtype=src, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for _ in range(4):
        a = ttnn.to_memory_config(t, cfg, dtype=dst)
        ttnn.synchronize_device(device)
        a.deallocate()
    ttnn.ReadDeviceProfiler(device)
    for _ in range(4):
        b = gen_to_memory_config(t, cfg, dtype=dst)
        ttnn.synchronize_device(device)
        b.deallocate()
    ttnn.ReadDeviceProfiler(device)
