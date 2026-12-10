# Refinement 8: conversion-path knob sweep (GENERAL_CONVERT_BLOCK_PAGES / _CB_BLOCKS / _WRITE_PAGES) per
# placement, stock first then each variant, 4 launches each, [1024, 1024]. Run under --profile.
import importlib

import pytest
import ttnn

op_module = importlib.import_module("ttnn.operations.gen_to_memory_config.gen_to_memory_config")
dm = importlib.import_module("ttnn.operations.gen_to_memory_config.gen_to_memory_config_program_descriptor")

VARIANTS = [  # (reader block pages from DRAM, CB blocks, writer pages per flush or None = the reader's block)
    (8, 4, None),
    (8, 2, None),
    (8, 8, None),
    (8, 4, 1),
    (8, 3, None),
]
PLACEMENTS = {
    "dram_to_l1": (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    "l1_to_dram": (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    "dram_to_hs": (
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
    ),
}
PAIRS = [
    (ttnn.bfloat16, ttnn.bfloat8_b),
    (ttnn.bfloat16, ttnn.float32),
    (ttnn.uint8, ttnn.bfloat16),
    (ttnn.bfloat4_b, ttnn.float32),
    (ttnn.float32, ttnn.bfloat8_b),
    (ttnn.int32, ttnn.uint32),
]


@pytest.mark.parametrize("placement", list(PLACEMENTS))
@pytest.mark.parametrize("src,dst", PAIRS, ids=lambda d: str(d).split(".")[-1])
def test_convert_knobs(device, src, dst, placement):
    import torch  # local: no global torch import under ttnn/

    in_cfg, out_cfg = PLACEMENTS[placement]
    if src in (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b):
        x = torch.randn([1024, 1024])
    else:
        x = torch.randint(0, 200, [1024, 1024], dtype=torch.uint8 if src == ttnn.uint8 else torch.int32)
    t = ttnn.from_torch(x, dtype=src, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_cfg)
    for _ in range(4):
        ttnn.to_memory_config(t, out_cfg, dtype=dst).deallocate()
    saved = (dm.GENERAL_CONVERT_BLOCK_PAGES, dm.GENERAL_CONVERT_CB_BLOCKS, dm.GENERAL_CONVERT_WRITE_PAGES)
    try:
        for variant in VARIANTS:
            dm.GENERAL_CONVERT_BLOCK_PAGES, dm.GENERAL_CONVERT_CB_BLOCKS, dm.GENERAL_CONVERT_WRITE_PAGES = variant
            for _ in range(4):
                op_module.gen_to_memory_config(t, out_cfg, dtype=dst).deallocate()
            ttnn.ReadDeviceProfiler(device)
    finally:
        dm.GENERAL_CONVERT_BLOCK_PAGES, dm.GENERAL_CONVERT_CB_BLOCKS, dm.GENERAL_CONVERT_WRITE_PAGES = saved
