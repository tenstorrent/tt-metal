# Refinement 8: general-path knob sweep on a conversion that ties / loses to stock (uint8 -> float32, 1024 tiles).
# Run under --profile; each variant launches 4 times after a stock baseline of 4.
import os

import pytest
import ttnn

import importlib

op_module = importlib.import_module("ttnn.operations.gen_to_memory_config.gen_to_memory_config")
dm = importlib.import_module("ttnn.operations.gen_to_memory_config.gen_to_memory_config_program_descriptor")

VARIANTS = [(8, 2, 64), (1, 4, 64), (2, 4, 64), (4, 4, 128), (8, 4, 256)]  # block pages, CB blocks, budget KiB
SRC = [(ttnn.uint8, ttnn.float32), (ttnn.bfloat16, ttnn.float32), (ttnn.uint32, ttnn.bfloat16)]
if os.environ.get("KNOB_SRC") == "l1_to_dram":
    SRC = [(ttnn.bfloat16, ttnn.bfloat8_b), (ttnn.bfloat16, ttnn.float32), (ttnn.uint16, ttnn.uint8)]
IN_CFG, OUT_CFG = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
if os.environ.get("KNOB_SRC") == "l1_to_dram":
    IN_CFG, OUT_CFG = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


@pytest.mark.parametrize("src,dst", SRC, ids=lambda d: str(d).split(".")[-1])
def test_knobs(device, src, dst):
    import torch  # local: no global torch import under ttnn/

    if src in (ttnn.bfloat16, ttnn.float32):
        x = torch.randn([1024, 1024])
    else:
        x = torch.randint(0, 200, [1024, 1024], dtype=torch.int32 if src != ttnn.uint8 else torch.uint8)
    t = ttnn.from_torch(x, dtype=src, layout=ttnn.TILE_LAYOUT, device=device, memory_config=IN_CFG)
    for _ in range(4):
        ttnn.to_memory_config(t, OUT_CFG, dtype=dst).deallocate()
    saved = (dm.GENERAL_BLOCK_PAGES, dm.GENERAL_CB_BLOCKS, dm.GENERAL_CB_BUDGET_BYTES)
    try:
        for bp, blocks, kib in VARIANTS:
            dm.GENERAL_BLOCK_PAGES, dm.GENERAL_CB_BLOCKS, dm.GENERAL_CB_BUDGET_BYTES = bp, blocks, kib * 1024
            op_module._descriptor_cache.clear()
            op_module._plan_cache.clear()
            for _ in range(4):
                op_module.gen_to_memory_config(t, OUT_CFG, dtype=dst).deallocate()
            ttnn.ReadDeviceProfiler(device)
    finally:
        dm.GENERAL_BLOCK_PAGES, dm.GENERAL_CB_BLOCKS, dm.GENERAL_CB_BUDGET_BYTES = saved
        op_module._descriptor_cache.clear()
        op_module._plan_cache.clear()
