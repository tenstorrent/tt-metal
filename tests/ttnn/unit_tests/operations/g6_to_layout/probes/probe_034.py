import ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import select_plan
import torch

dev = ttnn.open_device(device_id=0)
for s, mc in [
    ((3, 1, 1000, 200), ttnn.L1_MEMORY_CONFIG),
    ((1, 8, 70, 1000), ttnn.L1_MEMORY_CONFIG),
    ((2, 3, 250, 100), ttnn.DRAM_MEMORY_CONFIG),
]:
    t = ttnn.from_torch(
        torch.zeros(s, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc
    )
    r = select_plan(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    print(
        "V",
        s,
        {
            k: v
            for k, v in r.items()
            if k
            in ("regime", "block_rows_tiles", "block_cols_tiles", "num_cores", "blocks_in_flight", "row_window_depth")
        },
        [k for k in r.keys()][:30],
    )
ttnn.close_device(dev)
