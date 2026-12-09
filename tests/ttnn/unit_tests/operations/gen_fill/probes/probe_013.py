import torch, ttnn
from ttnn.operations.gen_fill import gen_fill
from ttnn.operations.gen_fill import gen_fill_program_descriptor as pd
from ttnn.operations.gen_fill.gen_fill import gen_fill_plan

device = ttnn.open_device(device_id=0)
shape = (1, 1, 64, 256)
for cap in [None, 1]:
    for ts in [(8, 32), (16, 32)]:
        pd.MAX_FILL_CORES = cap
        t = ttnn.from_torch(
            torch.full(shape, -1.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            tile=ttnn.Tile(ts),
        )
        p = gen_fill_plan(t)
        gen_fill(t, 7.0, output_tensor=t)
        r = ttnn.to_torch(t)
        bad = (r != 7).nonzero()
        print(
            "RES",
            cap,
            ts,
            p["regime"],
            p["num_cores"],
            p["segment_bytes"],
            p.get("segments_per_tile"),
            "bad",
            bad.shape[0],
            bad[:1].tolist(),
            bad[-1:].tolist(),
            t.buffer_num_pages(),
        )
ttnn.close_device(device)
