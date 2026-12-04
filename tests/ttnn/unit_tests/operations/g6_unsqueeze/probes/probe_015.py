import torch, ttnn

dev = ttnn.open_device(device_id=0)
forms = [
    ((512,), 0, ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 512), 2, ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 512), 0, ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 512), 1, ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 512, 128), 1, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 256, 3072), 0, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 64, 128, 32), 0, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((196,), 0, ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 32), 4, ttnn.float32, ttnn.TILE_LAYOUT),
    ((2, 64), 2, ttnn.float32, ttnn.TILE_LAYOUT),
    ((2, 64), 1, ttnn.float32, ttnn.TILE_LAYOUT),
    ((3, 5, 64), 2, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((3, 5, 64), 3, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 64, 128, 32), -1, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 64, 128, 32), 2, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 32), 1, ttnn.float32, ttnn.TILE_LAYOUT),
]
for shape, dim, dt, lay in forms:
    for mc in [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG]:
        x = ttnn.from_torch(torch.randn(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)
        dev.clear_program_cache()
        dev.enable_program_cache()
        try:
            n0 = dev.num_program_cache_entries()
            y = ttnn.unsqueeze(x, dim)
            n1 = dev.num_program_cache_entries()
            v = None
            try:
                v = ttnn.view(x, y.shape)
                vv = (
                    tuple(v.shape) == tuple(y.shape),
                    tuple(v.padded_shape) == tuple(y.padded_shape),
                    v.buffer_address() == x.buffer_address(),
                )
            except Exception as e:
                vv = ("viewERR", str(e)[:80])
            print(
                "FORM",
                shape,
                dim,
                dt,
                lay,
                mc.buffer_type,
                "->",
                tuple(y.shape),
                tuple(y.padded_shape),
                "progs",
                n1 - n0,
                "same_buf",
                y.buffer_address() == x.buffer_address(),
                "mc_eq",
                y.memory_config() == x.memory_config(),
                "view",
                vv,
            )
        except Exception as e:
            print("FORM", shape, dim, dt, lay, mc.buffer_type, "ERR", str(e).splitlines()[0][:150])
ttnn.close_device(dev)
