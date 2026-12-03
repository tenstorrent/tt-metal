import ttnn, torch

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))


def hs(shape, sh, strat=ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ncores=None):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, ncores - 1))})
    return ttnn.MemoryConfig(strat, ttnn.BufferType.L1, ttnn.ShardSpec(grid, sh, ttnn.ShardOrientation.ROW_MAJOR))


I32, U32, U16, BF16, FP32, BF8, BF4 = (
    ttnn.int32,
    ttnn.uint32,
    ttnn.uint16,
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
)
T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
forms = [
    ((32, 32), I32, T, None),
    ((1, 1, 256, 256), I32, T, None),
    ((1, 1, 512, 128), I32, T, None),
    ((1, 1, 1024, 128), I32, T, None),
    ((32, 64), U32, T, None),
    ((1, 1, 512, 128), U32, T, None),
    ((1, 1, 1024, 128), U32, T, None),
    ((2, 1, 64), U32, R, None),
    ((32, 64), U16, T, None),
    ((1, 1, 1024, 128), U16, T, None),
    ((32, 64), U16, R, None),
    ((32, 32), BF4, T, None),
    ((5, 96, 64), BF4, T, None),
    ((1, 1, 1024, 1024), BF4, T, None),
    ((1, 2, 3, 4, 5, 6, 7, 8, 9), BF16, T, None),
    ((1, 2, 3, 4, 5, 6, 7, 8), BF16, T, None),
    ((2, 1, 3, 40, 70), BF8, T, None),
    ((), BF8, T, None),
    ((), BF16, T, None),
    ((), BF16, R, None),
    ((1, 1, 8192, 3072), BF16, T, None),
    ((128, 32), BF16, T, hs(None, [32, 32], ncores=4)),
    ((128, 32), U16, T, hs(None, [32, 32], ncores=4)),
    ((256, 64), BF16, T, hs(None, [32, 64], ncores=8)),
    ((1, 1, 1024, 256), BF16, T, hs(None, [256, 256], ncores=4)),
    ((64, 64), BF16, T, ttnn.L1_MEMORY_CONFIG),
    ((1, 1, 1024, 128), BF16, T, ttnn.L1_MEMORY_CONFIG),
    ((1, 1, 64, 64), BF16, R, ttnn.L1_MEMORY_CONFIG),
    ((32, 32), BF16, None, None),
    ((5, 96, 64), BF16, None, None),
]
for shape, dt, lay, mc in forms:
    try:
        dev.clear_program_cache()
        kw = dict(dtype=dt, device=dev)
        if lay is not None:
            kw["layout"] = lay
        if mc is not None:
            kw["memory_config"] = mc
        t = ttnn.zeros(list(shape), **kw)
        ttnn.synchronize_device(dev)
        n = dev.num_program_cache_entries()
        print(
            "P",
            shape,
            dt,
            lay,
            "L1" if mc is not None and mc.buffer_type == ttnn.BufferType.L1 else "",
            mc.memory_layout if mc else "",
            "progs",
            n,
            "shape",
            t.shape,
            t.padded_shape,
            t.layout,
            "topo",
            t.tensor_topology().distribution_shape(),
            "pages",
            t.buffer_num_pages(),
            t.buffer_aligned_page_size(),
        )
        # compare host path
        kw2 = dict(kw)
        f = ttnn.full(list(shape), 0.0, **kw2)
        print(
            "P   full: progs",
            dev.num_program_cache_entries() - n,
            f.memory_config() == t.memory_config(),
            f.tensor_topology() == t.tensor_topology(),
            f.padded_shape == t.padded_shape,
        )
    except Exception as e:
        print("P", shape, dt, lay, "EXC", type(e).__name__, str(e)[:200])
# host
t = ttnn.zeros([2, 3, 4], ttnn.bfloat16)
print("P host", t.storage_type(), t.layout, t.dtype, t.shape)
t = ttnn.zeros(torch.Size([2, 3, 4]))
print("P host default", t.storage_type(), t.layout, t.dtype)
t = ttnn.zeros(ttnn.Shape([2, 3]), device=dev)
print("P Shape", t.storage_type(), t.layout, t.dtype, t.memory_config())
ttnn.close_mesh_device(dev)
