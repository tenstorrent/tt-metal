import ttnn, torch, numpy as np

device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
ALLOC = ttnn.allocate_tensor_on_device


def desc(t):
    return (
        tuple(t.shape),
        tuple(t.padded_shape),
        t.dtype,
        t.layout,
        str(t.memory_config())[:60],
        t.storage_type(),
        type(t).__name__,
    )


def run(fn):
    try:
        t = fn()
        d = desc(t)
        ttnn.deallocate(t)
        return ("ok",) + d
    except Exception as e:
        return (type(e).__name__, str(e).split("\n")[0][:150])


def L1S(layout, grid, shard, orient=ttnn.ShardOrientation.ROW_MAJOR, bt=ttnn.BufferType.L1):
    return ttnn.MemoryConfig(
        layout,
        bt,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))}), list(shard), orient
        ),
    )


cases = {
    "rank0": dict(args=((),), kw=dict(device=device)),
    "rank1": dict(args=((64,),), kw=dict(device=device)),
    "rank1_tile": dict(args=((64,),), kw=dict(device=device, layout=ttnn.TILE_LAYOUT)),
    "rank2": dict(args=((2, 3),), kw=dict(device=device)),
    "rank3": dict(args=((1, 1, 5120),), kw=dict(device=device, layout=ttnn.TILE_LAYOUT)),
    "rank5": dict(args=((1, 2, 3, 4, 5),), kw=dict(device=device, layout=ttnn.TILE_LAYOUT)),
    "rank8": dict(args=((1, 1, 1, 1, 1, 2, 3, 4),), kw=dict(device=device)),
    "zero": dict(args=((1, 0, 1, 64),), kw=dict(device=device, layout=ttnn.TILE_LAYOUT)),
    "zero_rm": dict(args=((0,),), kw=dict(device=device)),
    "neg": dict(args=((1, -1, 1, 64),), kw=dict(device=device)),
    "bool": dict(args=((1, True, 1, 64),), kw=dict(device=device)),
    "float": dict(args=((1, 1.0, 1, 64),), kw=dict(device=device)),
    "np_int": dict(args=((np.int64(1), 1, 1, 64),), kw=dict(device=device)),
    "torch_size": dict(args=(torch.Size([1, 1, 32, 32]),), kw=dict(device=device)),
    "ttnn_shape": dict(args=(ttnn.Shape([1, 256]),), kw=dict(device=device)),
    "shape_int": dict(args=(5,), kw=dict(device=device)),
    "shape_str": dict(args=("12",), kw=dict(device=device)),
    "no_device": dict(args=((1, 1, 32, 32),), kw=dict()),
    "device_none": dict(args=((1, 1, 32, 32),), kw=dict(device=None)),
    "pos4": dict(args=((1, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, device), kw={}),
    "pos5": dict(args=((1, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG), kw={}),
    "out_kw": dict(args=((1, 1, 32, 32),), kw=dict(device=device, out=None)),
    "mc_none": dict(args=((1, 1, 32, 32),), kw=dict(device=device, memory_config=None)),
    "dtype_none": dict(args=((1, 1, 32, 32),), kw=dict(device=device, dtype=None)),
    "layout_none": dict(args=((1, 1, 32, 32),), kw=dict(device=device, layout=None)),
    "bfp8_rm": dict(args=((1, 1, 32, 32),), kw=dict(device=device, dtype=ttnn.bfloat8_b)),
    "bfp4_tile_odd": dict(args=((1, 1, 5, 7),), kw=dict(device=device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)),
    "l1_int": dict(
        args=((1, 1, 1, 5120),), kw=dict(device=device, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
    ),
    "ws_c3": dict(
        args=((1, 1, 32, 20480),),
        kw=dict(
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=L1S(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (9, 3), (32, 512)),
        ),
    ),
    "ws_notcover": dict(
        args=((1, 1, 32, 20480),),
        kw=dict(
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=L1S(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (9, 3), (32, 256)),
        ),
    ),
    "ws_badh": dict(
        args=((1, 1, 32, 20480),),
        kw=dict(
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=L1S(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (9, 3), (64, 512)),
        ),
    ),
    "hs": dict(
        args=((1, 1, 256, 64),),
        kw=dict(
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=L1S(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (7, 0), (32, 64)),
        ),
    ),
    "bs": dict(
        args=((1, 1, 64, 64),),
        kw=dict(
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=L1S(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (1, 1), (32, 32)),
        ),
    ),
    "dram_ws": dict(
        args=((1, 1, 32, 256),),
        kw=dict(
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=L1S(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (7, 0), (32, 32), bt=ttnn.BufferType.DRAM),
        ),
    ),
    "hs_rm": dict(
        args=((1, 1, 16, 64),),
        kw=dict(device=device, memory_config=L1S(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (7, 0), (2, 64))),
    ),
    "ws_noshard": dict(
        args=((1, 1, 32, 64),),
        kw=dict(
            device=device, memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1)
        ),
    ),
}
for name, c in cases.items():
    s = run(lambda: ttnn.empty(*c["args"], **c["kw"]))
    # alloc equivalent
    a = c["args"]
    kw = c["kw"]

    def alt():
        shape = a[0]
        dtype = a[1] if len(a) > 1 else kw.get("dtype", ttnn.bfloat16)
        layout = a[2] if len(a) > 2 else kw.get("layout", ttnn.ROW_MAJOR_LAYOUT)
        dev = a[3] if len(a) > 3 else kw["device"]
        mc = a[4] if len(a) > 4 else kw.get("memory_config", ttnn.DRAM_MEMORY_CONFIG)
        return ALLOC(ttnn.TensorSpec(tuple(shape), dtype, layout, mc), dev)

    al = run(alt)
    print(name, "STOCK", s)
    if al != s:
        print(name, "   ALLOC", al)
print("progcache", device.num_program_cache_entries())
