import torch, ttnn

dev = ttnn.open_device(device_id=0)
R, T = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT


def desc(t):
    try:
        ba = t.buffer_address()
    except Exception:
        ba = None
    s = f"shape={tuple(t.shape)} pad={tuple(t.padded_shape)} {t.dtype} {t.layout} ba={ba}"
    if t.storage_type() == ttnn.StorageType.DEVICE:
        s += f" mc={t.memory_config()}"
    return s


def tryit(label, fn):
    try:
        o = fn()
        print(label, "->", desc(o))
        return o
    except Exception as e:
        print(label, "RAISE", type(e).__name__, str(e).splitlines()[0][-160:])


x = ttnn.from_torch(torch.randn(1, 1, 1, 256), dtype=ttnn.bfloat16, layout=T, device=dev)
tryit("int dim 4", lambda: ttnn.squeeze(x, 4))
tryit("int dim -5", lambda: ttnn.squeeze(x, -5))
s = ttnn.from_torch(torch.randn(()), dtype=ttnn.bfloat16, layout=R, device=dev)
tryit("rank0 dim1", lambda: ttnn.squeeze(s, 1))
tryit("rank0 dim -2", lambda: ttnn.squeeze(s, -2))
tryit("rank0 [0,-1]", lambda: ttnn.squeeze(s, [0, -1]))
tryit("rank0 [0,0]", lambda: ttnn.squeeze(s, [0, 0]))
tryit("bool dim", lambda: ttnn.squeeze(x, True))
tryit("dims nonsorted [1,0]", lambda: ttnn.squeeze(x, [1, 0]))
tryit("dims [-1, 0]", lambda: ttnn.squeeze(x, [-1, 0]))
tryit("dim=None kw", lambda: ttnn.squeeze(x, dim=None))
h = ttnn.from_torch(torch.randn(2, 64, 1), dtype=ttnn.bfloat16, layout=T)
tryit("host view-api", lambda: ttnn._ttnn.tensor.experimental_tensor_view(h, ttnn.Shape([2, 64]), ttnn.Shape([32, 64])))
h2 = ttnn.from_torch(torch.randn(1, 2, 32, 64), dtype=ttnn.bfloat16, layout=T)
tryit(
    "host view-api ok",
    lambda: ttnn._ttnn.tensor.experimental_tensor_view(h2, ttnn.Shape([2, 32, 64]), ttnn.Shape([2, 32, 64])),
)
# sharded
grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
for L in (R, T):
    for shape, d, shard in [
        ((1, 2, 32, 64), 0, (32, 64)),
        ((2, 1, 32, 64), 1, (32, 64)),
        ((1, 64, 1, 64), 2, (32, 64)),
        ((2, 64, 1), 2, (64, 32 if L == T else 1)),
        ((1, 2, 32, 64), 0, (64, 32)),
    ]:
        for strat in (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ):
            try:
                if strat == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
                    g = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
                    vol_h = 1
                    for v in shape[:-1]:
                        vol_h *= v
                    ss = (
                        max(32, vol_h // 2) if L == T else max(1, vol_h // 2),
                        max(32 if L == T else 1, shape[-1] // 2),
                    )
                elif strat == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
                    g = grid
                    vol_h = 1
                    for v in shape[:-1]:
                        vol_h *= v
                    vh = ((vol_h + 31) // 32 * 32) if L == T else vol_h
                    ss = (vh, max(32 if L == T else 1, shape[-1] // 2))
                else:
                    g = grid
                    ss = shard
                mc = ttnn.MemoryConfig(
                    strat, ttnn.BufferType.L1, ttnn.ShardSpec(g, list(ss), ttnn.ShardOrientation.ROW_MAJOR)
                )
                xi = ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, layout=L, device=dev, memory_config=mc)
            except Exception as e:
                print("mk fail", shape, L, strat, str(e).splitlines()[0][-120:])
                continue
            o = tryit(f"SH {shape} d{d} {L} {strat} ss={ss} in_ba={xi.buffer_address()}", lambda: ttnn.squeeze(xi, d))
ttnn.close_device(dev)
