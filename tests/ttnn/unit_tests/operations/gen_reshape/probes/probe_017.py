import torch, ttnn, importlib

op = importlib.import_module("ttnn.operations.gen_reshape.gen_reshape")
dev = ttnn.open_device(device_id=0)


def mc(kind, grid, sh):
    ml = {
        "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }[kind]
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))])
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(cr, sh, ttnn.ShardOrientation.ROW_MAJOR))


op._copy_refusal = lambda *a: None
real_alloc = ttnn.allocate_tensor_on_device
for k, g, sh, i, o, lay in [
    ("w", (7, 0), [32, 640], (1, 1, 16, 5120), (1, 1, 32, 2560), ttnn.TILE_LAYOUT),
    ("h", (7, 0), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128), ttnn.TILE_LAYOUT),
    ("b", (1, 1), [32, 128], (1, 1, 64, 256), (1, 1, 128, 128), ttnn.TILE_LAYOUT),
    ("w", (7, 0), [32, 640], (1, 16, 5120), (16, 1, 5120), ttnn.TILE_LAYOUT),
]:
    try:
        x = ttnn.from_torch(torch.randn(i), dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=mc(k, g, sh))
        ref = ttnn.reshape(x, list(o))
        want = ref.memory_config()
        ttnn.allocate_tensor_on_device = lambda shape, dt, ly, d, m: real_alloc(shape, dt, ly, d, want)
        try:
            got = op.gen_reshape(x, list(o))
        finally:
            ttnn.allocate_tensor_on_device = real_alloc
        eq = torch.equal(ttnn.to_torch(got).view(torch.int16), ttnn.to_torch(ref).view(torch.int16))
        print("R", k, i, o, "bit-exact:", eq, "mc_eq:", got.memory_config() == want)
    except Exception as e:
        print("ERR", k, i, o, type(e).__name__, str(e).splitlines()[0][:300])
ttnn.close_device(dev)
