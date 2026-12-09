import time, torch, ttnn
from ttnn.operations.gen_reshape import gen_reshape

dev = ttnn.open_device(device_id=0)
t0 = time.perf_counter()
for i in range(100):
    ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("P memview us", (time.perf_counter() - t0) * 1e4)


def chk(tag, x, *a, **k):
    try:
        ref = ttnn.reshape(x, *a, **k)
        got = gen_reshape(x, *a, **k)
        same = torch.equal(ttnn.to_torch(ref).float(), ttnn.to_torch(got).float())
        print(
            "P",
            tag,
            "values",
            same,
            list(got.shape) == list(ref.shape),
            list(got.padded_shape) == list(ref.padded_shape),
            str(got.memory_config()) == str(ref.memory_config()),
            got.tile.tile_shape,
            ref.tile.tile_shape,
            str(got.tensor_topology()) == str(ref.tensor_topology()),
        )
        if str(got.memory_config()) != str(ref.memory_config()):
            print("P   ", got.memory_config(), "\nP    ", ref.memory_config())
    except Exception as e:
        import traceback

        print("P", tag, "RAISE", type(e).__name__, str(e)[:300])


x = ttnn.from_torch(torch.randn(1, 1, 4096, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
chk("shrink fp32", x, ttnn.Shape([1, 1, 2048, 64]))
mc = ttnn.create_sharded_memory_config(
    [32, 96], ttnn.CoreGrid(x=3, y=1), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
)
x = ttnn.from_torch(torch.randn(32, 96), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
print("P in mc", x.memory_config())
chk("relabel ws", x, [1, 90], [32, 96])
x = ttnn.from_torch(
    torch.randn(4, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, tile=ttnn.Tile((16, 32))
)
chk("relabel tile16", x, [4, 1, 64, 16], padded_shape=[4, 1, 64, 32])
x = ttnn.from_torch(torch.randn(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
chk("pad rank1", x, [1024], memory_config=ttnn.DRAM_MEMORY_CONFIG, pad_value=7.0)
got = gen_reshape(x, [1024], pad_value=7.0)
print("P pad", got.cpu().to_torch_with_padded_shape()[1:, :].unique())
x = ttnn.from_torch(torch.randn(50, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
got = gen_reshape(x, [100, 32], pad_value=7.0)
p = got.cpu().to_torch_with_padded_shape()
print("P pad2", p[100:].unique(), torch.equal(p[:100], x.cpu().to_torch().reshape(100, 32)))
x = ttnn.from_torch(torch.randn(50, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
got = gen_reshape(x, [50, 2, 4, 8], pad_value=-3.0)
p = got.cpu().to_torch_with_padded_shape()
print(
    "P pad3",
    p[:, :, 4:, :].unique(),
    p[:, :, :, 8:].unique(),
    torch.equal(p[:, :, :4, :8], ttnn.to_torch(x).reshape(50, 2, 4, 8)),
)
x = ttnn.from_torch(torch.randn(0, 5), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
chk("zero", x, [5, 0, 1])
x = ttnn.from_torch(torch.randn(32, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
y = gen_reshape(x, (64, 32))
print("P host", y.storage_type(), list(y.shape), torch.equal(ttnn.to_torch(y), ttnn.to_torch(x).reshape(64, 32)))
ttnn.close_device(dev)
