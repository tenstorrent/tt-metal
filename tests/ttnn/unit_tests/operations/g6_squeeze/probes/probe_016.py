import torch, ttnn

dev = ttnn.open_device(device_id=0)
R, T = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
view = ttnn._ttnn.tensor.experimental_tensor_view
for L in (R, T):
    s = ttnn.from_torch(torch.randn(()), dtype=ttnn.bfloat16, layout=L, device=dev)
    for d in ([0], [-1], [-1, -1], [1], [-2], (0,), [0, 1]):
        try:
            o = ttnn.squeeze(s, d)
            print("R0", L, d, "ok", tuple(o.shape), tuple(o.padded_shape))
        except Exception as e:
            print("R0", L, d, "RAISE", type(e).__name__, str(e).splitlines()[0][-90:])
    one = ttnn.from_torch(torch.randn(1, 1), dtype=ttnn.bfloat16, layout=L, device=dev)
    try:
        o = view(one, ttnn.Shape([]), ttnn.Shape([32, 32]) if L == T else ttnn.Shape([1]))
        print(
            "V",
            L,
            tuple(o.shape),
            tuple(o.padded_shape),
            o.buffer_address() == one.buffer_address(),
            torch.equal(ttnn.to_torch(o), ttnn.to_torch(ttnn.squeeze(one))),
        )
    except Exception as e:
        print("V fail", e)
for dt in (ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32, ttnn.uint16):
    x = ttnn.from_torch(torch.randn(1, 32, 32), dtype=dt, layout=T, device=dev)
    print("PG", dt, x.buffer_page_size(), x.buffer_aligned_page_size())
for dt in (ttnn.bfloat16, ttnn.float32, ttnn.uint16):
    x = ttnn.from_torch(torch.randn(1, 32, 1), dtype=dt, layout=R, device=dev)
    print("PG RM W1", dt, x.buffer_page_size(), x.buffer_aligned_page_size())
    x = ttnn.from_torch(torch.randn(1, 32, 1), dtype=dt, layout=R, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    print("PG RM W1 L1", dt, x.buffer_page_size(), x.buffer_aligned_page_size())
grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(grid, [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
)
x = ttnn.from_torch(torch.randn(1, 2, 32, 64), dtype=ttnn.bfloat16, layout=T, device=dev, memory_config=mc)
a = ttnn.squeeze(x, 0)
b = view(x, ttnn.Shape([2, 32, 64]), ttnn.Shape([2, 32, 64]))
print(
    "SH view mc equal",
    a.memory_config() == b.memory_config(),
    a.memory_config().nd_shard_spec == b.memory_config().nd_shard_spec,
    str(a.memory_config()) == str(b.memory_config()),
)
ttnn.close_device(dev)
