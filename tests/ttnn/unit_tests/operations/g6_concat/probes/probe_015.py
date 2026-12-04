import torch, ttnn, inspect

dev = ttnn.open_device(device_id=0)


def show(tag, t):
    print("P:", tag, t.shape, t.padded_shape, t.dtype, t.layout, t.memory_config())


a = ttnn.from_torch(
    torch.rand(2, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG
)
show("L1 default", ttnn.concat([a, a], dim=0))
o = ttnn.concat([a], dim=0)
print("P: single same obj", o is a, o.buffer_address() == a.buffer_address())
z = ttnn.from_torch(torch.rand(2, 0, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
try:
    o = ttnn.concat([a, z], dim=1)
    show("with zero", o)
    print("P: zero same", o.buffer_address() == a.buffer_address())
except Exception as e:
    print("P: zero err", e)
r1 = ttnn.from_torch(torch.rand(96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
show("rank1 in", r1)
show("rank1 out", ttnn.concat([r1, r1], dim=0))
r1 = ttnn.from_torch(torch.rand(5), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
show("rank1 rm out", ttnn.concat([r1, r1], dim=0))
print("P: golden", inspect.getsource(ttnn.concat.golden_function))
# sharded default
mc = ttnn.create_sharded_memory_config(
    (32, 64),
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
    strategy=ttnn.ShardStrategy.HEIGHT,
    use_height_and_width_as_shard_shape=True,
)
s = ttnn.from_torch(
    torch.rand(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
)
try:
    show("sharded default", ttnn.concat([s, s], dim=3))
except Exception as e:
    print("P: sharded default err", str(e)[:300])
w = ttnn.from_torch(torch.rand(64, 100), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
show("unal", ttnn.concat([w, w], dim=1))
print("P: pad vals", ttnn.to_torch(ttnn.concat([w, w], dim=1)).shape)
