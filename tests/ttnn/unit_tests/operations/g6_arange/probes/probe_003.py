import torch, ttnn

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))


def tryit(name, *a, **k):
    try:
        t = ttnn.arange(*a, **k)
        on = ttnn.is_tensor_storage_on_device(t)
        print(name, "OK", list(t.shape), list(t.padded_shape), t.dtype, t.layout, on, t.memory_config() if on else "")
        return t
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e).split("\n")[0][:300])


tryit("start_only_kw", start=2)
tryit("none_args")
tryit("4pos", 0, 10, 1, ttnn.bfloat16)
tryit("outtensor", 0, 10, device=dev, output_tensor=None)
tryit("memcfg_none", 0, 10, device=dev, memory_config=None)
tryit("dtype_none", 0, 10, device=dev, dtype=None)
tryit("layout_none", 0, 10, device=dev, layout=None)
tryit("qid", 0, 10, device=dev, queue_id=0)
tryit("end_kw_start_pos", 3, end=10, device=dev)
tryit("step_kw", 0, 10, step=2, device=dev)
tryit("bigstart", 2**40, 2**40 + 64, device=dev, dtype=ttnn.int32)
tryit("i64", -(2**63), -(2**63) + 10, device=dev, dtype=ttnn.float32)
tryit("i64ovf", 2**63, 2**63 + 10, device=dev, dtype=ttnn.float32)
# sharded
try:
    sh = ttnn.create_sharded_memory_config(
        (32, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
    )
    tryit("width_sharded_tile", 0, 128, device=dev, layout=ttnn.TILE_LAYOUT, memory_config=sh)
    sh2 = ttnn.create_sharded_memory_config(
        (1, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
    )
    tryit("width_sharded_rm", 0, 128, device=dev, memory_config=sh2)
    sh3 = ttnn.create_sharded_memory_config(
        (32, 128), ttnn.CoreGrid(y=1, x=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )
    tryit("height_sharded_tile", 0, 128, device=dev, layout=ttnn.TILE_LAYOUT, memory_config=sh3)
except Exception as e:
    print("shard cfg err", e)


# rounding semantics
def cmp(name, s, e, st, dt, tdt):
    t = ttnn.arange(s, e, st, dtype=dt, device=dev)
    v = ttnn.to_torch(ttnn.from_device(t)).reshape(-1)
    exact = torch.arange(s, e, st, dtype=torch.int64)
    direct = exact.to(tdt)  # direct int64 -> tdt (RNE)
    via32 = exact.to(torch.float32).to(tdt)
    via_float_acc = (
        torch.tensor(float(s), dtype=torch.float32) + torch.arange(0, exact.numel(), dtype=torch.float32) * float(st)
    ).to(tdt)
    print(
        name,
        "direct",
        torch.equal(v, direct),
        "via32",
        torch.equal(v, via32),
        "fma32",
        torch.equal(v, via_float_acc),
        "first diff direct:",
        (v != direct).nonzero().reshape(-1)[:3].tolist(),
        v[:4].tolist(),
    )


cmp("bf16_small", 0, 1000, 1, ttnn.bfloat16, torch.bfloat16)
cmp("bf16_odd", 2**24 + 1, 2**24 + 1 + 2**20 * 3, 2**10 + 1, ttnn.bfloat16, torch.bfloat16)
cmp("bf16_neg", -100001, 100001, 37, ttnn.bfloat16, torch.bfloat16)
cmp("f32_big", 2**24 + 1, 2**24 + 1 + 3000, 1, ttnn.float32, torch.float32)
cmp("f32_big2", 2**30 + 1, 2**30 + 1 + 300000 * 129, 129, ttnn.float32, torch.float32)
cmp("bf16_dbl", 2**24 + 2**16 + 1 - 64, 2**24 + 2**16 + 1 + 64, 1, ttnn.bfloat16, torch.bfloat16)
t = ttnn.arange(2**31 - 5, 2**31 + 5, dtype=ttnn.int32, device=dev)
print("i32wrap", ttnn.to_torch(ttnn.from_device(t)).tolist())
t = ttnn.arange(2**32 - 5, 2**32 + 5, dtype=ttnn.uint32, device=dev)
print("u32wrap", ttnn.to_torch(ttnn.from_device(t)).tolist())
t = ttnn.arange(0, 64, dtype=ttnn.bfloat16, device=dev, layout=ttnn.TILE_LAYOUT)
raw = ttnn.to_torch(ttnn.from_device(t))
print("tile bf16", raw.shape)
ttnn.close_mesh_device(dev)
