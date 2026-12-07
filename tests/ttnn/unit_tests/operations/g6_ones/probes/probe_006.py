import ttnn, torch

dev = ttnn.open_device(device_id=0)


def desc(t):
    if not isinstance(t, ttnn.Tensor):
        return repr(t)
    s = f"shape={list(t.shape)} pad={list(t.padded_shape)} dtype={t.dtype} layout={t.layout} ondev={ttnn.is_tensor_storage_on_device(t)}"
    if ttnn.is_tensor_storage_on_device(t):
        mc = t.memory_config()
        s += f" mem={mc.buffer_type},{mc.memory_layout} shard={mc.shard_spec is not None}"
    try:
        tt = ttnn.to_torch(t)
        s += f" vals={tt.dtype} uniq={torch.unique(tt.float()).tolist()[:4]}"
    except Exception as e:
        s += f" to_torch_err={type(e).__name__}"
    return s


def run(label, *a, **k):
    try:
        print("P", label, "->", desc(ttnn.ones(*a, **k)))
    except Exception as e:
        print("P", label, "-> ERR", type(e).__name__, str(e).splitlines()[0][:150] if str(e) else "")


run("host_noargs", (32, 32))
run("host_dtype", (32, 32), dtype=ttnn.float32)
run("host_tile", (32, 32), layout=ttnn.TILE_LAYOUT)
run("dev_default", (32, 32), device=dev)
run("dev_tile_only", (1, 32), device=dev, layout=ttnn.TILE_LAYOUT)
run("dev_rm_rank1", [32], layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
run("positional5", (32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
run("shape_obj", ttnn.Shape([2, 32, 32]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
run("kw_shape", shape=[32, 32], device=dev)
for dt in ["bfloat16", "float32", "bfloat8_b", "bfloat4_b", "uint8", "uint16", "uint32", "int32", "int8"]:
    d = getattr(ttnn, dt, None)
    if d is None:
        print("P no dtype", dt)
        continue
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        run(f"{dt}_{lay}_aligned", (2, 64, 64), dtype=d, layout=lay, device=dev)
        run(f"{dt}_{lay}_odd", (3, 5, 7), dtype=d, layout=lay, device=dev)
    run(f"{dt}_host", (3, 5), dtype=d)
for r in [(), (0,), (5,), (0, 32), (2, 0, 32), (1, 2, 3, 4, 5), (1, 1, 1, 2, 3, 32)]:
    run(f"rank{len(r)} {r} tile", r, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    run(f"rank{len(r)} {r} rm", r, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
run("l1", (64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
hs = ttnn.create_sharded_memory_config((64, 64), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.HEIGHT)
run("hsharded", (128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hs)
ws = ttnn.create_sharded_memory_config((64, 128), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.WIDTH)
run("wsharded", (64, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ws)
bs = ttnn.create_sharded_memory_config((128, 128), ttnn.CoreGrid(x=2, y=2), ttnn.ShardStrategy.BLOCK)
run("bsharded", (128, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=bs)
run("hsharded_rm", (128, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=hs)
pre = ttnn.zeros((32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
for kw in ["output_tensor", "optional_tensor", "out", "optional_output_tensor"]:
    try:
        r = ttnn.ones((32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, **{kw: pre})
        print(
            "P outkw", kw, "->", desc(r), "same", r is pre, "pre now", torch.unique(ttnn.to_torch(pre).float()).tolist()
        )
    except Exception as e:
        print("P outkw", kw, "ERR", type(e).__name__, str(e).splitlines()[0][:200])
run("bad_dtype_type", (32, 32), dtype="x", device=dev)
run("device_none", (32, 32), device=None)
run("neg", (-1, 32), device=dev)
run("mc_without_device", (32, 32), memory_config=ttnn.L1_MEMORY_CONFIG)
ttnn.close_device(dev)
