import torch, ttnn, sys

sys.path.insert(0, "ttnn")
from ttnn.operations.gen_reshape import gen_reshape as G

mod = sys.modules["ttnn.operations.gen_reshape.gen_reshape"]
device = ttnn.open_device(device_id=0)
H, W_, B = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK
cases = [
    ([12, 100], [12, 10, 10], ttnn.TILE_LAYOUT, H, (1, 1)),
    ([12, 100], [12, 10, 10], ttnn.TILE_LAYOUT, W_, (1, 1)),
    ([12, 100], [12, 10, 10], ttnn.TILE_LAYOUT, B, (1, 1)),
    ([12, 100], [12, 10, 10], ttnn.TILE_LAYOUT, H, (2, 1)),
    ([12, 100], [3, 4, 100], ttnn.TILE_LAYOUT, H, (1, 1)),
    ([12, 100], [1, 1, 12, 10, 10], ttnn.TILE_LAYOUT, H, (1, 1)),
    ([1, 1, 64, 96], [1, 1, 32, 192], ttnn.TILE_LAYOUT, H, (1, 1)),
    ([1, 1, 64, 128], [1, 1, 128, 64], ttnn.TILE_LAYOUT, H, (2, 1)),
    ([1, 1, 64, 128], [1, 1, 128, 64], ttnn.TILE_LAYOUT, W_, (2, 1)),
    ([1, 1, 64, 128], [1, 1, 128, 64], ttnn.TILE_LAYOUT, B, (2, 2)),
    ([1, 64, 128], [2, 32, 128], ttnn.TILE_LAYOUT, H, (2, 1)),
    ([1, 1, 64, 128], [1, 1, 128, 64], ttnn.TILE_LAYOUT, H, (3, 1)),
    ([1, 1, 40, 96], [1, 1, 96, 40], ttnn.TILE_LAYOUT, H, (1, 1)),
    ([12, 100], [12, 10, 10], ttnn.ROW_MAJOR_LAYOUT, H, (1, 1)),
    ([12, 100], [12, 10, 10], ttnn.ROW_MAJOR_LAYOUT, W_, (1, 1)),
]
for ins, outs, lay, strat, g in cases:
    x = torch.rand(ins, dtype=torch.bfloat16)
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=lay, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    try:
        mc = ttnn.create_sharded_memory_config(outs, core_grid=ttnn.CoreGrid(x=g[0], y=g[1]), strategy=strat)
    except Exception as e:
        print("ERR req", ins, outs, str(e)[:100])
        continue
    try:
        n = ttnn.reshape(xt, outs, memory_config=mc)
        nm = n.memory_config()
        ok = torch.equal(ttnn.to_torch(n), x.reshape(outs))
    except Exception as e:
        print("CASE", ins, outs, lay, strat, g, "NATIVE RAISES", type(e).__name__, str(e).splitlines()[0][:150])
        continue
    der = (
        mod.native_sharded_output_config(mc, mod._natural_padded(outs, ttnn.TILE_LAYOUT))
        if lay == ttnn.TILE_LAYOUT
        else None
    )
    print(
        "CASE",
        ins,
        outs,
        str(lay)[-4:],
        strat,
        g,
        "req_shard",
        list(mc.shard_spec.shape),
        "ok",
        ok,
        "eq_req",
        nm == mc,
        "eq_derived",
        (der is not None and nm == der),
        "native:",
        str(nm)[:330],
    )
ttnn.close_device(device)
