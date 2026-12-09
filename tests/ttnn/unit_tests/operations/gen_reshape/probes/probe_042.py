import torch, ttnn, sys

sys.path.insert(0, "ttnn")
from ttnn.operations.gen_reshape import gen_reshape as G

mod = sys.modules["ttnn.operations.gen_reshape.gen_reshape"]
device = ttnn.open_device(device_id=0)
HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def mc(kind, x0, y0, x1, y1, shard):
    return ttnn.MemoryConfig(
        kind,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))]),
            shard,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


D = ttnn.L1_MEMORY_CONFIG
cases = [
    ([1, 1, 1024, 1], [1, 1024], mc(BS, 0, 0, 7, 0, [32, 1024])),
    ([1, 128, 64], [64, 128], mc(BS, 0, 0, 0, 0, [64, 128])),
    ([1, 32, 512], [512, 32], mc(BS, 0, 0, 0, 3, [128, 32])),
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(HS, 0, 0, 3, 0, [64, 64])),  # over-provisioned grid
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(HS, 0, 0, 0, 0, [128, 64])),  # single core height
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(HS, 0, 0, 1, 0, [96, 64])),  # aligned uneven
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(WS, 0, 0, 1, 0, [128, 64])),  # over-provisioned width
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(HS, 0, 0, 1, 0, [64, 60])),  # unaligned width
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(HS, 0, 0, 1, 0, [60, 64])),  # unaligned height
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(BS, 0, 0, 1, 1, [64, 32])),
    ([1, 1, 64, 128], [1, 1, 128, 64], mc(BS, 0, 0, 3, 3, [32, 16])),
    ([12, 100], [12, 10, 10], mc(HS, 0, 0, 0, 0, [384, 32])),
    ([12, 100], [12, 10, 10], mc(HS, 0, 0, 1, 0, [200, 32])),
]
for ins, outs, m in cases:
    x = torch.rand(ins, dtype=torch.bfloat16)
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=D)
    try:
        n = ttnn.reshape(xt, outs, memory_config=m)
        nm = n.memory_config()
        ok = torch.equal(ttnn.to_torch(n), x.reshape(outs))
    except Exception as e:
        print(
            "CASE",
            ins,
            outs,
            list(m.shard_spec.shape),
            "NATIVE RAISES",
            type(e).__name__,
            str(e).splitlines()[0][-200:],
            str(e).splitlines()[2][:200] if len(str(e).splitlines()) > 2 else "",
        )
        continue
    der = mod.native_sharded_output_config(m, mod._natural_padded(outs, ttnn.TILE_LAYOUT))
    if der is not None:
        try:
            a = ttnn.allocate_tensor_on_device(
                ttnn.TensorSpec(ttnn.Shape(outs), ttnn.bfloat16, ttnn.TILE_LAYOUT, der), device
            )
            derm = a.memory_config()
        except Exception as e:
            derm = "ALLOCFAIL"
    print(
        "CASE",
        ins,
        outs,
        str(m.memory_layout)[-14:],
        list(m.shard_spec.shape),
        "ok",
        ok,
        "eq_req",
        nm == m,
        "eq_der",
        nm == derm,
        "native:",
        str(nm.memory_layout)[-14:],
        str(nm.shard_spec.grid)[:70],
        list(nm.shard_spec.shape),
        "nd",
        nm.created_with_nd_shard_spec,
    )
ttnn.close_device(device)
