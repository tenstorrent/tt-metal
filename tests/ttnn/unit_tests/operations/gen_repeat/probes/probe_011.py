# Black-box: stock ttnn.repeat specless RM width/block synth details, zero reps on sharded input.
import torch, ttnn

d = ttnn.open_device(device_id=0)
g = d.compute_with_storage_grid_size()
TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
H, W, B = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
ns = lambda ml: ttnn.MemoryConfig(ml, ttnn.BufferType.L1)
L1 = ttnn.L1_MEMORY_CONFIG


def summ(mc):
    if not mc.is_sharded():
        return f"{mc.memory_layout} {mc.buffer_type}"
    ss = mc.shard_spec
    if ss is None:
        return f"{mc.memory_layout} ND {mc.nd_shard_spec}"
    return f"{str(mc.memory_layout)[19:24]} grid={ss.grid} shape={tuple(ss.shape)} {ss.orientation}"


hs = ttnn.MemoryConfig(
    H,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(2, g, True), (32, 64), ttnn.ShardOrientation.ROW_MAJOR),
)
cases = [
    ("rmW100", (1, 1, 8, 50), (1, 1, 1, 2), RM, L1, ns(W), ttnn.bfloat16),
    ("rmW100f32", (1, 1, 8, 50), (1, 1, 1, 2), RM, L1, ns(W), ttnn.float32),
    ("rmW_odd", (1, 1, 8, 35), (1, 1, 1, 2), RM, L1, ns(W), ttnn.bfloat16),
    ("rmB_direct", (1, 1, 40, 88), (1, 1, 1, 2), RM, L1, ns(B), ttnn.bfloat16),
    ("rmB_direct2", (1, 1, 20, 176), (1, 1, 1, 1), RM, L1, ns(B), ttnn.bfloat16),
    ("rmB_f32", (1, 1, 64, 128), (1, 1, 1, 2), RM, L1, ns(B), ttnn.float32),
    ("rmH_f32", (1, 1, 500, 8), (1, 1, 1, 1), RM, L1, ns(H), ttnn.float32),
    ("tH_nonalign", (1, 1, 50, 40), (1, 1, 2, 1), TL, L1, ns(H), ttnn.bfloat16),
    ("tW_nonalign", (1, 1, 50, 40), (1, 1, 1, 3), TL, L1, ns(W), ttnn.bfloat16),
    ("tB_nonalign", (1, 3, 50, 40), (1, 1, 1, 3), TL, L1, ns(B), ttnn.bfloat16),
    ("zero_h", (1, 1, 64, 64), (1, 0, 1, 1), TL, hs, None, ttnn.bfloat16),
    ("rank_expand", (1, 64, 64), (1, 1, 1, 1), TL, hs, None, ttnn.bfloat16),
    ("h_both", (1, 1, 64, 64), (1, 1, 1, 2), TL, hs, None, ttnn.bfloat16),
    ("h_N_W", (1, 1, 64, 64), (2, 1, 1, 2), TL, hs, None, ttnn.bfloat16),
    ("bigtileH", (1, 1, 32 * 200, 32), (1, 1, 1, 2), TL, L1, ns(H), ttnn.bfloat16),
]
for name, shape, reps, lay, imc, omc, dt in cases:
    try:
        x = torch.rand(shape).to(torch.bfloat16 if dt == ttnn.bfloat16 else torch.float32)
        t = ttnn.from_torch(x, layout=lay, dtype=dt, device=d, memory_config=imc)
        r = ttnn.repeat(t, list(reps), memory_config=omc)
        got = ttnn.to_torch(r.cpu().to(RM)) if r.volume() else None
        ok = (got is None) or torch.equal(got.float(), x.repeat(*reps).float())
        print(
            "CASE",
            name,
            ok,
            "IN",
            summ(t.memory_config()),
            "addr_same",
            r.buffer_address() == t.buffer_address() if r.volume() else "-",
        )
        print("   OUT", summ(r.memory_config()), tuple(r.shape), tuple(r.padded_shape))
    except Exception as e:
        print("CASE", name, "ERR", str(e)[:300])
ttnn.close_device(d)
