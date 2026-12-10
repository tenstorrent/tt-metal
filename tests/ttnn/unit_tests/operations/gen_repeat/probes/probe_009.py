# Black-box: stock ttnn.repeat output memory configs for sharded/specless cases.
import sys, torch, ttnn

sys.path.insert(0, "/localdev/pmilojevic/rec13/pin")
import importlib.util

spec = importlib.util.spec_from_file_location(
    "u",
    "/localdev/pmilojevic/rec13/pin/tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py",
)
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
d = ttnn.open_device(device_id=0)
g = d.compute_with_storage_grid_size()
print("GRID", g.x, g.y)
TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
H, W, B = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
ns = lambda ml: ttnn.MemoryConfig(ml, ttnn.BufferType.L1)
CM = ttnn.ShardOrientation.COL_MAJOR
cases = [
    ("h_none", (1, 1, 128, 64), (1, 1, 1, 2), TL, u._height_shard_config((1, 1, 128, 64), d), None),
    ("w_none", (1, 1, 64, 128), (1, 1, 1, 2), TL, u._width_shard_config((1, 1, 64, 128), d), None),
    ("b_none", (1, 1, 64, 64), (1, 1, 1, 2), TL, u._block_shard_config((1, 1, 64, 64), d), None),
    ("h_none_rank5", (2, 1, 1, 64, 64), (1, 1, 1, 1, 2), TL, u._height_shard_config((2, 1, 1, 64, 64), d), None),
    ("h_none_f32", (1, 1, 128, 64), (1, 1, 1, 2), TL, u._height_shard_config((1, 1, 128, 64), d), None),
    ("w_up_none", (1, 1, 64, 128), (2, 1, 1, 1), TL, u._width_shard_config((1, 1, 64, 128), d), None),
    ("b_h_none", (1, 1, 64, 64), (1, 1, 2, 1), TL, u._block_shard_config((1, 1, 64, 64), d), None),
    ("b_multi_none", (1, 1, 64, 64), (2, 1, 2, 1), TL, u._block_shard_config((1, 1, 64, 64), d), None),
    ("h3_C_none", (1, 3, 32, 32), (1, 2, 1, 1), TL, u._explicit_height_shard_config(d, 3, 32, 32), None),
    ("tb3x2_none", (1, 1, 65, 64), (1, 1, 1, 2), TL, u._explicit_block_shard_config(d, 3, 2, 32, 32), None),
    ("tb2x2_h96_none", (1, 1, 96, 64), (1, 1, 1, 2), TL, u._explicit_block_shard_config(d, 2, 2, 64, 32), None),
    ("rm_h_none", (4, 32), (1, 2), RM, u._height_shard_config((1, 1, 4, 32), d, layout=RM), None),
    ("rm_h_up_none", (4, 32), (2, 1), RM, u._height_shard_config((1, 1, 4, 32), d, layout=RM), None),
    ("rm_b_none", (4, 64), (1, 2), RM, u._block_shard_config((1, 1, 4, 64), d, layout=RM), None),
    ("rm_w_none", (4, 64), (1, 2), RM, u._width_shard_config((1, 1, 4, 64), d, layout=RM), None),
    ("h_hnospec", (1, 1, 128, 64), (1, 1, 1, 2), TL, u._height_shard_config((1, 1, 128, 64), d), ns(H)),
    ("w_wnospec", (1, 1, 64, 128), (1, 1, 1, 2), TL, u._width_shard_config((1, 1, 64, 128), d), ns(W)),
    ("rmh_hnospec", (1, 1, 128, 64), (1, 1, 1, 2), RM, u._height_shard_config((1, 1, 128, 64), d, layout=RM), ns(H)),
    ("sub_hnospec", (1, 1, 64, 32), (1, 1, 1, 2), TL, u._explicit_height_shard_config(d, 2, 32, 32), ns(H)),
    ("i_H", (1, 1, 64, 64), (1, 1, 1, 2), TL, None, ns(H)),
    ("i_W", (1, 1, 64, 64), (1, 1, 1, 2), TL, None, ns(W)),
    ("i_B", (1, 1, 64, 64), (1, 1, 1, 2), TL, None, ns(B)),
    ("rm_i_B", (1, 1, 64, 128), (1, 1, 1, 2), RM, None, ns(B)),
    ("rm_i_W", (1, 1, 64, 128), (1, 1, 1, 2), RM, None, ns(W)),
    ("rm_i_B_C", (1, 4, 32, 64), (1, 2, 1, 1), RM, None, ns(B)),
    ("rm_b_bnospec", (1, 1, 4, 64), (1, 1, 1, 2), RM, u._block_shard_config((1, 1, 4, 64), d, layout=RM), ns(B)),
    ("rm_w_wnospec", (1, 1, 4, 64), (1, 1, 1, 2), RM, u._width_shard_config((1, 1, 4, 64), d, layout=RM), ns(W)),
    ("b_bnospec", (1, 1, 64, 64), (1, 1, 1, 2), TL, u._block_shard_config((1, 1, 64, 64), d), ns(B)),
    ("ub_hnospec", (1, 1, 96, 64), (1, 1, 1, 2), TL, u._explicit_block_shard_config(d, 2, 2, 64, 32), ns(H)),
    ("cmb_bnospec", (1, 1, 64, 64), (1, 1, 1, 2), TL, u._block_shard_config((1, 1, 64, 64), d, orientation=CM), ns(B)),
    ("cmb_hnospec", (1, 1, 64, 64), (1, 1, 1, 2), TL, u._block_shard_config((1, 1, 64, 64), d, orientation=CM), ns(H)),
    (
        "cmh_hnospec",
        (1, 1, 128, 128),
        (1, 1, 1, 2),
        TL,
        u._height_shard_config((1, 1, 128, 128), d, orientation=CM),
        ns(H),
    ),
    ("shrinkH", (1, 1, 64, 32), (1, 1, 2, 1), TL, None, ns(H)),
    ("shrinkW", (1, 1, 32, 32), (1, 1, 1, 2), TL, None, ns(W)),
    ("shrinkB", (1, 1, 32, 32), (1, 1, 2, 2), TL, None, ns(B)),
    ("rmW_retry", (1, 1, 64, 128), (1, 1, 1, 2), RM, None, ns(W)),
    ("rmH_direct", (1, 1, 32, 32), (1, 1, 2, 1), RM, None, ns(H)),
    ("rmB_fallback", (1, 1, 224, 112), (1, 1, 1, 2), RM, None, ns(B)),
    ("ones_h_to_wnospec", (1, 1, 64, 64), (1, 1, 1, 1), TL, u._height_shard_config((1, 1, 64, 64), d), ns(W)),
    ("ones_i_to_hnospec", (1, 1, 64, 64), (1, 1, 1, 1), TL, None, ns(H)),
    (
        "ld56",
        (1, 1, 4, 56),
        (1, 1, 1, 3),
        RM,
        ttnn.MemoryConfig(
            W,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(2, g, True), (4, 28), ttnn.ShardOrientation.ROW_MAJOR),
        ),
        ns(W),
    ),
    (
        "ld24",
        (1, 1, 4, 24),
        (1, 1, 1, 6),
        RM,
        ttnn.MemoryConfig(
            W,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(2, g, True), (4, 12), ttnn.ShardOrientation.ROW_MAJOR),
        ),
        ns(W),
    ),
    ("big_h_none", (1, 1, 1024, 64), (1, 1, 1, 2), TL, u._height_shard_config((1, 1, 1024, 64), d, num_cores=8), None),
    ("big_w_none", (1, 1, 64, 1024), (1, 1, 1, 3), TL, u._width_shard_config((1, 1, 64, 1024), d, num_cores=8), None),
    (
        "big_h_Hrep_none",
        (1, 1, 256, 64),
        (1, 1, 3, 1),
        TL,
        u._height_shard_config((1, 1, 256, 64), d, num_cores=8),
        None,
    ),
    ("big_h_N_none", (1, 1, 256, 64), (3, 1, 1, 1), TL, u._height_shard_config((1, 1, 256, 64), d, num_cores=8), None),
    (
        "rmh_big_none",
        (1, 1, 256, 64),
        (1, 1, 1, 3),
        RM,
        u._height_shard_config((1, 1, 256, 64), d, num_cores=8, layout=RM),
        None,
    ),
    (
        "rmh_bigH_none",
        (1, 1, 256, 64),
        (1, 1, 3, 1),
        RM,
        u._height_shard_config((1, 1, 256, 64), d, num_cores=8, layout=RM),
        None,
    ),
]
for name, shape, reps, lay, imc, omc in cases:
    try:
        x = torch.rand(shape, dtype=torch.bfloat16)
        t = ttnn.from_torch(x, layout=lay, dtype=ttnn.bfloat16, device=d, memory_config=imc or u.L1_INTERLEAVED)
        r = ttnn.repeat(t, list(reps), memory_config=omc)
        ok = torch.equal(ttnn.to_torch(r.cpu().to(RM)).float(), x.repeat(*reps).float())
        print(
            "CASE",
            name,
            "ok" if ok else "BAD",
            "in:",
            t.memory_config(),
            "\n   OUT:",
            r.memory_config(),
            "pad",
            tuple(r.padded_shape),
        )
    except Exception as e:
        print("CASE", name, "ERR", str(e)[:200])
ttnn.close_device(d)
