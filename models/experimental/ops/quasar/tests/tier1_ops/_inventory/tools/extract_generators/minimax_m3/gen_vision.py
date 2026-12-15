# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import math
from lib import *

LIT = L
P = "models/demos/minimax_m3/"
U = P + "tests/unit/"
V = P + "tt/vision/"
GX, GY = 12, 10
SUB = (
    (4, 2),
    (2, 4),
    (8, 1),
    (1, 8),
    (7, 1),
    (1, 7),
    (3, 2),
    (2, 3),
    (6, 1),
    (1, 6),
    (5, 1),
    (1, 5),
    (2, 2),
    (4, 1),
    (1, 4),
    (3, 1),
    (1, 3),
    (2, 1),
    (1, 2),
    (1, 1),
)
LIN_CCK = CFG(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
HIFI4 = CFG(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
L1BS = {"layout": "BLOCK_SHARDED", "buffer": "L1", "shard": None}


def blocking(m, k, n, fp32=True, out_sharded=False):
    cores = GX * GY
    one_d = min(m * math.ceil(n / cores), math.ceil(m / cores) * n)
    splits = [(math.ceil(m / GY), math.ceil(n / GX), False)]
    if math.ceil(m / GX) >= 4:
        splits.append((math.ceil(m / GX), math.ceil(n / GY), True))
    pm, pn, tr = min(splits, key=lambda s: (s[0] * s[1], s[2]))
    if pm * pn >= one_d:
        return None

    def cb(w):
        b = pm * pn
        return 2048 * (2 * w * (pm + pn) + b + pn) + (b * 4096 if fp32 else 0)

    fit = [w for w in range(1, min(k, 8) + 1) if k % w == 0 and cb(w) <= 1_000_000]
    if not fit:
        return None
    dt = 4 if fp32 else 8
    sh, sw = next(
        (h, w) for h, w in SUB if h * w <= dt and pm % h == 0 and pn % w == 0 and (not out_sharded or h == 1 or w == pn)
    )
    return pm, pn, fit[-1], sh, sw, tr


def pcfg(rows, kin, nout, in0_sh=False, out_sh=False):
    b = blocking(math.ceil(rows / 32), math.ceil(kin / 32), math.ceil(nout / 32), True, out_sh)
    if b is None:
        return None
    pm, pn, w, sh, sw, tr = b
    return CFG(
        "MatmulMultiCoreReuseMultiCastProgramConfig",
        compute_with_storage_grid_size=[GX, GY],
        in0_block_w=w,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=pm,
        out_block_w=pn,
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=tr,
        fuse_batch=in0_sh,
    )


def place(rows, mode):
    if mode == "dram":
        return "dram"
    m = math.ceil(rows / 32)
    if m * 32 > 2304:
        return "dram"
    bl = [
        blocking(m, math.ceil(i / 32), math.ceil(o / 32))
        for i, o in ((1280, 4608), (1536, 1280), (1280, 5120), (5120, 1280))
    ]
    if any(b is None for b in bl):
        return "dram"
    if mode == "l1_interleaved":
        return "l1_interleaved"
    f1, f2 = bl[2], bl[3]
    if (
        f1[5]
        and f2[5]
        and f1[0] == f2[0]
        and 160 % f1[1] == 0
        and f1[1] % f2[2] == 0
        and math.ceil(160 / f1[1]) == math.ceil(40 / f2[1])
    ):
        return "l1_sharded_mlp"
    return "l1_interleaved"


PL = {
    "dram": dict(residual=DRAM, qkv=DRAM, fc1=DRAM, gelu=None),
    "l1_interleaved": dict(residual=L1, qkv=L1, fc1=L1, gelu=DRAM),
    "l1_sharded_mlp": dict(residual=L1, qkv=L1, fc1=L1BS, gelu=None),
}


def v(op, src, r, args, kwargs=None, outs=None, **kw):
    rec(op, src, r, args, kwargs, outs, phase="vision", **kw)


def linear(r, L, kin, nout, bias, x_mem=DRAM, out_mem=DRAM, src=V + "common.py:126", act=None, act_mem=None, note=""):
    pc = pcfg(
        L, kin, nout, in0_sh=x_mem.get("layout") == "BLOCK_SHARDED", out_sh=out_mem.get("layout") == "BLOCK_SHARDED"
    )
    if pc and x_mem.get("layout") == "BLOCK_SHARDED" and not x_mem.get("shard"):
        # x is the block-sharded output of the previous linear: the matmul derives its shard spec from that
        # linear's (transposed, COL_MAJOR) program config, one [per_core_M, per_core_N] block per core of the grid;
        # the producer's per_core_N is ceil(K tiles / GY) (common.py block_placement checks the two line up)
        f = pc["fields"]
        assert f["transpose_mcast"], "a sharded fc2 input needs COL_MAJOR shards (transposed configs)"
        x_mem = dict(
            x_mem,
            shard={
                "grid": [[0, 0, GX - 1, GY - 1]],
                "shape": [f["per_core_M"] * 32, math.ceil(math.ceil(kin / 32) / GY) * 32],
                "orientation": "COL_MAJOR",
            },
        )
    kw = {
        "bias": T([1, 1, 1, nout]) if bias else LIT(None),
        "compute_kernel_config": LIN_CCK,
        "program_config": pc if pc else LIT(None),
        "memory_config": M(out_mem),
    }
    v(
        "ttnn.linear",
        src,
        r,
        [T([1, 1, L, kin], mem=x_mem), T([kin, nout])],
        kw,
        [T([1, 1, L, nout], mem=out_mem)],
        conf="inferred" if pc else "resolved",
        notes=(
            "program config = vision linear_program_config re-derived in pure python for a 12x10 BH grid"
            if pc
            else "linear_program_config returned None (1D-mcast as good / no K block fits) -> ttnn auto"
        )
        + note,
    )
    if act:
        v(
            "ttnn.gelu",
            V + "mlp.py:31",
            r,
            [T([1, 1, L, nout], mem=out_mem)],
            {"fast_and_approximate_mode": LIT(False), "memory_config": M(act_mem) if act_mem else LIT(None)},
            [T([1, 1, L, nout], mem=act_mem or out_mem)],
            notes="exact erf GELU as a separate op (fuse_gelu off)",
        )
    return act_mem or out_mem


def layernorm(r, L, mem_in=DRAM, out_mem=None, src=V + "layernorm.py:74", note=""):
    v(
        "ttnn.layer_norm",
        src,
        r,
        [T([1, 1, L, 1280], mem=mem_in)],
        {
            "weight": T([1, 32, 1280]),
            "bias": T([1, 32, 1280]),
            "epsilon": LIT(1e-5),
            "compute_kernel_config": HIFI4,
            "memory_config": M(out_mem) if out_mem else LIT(None),
        },
        [T([1, 1, L, 1280], mem=out_mem or mem_in)],
        notes="weight/bias pre-expanded to [1,32,1280] TILE bf16" + note,
    )


def q_chunk(L, heads=16, cores=120):
    return min((128, 160, 192, 256), key=lambda q: (math.ceil(heads * math.ceil(L / q) / cores) * q, -q))


def attention(r, L, pl, rope_mem, x_mem):
    p = PL[pl]
    linear(
        r, L, 1280, 4608, True, x_mem=x_mem, out_mem=p["qkv"], note="; vision QKV (16 heads x padded head_dim 96 x 3)"
    )
    v(
        "ttnn.experimental.nlp_create_qkv_heads",
        V + "attention.py:203",
        r,
        [T([1, 1, L, 4608], mem=p["qkv"])],
        {"num_heads": LIT(16), "num_kv_heads": LIT(16), "transpose_k_heads": LIT(False), "memory_config": M(p["qkv"])},
        [T([1, 16, L, 96], mem=p["qkv"])] * 3,
    )
    v(
        "ttnn.experimental.rotary_embedding_llama",
        V + "attention.py:179",
        r,
        [
            T([1, 16, L, 96], mem=p["qkv"]),
            T([1, 1, L, 96], mem=rope_mem),
            T([1, 1, L, 96], mem=rope_mem),
            T([1, 1, 32, 32]),
        ],
        {"is_decode_mode": LIT(False), "compute_kernel_config": HIFI4},
        [T([1, 16, L, 96], mem=p["qkv"])],
        notes="2D vision RoPE (padded head dim 96: cos 1 / sin 0 past 78); x2 (q, k)",
    )
    v(
        "ttnn.transformer.scaled_dot_product_attention",
        V + "attention.py:217",
        r,
        [T([1, 16, L, 96], mem=p["qkv"])] * 3,
        {
            "is_causal": LIT(False),
            "scale": LIT(1 / math.sqrt(80)),
            "program_config": CFG(
                "SDPAProgramConfig", compute_with_storage_grid_size=[GX, GY], q_chunk_size=q_chunk(L), k_chunk_size=256
            ),
            "compute_kernel_config": HIFI4,
            "output_concat_heads": LIT(True),
        },
        [T([1, 1, L, 1536])],
        conf="inferred",
        notes="non-causal full attention; q chunk via _sdpa_q_chunk_size on 120 cores (12x10 assumed); exp_approx_mode left default",
    )
    linear(r, L, 1536, 1280, True, x_mem=DRAM, out_mem=p["residual"], note="; vision out_proj")


def mlp(r, L, pl, x_mem):
    p = PL[pl]
    h_mem = linear(
        r, L, 1280, 5120, True, x_mem=x_mem, out_mem=p["fc1"], act=True, act_mem=p["gelu"], note="; vision fc1"
    )
    linear(r, L, 5120, 1280, True, x_mem=h_mem, out_mem=p["residual"], note="; vision fc2")


def block(r, L, pl, rope_mem, x_mem, out_mem=None):
    p = PL[pl]
    layernorm(r, L, x_mem)
    attention(r, L, pl, rope_mem, x_mem)
    v(
        "ttnn.add",
        V + "block.py:73",
        r,
        [T([1, 1, L, 1280], mem=x_mem), T([1, 1, L, 1280], mem=p["residual"])],
        {"memory_config": M(p["residual"])},
        [T([1, 1, L, 1280], mem=p["residual"])],
    )
    layernorm(r, L, p["residual"])
    mlp(r, L, pl, p["residual"])
    om = out_mem or p["residual"]
    v(
        "ttnn.add",
        V + "block.py:82",
        r,
        [T([1, 1, L, 1280], mem=p["residual"]), T([1, 1, L, 1280], mem=p["residual"])],
        {"memory_config": M(om)},
        [T([1, 1, L, 1280], mem=om)],
    )
    return om


def tower(r, L, mode, n_layers):
    pl = place(L, mode)
    p = PL[pl]
    linear(r, L, 1176, 1280, False, note="; patch_embed (Conv3d as matmul, 1176 -> 1280)")
    layernorm(r, L, DRAM, p["residual"], note="; pre_layrnorm")
    v(
        "ttnn.to_memory_config",
        V + "model.py:296",
        r,
        [T([1, 1, L, 96]), M(L1)],
        {},
        [T([1, 1, L, 96], mem=L1)],
        notes="RoPE cos/sin cache copied to L1 per forward (x2)",
    )
    x = p["residual"]
    for i in range(n_layers):
        x = block(r, L, pl, L1, x, out_mem=DRAM if i == n_layers - 1 else None)
    return pl


def projector(r, L):
    linear(r, L, 1280, 6144, True, act=True, act_mem=None, note="; projector linear_1")
    linear(r, L, 6144, 6144, True, note="; projector linear_2")
    v("ttnn.to_layout", V + "projector.py:29", r, [T([1, 1, L, 6144]), LAY("ROW_MAJOR")], {}, [RM([1, 1, L, 6144])])
    v(
        "ttnn.reshape",
        V + "projector.py:31",
        r,
        [RM([1, 1, L, 6144]), LIT([1, 1, L // 4, 24576])],
        {},
        [RM([1, 1, L // 4, 24576])],
    )
    v(
        "ttnn.to_layout",
        V + "projector.py:32",
        r,
        [RM([1, 1, L // 4, 24576]), LAY("TILE")],
        {},
        [T([1, 1, L // 4, 24576])],
    )
    linear(r, L // 4, 24576, 6144, True, act=True, note="; projector merge_linear_1")
    linear(r, L // 4, 6144, 6144, True, note="; projector merge_linear_2")


GRIDS = {"h16w16": 256, "h36w36": 1296}
for gid, L in GRIDS.items():
    t = f"[{gid}-1x1]"
    r = [U + "test_vision_attention_vs_ref.py::test_vision_attention_vs_ref" + t]
    attention(r, L, "dram", DRAM, DRAM)
    r = [U + "test_vision_block_vs_ref.py::test_vision_block_vs_ref" + t]
    block(r, L, "dram", DRAM, DRAM)
    r = [U + "test_vision_layernorm_vs_ref.py::test_vision_layernorm_vs_ref" + t]
    layernorm(r, L)
    r = [U + f"test_vision_mlp_vs_ref.py::test_vision_mlp_vs_ref[separate_gelu-{gid}-1x1]"]
    mlp(r, L, "dram", DRAM)
    r = [U + "test_vision_patch_embed_vs_ref.py::test_vision_patch_embed_vs_ref" + t]
    linear(r, L, 1176, 1280, False, note="; patch_embed")
    r = [U + "test_vision_projector_vs_ref.py::test_vision_projector_vs_ref" + t]
    projector(r, L)
    r = [U + "test_vision_tower_vs_ref.py::test_vision_tower_vs_ref" + t]
    for _ in range(2):
        tower(r, L, "l1", 2)
    projector(r, L)
    r = [U + "test_vision_tower_vs_ref.py::test_vision_tower_l1_vs_dram" + t]
    for mode in ("dram", "l1", "l1_interleaved"):
        tower(r, L, mode, 3)
    r = [U + "test_vision_encoder_vs_ref.py::test_vision_encoder_vs_ref" + t]
    tower(r, L, "l1", 2)
    projector(r, L)
    v(
        "ttnn.to_layout",
        P + "multimodal/encoder.py:166",
        r,
        [T([1, 1, L // 4, 6144]), LAY("ROW_MAJOR")],
        {},
        [RM([1, 1, L // 4, 6144])],
        notes="encoder output untilized on chip",
    )
    v(
        "ttnn.reshape",
        P + "multimodal/encoder.py:168",
        r,
        [RM([1, 1, L // 4, 6144]), LIT([L // 4, 6144])],
        {},
        [RM([L // 4, 6144])],
    )
r = [U + "test_vision_tower_vs_ref.py::test_vision_tower_new_grid_on_cached_programs[1x1]"]
for _ in range(4):
    tower(r, 256, "l1", 2)
for tid in ("test_vision_encoder_load_and_encode[1x1]", "test_vision_media_load_and_encode[1x1]"):
    r = [U + "test_vision_encoder_vs_ref.py::" + tid]
    tower(r, 256, "l1", 2)
    projector(r, 256)
    v(
        "ttnn.to_layout",
        P + "multimodal/encoder.py:166",
        r,
        [T([1, 1, 64, 6144]), LAY("ROW_MAJOR")],
        {},
        [RM([1, 1, 64, 6144])],
    )
    v("ttnn.reshape", P + "multimodal/encoder.py:168", r, [RM([1, 1, 64, 6144]), LIT([64, 6144])], {}, [RM([64, 6144])])
