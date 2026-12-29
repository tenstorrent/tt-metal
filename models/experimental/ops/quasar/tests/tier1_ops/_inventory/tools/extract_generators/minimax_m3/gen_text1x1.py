# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from lib import *

P = "models/demos/minimax_m3/"
U = P + "tests/unit/"
OPS = P + "tt/attention/operations.py"
PRE = P + "tt/attention/prefill.py"
TRANS = T([1, 1, 32, 32])


def rope_getitem(reached, rows, maxpos, mesh=(1, 1), skus=("bh_p150",), src=None):
    rec(
        "ttnn.Tensor.__getitem__",
        src or (U + "test_attention_vs_ref.py:171"),
        reached,
        [T([1, 1, maxpos, 64]), SL([0, 1, 1], [0, 1, 1], [0, rows, 1], [0, 64, 1])],
        {},
        [T([1, 1, rows, 64])],
        mesh=mesh,
        skus=skus,
        notes=f"rope_setup.cos/sin_matrix_prefill[:, :, :{rows}, :]; table rows = max_position_embeddings={maxpos} (RotarySetup/get_rot_mats, TILE bf16 DRAM); x2 (cos, sin)",
    )


def partial_rope(reached, heads, rows, mesh=(1, 1), skus=("bh_p150",), rope_rows=None, note=""):
    rope_rows = rope_rows or rows
    x = T([1, heads, rows, 128])
    half = T([1, heads, rows, 64])
    rec(
        "ttnn.slice",
        OPS + ":107",
        reached,
        [x, L([0, 0, 0, 0]), L([1, heads, rows, 64])],
        {},
        [half],
        mesh=mesh,
        skus=skus,
        notes="apply_rope partial rotary: rotated half [..., :64]" + note,
    )
    rec(
        "ttnn.slice",
        OPS + ":108",
        reached,
        [x, L([0, 0, 0, 64]), L([1, heads, rows, 128])],
        {},
        [half],
        mesh=mesh,
        skus=skus,
        notes="apply_rope partial rotary: pass-through half [..., 64:]" + note,
    )
    rec(
        "ttnn.experimental.rotary_embedding_llama",
        OPS + ":98",
        reached,
        [half, T([1, 1, rope_rows, 64]), T([1, 1, rope_rows, 64]), TRANS],
        {"is_decode_mode": L(False)},
        [half],
        mesh=mesh,
        skus=skus,
        notes="prefill trans mat = get_rot_transformation_mat -> 32x32 tile (DRAM)" + note,
    )
    rec(
        "ttnn.concat",
        OPS + ":110",
        reached,
        [TL(half, half)],
        {"dim": L(-1)},
        [x],
        mesh=mesh,
        skus=skus,
        notes="apply_rope re-join" + note,
    )


def dense_attention_tp1(reached, S, maxpos, src_extra=""):
    """attention_forward, dense, TP=1, no cache, no SP (single card)."""
    rec(
        "ttnn.linear",
        OPS + ":26",
        reached,
        [T([1, 1, S, 6144]), T([1, 1, 6144, 9216], "BFLOAT8_B")],
        {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
        [T([1, 1, S, 9216])],
        notes="QKV proj; wqkv = cat(q 8192, k 512, v 512) bf8 DRAM; M3 variant -> precise matmuls off -> compute_kernel_config=None; program config auto",
    )
    rec(
        "ttnn.experimental.nlp_create_qkv_heads",
        OPS + ":46",
        reached,
        [T([1, 1, S, 9216])],
        {"num_heads": L(64), "num_kv_heads": L(4), "transpose_k_heads": L(False), "memory_config": M()},
        [T([1, 64, S, 128]), T([1, 4, S, 128]), T([1, 4, S, 128])],
    )
    for h in (64, 4):
        rec(
            "ttnn.rms_norm",
            OPS + ":126",
            reached,
            [T([1, h, S, 128])],
            {"weight": RM([1, 1, 4, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
            [T([1, h, S, 128])],
            notes="per-head QK-norm (gemma gain folded, [1,1,head_dim/32,32] RM bf16); precise norms off -> None",
        )
        partial_rope(reached, h, S)
    rec(
        "ttnn.transformer.scaled_dot_product_attention",
        PRE + ":363",
        reached,
        [T([1, 64, S, 128]), T([1, 4, S, 128]), T([1, 4, S, 128])],
        {
            "is_causal": L(True),
            "program_config": CFG(
                "SDPAProgramConfig",
                compute_with_storage_grid_size=[8, 8],
                exp_approx_mode=False,
                q_chunk_size=32 if S < 2048 else 256,
                k_chunk_size=32 if S < 2048 else 256,
            ),
            "compute_kernel_config": SDPA_KCFG,
        },
        [T([1, 64, S, 128])],
        notes="dense layer, non-SP: MiniMaxM3AttentionProgramConfig small chunks (seq < 2048)",
    )
    rec(
        "ttnn.experimental.nlp_concat_heads",
        OPS + ":141",
        reached,
        [T([1, 64, S, 128])],
        {"memory_config": M()},
        [T([1, 1, S, 8192])],
    )
    rec(
        "ttnn.typecast",
        OPS + ":160",
        reached,
        [T([1, 1, S, 8192]), D("BFLOAT8_B")],
        {},
        [T([1, 1, S, 8192], "BFLOAT8_B")],
        notes="o_proj input cast to bf8 (precise matmuls off)",
    )
    rec(
        "ttnn.matmul",
        OPS + ":161",
        reached,
        [T([1, 1, S, 8192], "BFLOAT8_B"), T([8192, 6144], "BFLOAT8_B")],
        {"dtype": D("BFLOAT16")},
        [T([1, 1, S, 6144])],
        notes="o_proj; weight 2-D [8192,6144] bf8 (as_tensor of transposed HF weight, no unsqueeze); TP=1 -> no CCL",
    )


r_rope = [U + "test_attention_ops.py::test_partial_rope_wrapper[s128-1x1]"]
rope_getitem(r_rope, 128, 4096, src=U + "test_attention_ops.py:50")
partial_rope(
    r_rope,
    8,
    128,
    note="; test also calls the same slice + rotary_embedding_llama directly (test_attention_ops.py:73-74)",
)

r_attn = [U + "test_attention_vs_ref.py::test_attention_prefill_vs_ref[s128-1x1]"]
r_dec = [U + "test_decoder_layer_vs_ref.py::test_dense_decoder_layer_vs_ref[s128-1x1]"]
rope_getitem(r_attn, 128, 128)
rope_getitem(r_dec, 128, 128, src=U + "test_decoder_layer_vs_ref.py:158")
dense_attention_tp1(r_attn + r_dec, 128, 128)

# decoder layer: norms + residual adds + dense MLP
LAY_ = P + "tt/layer.py"
rec(
    "ttnn.rms_norm",
    P + "tt/rms_norm.py:149",
    r_dec + [U + "test_norm_vs_ref.py::test_rms_norm_vs_ref[h6144-1x1]"],
    [T([1, 1, 128, 6144])],
    {"weight": RM([1, 1, 192, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
    [T([1, 1, 128, 6144])],
    notes="RMSNorm single-pass (replicated residual at TP=1); gemma-folded gain [1,1,192,32] RM bf16 DRAM; x2 in decoder layer (input + post-attn norm)",
)
rec(
    "ttnn.add",
    LAY_ + ":27",
    r_dec,
    [T([1, 1, 128, 6144]), T([1, 1, 128, 6144])],
    {"output_tensor": T([1, 1, 128, 6144])},
    [T([1, 1, 128, 6144])],
    notes="add_residual (delta bf16 -> in place into delta); x2 (attn + mlp residual)",
)
DM = P + "tt/dense_mlp.py"


def dense_mlp_tp1(reached, S):
    for ln in (104, 105):
        rec(
            "ttnn.linear",
            DM + f":{ln}",
            reached,
            [T([1, 1, S, 6144]), T([1, 1, 6144, 12288])],
            {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
            [T([1, 1, S, 12288])],
            notes="dense MLP gate/up proj (bf16 weights, DenseMLP weight_dtype default bf16); precise off -> None; x2 (gate, up)",
        )
    rec(
        "ttnn.multiply",
        P + "tt/moe/activation.py:76",
        reached,
        [T([1, 1, S, 12288]), T([1, 1, S, 12288])],
        {"input_tensor_a_activations": UP_SPANS, "input_tensor_b_activations": GATE_SPANS},
        [T([1, 1, S, 12288])],
        notes="fused clamped swigluoai: multiply(up, gate) with activation spans (UnaryWithParam lists)",
    )
    rec(
        "ttnn.linear",
        DM + ":109",
        reached,
        [T([1, 1, S, 12288]), T([1, 1, 12288, 6144])],
        {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
        [T([1, 1, S, 6144])],
        notes="dense MLP down proj; TP=1 -> no CCL",
    )


dense_mlp_tp1(r_dec + [U + "test_dense_mlp_vs_ref.py::test_dense_mlp_vs_ref[s128-1x1]"], 128)

# norm tests
NR = P + "tt/rms_norm.py:149"
rec(
    "ttnn.rms_norm",
    NR,
    [U + "test_norm_vs_ref.py::test_rms_norm_vs_ref[h128-1x1]"],
    [T([1, 1, 128, 128])],
    {"weight": RM([1, 1, 4, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
    [T([1, 1, 128, 128])],
)
rec(
    "ttnn.rms_norm",
    NR,
    [U + "test_norm_vs_ref.py::test_rms_norm_vs_ref[m32-1x1]"],
    [T([1, 1, 32, 6144])],
    {"weight": RM([1, 1, 192, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
    [T([1, 1, 32, 6144])],
)
rec(
    "ttnn.rms_norm",
    NR,
    [U + "test_norm_vs_ref.py::test_rms_norm_fp32_statistics[1x1]"],
    [T([1, 1, 1024, 6144])],
    {"weight": T([1, 1, 1, 6144]), "epsilon": L(1e-6), "compute_kernel_config": NORM_PRECISE},
    [T([1, 1, 1024, 6144])],
    notes="M3_PRECISE_NORMS=1 monkeypatched -> gain re-laid as TILE [1,1,1,6144] replicated; HiFi4 fp32 DEST",
)

# qk norm test
for g in ("gemma", "plain"):
    for hid, h in (("q64", 64), ("k4", 4)):
        rec(
            "ttnn.rms_norm",
            OPS + ":126",
            [U + f"test_qk_norm_vs_ref.py::test_qk_norm_per_head_vs_ref[{hid}-{g}-1x1]"],
            [T([1, h, 128, 128])],
            {"weight": RM([1, 1, 4, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
            [T([1, h, 128, 128])],
        )

# swiglu tests
ACT = P + "tt/moe/activation.py"


def swiglu_chain(reached, m, w):
    t = T([1, 1, m, w])
    rec("ttnn.clamp", ACT + ":86", reached, [t], {"min": L(None), "max": L(7.0), "output_tensor": t}, [t])
    rec("ttnn.clamp", ACT + ":87", reached, [t], {"min": L(-7.0), "max": L(7.0), "output_tensor": t}, [t])
    rec("ttnn.multiply", ACT + ":90", reached, [t, L(1.702)], {}, [t], notes="ttnn.mul(gate, alpha)")
    rec("ttnn.sigmoid", ACT + ":91", reached, [t], {}, [t])
    rec(
        "ttnn.multiply",
        ACT + ":93; " + ACT + ":98",
        reached,
        [t, t],
        {"output_tensor": t},
        [t],
        notes="ttnn.mul(gate, sigmoid, output_tensor=gate) and ttnn.mul(up, glu, output_tensor=up)",
    )
    rec("ttnn.add", ACT + ":97", reached, [t, L(1)], {"output_tensor": t}, [t])


def swiglu_fused(reached, m, w):
    rec(
        "ttnn.multiply",
        ACT + ":76",
        reached,
        [T([1, 1, m, w]), T([1, 1, m, w])],
        {"input_tensor_a_activations": UP_SPANS, "input_tensor_b_activations": GATE_SPANS},
        [T([1, 1, m, w])],
        notes="fused clamped swigluoai: multiply(up, gate) with activation spans",
    )


for pid, (m, w) in {"i3072": (128, 3072), "i12288": (128, 12288), "m32": (32, 3072)}.items():
    swiglu_chain([U + f"test_swiglu_vs_ref.py::test_swiglu_vs_ref[{pid}-a1.702_l7-1x1]"], m, w)
for pid, (m, w) in {"shared640x768": (640, 768), "i3072": (128, 3072), "m32": (32, 3072)}.items():
    r = [U + f"test_swiglu_vs_ref.py::test_swiglu_fused_vs_chain[{pid}-a1.702_l7-1x1]"]
    swiglu_fused(r, m, w)
    swiglu_chain(r, m, w)

# msa prefill
rm = [U + "test_msa_prefill_vs_ref.py::test_msa_prefill[chunk640_ctx5120-1x1]"]
rec(
    "ttnn.experimental.indexer_score_msa",
    U + "test_msa_prefill_vs_ref.py:62",
    rm,
    [T([1, 1, 640, 128]), T([1, 1, 5120, 128])],
    {
        "chunk_start_idx": L(4480),
        "scale": L(128**-0.5),
        "num_groups": L(1),
        "block_size": L(128),
        "program_config": CFG("IndexerScoreProgramConfig", q_chunk_size=64, k_chunk_size=1024, head_group_size=0),
    },
    [T([1, 1, 640, 40])],
    conf="inferred",
    notes="test-built inputs (from_torch TILE bf16 DRAM); output block scores [1,groups,S,T/128] (dtype assumed bf16)",
)
rec(
    "ttnn.transformer.sparse_sdpa_msa",
    U + "test_msa_prefill_vs_ref.py:75",
    rm,
    [RM([1, 16, 640, 128]), T([1, 1, 5120, 128]), T([1, 1, 5120, 128]), RM([1, 1, 640, 16], "UINT32")],
    {"scale": L(128**-0.5), "block_size": L(128)},
    [T([1, 16, 640, 128])],
    conf="inferred",
    notes="q ROW_MAJOR bf16, block ids host top-16 uint32 RM; output layout/head padding not derivable (test slices [:, :16])",
)
