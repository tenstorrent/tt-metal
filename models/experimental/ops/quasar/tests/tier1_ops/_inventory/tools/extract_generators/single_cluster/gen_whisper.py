# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, copy

OUT = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/whisper.json"
F = "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py"
G = "models/demos/audio/whisper/tt/whisper_generator.py"
D = "models/demos/audio/whisper/demo/demo.py"
TM = "models/demos/audio/whisper/tests/test_whisper_modules.py"
DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}
HD, NH, DM, FF, V, MEL = 64, 20, 1280, 5120, 51866, 128
GRIDS = {"wh_n150": (8, 8), "bh_p150": (11, 10)}


def T(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": copy.deepcopy(mem)}


def M(mem):
    d = copy.deepcopy(mem)
    d["k"] = "mem"
    return d


def lit(v):
    return {"k": "lit", "v": v}


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


S = {"sku": None, "reach": [], "phase": "", "conf": "resolved", "note": ""}
recs = []


def emit(op, src, args, kwargs=None, outs=None, conf=None, notes="", count=None):
    r = {
        "op": op,
        "source": src,
        "reached_from": list(S["reach"]),
        "models": ["whisper"],
        "phase": S["phase"],
        "mesh": {"shape": [1, 1], "skus": [S["sku"]]},
        "multi_device": False,
        "args": args,
        "kwargs": kwargs or {},
        "outs": outs or [],
        "confidence": conf or S["conf"],
        "notes": "; ".join(x for x in [notes, S["note"]] if x),
    }
    if count:
        r["count_hint"] = count
    recs.append(r)


def grid():
    x, y = GRIDS[S["sku"]]
    return {"k": "cfg", "kind": "CoreGrid", "fields": {"x": x, "y": y}}


def gridt():
    return list(GRIDS[S["sku"]])


HIFI4 = cfg("WormholeComputeKernelConfig", math_fidelity="HiFi4")
FFN_CKC = cfg(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi2",
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=True,
)


def sdpa_pc(approx):
    return cfg(
        "SDPAProgramConfig",
        compute_with_storage_grid_size=gridt(),
        q_chunk_size=256,
        k_chunk_size=256,
        exp_approx_mode=approx,
    )


SDPA_CKC = cfg(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi2",
    math_approx_mode=True,
    fp32_dest_acc_en=False,
    packer_l1_acc=True,
)
DEC_CKC = cfg(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi2",
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
)
CONV_CKC = cfg("WormholeComputeKernelConfig", math_fidelity="LoFi", fp32_dest_acc_en=False, packer_l1_acc=False)


def W(k, n):
    return T([k, n])


def Bias(n):
    return T([1, n])


def unsq(shape3, mem, dtype="BFLOAT16"):
    emit(
        "ttnn.unsqueeze",
        f"{F}:43",
        [T(shape3, dtype, mem=mem), lit(1)],
        outs=[T([shape3[0], 1] + shape3[1:], dtype, mem=mem)],
    )


def to_mem(shape, dtype, src_mem, dst_mem, src):
    emit("ttnn.to_memory_config", src, [T(shape, dtype, mem=src_mem), M(dst_mem)], outs=[T(shape, dtype, mem=dst_mem)])


def ln(shape, mem, src, explicit_dram=False, layout_note=""):
    kw = {"weight": T([1, DM]), "bias": T([1, DM]), "compute_kernel_config": HIFI4}
    outm = mem
    if explicit_dram:
        kw["memory_config"] = M(DRAM)
        outm = DRAM
    emit("ttnn.layer_norm", src, [T(shape, mem=mem)], kw, [T(shape, mem=outm)], notes=layout_note)
    return outm


def add(a, b, src, notes=""):
    emit(
        "ttnn.add",
        src,
        [a, b],
        outs=[T(a["shape"] if len(a["shape"]) >= len(b["shape"]) else b["shape"], a["dtype"], mem=a["mem"])],
        notes=notes,
    )


def lofi_linear(shape_in, dtype, in_mem, n_out, src_lin, k=DM):
    # _linear_lofi_l1_roundtrip
    to_mem(shape_in, dtype, in_mem, L1, f"{F}:202")
    out_shape = shape_in[:-1] + [n_out]
    emit(
        "ttnn.linear",
        f"{F}:203; " + src_lin,
        [T(shape_in, dtype, mem=L1), W(k, n_out)],
        {"bias": Bias(n_out), "core_grid": grid(), "memory_config": M(L1), "compute_kernel_config": FFN_CKC},
        [T(out_shape, dtype, mem=L1)],
        notes="output dtype follows input (no dtype kwarg)",
    )
    to_mem(out_shape, dtype, L1, DRAM, f"{F}:211")
    return out_shape


def ffn(shape, in_mem):
    to_mem(shape, "BFLOAT16", in_mem, L1, f"{F}:190")
    s1 = shape[:-1] + [FF]
    emit(
        "ttnn.linear",
        f"{F}:191",
        [T(shape, mem=L1), W(DM, FF)],
        {
            "bias": Bias(FF),
            "activation": lit("gelu"),
            "core_grid": grid(),
            "memory_config": M(L1),
            "compute_kernel_config": FFN_CKC,
        },
        [T(s1, mem=L1)],
    )
    emit(
        "ttnn.linear",
        f"{F}:192",
        [T(s1, mem=L1), W(FF, DM)],
        {"bias": Bias(DM), "core_grid": grid(), "memory_config": M(L1), "compute_kernel_config": FFN_CKC},
        [T(shape, mem=L1)],
    )
    to_mem(shape, "BFLOAT16", L1, DRAM, f"{F}:194")


def fused_qkv(B, Sq, in_mem, dtype, decode):
    shp = [B, 1, Sq, DM]
    kw = {"bias": Bias(3 * DM), "core_grid": grid(), "memory_config": M(L1), "dtype": {"k": "dtype", "v": dtype}}
    if decode:
        kw["compute_kernel_config"] = FFN_CKC
    o = [B, 1, Sq, 3 * DM]
    emit("ttnn.linear", f"{F}:477", [T(shp, mem=in_mem), W(DM, 3 * DM)], kw, [T(o, dtype, mem=L1)])
    to_mem(o, dtype, L1, DRAM, f"{F}:483")
    return o


def create_heads(B, Sq, dtype, transpose_k):
    o = [B, 1, Sq, 3 * DM]
    kout = [B, NH, HD, Sq] if transpose_k else [B, NH, Sq, HD]
    emit(
        "ttnn.experimental.nlp_create_qkv_heads",
        f"{F}:490",
        [T(o, dtype)],
        {
            "num_heads": lit(NH),
            "num_kv_heads": lit(NH),
            "transpose_k_heads": lit(transpose_k),
            "memory_config": M(DRAM),
        },
        [T([B, NH, Sq, HD], dtype), T(kout, dtype), T([B, NH, Sq, HD], dtype)],
    )


def concat_heads_outproj(B, Sq, dtype):
    emit("ttnn.experimental.nlp_concat_heads", f"{F}:576", [T([B, NH, Sq, HD], dtype)], outs=[T([B, 1, Sq, DM], dtype)])
    lofi_linear([B, 1, Sq, DM], dtype, DRAM, DM, f"{F}:577")


def self_attn_matmul(B, Sq, in_mem, mask):
    fused_qkv(B, Sq, in_mem, "BFLOAT16", True)
    create_heads(B, Sq, "BFLOAT16", True)
    q = T([B, NH, Sq, HD])
    emit(
        "ttnn.multiply",
        f"{F}:386",
        [q, lit(HD**-0.5)],
        outs=[q],
        notes="`query_states *= scaling` (python in-place falls back to ttnn.multiply)",
    )
    emit(
        "ttnn.matmul",
        f"{F}:388",
        [q, T([B, NH, HD, Sq])],
        outs=[T([B, NH, Sq, Sq])],
        notes="q @ k^T (K pre-transposed by nlp_create_qkv_heads)",
    )
    if mask:
        add(
            T([B, NH, Sq, Sq]),
            T([B, NH, Sq, Sq]),
            f"{F}:391",
            notes="attn_weights + mask (mask expanded to 20 heads on host)",
        )
    emit(
        "ttnn.softmax",
        f"{F}:393",
        [T([B, NH, Sq, Sq])],
        {"dim": lit(-1), "memory_config": M(DRAM)},
        [T([B, NH, Sq, Sq])],
    )
    emit("ttnn.matmul", f"{F}:397", [T([B, NH, Sq, Sq]), T([B, NH, Sq, HD])], outs=[T([B, NH, Sq, HD])])
    concat_heads_outproj(B, Sq, "BFLOAT16")


def self_attn_encoder(B):
    Sq = 1500
    fused_qkv(B, Sq, DRAM, "BFLOAT8_B", False)
    create_heads(B, Sq, "BFLOAT8_B", False)
    q = T([B, NH, Sq, HD], "BFLOAT8_B")
    emit(
        "ttnn.transformer.scaled_dot_product_attention",
        f"{F}:372",
        [q, q, q],
        {
            "scale": lit(0.125),
            "attn_mask": lit(None),
            "is_causal": lit(False),
            "program_config": sdpa_pc(True),
            "compute_kernel_config": SDPA_CKC,
            "memory_config": M(DRAM),
        },
        [T([B, NH, Sq, HD], "BFLOAT8_B")],
        notes="compute_kernel_config via init_device_compute_kernel_config; output dtype assumed = q dtype (bf8)",
        conf="inferred",
    )
    concat_heads_outproj(B, Sq, "BFLOAT8_B")


def self_attn_kv_decode(B, in_mem):
    fused_qkv(B, 1, in_mem, "BFLOAT16", True)
    create_heads(B, 1, "BFLOAT16", False)
    for _ in range(3):
        emit(
            "ttnn.transpose",
            f"{F}:528; {F}:530; {F}:532",
            [T([B, NH, 1, HD]), lit(0), lit(2)],
            outs=[T([1, NH, B, HD])],
        )
        emit(
            "ttnn.transpose",
            f"{F}:529; {F}:531; {F}:533",
            [T([1, NH, B, HD]), lit(1), lit(2)],
            outs=[T([1, B, NH, HD])],
        )
    shard = {
        "layout": "HEIGHT_SHARDED",
        "buffer": "L1",
        "shard": {"grid": [[0, 0, B - 1, 0]], "shape": [32, HD], "orientation": "ROW_MAJOR"},
    }
    emit(
        "ttnn.interleaved_to_sharded",
        f"{F}:536; {F}:537; {F}:538",
        [T([1, B, NH, HD]), M(shard)],
        outs=[T([1, B, NH, HD], mem=shard)],
        notes="x3 (q,k,v); num_cores_to_corerangeset(B, grid, row_wise) -> B cores in row 0; shard (nearest_32(20)=32, 64)",
    )
    pos = T([B], "INT32", "ROW_MAJOR")
    cache = T([B, NH, 512, HD], "BFLOAT8_B")
    emit(
        "ttnn.experimental.paged_update_cache",
        f"{F}:541; {F}:544",
        [cache, T([1, B, NH, HD], mem=shard)],
        {"update_idxs_tensor": pos, "page_table": lit(None)},
        [],
        notes="x2 (k,v); self-attn cache max_seq_len=512",
    )
    emit(
        "ttnn.transformer.scaled_dot_product_attention_decode",
        f"{F}:548",
        [T([1, B, NH, HD], mem=shard), cache, cache],
        {
            "cur_pos_tensor": pos,
            "scale": lit(0.125),
            "program_config": cfg(
                "SDPAProgramConfig",
                compute_with_storage_grid_size=gridt(),
                exp_approx_mode=False,
                q_chunk_size=256,
                k_chunk_size=256,
            ),
            "compute_kernel_config": DEC_CKC,
            "memory_config": M(DRAM),
        },
        [T([1, B, NH, HD])],
    )
    emit("ttnn.transpose", f"{F}:560", [T([1, B, NH, HD]), lit(1), lit(2)], outs=[T([1, NH, B, HD])])
    emit("ttnn.transpose", f"{F}:561", [T([1, NH, B, HD]), lit(0), lit(2)], outs=[T([B, NH, 1, HD])])
    concat_heads_outproj(B, 1, "BFLOAT16")


def self_attn_prefill_kv(B, P, in_mem, pconf):
    fused_qkv(B, P, in_mem, "BFLOAT16", True)
    create_heads(B, P, "BFLOAT16", False)
    q = T([B, NH, P, HD])
    emit(
        "ttnn.transformer.scaled_dot_product_attention",
        f"{F}:504",
        [q, q, q],
        {
            "scale": lit(0.125),
            "attn_mask": lit(None),
            "is_causal": lit(True),
            "program_config": sdpa_pc(True),
            "compute_kernel_config": SDPA_CKC,
            "memory_config": M(DRAM),
        },
        [q],
        conf=pconf,
    )
    emit(
        "ttnn.typecast",
        f"{F}:281; {F}:282",
        [q],
        {"dtype": {"k": "dtype", "v": "BFLOAT8_B"}, "memory_config": M(DRAM)},
        [T([B, NH, P, HD], "BFLOAT8_B")],
        conf=pconf,
        notes="x2 (k,v)",
    )
    emit(
        "ttnn.experimental.slice_write",
        f"{F}:283; {F}:284",
        [
            T([B, NH, P, HD], "BFLOAT8_B"),
            T([B, NH, 512, HD], "BFLOAT8_B"),
            lit([0, 0, 0, 0]),
            lit([B, NH, P, HD]),
            lit([1, 1, 1, 1]),
        ],
        conf=pconf,
        notes="x2 (k,v) into self-attn KV cache",
    )
    concat_heads_outproj(B, P, "BFLOAT16")


def calc_kv(B, enc3d, enc_mem, Senc):
    shp = [B, Senc, DM] if enc3d else [B, 1, Senc, DM]
    to_mem(shp, "BFLOAT16", enc_mem, L1, f"{F}:136")
    o = shp[:-1] + [2 * DM]
    emit(
        "ttnn.linear",
        f"{F}:137",
        [T(shp, mem=L1), W(DM, 2 * DM)],
        {"bias": Bias(2 * DM), "core_grid": grid(), "memory_config": M(L1)},
        [T(o, mem=L1)],
    )
    to_mem(o, "BFLOAT16", L1, DRAM, f"{F}:145")
    if enc3d:
        unsq(o, DRAM)
    o4 = [B, 1, Senc, 2 * DM]
    for lo, hi, ln_ in ((0, DM, 147), (DM, 2 * DM, 148)):
        emit(
            "ttnn.Tensor.__getitem__",
            f"{F}:{ln_}",
            [T(o4), {"k": "slices", "v": [[0, B, 1], [0, 1, 1], [0, Senc, 1], [lo, hi, 1]]}],
            outs=[T([B, 1, Senc, DM])],
        )
    emit(
        "ttnn.experimental.nlp_create_qkv_heads",
        f"{F}:153; {F}:160",
        [T([B, 1, Senc, DM])],
        {"memory_config": M(DRAM), "num_heads": lit(NH), "num_kv_heads": lit(0)},
        [T([B, NH, Senc, HD])],
        notes="x2 (K and V separately); [0] used",
    )


def cross_attn(B, Sq, in_mem, enc3d, enc_mem, Senc, cache_mode):
    lofi_linear([B, 1, Sq, DM], "BFLOAT16", in_mem, DM, f"{F}:434")
    emit("ttnn.transpose", f"{F}:435", [T([B, 1, Sq, DM]), lit(1), lit(2)], outs=[T([B, Sq, 1, DM])])
    emit("ttnn.reshape", f"{F}:436", [T([B, Sq, 1, DM]), lit([B, Sq, NH, HD])], outs=[T([B, Sq, NH, HD])])
    emit("ttnn.transpose", f"{F}:439", [T([B, Sq, NH, HD]), lit(1), lit(2)], outs=[T([B, NH, Sq, HD])])
    if cache_mode != "valid":
        calc_kv(B, enc3d, enc_mem, Senc)
        if cache_mode == "copy":
            emit(
                "ttnn.copy",
                f"{F}:448; {F}:449",
                [T([B, NH, Senc, HD]), T([B, NH, Senc, HD])],
                notes="x2 (K,V) into pre-allocated cross_attn_cache",
            )
    for i in range(3):
        sh = [B, NH, Sq, HD] if i == 0 else [B, NH, Senc, HD]
        to_mem(sh, "BFLOAT16", DRAM, DRAM, f"{F}:{330+i}")
    emit(
        "ttnn.transformer.scaled_dot_product_attention",
        f"{F}:334",
        [T([B, NH, Sq, HD]), T([B, NH, Senc, HD]), T([B, NH, Senc, HD])],
        {
            "scale": lit(0.125),
            "attn_mask": lit(None),
            "is_causal": lit(False),
            "program_config": sdpa_pc(True),
            "compute_kernel_config": SDPA_CKC,
            "memory_config": M(DRAM),
        },
        [T([B, NH, Sq, HD])],
    )
    concat_heads_outproj(B, Sq, "BFLOAT16")


def decoder_layer(B, Sq, mode, hmem, in3d, enc3d, enc_mem, cache_mode, mask=False, pconf=None):
    shp = [B, 1, Sq, DM]
    if in3d:
        unsq([B, Sq, DM], hmem)
    ln(shp, hmem, f"{F}:674")
    if mode == "matmul":
        self_attn_matmul(B, Sq, hmem, mask)
    elif mode == "kv":
        self_attn_kv_decode(B, hmem)
    elif mode == "prefill":
        self_attn_prefill_kv(B, Sq, hmem, pconf)
    add(T(shp, mem=hmem), T(shp), f"{F}:691")
    ln(shp, hmem, f"{F}:695")
    cross_attn(B, Sq, hmem, enc3d, enc_mem, 1500 if Sq is not None else 1500, cache_mode)
    add(T(shp, mem=hmem), T(shp), f"{F}:716")
    ln(shp, hmem, f"{F}:719")
    ffn(shp, hmem)
    add(T(shp, mem=hmem), T(shp), f"{F}:733")


def decoder(B, Sq, mode, hmem, in3d, enc3d, enc_mem, cache_mode, mask=False, pconf=None):
    decoder_layer(B, Sq, mode, hmem, in3d, enc3d, enc_mem, cache_mode, mask, pconf)
    decoder_layer(B, Sq, mode, hmem, False, enc3d, enc_mem, cache_mode, mask, pconf)  # layers >= 1
    ln([B, 1, Sq, DM], hmem, f"{F}:786")


def encoder_layer(B, in3d):
    shp = [B, 1, 1500, DM]
    if in3d:
        unsq([B, 1500, DM], DRAM)
    ln(shp, DRAM, f"{F}:585", explicit_dram=True)
    self_attn_encoder(B)
    add(T(shp), T(shp, "BFLOAT8_B"), f"{F}:597", notes="residual bf16 + attn out bf8 (encoder fused QKV runs in bf8)")
    ln(shp, DRAM, f"{F}:600", explicit_dram=True)
    ffn(shp, DRAM)
    add(T(shp), T(shp), f"{F}:615")


def encoder(B):
    add(T([B, 1500, DM]), T([1500, DM]), f"{F}:621", notes="inputs_embeds + encoder embed_positions (TILE [1500,1280])")
    encoder_layer(B, True)
    encoder_layer(B, False)
    emit(
        "ttnn.layer_norm",
        f"{F}:627",
        [T([B, 1, 1500, DM])],
        {"weight": T([1, DM]), "bias": T([1, DM]), "compute_kernel_config": HIFI4},
        [T([B, 1, 1500, DM])],
    )


def conv_frontend(B):
    emit("ttnn.transpose", f"{F}:859", [T([B, 1, MEL, 3000]), lit(-1), lit(-2)], outs=[T([B, 1, 3000, MEL])])
    emit(
        "ttnn.Tensor.__getitem__",
        f"{F}:872",
        [T([B, 1, 3000, MEL]), {"k": "slices", "v": [[0, 1, 1], [0, 1, 1], [0, 3000, 1]]}],
        outs=[T([1, 1, 3000, MEL])],
        notes="input_features[j:j+1, :, :] per batch element (x B)",
    )
    hs = {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": None}
    host = None
    emit(
        "ttnn.conv1d",
        f"{F}:873",
        [],
        {
            "input_tensor": T([1, 1, 3000, MEL]),
            "weight_tensor": T([DM, MEL, 3], layout="ROW_MAJOR", mem=host),
            "bias_tensor": T([1, 1, 1, DM], layout="ROW_MAJOR", mem=host),
            "in_channels": lit(MEL),
            "out_channels": lit(DM),
            "batch_size": lit(1),
            "input_length": lit(3000),
            "kernel_size": lit(3),
            "stride": lit(1),
            "padding": lit(1),
            "dilation": lit(1),
            "groups": lit(1),
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "conv_config": cfg("Conv1dConfig", weights_dtype="BFLOAT16", shard_layout="HEIGHT_SHARDED"),
            "compute_config": CONV_CKC,
            "return_weights_and_bias": lit(True),
        },
        [T([1, 1, 3000, DM], mem=hs)],
        conf="inferred",
        notes="weights/bias are HOST row-major (mem=null) on the first call, then the device-prepared tensors returned by the previous call; output shard grid auto-chosen (unresolved); compute_config via init_device_compute_kernel_config",
    )
    emit(
        "ttnn.gelu",
        f"{F}:894",
        [T([1, 1, 3000, DM], mem=hs)],
        outs=[T([1, 1, 3000, DM], mem=hs)],
        conf="inferred",
        notes="shard spec from conv1d output (auto)",
    )
    emit(
        "ttnn.sharded_to_interleaved",
        f"{F}:895",
        [T([1, 1, 3000, DM], mem=hs)],
        outs=[T([1, 1, 3000, DM])],
        conf="inferred",
    )
    q = DM // 4
    shx = {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": None}
    emit(
        "ttnn.conv1d",
        f"{F}:899",
        [],
        {
            "input_tensor": T([1, 1, 3000, DM]),
            "weight_tensor": T([q, DM, 3], layout="ROW_MAJOR", mem=host),
            "bias_tensor": T([1, 1, 1, q], layout="ROW_MAJOR", mem=host),
            "in_channels": lit(DM),
            "out_channels": lit(q),
            "batch_size": lit(1),
            "input_length": lit(3000),
            "kernel_size": lit(3),
            "stride": lit(2),
            "padding": lit(1),
            "dilation": lit(1),
            "groups": lit(1),
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_config": CONV_CKC,
            "return_weights_and_bias": lit(True),
        },
        [T([1, 1, 1500, q], mem=shx)],
        conf="inferred",
        count="x4 output-channel splits per batch element",
        notes="conv2 split into 4 x 320 out-channel convs (L1 workaround); no conv_config -> default Conv2dConfig, shard layout auto-selected (output sharding unresolved); weights host RM on first call",
    )
    emit(
        "ttnn.sharded_to_interleaved",
        f"{F}:919",
        [T([1, 1, 1500, q], mem=shx)],
        outs=[T([1, 1, 1500, q])],
        conf="inferred",
    )
    emit(
        "ttnn.concat",
        f"{F}:922",
        [{"k": "tlist", "v": [T([1, 1, 1500, q])] * 4}],
        {"dim": lit(3)},
        [T([1, 1, 1500, DM])],
    )
    emit("ttnn.gelu", f"{F}:923", [T([1, 1, 1500, DM])], outs=[T([1, 1, 1500, DM])])
    emit("ttnn.squeeze", f"{F}:924", [T([1, 1, 1500, DM]), lit(0)], outs=[T([1, 1500, DM])])
    emit("ttnn.concat", f"{F}:927", [{"k": "tlist", "v": [T([1, 1500, DM])] * B}], {"dim": lit(0)}, [T([B, 1500, DM])])


def preprocess_dec(B, Sq, decode_pos):
    emit(
        "ttnn.embedding",
        f"{F}:947",
        [T([B, Sq], "UINT32", "ROW_MAJOR"), T([V, DM], layout="ROW_MAJOR")],
        {"layout": {"k": "layout", "v": "TILE"}, "memory_config": M(DRAM)},
        [T([B, Sq, DM])],
    )
    if decode_pos is None:
        sl, src = [[0, Sq, 1]], f"{F}:960"
    else:
        sl, src = [[decode_pos, decode_pos + 1, 1]], f"{F}:962"
    emit(
        "ttnn.Tensor.__getitem__",
        src,
        [T([448, DM], layout="ROW_MAJOR"), {"k": "slices", "v": sl}],
        outs=[T([Sq, DM], layout="ROW_MAJOR")],
        notes="decoder embed_positions (ROW_MAJOR) row slice"
        + ("; start = decode step i (varies per step)" if decode_pos is not None else ""),
    )
    emit(
        "ttnn.to_layout",
        f"{F}:964",
        [T([Sq, DM], layout="ROW_MAJOR"), {"k": "layout", "v": "TILE"}],
        outs=[T([Sq, DM])],
    )
    add(T([B, Sq, DM]), T([Sq, DM]), f"{F}:965", notes="token embeds + position embeds")


def lm_head(B, Sq, mem, srcs, pconf=None):
    emit("ttnn.squeeze", srcs[0], [T([B, 1, Sq, DM], mem=mem), lit(1)], outs=[T([B, Sq, DM], mem=mem)], conf=pconf)
    emit(
        "ttnn.matmul",
        srcs[1],
        [T([B, Sq, DM], mem=mem), T([DM, V])],
        outs=[T([B, Sq, V])],
        conf=pconf,
        notes="LM head `decoder_output @ ttnn_linear_weight` (proj_out.weight permuted to [1280,51866], vocab not tile-aligned -> padded)",
    )


# ---------------- coverage ----------------
def run():
    for sku in GRIDS:
        S["sku"] = sku
        for B in (1, 2):
            bs = f"bs{B}"
            # test_whisper_attention
            S.update(
                phase="encoder", conf="resolved", note="", reach=[f"{TM}::test_whisper_attention[encoder_attn-{bs}]"]
            )
            unsq([B, 1500, DM], DRAM)
            self_attn_matmul(B, 1500, DRAM, False)
            S.update(phase="decoder_prefill", reach=[f"{TM}::test_whisper_attention[decoder_self_attn-{bs}]"])
            unsq([B, 32, DM], DRAM)
            self_attn_matmul(B, 32, DRAM, True)
            S.update(phase="decode", reach=[f"{TM}::test_whisper_attention[decoder_self_attn_kv_cache-{bs}]"])
            unsq([B, 1, DM], DRAM)
            self_attn_kv_decode(B, DRAM)
            emit("ttnn.plus_one", f"{TM}:230", [T([B], "INT32", "ROW_MAJOR")], count="per decode step")
            S.update(phase="decode", reach=[f"{TM}::test_whisper_attention[decoder_cross_attn-{bs}]"])
            unsq([B, 1, DM], DRAM)
            S["note"] = "test feeds 1-token encoder states [B,1,1280]"
            cross_attn_small(B)
            S["note"] = ""
            # test_encoder_layer
            S.update(phase="encoder", reach=[f"{TM}::test_encoder_layer[{bs}]"])
            encoder_layer(B, True)
            # test_encoder (traced) + test_ttnn_whisper encoder + demo encoder
            S.update(
                phase="encoder_frontend",
                reach=[
                    f"{TM}::test_encoder[{bs}]",
                    f"{TM}::test_ttnn_whisper[{bs}]",
                    f"{D}::test_demo_for_conditional_generation",
                    f"{D}::test_demo_for_conditional_generation_dataset",
                ]
                + ([f"{TM}::test_encoder_conv_frontend_bias"] if B == 1 else []),
            )
            conv_frontend(B)
            S.update(phase="encoder")
            encoder(B)
            S.update(
                reach=[
                    f"{TM}::test_encoder[{bs}]",
                    f"{D}::test_demo_for_conditional_generation",
                    f"{D}::test_demo_for_conditional_generation_dataset",
                ]
            )
            emit(
                "ttnn.copy",
                f"{G}:177; {G}:199; {G}:209",
                [T([B, 1500, DM]), T([B, 1500, DM])],
                notes="copy preprocessed encoder input into persistent trace input buffer",
            )
            S.update(
                reach=[
                    f"{D}::test_demo_for_conditional_generation",
                    f"{D}::test_demo_for_conditional_generation_dataset",
                ]
            )
            emit(
                "ttnn.copy",
                f"{G}:829",
                [T([B, 1, 1500, DM]), T([B, 1, 1500, DM])],
                notes="encoder output -> pre-allocated encoder_hidden_states",
            )
            # test_decoder_layer
            S.update(phase="decoder_prefill", reach=[f"{TM}::test_decoder_layer[32-False-{bs}]"])
            decoder_layer(B, 32, "matmul", DRAM, True, True, DRAM, "none", mask=True)
            S.update(phase="decode", reach=[f"{TM}::test_decoder_layer[1-True-{bs}]"])
            decoder_layer(B, 1, "kv", DRAM, True, True, DRAM, "copy")
            # test_decoder
            S.update(phase="decoder_prefill", reach=[f"{TM}::test_decoder[32-False-{bs}]"])
            preprocess_dec(B, 32, None)
            decoder(B, 32, "matmul", DRAM, True, True, DRAM, "none", mask=True)
            S.update(phase="decode", reach=[f"{TM}::test_decoder[1-True-{bs}]"])
            preprocess_dec(B, 1, None)
            decoder(B, 1, "kv", DRAM, True, True, DRAM, "copy")
            # test_ttnn_whisper decoder (encoder output 4D)
            S.update(phase="decoder_prefill", reach=[f"{TM}::test_ttnn_whisper[32-False-{bs}]"])
            preprocess_dec(B, 32, None)
            decoder(B, 32, "matmul", DRAM, True, False, DRAM, "none", mask=True)
            S.update(phase="decode", reach=[f"{TM}::test_ttnn_whisper[1-True-{bs}]"])
            preprocess_dec(B, 1, None)
            decoder(B, 1, "kv", DRAM, True, False, DRAM, "copy")
            # test_traced_decoder_executor
            S.update(phase="decode", reach=[f"{TM}::test_traced_decoder_executor[{bs}]"])
            preprocess_dec(B, 1, 0)
            decoder(B, 1, "kv", DRAM, True, True, DRAM, "copy")
            to_mem([B, 1, DM], "BFLOAT16", DRAM, L1, f"{TM}:828; {TM}:837")
            emit(
                "ttnn.to_memory_config",
                f"{TM}:782",
                [T([B, 1, DM]), M(L1)],
                {"output_tensor": T([B, 1, DM], mem=L1)},
                [T([B, 1, DM], mem=L1)],
            )
            decoder(B, 1, "kv", L1, True, True, DRAM, "valid")
            emit("ttnn.plus_one", f"{TM}:850", [T([B], "INT32", "ROW_MAJOR")], count="per decode step")
            # demo
            S.update(phase="decoder_prefill", reach=[f"{D}::test_demo_for_conditional_generation"])
            for P in (3, 4):
                preprocess_dec(B, P, None)
                decoder(B, P, "prefill", DRAM, True, False, DRAM, "copy", pconf="resolved")
                lm_head(B, P, DRAM, (f"{G}:1154", f"{G}:1155"))
            S.update(
                phase="decoder_prefill",
                reach=[f"{D}::test_demo_for_conditional_generation_dataset"],
                conf="unresolved",
                note="prompt prefix length P = len(tokenized prompt)+5 (no timestamps) / +4 (timestamps); prompt ~95 BPE tokens -> P~100 assumed",
            )
            if B == 2:
                for P in (99, 100):
                    preprocess_dec(B, P, None)
                    decoder(B, P, "prefill", DRAM, True, False, DRAM, "copy", pconf="unresolved")
                    lm_head(B, P, DRAM, (f"{G}:1154", f"{G}:1155"), pconf="unresolved")
            S.update(conf="resolved", note="")
            reach_demo = [f"{D}::test_demo_for_conditional_generation"] + (
                [f"{D}::test_demo_for_conditional_generation_dataset"] if B == 2 else []
            )
            S.update(phase="decode", reach=reach_demo)
            # untraced first decode step (decode_pos = transcription start) and host-sampling (temperature>0) steps
            preprocess_dec(B, 1, 4)
            decoder(B, 1, "kv", DRAM, True, False, DRAM, "valid")
            lm_head(B, 1, DRAM, (f"{G}:1317", f"{G}:1318"))
            emit("ttnn.plus_one", f"{G}:1335; {G}:548", [T([B], "INT32", "ROW_MAJOR")], count="per decode step")
            emit("ttnn.plus_one", f"{G}:1339; {G}:549", [T([1, 1], "UINT32", "ROW_MAJOR")], count="per decode step")
            # traced on-device-argmax step (temperature 0)
            emit(
                "ttnn.embedding",
                f"{G}:498",
                [T([B, 1], "UINT32", "ROW_MAJOR"), T([V, DM], layout="ROW_MAJOR")],
                {"layout": {"k": "layout", "v": "TILE"}, "memory_config": M(DRAM)},
                [T([B, 1, DM])],
            )
            emit(
                "ttnn.embedding",
                f"{G}:506",
                [T([1, 1], "UINT32", "ROW_MAJOR"), T([448, DM], layout="ROW_MAJOR")],
                {"layout": {"k": "layout", "v": "TILE"}, "memory_config": M(DRAM)},
                [T([1, 1, DM])],
            )
            add(T([B, 1, DM]), T([1, 1, DM]), f"{G}:514")
            to_mem([B, 1, DM], "BFLOAT16", DRAM, L1, f"{G}:517")
            decoder(B, 1, "kv", L1, True, False, DRAM, "valid")
            lm_head(B, 1, L1, (f"{G}:533", f"{G}:534"))
            add(
                T([B, 1, V]),
                T([1, 1, V]),
                f"{G}:538",
                notes="suppress_tokens -inf mask; assumes config.suppress_tokens non-empty (HF whisper configs ship it)",
            )
            emit(
                "ttnn.to_layout",
                f"{G}:541",
                [T([B, 1, V]), {"k": "layout", "v": "ROW_MAJOR"}],
                outs=[T([B, 1, V], layout="ROW_MAJOR")],
            )
            emit(
                "ttnn.argmax",
                f"{G}:544",
                [T([B, 1, V], layout="ROW_MAJOR")],
                {"dim": lit(-1)},
                [T([B, 1], "UINT32", "ROW_MAJOR")],
            )
            emit(
                "ttnn.copy",
                f"{G}:545",
                [T([B, 1], "UINT32", "ROW_MAJOR"), T([B, 1], "UINT32", "ROW_MAJOR")],
                notes="argmax -> token feedback buffer",
            )
        # setup (once per demo)
        S.update(
            phase="setup",
            reach=[f"{D}::test_demo_for_conditional_generation", f"{D}::test_demo_for_conditional_generation_dataset"],
            conf="resolved",
            note="",
        )
        emit(
            "ttnn.permute",
            f"{D}:119",
            [T([V, DM]), lit([1, 0])],
            outs=[T([DM, V])],
            notes="LM head weight transpose at load",
        )
        emit(
            "ttnn.to_layout",
            f"{D}:120",
            [T([DM, V]), {"k": "layout", "v": "TILE"}],
            outs=[T([DM, V])],
            notes="already TILE (no-op call)",
        )


def cross_attn_small(B):
    # test_whisper_attention decoder_cross_attn: hidden [B,1,1280] 3D, encoder states [B,1,1280] 3D, no cache, is_decode False
    cross_attn(B, 1, DRAM, True, DRAM, 1, "none")


# patch cross_attn to take Senc properly in decoder_layer (always 1500 there)
run()

# collapse
merged = {}
order = []
for r in recs:
    key = (r["op"], json.dumps(r["args"], sort_keys=True), json.dumps(r["kwargs"], sort_keys=True))
    if key not in merged:
        merged[key] = r
        order.append(key)
        continue
    m = merged[key]
    for f in ("reached_from",):
        for x in r[f]:
            if x not in m[f]:
                m[f].append(x)
    for x in r["mesh"]["skus"]:
        if x not in m["mesh"]["skus"]:
            m["mesh"]["skus"].append(x)
    srcs = m["source"].split("; ")
    for s in r["source"].split("; "):
        if s not in srcs:
            srcs.append(s)
    m["source"] = "; ".join(srcs)
    if r["phase"] not in m["phase"].split("/"):
        m["phase"] += "/" + r["phase"]
    rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
    if rank[r["confidence"]] > rank[m["confidence"]]:
        m["confidence"] = r["confidence"]
    for n in r["notes"].split("; "):
        if n and n not in m["notes"]:
            m["notes"] = (m["notes"] + "; " + n) if m["notes"] else n
    if "count_hint" in r and "count_hint" not in m:
        m["count_hint"] = r["count_hint"]
records = [merged[k] for k in order]
for r in records:
    if r["op"] in ("ttnn.linear",) or r["op"].startswith("ttnn.transformer.scaled_dot_product_attention"):
        r["notes"] = (
            (r["notes"] + "; ") if r["notes"] else ""
        ) + "grid-dependent: WH n150 8x8, BH p150 compute grid assumed 11x10 (13x10 on un-harvested p150)"
        if r["confidence"] == "resolved" and "bh_p150" in r["mesh"]["skus"]:
            r["confidence"] = "inferred"

notes = (
    "Model: distil-whisper/distil-large-v3 for unit tests (d_model 1280, 20 heads x 64, ffn 5120, 32 enc / 2 dec layers, 128 mel, vocab 51866); "
    "demo also runs openai/whisper-large-v3 (same per-layer shapes, 32 dec layers) -> identical signatures, only counts differ. "
    "Mesh: CI=true and 1 device -> mesh_device=[1] (1x1) on wh_n150 and bh_p150. batch_size_per_device in {1,2} everywhere (demo run_both_batch_sizes runs both). "
    "COVERED: test_whisper_modules.py all tests (test_whisper_attention x4 cases, test_encoder_layer, test_encoder (traced), test_decoder_layer, test_decoder, test_ttnn_whisper, test_traced_decoder_executor, test_encoder_conv_frontend_bias (B=1 conv frontend)); "
    "demo.py -k conditional_generation selects test_demo_for_conditional_generation (CI skips whisper-large-v3 non-per-request with generate_kwargs or bs2; per_request needs bs2) and test_demo_for_conditional_generation_dataset (bs2, long prompt; CI skips large-v3 with generate_kwargs). "
    "test_whisper_streaming_detok.py is CPU-only (tokenizer) -> no ttnn ops. Audio-classification / translation demos deselected by -k. "
    "NOTE test_whisper_attention encoder_attn passes is_decode=True (not use_encoder_states) so it takes the bf16 matmul/softmax path at S=1500, not encoder SDPA; decoder_cross_attn uses 1-token encoder states. "
    "Demo: KV cache always on, max_seq_len 512; prefill = forced prefix (4 tokens no-timestamps, 3 with timestamps; dataset prompt ~P=100 unresolved) via causal SDPA + typecast+slice_write into cache; then decode S=1 via paged_update_cache + sdpa_decode; "
    "first decode step untraced (DRAM input), subsequent temperature-0 steps run the captured trace (embedding x2 -> L1 -> decoder -> LM head -> suppress-mask add -> to_layout RM -> argmax -> copy -> plus_one x2); temperature>0 fallback steps run untraced with host sampling. "
    "In the traced/L1 decoder path the residual stream stays in L1 (layer_norm/add outputs inherit input memory). "
    "Host-only skipped: from_torch/as_tensor/to_device/allocate_tensor_on_device/copy_host_to_device_tensor/trace capture/release, test-side host to_layout (test_whisper_modules.py:525,718). "
    "Compute configs built via ttnn.init_device_compute_kernel_config are recorded as WormholeComputeKernelConfig with the explicit fields only. Conv1d output shard specs are auto-selected (unresolved)."
)
out = {
    "cluster": "whisper",
    "records": records,
    "skipped": [
        {
            "op": "ttnn.matmul / ttnn.add / ttnn.mean (audio classification head)",
            "source": f"{D}:290-296",
            "reason": "test_demo_for_audio_classification_* deselected by -k conditional_generation",
        },
        {
            "op": "(none)",
            "source": "models/demos/audio/whisper/tests/test_whisper_streaming_detok.py",
            "reason": "CPU-only tokenizer tests, no device ops",
        },
        {
            "op": "ttnn.Tensor.__getitem__ (last-tile slice of decoder output)",
            "source": f"{G}:1313",
            "reason": "only on non-KV-cache decode path; demo always passes kv_cache",
        },
    ],
    "notes": notes,
}
json.dump(out, open(OUT, "w"), indent=1)
print(len(records))
from collections import Counter

print(Counter(r["op"] for r in records))
print(Counter(r["confidence"] for r in records))
