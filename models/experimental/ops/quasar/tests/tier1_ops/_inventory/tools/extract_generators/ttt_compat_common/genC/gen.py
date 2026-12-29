#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate fork C (model glue / demo / sampling) op inventory for gpt_oss."""
import json

ROOT = "/localdev/bbradel/tt-metal/"
OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/parts/C_glue.json"

_cache = {}


def src(path, pattern, nth=1):
    """path:line of the nth line containing pattern (substring)."""
    if path not in _cache:
        _cache[path] = open(ROOT + path).read().splitlines()
    n = 0
    for i, line in enumerate(_cache[path], 1):
        if pattern in line:
            n += 1
            if n == nth:
                return f"{path}:{i}"
    raise KeyError(f"{pattern!r} not found in {path}")


DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}


def T(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": mem}


def M(mem):
    d = dict(mem)
    d["k"] = "mem"
    return d


def lit(v):
    return {"k": "lit", "v": v}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def sl(*v):
    return {"k": "slices", "v": [list(x) for x in v]}


def expr(v):
    return {"k": "expr", "v": v}


MODEL = ["gpt-oss-120b"]
records = []


def rec(
    op,
    source,
    reached,
    phase,
    shape,
    skus,
    args,
    kwargs=None,
    outs=None,
    conf="resolved",
    notes="",
    ccl=None,
    count=None,
):
    r = {
        "op": op,
        "source": source,
        "reached_from": list(reached),
        "models": MODEL,
        "phase": phase,
        "mesh": {"shape": list(shape), "skus": list(skus)},
        "multi_device": ccl is not None,
        "args": args,
        "kwargs": kwargs or {},
        "outs": outs or [],
        "confidence": conf,
        "notes": notes,
    }
    if ccl is not None:
        r["ccl"] = ccl
    if count:
        r["count_hint"] = count
    records.append(r)


# ----------------------------------------------------------------------------------------------------------------
# Meshes
WH18 = ([1, 8], ["wh_llmbox"])
WH14 = ([1, 4], ["wh_llmbox"])
WH48 = ([4, 8], ["wh_galaxy"])
WH48P = ([4, 8], ["wh_galaxy_perf"])
BH14 = ([1, 4], ["bh_quietbox_2"])
BH11 = ([1, 1], ["bh_quietbox_2"])
BH48 = ([4, 8], ["bh_galaxy"])

H = 2880
VOCAB = 201088
EMB_W = T([1, 1, VOCAB, H], "BFLOAT16", "ROW_MAJOR", DRAM)


def vpd(cols):
    per = (((VOCAB + cols - 1) // cols + 31) // 32) * 32
    return 1 << (per - 1).bit_length()


TM = "models/demos/gpt_oss/tests/unit/test_modules.py"
DEMO = "models/demos/gpt_oss/demo/text_demo.py"
LAYER = "models/demos/gpt_oss/tt/layer.py"
MODELPY = "models/demos/gpt_oss/tt/model.py"
GEN = "models/ttt_compat/tt/generator.py"
SAMP = "models/common/sampling/tt_sampling.py"
PEN = "models/common/sampling/tt_penalties.py"
LP = "models/common/sampling/tt_log_probs.py"
SGEN = "models/common/sampling/generator.py"
BP = "models/demos/gpt_oss/tt/batched_prefill.py"
TBP = "models/demos/gpt_oss/tests/unit/test_batched_prefill.py"
TCCL = "models/demos/gpt_oss/tests/unit/test_ccl_manager.py"
CFG = "models/demos/gpt_oss/config.py"
HRB = "models/demos/gpt_oss/tt/host_readback.py"
TS = "models/demos/gpt_oss/tests/unit/test_sampling.py"


def mid(shape):
    return f"{shape[0]}x{shape[1]}"


def dec_ids(seqid, shape):
    return [f"{TM}::test_decoder[{p}-layer_0-{seqid}-{mid(shape)}]" for p in ("unpaged", "paged")]


def model_id(modeid, shape):
    return [f"{TM}::test_model[1_layer-{modeid}-{mid(shape)}]"]


def demo_id(case, shape):
    return [f"{DEMO}::test_gpt_oss_demo[{mid(shape)}-{case}]"]


# ================================================================================================================
# 1. DecoderLayer.__call__ residual adds (layer.py). gpt-oss-120b: prefill_residual_bf16 False (release defaults are
#    20b-only), attention prefill output bf16 (padded o_proj path, prefill_unpadded_o_proj False for 120b) -> the
#    in-place add at layer.py:388; decode attention output bf8 L1 (attention/decode.py typecast + all_reduce L1).
# ----------------------------------------------------------------------------------------------------------------
add_attn_src = src(LAYER, "hidden_states = ttnn.add(residual, hidden_states, output_tensor=hidden_states)", 1)
add_moe_src = src(LAYER, "hidden_states = ttnn.add(residual, hidden_states, output_tensor=hidden_states)", 2)


def layer_adds(rows, shape, skus, reached, phase, attn_dtype, attn_mem, resid_dtype="BFLOAT8_B", count=""):
    resid = T([1, 1, rows, H], resid_dtype, "TILE", DRAM)
    attn = T([1, 1, rows, H], attn_dtype, "TILE", attn_mem)
    rec(
        "ttnn.add",
        add_attn_src,
        reached,
        phase,
        shape,
        skus,
        [resid, attn],
        {"output_tensor": attn},
        outs=[attn],
        conf="inferred",
        notes="post-attention residual add, in place into the attention output (branch: attention output not bf8 "
        "for prefill / decode path). Residual = layer input (bf8 embedding / test input). Attention output "
        "dtype/memory from attention/{prefill,decode}.py (fork A).",
        count=count,
    )
    resid2 = attn
    moe = T([1, 1, rows, H], "BFLOAT16", "TILE", DRAM)
    rec(
        "ttnn.add",
        add_moe_src,
        reached,
        phase,
        shape,
        skus,
        [resid2, moe],
        {"output_tensor": moe},
        outs=[moe],
        conf="inferred",
        notes="post-MoE residual add in place into the MoE output (prefill_residual_bf16 False for gpt-oss-120b). "
        "MoE output dtype/memory not traced here (fork B) - assumed bf16 DRAM.",
        count=count,
    )


# test_decoder decoder-layer glue
for shape, skus in (WH18, WH48, BH14):
    for S, sid in ((128, "prefill_128"), (1024, "prefill_1024"), (4096, "prefill_4096")):
        layer_adds(S, shape, skus, dec_ids(sid, shape), "prefill", "BFLOAT16", DRAM, count="x1 layer")
for shape, skus in (WH18, WH48, BH48):
    layer_adds(1, shape, skus, dec_ids("decode_low_latency", shape), "decode", "BFLOAT8_B", L1, count="x1 layer")
layer_adds(
    32,
    WH48[0],
    WH48[1],
    dec_ids("decode_high_throughput", WH48[0]),
    "decode",
    "BFLOAT8_B",
    L1,
    count="x1 layer (row-sharded b128 -> 32/device)",
)

# test_model glue (1 layer)
for shape, skus in (WH18, WH48, BH11, BH48):
    layer_adds(128, shape, skus, model_id("prefill_b1_s128", shape), "prefill", "BFLOAT16", DRAM, count="x1 layer")
layer_adds(32, WH48[0], WH48[1], model_id("decode_b128_s1", WH48[0]), "decode", "BFLOAT8_B", L1, count="x1 layer")

# demo glue (36 layers)
for shape, skus in (WH48P, BH14, ([4, 8], ["bh_galaxy"])):
    layer_adds(
        128,
        shape,
        skus,
        demo_id("prefill_128", shape),
        "prefill",
        "BFLOAT16",
        DRAM,
        count="x36 layers x 2 prefill calls (+ trace compile/capture on wh_galaxy_perf)",
    )
    layer_adds(
        1,
        shape,
        skus,
        demo_id("prefill_128", shape),
        "decode",
        "BFLOAT8_B",
        L1,
        count="x36 layers x <=200 decode steps (traced) + compile pass",
    )
layer_adds(
    1024,
    WH48P[0],
    WH48P[1],
    demo_id("batch128", WH48P[0]),
    "prefill",
    "BFLOAT16",
    DRAM,
    count="x36 layers x 4 row-sharded prefill iterations (8 users x 128 tokens packed per row)",
)
layer_adds(
    32,
    WH48P[0],
    WH48P[1],
    demo_id("batch128", WH48P[0]),
    "decode",
    "BFLOAT8_B",
    L1,
    count="x36 layers x <=200 decode steps",
)

# ================================================================================================================
# 2. test_decoder: decode cos/sin interleaved_to_sharded (test_modules.py)
# ----------------------------------------------------------------------------------------------------------------
i2s_src = (
    src(TM, "tt_cos = ttnn.interleaved_to_sharded(tt_cos, mem_config)")
    + "; "
    + src(TM, "tt_sin = ttnn.interleaved_to_sharded(tt_sin, mem_config)")
)


def i2s(local_b, grid, shape, skus, reached):
    memc = {
        "k": "mem",
        "layout": "HEIGHT_SHARDED",
        "buffer": "L1",
        "shard": {"grid": [grid], "shape": [32, 64], "orientation": "ROW_MAJOR"},
    }
    rec(
        "ttnn.interleaved_to_sharded",
        i2s_src,
        reached,
        "decode",
        shape,
        skus,
        [T([1, local_b, 1, 64], "BFLOAT16", "TILE", DRAM), memc],
        {},
        notes="test-side cos/sin [1,B,1,head_dim] -> HEIGHT_SHARDED (32,64) on num_cores_to_corerangeset(B,(8,8)) "
        "(run for both cos and sin)",
        count="x2 (cos, sin)",
    )


for shape, skus in (WH18, WH48, BH48):
    i2s(1, [0, 0, 0, 0], shape, skus, dec_ids("decode_low_latency", shape))
i2s(32, [0, 0, 7, 3], WH48[0], WH48[1], dec_ids("decode_high_throughput", WH48[0]))

# ================================================================================================================
# 3. Embedding / unsqueeze / rope prefill slices / lm_head
# ----------------------------------------------------------------------------------------------------------------
emb_note = (
    "weight = Model.embedding_weight [1,1,vocab,H] bf16 ROW_MAJOR DRAM replicated; output 3-D [B,S,H] per "
    "ttnn embedding.cpp reshape"
)


def emb(source, tokens_shape, shape, skus, reached, phase, count=""):
    rec(
        "ttnn.embedding",
        source,
        reached,
        phase,
        shape,
        skus,
        [T(tokens_shape, "UINT32", "ROW_MAJOR", DRAM), EMB_W],
        {"layout": lay("TILE"), "dtype": dt("BFLOAT8_B")},
        outs=[T([1, tokens_shape[-1], H], "BFLOAT8_B", "TILE", DRAM)],
        notes=emb_note,
        count=count,
    )


def unsq4d(source, S, shape, skus, reached, phase):
    rec(
        "ttnn.unsqueeze_to_4D",
        source,
        reached,
        phase,
        shape,
        skus,
        [T([1, S, H], "BFLOAT8_B", "TILE", DRAM)],
        {},
        outs=[T([1, 1, S, H], "BFLOAT8_B")],
        notes="view/reshape of the 3-D embedding output",
    )


# test_model prefill: run_model_forward_test embeds directly
for shape, skus in (WH18, WH48, BH11, BH48):
    r = model_id("prefill_b1_s128", shape)
    emb(src(TM, "tt_embeds = ttnn.embedding("), [1, 1, 1, 128], shape, skus, r, "prefill")
    unsq4d(src(TM, "tt_embeds = ttnn.unsqueeze_to_4D(tt_embeds)"), 128, shape, skus, r, "prefill")

# demo prefill_128: WH 4x8 traced (transform_and_embed_prefill_inputs_device), BH non-traced (prepare_inputs_prefill)
trace_emb = src(MODELPY, "tokens_embd = ttnn.embedding(", 1)
trace_unsq = src(MODELPY, "tokens_embd = ttnn.unsqueeze_to_4D(tokens_embd)", 1)
eager_emb = src(MODELPY, "tokens_embd = ttnn.embedding(", 2)
eager_unsq = src(MODELPY, "tokens_embd = ttnn.unsqueeze_to_4D(tokens_embd)", 2)
r = demo_id("prefill_128", WH48P[0])
emb(trace_emb, [1, 1, 1, 128], WH48P[0], WH48P[1], r, "prefill", count="trace compile + capture + replays")
unsq4d(trace_unsq, 128, WH48P[0], WH48P[1], r, "prefill")
for shape, skus in (BH14, BH48):
    r = demo_id("prefill_128", shape)
    emb(eager_emb, [1, 1, 1, 128], shape, skus, r, "prefill", count="x2 prefill calls")
    unsq4d(eager_unsq, 128, shape, skus, r, "prefill")
# batch128 row-sharded batched prefill: tokens [4,1,1,1024] sharded over rows -> [1,1,1,1024]/device
r = demo_id("batch128", WH48P[0])
emb(
    trace_emb,
    [1, 1, 1, 1024],
    WH48P[0],
    WH48P[1],
    r,
    "prefill",
    count="trace compile + capture, 4 replays (8 users x 128 tokens per row per iteration)",
)
unsq4d(trace_unsq, 1024, WH48P[0], WH48P[1], r, "prefill")

# rope prefill cos/sin slices (Tensor.__getitem__ on RotarySetup.cos_matrix_prefill [1,1,131072,64] bf16 TILE)
COS = T([1, 1, 131072, 64], "BFLOAT16", "TILE", DRAM)
fwd_slice_src = src(MODELPY, "self.rope_setup.cos_matrix_prefill[:, :, :seq_len, :],", 1)
prep_slice_src = src(MODELPY, "self.rope_setup.cos_matrix_prefill[:, :, :seq_len, :],", 2)


def rope_slice(source, S, shape, skus, reached, note):
    rec(
        "ttnn.Tensor.__getitem__",
        source,
        reached,
        "prefill",
        shape,
        skus,
        [COS, sl((0, 1, 1), (0, 1, 1), (0, S, 1), (0, 64, 1))],
        {},
        outs=[T([1, 1, S, 64], "BFLOAT16")],
        conf="inferred",
        notes="cos_matrix_prefill[:, :, :S, :] (and the same for sin_matrix_prefill). cos_matrix_prefill shape "
        "[1,1,max_position_embeddings=131072,64] assumed from RotarySetup/get_rot_mats. " + note,
        count="x2 (cos, sin)",
    )


for shape, skus in (WH18, WH48, BH11, BH48):
    rope_slice(
        fwd_slice_src,
        128,
        shape,
        skus,
        model_id("prefill_b1_s128", shape),
        "test_model: ttnn_prefill_forward with rot_mats_global=None slices per call.",
    )
rope_slice(
    prep_slice_src,
    4096,
    WH48P[0],
    WH48P[1],
    demo_id("prefill_128", WH48P[0]),
    "traced prefill: prepare_inputs_prefill uses seq_len = args.max_seq_len (4096), cached per length.",
)
for shape, skus in (BH14, BH48):
    rope_slice(
        prep_slice_src,
        128,
        shape,
        skus,
        demo_id("prefill_128", shape),
        "non-traced prefill (no trace seq lens for 120b on P150x4/BHGLX): seq_len = 128.",
    )
rope_slice(
    prep_slice_src,
    131072,
    WH48P[0],
    WH48P[1],
    demo_id("batch128", WH48P[0]),
    "row-sharded traced prefill: seq_len = args.max_seq_len = 128K (full-length slice).",
)

# lm_head matmul (_apply_norm_and_lm_head)
lm_src = src(MODELPY, "logits = ttnn.matmul(normed, self.lm_head_weight, dtype=ttnn.bfloat8_b)")


def lm_head(rows, cols, shape, skus, reached, phase, count="", note=""):
    v = vpd(cols)
    rec(
        "ttnn.matmul",
        lm_src,
        reached,
        phase,
        shape,
        skus,
        [T([1, 1, rows, H], "BFLOAT16", "TILE", DRAM), T([H, v], "BFLOAT8_B", "TILE", DRAM)],
        {"dtype": dt("BFLOAT8_B")},
        outs=[T([1, 1, rows, v], "BFLOAT8_B")],
        conf="inferred",
        notes=f"LM head on the final-norm output; weight [H, padded_vocab] column-parallel -> [2880, {v}]/device "
        f"(compute_per_device_vocab: ceil(201088/{cols}) tile-aligned, next pow2). No program_config (auto). "
        "Normed input dtype assumed bf16 (rms_norm keeps its input dtype; residual after in-place adds). " + note,
        count=count,
    )


for shape, skus in (WH18, WH48, BH11, BH48):
    lm_head(
        128,
        shape[1],
        shape,
        skus,
        model_id("prefill_b1_s128", shape),
        "prefill",
        note="test_model prefill get_last_token=-1: all 128 rows.",
    )
lm_head(32, 8, WH48[0], WH48[1], model_id("decode_b128_s1", WH48[0]), "decode")
lm_head(
    128,
    8,
    WH48P[0],
    WH48P[1],
    demo_id("prefill_128", WH48P[0]),
    "prefill",
    note="traced prefill passes no get_last_token -> all rows",
)
for shape, skus in (BH14, BH48):
    lm_head(
        32,
        shape[1],
        shape,
        skus,
        demo_id("prefill_128", shape),
        "prefill",
        note="non-traced prefill: get_last_token=(last//32)*32 tile sliced first",
    )
for shape, skus in (WH48P, BH14, BH48):
    lm_head(
        1,
        shape[1],
        shape,
        skus,
        demo_id("prefill_128", shape),
        "decode",
        note="decode b1: logical 1 row (tile-padded)",
        count="per decode step",
    )
lm_head(32, 8, WH48P[0], WH48P[1], demo_id("batch128", WH48P[0]), "decode", count="per decode step")

# get_last_token slice before LM head (non-traced single-user prefill, BH demo)
glt_src = src(MODELPY, "logits_sliced = ttnn.slice(")
for shape, skus in (BH14, BH48):
    rec(
        "ttnn.slice",
        glt_src,
        demo_id("prefill_128", shape),
        "prefill",
        shape,
        skus,
        [
            T([1, 1, 128, H], "BFLOAT16"),
            lit([0, 0, expr("((prompt_len-1)//32)*32")["v"], 0]),
            lit([1, 1, expr("((prompt_len-1)//32)*32 + 32")["v"], H]),
        ],
        {},
        outs=[T([1, 1, 32, H], "BFLOAT16")],
        conf="unresolved",
        notes="start row = generator last_token_idx//32*32 (prompt length of input_data_questions_prefill_128 not "
        "tokenized here; one of 0/32/64/96). select_last_tile_by_matmul False for 120b.",
    )

# traced-prefill tail slice (process_logits_after_prefill_trace, tensor starts/ends)
rec(
    "ttnn.slice",
    src(MODELPY, "return ttnn.slice(", 1),
    demo_id("prefill_128", WH48P[0]),
    "prefill",
    WH48P[0],
    WH48P[1],
    [],
    {
        "input_tensor": T([1, 1, 128, vpd(8)], "BFLOAT8_B"),
        "starts": T([4], "INT32", "ROW_MAJOR"),
        "ends": T([4], "INT32", "ROW_MAJOR"),
        "slice_dim": lit(2),
        "num_devices": lit(4),
    },
    outs=[T([1, 1, 32, vpd(8)], "BFLOAT8_B")],
    conf="inferred",
    notes="runtime-bounds slice of the 32-row logits tile after a traced prefill (seq_len 128 %32==0 branch)",
)

# post-prefill tail untilize (generator._post_prefill_tail, no sampling for prefill_128)
tail_src = src(GEN, "return ttnn.untilize(logits, use_multicore=True)")
for shape, skus in (WH48P, BH14, BH48):
    rec(
        "ttnn.untilize",
        tail_src,
        demo_id("prefill_128", shape),
        "prefill",
        shape,
        skus,
        [T([1, 1, 32, vpd(shape[1])], "BFLOAT8_B")],
        {"use_multicore": lit(True)},
        outs=[T([1, 1, 32, vpd(shape[1])], "BFLOAT16", "ROW_MAJOR")],
        conf="inferred",
        notes="prefill_128 demo calls prefill_forward_text without sampling_params -> host logits path",
    )

# decode: token slice, embedding, unsqueeze, pad, plus_one, untilize
tok_slice_src = src(MODELPY, "tokens_for_embed = tokens[:, :, :, :actual_batch]")
dec_emb_src = src(MODELPY, "input_embeds = ttnn.embedding(")
dec_unsq_src = src(MODELPY, "input_embeds = ttnn.unsqueeze(input_embeds, 0)")
pad_src = src(MODELPY, "out = ttnn.pad(out, padding=[(0, 0), (0, 0), (0, 32 - batch_dim), (0, 0)], value=0.0)")
p1a = src(MODELPY, "ttnn.plus_one(current_pos, skip_negative_entries=True)")
p1b = src(MODELPY, "ttnn.plus_one(rot_mat_idxs)")
unt_src = src(MODELPY, "out = ttnn.untilize(out, use_multicore=True)")

for shape, skus in (WH48P, BH14, BH48):
    r = demo_id("prefill_128", shape)
    cnt = "decode compile pass + per decode step (traced)"
    rec(
        "ttnn.Tensor.__getitem__",
        tok_slice_src,
        r,
        "decode",
        shape,
        skus,
        [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"), sl((0, 1, 1), (0, 1, 1), (0, 1, 1), (0, 1, 1))],
        {},
        outs=[T([1, 1, 1, 1], "UINT32", "ROW_MAJOR")],
        notes="non-row-sharded b1: token buffer padded to 32, only the real token is embedded",
        count=cnt,
    )
    emb(dec_emb_src, [1, 1, 1, 1], shape, skus, r, "decode", count=cnt)
    rec(
        "ttnn.unsqueeze",
        dec_unsq_src,
        r,
        "decode",
        shape,
        skus,
        [T([1, 1, H], "BFLOAT8_B"), lit(0)],
        {},
        outs=[T([1, 1, 1, H], "BFLOAT8_B")],
        count=cnt,
    )
    v = vpd(shape[1])
    rec(
        "ttnn.pad",
        pad_src,
        r,
        "decode",
        shape,
        skus,
        [T([1, 1, 1, v], "BFLOAT8_B")],
        {"padding": lit([[0, 0], [0, 0], [0, 31], [0, 0]]), "value": lit(0.0)},
        outs=[T([1, 1, 32, v], "BFLOAT8_B")],
        conf="inferred",
        notes="on_device_logits: logits batch padded to 32 for TTSampling",
        count=cnt,
    )
    rec(
        "ttnn.plus_one",
        p1a,
        r,
        "decode",
        shape,
        skus,
        [T([1], "INT32", "ROW_MAJOR")],
        {"skip_negative_entries": lit(True)},
        notes="current_pos (from_torch [B] int32, row-major)",
        count=cnt,
    )
    rec(
        "ttnn.plus_one",
        p1b,
        r,
        "decode",
        shape,
        skus,
        [T([1, 32], "UINT32", "ROW_MAJOR")],
        {},
        notes="rot_mat_idxs [1, nearest_32(B)] uint32",
        count=cnt,
    )

# batch128 decode (users_row_sharded): no token slice, no pad
r = demo_id("batch128", WH48P[0])
emb(dec_emb_src, [1, 1, 1, 32], WH48P[0], WH48P[1], r, "decode", count="per decode step")
rec(
    "ttnn.unsqueeze",
    dec_unsq_src,
    r,
    "decode",
    WH48P[0],
    WH48P[1],
    [T([1, 32, H], "BFLOAT8_B"), lit(0)],
    {},
    outs=[T([1, 1, 32, H], "BFLOAT8_B")],
)
rec(
    "ttnn.plus_one",
    p1a,
    r,
    "decode",
    WH48P[0],
    WH48P[1],
    [T([32], "INT32", "ROW_MAJOR")],
    {"skip_negative_entries": lit(True)},
    notes="current_pos [128] sharded over 4 rows",
)
rec(
    "ttnn.plus_one",
    p1b,
    r,
    "decode",
    WH48P[0],
    WH48P[1],
    [T([1, 32], "UINT32", "ROW_MAJOR")],
    {},
    notes="rot idxs [1,128] sharded on last dim over rows",
)

# test_model decode_b128 (on_device_logits=False -> untilize)
r = model_id("decode_b128_s1", WH48[0])
emb(dec_emb_src, [1, 1, 1, 32], WH48[0], WH48[1], r, "decode")
rec(
    "ttnn.unsqueeze",
    dec_unsq_src,
    r,
    "decode",
    WH48[0],
    WH48[1],
    [T([1, 32, H], "BFLOAT8_B"), lit(0)],
    {},
    outs=[T([1, 1, 32, H], "BFLOAT8_B")],
)
rec(
    "ttnn.untilize",
    unt_src,
    r,
    "decode",
    WH48[0],
    WH48[1],
    [T([1, 1, 32, vpd(8)], "BFLOAT8_B")],
    {"use_multicore": lit(True)},
    outs=[T([1, 1, 32, vpd(8)], "BFLOAT16", "ROW_MAJOR")],
)

# ================================================================================================================
# 4. batch128: row-sharded batched prefill glue + KV cache clears
# ----------------------------------------------------------------------------------------------------------------
r = demo_id("batch128", WH48P[0])
KV = T([2048, 1, 64, 64], "BFLOAT8_B", "TILE", DRAM)
rec(
    "ttnn.mul",
    src(DEMO, "ttnn.mul(k_cache, 0, output_tensor=k_cache)", 1)
    + "; "
    + src(DEMO, "ttnn.mul(v_cache, 0, output_tensor=v_cache)", 1)
    + "; "
    + src(MODELPY, "ttnn.mul(lp[0], 0, output_tensor=lp[0])")
    + "; "
    + src(MODELPY, "ttnn.mul(lp[1], 0, output_tensor=lp[1])"),
    r,
    "prefill",
    WH48P[0],
    WH48P[1],
    [KV, lit(0)],
    {"output_tensor": KV},
    outs=[KV],
    conf="inferred",
    notes="KV cache zeroing (demo between compile/timed prefill, Model.clear_kv_caches after compile and capture). "
    "Paged cache [max_num_blocks=2048 x 4 rows sharded, kv_heads 8/TP8=1, block 64, head_dim 64] bf8.",
    count="x36 layers x (k,v) x ~3",
)
slice_b_src = src(MODELPY, "tile = ttnn.slice(logits, (0, 0, start, 0), (1, 1, start + 32, logits.shape[-1]))")
rec(
    "ttnn.slice",
    slice_b_src,
    r,
    "prefill",
    WH48P[0],
    WH48P[1],
    [T([1, 1, 1024, H], "BFLOAT16"), lit([0, 0, "b*128+fixed_glt", 0]), lit([1, 1, "b*128+fixed_glt+32", H])],
    {},
    outs=[T([1, 1, 32, H], "BFLOAT16")],
    conf="unresolved",
    notes="ONLY if every prompt's last token falls in the same 32-row tile (fixed_glt != -1); 8 slices (b=0..7). "
    "Prompt lengths of the harmony-templated questions file not computed. skip_lm_head=True (sampling).",
)
rec(
    "ttnn.concat",
    src(MODELPY, "logits = ttnn.concat(tiles, dim=2)"),
    r,
    "prefill",
    WH48P[0],
    WH48P[1],
    [{"k": "tlist", "v": [T([1, 1, 32, H], "BFLOAT16")] * 8}],
    {"dim": lit(2)},
    outs=[T([1, 1, 256, H], "BFLOAT16")],
    conf="unresolved",
    notes="same condition as the per-user slices",
)

# DecodeHostReadback warm slices (Model.__init__ when max_local_batch_size=32): WH 4x8 test_model decode + demo batch128
src_hrb = src(HRB, "ttnn.slice(", 1)
ranges = set()
w = 1
while w < 32:
    for s0 in range(0, 32, w):
        ranges.add((s0, min(s0 + w, 32)))
    w *= 2
for s0, e0 in sorted(ranges):
    for shape, skus, reached in (
        (WH48[0], WH48[1], model_id("decode_b128_s1", WH48[0])),
        (WH48P[0], WH48P[1], demo_id("batch128", WH48P[0])),
    ):
        outb = T([1, 1, e0 - s0, vpd(8)], "BFLOAT16", "ROW_MAJOR", DRAM)
        rec(
            "ttnn.slice",
            src_hrb,
            reached,
            "setup",
            shape,
            skus,
            [T([1, 1, 32, vpd(8)], "BFLOAT16", "ROW_MAJOR", DRAM), lit([0, 0, s0, 0]), lit([1, 1, e0, vpd(8)])],
            {"output_tensor": outb},
            outs=[outb],
            notes="DecodeHostReadback warms every power-of-2 row range of a [1,1,32,vocab/dev] bf16 RM buffer "
            "(source from ttnn.empty) at model construction; 62 ranges",
        )

# ================================================================================================================
# 5. On-device sampling (models/common/sampling) - demo decode (TP>=4) + test_sampling ([4,8])
# ----------------------------------------------------------------------------------------------------------------


def ag_ccl(N, axis):
    return {"cluster_axis": axis, "topology": None, "num_links": None, "dim": None, "ring_size": N}


def sampling_records(
    shape,
    skus,
    reached,
    phase,
    in_dtype,
    out_tok,
    penalties,
    topk_lp,
    old_lp=False,
    count="",
    scg_none=True,
    clone=False,
):
    cols = shape[1]
    N = cols
    v = vpd(cols)
    axis = None if 1 in shape else 1
    X8 = T([1, 1, 32, v], in_dtype)
    X = T([1, 1, 32, v], "BFLOAT16")
    S = {"sub_core_grids": lit(None)}
    if clone:
        rec(
            "ttnn.clone",
            src(SGEN, "return ttnn.clone(logits)"),
            reached,
            phase,
            shape,
            skus,
            [X8],
            {},
            outs=[X8],
            notes="SamplingGenerator.precompile(all_configs) copies the warm-up logits",
            count=count,
        )
    if penalties:
        P = "BFLOAT16"
        rec(
            "ttnn.reshape",
            src(PEN, "reshaped = ttnn.reshape(tt_logits, (-1, original_shape[-1]))"),
            reached,
            phase,
            shape,
            skus,
            [X8, lit([-1, v])],
            {},
            outs=[T([32, v], in_dtype)],
            count=count,
        )
        if in_dtype == "BFLOAT8_B":
            rec(
                "ttnn.typecast",
                src(PEN, "reshaped = ttnn.typecast(reshaped, ttnn.bfloat16, **self._op_kwargs)"),
                reached,
                phase,
                shape,
                skus,
                [T([32, v], "BFLOAT8_B"), dt("BFLOAT16")],
                {},
                outs=[T([32, v])],
                count=count,
            )
        I32 = T([32, v], "INT32")
        rec(
            "ttnn.add",
            src(PEN, "combined_mask_int32 = ttnn.add("),
            reached,
            phase,
            shape,
            skus,
            [I32, I32],
            {},
            outs=[I32],
            notes="prompt_mask + output_mask (int32, vocab sharded over the TP axis)",
            count=count,
        )
        rec(
            "ttnn.typecast",
            src(PEN, "combined_mask = ttnn.typecast("),
            reached,
            phase,
            shape,
            skus,
            [I32, dt("BFLOAT16")],
            {},
            outs=[T([32, v])],
            count=count,
        )
        pen = T([32, 1], "BFLOAT16")
        rec(
            "ttnn.where",
            src(PEN, "penalties = ttnn.where("),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), pen, lit(1.0)],
            {},
            outs=[T([32, v])],
            count=count + " x2 (penalties, inverse)",
        )
        rec(
            "ttnn.typecast",
            src(PEN, "logits_bf16 = ttnn.typecast(logits, ttnn.bfloat16"),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), dt("BFLOAT16")],
            {},
            outs=[T([32, v])],
            count=count,
        )
        rec(
            "ttnn.gt",
            src(PEN, "logits_gt1 = ttnn.gt(logits_bf16, 0"),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), lit(0)],
            {},
            outs=[T([32, v])],
            count=count,
        )
        rec(
            "ttnn.where",
            src(PEN, "scaling = ttnn.where("),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), T([32, v]), T([32, v])],
            {},
            outs=[T([32, v])],
            count=count,
        )
        rec(
            "ttnn.multiply",
            src(PEN, "logits = ttnn.multiply(logits, scaling"),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), T([32, v])],
            {"output_tensor": T([32, v])},
            outs=[T([32, v])],
            count=count,
        )
        rec(
            "ttnn.typecast",
            src(PEN, "ttnn.typecast(context.output_mask, ttnn.bfloat16"),
            reached,
            phase,
            shape,
            skus,
            [I32, dt("BFLOAT16")],
            {},
            outs=[T([32, v])],
            count=count + " (output_mask and output_counts)",
        )
        rec(
            "ttnn.multiply",
            src(PEN, "presence_term = ttnn.multiply("),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), pen],
            {},
            outs=[T([32, v])],
            count=count + " x2 (presence, frequency)",
        )
        rec(
            "ttnn.typecast",
            src(PEN, "presence_term_bf16 = ttnn.typecast("),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), dt("BFLOAT16")],
            {},
            outs=[T([32, v])],
            count=count + " x2",
        )
        rec(
            "ttnn.subtract",
            src(PEN, "logits = ttnn.subtract(logits, presence_term_bf16"),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), T([32, v])],
            {"output_tensor": T([32, v])},
            outs=[T([32, v])],
            count=count + " x2",
        )
        rec(
            "ttnn.reshape",
            src(PEN, "return ttnn.reshape(reshaped, original_shape)"),
            reached,
            phase,
            shape,
            skus,
            [T([32, v]), lit([1, 1, 32, v])],
            {},
            outs=[X],
            count=count,
        )
    elif in_dtype == "BFLOAT8_B":
        rec(
            "ttnn.typecast",
            src(SAMP, "x if x.dtype == ttnn.bfloat16 else ttnn.typecast(x, dtype=ttnn.bfloat16"),
            reached,
            phase,
            shape,
            skus,
            [X8],
            {"dtype": dt("BFLOAT16"), **S},
            outs=[X],
            count=count,
        )
    # invalid vocab mask
    if N == 4:
        tail = 262144 - VOCAB
        valid = v - tail
        rec(
            "ttnn.slice",
            src(SAMP, "valid_logits = ttnn.slice("),
            reached,
            phase,
            shape,
            skus,
            [X, lit([0, 0, 0, 0]), lit([1, 1, 32, valid])],
            {"memory_config": M(DRAM), **S},
            outs=[T([1, 1, 32, valid])],
            count=count,
        )
        rec(
            "ttnn.slice",
            src(SAMP, "tail_logits = ttnn.slice("),
            reached,
            phase,
            shape,
            skus,
            [X, lit([0, 0, 0, valid]), lit([1, 1, 32, v])],
            {"memory_config": M(DRAM), **S},
            outs=[T([1, 1, 32, tail])],
            count=count,
        )
        rec(
            "ttnn.add",
            src(SAMP, "masked_tail_logits = ttnn.add("),
            reached,
            phase,
            shape,
            skus,
            [T([1, 1, 32, tail]), T([1, 1, 32, tail])],
            {"memory_config": M(DRAM), **S},
            outs=[T([1, 1, 32, tail])],
            notes="tail mask: padded vocab 262144-201088=61056 cols, tile aligned",
            count=count,
        )
        rec(
            "ttnn.concat",
            src(SAMP, "masked_logits = ttnn.concat("),
            reached,
            phase,
            shape,
            skus,
            [{"k": "tlist", "v": [T([1, 1, 32, valid]), T([1, 1, 32, tail])]}],
            {"dim": lit(3), "memory_config": M(DRAM), **S},
            outs=[X],
            count=count,
        )
    else:
        rec(
            "ttnn.add",
            src(SAMP, "return ttnn.add(", 2),
            reached,
            phase,
            shape,
            skus,
            [X, X],
            {"memory_config": M(DRAM), **S},
            outs=[X],
            notes="full additive invalid-vocab mask (tail 61056 > per-device width -> no compact tail mask)",
            count=count,
        )
    K = 32
    rec(
        "ttnn.topk",
        src(SAMP, "topk_values, topk_indices = ttnn.topk(", 2),
        reached,
        phase,
        shape,
        skus,
        [X],
        {"k": lit(K), "dim": lit(-1), "sub_core_grids": lit(None), "stable": lit(False)},
        outs=[T([1, 1, 32, K]), T([1, 1, 32, K], "UINT16")],
        notes="single-step local top-k (mesh != 1x1); max_top_k 32",
        count=count,
    )
    G = 32 * N
    agsrc = src(SAMP, "return ttnn.all_gather(")
    for dtype_ in ("BFLOAT16", "UINT16"):
        rec(
            "ttnn.all_gather",
            agsrc,
            reached,
            phase,
            shape,
            skus,
            [T([1, 1, 32, K], dtype_)],
            {"dim": lit(3), "memory_config": M(DRAM), "cluster_axis": lit(axis)},
            outs=[T([1, 1, 32, G], dtype_)],
            ccl=dict(ag_ccl(N, axis), dim=3),
            notes="tt_ccl=None -> plain ttnn.all_gather of top-k "
            + ("values" if dtype_ == "BFLOAT16" else "indices")
            + "; cluster_axis None on 1-D meshes. topology/num_links left to ttnn defaults (fabric 1D ring).",
            count=count,
        )
    rec(
        "ttnn.typecast",
        src(SAMP, "topk_indices_gathered_int32 = ttnn.typecast("),
        reached,
        phase,
        shape,
        skus,
        [T([1, 1, 32, G], "UINT16")],
        {"dtype": dt("INT32"), **S},
        outs=[T([1, 1, 32, G], "INT32")],
        count=count,
    )
    rec(
        "ttnn.add",
        src(SAMP, "topk_global_indices = ttnn.add("),
        reached,
        phase,
        shape,
        skus,
        [T([1, 1, 32, G], "INT32"), T([1, 1, 32, G], "INT32")],
        {"dtype": dt("UINT32"), "memory_config": M(DRAM)},
        outs=[T([1, 1, 32, G], "UINT32")],
        notes="device offsets + local indices",
        count=count,
    )
    rec(
        "ttnn.to_memory_config",
        src(SAMP, "topk_global_indices_interleaved = ttnn.to_memory_config("),
        reached,
        phase,
        shape,
        skus,
        [T([1, 1, 32, G], "UINT32"), M(DRAM)],
        {},
        outs=[T([1, 1, 32, G], "UINT32")],
        notes="DRAM->DRAM (sampling_memory_config is DRAM): likely a no-op copy",
        count=count,
    )
    rec(
        "ttnn.untilize",
        src(SAMP, "topk_global_indices_interleaved_untilised = ttnn.untilize("),
        reached,
        phase,
        shape,
        skus,
        [T([1, 1, 32, G], "UINT32")],
        {"use_multicore": lit(True), **S},
        outs=[T([1, 1, 32, G], "UINT32", "ROW_MAJOR")],
        count=count,
    )
    # tie-break
    Vg = T([1, 1, 32, G])
    C1 = T([1, 1, 32, 1])
    tb = [
        ("ttnn.max", "maxv = ttnn.max(gathered_values", [Vg], {"dim": lit(3), "keepdim": lit(True)}, C1),
        ("ttnn.eq", "is_max = ttnn.eq(gathered_values, maxv", [Vg, C1], {}, Vg),
        ("ttnn.lt", "not_max = ttnn.lt(gathered_values, maxv", [Vg, C1], {}, Vg),
        ("ttnn.abs", "abs_max = ttnn.abs(maxv", [C1], {}, C1),
        ("ttnn.multiply", "delta_scaled = ttnn.multiply(abs_max, TIEBREAK_DELTA_SCALE", [C1, lit(2**-6)], {}, C1),
        ("ttnn.add", "delta = ttnn.add(delta_scaled, TIEBREAK_DELTA_FLOOR", [C1, lit(1e-30)], {}, C1),
        (
            "ttnn.typecast",
            "idx = ttnn.typecast(gathered_global_indices, ttnn.int32",
            [T([1, 1, 32, G], "UINT32"), dt("INT32")],
            {},
            T([1, 1, 32, G], "INT32"),
        ),
        ("ttnn.multiply", "offset = ttnn.multiply(not_max, TIEBREAK_INDEX_SENTINEL", [Vg, lit(2**24)], {}, Vg),
        (
            "ttnn.typecast",
            "offset_i32 = ttnn.typecast(offset, ttnn.int32",
            [Vg, dt("INT32")],
            {},
            T([1, 1, 32, G], "INT32"),
        ),
        (
            "ttnn.add",
            "masked_idx = ttnn.add(idx, offset_i32",
            [T([1, 1, 32, G], "INT32"), T([1, 1, 32, G], "INT32")],
            {},
            T([1, 1, 32, G], "INT32"),
        ),
        (
            "ttnn.min",
            "greedy_i = ttnn.min(masked_idx",
            [T([1, 1, 32, G], "INT32")],
            {"dim": lit(3), "keepdim": lit(True)},
            T([1, 1, 32, 1], "INT32"),
        ),
        (
            "ttnn.eq",
            "is_lowidx_i32 = ttnn.eq(idx, greedy_i",
            [T([1, 1, 32, G], "INT32"), T([1, 1, 32, 1], "INT32")],
            {},
            T([1, 1, 32, G], "INT32"),
        ),
        (
            "ttnn.typecast",
            "is_lowidx = ttnn.typecast(is_lowidx_i32, ttnn.bfloat16",
            [T([1, 1, 32, G], "INT32"), dt("BFLOAT16")],
            {},
            Vg,
        ),
        ("ttnn.multiply", "is_winner = ttnn.multiply(is_max, is_lowidx", [Vg, Vg], {}, Vg),
        ("ttnn.multiply", "winner_gated = ttnn.multiply(is_winner, self._greedy_col", [Vg, C1], {}, Vg),
        ("ttnn.multiply", "boost = ttnn.multiply(winner_gated, delta", [Vg, C1], {}, Vg),
        ("ttnn.add", "adjusted = ttnn.add(gathered_values, boost", [Vg, Vg], {}, Vg),
    ]
    for op, pat, a, kw, o in tb:
        kw = dict(kw)
        kw.update(S)
        rec(
            op,
            src(SAMP, pat),
            reached,
            phase,
            shape,
            skus,
            a,
            kw,
            outs=[o],
            notes="greedy tie-break on the gathered top-k (_adjust_values_for_tiebreak)",
            count=count,
        )
    U32 = T([32], "UINT32", "ROW_MAJOR")
    rec(
        "ttnn.manual_seed",
        src(SAMP, "ttnn.manual_seed("),
        reached,
        phase,
        shape,
        skus,
        [],
        {"seeds": U32, "user_ids": U32, "sub_core_grids": lit(None)},
        count=count,
    )
    kw = {
        "k": U32,
        "p": T([32], "BFLOAT16", "ROW_MAJOR"),
        "temp": T([32], "BFLOAT16", "ROW_MAJOR"),
        "sub_core_grids": lit(None),
        "output_tensor": out_tok if out_tok else lit(None),
    }
    rec(
        "ttnn.sampling",
        src(SAMP, "tt_out_tok = ttnn.sampling("),
        reached,
        phase,
        shape,
        skus,
        [Vg, T([1, 1, 32, G], "UINT32", "ROW_MAJOR")],
        kw,
        outs=[T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")],
        notes="k/p/temp per-user [32] (row-sharded [128]->[32] when sampling_dp=4)",
        count=count,
    )
    lp_axis = 1
    D = 8
    if topk_lp and shape == [4, 8]:
        lp_records(shape, skus, reached, phase, v, G, count, old=False)
    if old_lp and shape == [4, 8]:
        lp_records(shape, skus, reached, phase, v, G, count, old=True)


def lp_records(shape, skus, reached, phase, v, G, count, old):
    D = 8
    X = T([1, 1, 32, v])
    C1 = T([1, 1, 32, 1])
    note = (
        "LogProbsCalculator ("
        + ("old single-token path" if old else "top-K path, use_topk_logprobs")
        + "), tp_axis=1, D=8; only on 8/32-device meshes"
    )
    cc = {"cluster_axis": 1, "topology": None, "num_links": None, "dim": 1, "ring_size": D}

    def r_(op, pat, a, kw, o, ccl=None, nth=1):
        rec(op, src(LP, pat, nth), reached, phase, shape, skus, a, kw, outs=[o], notes=note, count=count, ccl=ccl)

    if old:
        r_("ttnn.multiply", "logits_tensor = ttnn.multiply(logits_tensor, scale_logprobs", [X, C1], {}, X)
    # global stats
    r_("ttnn.max", "local_max_tensor = ttnn.max(logits_tensor", [X], {"dim": lit(-1), "keepdim": lit(True)}, C1)
    r_(
        "ttnn.all_gather",
        "return ttnn.all_gather(",
        [C1],
        {"dim": lit(1), "memory_config": M(DRAM), "cluster_axis": lit(1)},
        T([1, D, 32, 1]),
        ccl=cc,
    )
    r_(
        "ttnn.to_layout",
        "gathered_max_tensors = ttnn.to_layout(gathered_max_tensors, ttnn.ROW_MAJOR_LAYOUT",
        [T([1, D, 32, 1]), lay("ROW_MAJOR")],
        {},
        T([1, D, 32, 1], "BFLOAT16", "ROW_MAJOR"),
    )
    r_(
        "ttnn.reshape",
        "gathered_max_tensors = ttnn.reshape(gathered_max_tensors, (1, 1, D, B)",
        [T([1, D, 32, 1], "BFLOAT16", "ROW_MAJOR"), lit([1, 1, D, 32])],
        {},
        T([1, 1, D, 32], "BFLOAT16", "ROW_MAJOR"),
    )
    r_(
        "ttnn.to_layout",
        "gathered_max_tensors = ttnn.to_layout(gathered_max_tensors, ttnn.TILE_LAYOUT",
        [T([1, 1, D, 32], "BFLOAT16", "ROW_MAJOR"), lay("TILE")],
        {},
        T([1, 1, D, 32]),
    )
    r_(
        "ttnn.max",
        "self.global_max = ttnn.max(gathered_max_tensors, dim=2",
        [T([1, 1, D, 32])],
        {"dim": lit(2), "keepdim": lit(True)},
        T([1, 1, 1, 32]),
    )
    r_(
        "ttnn.to_layout",
        "global_max_to_subtract = ttnn.to_layout(self.global_max, ttnn.ROW_MAJOR_LAYOUT",
        [T([1, 1, 1, 32]), lay("ROW_MAJOR")],
        {},
        T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"),
    )
    r_(
        "ttnn.reshape",
        "global_max_to_subtract = ttnn.reshape(global_max_to_subtract, (1, 1, B, 1)",
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"), lit([1, 1, 32, 1])],
        {},
        T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"),
    )
    r_(
        "ttnn.to_layout",
        "global_max_to_subtract = ttnn.to_layout(global_max_to_subtract, ttnn.TILE_LAYOUT",
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"), lay("TILE")],
        {},
        C1,
    )
    r_("ttnn.subtract", "subtracted_tensor = ttnn.subtract(logits_tensor, global_max_to_subtract", [X, C1], {}, X)
    r_("ttnn.exp", "exp_tensor = ttnn.exp(subtracted_tensor", [X], {}, X)
    r_("ttnn.sum", "sum_exp_tensor = ttnn.sum(exp_tensor", [X], {"dim": lit(-1), "keepdim": lit(True)}, C1)
    # sum-exp gather/reshape (same shapes as the max path, merged by distinctness)
    r_(
        "ttnn.sum",
        "self.global_exp_sum = ttnn.sum(gathered_sum_exp_tensors",
        [T([1, 1, D, 32])],
        {"dim": lit(2), "keepdim": lit(True)},
        T([1, 1, 1, 32]),
    )
    if old:
        idx = T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")
        r_(
            "ttnn.to_layout",
            "global_idx_tilized_tensor = ttnn.to_layout(global_idx_tensor",
            [idx, lay("TILE")],
            {},
            T([1, 1, 1, 32], "UINT32"),
        )
        r_(
            "ttnn.typecast",
            "global_idx_tilized_tensor = ttnn.typecast(",
            [T([1, 1, 1, 32], "UINT32"), dt("FLOAT32")],
            {},
            T([1, 1, 1, 32], "FLOAT32"),
        )
        r_(
            "ttnn.remainder",
            "remainder_tensor = ttnn.remainder(",
            [T([1, 1, 1, 32], "FLOAT32"), lit(v)],
            {"memory_config": M(DRAM)},
            T([1, 1, 1, 32], "FLOAT32"),
        )
        r_(
            "ttnn.typecast",
            "remainder_tensor = ttnn.typecast(remainder_tensor",
            [T([1, 1, 1, 32], "FLOAT32"), dt("UINT32")],
            {},
            T([1, 1, 1, 32], "UINT32"),
        )
        r_(
            "ttnn.to_layout",
            "remainder_tensor = ttnn.to_layout(remainder_tensor, ttnn.ROW_MAJOR_LAYOUT",
            [T([1, 1, 1, 32], "UINT32"), lay("ROW_MAJOR")],
            {},
            T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"),
        )
        r_(
            "ttnn.reshape",
            "remainder_tensor = ttnn.reshape(remainder_tensor, (1, 1, batch_vol, 1)",
            [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"), lit([1, 1, 32, 1])],
            {},
            T([1, 1, 32, 1], "UINT32", "ROW_MAJOR"),
        )
        r_(
            "ttnn.to_layout",
            "remainder_tensor = ttnn.to_layout(remainder_tensor, ttnn.TILE_LAYOUT",
            [T([1, 1, 32, 1], "UINT32", "ROW_MAJOR"), lay("TILE")],
            {},
            T([1, 1, 32, 1], "UINT32"),
        )
        r_(
            "ttnn.gather",
            "selected_logits_tensor = ttnn.gather(logits_tensor",
            [X],
            {"dim": lit(3), "index": T([1, 1, 32, 1], "UINT32")},
            C1,
        )
        r_(
            "ttnn.to_layout",
            "selected_logits_tensor = ttnn.to_layout(selected_logits_tensor, ttnn.ROW_MAJOR_LAYOUT",
            [C1, lay("ROW_MAJOR")],
            {},
            T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"),
        )
        r_(
            "ttnn.reshape",
            "selected_logits_tensor = ttnn.reshape(selected_logits_tensor, (1, 1, 1, batch_vol_s)",
            [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"), lit([1, 1, 1, 32])],
            {},
            T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"),
        )
        r_(
            "ttnn.to_layout",
            "selected_logits_tensor = ttnn.to_layout(selected_logits_tensor, ttnn.TILE_LAYOUT",
            [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"), lay("TILE")],
            {},
            T([1, 1, 1, 32]),
        )
        r_(
            "ttnn.div",
            "chip_ids_tensor = ttnn.div(",
            [T([1, 1, 1, 32], "FLOAT32"), lit(v)],
            {"rounding_mode": lit("floor"), "memory_config": M(DRAM)},
            T([1, 1, 1, 32], "FLOAT32"),
        )
        r_(
            "ttnn.eq_",
            "ttnn.eq_(chip_ids_tensor, self.mask",
            [T([1, 1, 1, 32], "FLOAT32"), T([1, 32], "BFLOAT16", "ROW_MAJOR")],
            {},
            T([1, 1, 1, 32], "FLOAT32"),
        )
        r_(
            "ttnn.multiply",
            "selected_logits_tensor = ttnn.multiply(selected_logits_tensor, chip_ids_tensor",
            [T([1, 1, 1, 32]), T([1, 1, 1, 32], "FLOAT32")],
            {},
            T([1, 1, 1, 32]),
        )
        r_(
            "ttnn.all_gather",
            "return ttnn.all_gather(",
            [T([1, 1, 1, 32])],
            {"dim": lit(1), "memory_config": M(DRAM), "cluster_axis": lit(1)},
            T([1, D, 1, 32]),
            ccl=cc,
        )
        r_(
            "ttnn.to_layout",
            "selected_logits_tensor = ttnn.to_layout(selected_logits_tensor, ttnn.ROW_MAJOR_LAYOUT",
            [T([1, D, 1, 32]), lay("ROW_MAJOR")],
            {},
            T([1, D, 1, 32], "BFLOAT16", "ROW_MAJOR"),
            nth=2,
        )
        r_(
            "ttnn.reshape",
            "selected_logits_tensor = ttnn.reshape(selected_logits_tensor, (1, 1, D_s, B_g)",
            [T([1, D, 1, 32], "BFLOAT16", "ROW_MAJOR"), lit([1, 1, D, 32])],
            {},
            T([1, 1, D, 32], "BFLOAT16", "ROW_MAJOR"),
        )
        r_(
            "ttnn.sum",
            "selected_logits_tensor = ttnn.sum(selected_logits_tensor, dim=2",
            [T([1, 1, D, 32])],
            {"dim": lit(2), "keepdim": lit(True)},
            T([1, 1, 1, 32]),
        )
        r_(
            "ttnn.subtract",
            "out = ttnn.subtract(sampled_logits_tensor, self.global_max",
            [T([1, 1, 1, 32]), T([1, 1, 1, 32])],
            {},
            T([1, 1, 1, 32]),
        )
        r_("ttnn.log", "log_global_exp_sum = ttnn.log(self.global_exp_sum", [T([1, 1, 1, 32])], {}, T([1, 1, 1, 32]))
        r_(
            "ttnn.subtract",
            "ttnn.subtract(out, log_global_exp_sum, output_tensor=self.output_tensor",
            [T([1, 1, 1, 32]), T([1, 1, 1, 32])],
            {"output_tensor": T([1, 1, 1, 32])},
            T([1, 1, 1, 32]),
        )
    else:
        r_(
            "ttnn.topk",
            "topk_local_values, topk_local_indices = ttnn.topk(",
            [T([1, 1, 32, G])],
            {"k": lit(32), "dim": lit(-1), "sub_core_grids": lit(None)},
            T([1, 1, 32, 32]),
        )
        r_(
            "ttnn.typecast",
            "topk_local_indices = ttnn.typecast(topk_local_indices, ttnn.uint32",
            [T([1, 1, 32, 32], "UINT16"), dt("UINT32")],
            {},
            T([1, 1, 32, 32], "UINT32"),
        )
        r_(
            "ttnn.to_layout",
            "topk_local_indices = ttnn.to_layout(topk_local_indices, ttnn.ROW_MAJOR_LAYOUT",
            [T([1, 1, 32, 32], "UINT32"), lay("ROW_MAJOR")],
            {},
            T([1, 1, 32, 32], "UINT32", "ROW_MAJOR"),
        )
        r_(
            "ttnn.to_layout",
            "topk_local_indices = ttnn.to_layout(topk_local_indices, ttnn.TILE_LAYOUT",
            [T([1, 1, 32, 32], "UINT32", "ROW_MAJOR"), lay("TILE")],
            {},
            T([1, 1, 32, 32], "UINT32"),
        )
        r_(
            "ttnn.gather",
            "ttnn.gather(",
            [T([1, 1, 32, G], "UINT32")],
            {"dim": lit(-1), "index": T([1, 1, 32, 32], "UINT32"), "out": T([1, 1, 32, 32], "UINT32")},
            T([1, 1, 32, 32], "UINT32"),
            nth=2,
        )
        r_(
            "ttnn.log",
            "log_global_exp_sum = ttnn.log(self.global_exp_sum",
            [T([1, 1, 1, 32])],
            {},
            T([1, 1, 1, 32]),
            nth=2,
        )
        r_(
            "ttnn.subtract",
            "ttnn.subtract(topk_values, global_max_bcast",
            [T([1, 1, 32, 32]), C1],
            {"output_tensor": T([1, 1, 32, 32])},
            T([1, 1, 32, 32]),
        )
        r_(
            "ttnn.subtract",
            "ttnn.subtract(\n",
            [T([1, 1, 32, 32]), C1],
            {"output_tensor": T([1, 1, 32, 32])},
            T([1, 1, 32, 32]),
        ) if False else None
        rec(
            "ttnn.subtract",
            src(LP, "self.topk_logprobs_output,", 1),
            reached,
            phase,
            shape,
            skus,
            [T([1, 1, 32, 32]), C1],
            {"output_tensor": T([1, 1, 32, 32])},
            outs=[T([1, 1, 32, 32])],
            notes=note,
            count=count,
        )


def penalty_update(shape, skus, reached, phase, count):
    cols = shape[1]
    v = vpd(cols)
    N = cols
    tok = T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")
    rec(
        "ttnn.reshape",
        src(PEN, "new_tokens = ttnn.reshape(new_tokens, [batch, 1]"),
        reached,
        phase,
        shape,
        skus,
        [tok, lit([32, 1])],
        {},
        outs=[T([32, 1], "UINT32", "ROW_MAJOR")],
        count=count,
    )
    rec(
        "ttnn.scatter_add",
        src(PEN, "counts_new = ttnn.scatter_add("),
        reached,
        phase,
        shape,
        skus,
        [
            T([32, 262144], "INT32", "ROW_MAJOR"),
            lit(1),
            T([32, 1], "UINT32", "ROW_MAJOR"),
            T([32, 1], "INT32", "ROW_MAJOR"),
        ],
        {},
        outs=[T([32, 262144], "INT32", "ROW_MAJOR")],
        notes="token bin counts over the full padded vocab (replicated)",
        count=count,
    )
    rec(
        "ttnn.tilize",
        src(PEN, "counts_new = ttnn.tilize("),
        reached,
        phase,
        shape,
        skus,
        [T([32, 262144], "INT32", "ROW_MAJOR")],
        {"use_low_perf": lit(False)},
        outs=[T([32, 262144], "INT32")],
        count=count,
    )
    rec(
        "ttnn.add",
        src(PEN, "counts = ttnn.add(counts, counts_new, output_tensor=counts"),
        reached,
        phase,
        shape,
        skus,
        [T([32, 262144], "INT32"), T([32, 262144], "INT32")],
        {"output_tensor": T([32, 262144], "INT32")},
        outs=[T([32, 262144], "INT32")],
        count=count,
    )
    rec(
        "ttnn.slice",
        src(PEN, "counts_sliced = ttnn.slice("),
        reached,
        phase,
        shape,
        skus,
        [
            T([32, 262144], "INT32"),
            T([2 * N // N * 2 // 2 * 1], "INT32", "ROW_MAJOR") if False else T([2], "INT32", "ROW_MAJOR"),
            T([2], "INT32", "ROW_MAJOR"),
        ],
        {"output_tensor": T([32, v], "INT32"), "slice_dim": lit(1), "num_devices": lit(N)},
        outs=[T([32, v], "INT32")],
        conf="inferred",
        notes="per-device vocab slice with runtime start/end tensors (2*N int32 sharded -> 2 per device)",
        count=count,
    )
    rec(
        "ttnn.gt",
        src(PEN, "mask = ttnn.gt(counts_sliced, 0, output_tensor=mask"),
        reached,
        phase,
        shape,
        skus,
        [T([32, v], "INT32"), lit(0)],
        {"output_tensor": T([32, v], "INT32")},
        outs=[T([32, v], "INT32")],
        count=count,
    )


def penalty_reset(shape, skus, reached, phase, count):
    v = vpd(shape[1])
    s = src(PEN, "self.output_mask = ttnn.mul(self.output_mask, 0, output_tensor=self.output_mask")
    for w in (v, 262144):
        rec(
            "ttnn.mul",
            s,
            reached,
            phase,
            shape,
            skus,
            [T([32, w], "INT32"), lit(0)],
            {"output_tensor": T([32, w], "INT32")},
            outs=[T([32, w], "INT32")],
            notes="reset_output_tokens: zero output_mask/output_counts (per-device vocab) and output_counts_gathered "
            "(full vocab)",
            count=count,
        )


# demo decode sampling: precompile all configs (penalties on/off x logprobs on/off; force-argmax disallowed since
# model_config has no SAMPLING_AG_CONFIG) on prefill_128; batch128 only the active config (traces already live)
for shape, skus in (WH48P, BH14, BH48):
    r = demo_id("prefill_128", shape)
    tok = T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")
    c = "precompile x4 configs, then per decode step (traced) for the active config"
    sampling_records(shape, skus, r, "decode", "BFLOAT8_B", tok, penalties=False, topk_lp=True, count=c, clone=True)
    sampling_records(
        shape,
        skus,
        r,
        "decode",
        "BFLOAT8_B",
        tok,
        penalties=True,
        topk_lp=False,
        count="precompile (penalties_on configs)",
    )
    penalty_update(shape, skus, r, "decode", "precompile (compile_token_update)")
    penalty_reset(shape, skus, r, "decode", "precompile")
r = demo_id("batch128", WH48P[0])
sampling_records(
    WH48P[0],
    WH48P[1],
    r,
    "decode",
    "BFLOAT8_B",
    T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"),
    penalties=False,
    topk_lp=False,
    count="per decode step (sampling_dp=4)",
)

# test_sampling ([4,8] only; skipped below 32 devices)
for shape, skus in (WH48, BH48):
    g = [f"{TS}::test_gpt_oss_greedy_sampling[device_params0-mesh_device0-sampling_params{i}-32]" for i in range(3)]
    sampling_records(shape, skus, g, "sampling", "BFLOAT8_B", None, penalties=False, topk_lp=False)
    rec(
        "ttnn.manual_seed",
        src(TS, "ttnn.manual_seed(seed, device=mesh_device"),
        g,
        "sampling",
        shape,
        skus,
        [lit(42)],
        {"device": lit("mesh_device"), "sub_core_grids": lit(None)},
        notes="test-side scalar seed",
    )
    st = [
        f"{TS}::test_gpt_oss_stochastic_sampling[device_params0-mesh_device0-sampling_params{i}-32]" for i in range(4)
    ] + [
        f"{TS}::test_gpt_oss_seed_determinism_batch_replay[device_params0-mesh_device0]",
        f"{TS}::test_gpt_oss_seed_determinism_across_requests[device_params0-mesh_device0]",
    ]
    sampling_records(
        shape, skus, st, "sampling", "BFLOAT16", None, penalties=False, topk_lp=False, count="x100 samples"
    )
    pn = [
        f"{TS}::test_gpt_oss_penalties[device_params0-mesh_device0-{p}]"
        for p in ("presence", "frequency", "repetition")
    ]
    sampling_records(shape, skus, pn, "sampling", "BFLOAT16", None, penalties=True, topk_lp=False)
    penalty_update(shape, skus, pn, "sampling", "")
    penalty_reset(shape, skus, pn, "sampling", "")
    lpo = [f"{TS}::test_gpt_oss_logprobs[device_params0-mesh_device0]"]
    sampling_records(shape, skus, lpo, "sampling", "BFLOAT16", None, penalties=False, topk_lp=False, old_lp=True)
    lpt = [f"{TS}::test_gpt_oss_topk_logprobs[device_params0-mesh_device0]"]
    sampling_records(shape, skus, lpt, "sampling", "BFLOAT16", None, penalties=False, topk_lp=True)

# ================================================================================================================
# 6. test_batched_prefill.py (BH 1x4 only) - batched_prefill.py helpers + direct CCL references
# ----------------------------------------------------------------------------------------------------------------
sh, sk = BH14
uv = src(BP, "return ttnn.reshape(x, (batch_size, 1, rows // batch_size, x.shape[-1]))")
fv = src(BP, "return ttnn.reshape(x, (1, 1, x.shape[0] * x.shape[-2], x.shape[-1]))")
cc4 = lambda dim, links, topo: {"cluster_axis": 1, "topology": topo, "num_links": links, "dim": dim, "ring_size": 4}
for B, S, scat in ((32, 128, False), (32, 256, False), (4, 1024, True)):
    r = [f"{TBP}::test_per_user_reduce_matches_batch1[1x4-{B}-{S}-{scat}]"]
    x = T([1, 1, B * S, H], "BFLOAT8_B")
    xb = T([B, 1, S, H], "BFLOAT8_B")
    rec("ttnn.reshape", uv, r, "prefill", sh, sk, [x, lit([B, 1, S, H])], {}, outs=[xb], notes="_user_view")
    rs = T([B, 1, S // 4, H], "BFLOAT8_B")
    if (B, S) == (32, 128):
        rec(
            "ttnn.experimental.reduce_scatter_minimal_direct",
            src(BP, "rs = ttnn.experimental.reduce_scatter_minimal_direct("),
            r,
            "prefill",
            sh,
            sk,
            [xb, lit(2)],
            {"cluster_axis": lit(1), "num_links": lit(2), "memory_config": M(DRAM)},
            outs=[rs],
            ccl=cc4(2, 2, None),
            notes="direct path: 4x90 bf8 tiles per user <= 512 KiB",
        )
    else:
        rec(
            "ttnn.reduce_scatter",
            src(BP, "return ttnn.reduce_scatter(x, 2, cluster_axis=cluster_axis"),
            r,
            "prefill",
            sh,
            sk,
            [xb, lit(2)],
            {
                "cluster_axis": lit(1),
                "num_links": lit(2),
                "topology": lit("Ring"),
                "chunks_per_sync": lit(128),
                "memory_config": M(DRAM),
            },
            outs=[rs],
            ccl=cc4(2, 2, "Ring"),
            notes="ring_reduce_scatter (input > 512 KiB -> chunks_per_sync=128)",
        )
    if not scat:
        rec(
            "ttnn.all_gather",
            src(BP, "out = ttnn.all_gather(rs, 2, cluster_axis=cluster_axis"),
            r,
            "prefill",
            sh,
            sk,
            [rs, lit(2)],
            {"cluster_axis": lit(1), "memory_config": M(DRAM)},
            outs=[xb],
            ccl=cc4(2, None, None),
        )
        rec("ttnn.reshape", fv, r, "prefill", sh, sk, [xb, lit([1, 1, B * S, H])], {}, outs=[x], notes="_flat_view")
        xu = T([1, 1, S, H], "BFLOAT8_B")
        rec(
            "ttnn.all_reduce",
            src(TBP, "ref = _per_device(ttnn.all_reduce(xu"),
            r,
            "prefill",
            sh,
            sk,
            [xu],
            {"num_links": lit(1), "topology": lit("Ring"), "cluster_axis": lit(1)},
            outs=[xu],
            ccl=cc4(None, 1, "Ring"),
            notes="batch-1 reference, users 0,5,31",
            count="x3 users",
        )
    else:
        rec(
            "ttnn.reshape",
            fv,
            r,
            "prefill",
            sh,
            sk,
            [rs, lit([1, 1, B * S // 4, H])],
            {},
            outs=[T([1, 1, B * S // 4, H], "BFLOAT8_B")],
            notes="_flat_view",
        )
        xu = T([1, 1, S, H], "BFLOAT8_B")
        rec(
            "ttnn.reduce_scatter",
            src(TBP, "ref = _per_device(ttnn.reduce_scatter(xu"),
            r,
            "prefill",
            sh,
            sk,
            [xu, lit(2)],
            {"cluster_axis": lit(1), "num_links": lit(1), "topology": lit("Ring")},
            outs=[T([1, 1, S // 4, H], "BFLOAT8_B")],
            ccl=cc4(2, 1, "Ring"),
            notes="batch-1 reference, users 0,3",
            count="x2 users",
        )

cfg_hifi4 = {
    "k": "cfg",
    "kind": "WormholeComputeKernelConfig",
    "fields": {"math_fidelity": "HiFi4", "math_approx_mode": False, "fp32_dest_acc_en": True, "packer_l1_acc": False},
}
for sp in (False, True):
    r = [f"{TBP}::test_last_token_rows[1x4-{sp}]"]
    rows = 32768 // 4 if sp else 32768
    if sp:
        x = T([1, 1, 32768, H], "BFLOAT8_B")
        rec(
            "ttnn.reshape",
            uv,
            r,
            "prefill",
            sh,
            sk,
            [x, lit([32, 1, 1024, H])],
            {},
            outs=[T([32, 1, 1024, H], "BFLOAT8_B")],
            notes="partition_users -> _user_view",
        )
        rec(
            "ttnn.mesh_partition",
            src(BP, "return _flat_view(ttnn.mesh_partition(_user_view(x, batch_size), 2"),
            r,
            "prefill",
            sh,
            sk,
            [T([32, 1, 1024, H], "BFLOAT8_B"), lit(2)],
            {"cluster_axis": lit(1)},
            outs=[T([32, 1, 256, H], "BFLOAT8_B")],
            ccl=cc4(2, None, None),
            notes="mesh_partition: per-device slice along the axis (listed as CCL-like per SCHEMA)",
        )
        rec(
            "ttnn.reshape",
            fv,
            r,
            "prefill",
            sh,
            sk,
            [T([32, 1, 256, H], "BFLOAT8_B"), lit([1, 1, 8192, H])],
            {},
            outs=[T([1, 1, 8192, H], "BFLOAT8_B")],
            notes="_flat_view",
        )
    rec(
        "ttnn.matmul",
        src(BP, "picked = ttnn.matmul("),
        r,
        "prefill",
        sh,
        sk,
        [T([1, 1, 32, rows], "BFLOAT16"), T([1, 1, rows, H], "BFLOAT8_B")],
        {"dtype": dt("BFLOAT8_B"), "memory_config": M(DRAM), "compute_kernel_config": cfg_hifi4},
        outs=[T([1, 1, 32, H], "BFLOAT8_B")],
        notes="one-hot last-token row selection",
    )
    if sp:
        rec(
            "ttnn.all_reduce",
            src(BP, "summed = ttnn.all_reduce("),
            r,
            "prefill",
            sh,
            sk,
            [T([1, 1, 32, H], "BFLOAT8_B")],
            {"topology": lit("Ring"), "cluster_axis": lit(1), "memory_config": M(DRAM)},
            outs=[T([1, 1, 32, H], "BFLOAT8_B")],
            ccl=cc4(None, None, "Ring"),
        )

# ================================================================================================================
# 7. test_ccl_manager.py ([1,4] on wh_llmbox (8 devices, not a Galaxy) and bh_quietbox_2)
# ----------------------------------------------------------------------------------------------------------------
for shape, skus in (WH14, BH14):
    r1 = [f"{TCCL}::test_ccl_manager_allreduce_after_l1_poison[1x4]"]
    r2 = [f"{TCCL}::test_prefill_attention_allreduce_after_l1_poison[1x4]"]
    for shp in ((1024, 1024), (256, 256), (32, 1024), (32, 32)):
        rec(
            "ttnn.full",
            src(TCCL, "ttnn.full("),
            r1 + r2,
            "setup",
            shape,
            skus,
            [lit(list(shp))],
            {
                "fill_value": lit("nan"),
                "dtype": dt("BFLOAT16"),
                "layout": lay("TILE"),
                "device": lit("mesh_device"),
                "memory_config": M(L1),
            },
            outs=[T(list(shp), "BFLOAT16", "TILE", L1)],
            notes="L1 poisoning loop until allocation fails",
            count="many (until L1 is full)",
        )
    for S in (128, 512, 1024, 2048):
        x = T([1, 1, S, 2944])
        rec(
            "ttnn.experimental.reduce_scatter_minimal_async",
            src(CFG, "scattered = ttnn.experimental.reduce_scatter_minimal_async("),
            r1,
            "prefill",
            shape,
            skus,
            [x],
            {
                "dim": lit(3),
                "multi_device_global_semaphore": lit("ccl_manager rs ping-pong"),
                "num_links": lit(1),
                "memory_config": M(DRAM),
                "topology": lit("Ring"),
                "cluster_axis": lit(1),
                "barrier_semaphore": lit("ccl_manager barrier"),
            },
            outs=[T([1, 1, S, 736])],
            ccl={"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
            notes="MeshConfig.allreduce (pad_size=0)",
            count="x2 reps",
        )
        rec(
            "ttnn.experimental.all_gather_async",
            src(CFG, "gathered = ttnn.experimental.all_gather_async("),
            r1,
            "prefill",
            shape,
            skus,
            [T([1, 1, S, 736])],
            {
                "dim": lit(3),
                "cluster_axis": lit(1),
                "mesh_device": lit("mesh_device"),
                "topology": lit("Ring"),
                "multi_device_global_semaphore": lit("ccl_manager ag ping-pong"),
                "num_links": lit(1),
                "memory_config": M(DRAM),
                "barrier_semaphore": lit("ccl_manager barrier"),
            },
            outs=[x],
            ccl={"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
            notes="MeshConfig.allreduce",
            count="x2 reps",
        )
    for S in (128, 1024, 2048, 8192):
        x = T([1, 1, S, H], "BFLOAT8_B")
        rec(
            "ttnn.all_reduce",
            src(TCCL, "out = ttnn.all_reduce("),
            r2,
            "prefill",
            shape,
            skus,
            [x],
            {"num_links": lit(1), "topology": lit("Ring"), "cluster_axis": lit(1), "memory_config": M(DRAM)},
            outs=[x],
            ccl={"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": None, "ring_size": 4},
            count="x2 reps",
        )

# ================================================================================================================
# merge identical records
# ----------------------------------------------------------------------------------------------------------------


def key(r):
    return json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]["shape"], r["phase"]], sort_keys=True)


merged = {}
order = []
for r in records:
    k = key(r)
    if k not in merged:
        merged[k] = r
        order.append(k)
        continue
    m = merged[k]
    for s in r["source"].split("; "):
        if s not in m["source"].split("; "):
            m["source"] += "; " + s
    for x in r["reached_from"]:
        if x not in m["reached_from"]:
            m["reached_from"].append(x)
    for s in r["mesh"]["skus"]:
        if s not in m["mesh"]["skus"]:
            m["mesh"]["skus"].append(s)
    rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
    if rank[r["confidence"]] > rank[m["confidence"]]:
        m["confidence"] = r["confidence"]
    if r["notes"] and r["notes"] not in m["notes"]:
        m["notes"] = (m["notes"] + " | " + r["notes"]).strip(" |")
    if r.get("count_hint") and r["count_hint"] not in m.get("count_hint", ""):
        m["count_hint"] = (m.get("count_hint", "") + " | " + r["count_hint"]).strip(" |")
out_records = [merged[k] for k in order]

skipped = [
    {
        "op": "ttnn.from_torch/as_tensor/copy_host_to_device_tensor/to_device",
        "source": "models/demos/gpt_oss/tt/model.py",
        "reason": "host<->device transfers excluded by instructions",
    },
    {
        "op": "ttnn.begin_trace_capture/end_trace_capture/execute_trace",
        "source": GEN,
        "reason": "trace control excluded; ops inside traces are recorded",
    },
    {"op": "ttnn.empty", "source": HRB + ":53", "reason": "allocation only (DecodeHostReadback source/dest buffers)"},
    {
        "op": "ttnn.create_global_semaphore",
        "source": "models/demos/gpt_oss/tt/ccl.py:50",
        "reason": "semaphore creation excluded",
    },
    {
        "op": "ttnn.unsqueeze_to_4D (host tensor)",
        "source": MODELPY + ":1372",
        "reason": "applied to a host tensor (device=None) in prepare_decode_inputs_host; no kernel",
    },
]

notes = """Fork C (model glue/demo/generator/sampling + test_batched_prefill + test_ccl_manager).
Key resolutions: gpt-oss-120b has 128 experts -> fused_decode, dense batched decode, routed prefill, sequence-parallel
prefill, batched (multi-user) prefill and select_last_tile_by_matmul are all OFF (they require 32 experts / 20b); release
defaults (GPT_OSS_* switches) are 20b-only, so prefill_residual_bf16=False -> in-place residual adds. tt/batched_decode.py
and the fused-decode/terminal paths are therefore not reached by 120b model code (only by their own unit tests: fork D).
Demo (text_demo.py, CI=true): prefill_128 on wh_galaxy_perf/bh_quietbox_2/bh_galaxy; batch128 only on wh_galaxy_perf.
Prefill trace only on TG (WH 4x8, 120b trace seq lens {T3K,TG}:[128]); BH meshes run eager prefill with
get_last_token=(last//32)*32. On-device sampling: per-device padded vocab = 32768 (TP8) / 65536 (TP4), both <=64K, so
SamplingGenerator is built (sub_core_grids None, tt_ccl None -> ttnn.all_gather, force-argmax disallowed because
model_config has no SAMPLING_AG_CONFIG -> top-k path even for greedy). Decode-trace preparation precompiles all
penalties x logprobs configs before the first prefill (prefill_128); logprobs ops only on 8/32-device meshes.
batch128: row-sharded batched prefill (8 users x 128 tokens per row per iteration, 4 iterations, traced, skip_lm_head
since sampling_params given and prompts end with the harmony assistant header - assumed), sampling_dp=4.
Mesh notes: Galaxy runs open a (4,8) mesh (parametrize_mesh_with_fabric picks the largest shape), recorded as [4,8].
test_model on bh_quietbox_2 opens (1,1) (its shape list has no (1,4)); its decode case only runs on WH 4x8.
UNRESOLVED / gaps: (1) MoE and attention output dtypes/memory for the residual adds are inferred (forks A/B own them);
(2) prompt token lengths not computed (tokenizer needed) -> BH demo get_last_token slice start and batch128 fixed_glt
slices are expr/unresolved; (3) sampling logprobs global-stats ops: the sum-exp all_gather/reshape/to_layout repeats
merge with the max-path records (same shapes); (4) all_gather topology/num_links in sampling left as ttnn defaults (null);
(5) test_batched_prefill::test_batched_router_matches_batch1 runs TopKRouter (fork B scope, 32-expert config) - not
recorded here; (6) generator-internal ops of paths not hit in CI (chunked prefill, vision, grammar) not recorded;
(7) RotarySetup / get_rot_mats / rms_norm / attention / MoE internals belong to forks A/B.
"""

out = {"cluster": "gpt_oss", "records": out_records, "skipped": skipped, "notes": notes}
json.dump(out, open(OUT, "w"), indent=1)
print(len(records), "raw ->", len(out_records), "records;", len({r["op"] for r in out_records}), "ops")
print(sorted({r["op"] for r in out_records}))
