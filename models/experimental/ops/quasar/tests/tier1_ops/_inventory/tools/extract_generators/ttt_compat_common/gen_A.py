# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math
from collections import OrderedDict

OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/A_ttt_unit.json"
MESH = {"shape": [1, 1], "skus": ["wh_n150"]}
MODEL = ["llama3.1-8b"]
TT = "models/ttt_compat/tests/"
TTD = "models/ttt_compat/tt/"

BF16, BF8, BF4, I32, U32 = "BFLOAT16", "BFLOAT8_B", "BFLOAT4_B", "INT32", "UINT32"


# ---------------- encoding helpers ----------------
def mem(layout="INTERLEAVED", buffer="DRAM", grid=None, shape=None, orient="ROW_MAJOR"):
    shard = None if grid is None else {"grid": grid, "shape": shape, "orientation": orient}
    return {"layout": layout, "buffer": buffer, "shard": shard}


DRAM = mem()
L1 = mem(buffer="L1")
L1WS = mem("WIDTH_SHARDED", "L1")  # ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG (no spec)
L1HS = mem("HEIGHT_SHARDED", "L1")  # ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG (no spec)


def ws(grid, shape, buffer="L1"):
    return mem("WIDTH_SHARDED", buffer, grid, shape)


def hs(grid, shape):
    return mem("HEIGHT_SHARDED", "L1", grid, shape)


def bs(grid, shape):
    return mem("BLOCK_SHARDED", "L1", grid, shape)


def M(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def T(shape, dtype=BF16, layout="TILE", m=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": m}


def TL(*ts):
    return {"k": "tlist", "v": list(ts)}


def lit(v):
    return {"k": "lit", "v": v}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def sl(*v):
    return {"k": "slices", "v": [list(x) for x in v]}


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def ck(fid, approx, fp32, l1):
    return cfg(
        "WormholeComputeKernelConfig",
        math_fidelity=fid,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1,
    )


CK_HIFI2 = ck("HiFi2", True, True, True)  # compute_kernel_config_hifi2
CK_HIFI2_FP16 = ck("HiFi2", False, False, True)  # compute_kernel_config_hifi2_fp16
CK_LOFI = ck("LoFi", False, False, True)
CK_HIFI4 = ck("HiFi4", False, True, True)
CK_NORM = ck("HiFi2", False, True, True)  # RMSNorm.compute_kernel_config_hifi2
CK_LMHEAD = ck("HiFi2", False, False, True)
CK_EXTRACT = ck("HiFi4", False, True, False)


def dram_mm(in0_bw, pcM, pcN):
    return cfg(
        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
        in0_block_w=in0_bw,
        per_core_M=pcM,
        per_core_N=pcN,
        fused_activation=None,
        num_workers_per_dram_bank=1,
    )


def mm2d(in0_bw, sub_w, pcM, pcN, fuse_batch):
    return cfg(
        "MatmulMultiCoreReuseMultiCastProgramConfig",
        compute_with_storage_grid_size=[8, 8],
        in0_block_w=in0_bw,
        out_subblock_h=1,
        out_subblock_w=sub_w,
        per_core_M=pcM,
        per_core_N=pcN,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=fuse_batch,
    )


MINIMAL = cfg(
    "MinimalMatmulConfig",
    M_block_size=4,
    K_block_size=8,
    N_block_size=8,
    subblock_h=1,
    subblock_w=4,
    compute_with_storage_grid_size=[8, 8],
)


def ln(grid, sub_w, block_h, block_w):
    return cfg(
        "LayerNormShardedMultiCoreProgramConfig",
        compute_with_storage_grid_size=grid,
        subblock_w=sub_w,
        block_h=block_h,
        block_w=block_w,
        inplace=False,
    )


def sdpa(q, k):
    return cfg(
        "SDPAProgramConfig",
        compute_with_storage_grid_size=[8, 8],
        q_chunk_size=q,
        k_chunk_size=k,
        exp_approx_mode=False,
    )


# ---------------- resolved Llama-3.1-8B / N150 constants ----------------
G84 = [[0, 0, 7, 3]]  # 32 cores: dram_shard_core_grid_for_k(4096) -> CoreGrid(x=8,y=4)
G88 = [[0, 0, 7, 7]]  # 64 cores: find_grid_k_n(128,448) -> 8x8
DRAM12 = [[0, 0, 11, 0]]
RES_MEM = ws(G84, [32, 128])  # decode residual == attn input == attn-norm sharded out
MLPIN_MEM = ws(G88, [32, 64])  # ff-norm sharded out == MLP input == lm_head input
FF13OUT_MEM = ws(G88, [32, 224])  # DRAM-sharded FF1/FF3 output (7 tiles/core), inferred
FF2OUT_MEM = ws(G88, [32, 64])
QKVOUT_MEM = ws([[0, 0, 7, 3]], [32, 192])  # inferred (6 tiles/core x 32)
WOOUT_MEM = ws(G84, [32, 128])
EPS = 1e-05
SCALE = 128**-0.5
W_RMS = T([1, 1, 128, 32], BF16, "ROW_MAJOR", DRAM)


def w_ff13(dtype):
    return T([1, 1, 4096, 14336], dtype, "TILE", ws(DRAM12, [4096, 1216], "DRAM"))


W_FF2 = T([1, 1, 14336, 4096], BF8, "TILE", ws(DRAM12, [14336, 352], "DRAM"))
W_QKV = T([1, 1, 4096, 6144], BF8, "TILE", ws(DRAM12, [4096, 512], "DRAM"))
W_O = T([1, 1, 4096, 4096], BF8, "TILE", ws(DRAM12, [4096, 352], "DRAM"))
W_LM = T([4096, 42752], BF8, "TILE", ws(DRAM12, [4096, 3584], "DRAM"))

PAGED_KV = T([1024, 8, 32, 128], BF8, "TILE", DRAM)

records = []


def R(op, source, reached, phase, args, kwargs=None, outs=None, conf="resolved", notes="", count=None):
    r = OrderedDict()
    r["op"] = op
    r["source"] = source
    r["reached_from"] = list(reached)
    r["models"] = MODEL
    r["phase"] = phase
    r["mesh"] = MESH
    r["multi_device"] = False
    r["args"] = args
    r["kwargs"] = kwargs or {}
    r["outs"] = outs or []
    if count:
        r["count_hint"] = count
    r["confidence"] = conf
    r["notes"] = notes
    records.append(r)


# ---------------- module emitters ----------------
def emit_rmsnorm_decode(x_mem, out_mem, lncfg, reached, which, count=None):
    # DistributedNorm (1x1, not multichip): to_memory_config(x, sharded_output_config) then sharded rms_norm
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/distributed_norm.py:164",
        reached,
        "decode",
        [T([1, 1, 32, 4096], BF16, "TILE", x_mem), M(out_mem)],
        {},
        [T([1, 1, 32, 4096], BF16, "TILE", out_mem)],
        notes=f"DistributedNorm {which} norm, decode: single device -> to_memory_config to sharded_output_config",
        count=count,
    )
    R(
        "ttnn.rms_norm",
        "models/common/rmsnorm.py:212",
        reached,
        "decode",
        [T([1, 1, 32, 4096], BF16, "TILE", out_mem)],
        {
            "epsilon": lit(EPS),
            "weight": W_RMS,
            "program_config": lncfg,
            "memory_config": M(out_mem),
            "compute_kernel_config": CK_NORM,
        },
        [T([1, 1, 32, 4096], BF16, "TILE", out_mem)],
        notes=f"{which} norm decode: in_sharded/out_sharded; program_config = create_sharded_norm_config(grid); weight [1,1,dim/32,32] RM bf16",
        count=count,
    )


def emit_rmsnorm_prefill(S, reached, which, eps=EPS, dim=4096, distnorm=True, count=None, phase="prefill"):
    x = T([1, 1, S, dim], BF16, "TILE", DRAM)
    if distnorm:
        R(
            "ttnn.to_memory_config",
            "models/ttt_compat/tt/distributed_norm.py:164",
            reached,
            phase,
            [x, M(DRAM)],
            {},
            [x],
            notes=f"DistributedNorm {which} prefill: input_mem_cfg=DRAM (no-op move)",
            count=count,
        )
    w = T([1, 1, dim // 32, 32], BF16, "ROW_MAJOR", DRAM)
    rows, wt = S // 32, dim // 32
    short = S % 32 == 0 and dim % 32 == 0 and rows <= 4 and rows <= 8 and wt >= 16
    cols = None
    if short:
        cols = max(c for c in range(1, 9) if wt % c == 0)
        short = cols > 1
    if short:
        bw = wt // cols
        sw = max(b for b in range(1, 5) if bw % b == 0)
        bm = bs([[0, 0, cols - 1, rows - 1]], [S // rows, dim // cols])
        xb = T([1, 1, S, dim], BF16, "TILE", bm)
        R(
            "ttnn.to_memory_config",
            "models/common/rmsnorm.py:199",
            reached,
            phase,
            [x, M(bm)],
            {},
            [xb],
            notes=f"RMSNorm short-prefill block config: seq {S} -> CoreGrid(y={rows},x={cols}) BLOCK",
            count=count,
        )
        R(
            "ttnn.rms_norm",
            "models/common/rmsnorm.py:200",
            reached,
            phase,
            [xb],
            {
                "epsilon": lit(eps),
                "weight": w,
                "program_config": ln([cols, rows], sw, 1, bw),
                "memory_config": M(bm),
                "compute_kernel_config": CK_NORM,
            },
            [xb],
            notes="short-prefill block-sharded rms_norm (<=4 tile rows)",
            count=count,
        )
        R(
            "ttnn.to_memory_config",
            "models/common/rmsnorm.py:209",
            reached,
            phase,
            [xb, M(DRAM)],
            {},
            [x],
            notes="back to the input's interleaved memory config",
            count=count,
        )
    else:
        R(
            "ttnn.rms_norm",
            "models/common/rmsnorm.py:212",
            reached,
            phase,
            [x],
            {"epsilon": lit(eps), "weight": w, "compute_kernel_config": CK_NORM},
            [x],
            notes="interleaved rms_norm (program_config/memory_config None)",
            count=count,
        )


def emit_mlp_decode(xdtype, ff13_dtype, ff13_ck, reached, note, count=None):
    x = T([1, 1, 32, 4096], xdtype, "TILE", MLPIN_MEM)
    o13 = T([1, 1, 32, 14336], BF16, "TILE", FF13OUT_MEM)
    pc13 = dram_mm(2, 1, 7)
    R(
        "ttnn.linear",
        "models/ttt_compat/tt/mlp.py:207; models/ttt_compat/tt/mlp.py:224",
        reached,
        "decode",
        [x, w_ff13(ff13_dtype)],
        {"dtype": dt(BF16), "compute_kernel_config": ff13_ck, "program_config": pc13, "memory_config": M(L1WS)},
        [o13],
        count="x2 (w1, w3)" + (f"; {count}" if count else ""),
        notes="MLP decode FF1/FF3 DRAM-sharded matmul: dram_matmul_config(m=32,k=4096,n=14336,num_cores=64): "
        "dram_decode_in0_block_w -> 2, per_core_N=7; output shard inferred [32,224] on 8x8. " + note,
    )
    w2in = T([1, 1, 32, 14336], BF8, "TILE", FF13OUT_MEM)
    R(
        "ttnn.multiply",
        "models/ttt_compat/tt/mlp.py:318",
        reached,
        "decode",
        [o13, o13],
        {"input_tensor_a_activations": {"k": "acts", "v": ["silu"]}, "dtype": dt(BF8), "memory_config": M(FF13OUT_MEM)},
        [w2in],
        conf="inferred",
        count=count,
        notes="ttnn.mul(w1_out, w3_out, silu on a); dtype = activation_dtype(None) or bfloat8_b; memory_config=w1_out.memory_config() (shard spec inferred)",
    )
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/mlp.py:328",
        reached,
        "decode",
        [w2in, M(ws(G88, [32, 224]))],
        {},
        [w2in],
        conf="inferred",
        count=count,
        notes="get_mlp_binary_mult_mem_config(decode): (32, 14336/64) on mlp2_core_grid 8x8 (no-op if already matching)",
    )
    o2 = T([1, 1, 32, 4096], BF16, "TILE", FF2OUT_MEM)
    R(
        "ttnn.linear",
        "models/ttt_compat/tt/mlp.py:379",
        reached,
        "decode",
        [w2in, W_FF2],
        {
            "compute_kernel_config": CK_HIFI2_FP16,
            "dtype": dt(BF16),
            "program_config": dram_mm(7, 1, 2),
            "memory_config": M(L1WS),
        },
        [o2],
        count=count,
        notes="MLP decode FF2: dram_matmul_config(m=32,k=14336,n=4096,num_cores=64): in0_block_w 7 (per_core_k), per_core_N 2; LI_FF2=HIFI2_FP16",
    )
    R(
        "ttnn.reshape",
        "models/ttt_compat/tt/mlp.py:426",
        reached,
        "decode",
        [o2, lit([1, 1, 32, 4096])],
        {},
        [o2],
        count=count,
        notes="no-op reshape (dims 0/1 already 1)",
    )
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/mlp.py:431",
        reached,
        "decode",
        [o2, M(RES_MEM)],
        {},
        [T([1, 1, 32, 4096], BF16, "TILE", RES_MEM)],
        count=count,
        notes="get_mlp_output_mem_config(decode) -> residual mem (32,128) on 8x4",
    )


def emit_mlp_prefill(S, xdtype, reached, note="", count=None, ff13_dtype=BF8, ff13_ck=CK_HIFI2_FP16):
    x = T([1, 1, S, 4096], xdtype, "TILE", DRAM)
    if S >= 512:
        n = S // 512
        xs = T([1, n, 512, 4096], xdtype, "TILE", DRAM)
        R(
            "ttnn.reshape",
            "models/ttt_compat/tt/mlp.py:195",
            reached,
            "prefill",
            [x, lit([1, n, 512, -1])],
            {},
            [xs],
            count=count,
            notes="prefill_len_cutoff=512 (N150 Llama-3.1-8B)",
        )
        lead, m = [1, n, 512], 512
    else:
        xs, lead, m = x, [1, 1, S], S
    pc1 = mm2d(4 if S >= 512 else 8, 4, math.ceil(m / 256), 56, False)
    o13 = T(lead + [14336], BF16, "TILE", DRAM)
    R(
        "ttnn.linear",
        "models/ttt_compat/tt/mlp.py:207; models/ttt_compat/tt/mlp.py:224",
        reached,
        "prefill",
        [xs, w_ff13(ff13_dtype)],
        {"dtype": dt(BF16), "compute_kernel_config": ff13_ck, "program_config": pc1, "memory_config": M(DRAM)},
        [o13],
        count="x2 (w1, w3)" + (f"; {count}" if count else ""),
        notes=f"MLP prefill FF1/FF3: matmul_config(m={m},k=4096,n=14336,grid=find_prefill_grid(8,128)=(8,8)); in0_block_w "
        f"{'4 (N150 8B seq>=cutoff)' if S >= 512 else '8 (find_largest_divisor(16))'}; per_core_N=ceil(14336/256)=56. "
        + note,
    )
    w2in = T(lead + [14336], BF8, "TILE", DRAM)
    R(
        "ttnn.multiply",
        "models/ttt_compat/tt/mlp.py:318",
        reached,
        "prefill",
        [o13, o13],
        {"input_tensor_a_activations": {"k": "acts", "v": ["silu"]}, "dtype": dt(BF8), "memory_config": M(DRAM)},
        [w2in],
        count=count,
        notes="ttnn.mul with silu on input a",
    )
    if S > 128:
        o2 = T(lead + [4096], BF8, "TILE", DRAM)
        R(
            "ttnn.experimental.minimal_matmul",
            "models/ttt_compat/tt/mlp.py:368",
            reached,
            "prefill",
            [w2in, W_FF2],
            {"compute_kernel_config": CK_HIFI2_FP16, "config": MINIMAL},
            [o2],
            count=count,
            notes="use_minimal_prefill_matmul(seq>128); dtype=None -> inherits bf8; minimal_prefill_matmul_blocks(WH,1dev,8x8)=(4,4); grid mlp2_grid=(8,8)",
        )
    else:
        o2 = T(lead + [4096], BF16, "TILE", DRAM)
        R(
            "ttnn.linear",
            "models/ttt_compat/tt/mlp.py:379",
            reached,
            "prefill",
            [w2in, W_FF2],
            {
                "compute_kernel_config": CK_HIFI2_FP16,
                "dtype": dt(BF16),
                "program_config": mm2d(8, 4, 1, 16, False),
                "memory_config": M(DRAM),
            },
            [o2],
            count=count,
            notes="seq<=128: linear with matmul_config(m=128,k=14336,n=4096,grid=(8,8)), per_core_N=16",
        )
    R(
        "ttnn.reshape",
        "models/ttt_compat/tt/mlp.py:426",
        reached,
        "prefill",
        [o2, lit([1, 1, S, 4096])],
        {},
        [T([1, 1, S, 4096], o2["dtype"], "TILE", DRAM)],
        count=count,
        notes="flatten to [1,1,S,dim]",
    )
    return o2["dtype"]


def rope_decode(B, rope, max_seq, reached, count=None):
    """RotarySetup / HfRotarySetup.get_rot_mats (test-side or model-side)"""
    if rope == "mllama":
        n = 2 * B  # use_qk_fused doubles batch
        npad = max(32, math.ceil(n / 32) * 32)
        grid = [[0, 0, 0, 0], [1, 0, 1, 0]] if B == 1 else [[0, 0, 7, 3], [0, 4, 7, 7]]
        src = "models/ttt_compat/tt/rope.py"
        lines = (998, 1009, 1013, 1024, 1027)
    else:
        n = B
        npad = B
        grid = [[0, 0, 0, 0]] if B == 1 else [[0, 0, 7, 3]]
        src = "models/ttt_compat/tt/rope.py"
        lines = (718, 725, 728, 744, 747)
    tbl = T([1, 1, max_seq, 128], BF16, "ROW_MAJOR", DRAM)
    idx = T([1, npad], U32, "ROW_MAJOR", DRAM)
    e = T([1, npad, 128], BF16, "TILE", DRAM)
    c = "x2 (cos, sin)" + (f"; {count}" if count else "")
    R(
        "ttnn.embedding",
        f"{src}:{lines[0]}; {src}:{lines[0] + 3}",
        reached,
        "decode",
        [idx, tbl],
        {"layout": lay("TILE"), "memory_config": M(DRAM)},
        [e],
        count=c,
        notes=f"{'RotarySetup (use_qk_fused: positions repeated x2, padded to 32)' if rope == 'mllama' else 'HfRotarySetup'} cos/sin row gather from ROW_MAJOR table [1,1,max_seq_len={max_seq},128]",
    )
    e4 = T([1, 1, npad, 128], BF16, "TILE", DRAM)
    R("ttnn.unsqueeze_to_4D", f"{src}:{lines[1]}; {src}:{lines[1] + 1}", reached, "decode", [e], {}, [e4], count=c)
    tr = T([1, npad, 1, 128], BF16, "TILE", DRAM)
    R(
        "ttnn.transpose",
        f"{src}:{lines[2]}; {src}:{lines[2] + 1}",
        reached,
        "decode",
        [e4, lit(1), lit(2)],
        {},
        [tr],
        count=c,
    )
    cur = tr
    if n % 32 != 0:
        cur = T([1, n, 1, 128], BF16, "TILE", DRAM)
        R(
            "ttnn.Tensor.__getitem__",
            f"{src}:{lines[3]}; {src}:{lines[3] + 1}",
            reached,
            "decode",
            [tr, sl([0, 1, 1], [0, n, 1], [0, 1, 1], [0, 128, 1])],
            {},
            [cur],
            count=c,
            notes="batch_size_per_device_group % 32 != 0 -> slice to real batch",
        )
    hm = hs(grid, [32, 128])
    R(
        "ttnn.interleaved_to_sharded",
        f"{src}:{lines[4]}; {src}:{lines[4] + 3}",
        reached,
        "decode",
        [cur, M(hm)],
        {},
        [T([1, n, 1, 128], BF16, "TILE", hm)],
        count=c,
        notes="HEIGHT (32,head_dim) on "
        + (
            "qk_fused_core_ranges(B) (Q cores then K cores)"
            if rope == "mllama"
            else "num_cores_to_corerangeset(B, 8x8, row_wise)"
        ),
    )
    return T([1, n, 1, 128], BF16, "TILE", hm)


def attn_decode(B, rope, paged, reached, max_seq=256, count=None):
    x = T([1, 1, 32, 4096], BF16, "TILE", RES_MEM)
    qkv = T([1, 1, 32, 6144], BF16, "TILE", QKVOUT_MEM)
    R(
        "ttnn.linear",
        "models/ttt_compat/tt/attention.py:888",
        reached,
        "decode",
        [x, W_QKV],
        {
            "memory_config": M(L1WS),
            "program_config": dram_mm(4, 1, 6),
            "compute_kernel_config": CK_HIFI2,
            "dtype": dt(BF16),
        },
        [qkv],
        count=count,
        notes="QKV decode DRAM-sharded: dram_matmul_config(m=32,k=4096,n=6144,num_cores=32 attn_input_grid 8x4): in0_block_w 4, per_core_N 6; LI_QKV_DECODE=HIFI2; output shard inferred",
    )
    qkv_i = T([1, 1, 32, 6144], BF16, "TILE", L1)
    R(
        "ttnn.sharded_to_interleaved",
        "models/ttt_compat/tt/attention.py:933",
        reached,
        "decode",
        [qkv, M(L1), dt(BF16)],
        {},
        [qkv_i],
        count=count,
    )
    qkv_r = T([1, 1, B, 6144], BF16, "TILE", L1)
    R(
        "ttnn.reshape",
        "models/ttt_compat/tt/attention.py:939",
        reached,
        "decode",
        [qkv_i, lit([1, 1, B, 6144]), lit([1, 1, 32, 6144])],
        {},
        [qkv_r],
        count=count,
        notes="track unpadded batch (logical B, padded 32)",
    )
    bgrid = [[0, 0, 0, 0]] if B == 1 else [[0, 0, 7, 3]]
    q0 = T([1, B, 32, 128], BF16, "TILE", hs(bgrid, [32, 128]))
    k0 = T([1, B, 8, 128], BF16, "TILE", hs(bgrid, [32, 128]))
    R(
        "ttnn.experimental.nlp_create_qkv_heads_decode",
        "models/ttt_compat/tt/attention.py:950",
        reached,
        "decode",
        [qkv_r],
        {"num_heads": lit(32), "num_kv_heads": lit(8), "memory_config": M(L1HS)},
        [q0, k0, k0],
        conf="inferred",
        count=count,
        notes="WH: get_attn_create_head_output_mem_config = L1_HEIGHT_SHARDED_MEMORY_CONFIG (op picks B cores, [32,128] shards; output grids inferred)",
    )
    cos = rope_decode(B, rope, max_seq, reached, count)
    if rope == "mllama":
        qr = [[0, 0, 0, 0]] if B == 1 else [[0, 0, 7, 3]]
        kr = [[1, 0, 1, 0]] if B == 1 else [[0, 4, 7, 7]]
        qm, km = hs(qr, [32, 128]), hs(kr, [32, 128])
        q1, k1 = T(q0["shape"], BF16, "TILE", qm), T(k0["shape"], BF16, "TILE", km)
        R(
            "ttnn.to_memory_config",
            "models/ttt_compat/tt/attention.py:778",
            reached,
            "decode",
            [q0, M(qm)],
            {},
            [q1],
            conf="inferred",
            count=count,
            notes="to_qk_fused_memory_config: Q -> qk_fused_core_ranges(B)[0]",
        )
        R(
            "ttnn.to_memory_config",
            "models/ttt_compat/tt/attention.py:779",
            reached,
            "decode",
            [k0, M(km)],
            {},
            [k1],
            conf="inferred",
            count=count,
            notes="to_qk_fused_memory_config: K (8 heads padded to 32 rows) -> K cores after Q cores",
        )
        tgrid = [[0, 0, 0, 0], [1, 0, 1, 0]] if B == 1 else [[0, 0, 7, 3], [0, 4, 7, 7]]
        trans = T([1, 1, 64 * B, 32], BF16, "TILE", hs(tgrid, [32, 32]))
        R(
            "ttnn.experimental.rotary_embedding_llama_fused_qk",
            "models/ttt_compat/tt/attention.py:799",
            reached,
            "decode",
            [q1, k1, cos, cos, trans],
            {},
            [q1, k1],
            count=count,
            notes="RotarySetup.transformation_mat: get_rot_transformation_mat(32) repeated over 2B cores, HEIGHT (32,32)",
        )
        R(
            "ttnn.experimental.paged_fused_update_cache",
            "models/ttt_compat/tt/attention.py:991",
            reached,
            "decode",
            [
                PAGED_KV if paged else T([B, 8, max_seq, 128], BF8),
                k1,
                PAGED_KV if paged else T([B, 8, max_seq, 128], BF8),
                k0,
            ],
            dict(
                {"update_idxs_tensor": T([B], I32, "ROW_MAJOR", DRAM)},
                **({"page_table": T([B, 1024 // B], I32, "ROW_MAJOR", DRAM)} if paged else {}),
            ),
            [],
            conf="inferred",
            count=count,
            notes="use_qk_fused=True (not multimodal, mllama rope, no prefetcher); KV cache bf8 (KV_CACHE=BFP8); "
            + ("paged cache [1024 blocks,8,32,128]" if paged else f"non-paged cache [B,8,{max_seq},128]"),
        )
        qs = q1
    else:
        q1 = T(q0["shape"], BF16, "TILE", q0["mem"])
        k1 = T(k0["shape"], BF16, "TILE", k0["mem"])
        R(
            "ttnn.experimental.rotary_embedding_hf",
            "models/ttt_compat/tt/attention.py:810",
            reached,
            "decode",
            [q0, cos, cos],
            {"is_decode_mode": lit(True)},
            [q1],
            conf="inferred",
            count=count,
            notes="HF rope decode, q already bf16 (no typecast)",
        )
        R(
            "ttnn.experimental.rotary_embedding_hf",
            "models/ttt_compat/tt/attention.py:816",
            reached,
            "decode",
            [k0, cos, cos],
            {"is_decode_mode": lit(True)},
            [k1],
            conf="inferred",
            count=count,
        )
        kv = PAGED_KV if paged else T([B, 8, max_seq, 128], BF8)
        kw = {"update_idxs_tensor": T([B], I32, "ROW_MAJOR", DRAM)}
        if paged:
            kw["page_table"] = T([B, 1024 // B], I32, "ROW_MAJOR", DRAM)
        R(
            "ttnn.experimental.paged_update_cache",
            "models/ttt_compat/tt/attention.py:995; models/ttt_compat/tt/attention.py:998",
            reached,
            "decode",
            [kv, k1],
            kw,
            [],
            conf="inferred",
            count="x2 (K, V)" + (f"; {count}" if count else ""),
            notes="use_hf_rope -> use_qk_fused False -> separate K/V paged_update_cache"
            + ("" if paged else "; page_table=None"),
        )
        qs = q1
    kv = PAGED_KV if paged else T([B, 8, max_seq, 128], BF8)
    o = T([1, B, 32, 128], BF16, "TILE", DRAM)
    common = {
        "cur_pos_tensor": T([B], I32, "ROW_MAJOR", DRAM),
        "scale": lit(SCALE),
        "program_config": sdpa(0, 0),
        "compute_kernel_config": CK_HIFI2,
        "memory_config": M(DRAM),
    }
    if paged:
        kw = dict({"page_table_tensor": T([B, 1024 // B], I32, "ROW_MAJOR", DRAM)}, **common)
        R(
            "ttnn.transformer.paged_scaled_dot_product_attention_decode",
            "models/ttt_compat/tt/attention.py:1009",
            reached,
            "decode",
            [qs, kv, kv],
            kw,
            [o],
            conf="inferred",
            count=count,
            notes="SDPA decode: get_attn_sdpa_decode_program_config -> (8,8), q/k chunk 0 (auto); SDPA_DECODE=HIFI2; sliding_window None",
        )
    else:
        R(
            "ttnn.transformer.scaled_dot_product_attention_decode",
            "models/ttt_compat/tt/attention.py:1022",
            reached,
            "decode",
            [qs, kv, kv],
            common,
            [o],
            conf="inferred",
            count=count,
            notes="non-paged SDPA decode; program (8,8) q/k chunk 0; HIFI2",
        )
    sm = hs([[0, 0, 0, 0]] if B == 1 else [[0, 0, 7, 3]], [32, 128])
    o2 = T([1, B, 32, 128], BF16, "TILE", sm)
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/attention.py:1035",
        reached,
        "decode",
        [o, M(sm)],
        {},
        [o2],
        count=count,
        notes="get_attn_sdpa_output_mem_config: HEIGHT (32,128) on num_to_corerange(B)",
    )
    cat = T([1, 1, 32, 4096], BF16, "TILE", ws(G84, [32, 128]))
    R(
        "ttnn.experimental.nlp_concat_heads_decode",
        "models/ttt_compat/tt/attention.py:1042",
        reached,
        "decode",
        [o2],
        {"num_heads": lit(32)},
        [cat],
        conf="inferred",
        count=count,
        notes="sub_core_grids None (no prefetcher); output width-sharded over num_heads cores (inferred)",
    )
    d = T([1, 1, 32, 4096], BF16, "TILE", WOOUT_MEM)
    R(
        "ttnn.linear",
        "models/ttt_compat/tt/attention.py:1138",
        reached,
        "decode",
        [cat, W_O],
        {"program_config": dram_mm(8, 1, 4), "memory_config": M(L1WS), "compute_kernel_config": CK_HIFI2},
        [d],
        count=count,
        notes="WO decode: get_attn_output_program_config dram_matmul_config(m=32,k=4096,n=4096,num_cores=32): dram_decode_in0_block_w widens to 8 (8*11=88<=100 weight tiles), per_core_N 4; dtype=None (inherits bf16); no all-gather on 1x1",
    )
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/attention.py:1170",
        reached,
        "decode",
        [d, M(RES_MEM)],
        {},
        [T([1, 1, 32, 4096], BF16, "TILE", RES_MEM)],
        count=count,
        notes="get_attn_dense_output_mem_config -> residual (32,128) 8x4",
    )


def attn_prefill(S, rope, paged, reached, cache_seq=256, count=None):
    x = T([1, 1, S, 4096], BF16, "TILE", DRAM)
    if S > 2048:
        n = S // 2048
        xs = T([1, n, 2048, 4096], BF16, "TILE", DRAM)
        R(
            "ttnn.reshape",
            "models/ttt_compat/tt/attention.py:1211",
            reached,
            "prefill",
            [x, lit([1, n, 2048, -1])],
            {},
            [xs],
            count=count,
            notes="MAX_QKV_MM_SEQ_LEN=2048",
        )
        lead = [1, n, 2048]
    else:
        xs, lead = x, [1, 1, S]
    qkv = T(lead + [6144], BF16, "TILE", DRAM)
    if S > 128:
        R(
            "ttnn.experimental.minimal_matmul",
            "models/ttt_compat/tt/attention.py:1214",
            reached,
            "prefill",
            [xs, W_QKV],
            {"compute_kernel_config": CK_HIFI2, "config": MINIMAL},
            [qkv],
            count=count,
            notes="use_minimal_qkv_prefill_matmul(seq>128); config M4/K8/N8/sw4 on CoreCoord(8,8); LI_QKV_PREFILL=HIFI2",
        )
    else:
        R(
            "ttnn.linear",
            "models/ttt_compat/tt/attention.py:1221",
            reached,
            "prefill",
            [xs, W_QKV],
            {
                "dtype": dt(BF16),
                "memory_config": M(DRAM),
                "compute_kernel_config": CK_HIFI2,
                "program_config": mm2d(1, 4, 1, 24, True),
            },
            [qkv],
            count=count,
            notes="seq 128: MatmulMultiCoreReuseMultiCastProgramConfig (8,8) in0_block_w 1, per_core_N ceil(6144/256)=24, out_subblock_w 4 (WH 1dev), fuse_batch True",
        )
    if S > 2048:
        q2 = T([1, 1, S, 6144], BF16, "TILE", DRAM)
        R(
            "ttnn.reshape",
            "models/ttt_compat/tt/attention.py:1244",
            reached,
            "prefill",
            [qkv, lit([1, 1, S, -1])],
            {},
            [q2],
            count=count,
        )
        qkv = q2
    q = T([1, 32, S, 128], BF16, "TILE", DRAM)
    k = T([1, 8, S, 128], BF16, "TILE", DRAM)
    R(
        "ttnn.experimental.nlp_create_qkv_heads",
        "models/ttt_compat/tt/attention.py:1261",
        reached,
        "prefill",
        [qkv],
        {"num_heads": lit(32), "num_kv_heads": lit(8), "transpose_k_heads": lit(False), "memory_config": M(DRAM)},
        [q, k, k],
        count=count,
    )
    cos = T([1, 1, cache_seq, 128], BF16, "TILE", DRAM)
    if rope == "mllama":
        tm = T([1, 1, 128, 128], BF16, "TILE", DRAM)
        R(
            "ttnn.experimental.rotary_embedding_llama",
            "models/ttt_compat/tt/attention.py:825",
            reached,
            "prefill",
            [q, cos, cos, tm],
            {"is_decode_mode": lit(False)},
            [q],
            count=count,
            notes=f"cos/sin from get_rot_mats(seq_len={cache_seq}) TILE; trans mat get_rot_transformation_mat(128) DRAM",
        )
        R(
            "ttnn.experimental.rotary_embedding_llama",
            "models/ttt_compat/tt/attention.py:833",
            reached,
            "prefill",
            [k, cos, cos, tm],
            {"is_decode_mode": lit(False)},
            [k],
            count=count,
        )
    else:
        R(
            "ttnn.experimental.rotary_embedding_hf",
            "models/ttt_compat/tt/attention.py:847",
            reached,
            "prefill",
            [q, cos, cos],
            {"is_decode_mode": lit(False)},
            [q],
            count=count,
            notes=f"get_rot_mats_hf(seq_len={cache_seq}) TILE; q bf16 so no typecast",
        )
        R(
            "ttnn.experimental.rotary_embedding_hf",
            "models/ttt_compat/tt/attention.py:857",
            reached,
            "prefill",
            [k, cos, cos],
            {"is_decode_mode": lit(False)},
            [k],
            count=count,
        )
    k8 = T([1, 8, S, 128], BF8, "TILE", DRAM)
    R(
        "ttnn.typecast",
        "models/ttt_compat/tt/attention.py:1298; models/ttt_compat/tt/attention.py:1307",
        reached,
        "prefill",
        [k],
        {"dtype": dt(BF8)},
        [k8],
        count="x2 (K, V)" + (f"; {count}" if count else ""),
        notes="to KV-cache dtype (BFP8)",
    )
    if paged:
        pt = T([1, 1024], I32, "ROW_MAJOR", DRAM)
        R(
            "ttnn.experimental.paged_fill_cache",
            "models/ttt_compat/tt/attention.py:1359; models/ttt_compat/tt/attention.py:1360",
            reached,
            "prefill",
            [PAGED_KV, k8, pt],
            {"batch_idx": lit(0)},
            [],
            count="x2 (K, V)" + (f"; {count}" if count else ""),
            notes="single-user paged fill; page_len=1024*32 >= seq -> no slice; no kv sharding when page_table given",
        )
    else:
        km = hs(G88, [S // 8, 128])
        kf = T([1, 8, S, 128], BF8, "TILE", km)
        R(
            "ttnn.interleaved_to_sharded",
            "models/ttt_compat/tt/attention.py:1303; models/ttt_compat/tt/attention.py:1313",
            reached,
            "prefill",
            [k8, M(km)],
            {},
            [kf],
            count="x2 (K, V)",
            notes="seq >= min_kv_prefill_shard_seqlen (256) and no page table: get_attn_kv_prefill_mem_config HEIGHT (8*S/64,128) on 8x8",
        )
        R(
            "ttnn.fill_cache",
            "models/ttt_compat/tt/attention.py:1363; models/ttt_compat/tt/attention.py:1368",
            reached,
            "prefill",
            [T([1, 8, cache_seq, 128], BF8), kf, lit(0)],
            {},
            [],
            count="x2 (K, V)",
            notes="non-paged cache [1,8,max_seq_len,128] bf8",
        )
    q8 = T([1, 32, S, 128], BF8, "TILE", DRAM)
    R(
        "ttnn.typecast",
        "models/ttt_compat/tt/attention.py:1378",
        reached,
        "prefill",
        [q],
        {"dtype": dt(BF8)},
        [q8],
        count=count,
        notes="activation_dtype None -> bfloat8_b",
    )
    qc = 256 if S >= 2048 else 64
    R(
        "ttnn.transformer.scaled_dot_product_attention",
        "models/ttt_compat/tt/attention.py:1409",
        reached,
        "prefill",
        [q8, k8, k8],
        {
            "is_causal": lit(True),
            "scale": lit(SCALE),
            "compute_kernel_config": CK_HIFI4,
            "program_config": sdpa(qc, qc),
        },
        [q8],
        count=count,
        notes=f"chunk_start_idx None; SDPA prefill program (8,8) q/k chunk {qc}; SDPA_PREFILL=HIFI4; sliding_window None",
    )
    R(
        "ttnn.reshape",
        "models/ttt_compat/tt/attention.py:1430",
        reached,
        "prefill",
        [q8, lit([1, 32, -1, 128])],
        {},
        [q8],
        count=count,
        notes="no-op reshape for batch 1",
    )
    cat = T([1, 1, S, 4096], BF8, "TILE", DRAM)
    R(
        "ttnn.experimental.nlp_concat_heads",
        "models/ttt_compat/tt/attention.py:1437",
        reached,
        "prefill",
        [q8],
        {"memory_config": M(DRAM)},
        [cat],
        count=count,
    )
    if S > 1024:
        n = S // 1024
        cr = T([1, n, 1024, 4096], BF8, "TILE", DRAM)
        R(
            "ttnn.reshape",
            "models/ttt_compat/tt/attention.py:1451",
            reached,
            "prefill",
            [cat, lit([1, n, 1024, -1])],
            {},
            [cr],
            count=count,
        )
        wo_in, lead = cr, [1, n, 1024]
        pc = mm2d(8, 4, 4, 16, False)
    else:
        wo_in, lead = cat, [1, 1, S]
        pc = mm2d(8, 4, 1, 16, True)
    out = T(lead + [4096], BF8, "TILE", DRAM)
    R(
        "ttnn.linear",
        "models/ttt_compat/tt/attention.py:1469",
        reached,
        "prefill",
        [wo_in, W_O],
        {"compute_kernel_config": CK_HIFI2, "dtype": dt(BF8), "memory_config": M(DRAM), "program_config": pc},
        [out],
        count=count,
        notes="WO prefill: get_attn_wo_program_config matmul_config(m=min(S,1024),k=4096,n=4096,grid=(8,8)), dram_sharded_wo -> per_core_N 16; LI_O_PREFILL=HIFI2",
    )
    if S > 1024:
        o2 = T([1, 1, S, 4096], BF8, "TILE", DRAM)
        R(
            "ttnn.reshape",
            "models/ttt_compat/tt/attention.py:1479",
            reached,
            "prefill",
            [out, lit([1, 1, S, -1])],
            {},
            [o2],
            count=count,
        )
        out = o2
    return out


def decoder_decode(B, reached, mlp_variants, count=None):
    """mlp_variants: list of (ff13_dtype, ck, note, count)"""
    emit_rmsnorm_decode(RES_MEM, RES_MEM, ln([8, 4], 4, 1, 4), reached, "attention", count)
    attn_decode(B, "mllama", True, reached, count=count)
    xr = T([1, 1, 32, 4096], BF16, "TILE", RES_MEM)
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/decoder.py:351",
        reached,
        "decode",
        [xr, M(RES_MEM)],
        {},
        [xr],
        count=count,
        notes="attn_out -> skip_mem_cfg (no-op)",
    )
    R(
        "ttnn.add",
        "models/ttt_compat/tt/decoder.py:354",
        reached,
        "decode",
        [xr, xr],
        {"memory_config": M(RES_MEM)},
        [xr],
        count=count,
        notes="residual add after attention; dtype None",
    )
    emit_rmsnorm_decode(RES_MEM, MLPIN_MEM, ln([8, 8], 2, 1, 2), reached, "ff", count)
    for ffdt, ckc, note, cnt in mlp_variants:
        emit_mlp_decode(BF16, ffdt, ckc, reached, note, cnt)
    R(
        "ttnn.add",
        "models/ttt_compat/tt/decoder.py:406",
        reached,
        "decode",
        [xr, xr],
        {"memory_config": M(RES_MEM), "dtype": dt(BF16)},
        [xr],
        count=count,
        notes="residual add after MLP; dtype = activation_dtype or bfloat16",
    )


def decoder_prefill(S, reached):
    emit_rmsnorm_prefill(S, reached, "attention")
    out = attn_prefill(S, "mllama", True, reached, cache_seq=S)
    x = T([1, 1, S, 4096], BF16, "TILE", DRAM)
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/decoder.py:351",
        reached,
        "prefill",
        [out, M(DRAM)],
        {},
        [out],
        notes="attn_out -> skip_mem_cfg DRAM (no-op)",
    )
    R(
        "ttnn.add",
        "models/ttt_compat/tt/decoder.py:354",
        reached,
        "prefill",
        [x, out],
        {"memory_config": M(DRAM)},
        [x],
        notes="bf16 residual + bf8 attention output, dtype None",
    )
    emit_rmsnorm_prefill(S, reached, "ff")
    odt = emit_mlp_prefill(S, BF16, reached, "decoder prefill (accuracy default)")
    R(
        "ttnn.add",
        "models/ttt_compat/tt/decoder.py:406",
        reached,
        "prefill",
        [x, T([1, 1, S, 4096], odt)],
        {"memory_config": M(DRAM), "dtype": dt(BF16)},
        [x],
    )


# =============== test enumeration ===============
# --- test_embedding ---
for scaled in (False, True):
    rid = [f"{TT}test_embedding.py::test_embedding[128-1-1-{scaled}]"]
    W = T([1, 1, 128256, 4096], BF16, "ROW_MAJOR", DRAM)
    inp = T([32], U32, "ROW_MAJOR", DRAM)
    e = T([32, 4096], BF16, "TILE", DRAM)
    R(
        "ttnn.embedding",
        "models/ttt_compat/tt/embedding.py:80" if scaled else "models/ttt_compat/tt/embedding.py:70",
        rid,
        "embedding",
        [inp, W],
        {"layout": lay("TILE")},
        [e],
        conf="inferred",
        notes="input = 32x tokenize('Joy', add_special_tokens=False) squeezed; assumed 1 token -> [32] uint32 RM (shape depends on tokenizer). memory_config=None; EMB_WEIGHTS_MEMCFG=DRAM",
    )
    if scaled:
        R(
            "ttnn.multiply",
            "models/ttt_compat/tt/embedding.py:81",
            rid,
            "embedding",
            [e, lit(64.0)],
            {},
            [e],
            conf="inferred",
            notes="ScaledEmbedding: embed_scale = dim**0.5 = 64.0 (test sets it); memory_config None",
        )

# --- test_rms_norm ---
for mode in ("PREFILL", "DECODE"):
    rid = [f"{TT}test_rms_norm.py::test_rms_norm_inference[device_params0-Mode.{mode}-128-1-1]"]
    if mode == "DECODE":
        emit_rmsnorm_decode(RES_MEM, RES_MEM, ln([8, 4], 4, 1, 4), rid, "attention (DistributedNorm)")
    else:
        emit_rmsnorm_prefill(32, rid, "attention (DistributedNorm)")
for dim in (128, 256, 896, 1152, 2304, 3072):
    for seq in (32, 64, 96, 128, 160):
        rid = [f"{TT}test_rms_norm.py::test_rms_norm_short_prefill[{seq}-{dim}]"]
        emit_rmsnorm_prefill(seq, rid, "standalone", eps=1e-6, dim=dim, distnorm=False)

# --- test_mlp (accuracy default; bf8 input) ---
for S in (65536, 32768, 512, 128):
    rid = [f"{TT}test_mlp.py::test_mlp_inference[device_params0-1-{S}-None-1-False]"]
    emit_mlp_prefill(S, BF8, rid, "test_mlp feeds bf8 input")
rid = [f"{TT}test_mlp.py::test_mlp_inference[device_params0-1-32-None-1-False]"]
emit_mlp_decode(
    BF8, BF8, CK_HIFI2_FP16, rid, "test_mlp decode (seq 32), bf8 input, accuracy (FF1/FF3 BFP8, HIFI2_FP16)"
)
rid = [f"{TT}test_mlp.py::test_mlp_inference[device_params0-1-chunked-prefill-with-tail-1-False]"]
xin = T([1, 1, 768, 4096], BF8)
R(
    "ttnn.Tensor.__getitem__",
    "models/ttt_compat/tt/mlp.py:176",
    rid,
    "prefill",
    [xin, sl([0, 1, 1], [0, 1, 1], [0, 512, 1], [0, 4096, 1])],
    {},
    [T([1, 1, 512, 4096], BF8)],
    notes="MLP_PREFILL_CHUNK_SIZE=512 forced by test: x[..., 0:512, :]",
)
R(
    "ttnn.Tensor.__getitem__",
    "models/ttt_compat/tt/mlp.py:176",
    rid,
    "prefill",
    [xin, sl([0, 1, 1], [0, 1, 1], [512, 768, 1], [0, 4096, 1])],
    {},
    [T([1, 1, 256, 4096], BF8)],
    notes="tail chunk x[..., 512:768, :]",
)
emit_mlp_prefill(512, BF8, rid, "chunk 0")
emit_mlp_prefill(256, BF8, rid, "tail chunk")
R(
    "ttnn.concat",
    "models/ttt_compat/tt/mlp.py:180",
    rid,
    "prefill",
    [TL(T([1, 1, 512, 4096], BF8), T([1, 1, 256, 4096], BF8))],
    {"dim": lit(-2), "memory_config": M(DRAM)},
    [T([1, 1, 768, 4096], BF8)],
)

# --- test_attention (decode) ---
for paged in (True, False):
    for B in (1, 32):
        for rope in ("hf", "mllama"):
            rid = [
                f"{TT}test_attention.py::test_attention_inference[device_params0-{rope}_rope-256-{B}-page_params0-{'paged_attention' if paged else 'default_attention'}-1-False]"
            ]
            attn_decode(B, rope, paged, rid, count="x10 decode steps")

# --- test_attention_prefill ---
for paged in (True, False):
    for rope in ("hf", "mllama"):
        rid = [
            f"{TT}test_attention_prefill.py::test_attention_inference[device_params0-{rope}_rope-False-256-page_params0-{'paged_attention' if paged else 'default_attention'}-1]"
        ]
        attn_prefill(256, rope, paged, rid)

# --- test_decoder (decode, paged, mllama, accuracy) ---
for B in (1, 32):
    rid = [
        f"{TT}test_decoder.py::test_decoder_inference[device_params0-10-256-{B}-page_params0-paged_attention-1-False]"
    ]
    decoder_decode(
        B, rid, [(BF8, CK_HIFI2_FP16, "decoder accuracy (BFP8, HIFI2_FP16)", None)], count="x10 decode steps"
    )

# --- test_decoder_prefill ---
for S in (4096, 128):
    rid = [
        f"{TT}test_decoder_prefill.py::test_decoder_inference[device_params0-False-{S}-page_params0-paged_attention-1]"
    ]
    decoder_prefill(S, rid)

# --- test_model -k full (perf + accuracy), batch 1, paged, mllama, 32 layers, 9 decode steps ---
for opt in ("performance", "accuracy"):
    rid = [
        f"{TT}test_model.py::test_model_inference[device_params0-1-{opt}-256-1-page_params0-paged_attention-full-False]"
    ]
    cnt = "per layer x 32 layers x 9 decode steps"
    # setup: Transformer.__init__ pads RotarySetup prefill tables for trace buckets ([128] on N150 at max_seq_len 256)
    R(
        "ttnn.pad",
        "models/ttt_compat/tt/model.py:58; models/ttt_compat/tt/model.py:63",
        rid,
        "setup",
        [T([1, 1, 256, 128], BF16)],
        {"padding": lit([[0, 0], [0, 0], [0, 128], [0, 0]]), "value": lit(0.0)},
        [T([1, 1, 384, 128], BF16)],
        count="x2 (cos, sin) once at model init",
        notes="_pad_prefill_rope_tables: trace_prefill_supported_seq_lens N150 8B [128,1024] capped to max_seq_len 256 -> [128]; table len lcm-rounded(256+128)=384",
    )
    xr = T([1, 1, 32, 4096], BF16, "TILE", RES_MEM)
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/model.py:1130",
        rid,
        "decode",
        [xr, M(RES_MEM), lit(None)],
        {},
        [xr],
        count=cnt,
        notes="Transformer.forward decode: to residual mem with activation_dtype None (positional)",
    )
    if opt == "performance":
        mv = [
            (BF4, CK_LOFI, "performance layers 0-30: FF1_FF3 BFP4 + LOFI", "x31 layers x 9 steps"),
            (
                BF8,
                CK_HIFI2_FP16,
                "performance layer 31 (performance_decoder_config.json): FF1_FF3 BFP8 + HIFI2_FP16",
                "x1 layer x 9 steps",
            ),
        ]
    else:
        mv = [(BF8, CK_HIFI2_FP16, "accuracy: FF1_FF3 BFP8 + HIFI2_FP16", "x32 layers x 9 steps")]
    decoder_decode(1, rid, mv, count=cnt)
    # final norm + LM head
    emit_rmsnorm_decode(RES_MEM, MLPIN_MEM, ln([8, 8], 2, 1, 2), rid, "final (lm_head)", "x9 decode steps")
    xl = T([1, 1, 32, 4096], BF16, "TILE", MLPIN_MEM)
    lo = T([1, 1, 32, 42752], BF8, "TILE", ws(G88, [32, 672]))
    R(
        "ttnn.linear",
        "models/ttt_compat/tt/lm_head.py:257",
        rid,
        "decode",
        [xl, W_LM],
        {
            "compute_kernel_config": CK_LMHEAD,
            "program_config": dram_mm(2, 1, 21),
            "memory_config": M(L1WS),
            "dtype": dt(BF8),
        },
        [lo],
        count="x3 splits x 9 decode steps",
        notes="LM head: padded vocab 128256, max_columns_per_device = 668*64 = 42752 -> 3 equal splits; weight 2D [4096,42752] DRAM width-sharded (4096,3584); dram_matmul_config(32,4096,42752,64): in0_block_w 2, per_core_N 21; output shard inferred",
    )
    lo2 = T([1, 1, 32, 42752], BF8, "TILE", L1)
    R(
        "ttnn.to_memory_config",
        "models/ttt_compat/tt/lm_head.py:268",
        rid,
        "decode",
        [lo, M(L1)],
        {},
        [lo2],
        count="x3 splits x 9 decode steps",
        conf="inferred",
        notes="get_lm_head_sharded_output_mem_config -> L1 interleaved",
    )
    R(
        "ttnn.concat",
        "models/ttt_compat/tt/lm_head.py:283",
        rid,
        "decode",
        [TL(lo2, lo2, lo2)],
        {"dim": lit(-1), "memory_config": M(L1)},
        [T([1, 1, 32, 128256], BF8, "TILE", L1)],
        count="x9 decode steps",
        notes="padded_vocab/num_devices=128256 <= 131072 -> L1; sub_core_grids None",
    )

# --- test_batched_prefill_extract ---
cases = [
    ("mixed_lengths", 4, 128, 32),
    ("same_length", 4, 128, 4),
    ("one_token_prompt", 4, 128, 32),
    ("long_prompts", 8, 1024, 32),
    ("batch_32", 32, 128, 32),
]
for cid, pb, S, tb in cases:
    rid = [
        f"{TT}test_batched_prefill_extract.py::test_extract_last_tokens_batched_prefill_returns_source_rows[{cid}-1]"
    ]
    fold = pb * S
    h = T([pb, 1, S, 256], BF16)
    hf = T([1, 1, fold, 256], BF16)
    R(
        "ttnn.reshape",
        "models/ttt_compat/tt/model.py:424",
        rid,
        "prefill",
        [h, lit([1, 1, fold, 256])],
        {},
        [hf],
        notes="Transformer.extract_last_tokens_batched_prefill (dim = 256 * num_devices = 256)",
    )
    R(
        "ttnn.matmul",
        "models/ttt_compat/tt/model.py:425",
        rid,
        "prefill",
        [T([1, 1, tb, fold], BF16), hf],
        {"dtype": dt(BF16), "memory_config": M(DRAM), "compute_kernel_config": CK_EXTRACT},
        [T([1, 1, tb, 256], BF16)],
        notes="one-hot selection matmul; init_device_compute_kernel_config(WH, HiFi4, approx False, fp32 True, packer_l1_acc False)",
    )

# --- test_traced_prefill_rope_slice (device test only) ---
rid = [
    f"{TT}test_traced_prefill_rope_slice.py::test_resumed_prefill_rope_slice_matches_trace_length_near_context_limit"
]
R(
    "ttnn.pad",
    "models/ttt_compat/tt/model.py:58; models/ttt_compat/tt/model.py:63",
    rid,
    "prefill",
    [T([1, 1, 32768, 32], BF16)],
    {"padding": lit([[0, 0], [0, 0], [0, 8192], [0, 0]]), "value": lit(0.0)},
    [T([1, 1, 40960, 32], BF16)],
    count="x2 (cos, sin)",
    notes="_pad_prefill_rope_tables(max_seq_len 32768, buckets [128..8192]) -> table len 40960",
)
z = T([4], I32, "ROW_MAJOR", DRAM)
R(
    "ttnn.Tensor.__getitem__",
    "models/ttt_compat/tt/model.py:989",
    rid,
    "prefill",
    [z, sl([0, 2, 1])],
    {},
    [T([2], I32, "ROW_MAJOR", DRAM)],
    conf="inferred",
    notes="z[0:2] of _tt_slice_start_zeros_4",
)
R(
    "ttnn.Tensor.__getitem__",
    "models/ttt_compat/tt/model.py:989",
    rid,
    "prefill",
    [z, sl([3, 4, 1])],
    {},
    [T([1], I32, "ROW_MAJOR", DRAM)],
    conf="inferred",
    notes="z[3:4]",
)
R(
    "ttnn.concat",
    "models/ttt_compat/tt/model.py:989",
    rid,
    "prefill",
    [TL(T([2], I32, "ROW_MAJOR"), T([1], I32, "ROW_MAJOR"), T([1], I32, "ROW_MAJOR"))],
    {"dim": lit(0)},
    [z],
    conf="inferred",
    notes="device-side slice starts [0,0,chunk_start,0]",
)
big = T([1, 1, 40960, 32], BF16)
R(
    "ttnn.slice",
    "models/ttt_compat/tt/model.py:991; models/ttt_compat/tt/model.py:998",
    rid,
    "prefill",
    [],
    {"input_tensor": big, "starts": z, "ends": z, "slice_dim": lit(2), "num_devices": lit(5)},
    [T([1, 1, 8192, 32], BF16)],
    count="x2 (cos, sin)",
    notes="Transformer._slice_prefill_rot_mats tensor-bound slice; num_devices = 40960/8192 partitions; ends=_tt_seq_len_buffer int32 [4]",
)

# ---------------- collapse ----------------
merged = OrderedDict()
for r in records:
    key = (r["op"], json.dumps(r["args"], sort_keys=True), json.dumps(r["kwargs"], sort_keys=True))
    if key not in merged:
        merged[key] = r
        r["_srcs"] = [s.strip() for s in r["source"].split(";")]
        r["_notes"] = [r["notes"]] if r["notes"] else []
        r["_phases"] = [r["phase"]]
        r["_counts"] = [r["count_hint"]] if r.get("count_hint") else []
        r["_conf"] = [r["confidence"]]
    else:
        m = merged[key]
        for s in r["source"].split(";"):
            s = s.strip()
            if s not in m["_srcs"]:
                m["_srcs"].append(s)
        for x in r["reached_from"]:
            if x not in m["reached_from"]:
                m["reached_from"].append(x)
        if r["notes"] and r["notes"] not in m["_notes"]:
            m["_notes"].append(r["notes"])
        if r["phase"] not in m["_phases"]:
            m["_phases"].append(r["phase"])
        if r.get("count_hint") and r["count_hint"] not in m["_counts"]:
            m["_counts"].append(r["count_hint"])
        m["_conf"].append(r["confidence"])

rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
out_records = []
for m in merged.values():
    m["source"] = "; ".join(m.pop("_srcs"))
    m["notes"] = " | ".join(m.pop("_notes"))
    m["phase"] = "/".join(m.pop("_phases"))
    cs = m.pop("_counts")
    if cs:
        m["count_hint"] = " ; ".join(cs)
    else:
        m.pop("count_hint", None)
    m["confidence"] = max(m.pop("_conf"), key=lambda c: rank[c])
    # keep key order tidy
    o = OrderedDict(
        (k, m[k])
        for k in [
            "op",
            "source",
            "reached_from",
            "models",
            "phase",
            "mesh",
            "multi_device",
            "args",
            "kwargs",
            "outs",
            "count_hint",
            "confidence",
            "notes",
        ]
        if k in m
    )
    out_records.append(o)

skipped = [
    {
        "op": "ttnn.experimental.all_gather_async / reduce_scatter_minimal_async / all_gather_matmul_async / rms_norm_pre_all_gather / rms_norm_post_all_gather",
        "source": "models/ttt_compat/tt/distributed_norm.py:143,177; models/ttt_compat/tt/ccl.py:115,287; models/ttt_compat/tt/attention.py:1058,1077,1455; models/ttt_compat/tt/mlp.py:251,267,335; models/common/rmsnorm.py:281-299",
        "reason": "1x1 mesh: is_multichip False, tt_all_reduce/tt_all_gather return early, use_fused_all_gather_matmul False, is_distributed_norm False",
    },
    {
        "op": "prefetcher paths (matmul_1d_ring_config, global_cb, sub_core_grids, get_trans_mat_on_sub_core_grids)",
        "source": "models/ttt_compat/tt/model_config.py; models/ttt_compat/tt/rope.py:884-893",
        "reason": "all tests parametrize use_prefetcher=False",
    },
    {
        "op": "TG/Galaxy paths (slice_mat/user_selection_matrix matmuls, tt_sharded_distributed_rmsnorm)",
        "source": "models/ttt_compat/tt/attention.py:875-886,922-930,1124-1136; models/ttt_compat/tt/distributed_norm.py:117-137",
        "reason": "num_devices == 1",
    },
    {
        "op": "ttnn.transformer.chunked_scaled_dot_product_attention / batched prefill paged_fill_cache loop / reshape(batch>1)",
        "source": "models/ttt_compat/tt/attention.py:1191,1252,1338-1353,1385-1406",
        "reason": "unit tests never pass chunk_start_idx or batch_size>1 to attention prefill",
    },
    {
        "op": "ttnn.pad (QKV prefill seq padding) / ttnn.Tensor.__getitem__ unpad",
        "source": "models/ttt_compat/tt/attention.py:1207,1249",
        "reason": "seq lens 128/256/4096 are <=2048 or multiples of 2048",
    },
    {
        "op": "ttnn.add (QKV bias) / ttnn.subtract (k_bias_shift) / q_norm,k_norm reshard",
        "source": "models/ttt_compat/tt/attention.py:897,971,1230,1286,314-321",
        "reason": "Llama-3.1-8B has no qkv bias / q_norm / k_norm; subtract_k_bias_post_rope False",
    },
    {
        "op": "lm_head / norm / sampling in prefill (process_logits_*, ttnn.untilize, extract via generator)",
        "source": "models/ttt_compat/tt/model.py:351-490,1007-1078",
        "reason": "not reached by these unit tests (test_model -k full is decode-only; e2e demo covered by a separate helper)",
    },
    {
        "op": "ttnn.reshape / ttnn.to_layout / ttnn.to_torch / ttnn.get_device_tensors (monkeypatched)",
        "source": "models/ttt_compat/tests/test_decode_output_rows.py:18-22; models/ttt_compat/tests/test_batched_prefill_slots.py:210-274",
        "reason": "monkeypatched to torch/identity: host-only tests, no device ops",
    },
    {
        "op": "ttnn.as_tensor (cache_file_name, no device)",
        "source": "models/ttt_compat/tests/test_warm_cache_marker.py:480-491",
        "reason": "host-only tensor cache serialization; as_tensor not recorded per brief",
    },
    {
        "op": "ttnn.experimental.rotary_embedding_llama (non-fused decode) / ttnn.typecast in hf rope",
        "source": "models/ttt_compat/tt/attention.py:782-792,805-808,844-856",
        "reason": "mllama decode always uses fused_qk (use_qk_fused True); q/k already bf16 for hf typecast guard",
    },
    {
        "op": "SamplingGenerator / TTSampling / TTPenalties construction",
        "source": "models/ttt_compat/tt/model.py (Transformer.__init__); models/common/sampling/*.py",
        "reason": "constructed in test_model -k full but only from_torch/as_tensor buffers at init; no sampling op invoked by the test",
    },
]

notes = (
    "Helper A: 'Llama 3.1-8B unit tests' (wh_n150 WH 1x1, HF_MODEL=meta-llama/Llama-3.1-8B-Instruct). "
    "DEVICE-OP TESTS: test_embedding (2), test_rms_norm (inference x2 modes + short_prefill 30 params on raw device), "
    "test_mlp (6 params), test_attention (8: paged/default x B1/B32 x hf/mllama rope, 10 decode steps), "
    "test_attention_prefill (4: paged/default x hf/mllama, seq 256), test_decoder (2: B1/B32 paged mllama), "
    "test_decoder_prefill (2: seq 4096/128 paged mllama), test_model -k full (2: performance/accuracy; 32 layers, batch 1, "
    "max_seq_len 256, paged, decode only x9 steps incl. final norm + LM head; embedding done on host), "
    "test_batched_prefill_extract (5 params; reshape+matmul), test_traced_prefill_rope_slice (only "
    "test_resumed_prefill_rope_slice_... uses the device: pad/concat/getitem/tensor-bound slice). "
    "HOST-ONLY / NO DEVICE OPS: test_warm_cache_marker, test_import_alias, test_decode_output_rows (ttnn monkeypatched), "
    "test_generator_logprobs_single_device (stubbed model), test_batched_prefill_slots (ttnn.reshape/to_layout monkeypatched), "
    "test_prefill_page_table, test_accuracy_precision_family, test_minimal_prefill_matmul_blocks, "
    "test_load_state_dict_layers (opens mesh but only loads state dicts), plus the 3 host-only tests in test_traced_prefill_rope_slice. "
    "No CI skipif gates hit for Llama-3.1-8B. "
    "RESOLVED CONFIG: device_name N150, base_model Llama-3.1-8B, prefill_len_cutoff 512, max_prefill_chunk 4096, "
    "ModelArgs default optimizations = DecodersPrecision.accuracy (no accuracy_decoder_config.json): WQKV/WO/KV/FF1_FF3/FF2 all BFP8; "
    "fidelity FF1_3/FF2 HIFI2_FP16 (HiFi2, fp32 off), QKV/O/SDPA-decode HIFI2 (HiFi2, approx, fp32), SDPA-prefill HIFI4. "
    "test_model performance: performance_decoder_config.json -> layers 0-30 FF1_FF3 BFP4 + LoFi, layer 31 BFP8 + HIFI2_FP16. "
    "use_qk_fused True for mllama rope (fused rope+paged_fused_update_cache), False for hf rope. "
    "Grids: attn_input/residual grid 8x4 (32 cores, shard [32,128]); mlp_core_grid = mlp2 = lm_head grid 8x8 (shard [32,64]); "
    "DRAM-sharded weights on 12 WH DRAM banks; TT_DRAM_SHARDED_MULTICORE unset so with_dram_sharded_cores_per_bank leaves configs. "
    "DECODER BOUNDARY: decode input [1,1,32,4096] bf16 TILE L1 WIDTH_SHARDED shard [32,128] on (0,0)-(7,3) (B=1 padded to 32 rows); "
    "decode output same spec (final ttnn.add dtype bf16). Prefill input [1,1,S,4096] bf16 TILE DRAM interleaved; prefill output "
    "[1,1,S,4096] bf16 DRAM. Attention decode output = residual mem; attention prefill output bf8 DRAM; MLP prefill output bf8 for S>128 "
    "(minimal_matmul inherits bf8), bf16 for S<=128. "
    "ENCODING CONVENTIONS: kwargs whose value is None are omitted; output shard specs of auto-sharded matmul/heads ops are inferred; "
    "ttnn.mul -> ttnn.multiply. test_embedding token count assumes 'Joy' is one token (unresolved tokenizer dependency; confidence inferred)."
)

data = {"cluster": "ttt_compat_common", "records": out_records, "skipped": skipped, "notes": notes}
with open(OUT, "w") as f:
    json.dump(data, f, indent=1)
from collections import Counter

print(len(out_records), "records")
print(Counter(r["op"] for r in out_records))
print(Counter(r["confidence"] for r in out_records))
