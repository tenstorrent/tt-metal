# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math, copy

OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/B_ttt_e2e.json"
DEMO = "models/ttt_compat/demo/simple_text_demo.py::test_demo_text"
A = "models/ttt_compat/tt/attention.py"
M = "models/ttt_compat/tt/model.py"
D = "models/ttt_compat/tt/decoder.py"
R = "models/ttt_compat/tt/rope.py"
DN = "models/ttt_compat/tt/distributed_norm.py"
LM = "models/ttt_compat/tt/lm_head.py"
RN = "models/common/rmsnorm.py"
CC = "models/ttt_compat/tt/ccl.py"
ML = "models/ttt_compat/tt/mlp.py"
EM = "models/ttt_compat/tt/embedding.py"
SM = "models/common/sampling/tt_sampling.py"
PN = "models/common/sampling/tt_penalties.py"
LP = "models/common/sampling/tt_log_probs.py"
DEMOF = "models/ttt_compat/demo/simple_text_demo.py"

BF16, BF8, BF4, U32, I32, U16, F32 = "BFLOAT16", "BFLOAT8_B", "BFLOAT4_B", "UINT32", "INT32", "UINT16", "FLOAT32"


def mem(layout="INTERLEAVED", buffer="DRAM", grid=None, shape=None):
    sh = None
    if grid is not None:
        sh = {"grid": grid, "shape": list(shape), "orientation": "ROW_MAJOR"}
    return {"layout": layout, "buffer": buffer, "shard": sh}


DRAM = mem()
L1 = mem(buffer="L1")
L1WS = mem("WIDTH_SHARDED", "L1")
L1HS = mem("HEIGHT_SHARDED", "L1")


def T(shape, dtype=BF16, layout="TILE", m=None):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": copy.deepcopy(m or DRAM)}


def KM(m):
    d = copy.deepcopy(m)
    d["k"] = "mem"
    return d


def lit(v):
    return {"k": "lit", "v": v}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def ckc(fid, approx, fp32, l1=True):
    return cfg(
        "WormholeComputeKernelConfig",
        math_fidelity=fid,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1,
    )


LOFI = ckc("LoFi", False, False)
HIFI2 = ckc("HiFi2", True, True)
HIFI2_FP16 = ckc("HiFi2", False, False)
HIFI4 = ckc("HiFi4", False, True)
LMHEAD_CK = ckc("HiFi2", False, False)


def norm_ck(fp32=True):
    return ckc("HiFi2", False, fp32)


def grid_rect(cols, rows, x0=0, y0=0):
    return [[x0, y0, x0 + cols - 1, y0 + rows - 1]]


def ncores_ranges(n, gx=8):
    """num_cores_to_corerangeset row-wise on a gx-wide grid."""
    full, rem = divmod(n, gx)
    r = []
    if full:
        r.append([0, 0, gx - 1, full - 1])
    if rem:
        r.append([0, full, rem - 1, full])
    return r


def ncores_ranges_from(start, n, gx=8):
    # linear core index start .. start+n-1 on gx-wide grid
    cores = [(i % gx, i // gx) for i in range(start, start + n)]
    rows = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    out = []
    for y in sorted(rows):
        xs = rows[y]
        out.append([min(xs), y, max(xs), y])
    # merge full rows
    merged = []
    for rr in out:
        if merged and rr[0] == merged[-1][0] and rr[2] == merged[-1][2] and rr[1] == merged[-1][3] + 1:
            merged[-1][3] = rr[3]
        else:
            merged.append(list(rr))
    return merged


def find_grid(N, arch):
    max_rows, max_cols = (8, 8) if arch == "WH" else (10, 11)
    pc = [k for k in range(1, max_rows * max_cols + 1) if N % k == 0]
    pc.sort(key=lambda x: abs(x - 32))
    for c in pc:
        for rows in range(1, max_rows + 1):
            if c % rows == 0 and c // rows <= max_cols:
                return rows, c // rows


def find_grid_k_n(K, N):
    pc = sorted([c for c in range(1, 65) if K % c == 0 and N % c == 0], reverse=True)
    for c in pc:
        for rows in range(1, 9):
            if c % rows == 0 and c // rows <= 8:
                return rows, c // rows


def largest_div(n, mx=8):
    for i in range(mx, 0, -1):
        if n % i == 0:
            return i


def out_sbw(pcn):
    return largest_div(pcn, 4)


def dram_x(arch):
    return 12 if arch == "WH" else 8


def in0_bw(k, n, num_cores, arch):
    k_tiles = k // 32
    per_core_k = k_tiles // num_cores
    pwn = math.ceil(n / (32 * dram_x(arch)))
    budget = 800 * 1024 // (3 * 1088)
    base = largest_div(per_core_k)
    for bw in range(min(16, k_tiles), base, -1):
        if (
            k_tiles % bw == 0
            and (per_core_k % bw == 0 or bw % per_core_k == 0)
            and bw * pwn <= 100
            and bw * pwn <= budget
        ):
            return bw
    return base


def dram_mm_cfg(C, k, n, cores, group):
    w = 1
    if C["arch"] == "BH" and C["tp"] == 1:
        sw = math.ceil(n / (32 * dram_x("BH")))
        w = 2 if sw % 2 == 0 else 1
    return cfg(
        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
        in0_block_w=in0_bw(k, n, cores, C["arch"]),
        per_core_M=1,
        per_core_N=math.ceil(n / (32 * cores)),
        fused_activation=None,
        num_workers_per_dram_bank=w,
    )


def dram_w_mem(C, k, n):
    dx = dram_x(C["arch"])
    return mem("WIDTH_SHARDED", "DRAM", [[0, 0, dx - 1, 0]], (k, math.ceil(n / (32 * dx)) * 32))


RECS = []


def rec(C, op, src, phase, args, kwargs=None, outs=None, conf="resolved", notes="", count=None, ccl=None, md=False):
    r = {
        "op": op,
        "source": src,
        "reached_from": list(C["rf"]),
        "models": [C["model"]],
        "phase": phase,
        "mesh": {"shape": list(C["mesh"]), "skus": list(C["skus"])},
        "multi_device": md,
        "args": args,
        "kwargs": kwargs or {},
        "outs": outs or [],
        "confidence": conf,
        "notes": notes,
    }
    if count:
        r["count_hint"] = count
    if ccl:
        r["ccl"] = ccl
    if C.get("conf_cap") and conf == "resolved":
        r["confidence"] = C["conf_cap"]
    RECS.append(r)


# ---------------------------------------------------------------- configurations
def mk(name, arch, tp, skus, model, B, traced, rf, **kw):
    C = dict(
        name=name,
        arch=arch,
        tp=tp,
        mesh=[1, tp],
        skus=skus,
        model=model,
        B=B,
        traced=traced,
        rf=rf,
        prefetch=False,
        hf=False,
        batched=False,
        kv_reset=False,
        ring=False,
        fused_agmm=False,
        dp4=False,
        warm=[128, 1024],
        max_seq=1024,
        rope_len=2048,
        devname=None,
        conf_cap=None,
    )
    C.update(kw)
    return C


def rfid(k, extra=""):
    return f"{DEMO}[{k}]{extra}"


TM = rfid("performance-ci-token-matching")
E32 = rfid("performance-ci-eval-32", " --skip_perf_report")
PF = rfid("performance-ci-eval-32", " --use_prefetcher --repeat_batches 1")
HF = rfid("performance-ci-token-matching", " --use_hf_rope")
DPG = rfid("performance-ci-b1-DP-4/16/32 (-k performance-ci-b1-DP)")

M1 = "llama3.1-8b"
MG = "llama3.1-8b-dp-galaxy"
CONFIGS = [
    mk("wh_tm", "WH", 1, ["wh_n150"], M1, 1, False, [TM], devname="N150"),
    # on WH --use_prefetcher is ignored (is_blackhole gate) -> identical to eval-32 minus KV reset
    mk("wh_e32", "WH", 1, ["wh_n150"], M1, 32, True, [E32, PF], batched=True, kv_reset=True, devname="N150"),
    mk("wh_hf", "WH", 1, ["wh_n150"], M1, 1, False, [HF], hf=True, devname="N150"),
    mk("bh_tm", "BH", 1, ["bh_p150"], M1, 1, False, [TM], devname="P150"),
    mk("bh_e32", "BH", 1, ["bh_p150"], M1, 32, True, [E32], kv_reset=True, devname="P150"),
    mk("bh_pf", "BH", 1, ["bh_p150"], M1, 32, True, [PF], prefetch=True, devname="P150", conf_cap="inferred"),
    mk("bh_hf", "BH", 1, ["bh_p150"], M1, 1, False, [HF], hf=True, devname="P150"),
    mk(
        "g_dp4",
        "WH",
        8,
        ["wh_galaxy_perf"],
        MG,
        1,
        True,
        [rfid("performance-ci-b1-DP-4")],
        ring=True,
        fused_agmm=True,
        dp4=True,
        warm=[128, 1024, 2048, 4096],
        max_seq=4096,
        rope_len=8192,
        devname="T3K",
        conf_cap="inferred",
    ),
    mk(
        "g_dp16",
        "WH",
        2,
        ["wh_galaxy_perf"],
        MG,
        1,
        True,
        [rfid("performance-ci-b1-DP-16")],
        devname="N300",
        conf_cap="inferred",
    ),
    mk("g_dp32", "WH", 1, ["wh_galaxy_perf"], MG, 1, True, [rfid("performance-ci-b1-DP-32")], devname="N150"),
]

NL = 32  # layers
V = 128256


def topo(C):
    return "Ring" if C["ring"] else "Linear"


def is_g(C):
    return C["model"] == MG


def ccl_links(C):
    return 4 if is_g(C) else 1


# ---------------------------------------------------------------- per-config derived dims
def dims(C):
    tp, arch = C["tp"], C["arch"]
    d = {}
    d["qkv"] = 6144 // tp
    d["nh"], d["nkv"] = 32 // tp, 8 // tp
    d["res_rows"], d["res_cols"] = find_grid(128 // tp, arch)
    d["res_cores"] = d["res_rows"] * d["res_cols"]
    d["res_mem"] = mem(
        "WIDTH_SHARDED", "L1", grid_rect(d["res_cols"], d["res_rows"]), (32, 4096 // tp // d["res_cores"])
    )
    d["attn_in_mem"] = mem("WIDTH_SHARDED", "L1", grid_rect(8, 4), (32, 128))
    r, c = find_grid_k_n(128, 448 // tp)
    d["mlp_rows"], d["mlp_cols"], d["mlp_cores"] = r, c, r * c
    d["mlp_in_mem"] = mem("WIDTH_SHARDED", "L1", grid_rect(c, r), (32, 4096 // (r * c)))
    r2, c2 = find_grid_k_n(448 // tp, 128)
    d["mlp2_cores"] = r2 * c2
    d["mlp2_rect"] = grid_rect(c2, r2)
    d["binmult_mem"] = mem("WIDTH_SHARDED", "L1", d["mlp2_rect"], (32, 14336 // tp // (r2 * c2)))
    d["lm_in_mem"] = mem("WIDTH_SHARDED", "L1", grid_rect(8, 8), (32, 64))
    vd = V // tp
    if tp == 8:
        d["lm_splits"] = [vd]
    elif arch == "BH":
        d["lm_splits"] = [16032] * 8
    else:
        mx = 42752
        s, rem = [], vd
        while rem > 0:
            s.append(min(mx, rem))
            rem -= mx
        d["lm_splits"] = s
    d["vdev"] = vd
    return d


def norm_prog(cols, rows, width):
    cores = cols * rows
    bw = width // cores // 32
    return cfg(
        "LayerNormShardedMultiCoreProgramConfig",
        compute_with_storage_grid_size=[cols, rows],
        subblock_w=largest_div(bw, 4),
        block_h=1,
        block_w=bw,
        inplace=False,
    )


# ---------------------------------------------------------------- setup ops
def emit_setup(C):
    L = C["rope_len"]
    for nm in ("cos", "sin"):
        rec(
            C,
            "ttnn.pad",
            f"{M}:600; {M}:601",
            "setup",
            [T([1, 1, C["max_seq"], 128]), {"k": "lit", "v": [[0, 0], [0, 0], [0, L - C["max_seq"]], [0, 0]]}],
            {"value": lit(0.0)},
            [T([1, 1, L, 128])],
            conf="inferred",
            notes="_pad_prefill_rope_tables: prefill cos/sin tables padded to the trace rope length "
            "(lcm of trace prefill lens, >= max_seq_len + max trace len); once per model init (cos and sin)",
            count="x2 at init",
        )
        break


# ---------------------------------------------------------------- norm helpers
def emit_norm(C, d, phase, M_rows, which, src_extra=""):
    """DistributedNorm + RMSNorm. which in attn/ff/lm."""
    tp = C["tp"]
    fp32 = not C["dp4"]
    w = T([1, 1, 128, 32], BF16, "ROW_MAJOR")
    if phase == "decode":
        if which == "attn":
            out_mem, prog = d["attn_in_mem"], norm_prog(8, 4, 4096)
        elif which == "ff":
            out_mem, prog = d["mlp_in_mem"], norm_prog(d["mlp_cols"], d["mlp_rows"], 4096)
        else:
            out_mem, prog = d["lm_in_mem"], norm_prog(8, 8, 4096)
        x = T([1, 1, 32, 4096 // tp], BF16, m=d["res_mem"])
        if tp > 1:
            rec(
                C,
                "ttnn.experimental.all_gather_async",
                f"{DN}:143",
                phase,
                [x],
                {
                    "dim": lit(3),
                    "num_links": lit(4),
                    "topology": lit(topo(C)),
                    "memory_config": KM(out_mem),
                    "chunks_per_sync": lit(10 if which == "attn" else 25),
                    "num_workers_per_link": lit(1),
                    "num_buffers_per_channel": lit(2),
                },
                [T([1, 1, 32, 4096], BF16, m=out_mem)],
                conf="inferred",
                md=True,
                ccl={"cluster_axis": None, "topology": topo(C), "num_links": 4, "dim": 3, "ring_size": tp},
                notes=f"{which}_norm all-gather of fractured residual before non-distributed RMSNorm; galaxy-cluster "
                "Llama-3.1-8B ag_config (attn_ln_ag 4/10/1, ffn_ln_ag 4/25/1); output mem assumed = norm sharded input",
                count=f"per layer x {NL} x decode steps" if which != "lm" else "per decode step",
            )
        else:
            rec(
                C,
                "ttnn.to_memory_config",
                f"{DN}:164",
                phase,
                [x, KM(out_mem)],
                {},
                [T([1, 1, 32, 4096], m=out_mem)],
                notes=f"DistributedNorm single-chip reshard to {which} norm sharded input",
                count=f"per layer x {NL} x decode steps" if which != "lm" else "per decode step",
            )
        xin = T([1, 1, 32, 4096], BF16, m=out_mem)
        rec(
            C,
            "ttnn.rms_norm",
            f"{RN}:212",
            phase,
            [xin],
            {
                "epsilon": lit(1e-5),
                "weight": w,
                "program_config": prog,
                "memory_config": KM(out_mem),
                "compute_kernel_config": norm_ck(fp32),
            },
            [T([1, 1, 32, 4096], m=out_mem)],
            notes=f"{which} norm decode (in/out sharded); weight [1,1,dim/32,32] RM"
            + ("; galaxy DP-4 passes fp32_dest_acc_en=False" if not fp32 else ""),
            count=f"per layer x {NL} x decode steps" if which != "lm" else "per decode step",
        )
        return
    # prefill
    x = T([1, 1, M_rows, 4096 // tp])
    cnt = f"per layer x {NL} per prefill" if which != "lm" else "per prefill"
    if tp > 1:
        rec(
            C,
            "ttnn.experimental.all_gather_async",
            f"{DN}:177",
            phase,
            [x],
            {
                "dim": lit(3),
                "num_links": lit(4),
                "topology": lit(topo(C)),
                "memory_config": KM(DRAM),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T([1, 1, M_rows, 4096])],
            conf="inferred",
            md=True,
            ccl={"cluster_axis": None, "topology": topo(C), "num_links": 4, "dim": 3, "ring_size": tp},
            notes="prefill norm all-gather; num_links=get_num_links(1) assumed 4 on galaxy cluster",
            count=cnt,
        )
    else:
        rec(
            C,
            "ttnn.to_memory_config",
            f"{DN}:164",
            phase,
            [T([1, 1, M_rows, 4096]), KM(DRAM)],
            {},
            [T([1, 1, M_rows, 4096])],
            notes="DistributedNorm prefill input_mem=DRAM (no-op reshard)",
            count=cnt,
        )
    xf = T([1, 1, M_rows, 4096])
    if M_rows <= 128:
        rows = M_rows // 32
        bm = mem("BLOCK_SHARDED", "L1", grid_rect(8, rows), (32, 512))
        rec(
            C,
            "ttnn.to_memory_config",
            f"{RN}:199",
            phase,
            [xf, KM(bm)],
            {},
            [T([1, 1, M_rows, 4096], m=bm)],
            notes="RMSNorm short-sequence block-sharded path (seq<=128 rows, width>=16 tiles)",
            count=cnt,
        )
        rec(
            C,
            "ttnn.rms_norm",
            f"{RN}:200",
            phase,
            [T([1, 1, M_rows, 4096], m=bm)],
            {
                "epsilon": lit(1e-5),
                "weight": w,
                "program_config": cfg(
                    "LayerNormShardedMultiCoreProgramConfig",
                    compute_with_storage_grid_size=[8, rows],
                    subblock_w=4,
                    block_h=1,
                    block_w=16,
                    inplace=False,
                ),
                "memory_config": KM(bm),
                "compute_kernel_config": norm_ck(fp32),
            },
            [T([1, 1, M_rows, 4096], m=bm)],
            notes=f"{which} norm prefill block-sharded",
            count=cnt,
        )
        rec(
            C,
            "ttnn.to_memory_config",
            f"{RN}:209",
            phase,
            [T([1, 1, M_rows, 4096], m=bm), KM(DRAM)],
            {},
            [T([1, 1, M_rows, 4096])],
            notes="back to DRAM after block-sharded RMSNorm",
            count=cnt,
        )
    else:
        rec(
            C,
            "ttnn.rms_norm",
            f"{RN}:212",
            phase,
            [xf],
            {"epsilon": lit(1e-5), "weight": w, "compute_kernel_config": norm_ck(fp32)},
            [T([1, 1, M_rows, 4096])],
            notes=f"{which} norm prefill interleaved (no program/memory config)",
            count=cnt,
        )


# ---------------------------------------------------------------- LM head
def emit_lm_head(C, d, phase):
    cnt = "per decode step" if phase == "decode" else "per prefill"
    x = T([1, 1, 32, 4096], m=d["lm_in_mem"])
    outs = []
    for i, s in enumerate(d["lm_splits"]):
        nbits = s
        pc = dram_mm_cfg(C, 4096, s, 64, "LM")
        pc["fields"]["in0_block_w"] = 2
        pc["fields"]["num_workers_per_dram_bank"] = 1
        rec(
            C,
            "ttnn.linear",
            f"{LM}:257",
            phase,
            [x, T([4096, s], BF8, m=dram_w_mem(C, 4096, s))],
            {"program_config": pc, "memory_config": KM(L1WS), "compute_kernel_config": LMHEAD_CK, "dtype": dt(BF8)},
            [T([1, 1, 32, s], BF8, m=L1WS)],
            conf="inferred",
            notes=f"LM head split {i + 1}/{len(d['lm_splits'])} (DRAM-sharded weight); in0_block_w/workers from "
            "dram_matmul_config(32,4096,split,64) - in0_block_w=2 per static calc, workers assumed 1",
            count=cnt,
        )
        rec(
            C,
            "ttnn.to_memory_config",
            f"{LM}:268",
            phase,
            [T([1, 1, 32, s], BF8, m=L1WS), KM(L1)],
            {},
            [T([1, 1, 32, s], BF8, m=L1)],
            count=cnt,
        )
        outs.append(T([1, 1, 32, s], BF8, m=L1))
    if len(outs) > 1:
        rec(
            C,
            "ttnn.concat",
            f"{LM}:283",
            phase,
            [{"k": "lit", "v": [o["shape"] for o in outs]}],
            {"dim": lit(-1), "memory_config": KM(L1)},
            [T([1, 1, 32, d["vdev"]], BF8, m=L1)],
            notes="concat of LM-head split outputs (list of bf8 L1 tensors, widths in args)",
            count=cnt,
        )


# ---------------------------------------------------------------- decode
def emit_decode(C, d):
    tp, B, arch = C["tp"], C["B"], C["arch"]
    ph = "decode"
    cl = f"per layer x {NL} x decode steps"
    pf = C["prefetch"]
    fused_rope = not C["hf"] and not pf
    # embedding
    tok = T([1, 1, 1, 32], U32, "ROW_MAJOR")
    emb_mem = d["res_mem"] if pf else DRAM
    rec(
        C,
        "ttnn.embedding",
        f"{EM}:70",
        ph,
        [tok, T([1, 1, V, 4096], BF16, "ROW_MAJOR")],
        {"layout": lay("TILE"), "memory_config": KM(emb_mem)},
        [T([1, 1, 32, 4096 // tp], m=emb_mem)],
        conf="inferred",
        notes="decode token embedding; tokens padded to 32 users; weight replicated (dim sharded per device if TP>1 assumed)",
        count="per decode step",
    )
    rec(
        C,
        "ttnn.to_memory_config",
        f"{M}:756",
        ph,
        [T([1, 1, 32, 4096 // tp]), KM(d["res_mem"])],
        {},
        [T([1, 1, 32, 4096 // tp], m=d["res_mem"])],
        notes="embedding output -> decode residual width-sharded",
        count="per decode step",
    )
    # rot mats
    if C["hf"]:
        rows = B
        idx = T([1, rows], U32, "ROW_MAJOR")
        for nm in ("cos", "sin"):
            rec(
                C,
                "ttnn.embedding",
                f"{R}:998; {R}:1001",
                ph,
                [idx, T([1, 1, C["max_seq"], 128], BF16, "ROW_MAJOR")],
                {"layout": lay("TILE"), "memory_config": KM(DRAM)},
                [T([1, 1, rows, 128])],
                count="x2 per decode step (cos,sin)",
                notes="HfRotarySetup.get_rot_mats",
            )
            break
        rec(
            C,
            "ttnn.transpose",
            f"{R}:1013; {R}:1014",
            ph,
            [T([1, 1, rows, 128]), lit(1), lit(2)],
            {},
            [T([1, rows, 1, 128])],
            count="x2 per decode step",
        )
        hsm = mem("HEIGHT_SHARDED", "L1", ncores_ranges(min(B, 64)), (32, 128))
        rec(
            C,
            "ttnn.interleaved_to_sharded",
            f"{R}:1027; {R}:1030",
            ph,
            [T([1, rows, 1, 128]), KM(hsm)],
            {},
            [T([1, rows, 1, 128], m=hsm)],
            count="x2 per decode step",
        )
        cos_t = T([1, B, 1, 128], m=hsm)
    else:
        bpd = B * 2 if fused_rope else B
        rows = max(32, ((bpd + 31) // 32) * 32)
        idx = T([1, rows], U32, "ROW_MAJOR")
        # prefetcher: RotarySetup.get_rot_mats (rope.py:985) shards (TILE_SIZE, head_dim) HEIGHT on the prefetcher
        # worker cores; the grid here is the cores that hold the rows
        emb_m = DRAM if not pf else mem("HEIGHT_SHARDED", "L1", ncores_ranges(rows // 32), (32, 128))
        rec(
            C,
            "ttnn.embedding",
            f"{R}:998; {R}:1001" if pf else f"{R}:718; {R}:721",
            ph,
            [idx, T([1, 1, C["max_seq"], 128], BF16, "ROW_MAJOR")],
            {"layout": lay("TILE"), "memory_config": KM(emb_m)},
            [T([1, 1, rows, 128], m=emb_m)],
            count="x2 per decode step (cos,sin)",
            notes="RotarySetup.get_rot_mats rot_idxs padded to 32" + ("; qk-fused doubles batch" if fused_rope else ""),
        )
        if fused_rope:
            q_rng = ncores_ranges_from(0, B)
            k_rng = ncores_ranges_from(B, B)
            bgrid = q_rng + k_rng if B < 32 else [[0, 0, 7, 7]]
        elif pf:
            bgrid = None
        else:
            bgrid = [[0, 0, 7, 7]] if (arch == "BH" and B % 32 == 0) else ncores_ranges(B)
        if not pf:
            rec(
                C,
                "ttnn.transpose",
                f"{R}:728; {R}:729",
                ph,
                [T([1, 1, rows, 128]), lit(1), lit(2)],
                {},
                [T([1, rows, 1, 128])],
                count="x2 per decode step",
            )
            if bpd % 32 != 0:
                rec(
                    C,
                    "ttnn.__getitem__",
                    R + ":735",
                    ph,
                    [T([1, rows, 1, 128]), {"k": "slices", "v": [[None, None], [0, bpd]]}],
                    {},
                    [T([1, bpd, 1, 128])],
                    conf="inferred",
                    notes="slice rot mats to live batch",
                    count="x2 per decode step",
                )
            hsm = mem("HEIGHT_SHARDED", "L1", bgrid, (32, 128))
            rec(
                C,
                "ttnn.interleaved_to_sharded",
                f"{R}:747; {R}:748",
                ph,
                [T([1, bpd, 1, 128]), KM(hsm)],
                {},
                [T([1, bpd, 1, 128], m=hsm)],
                count="x2 per decode step",
                conf="inferred" if fused_rope else "resolved",
                notes="batch_grid = qk-fused q+k ranges" if fused_rope else "",
            )
            cos_t = T([1, bpd, 1, 128], m=hsm)
        else:
            cos_t = T([1, B, 1, 128], m=mem("HEIGHT_SHARDED", "L1", None))
    for layer_var in range(1):
        # per-layer residual reshard
        rec(
            C,
            "ttnn.to_memory_config",
            f"{M}:1130",
            ph,
            [T([1, 1, 32, 4096 // tp], m=d["res_mem"]), KM(d["res_mem"])],
            {},
            [T([1, 1, 32, 4096 // tp], m=d["res_mem"])],
            notes="per-layer to residual_mem_cfg (non-galaxy decode)",
            count=cl,
        )
        emit_norm(C, d, ph, 32, "attn")
        x = T([1, 1, 32, 4096], m=d["attn_in_mem"])
        # QKV
        if pf:
            rec(
                C,
                "ttnn.linear",
                f"{A}:888",
                ph,
                [x, T([4096, d["qkv"]], BF8, m=mem("WIDTH_SHARDED", "DRAM"))],
                {
                    "memory_config": KM(L1WS),
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                        note="prefetcher ring config (matmul_1d_ring_config)",
                    ),
                    "compute_kernel_config": HIFI2,
                    "dtype": dt(BF16),
                    "global_cb": lit("prefetcher.global_cb"),
                    "sub_device_id": lit("worker_sub_device"),
                },
                [T([1, 1, 32, d["qkv"]], m=L1WS)],
                conf="unresolved",
                notes="prefetcher ring matmul; ring core grid/shard shapes not resolved statically",
                count=cl,
            )
        else:
            rec(
                C,
                "ttnn.linear",
                f"{A}:888",
                ph,
                [x, T([4096, d["qkv"]], BF8, m=dram_w_mem(C, 4096, d["qkv"]))],
                {
                    "memory_config": KM(L1WS),
                    "program_config": dram_mm_cfg(C, 4096, d["qkv"], 32, "WQKV"),
                    "compute_kernel_config": HIFI2,
                    "dtype": dt(BF16),
                },
                [T([1, 1, 32, d["qkv"]], m=L1WS)],
                notes="decode fused QKV DRAM-sharded matmul (WQKV bf8)",
                count=cl,
            )
            rec(
                C,
                "ttnn.sharded_to_interleaved",
                f"{A}:933",
                ph,
                [T([1, 1, 32, d["qkv"]], m=L1WS), KM(L1), dt(BF16)],
                {},
                [T([1, 1, 32, d["qkv"]], m=L1)],
                count=cl,
            )
        qm = L1 if not pf else L1WS
        rec(
            C,
            "ttnn.reshape",
            f"{A}:939",
            ph,
            [
                T([1, 1, 32, d["qkv"]], m=qm),
                {"k": "lit", "v": [1, 1, B, d["qkv"]]},
                {"k": "lit", "v": [1, 1, 32, d["qkv"]]},
            ],
            {},
            [T([1, 1, B, d["qkv"]], m=qm)],
            count=cl,
        )
        if pf:
            hm = mem("HEIGHT_SHARDED", "L1", None)
        elif arch == "BH":
            hm = mem("HEIGHT_SHARDED", "L1", grid_rect(8, 4), (32, 128))
        else:
            hm = L1HS
        rec(
            C,
            "ttnn.experimental.nlp_create_qkv_heads_decode",
            f"{A}:950",
            ph,
            [T([1, 1, B, d["qkv"]], m=qm)],
            {"num_heads": lit(d["nh"]), "num_kv_heads": lit(d["nkv"]), "memory_config": KM(hm)},
            [T([1, B, d["nh"], 128], m=hm), T([1, B, d["nkv"], 128], m=hm), T([1, B, d["nkv"], 128], m=hm)],
            conf="inferred" if pf else "resolved",
            count=cl,
            notes="WH: L1_HEIGHT_SHARDED default spec; BH: HEIGHT (32,128) on CoreGrid 4x8"
            + ("; prefetcher: HEIGHT on worker cores (grid unresolved)" if pf else ""),
        )
        tm_shape = [1, 1, 32 * (2 * B if fused_rope else B), 32]
        if fused_rope:
            qm2 = mem("HEIGHT_SHARDED", "L1", q_rng, (32, 128))
            km2 = mem("HEIGHT_SHARDED", "L1", k_rng, (32, 128))
            rec(
                C,
                "ttnn.to_memory_config",
                f"{A}:778",
                ph,
                [T([1, B, d["nh"], 128], m=hm), KM(qm2)],
                {},
                [T([1, B, d["nh"], 128], m=qm2)],
                conf="inferred",
                notes="to_qk_fused_memory_config: Q range",
                count=cl,
            )
            rec(
                C,
                "ttnn.to_memory_config",
                f"{A}:779",
                ph,
                [T([1, B, d["nkv"], 128], m=hm), KM(km2)],
                {},
                [T([1, B, d["nkv"], 128], m=km2)],
                conf="inferred",
                notes="to_qk_fused_memory_config: K range",
                count=cl,
            )
            tmm = mem("HEIGHT_SHARDED", "L1", cos_t["mem"]["shard"]["grid"], (32, 32))
            rec(
                C,
                "ttnn.experimental.rotary_embedding_llama_fused_qk",
                f"{A}:799",
                ph,
                [T([1, B, d["nh"], 128], m=qm2), T([1, B, d["nkv"], 128], m=km2), cos_t, cos_t, T(tm_shape, m=tmm)],
                {},
                [T([1, B, d["nh"], 128], m=qm2), T([1, B, d["nkv"], 128], m=km2)],
                conf="inferred",
                notes="qk-fused decode RoPE (cos,sin same spec); q/k core ranges assumed consecutive 0..B-1 / B..2B-1; "
                "trans_mat shape assumed [1,1,32*2B,32]",
                count=cl,
            )
            qo, ko = T([1, B, d["nh"], 128], m=qm2), T([1, B, d["nkv"], 128], m=km2)
        elif C["hf"]:
            for nh_, nm in ((d["nh"], "q"), (d["nkv"], "k")):
                rec(
                    C,
                    "ttnn.experimental.rotary_embedding_hf",
                    f"{A}:810; {A}:816",
                    ph,
                    [T([1, B, nh_, 128], m=hm), cos_t, cos_t],
                    {"is_decode_mode": lit(True)},
                    [T([1, B, nh_, 128], m=hm)],
                    conf="inferred",
                    notes=f"--use_hf_rope decode RoPE on {nm} (output mem assumed = input)",
                    count=cl,
                )
            qo, ko = T([1, B, d["nh"], 128], m=hm), T([1, B, d["nkv"], 128], m=hm)
        else:
            tmm = mem("HEIGHT_SHARDED", "L1", None)
            for nh_, nm in ((d["nh"], "q"), (d["nkv"], "k")):
                rec(
                    C,
                    "ttnn.experimental.rotary_embedding_llama",
                    f"{A}:784; {A}:789",
                    ph,
                    [T([1, B, nh_, 128], m=hm), cos_t, cos_t, T([1, 1, 32 * B, 32], m=tmm)],
                    {"is_decode_mode": lit(True)},
                    [T([1, B, nh_, 128], m=hm)],
                    conf="unresolved",
                    notes=f"prefetcher decode RoPE on {nm}",
                    count=cl,
                )
            qo, ko = T([1, B, d["nh"], 128], m=hm), T([1, B, d["nkv"], 128], m=hm)
        cache = T([1024, d["nkv"], 32, 128], BF8)
        pos = T([B], I32, "ROW_MAJOR")
        pt = T([B, 1024 // B], I32, "ROW_MAJOR")
        if fused_rope:
            rec(
                C,
                "ttnn.experimental.paged_fused_update_cache",
                f"{A}:991",
                ph,
                [cache, ko, cache, ko],
                {"update_idxs_tensor": pos, "page_table": pt},
                [cache, cache],
                conf="inferred",
                notes="paged KV cache [max_num_blocks=1024, kv_heads/TP, block 32, 128] bf8; V uses same spec as K",
                count=cl,
            )
        else:
            rec(
                C,
                "ttnn.experimental.paged_update_cache",
                f"{A}:995; {A}:998",
                ph,
                [cache, ko],
                {"update_idxs_tensor": pos, "page_table": pt},
                [cache],
                conf="inferred",
                notes="x2 (K and V)",
                count=cl + " x2",
            )
        sdpa_pc = cfg(
            "SDPAProgramConfig",
            compute_with_storage_grid_size=[8, 8],
            q_chunk_size=0,
            k_chunk_size=0,
            exp_approx_mode=False,
            **({"sub_core_grids": "prefetcher worker cores from (1,0), 64 cores"} if pf else {}),
        )
        rec(
            C,
            "ttnn.transformer.paged_scaled_dot_product_attention_decode",
            f"{A}:1009",
            ph,
            [qo, cache, cache],
            {
                "page_table_tensor": pt,
                "cur_pos_tensor": pos,
                "scale": lit(128**-0.5),
                "sliding_window_size": lit(None),
                "program_config": sdpa_pc,
                "compute_kernel_config": HIFI2,
                "memory_config": KM(DRAM),
            },
            [T([1, B, d["nh"], 128])],
            count=cl,
        )
        som = mem("HEIGHT_SHARDED", "L1", ncores_ranges(B), (32, 128))
        rec(
            C,
            "ttnn.to_memory_config",
            f"{A}:1035",
            ph,
            [T([1, B, d["nh"], 128]), KM(som)],
            {},
            [T([1, B, d["nh"], 128], m=som)],
            count=cl,
        )
        cat_cores = 4096 // tp // 128
        cm = mem("WIDTH_SHARDED", "L1", ncores_ranges(cat_cores), (32, 128))
        rec(
            C,
            "ttnn.experimental.nlp_concat_heads_decode",
            f"{A}:1042",
            ph,
            [T([1, B, d["nh"], 128], m=som)],
            {"num_heads": lit(d["nh"])},
            [T([1, 1, B, 4096 // tp], m=cm)],
            conf="inferred",
            notes="output width-sharded (32,128) per head (grid assumed first num_heads cores)",
            count=cl,
        )
        if C["fused_agmm"]:
            rec(
                C,
                "ttnn.to_memory_config",
                f"{A}:1051",
                ph,
                [T([1, 1, B, 512], m=cm), KM(cm)],
                {},
                [T([1, 1, B, 512], m=cm)],
                conf="inferred",
                notes="to concat_heads_output_mem (assumed same spec)",
                count=cl,
            )
            rec(
                C,
                "ttnn.experimental.all_gather_matmul_async",
                f"{A}:1058",
                ph,
                [T([1, 1, B, 512], m=cm), T([4096, 512], BF8)],
                {
                    "dim": lit(3),
                    "all_gather_core_grid_offset": lit([0, 4]),
                    "num_links": lit(4),
                    "topology": lit("Ring"),
                    "chunks_per_sync": lit(1),
                    "num_workers_per_link": lit(1),
                    "memory_config_ag": KM(L1WS),
                    "memory_config_mm": KM(L1WS),
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                        compute_with_storage_grid_size=[8, 1],
                        in0_block_w=16,
                        per_core_M=1,
                        per_core_N=2,
                        mcast_in0=True,
                    ),
                    "compute_kernel_config": HIFI2,
                },
                [T([1, 1, B, 4096], m=L1WS), T([1, 1, B, 512], m=L1WS)],
                conf="inferred",
                md=True,
                ccl={"cluster_axis": None, "topology": "Ring", "num_links": 4, "dim": 3, "ring_size": 8},
                notes="galaxy DP-4 (1x8 submesh) fused all-gather+WO matmul (attn_agmm 4/1/1); wo column-sharded [4096,512]/dev",
                count=cl,
            )
            rec(
                C,
                "ttnn.to_memory_config",
                f"{A}:1102",
                ph,
                [T([1, 1, B, 512], m=L1WS), KM(d["res_mem"])],
                {},
                [T([1, 1, 32, 512], m=d["res_mem"])],
                conf="inferred",
                count=cl,
            )
        elif pf:
            rec(
                C,
                "ttnn.to_memory_config",
                f"{A}:1051",
                ph,
                [T([1, 1, B, 4096], m=cm), KM(mem("WIDTH_SHARDED", "L1", None))],
                {},
                [T([1, 1, B, 4096], m=mem("WIDTH_SHARDED", "L1", None))],
                conf="unresolved",
                notes="prefetcher: concat output to ring-sharded WO input",
                count=cl,
            )
            rec(
                C,
                "ttnn.linear",
                f"{A}:1091",
                ph,
                [T([1, 1, B, 4096], m=L1WS), T([4096, 4096], BF8, m=mem("WIDTH_SHARDED", "DRAM"))],
                {
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig", note="prefetcher ring config"
                    ),
                    "compute_kernel_config": HIFI2,
                    "global_cb": lit("prefetcher.global_cb"),
                },
                [T([1, 1, B, 4096], m=L1WS)],
                conf="unresolved",
                notes="prefetcher WO ring matmul",
                count=cl,
            )
            rec(
                C,
                "ttnn.to_memory_config",
                f"{A}:1102",
                ph,
                [T([1, 1, 32, 4096], m=L1WS), KM(d["res_mem"])],
                {},
                [T([1, 1, 32, 4096], m=d["res_mem"])],
                conf="inferred",
                count=cl,
            )
        else:
            k = 4096 // tp
            rec(
                C,
                "ttnn.linear",
                f"{A}:1138",
                ph,
                [T([1, 1, B, k], m=cm), T([k, 4096], BF8, m=dram_w_mem(C, k, 4096))],
                {
                    "program_config": dram_mm_cfg(C, k, 4096, 32 // tp, "WO"),
                    "memory_config": KM(L1WS),
                    "dtype": lit(None),
                    "compute_kernel_config": HIFI2,
                },
                [T([1, 1, B, 4096], m=L1WS)],
                notes="decode WO DRAM-sharded matmul",
                count=cl,
            )
            if tp > 1:
                rec(
                    C,
                    "ttnn.experimental.reduce_scatter_minimal_async",
                    f"{CC}:187",
                    ph,
                    [T([1, 1, 32, 4096], m=L1WS)],
                    {
                        "dim": lit(3),
                        "num_links": lit(4),
                        "topology": lit("Linear"),
                        "memory_config": KM(L1WS),
                        "chunks_per_sync": lit(10),
                        "num_workers_per_link": lit(2),
                        "num_buffers_per_channel": lit(2),
                    },
                    [T([1, 1, 32, 2048], m=L1WS)],
                    conf="inferred",
                    md=True,
                    ccl={"cluster_axis": 0, "topology": "Linear", "num_links": 4, "dim": 3, "ring_size": 2},
                    notes="tt_all_reduce cluster_axis 0 on 1x2 submesh -> reduce_scatter (dtype ccl bf8 assumed not applied)",
                    count=cl,
                )
            rec(
                C,
                "ttnn.to_memory_config",
                f"{A}:1170",
                ph,
                [T([1, 1, 32, 4096 // tp], m=L1WS), KM(d["res_mem"])],
                {},
                [T([1, 1, 32, 4096 // tp], m=d["res_mem"])],
                count=cl,
            )
        # decoder add
        r_ = T([1, 1, 32, 4096 // tp], m=d["res_mem"])
        rec(
            C,
            "ttnn.to_memory_config",
            f"{D}:351",
            ph,
            [r_, KM(d["res_mem"])],
            {},
            [r_],
            count=cl,
            notes="attn_out -> skip_mem_cfg (residual)",
        )
        rec(
            C,
            "ttnn.add",
            f"{D}:354; {D}:376",
            ph,
            [r_, r_],
            {"memory_config": KM(d["res_mem"]), "dtype": dt(BF16)},
            [r_],
            count=cl + " x2 (attn residual, ffn residual)",
        )
        emit_norm(C, d, ph, 32, "ff")
        # MLP
        n1 = 14336 // tp
        xm = T([1, 1, 32, 4096], m=d["mlp_in_mem"])
        for wdt, ck, lyr in ((BF4, LOFI, "layers 0-30"), (BF8, HIFI2_FP16, "layer 31")):
            if pf:
                wdt = BF4
            rec(
                C,
                "ttnn.linear",
                f"{ML}:207; {ML}:224",
                ph,
                [xm, T([4096, n1], wdt, m=dram_w_mem(C, 4096, n1))],
                {
                    "dtype": dt(BF16),
                    "compute_kernel_config": ck,
                    "program_config": dram_mm_cfg(C, 4096, n1, d["mlp_cores"], "FF13")
                    if not pf
                    else cfg("MatmulMultiCoreReuseMultiCast1DProgramConfig", note="prefetcher ring config"),
                    "memory_config": KM(L1WS),
                },
                [T([1, 1, 32, n1], m=L1WS)],
                conf="unresolved" if pf else "resolved",
                notes=f"FF1/FF3 decode ({lyr}); x2 (w1,w3)"
                + ("; prefetcher forces decoder-0 dtype BFP4 for all layers" if pf else ""),
                count=("per layer x 31" if lyr.startswith("layers") else "x1 (last layer)") + " x2 x decode steps",
            )
        rec(
            C,
            "ttnn.multiply",
            f"{ML}:318",
            ph,
            [T([1, 1, 32, n1], m=L1WS), T([1, 1, 32, n1], m=L1WS)],
            {"input_tensor_a_activations": {"k": "acts", "v": ["SILU"]}, "dtype": dt(BF8), "memory_config": KM(L1WS)},
            [T([1, 1, 32, n1], BF8, m=L1WS)],
            notes="SwiGLU gate (ttnn.mul)",
            count=cl,
        )
        if not pf:
            rec(
                C,
                "ttnn.to_memory_config",
                f"{ML}:328",
                ph,
                [T([1, 1, 32, n1], BF8, m=L1WS), KM(d["binmult_mem"])],
                {},
                [T([1, 1, 32, n1], BF8, m=d["binmult_mem"])],
                count=cl,
            )
        w2in = T([1, 1, 32, n1], BF8, m=d["binmult_mem"] if not pf else L1WS)
        rec(
            C,
            "ttnn.linear",
            f"{ML}:379",
            ph,
            [w2in, T([n1, 4096], BF8, m=dram_w_mem(C, n1, 4096))],
            {
                "compute_kernel_config": HIFI2_FP16,
                "dtype": dt(BF16),
                "program_config": dram_mm_cfg(C, n1, 4096, d["mlp2_cores"], "FF2")
                if not pf
                else cfg("MatmulMultiCoreReuseMultiCast1DProgramConfig", note="prefetcher ring config"),
                "memory_config": KM(L1WS),
            },
            [T([1, 1, 32, 4096], m=L1WS)],
            conf="unresolved" if pf else "resolved",
            notes="FF2 decode",
            count=cl,
        )
        if tp > 1:
            rec(
                C,
                "ttnn.experimental.reduce_scatter_minimal_async",
                f"{CC}:187",
                ph,
                [T([1, 1, 32, 4096], m=L1WS)],
                {
                    "dim": lit(3),
                    "num_links": lit(4),
                    "topology": lit(topo(C)),
                    "memory_config": KM(L1WS),
                    "intermediate_memory_config": KM(L1),
                    "chunks_per_sync": lit(1),
                    "num_workers_per_link": lit(1),
                    "num_buffers_per_channel": lit(2),
                },
                [T([1, 1, 32, 4096 // tp], m=L1WS)],
                conf="inferred",
                md=True,
                ccl={"cluster_axis": 0, "topology": topo(C), "num_links": 4, "dim": 3, "ring_size": tp},
                notes="MLP tt_all_reduce -> reduce_scatter; galaxy-cluster mlp_rs 4/1/1, rs_memory_config L1",
                count=cl,
            )
        rec(
            C,
            "ttnn.reshape",
            f"{ML}:426",
            ph,
            [T([1, 1, 32, 4096 // tp], m=L1WS), {"k": "lit", "v": [1, 1, 32, 4096 // tp]}],
            {},
            [T([1, 1, 32, 4096 // tp], m=L1WS)],
            count=cl,
        )
        rec(
            C,
            "ttnn.to_memory_config",
            f"{ML}:431",
            ph,
            [T([1, 1, 32, 4096 // tp], m=L1WS), KM(d["res_mem"])],
            {},
            [T([1, 1, 32, 4096 // tp], m=d["res_mem"])],
            count=cl,
        )
    emit_norm(C, d, ph, 32, "lm")
    emit_lm_head(C, d, ph)
    if pf:
        rec(
            C,
            "ttnn.untilize",
            f"{M}:1071",
            ph,
            [T([1, 1, 32, V], BF8)],
            {
                "use_multicore": lit(True),
                "memory_config": KM(DRAM),
                "sub_core_grids": lit("prefetcher.all_worker_cores_range_set"),
            },
            [T([1, 1, 32, V], BF16, "ROW_MAJOR")],
            conf="inferred",
            notes="prefetcher disables on-device sampling -> logits untilized for host sampling",
            count="per decode step",
        )
    else:
        rec(
            C,
            "ttnn.plus_one",
            f"{M}:960",
            ph,
            [pos],
            {"skip_negative_entries": lit(True)},
            [pos],
            count="per decode step",
            notes="on-device position increment (traced/on-device sampling path)",
        )
        rec(
            C,
            "ttnn.plus_one",
            f"{M}:961",
            ph,
            [idx],
            {},
            [idx],
            count="per decode step",
            notes="rot_mat_idxs increment",
        )


# ---------------------------------------------------------------- prefill
def emit_prefill(C, d, S, Bp, tag):
    tp, arch = C["tp"], C["arch"]
    ph = "prefill"
    Mr = S * Bp
    cl = f"per layer x {NL} per prefill ({tag})"
    cnt1 = f"per prefill ({tag})"
    rec(
        C,
        "ttnn.embedding",
        f"{EM}:70",
        ph,
        [T([1, 1, 1, Mr], U32, "ROW_MAJOR"), T([1, 1, V, 4096], BF16, "ROW_MAJOR")],
        {"layout": lay("TILE"), "memory_config": lit(None)},
        [T([1, 1, Mr, 4096 // tp])],
        conf="inferred",
        notes="prefill token embedding (padded prompt)",
        count=cnt1,
    )
    L = C["rope_len"]
    for _ in range(1):
        rec(
            C,
            "ttnn.__getitem__",
            f"{M}:376; {M}:384",
            ph,
            [T([1, 1, L, 128]), {"k": "slices", "v": [[None, None], [None, None], [0, S]]}],
            {},
            [T([1, 1, S, 128])],
            conf="inferred",
            notes="prefill cos/sin table slice to padded seq len (x2 cos,sin)",
            count=cnt1 + " x2",
        )
    # norm
    if Bp > 1:
        rec(
            C,
            "ttnn.reshape",
            f"{D}:331; {D}:349",
            ph,
            [T([Bp, 1, S, 4096]), {"k": "lit", "v": [1, 1, Mr, 4096]}],
            {},
            [T([1, 1, Mr, 4096])],
            conf="inferred",
            notes="batched prefill flatten/unflatten around attention",
            count=cl + " x2",
        )
    emit_norm(C, d, ph, Mr, "attn")
    xin = T([1, 1, Mr, 4096])
    qkv = d["qkv"]
    minimal_qkv = Mr > 128 or C["dp4"]
    if Mr > 2048:
        rec(
            C,
            "ttnn.reshape",
            f"{A}:1211",
            ph,
            [xin, {"k": "lit", "v": [1, Mr // 2048, 2048, -1]}],
            {},
            [T([1, Mr // 2048, 2048, 4096])],
            count=cl,
        )
        xin = T([1, Mr // 2048, 2048, 4096])
    qshape = xin["shape"][:3] + [qkv]
    if minimal_qkv:
        mb, sbw = (4, 4) if (arch == "WH" and tp == 1) else (8, 1)
        rec(
            C,
            "ttnn.experimental.minimal_matmul",
            f"{A}:1214",
            ph,
            [xin, T([4096, qkv], BF8)],
            {
                "compute_kernel_config": HIFI2,
                "config": cfg(
                    "MinimalMatmulConfig",
                    M_block_size=mb,
                    K_block_size=8,
                    N_block_size=8,
                    subblock_h=1,
                    subblock_w=sbw,
                    compute_with_storage_grid_size=[8, 10] if arch == "BH" else [8, 8],
                ),
            },
            [T(qshape)],
            notes="prefill QKV minimal_matmul (seq>128, or galaxy DP-4 1x8 at 128)",
            count=cl,
        )
    else:
        pcn = math.ceil(qkv / 32 / 8)
        rec(
            C,
            "ttnn.linear",
            f"{A}:1221",
            ph,
            [xin, T([4096, qkv], BF8)],
            {
                "dtype": dt(BF16),
                "memory_config": KM(DRAM),
                "compute_kernel_config": HIFI2,
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCastProgramConfig",
                    compute_with_storage_grid_size=[8, 10] if arch == "BH" else [8, 8],
                    in0_block_w=1,
                    out_subblock_h=1,
                    out_subblock_w=out_sbw(pcn) if (arch == "WH" and tp == 1) else 1,
                    per_core_M=max(1, math.ceil(Mr / 32 / 8)),
                    per_core_N=pcn,
                    transpose_mcast=False,
                    fused_activation=None,
                    fuse_batch=True,
                ),
            },
            [T(qshape)],
            conf="inferred",
            notes="prefill QKV linear at seq 128",
            count=cl,
        )
    if Mr > 2048:
        rec(
            C,
            "ttnn.reshape",
            f"{A}:1244",
            ph,
            [T(qshape), {"k": "lit", "v": [1, 1, Mr, qkv]}],
            {},
            [T([1, 1, Mr, qkv])],
            conf="inferred",
            count=cl,
        )
    hin = T([Bp, 1, S, qkv])
    if Bp > 1:
        rec(
            C,
            "ttnn.reshape",
            f"{A}:1252",
            ph,
            [T([1, 1, Mr, qkv]), {"k": "lit", "v": [Bp, 1, S, qkv]}],
            {},
            [hin],
            conf="inferred",
            count=cl,
        )
    nh, nkv = d["nh"], d["nkv"]
    rec(
        C,
        "ttnn.experimental.nlp_create_qkv_heads",
        f"{A}:1261",
        ph,
        [hin],
        {"num_heads": lit(nh), "num_kv_heads": lit(nkv), "transpose_k_heads": lit(False), "memory_config": KM(DRAM)},
        [T([Bp, nh, S, 128]), T([Bp, nkv, S, 128]), T([Bp, nkv, S, 128])],
        count=cl,
    )
    cos = T([1, 1, S, 128])
    for nh_, nm in ((nh, "q"), (nkv, "k")):
        if C["hf"]:
            rec(
                C,
                "ttnn.experimental.rotary_embedding_hf",
                f"{A}:847; {A}:857",
                ph,
                [T([Bp, nh_, S, 128]), cos, cos],
                {"is_decode_mode": lit(False)},
                [T([Bp, nh_, S, 128])],
                notes=f"hf prefill RoPE {nm}",
                count=cl,
            )
        else:
            rec(
                C,
                "ttnn.experimental.rotary_embedding_llama",
                f"{A}:825; {A}:833",
                ph,
                [T([Bp, nh_, S, 128]), cos, cos, T([1, 1, 32, 32])],
                {"is_decode_mode": lit(False)},
                [T([Bp, nh_, S, 128])],
                conf="inferred",
                notes=f"prefill RoPE {nm}; trans_mat_prefill shape assumed [1,1,32,32] DRAM",
                count=cl,
            )
    rec(
        C,
        "ttnn.typecast",
        f"{A}:1298; {A}:1307",
        ph,
        [T([Bp, nkv, S, 128])],
        {"dtype": dt(BF8)},
        [T([Bp, nkv, S, 128], BF8)],
        notes="K and V to kv-cache dtype",
        count=cl + " x2",
    )
    cache = T([1024, nkv, 32, 128], BF8)
    pt = T([1, 1024 // C["B"]], I32, "ROW_MAJOR")
    if Bp > 1:
        rec(
            C,
            "ttnn.__getitem__",
            f"{A}:1340",
            ph,
            [T([Bp, nkv, S, 128], BF8), {"k": "slices", "v": [[0, 1]]}],
            {},
            [T([1, nkv, S, 128], BF8)],
            conf="inferred",
            notes="per-slot slice for batched paged fill",
            count=cl + f" x2 x{Bp}",
        )
    rec(
        C,
        "ttnn.experimental.paged_fill_cache",
        f"{A}:1352; {A}:1353; {A}:1359; {A}:1360",
        ph,
        [cache, T([1, nkv, S, 128], BF8), pt],
        {"batch_idx": lit(0)},
        [cache],
        conf="inferred",
        notes="K and V paged fill; page_table row width assumed max_num_blocks/max_batch; batch_idx=user slot",
        count=cl + (f" x2 x{Bp}" if Bp > 1 else " x2"),
    )
    rec(
        C,
        "ttnn.typecast",
        f"{A}:1378",
        ph,
        [T([Bp, nh, S, 128])],
        {"dtype": dt(BF8)},
        [T([Bp, nh, S, 128], BF8)],
        count=cl,
    )
    ch = 64 if S < 2048 else 256
    rec(
        C,
        "ttnn.transformer.scaled_dot_product_attention",
        f"{A}:1409",
        ph,
        [T([Bp, nh, S, 128], BF8), T([Bp, nkv, S, 128], BF8), T([Bp, nkv, S, 128], BF8)],
        {
            "is_causal": lit(True),
            "sliding_window_size": lit(None),
            "scale": lit(128**-0.5),
            "compute_kernel_config": HIFI4,
            "program_config": cfg(
                "SDPAProgramConfig",
                compute_with_storage_grid_size=[11, 10] if arch == "BH" else [8, 8],
                q_chunk_size=ch,
                k_chunk_size=ch,
                exp_approx_mode=False,
            ),
        },
        [T([Bp, nh, S, 128])],
        conf="inferred" if arch == "BH" else "resolved",
        notes="BH grid = full compute grid (assumed 11x10)" if arch == "BH" else "",
        count=cl,
    )
    if Bp == 1:
        rec(
            C,
            "ttnn.reshape",
            f"{A}:1430",
            ph,
            [T([1, nh, S, 128]), {"k": "lit", "v": [1, nh, -1, 128]}],
            {},
            [T([1, nh, S, 128])],
            count=cl,
        )
    rec(
        C,
        "ttnn.experimental.nlp_concat_heads",
        f"{A}:1437",
        ph,
        [T([Bp, nh, S, 128])],
        {"memory_config": KM(DRAM)},
        [T([Bp, 1, S, 4096 // tp])],
        count=cl,
    )
    k = 4096 // tp
    ao = T([1, 1, Mr, k])
    if Bp > 1:
        rec(
            C,
            "ttnn.reshape",
            f"{A}:1447",
            ph,
            [T([Bp, 1, S, k]), {"k": "lit", "v": [1, 1, Mr, -1]}],
            {},
            [ao],
            count=cl,
        )
    if Mr > 1024:
        rec(
            C,
            "ttnn.reshape",
            f"{A}:1451",
            ph,
            [ao, {"k": "lit", "v": [1, Mr // 1024, 1024, -1]}],
            {},
            [T([1, Mr // 1024, 1024, k])],
            count=cl,
        )
        ao = T([1, Mr // 1024, 1024, k])
    mm = min(Mr, 1024)
    if C["fused_agmm"]:
        rec(
            C,
            "ttnn.experimental.all_gather_async",
            f"{A}:1455",
            ph,
            [ao],
            {
                "dim": lit(3),
                "num_links": lit(1),
                "topology": lit("Ring"),
                "memory_config": KM(DRAM),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T(ao["shape"][:3] + [4096])],
            conf="inferred",
            md=True,
            ccl={"cluster_axis": None, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 8},
            notes="DP-4 fused-agmm layout: prefill gathers heads before column-sharded WO",
            count=cl,
        )
        wo_in, kk, nn_ = T(ao["shape"][:3] + [4096]), 4096, 512
    else:
        wo_in, kk, nn_ = ao, k, 4096
    rows, cols = 8, largest_div(kk // 32)
    pcn = math.ceil(nn_ / (32 * 8))
    rec(
        C,
        "ttnn.linear",
        f"{A}:1469",
        ph,
        [wo_in, T([kk, nn_], BF8)],
        {
            "compute_kernel_config": HIFI2,
            "dtype": dt(BF8),
            "memory_config": KM(DRAM),
            "program_config": cfg(
                "MatmulMultiCoreReuseMultiCastProgramConfig",
                compute_with_storage_grid_size=[cols, rows],
                in0_block_w=largest_div(kk // 32 // rows),
                out_subblock_h=1,
                out_subblock_w=out_sbw(pcn),
                per_core_M=math.ceil(mm / (32 * rows)),
                per_core_N=pcn,
                transpose_mcast=False,
                fused_activation=None,
                fuse_batch=False,
            ),
        },
        [T(wo_in["shape"][:3] + [nn_], BF8)],
        conf="inferred",
        notes="prefill WO; matmul_config(m=min(S,1024)) with dram_sharded_wo per_core_N; fuse_batch assumed False",
        count=cl,
    )
    res_w = 4096 // tp
    if tp > 1 and not C["fused_agmm"]:
        rec(
            C,
            "ttnn.experimental.reduce_scatter_minimal_async",
            f"{CC}:187",
            ph,
            [T(wo_in["shape"][:3] + [4096], BF8)],
            {
                "dim": lit(3),
                "num_links": lit(4),
                "topology": lit(topo(C)),
                "memory_config": KM(DRAM),
                "intermediate_memory_config": KM(DRAM),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T(wo_in["shape"][:3] + [res_w], BF8)],
            conf="inferred",
            md=True,
            ccl={"cluster_axis": 0, "topology": topo(C), "num_links": 4, "dim": 3, "ring_size": tp},
            notes="prefill attention all-reduce on 1x2 submesh",
            count=cl,
        )
    r_ = T([1, 1, Mr, res_w])
    if Mr > 1024:
        rec(
            C,
            "ttnn.reshape",
            f"{A}:1479",
            ph,
            [T([1, Mr // 1024, 1024, res_w], BF8), {"k": "lit", "v": [1, 1, Mr, -1]}],
            {},
            [T([1, 1, Mr, res_w], BF8)],
            conf="inferred",
            count=cl,
        )
    rec(
        C,
        "ttnn.to_memory_config",
        f"{D}:351",
        ph,
        [T([1, 1, Mr, res_w], BF8), KM(DRAM)],
        {},
        [T([1, 1, Mr, res_w], BF8)],
        count=cl,
    )
    rec(
        C,
        "ttnn.add",
        f"{D}:354",
        ph,
        [r_, T([1, 1, Mr, res_w], BF8)],
        {"memory_config": KM(DRAM), "dtype": lit(None)},
        [r_],
        count=cl,
        notes="attention residual add (attn_out bf8)",
    )
    emit_norm(C, d, ph, Mr, "ff")
    cutoff = 512 if (arch == "BH" or C["devname"] == "N150") else 1024
    x = T([1, 1, Mr, 4096])
    if Mr >= cutoff:
        rec(
            C,
            "ttnn.reshape",
            f"{ML}:195",
            ph,
            [x, {"k": "lit", "v": [1, Mr // cutoff, cutoff, -1]}],
            {},
            [T([1, Mr // cutoff, cutoff, 4096])],
            count=cl,
        )
        x = T([1, Mr // cutoff, cutoff, 4096])
    n1 = 14336 // tp
    m1 = min(Mr, cutoff)
    pcn1 = math.ceil(n1 / (32 * 8))
    ib = 4 if (C["devname"] == "N150" and Mr >= cutoff) else largest_div(128 // 8)
    for wdt, ck, lyr in ((BF4, LOFI, "layers 0-30"), (BF8, HIFI2_FP16, "layer 31")):
        if C["prefetch"]:
            wdt = BF4
        rec(
            C,
            "ttnn.linear",
            f"{ML}:207; {ML}:224",
            ph,
            [x, T([4096, n1], wdt)],
            {
                "dtype": dt(BF16),
                "compute_kernel_config": ck,
                "memory_config": KM(DRAM),
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCastProgramConfig",
                    compute_with_storage_grid_size=[8, 8],
                    in0_block_w=ib,
                    out_subblock_h=1,
                    out_subblock_w=out_sbw(pcn1),
                    per_core_M=math.ceil(m1 / (32 * 8)),
                    per_core_N=pcn1,
                    transpose_mcast=False,
                    fused_activation=None,
                    fuse_batch=False,
                ),
            },
            [T(x["shape"][:3] + [n1])],
            conf="inferred",
            notes=f"prefill FF1/FF3 ({lyr}); x2 (w1,w3); prefill_len_cutoff={cutoff}",
            count=("per layer x 31" if lyr.startswith("layers") else "x1 (last layer)") + f" x2 per prefill ({tag})",
        )
    hs = x["shape"][:3] + [n1]
    rec(
        C,
        "ttnn.multiply",
        f"{ML}:318",
        ph,
        [T(hs), T(hs)],
        {"input_tensor_a_activations": {"k": "acts", "v": ["SILU"]}, "dtype": dt(BF8), "memory_config": KM(DRAM)},
        [T(hs, BF8)],
        notes="SwiGLU gate (ttnn.mul)",
        count=cl,
    )
    if Mr > 128:
        rec(
            C,
            "ttnn.experimental.minimal_matmul",
            f"{ML}:368",
            ph,
            [T(hs, BF8), T([n1, 4096], BF8)],
            {
                "dtype": lit(None),
                "compute_kernel_config": HIFI2_FP16,
                "config": cfg(
                    "MinimalMatmulConfig",
                    M_block_size=4 if (arch == "WH" and tp == 1) else 8,
                    K_block_size=8,
                    N_block_size=8,
                    subblock_h=1,
                    subblock_w=4 if (arch == "WH" and tp == 1) else 1,
                    compute_with_storage_grid_size=[8, 8],
                ),
            },
            [T(hs[:3] + [4096], BF8)],
            conf="inferred",
            notes="prefill FF2 minimal_matmul; mlp2_grid assumed (8,8); output dtype None -> input dtype",
            count=cl,
        )
        w2o = BF8
    else:
        k2 = n1 // 32
        cols2 = largest_div(k2)
        rec(
            C,
            "ttnn.linear",
            f"{ML}:379",
            ph,
            [T(hs, BF8), T([n1, 4096], BF8)],
            {
                "compute_kernel_config": HIFI2_FP16,
                "dtype": dt(BF16),
                "memory_config": KM(DRAM),
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCastProgramConfig",
                    compute_with_storage_grid_size=[cols2, 8],
                    in0_block_w=largest_div(k2 // 8),
                    out_subblock_h=1,
                    out_subblock_w=4,
                    per_core_M=1,
                    per_core_N=16,
                    transpose_mcast=False,
                    fused_activation=None,
                    fuse_batch=False,
                ),
            },
            [T(hs[:3] + [4096])],
            conf="inferred",
            notes="prefill FF2 linear at seq 128",
            count=cl,
        )
        w2o = BF16
    if tp > 1:
        rec(
            C,
            "ttnn.experimental.reduce_scatter_minimal_async",
            f"{CC}:187",
            ph,
            [T(hs[:3] + [4096], w2o)],
            {
                "dim": lit(3),
                "num_links": lit(4),
                "topology": lit(topo(C)),
                "memory_config": KM(DRAM),
                "intermediate_memory_config": KM(DRAM),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T(hs[:3] + [4096 // tp], w2o)],
            conf="inferred",
            md=True,
            ccl={"cluster_axis": 0, "topology": topo(C), "num_links": 4, "dim": 3, "ring_size": tp},
            notes="prefill MLP all-reduce -> reduce_scatter",
            count=cl,
        )
    rec(
        C,
        "ttnn.reshape",
        f"{ML}:426",
        ph,
        [T(hs[:3] + [res_w], w2o), {"k": "lit", "v": [1, 1, Mr, res_w]}],
        {},
        [T([1, 1, Mr, res_w], w2o)],
        count=cl,
    )
    rec(
        C,
        "ttnn.add",
        f"{D}:376",
        ph,
        [r_, T([1, 1, Mr, res_w], w2o)],
        {"memory_config": KM(DRAM), "dtype": dt(BF16)},
        [r_],
        count=cl,
        notes="MLP residual add",
    )
    # tail
    if Bp > 1:
        rec(
            C,
            "ttnn.matmul",
            f"{M}:425",
            ph,
            [T([1, 1, 32, Mr]), T([1, 1, Mr, 4096])],
            {"dtype": dt(BF16), "memory_config": KM(DRAM), "compute_kernel_config": ckc("HiFi4", False, True)},
            [T([1, 1, 32, 4096])],
            conf="inferred",
            notes="extract_last_tokens_batched_prefill selection matmul (one-hot [32 x B*S]) on final hidden",
            count=cnt1,
        )
    else:
        rec(
            C,
            "ttnn.slice",
            f"{M}:991; {M}:998",
            ph,
            [T([1, 1, Mr, res_w])],
            {
                "starts": lit("tensor-bound _tail_slice_start"),
                "ends": lit("tensor-bound _tail_slice_end"),
                "slice_dim": lit(2),
                "num_devices": lit(Mr // 32),
            },
            [T([1, 1, 32, res_w])],
            conf="inferred",
            notes="last-token tile extract (device-tensor bound slice)",
            count=cnt1,
        )
    emit_norm(C, d, ph, 32, "lm")
    rec(
        C,
        "ttnn.interleaved_to_sharded",
        f"{M}:1204",
        ph,
        [T([1, 1, 32, 4096]), KM(d["lm_in_mem"])],
        {},
        [T([1, 1, 32, 4096], m=d["lm_in_mem"])],
        count=cnt1,
    )
    emit_lm_head(C, d, ph)
    lm_out_m = L1 if len(d["lm_splits"]) > 1 else L1WS
    rec(
        C,
        "ttnn.to_memory_config",
        f"{M}:1206",
        ph,
        [T([1, 1, 32, d["vdev"]], BF8, m=lm_out_m), KM(DRAM)],
        {},
        [T([1, 1, 32, d["vdev"]], BF8)],
        count=cnt1,
    )


# ---------------------------------------------------------------- sampling
def emit_sampling(C, d, phase, topk=True, penalties=True, logprobs=True, argmax=True, live_rows=False, host=False):
    tp = C["tp"]
    vd = d["vdev"]
    lg = T([1, 1, 32, vd], BF8)
    cnt = "per sample call"
    if host:
        rec(
            C,
            "ttnn.untilize",
            f"{M}:1071",
            phase,
            [lg],
            {"use_multicore": lit(True), "memory_config": KM(DRAM)},
            [T([1, 1, 32, vd], BF16, "ROW_MAJOR")],
            conf="inferred",
            notes="no device sampler -> host sampling",
            count=cnt,
        )
        return
    if penalties:
        V2 = [32, vd]
        rec(
            C,
            "ttnn.reshape",
            f"{PN}:431",
            phase,
            [lg, {"k": "lit", "v": [-1, vd]}],
            {},
            [T(V2, BF8)],
            conf="inferred",
            count=cnt,
        )
        rec(
            C,
            "ttnn.typecast",
            f"{PN}:433",
            phase,
            [T(V2, BF8)],
            {"dtype": dt(BF16)},
            [T(V2)],
            conf="inferred",
            count=cnt,
        )
        I = T(V2, I32)
        for op, ln, a, kw, o in [
            ("ttnn.add", 41, [I, I], {}, I),
            ("ttnn.typecast", 42, [I], {"dtype": dt(BF16)}, T(V2)),
            ("ttnn.where", 44, [T(V2), T(V2), T(V2)], {}, T(V2)),
            ("ttnn.typecast", 49, [I], {"dtype": dt(BF16)}, T(V2)),
            ("ttnn.gt", 50, [T(V2), lit(0)], {}, T(V2)),
            ("ttnn.multiply", 55, [T(V2), T([32, 1])], {}, T(V2)),
            ("ttnn.typecast", 60, [T(V2)], {"dtype": dt(I32)}, I),
            ("ttnn.subtract", 63, [T(V2), T(V2)], {}, T(V2)),
        ]:
            rec(
                C,
                op,
                f"{PN}:{ln}",
                phase,
                a,
                kw,
                [o],
                conf="inferred",
                notes="TTPenalties.apply (presence/frequency/repetition) on [batch, vocab/dev]; several calls of each kind",
                count=cnt + " (penalties enabled)",
            )
        rec(
            C,
            "ttnn.reshape",
            f"{PN}:436",
            phase,
            [T(V2), {"k": "lit", "v": [1, 1, 32, vd]}],
            {},
            [T([1, 1, 32, vd])],
            conf="inferred",
            count=cnt,
        )
        # update_output_tokens
        rec(
            C,
            "ttnn.scatter_add",
            f"{PN}:392",
            phase,
            [T(V2, I32, "ROW_MAJOR"), lit(1), T([32, 1], U32, "ROW_MAJOR"), T([32, 1], I32, "ROW_MAJOR")],
            {},
            [T(V2, I32, "ROW_MAJOR")],
            conf="inferred",
            notes="TTPenalties.update_output_tokens",
            count=cnt,
        )
        rec(C, "ttnn.tilize", f"{PN}:396", phase, [T(V2, I32, "ROW_MAJOR")], {}, [I], conf="inferred", count=cnt)
        rec(
            C,
            "ttnn.slice",
            f"{PN}:403",
            phase,
            [I],
            {"slice_dim": lit(1), "num_devices": lit(tp)},
            [I],
            conf="inferred",
            count=cnt,
        )
        rec(
            C,
            "ttnn.multiply",
            f"{PN}:311; {PN}:314; {PN}:317",
            phase,
            [I, lit(0)],
            {"output_tensor": I},
            [I],
            conf="inferred",
            notes="reset_output_tokens (x3)",
            count="per reset",
        )
    if topk:
        lb = T([1, 1, 32, vd])
        rec(C, "ttnn.typecast", f"{SM}:1250", phase, [lg], {"dtype": dt(BF16)}, [lb], count=cnt)
        if tp == 1 and C["arch"] == "BH":
            K = 64
            rec(
                C,
                "ttnn.topk",
                f"{SM}:1280",
                phase,
                [lb],
                {"k": lit(64), "dim": lit(-1), "stable": lit(False)},
                [T([1, 1, 32, 64]), T([1, 1, 32, 64], I32)],
                conf="inferred",
                notes="BH full-row route (topk_large_indices composite); index dtype assumed non-uint32",
                count=cnt,
            )
            rec(
                C,
                "ttnn.typecast",
                f"{SM}:1416",
                phase,
                [T([1, 1, 32, 64], I32)],
                {"dtype": dt(U32)},
                [T([1, 1, 32, 64], U32)],
                conf="inferred",
                count=cnt,
            )
        elif tp == 1:
            K = 64
            rec(
                C,
                "ttnn.split",
                f"{SM}:1287",
                phase,
                [lb, lit(64128)],
                {"dim": lit(3)},
                [T([1, 1, 32, 64128])] * 2,
                count=cnt,
            )
            rec(
                C,
                "ttnn.topk",
                f"{SM}:1309",
                phase,
                [T([1, 1, 32, 64128])],
                {"k": lit(32), "dim": lit(-1), "sub_core_grids": lit(None), "stable": lit(False)},
                [T([1, 1, 32, 32]), T([1, 1, 32, 32], U16)],
                conf="inferred",
                notes="x2 vocab splits",
                count=cnt + " x2",
            )
            for dtp in (BF16, U16):
                rec(
                    C,
                    "ttnn.concat",
                    f"{SM}:1324; {SM}:1325",
                    phase,
                    [{"k": "lit", "v": [[1, 1, 32, 32]] * 2}],
                    {"dim": lit(3)},
                    [T([1, 1, 32, 64], dtp)],
                    conf="inferred",
                    notes=f"concat split topk ({dtp})",
                    count=cnt,
                )
        else:
            K = 32 * tp
            p2 = 1 << (vd - 1).bit_length()
            rec(
                C,
                "ttnn.pad",
                f"{SM}:1338",
                phase,
                [lb, {"k": "lit", "v": [[0, 0], [0, 0], [0, 0], [0, p2 - vd]]}],
                {"value": lit("-float_max")},
                [T([1, 1, 32, p2])],
                count=cnt,
                notes="pad_logits_to_power_of_2 (multi-device)",
            )
            rec(
                C,
                "ttnn.topk",
                f"{SM}:1355",
                phase,
                [T([1, 1, 32, p2])],
                {"k": lit(32), "dim": lit(-1), "stable": lit(False)},
                [T([1, 1, 32, 32]), T([1, 1, 32, 32], U16)],
                conf="inferred",
                count=cnt,
            )
            for dtp in (BF16, U16):
                rec(
                    C,
                    "ttnn.all_gather",
                    f"{SM}:835",
                    phase,
                    [T([1, 1, 32, 32], dtp)],
                    {"dim": lit(3), "memory_config": KM(DRAM), "num_links": lit(4), "cluster_axis": lit(None)},
                    [T([1, 1, 32, K], dtp)],
                    conf="inferred",
                    md=True,
                    ccl={"cluster_axis": None, "topology": topo(C), "num_links": 4, "dim": 3, "ring_size": tp},
                    notes="sampling top-k values/indices gather",
                    count=cnt,
                )
        if not (tp == 1 and C["arch"] == "BH"):
            rec(
                C,
                "ttnn.typecast",
                f"{SM}:1421",
                phase,
                [T([1, 1, 32, K], U16)],
                {"dtype": dt(I32)},
                [T([1, 1, 32, K], I32)],
                conf="inferred",
                count=cnt,
            )
            rec(
                C,
                "ttnn.add",
                f"{SM}:1434",
                phase,
                [T([1, 1, 32, K], I32), T([1, 1, 32, K], I32)],
                {"dtype": dt(U32), "memory_config": KM(DRAM)},
                [T([1, 1, 32, K], U32)],
                count=cnt,
                notes="global index = per-split/device offsets + local topk index",
            )
        rec(
            C,
            "ttnn.untilize",
            f"{SM}:1446",
            phase,
            [T([1, 1, 32, K], U32)],
            {"use_multicore": lit(True)},
            [T([1, 1, 32, K], U32, "ROW_MAJOR")],
            count=cnt,
        )
        v = T([1, 1, 32, K])
        for op, ln in [
            ("ttnn.max", 999),
            ("ttnn.eq", 1000),
            ("ttnn.lt", 1001),
            ("ttnn.abs", 1004),
            ("ttnn.multiply", 1006),
            ("ttnn.add", 1008),
            ("ttnn.typecast", 1024),
            ("ttnn.min", 1031),
        ]:
            # typecast here casts the gathered uint32 indices to int32 (dtype positional, as gpt_oss traces it).
            is_cast = op == "ttnn.typecast"
            rec(
                C,
                op,
                f"{SM}:{ln}",
                phase,
                [T([1, 1, 32, K], U32), {"k": "dtype", "v": "INT32"}] if is_cast else [v],
                {},
                [T([1, 1, 32, K], I32)] if is_cast else [v],
                conf="inferred",
                notes="_adjust_values_for_tiebreak elementwise chain on top-k values (args approximate)",
                count=cnt,
            )
        rec(
            C,
            "ttnn.manual_seed",
            f"{SM}:1465",
            phase,
            [T([32], U32, "ROW_MAJOR"), T([32], U32, "ROW_MAJOR")],
            {},
            [],
            conf="inferred",
            count=cnt,
        )
        rec(
            C,
            "ttnn.sampling",
            f"{SM}:1470",
            phase,
            [
                v,
                T([1, 1, 32, K], U32, "ROW_MAJOR"),
                T([32], U32, "ROW_MAJOR"),
                T([32], BF16, "ROW_MAJOR"),
                T([32], BF16, "ROW_MAJOR"),
            ],
            {"output_tensor": T([1, 1, 1, 32], U32, "ROW_MAJOR")},
            [T([1, 1, 1, 32], U32, "ROW_MAJOR")],
            conf="inferred",
            notes="args: values, indices, k, p, temp",
            count=cnt,
        )
    if argmax:
        x = lg
        if tp > 1:
            rec(
                C,
                "ttnn.experimental.all_gather_async",
                f"{SM}:1198",
                phase,
                [lg],
                {
                    "dim": lit(3),
                    "num_links": lit(4),
                    "topology": lit(topo(C)),
                    "chunks_per_sync": lit(10),
                    "num_workers_per_link": lit(1),
                    "num_buffers_per_channel": lit(2),
                },
                [T([1, 1, 32, V], BF8)],
                conf="inferred",
                md=True,
                ccl={"cluster_axis": None, "topology": topo(C), "num_links": 4, "dim": 3, "ring_size": tp},
                notes="sampling_force_argmax gather (galaxy-cluster 4 links/10 chunks/1 worker)",
                count=cnt,
            )
            x = T([1, 1, 32, V], BF8)
        rec(
            C,
            "ttnn.untilize",
            f"{SM}:1098",
            phase,
            [x],
            {"use_multicore": lit(True)},
            [T([1, 1, 32, V], BF16, "ROW_MAJOR")],
            conf="inferred",
            notes="force-argmax (greedy) path; single chunk (<=131072 wide); output dtype assumed bf16",
            count=cnt,
        )
        xr = T([1, 1, 32, V], BF16, "ROW_MAJOR")
        if live_rows:
            rec(
                C,
                "ttnn.slice",
                f"{SM}:1057",
                phase,
                [xr, lit([0, 0, 0, 0]), lit([1, 1, 1, V])],
                {},
                [T([1, 1, 1, V], BF16, "ROW_MAJOR")],
                conf="inferred",
                notes="_argmax_live_rows (traced batch-1 decode)",
                count="per decode step",
            )
            rec(
                C,
                "ttnn.argmax",
                f"{SM}:1058",
                phase,
                [T([1, 1, 1, V], BF16, "ROW_MAJOR")],
                {"dim": lit(-1), "keepdim": lit(False)},
                [T([1, 1, 1], U32, "ROW_MAJOR")],
                conf="inferred",
                count="per decode step",
            )
            rec(
                C,
                "ttnn.reshape",
                f"{SM}:1060",
                phase,
                [T([1, 1, 1], U32, "ROW_MAJOR"), lit([1, 1, 1, 1])],
                {},
                [T([1, 1, 1, 1], U32, "ROW_MAJOR")],
                conf="inferred",
                count="per decode step",
            )
            rec(
                C,
                "ttnn.pad",
                f"{SM}:1061",
                phase,
                [T([1, 1, 1, 1], U32, "ROW_MAJOR"), lit([[0, 0], [0, 0], [0, 0], [0, 31]])],
                {"value": lit(0)},
                [T([1, 1, 1, 32], U32, "ROW_MAJOR")],
                conf="inferred",
                count="per decode step",
            )
            rec(
                C,
                "ttnn.copy",
                f"{SM}:1063",
                phase,
                [T([1, 1, 1, 32], U32, "ROW_MAJOR"), T([1, 1, 1, 32], U32, "ROW_MAJOR")],
                {},
                [],
                conf="inferred",
                notes="copy into traced token feedback buffer",
                count="per decode step",
            )
        else:
            kw = {"dim": lit(-1), "keepdim": lit(False)}
            if C["traced"] and phase == "decode":
                kw["output_tensor"] = T([1, 1, 1, 32], U32, "ROW_MAJOR")
            rec(
                C,
                "ttnn.argmax",
                f"{SM}:1225",
                phase,
                [xr],
                kw,
                [T([1, 1, 32], U32, "ROW_MAJOR")],
                conf="inferred",
                notes="greedy (temp 0 -> force argmax)",
                count=cnt,
            )
    if logprobs and tp in (1, 8):
        lb = T([1, 1, 32, vd])
        s1 = T([1, 1, 32, 1])
        for op, ln, a, kw, o in [
            ("ttnn.max", 374, [lb], {"dim": lit(-1), "keepdim": lit(True)}, s1),
            ("ttnn.subtract", 401, [lb, s1], {}, lb),
            ("ttnn.exp", 402, [lb], {}, lb),
            ("ttnn.sum", 405, [lb], {"dim": lit(-1), "keepdim": lit(True)}, s1),
            ("ttnn.typecast", 448, [T([1, 1, 1, 32], U32)], {"dtype": dt(F32)}, T([1, 1, 1, 32], F32)),
            (
                "ttnn.remainder",
                451,
                [T([1, 1, 1, 32], F32), lit(vd)],
                {"memory_config": KM(DRAM)},
                T([1, 1, 1, 32], F32),
            ),
            ("ttnn.typecast", 459, [T([1, 1, 1, 32], F32)], {"dtype": dt(U32)}, T([1, 1, 1, 32], U32)),
            ("ttnn.gather", 467, [lb, lit(3), T([1, 1, 32, 1], U32)], {}, s1),
            ("ttnn.log", 522, [s1], {}, s1),
            ("ttnn.subtract", 524, [s1, s1], {}, s1),
        ]:
            rec(
                C,
                op,
                f"{LP}:{ln}",
                phase,
                a,
                kw,
                [o],
                conf="inferred",
                notes="calculate_log_probs (enable_log_probs warmup/precompile configs)",
                count=cnt,
            )
        for ln, src_shape, dst in [(391, [1, 1, 32, 1], [1, 1, 1, 32]), (397, [1, 1, 1, 32], [1, 1, 32, 1])]:
            rec(
                C,
                "ttnn.to_layout",
                f"{LP}:{ln - 5}; {LP}:{ln + 1}",
                phase,
                [T(src_shape), lay("ROW_MAJOR")],
                {},
                [T(src_shape, layout="ROW_MAJOR")],
                conf="inferred",
                notes="global max/sum transpose via RM reshape",
                count=cnt,
            )
            rec(
                C,
                "ttnn.reshape",
                f"{LP}:{ln}",
                phase,
                [T(src_shape, layout="ROW_MAJOR"), lit(dst)],
                {},
                [T(dst, layout="ROW_MAJOR")],
                conf="inferred",
                count=cnt,
            )
        if tp > 1:
            rec(
                C,
                "ttnn.all_gather",
                f"{LP}:298",
                phase,
                [s1],
                {"dim": lit(1)},
                [T([1, tp, 32, 1])],
                conf="inferred",
                md=True,
                ccl={"cluster_axis": None, "topology": topo(C), "num_links": 4, "dim": 1, "ring_size": tp},
                notes="log-prob global max/sum gather across devices",
                count=cnt,
            )


# ---------------------------------------------------------------- driver
for C in CONFIGS:
    d = dims(C)
    emit_setup(C)
    # prefill: warmup buckets + real prompt (128 assumed)
    for S in C["warm"]:
        emit_prefill(C, d, S, 1, f"seq {S}")
    if C["batched"]:
        for S, bs in ((128, [2, 4, 8, 16, 32]), (1024, [2, 4])):
            for b in bs:
                emit_prefill(C, d, S, b, f"batched {b}x{S}")
    # prefill sampling: warmup sweeps 4 non-greedy configs + greedy; real = greedy
    if C["prefetch"]:
        emit_sampling(C, d, "prefill", host=True)
    else:
        emit_sampling(C, d, "prefill")
    emit_decode(C, d)
    if C["prefetch"]:
        pass
    elif C["traced"]:
        emit_sampling(C, d, "decode", live_rows=(C["B"] == 1 and C["tp"] == 1))
    else:
        emit_sampling(C, d, "decode", topk=False, penalties=False, logprobs=False)
    if C["kv_reset"]:
        cache = T([1024, d["nkv"], 32, 128], BF8)
        rec(
            C,
            "ttnn.multiply",
            f"{DEMOF}:1209; {DEMOF}:1210",
            "setup",
            [cache, lit(0)],
            {"output_tensor": cache},
            [cache],
            notes="KV-cache reset between repeat_batches (ttnn.mul x0, K and V per layer); only eval-32 with repeat_batches 3",
            count=f"x2 per layer x {NL} x (repeat_batches-1)",
        )
        # restrict reached_from to non-prefetcher invocation
        RECS[-1]["reached_from"] = [C["rf"][0]]


# ---------------------------------------------------------------- merge
def key(r):
    return json.dumps(
        [r["op"], r["phase"], r["mesh"]["shape"], r["multi_device"], r["args"], r["kwargs"], r["outs"], r.get("ccl")],
        sort_keys=True,
    )


merged = {}
order = []
rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
for r in RECS:
    k = key(r)
    if k not in merged:
        merged[k] = r
        order.append(k)
        continue
    m = merged[k]
    for f in ("reached_from", "models"):
        for v in r[f]:
            if v not in m[f]:
                m[f].append(v)
    for s in r["mesh"]["skus"]:
        if s not in m["mesh"]["skus"]:
            m["mesh"]["skus"].append(s)
    srcs = m["source"].split("; ")
    for s in r["source"].split("; "):
        if s not in srcs:
            srcs.append(s)
    m["source"] = "; ".join(srcs)
    if rank[r["confidence"]] > rank[m["confidence"]]:
        m["confidence"] = r["confidence"]
    if r["notes"] and r["notes"] not in m["notes"]:
        m["notes"] = (m["notes"] + " | " + r["notes"]) if m["notes"] else r["notes"]
    if r.get("count_hint") and r["count_hint"] != m.get("count_hint"):
        ch = m.get("count_hint", "")
        if r["count_hint"] not in ch:
            m["count_hint"] = (ch + " | " + r["count_hint"]) if ch else r["count_hint"]
records = [merged[k] for k in order]
for r in records:
    if r.get("count_hint") and len(r["count_hint"]) > 300:
        r["count_hint"] = r["count_hint"][:297] + "..."

skipped = [
    {
        "op": "(all ops) performance-ci-b1-DP-8",
        "source": f"{DEMOF}:868",
        "reason": "CI gate on 32-device galaxy allows Llama-3.1-8B only at DP in [4,16,32]; DP-8 id skipped",
    },
    {
        "op": "ttnn.fill_cache / chunked_scaled_dot_product_attention / i2s KV path / _slice_prefill_rot_mats",
        "source": f"{A}:1363; {A}:1385; {A}:1303; {M}:482",
        "reason": "page_table always present (paged attention on) and prompts fit one chunk (chunk_start 0); chunked/unpaged paths not reached",
    },
    {
        "op": "TG (is_galaxy) attention/MLP/norm paths (ttnn.matmul slice_mat, user_selection_matrix, rms_norm_pre/post_all_gather, fast_reduce_nc)",
        "source": f"{A}:924; {A}:1129; {CC}:236; {RN}:281",
        "reason": "galaxy DP runs use 1x8 / 1x2 / 1x1 submeshes; is_galaxy==(num_devices==32) is False on every submesh",
    },
    {
        "op": "ttnn.experimental.rotary_embedding_llama (decode, non-fused) on non-prefetcher runs",
        "source": f"{A}:784",
        "reason": "use_qk_fused selected when not hf-rope and no prefetcher",
    },
    {
        "op": "BH --use_prefetcher on WH n150",
        "source": f"{DEMOF}:952",
        "reason": "prefetcher gated on is_blackhole; WH prefetcher invocation is recorded as eval-32 (no KV reset since repeat_batches 1)",
    },
    {"op": "ttnn.generic_op", "source": "n/a", "reason": "no generic_op reached on these paths"},
    {
        "op": "prefetcher internals (dram_prefetcher op, global CB creation, sub-device setup)",
        "source": "models/ttt_compat/tt/prefetcher.py",
        "reason": "global-CB/semaphore/sub-device creation excluded by brief; prefetcher ring matmul configs recorded as unresolved",
    },
]

notes = (
    "[B_ttt_e2e.json] Llama-3.1-8B-Instruct via models/ttt_compat/demo/simple_text_demo.py. Covered: wh_n150 + bh_p150 x "
    "{ci-token-matching (b1, untraced, instruct False, 500 tok), ci-eval-32 --skip_perf_report (b32, traced, repeat 3 -> KV reset mul), "
    "ci-eval-32 --use_prefetcher --repeat_batches 1 (BH: prefetcher+host sampling; WH: prefetcher ignored), "
    "ci-token-matching --use_hf_rope (rotary_embedding_hf)}; wh_galaxy_perf ci-b1-DP -> DP-4 (1x8 'T3K' submesh, Ring, fused AG+WO, "
    "max_seq 4096), DP-16 (1x2 'N300', Linear), DP-32 (1x1 'N150'); DP-8 skipped by CI gate. mesh.shape = per-submesh shape "
    "(DP replicas run the identical program). Shapes are per-device. Decode activations padded to 32 users. "
    "Precision = performance_decoder_config: WQKV/WO/FF2/KV bf8; FF1/FF3 BFP4 LoFi (layers 0-30), BFP8 HiFi2-fp16 (layer 31); "
    "prefetcher uses decoder-0 dtype for all layers. ASSUMPTIONS: prompt lengths all pad to 128 (prefill_128 / eval prompts); "
    "warmup sweeps every warmup seq len (128,1024; DP-4 also 2048,4096) and on WH eval-32 batched prefill (b<=32 @128, b<=4 @1024; "
    "real eval-32 prefill = batched 32x128); BH disables batched prefill for Llama-3.1-8B. BH compute grid assumed 11x10, dram_grid_x 8 "
    "(WH 12). Sampling: warmup/precompile reach top-k, penalties, log-probs and force-argmax; real decode is force-argmax (temp 0). "
    "Prefetcher ring matmul configs/shard grids unresolved. CCL num_links for galaxy assumed 4 (galaxy-cluster 8B configs)."
)

out = {"cluster": "ttt_compat_common", "records": records, "skipped": skipped, "notes": notes}
json.dump(out, open(OUT, "w"), indent=1)
import collections

print(len(records), collections.Counter(r["confidence"] for r in records))
print(sorted(set(r["op"] for r in records)))
