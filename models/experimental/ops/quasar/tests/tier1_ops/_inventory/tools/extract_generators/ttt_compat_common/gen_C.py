#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate C_tttv2.json: static op inventory for tt-transformers module tests (TTTv2)."""
import json, math
from collections import OrderedDict

OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/C_tttv2.json"
P = "tt-transformers:"
SRC = P + "src/tt_transformers/modules/"
TST = P + "tests/modules/"
MODEL = ["tt-transformers-common"]
CONF_RANK = {"resolved": 0, "inferred": 1, "unresolved": 2}


# ---------------------------------------------------------------- encoders
def mem(layout="INTERLEAVED", buffer="DRAM", shard=None):
    return {"layout": layout, "buffer": buffer, "shard": shard}


def sh(grid, shape, orient="ROW_MAJOR"):
    return {"grid": [list(grid)], "shape": list(shape), "orientation": orient}


DRAM = mem()
L1 = mem(buffer="L1")
BF16, BF8, BF4 = "BFLOAT16", "BFLOAT8_B", "BFLOAT4_B"
U32, I32, U16, F32 = "UINT32", "INT32", "UINT16", "FLOAT32"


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


def M(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def expr(v):
    return {"k": "expr", "v": v}


def acts(*a):
    return {"k": "acts", "v": list(a)}


def slices(*s):
    return {"k": "slices", "v": list(s)}


def ck(fid="HiFi2", approx=False, fp32=False, packer=True):
    return cfg(
        "WormholeComputeKernelConfig",
        math_fidelity=fid,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=packer,
    )


CK = ck()


def grid_of(rows, cols):
    return [0, 0, cols - 1, rows - 1]


def dram_ws(k, n):
    """DRAM width-sharded weight on WH 12 DRAM banks."""
    return mem("WIDTH_SHARDED", "DRAM", sh([0, 0, 11, 0], [k, math.ceil(n / (32 * 12)) * 32]))


# ---------------------------------------------------------------- config math (mirrors src)
def largest_div(n, mx=8):
    for i in range(mx, 0, -1):
        if n % i == 0:
            return i
    return 1


def find_grid(n_tiles, max_rows=8, max_cols=8):
    max_cores = max_rows * max_cols
    target = max_cores // 2
    pc = sorted([k for k in range(1, max_cores + 1) if n_tiles % k == 0], key=lambda x: abs(x - target))
    for cores in pc:
        for rows in range(1, max_rows + 1):
            if cores % rows == 0 and cores // rows <= max_cols:
                return rows, cores // rows
    raise AssertionError


def find_grid_k_n(kt, nt):
    pc = sorted([c for c in range(1, 65) if kt % c == 0 and nt % c == 0], reverse=True)
    for cores in pc:
        for rows in range(1, 9):
            if cores % rows == 0 and cores // rows <= 8:
                return rows, cores // rows
    raise AssertionError


def find_prefill_grid(row_tiles, col_tiles):
    cols = next(i for i in range(8, 0, -1) if col_tiles % i == 0)
    rows = next(i for i in range(8, 0, -1) if row_tiles % i == 0)
    return rows, cols


def out_subblock_w(pcn, h=1):
    w = 4
    while w > 1:
        if w * h <= 4 and pcn % w == 0:
            break
        w -= 1
    return w


def num_to_corerange(n):
    """num_cores_to_corerangeset(n, 8x8, row_wise=True) — contiguous rows."""
    if n <= 8:
        return [0, 0, n - 1, 0]
    assert n % 8 == 0
    return [0, 0, 7, n // 8 - 1]


def dram_sharded_pc(m, k, n, cores):
    return cfg(
        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
        in0_block_w=largest_div(k // (32 * cores)),
        per_core_M=math.ceil(m / 32),
        per_core_N=math.ceil(n / (32 * cores)),
        fused_activation=None,
    )


def mmrmc(grid, in0, pcm, pcn, fuse_batch, osw=None, osh=1):
    return cfg(
        "MatmulMultiCoreReuseMultiCastProgramConfig",
        compute_with_storage_grid_size=list(grid),
        in0_block_w=in0,
        out_subblock_h=osh,
        out_subblock_w=osw if osw is not None else out_subblock_w(pcn),
        per_core_M=pcm,
        per_core_N=pcn,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=fuse_batch,
    )


# ---------------------------------------------------------------- record store
RECS = OrderedDict()


def sku_of(mesh):
    return "wh_galaxy_perf" if tuple(mesh) in ((4, 8), (8, 4)) else "wh_llmbox"


def add(op, src, reached, phase, mesh, args, kwargs=None, outs=None, conf="resolved", notes="", ccl=None, count=None):
    kwargs = kwargs or {}
    outs = outs or []
    key = json.dumps([op, args, kwargs, outs, list(mesh)], sort_keys=True)
    srcs = src if isinstance(src, list) else [src]
    reached = reached if isinstance(reached, list) else [reached]
    if key in RECS:
        r = RECS[key]
        for s in srcs:
            if s not in r["_src"]:
                r["_src"].append(s)
        for x in reached:
            if x not in r["reached_from"]:
                r["reached_from"].append(x)
        if CONF_RANK[conf] > CONF_RANK[r["confidence"]]:
            r["confidence"] = conf
        if notes and notes not in r["_notes"]:
            r["_notes"].append(notes)
        if count and count not in r["_count"]:
            r["_count"].append(count)
        return
    r = OrderedDict()
    r["op"] = op
    r["_src"] = list(srcs)
    r["reached_from"] = list(reached)
    r["models"] = MODEL
    r["phase"] = phase
    r["mesh"] = {"shape": list(mesh), "skus": [sku_of(mesh)]}
    r["multi_device"] = ccl is not None
    r["args"] = args
    r["kwargs"] = kwargs
    r["outs"] = outs
    r["_count"] = [count] if count else []
    r["confidence"] = conf
    r["_notes"] = [notes] if notes else []
    if ccl is not None:
        r["ccl"] = ccl
    RECS[key] = r


def cclb(axis, topo, links, dim, ring):
    return {"cluster_axis": axis, "topology": topo, "num_links": links, "dim": dim, "ring_size": ring}


def topo_1d(n):
    return "Ring" if n == 8 else "Linear"


# =============================================================== MLP 1D
MLPF = SRC + "mlp/mlp_1d.py"
MLPT = "tests/modules/mlp/test_mlp_1d.py"


def mlp1d(
    case_id,
    test,
    mesh,
    dim,
    hidden,
    mode,
    S,
    act,
    w1d,
    w2d,
    w3d,
    cutoff=1024,
    conf="resolved",
    note="",
    wh_common=False,
    count=None,
):
    n = mesh[1]
    rf = f"{P}{MLPT}::{test}[{case_id}]"
    Hn = hidden // n
    w1m = dram_ws(dim, Hn)
    w2m = dram_ws(Hn, dim)
    w1 = T([dim, Hn], w1d, m=w1m)
    w3 = T([dim, Hn], w3d, m=w1m)
    w2 = T([Hn, dim], w2d, m=w2m)
    if mode == "decode":
        r, c = find_grid_k_n(dim // 32, Hn // 32)
        cores = r * c
        xin_m = mem("WIDTH_SHARDED", "L1", sh(grid_of(r, c), [32, dim // cores]))
        x = T([1, 1, 32, dim], act, m=xin_m)
        pc13 = dram_sharded_pc(32, dim, Hn, cores)
        pcn = math.ceil(Hn / (32 * cores))
        o13m = mem("WIDTH_SHARDED", "L1", sh(grid_of(r, c), [32, pcn * 32]))
        kw = {
            "dtype": dt(BF16),
            "core_grid": lit(None),
            "compute_kernel_config": CK,
            "program_config": pc13,
            "memory_config": M(mem("WIDTH_SHARDED", "L1")),
        }
        for w, ln in ((w1, 240), (w3, 254)):
            add(
                "ttnn.linear",
                f"{MLPF}:{ln}",
                rf,
                "decode",
                mesh,
                [x, w],
                kw,
                [T([1, 1, 32, Hn], BF16, m=o13m)],
                conf,
                note,
                count=count,
            )
        o13 = T([1, 1, 32, Hn], BF16, m=o13m)
        add(
            "ttnn.multiply",
            f"{MLPF}:269",
            rf,
            "decode",
            mesh,
            [o13, o13],
            {"input_tensor_a_activations": acts("SILU"), "dtype": dt(BF8), "memory_config": M(o13m)},
            [T([1, 1, 32, Hn], BF8, m=o13m)],
            conf,
            note + " | ttnn.mul(w1,w3) with SiLU on a",
            count=count,
        )
        r2, c2 = find_grid_k_n(Hn // 32, dim // 32)
        cores2 = r2 * c2
        m2in = mem("WIDTH_SHARDED", "L1", sh(grid_of(r2, c2), [32, Hn // cores2]))
        add(
            "ttnn.to_memory_config",
            f"{MLPF}:278",
            rf,
            "decode",
            mesh,
            [T([1, 1, 32, Hn], BF8, m=o13m), M(m2in)],
            {},
            [T([1, 1, 32, Hn], BF8, m=m2in)],
            conf,
            note,
            count=count,
        )
        pcn2 = math.ceil(dim / (32 * cores2))
        o2m = mem("WIDTH_SHARDED", "L1", sh(grid_of(r2, c2), [32, pcn2 * 32]))
        add(
            "ttnn.linear",
            f"{MLPF}:286",
            rf,
            "decode",
            mesh,
            [T([1, 1, 32, Hn], BF8, m=m2in), w2],
            {
                "compute_kernel_config": CK,
                "dtype": dt(BF16),
                "program_config": dram_sharded_pc(32, Hn, dim, cores2),
                "memory_config": M(mem("WIDTH_SHARDED", "L1")),
                "core_grid": lit(None),
            },
            [T([1, 1, 32, dim], BF16, m=o2m)],
            conf,
            note,
            count=count,
        )
        cur = T([1, 1, 32, dim], BF16, m=o2m)
        if n > 1:
            rsm = mem("WIDTH_SHARDED", "L1", sh(grid_of(r2, c2), [32, pcn2 * 32 // n]))
            add(
                "ttnn.experimental.reduce_scatter_minimal_async",
                f"{MLPF}:426",
                rf,
                "decode",
                mesh,
                [cur],
                {
                    "persistent_output_buffers": lit(None),
                    "dim": lit(3),
                    "num_links": lit(1),
                    "memory_config": M(o2m),
                    "intermediate_memory_config": M(L1),
                    "topology": lit(topo_1d(n)),
                    "chunks_per_sync": lit(1),
                    "num_workers_per_link": lit(1),
                    "num_buffers_per_channel": lit(2),
                },
                [T([1, 1, 32, dim // n], BF16, m=rsm)],
                "inferred" if conf == "resolved" else conf,
                note + " | memory_config=w2_out.memory_config() (input WS spec); output shard spec inferred",
                ccl=cclb(1, topo_1d(n), 1, 3, n),
                count=count,
            )
            cur = T([1, 1, 32, dim // n], BF16, m=rsm)
        add(
            "ttnn.reshape",
            f"{MLPF}:302",
            rf,
            "decode",
            mesh,
            [cur, lit([1, 1, 32, dim // n])],
            {},
            [cur],
            conf,
            note,
            count=count,
        )
        rr, rc = find_grid((dim // n) // 32)
        resm = mem("WIDTH_SHARDED", "L1", sh(grid_of(rr, rc), [32, dim // n // (rr * rc)]))
        add(
            "ttnn.to_memory_config",
            f"{MLPF}:305",
            rf,
            "decode",
            mesh,
            [cur, M(resm)],
            {},
            [T([1, 1, 32, dim // n], BF16, m=resm)],
            conf,
            note + " | decode_residual_memcfg",
            count=count,
        )
        return
    # prefill
    x = T([1, 1, S, dim], act)
    rows = S
    if S >= cutoff:
        xs = [1, S // cutoff, cutoff, dim]
        add(
            "ttnn.reshape",
            f"{MLPF}:327",
            rf,
            "prefill",
            mesh,
            [x, lit([1, S // cutoff, cutoff, -1])],
            {},
            [T(xs, act)],
            conf,
            note,
            count=count,
        )
        x = T(xs, act)
        rows = cutoff
    lead = x["shape"][:3]
    if wh_common:
        g13 = (8, 5)
    else:
        g13 = find_prefill_grid(8, dim // 32)
    pcm = math.ceil(min(S, cutoff) / (32 * g13[1]))
    pcn = math.ceil(Hn / (32 * g13[0]))
    pc13 = mmrmc(g13, largest_div(dim // (32 * g13[1])), pcm, pcn, False)
    kw = {
        "dtype": dt(BF16),
        "core_grid": lit(None),
        "compute_kernel_config": CK,
        "program_config": pc13,
        "memory_config": M(DRAM),
    }
    for w, ln in ((w1, 334), (w3, 343)):
        add(
            "ttnn.linear",
            f"{MLPF}:{ln}",
            rf,
            "prefill",
            mesh,
            [x, w],
            kw,
            [T(lead + [Hn], BF16)],
            conf,
            note,
            count=count,
        )
    o13 = T(lead + [Hn], BF16)
    add(
        "ttnn.multiply",
        f"{MLPF}:357",
        rf,
        "prefill",
        mesh,
        [o13, o13],
        {"input_tensor_a_activations": acts("SILU"), "dtype": dt(BF8), "memory_config": M(DRAM)},
        [T(lead + [Hn], BF8)],
        conf,
        note + " | ttnn.mul(w1,w3) with SiLU on a",
        count=count,
    )
    w2in = T(lead + [Hn], BF8)
    if wh_common and S > 128:
        add(
            "ttnn.experimental.minimal_matmul",
            f"{MLPF}:377",
            rf,
            "prefill",
            mesh,
            [w2in, w2],
            {
                "compute_kernel_config": CK,
                "config": cfg(
                    "MinimalMatmulConfig",
                    M_block_size=8,
                    K_block_size=8,
                    N_block_size=8,
                    compute_with_storage_grid_size=[8, 5],
                ),
            },
            [T(lead + [dim], BF16)],
            "inferred",
            note + " | prefill_w2_minimal_matmul=True (WH common config); subblock fields not set by caller",
            count=count,
        )
    else:
        g2 = (8, 5) if wh_common else find_prefill_grid(8, hidden // 32)
        pcm2 = math.ceil(min(S, cutoff) / (32 * g2[1]))
        pc2 = mmrmc(g2, largest_div(hidden // (32 * g2[1])), pcm2, math.ceil(dim / (32 * g2[0])), False)
        add(
            "ttnn.linear",
            f"{MLPF}:384",
            rf,
            "prefill",
            mesh,
            [w2in, w2],
            {
                "compute_kernel_config": CK,
                "dtype": dt(BF16),
                "program_config": pc2,
                "memory_config": M(DRAM),
                "core_grid": lit(None),
            },
            [T(lead + [dim], BF16)],
            conf,
            note + " | w2 prefill pc uses global padded hidden for k (TTTv1 parity)",
            count=count,
        )
    cur = T(lead + [dim], BF16)
    if lead != [1, 1, S]:
        add(
            "ttnn.reshape",
            f"{MLPF}:451",
            rf,
            "prefill",
            mesh,
            [cur, lit([1, 1, S, dim])],
            {},
            [T([1, 1, S, dim], BF16)],
            conf,
            note,
            count=count,
        )
        cur = T([1, 1, S, dim], BF16)
    if n > 1:
        add(
            "ttnn.experimental.reduce_scatter_minimal_async",
            f"{MLPF}:460",
            rf,
            "prefill",
            mesh,
            [cur],
            {
                "persistent_output_buffers": lit(None),
                "dim": lit(3),
                "num_links": lit(1),
                "memory_config": M(DRAM),
                "intermediate_memory_config": M(DRAM),
                "topology": lit(topo_1d(n)),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T([1, 1, S, dim // n], BF16)],
            conf,
            note,
            ccl=cclb(1, topo_1d(n), 1, 3, n),
            count=count,
        )
        cur = T([1, 1, S, dim // n], BF16)
    add(
        "ttnn.reshape",
        f"{MLPF}:400",
        rf,
        "prefill",
        mesh,
        [cur, lit([1, 1, S, dim // n])],
        {},
        [cur],
        conf,
        note,
        count=count,
    )


MIX = (BF16, BF4, BF8, BF4)
UNI = (BF8, BF8, BF8, BF8)
DIMS = {
    "1B": (2048, 8192),
    "8B": (4096, 14336),
    "11B": (4096, 14336),
    "90B": (8192, 28672),
    "70B": (8192, 28672),
    "phi-4": (5120, 17920),
    "Qwen3-32B": (5120, 25600),
    "Qwen2.5-7B": (3584, 18944),
    "DeepSeek-R1-14B": (5120, 13824),
}
mlp_cases = [
    ("1x1-prefill-128-mixed-1B", (1, 1), "1B", "prefill", 128, MIX, 1024),
    ("1x1-decode-32-uniform-1B", (1, 1), "1B", "decode", 32, UNI, 1024),
    ("1x2-prefill-128-uniform-11B", (1, 2), "11B", "prefill", 128, UNI, 1024),
    ("1x2-decode-32-uniform-11B", (1, 2), "11B", "decode", 32, UNI, 1024),
    ("1x8-prefill-128-mixed-90B", (1, 8), "90B", "prefill", 128, MIX, 1024),
    ("1x8-decode-32-mixed-90B", (1, 8), "90B", "decode", 32, MIX, 1024),
    ("1x2-prefill-128-uniform-phi-4", (1, 2), "phi-4", "prefill", 128, UNI, 1024),
    ("1x8-prefill-128-mixed-Qwen3-32B", (1, 8), "Qwen3-32B", "prefill", 128, MIX, 1024),
    ("1x2-prefill-128-uniform-Qwen2.5-7B", (1, 2), "Qwen2.5-7B", "prefill", 128, UNI, 512),
    ("1x2-prefill-128-mixed-DeepSeek-R1-14B", (1, 2), "DeepSeek-R1-14B", "prefill", 128, MIX, 1024),
    ("1x1-prefill-128-mixed-8B", (1, 1), "8B", "prefill", 128, MIX, 512),
    ("1x1-decode-32-uniform-8B", (1, 1), "8B", "decode", 32, UNI, 512),
    ("1x8-prefill-128-mixed-8B", (1, 8), "8B", "prefill", 128, MIX, 1024),
    ("1x8-prefill-1024-mixed-8B", (1, 8), "8B", "prefill", 1024, MIX, 1024),
    ("1x8-decode-32-mixed-8B", (1, 8), "8B", "decode", 32, MIX, 1024),
    ("1x8-prefill-1024-mixed-70B", (1, 8), "70B", "prefill", 1024, MIX, 1024),
]
for cid, mesh, mdl, mode, S, dts, cut in mlp_cases:
    d, h = DIMS[mdl]
    conf = "resolved" if mdl in ("8B", "1B", "11B") else "inferred"
    mlp1d(
        cid,
        "test_mlp_1d_vs_reference",
        mesh,
        d,
        h,
        mode,
        S,
        *dts,
        cutoff=cut,
        conf=conf,
        note=f"model dims {mdl}: dim={d} hidden={h} (HF config dims from memory)" if conf == "inferred" else "",
    )
# WH common config (1x1, dim 1280 hidden 6400, weights bf8), run x4
for mode, S in (("prefill", 512), ("decode", 32)):
    mlp1d(
        f"1x1-{mode}",
        "test_mlp_1d_wormhole_common_config",
        (1, 1),
        1280,
        6400,
        mode,
        S,
        BF16,
        BF8,
        BF8,
        BF8,
        cutoff=1024,
        conf="inferred",
        wh_common=True,
        note="WH common config: synthetic dim1280/hidden6400, grids (8,5); activation dtype assumed bf16",
        count="x4 (repeated forward for program-cache check)",
    )
mlp1d(
    "1x8-8B-prefill-override",
    "test_mlp_1d_config_prefill_override",
    (1, 8),
    4096,
    14336,
    "prefill",
    128,
    BF8,
    BF4,
    BF8,
    BF4,
    note="custom w2 prefill pc identical to default",
)

# =============================================================== RMSNorm 1D
RNF = SRC + "rmsnorm/rmsnorm_1d.py"
RNT = "tests/modules/rmsnorm/test_rmsnorm_1d.py"
CK_NORM = ck("HiFi2", False, True, True)


def rms1d(cid, test, mesh, dim, eps, mode, shape=None, interleaved=False, conf="resolved", note=""):
    n = mesh[1]
    rf = f"{P}{RNT}::{test}[{cid}]"
    if mode == "decode" and not interleaved:
        r, c = find_grid(dim // 32)
        cores = r * c
        dm = mem("WIDTH_SHARDED", "L1", sh(grid_of(r, c), [32, dim // cores]))
        x = T([1, 1, 32, dim])
        add(
            "ttnn.to_memory_config",
            f"{RNF}:206",
            rf,
            "decode",
            mesh,
            [x],
            {"memory_config": M(dm)},
            [T([1, 1, 32, dim], m=dm)],
            conf,
            note,
        )
        bw = dim // cores // 32
        sw = next(s for s in (4, 3, 2, 1) if bw % s == 0)
        add(
            "ttnn.rms_norm",
            f"{RNF}:208",
            rf,
            "decode",
            mesh,
            [T([1, 1, 32, dim], m=dm)],
            {
                "epsilon": lit(eps),
                "weight": T([1, 1, dim // 32, 32], BF16, "ROW_MAJOR"),
                "program_config": cfg(
                    "LayerNormShardedMultiCoreProgramConfig",
                    compute_with_storage_grid_size=[c, r],
                    subblock_w=sw,
                    block_h=1,
                    block_w=bw,
                    inplace=False,
                ),
                "memory_config": M(dm),
                "compute_kernel_config": CK_NORM,
            },
            [T([1, 1, 32, dim], m=dm)],
            conf,
            note,
        )
        return
    distributed = mode == "prefill" and n > 1 and n != 4
    if not distributed:
        add(
            "ttnn.rms_norm",
            f"{RNF}:240",
            rf,
            mode,
            mesh,
            [T(shape)],
            {
                "epsilon": lit(eps),
                "weight": T([1, 1, dim // 32, 32], BF16, "ROW_MAJOR"),
                "program_config": lit(None),
                "memory_config": lit(None),
                "compute_kernel_config": CK_NORM,
            },
            [T(shape)],
            conf,
            note,
        )
        return
    dl = dim // n
    x = T([1, 1, 128, dl])
    add(
        "ttnn.rms_norm_pre_all_gather",
        f"{RNF}:288",
        rf,
        "prefill",
        mesh,
        [x],
        {"compute_kernel_config": CK_NORM, "dtype": dt(BF16)},
        [T([1, 1, 128, 32])],
        conf,
        note,
    )
    add(
        "ttnn.experimental.all_gather_async",
        f"{RNF}:291",
        rf,
        "prefill",
        mesh,
        [T([1, 1, 128, 32])],
        {
            "persistent_output_buffer": lit(None),
            "dim": lit(3),
            "num_links": lit(1),
            "topology": lit(topo_1d(n)),
            "memory_config": M(DRAM),
            "chunks_per_sync": lit(10),
            "num_workers_per_link": lit(2),
            "num_buffers_per_channel": lit(2),
        },
        [T([1, 1, 128, 32 * n])],
        conf,
        note,
        ccl=cclb(1, topo_1d(n), 1, 3, n),
    )
    add(
        "ttnn.rms_norm_post_all_gather",
        f"{RNF}:306",
        rf,
        "prefill",
        mesh,
        [x, T([1, 1, 128, 32 * n])],
        {"epsilon": lit(eps), "weight": T([1, 1, dl // 32, 32], BF16, "ROW_MAJOR"), "compute_kernel_config": CK_NORM},
        [x],
        conf,
        (note + " | " if note else "") + "prefill_distributed auto-selected (dim/32 >= num_devices) on multi-device",
    )


RV = "test_rmsnorm_1d_vs_reference"
for cid, mesh, mode, dim, eps, shp, conf in [
    ("1x1-prefill-128-1B", (1, 1), "prefill", 2048, 1e-5, [1, 1, 128, 2048], "resolved"),
    ("1x1-decode-32-1B", (1, 1), "decode", 2048, 1e-5, None, "resolved"),
    ("1x1-prefill-128-8B", (1, 1), "prefill", 4096, 1e-5, [1, 1, 128, 4096], "resolved"),
    ("1x1-decode-32-8B", (1, 1), "decode", 4096, 1e-5, None, "resolved"),
    ("1x2-prefill-128-8B", (1, 2), "prefill", 4096, 1e-5, None, "resolved"),
    ("1x2-decode-32-8B", (1, 2), "decode", 4096, 1e-5, None, "resolved"),
    ("1x8-prefill-128-8B", (1, 8), "prefill", 4096, 1e-5, None, "resolved"),
    ("1x8-decode-32-70B", (1, 8), "decode", 8192, 1e-5, None, "resolved"),
    ("1x8-prefill-128-70B-dist", (1, 8), "prefill", 8192, 1e-5, None, "resolved"),
    ("1x2-prefill-128-Qwen2.5-7B", (1, 2), "prefill", 3584, 1e-6, None, "resolved"),
    ("1x8-prefill-128-Qwen3-32B-dist", (1, 8), "prefill", 5120, 1e-6, None, "resolved"),
    ("1x4-prefill-128-8B", (1, 4), "prefill", 4096, 1e-5, [1, 1, 128, 4096], "resolved"),
    ("1x4-decode-32-8B", (1, 4), "decode", 4096, 1e-5, None, "resolved"),
    ("1x2-prefill-128-DeepSeek-14B-dist", (1, 2), "prefill", 5120, 1e-5, None, "resolved"),
    ("1x2-prefill-128-Qwen25-7B", (1, 2), "prefill", 3584, 1e-6, None, "resolved"),
    ("1x8-prefill-128-Qwen25-72B-dist", (1, 8), "prefill", 8192, 1e-6, None, "resolved"),
    ("1x8-decode-32-8B-dn", (1, 8), "decode", 4096, 1e-5, None, "resolved"),
]:
    rms1d(cid, RV, mesh, dim, eps, mode, shp, conf=conf)
rms1d("1x1-decode-6528x4-11B-vision", RV, (1, 1), 128, 1e-5, "decode", [1, 4, 6528, 128], interleaved=True)
rms1d("1x1-prefill-128x16-11B-vision", RV, (1, 1), 128, 1e-5, "prefill", [1, 16, 128, 128])
rms1d(
    "n150-local-prefill",
    "test_rmsnorm_1d_wormhole_common_config",
    (1, 1),
    4096,
    1e-5,
    "prefill",
    [1, 1, 128, 4096],
    note="WH common config; compute config equals default",
)
rms1d(
    "n150-local-decode",
    "test_rmsnorm_1d_wormhole_common_config",
    (1, 1),
    4096,
    1e-5,
    "decode",
    note="WH common config; compute config equals default",
)

# =============================================================== RoPE 1D (module)
RPF = SRC + "rope/rope_1d.py"
RPT = "tests/modules/rope/test_rope_1d.py"


def rope_decode(mesh, hd, maxseq, fused, rf, src=RPF, lines=(169, 175, 186), conf="resolved", note=""):
    beff = 2 if fused else 1
    idx = T([1, 32], U32, "ROW_MAJOR")
    tab = T([1, 1, maxseq, hd])
    for _ in range(2):
        add(
            "ttnn.embedding",
            f"{src}:{lines[0]}",
            rf,
            "decode",
            mesh,
            [idx, tab],
            {"layout": lay("TILE")},
            [T([1, 32, hd])],
            conf,
            note,
            count="x2 (cos, sin)",
        )
        add(
            "ttnn.unsqueeze_to_4D",
            f"{src}:{lines[0] + 2}",
            rf,
            "decode",
            mesh,
            [T([1, 32, hd])],
            {},
            [T([1, 1, 32, hd])],
            conf,
            note,
            count="x2 (cos, sin)",
        )
        add(
            "ttnn.transpose",
            f"{src}:{lines[1]}",
            rf,
            "decode",
            mesh,
            [T([1, 1, 32, hd]), lit(1), lit(2)],
            {},
            [T([1, 32, 1, hd])],
            conf,
            note,
            count="x2 (cos, sin)",
        )
        add(
            "ttnn.Tensor.__getitem__",
            f"{src}:{lines[1] + 4}",
            rf,
            "decode",
            mesh,
            [T([1, 32, 1, hd]), slices([None, None, None], [None, beff, None])],
            {},
            [T([1, beff, 1, hd])],
            conf,
            note + " | batch slice [:, :B_eff]",
            count="x2 (cos, sin)",
        )
        hm = mem("HEIGHT_SHARDED", "L1", sh(num_to_corerange(beff), [32, hd]))
        add(
            "ttnn.interleaved_to_sharded",
            f"{src}:{lines[2]}",
            rf,
            "decode",
            mesh,
            [T([1, beff, 1, hd]), M(hm)],
            {},
            [T([1, beff, 1, hd], m=hm)],
            conf,
            note,
            count="x2 (cos, sin)",
        )


for mesh, hd, fused, cid in [
    ((1, 1), 64, True, "1x1-hd64-fused"),
    ((1, 2), 128, True, "1x2-hd128-fused"),
    ((1, 1), 128, True, "1x1-hd128-fused"),
    ((1, 2), 128, False, "1x2-hd128-nofused"),
    ((1, 8), 128, True, "1x8-hd128-fused"),
]:
    rope_decode(
        mesh,
        hd,
        8192,
        fused,
        f"{P}{RPT}::test_rope_1d_decode_forward_vs_reference[{cid}]",
        note="batch 1; fused doubles B_eff to 2",
    )
rope_decode((1, 1), 128, 8192, False, f"{P}{RPT}::test_forward_dispatch_decode", note="dispatch test, decode x2")


def rope_prefill(mesh, hd, maxseq, start, end, rf, pad_to=None):
    for _ in range(2):
        add(
            "ttnn.Tensor.__getitem__",
            f"{RPF}:215",
            rf,
            "prefill",
            mesh,
            [
                T([1, 1, maxseq, hd]),
                slices([None, None, None], [None, None, None], [start, end, None], [None, None, None]),
            ],
            {},
            [T([1, 1, end - start, hd])],
            "resolved",
            "cos/sin slice [:, :, start:end, :]",
            count="x2 (cos, sin)",
        )
        if pad_to:
            add(
                "ttnn.pad",
                f"{RPF}:221",
                rf,
                "prefill",
                mesh,
                [T([1, 1, end - start, hd])],
                {"padding": lit([[0, 0], [0, 0], [0, pad_to - (end - start)], [0, 0]]), "value": lit(0.0)},
                [T([1, 1, pad_to, hd])],
                "resolved",
                "tile-pad partial slice",
                count="x2 (cos, sin)",
            )


for mesh in ((1, 1), (1, 2), (1, 8)):
    rf = f"{P}{RPT}::test_rope_1d_prefill_forward_vs_reference[{mesh[0]}x{mesh[1]}]"
    rope_prefill(mesh, 64, 8192, 0, 128, rf)
    rope_prefill(mesh, 128, 8192, 0, 128, rf)
    rope_prefill(mesh, 128, 32768, 4096, 8192, rf)
    rope_prefill(mesh, 128, 8192, 0, 100, rf, pad_to=128)
rope_prefill((1, 1), 128, 8192, 0, 128, f"{P}{RPT}::test_forward_dispatch_prefill")
rope_prefill((1, 1), 128, 256, 0, 256, f"{P}{RPT}::test_prefill_forward_bounds_check")

# =============================================================== LM head
LHF = SRC + "lm_head/lm_head_1d.py"
LHT = "tests/modules/lm_head/test_lm_head_1d.py"


def lmhead(cid, test, mesh, dim, splits, wdt=BF8, odt=BF8, conf="resolved", note=""):
    rf = f"{P}{LHT}::{test}[{cid}]"
    outs = []
    for s in splits:
        add(
            "ttnn.linear",
            f"{LHF}:149",
            rf,
            "decode",
            mesh,
            [T([1, 1, 32, dim]), T([dim, s], wdt)],
            {"compute_kernel_config": CK, "memory_config": M(L1), "dtype": dt(odt)},
            [T([1, 1, 32, s], odt, m=L1)],
            conf,
            note,
        )
        outs.append(T([1, 1, 32, s], odt, m=L1))
    add(
        "ttnn.concat",
        f"{LHF}:165",
        rf,
        "decode",
        mesh,
        [TL(*outs)],
        {"dim": lit(-1), "memory_config": M(L1)},
        [T([1, 1, 32, sum(splits)], odt, m=L1)],
        conf,
        note,
    )


lmhead("1x1-8B", "test_lm_head_1d_vs_reference", (1, 1), 4096, [42752] * 3)
lmhead("1x2-8B", "test_lm_head_1d_vs_reference", (1, 2), 4096, [42752, 21376])
lmhead("1x8-8B", "test_lm_head_1d_vs_reference", (1, 8), 4096, [16032])
lmhead("1x8-70B", "test_lm_head_1d_vs_reference", (1, 8), 8192, [16032])
lmhead(
    "1x1",
    "test_lm_head_1d_wormhole_common_config",
    (1, 1),
    256,
    [8192],
    BF16,
    BF16,
    note="WH common config: synthetic dim256/vocab8192, lm_head_dtype bf16",
)

# =============================================================== Embedding
EMF = SRC + "embedding/embedding_1d.py"
EMT = "tests/modules/embedding/test_embedding_1d.py"
for cid, test, mesh, vocab, dl, S, conf in [
    ("1x1-1B-S32", "test_embedding_1d_vs_reference", (1, 1), 128256, 2048, 32, "resolved"),
    ("1x1-1B-S128", "test_embedding_1d_vs_reference", (1, 1), 128256, 2048, 128, "resolved"),
    ("1x2-8B-S128", "test_embedding_1d_vs_reference", (1, 2), 128256, 2048, 128, "resolved"),
    ("1x2-8B-S32", "test_embedding_1d_vs_reference", (1, 2), 128256, 2048, 32, "resolved"),
    ("1x8-70B-S128", "test_embedding_1d_vs_reference", (1, 8), 128256, 1024, 128, "resolved"),
    ("1x8-70B-S32", "test_embedding_1d_vs_reference", (1, 8), 128256, 1024, 32, "resolved"),
    ("1x1-Mistral-S32", "test_embedding_1d_vs_reference", (1, 1), 32768, 4096, 32, "inferred"),
    ("1x2-Qwen2-7B-S128", "test_embedding_1d_vs_reference", (1, 2), 152064, 1792, 128, "inferred"),
    ("1x8-Mixtral-S128", "test_embedding_1d_vs_reference", (1, 8), 32000, 512, 128, "inferred"),
    ("1x1", "test_embedding_1d_forward_with_ttnn_tensor_input", (1, 1), 1024, 128, 32, "resolved"),
]:
    add(
        "ttnn.embedding",
        f"{EMF}:140",
        f"{P}{EMT}::{test}[{cid}]",
        "prefill" if S > 32 else "decode",
        mesh,
        [T([1, 1, 1, S], U32, "ROW_MAJOR"), T([1, 1, vocab, dl], BF16, "ROW_MAJOR")],
        {"layout": lay("TILE"), "memory_config": M(DRAM)},
        [T([1, 1, S, dl])],
        conf,
        "embedding weights sharded on hidden across devices; embed_scale=1 so no multiply",
    )

# =============================================================== Attention 1D
ATF = SRC + "attention/attention_1d.py"
ATT = "tests/modules/attention/test_attention_1d.py"
CK_SDPA_P = ck("HiFi4", False, True, False)
AM = {"1B": (2048, 32, 8, 64), "8B": (4096, 32, 8, 128)}


def attn_prefill(
    mesh,
    mdl,
    S,
    rf,
    kv="std",
    maxseq=None,
    kvB=1,
    user=0,
    sw=None,
    topo=None,
    fused=None,
    chunk_start=None,
    conf="resolved",
    note="",
    count=None,
    ptab=None,
):
    n = mesh[1]
    dim, nh, nkv, hd = AM[mdl]
    nhl, nkvl = nh // n, nkv // n
    qkvl = hd * (2 * nkv + nh) // n
    topo = topo or topo_1d(n)
    if fused is None:
        fused = n == 8 and (dim // 32 // n) % 8 == 0 and topo == "Ring"
    ph = "prefill"
    x = T([1, 1, S, dim])
    lead = [1, 1, S]
    if S > 2048:
        lead = [1, S // 2048, 2048]
        add(
            "ttnn.reshape",
            f"{ATF}:492",
            rf,
            ph,
            mesh,
            [x, lit(lead + [-1])],
            {},
            [T(lead + [dim])],
            conf,
            note,
            count=count,
        )
        x = T(lead + [dim])
    wq = T([dim, qkvl], BF8, m=dram_ws(dim, qkvl))
    pcm = 8 if S >= 2048 else max(1, math.ceil(S / 32 / 8))
    pc = mmrmc((8, 8), 1, pcm, math.ceil(qkvl / 32 / 8), S <= 2048, osw=1)
    add(
        "ttnn.linear",
        f"{ATF}:506",
        rf,
        ph,
        mesh,
        [x, wq],
        {"dtype": dt(BF16), "memory_config": M(DRAM), "compute_kernel_config": CK, "program_config": pc},
        [T(lead + [qkvl])],
        conf,
        note,
        count=count,
    )
    if S > 2048:
        add(
            "ttnn.reshape",
            f"{ATF}:526",
            rf,
            ph,
            mesh,
            [T(lead + [qkvl]), lit([1, 1, S, -1])],
            {},
            [T([1, 1, S, qkvl])],
            conf,
            note,
            count=count,
        )
    q = T([1, nhl, S, hd])
    k = T([1, nkvl, S, hd])
    add(
        "ttnn.experimental.nlp_create_qkv_heads",
        f"{ATF}:538",
        rf,
        ph,
        mesh,
        [T([1, 1, S, qkvl])],
        {"num_heads": lit(nhl), "num_kv_heads": lit(nkvl), "transpose_k_heads": lit(False), "memory_config": M(DRAM)},
        [q, k, k],
        conf,
        note,
        count=count,
    )
    cs = T([1, 1, 2 * S if chunk_start is None else 2 * 8192, hd])
    tm = T([1, 1, 32, 32])
    for t in (q, k):
        add(
            "ttnn.experimental.rotary_embedding_llama",
            f"{ATF}:559",
            rf,
            ph,
            mesh,
            [t, cs, cs, tm],
            {"is_decode_mode": lit(False)},
            [t],
            conf,
            note + " | cos/sin from test get_rot_mats_from_hf(seq_len*2) (inferred table length)",
            count=count,
        )
    k8 = T([1, nkvl, S, hd], BF8)
    for _ in range(2):
        add(
            "ttnn.typecast",
            f"{ATF}:575",
            rf,
            ph,
            mesh,
            [k],
            {"dtype": dt(BF8)},
            [k8],
            conf,
            note + " | k/v to kv-cache dtype",
            count=count,
        )
    min_shard = 2048 // nkvl
    fill = k8
    if S >= min_shard and kv == "std":
        hm = mem("HEIGHT_SHARDED", "L1", sh([0, 0, 7, 7], [nkvl * S // 64, hd]))
        fill = T([1, nkvl, S, hd], BF8, m=hm)
        for _ in range(2):
            add(
                "ttnn.interleaved_to_sharded",
                f"{ATF}:586",
                rf,
                ph,
                mesh,
                [k8, M(hm)],
                {},
                [fill],
                conf,
                note,
                count=count,
            )
    if kv == "std":
        cache = T([kvB, nkvl, maxseq, hd], BF8)
        for _ in range(2):
            add(
                "ttnn.fill_cache",
                f"{ATF}:998",
                rf,
                ph,
                mesh,
                [cache, fill, lit(user)],
                {},
                [cache],
                conf,
                note,
                count=count,
            )
    else:
        nblk = ptab[1] if ptab else 128
        cache = T([128 if kvB == 1 else kvB * 4, nkvl, 64, hd], BF8)
        pt = T(list(ptab) if ptab else [1, 128], I32, "ROW_MAJOR")
        for _ in range(2):
            add(
                "ttnn.experimental.paged_fill_cache",
                f"{ATF}:992",
                rf,
                ph,
                mesh,
                [cache, k8, pt],
                {"batch_idx": lit(user)},
                [cache],
                conf,
                note + " | paged block 64",
                count=count,
            )
    add(
        "ttnn.typecast",
        f"{ATF}:609",
        rf,
        ph,
        mesh,
        [q],
        {"dtype": dt(BF16)},
        [q],
        conf,
        note + " | activation_dtype resolves to bf16 (bf16->bf16 cast still dispatched)",
        count=count,
    )
    if kv == "chunked":
        pt = T([1, 128], I32, "ROW_MAJOR")
        add(
            "ttnn.transformer.chunked_scaled_dot_product_attention",
            f"{ATF}:627",
            rf,
            ph,
            mesh,
            [],
            {
                "input_tensor_q": q,
                "input_tensor_k": T([128, nkvl, 64, hd], BF8),
                "input_tensor_v": T([128, nkvl, 64, hd], BF8),
                "page_table_tensor": pt,
                "chunk_start_idx": lit(chunk_start),
                "compute_kernel_config": CK_SDPA_P,
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=[8, 8],
                    q_chunk_size=256,
                    k_chunk_size=256,
                    exp_approx_mode=False,
                ),
            },
            [q],
            conf,
            note + " | chunked prefill, chunk 4096",
            count=count,
        )
    else:
        ch = 256 if S >= 2048 else 64
        kw = {
            "is_causal": lit(True),
            "scale": lit(hd**-0.5),
            "compute_kernel_config": CK_SDPA_P,
            "program_config": cfg(
                "SDPAProgramConfig",
                compute_with_storage_grid_size=[8, 8],
                q_chunk_size=ch,
                k_chunk_size=ch,
                exp_approx_mode=False,
            ),
        }
        if sw is not None:
            kw["sliding_window_size"] = lit(sw)
        add(
            "ttnn.transformer.scaled_dot_product_attention",
            f"{ATF}:649",
            rf,
            ph,
            mesh,
            [q, k8, k8],
            kw,
            [q],
            conf,
            note + " | sdpa_prefill compute HiFi4/fp32 (packer_l1_acc inferred False)",
            count=count,
        )
    add("ttnn.reshape", f"{ATF}:666", rf, ph, mesh, [q, lit([1, nhl, -1, hd])], {}, [q], conf, note, count=count)
    cat = T([1, 1, S, nhl * hd])
    add(
        "ttnn.experimental.nlp_concat_heads",
        f"{ATF}:668",
        rf,
        ph,
        mesh,
        [q],
        {"memory_config": M(DRAM)},
        [cat],
        conf,
        note,
        count=count,
    )
    lead = [1, 1, S]
    if S > 1024:
        lead = [1, S // 1024, 1024]
        add(
            "ttnn.reshape",
            f"{ATF}:679",
            rf,
            ph,
            mesh,
            [cat, lit(lead + [-1])],
            {},
            [T(lead + [nhl * hd])],
            conf,
            note,
            count=count,
        )
    kdim = nh * hd // n
    if fused:
        g = T(lead + [nhl * hd * n])
        add(
            "ttnn.experimental.all_gather_async",
            f"{ATF}:1046",
            rf,
            ph,
            mesh,
            [T(lead + [nhl * hd])],
            {
                "persistent_output_buffer": lit(None),
                "dim": lit(3),
                "num_links": lit(1),
                "topology": lit(topo),
                "memory_config": M(DRAM),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [g],
            conf,
            note + " | fused AG+WO prefill path",
            ccl=cclb(1, topo, 1, 3, n),
            count=count,
        )
        ndim = 1024 if 1024 % (dim // n) == 0 else dim
        gr = find_prefill_grid(8, kdim // 32)
        pc = mmrmc(gr, 1, math.ceil(min(S, 1024) / (32 * gr[1])), math.ceil(ndim / (32 * gr[0])), S <= 1024)
        add(
            "ttnn.linear",
            f"{ATF}:698",
            rf,
            ph,
            mesh,
            [g, T([dim, dim // n], BF8)],
            {"compute_kernel_config": CK, "dtype": dt(BF16), "memory_config": M(DRAM), "program_config": pc},
            [T(lead + [dim // n])],
            "inferred",
            note + " | fused wo DRAM-interleaved [dim, dim/n]; pc per_core_N from n_dim=1024 (TTTv1 parity, literal)",
            count=count,
        )
        out = T(lead + [dim // n])
    else:
        gr = find_prefill_grid(8, kdim // 32)
        pc = mmrmc(gr, 1, math.ceil(min(S, 1024) / (32 * gr[1])), math.ceil(dim / 256), S <= 1024)
        add(
            "ttnn.linear",
            f"{ATF}:698",
            rf,
            ph,
            mesh,
            [T(lead + [nhl * hd]), T([nhl * hd, dim], BF8, m=dram_ws(nhl * hd, dim))],
            {"compute_kernel_config": CK, "dtype": dt(BF16), "memory_config": M(DRAM), "program_config": pc},
            [T(lead + [dim])],
            conf,
            note,
            count=count,
        )
        out = T(lead + [dim])
    if lead != [1, 1, S]:
        add(
            "ttnn.reshape",
            f"{ATF}:709",
            rf,
            ph,
            mesh,
            [out, lit([1, 1, S, -1])],
            {},
            [T([1, 1, S, out["shape"][-1]])],
            conf,
            note,
            count=count,
        )
        out = T([1, 1, S, out["shape"][-1]])
    if not fused and n > 1:
        add("ttnn.to_memory_config", f"{ATF}:1274", rf, ph, mesh, [out, M(DRAM)], {}, [out], conf, note, count=count)
        add(
            "ttnn.experimental.reduce_scatter_minimal_async",
            f"{ATF}:1285",
            rf,
            ph,
            mesh,
            [out],
            {
                "persistent_output_buffers": lit(None),
                "dim": lit(3),
                "num_links": lit(1),
                "memory_config": M(DRAM),
                "intermediate_memory_config": M(DRAM),
                "topology": lit(topo),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T([1, 1, S, dim // n])],
            conf,
            note,
            ccl=cclb(1, topo, 1, 3, n),
            count=count,
        )


def attn_decode(
    mesh,
    mdl,
    B,
    rf,
    kv="std",
    maxseq=32,
    kvB=None,
    nblk=128,
    ptab=(32, 4),
    topo=None,
    fused=None,
    conf="resolved",
    note="",
    count=None,
):
    n = mesh[1]
    dim, nh, nkv, hd = AM[mdl]
    nhl, nkvl = nh // n, nkv // n
    qkvl = hd * (2 * nkv + nh) // n
    topo = topo or topo_1d(n)
    if fused is None:
        fused = n == 8 and (dim // 32 // n) % 8 == 0 and topo == "Ring"
    ph = "decode"
    kvB = kvB or B
    r, c = find_grid(dim // 32)
    cores = r * c
    inm = mem("WIDTH_SHARDED", "L1", sh(grid_of(r, c), [32, dim // cores]))
    add(
        "ttnn.to_memory_config",
        f"{P}{ATT}:1762",
        rf,
        ph,
        mesh,
        [T([1, 1, B, dim]), M(inm)],
        {},
        [T([1, 1, B, dim], m=inm)],
        conf,
        note + " | test-side decode_input_memcfg",
        count=count,
    )
    # rotary setup helper (test-side)
    tabl = 2 * maxseq
    idx = T([1, 32], U32, "ROW_MAJOR")
    for _ in range(2):
        add(
            "ttnn.embedding",
            f"{P}{ATT}:267",
            rf,
            ph,
            mesh,
            [idx, T([1, 1, tabl, hd])],
            {"layout": lay("TILE")},
            [T([1, 32, hd])],
            "inferred",
            "RotarySetupHelper cos/sin table length 2*max_seq inferred",
            count="x2 (cos,sin)",
        )
        add(
            "ttnn.unsqueeze_to_4D",
            f"{P}{ATT}:269",
            rf,
            ph,
            mesh,
            [T([1, 32, hd])],
            {},
            [T([1, 1, 32, hd])],
            conf,
            "",
            count="x2 (cos,sin)",
        )
        add(
            "ttnn.transpose",
            f"{P}{ATT}:273",
            rf,
            ph,
            mesh,
            [T([1, 1, 32, hd]), lit(1), lit(2)],
            {},
            [T([1, 32, 1, hd])],
            conf,
            "",
            count="x2 (cos,sin)",
        )
        if B % 32:
            add(
                "ttnn.Tensor.__getitem__",
                f"{P}{ATT}:280",
                rf,
                ph,
                mesh,
                [T([1, 32, 1, hd]), slices([None, None, None], [None, B, None])],
                {},
                [T([1, B, 1, hd])],
                conf,
                "batch slice",
                count="x2 (cos,sin)",
            )
        hm = mem("HEIGHT_SHARDED", "L1", sh(num_to_corerange(B), [32, hd]))
        add(
            "ttnn.interleaved_to_sharded",
            f"{P}{ATT}:288",
            rf,
            ph,
            mesh,
            [T([1, B, 1, hd]), M(hm)],
            {},
            [T([1, B, 1, hd], m=hm)],
            conf,
            "",
            count="x2 (cos,sin)",
        )
    pcn = math.ceil(qkvl / (32 * cores))
    om = mem("WIDTH_SHARDED", "L1", sh(grid_of(r, c), [32, pcn * 32]))
    add(
        "ttnn.linear",
        f"{ATF}:752",
        rf,
        ph,
        mesh,
        [T([1, 1, B, dim], m=inm), T([dim, qkvl], BF8, m=dram_ws(dim, qkvl))],
        {
            "memory_config": M(mem("WIDTH_SHARDED", "L1")),
            "program_config": dram_sharded_pc(32, dim, qkvl, cores),
            "compute_kernel_config": CK,
            "dtype": dt(BF16),
        },
        [T([1, 1, B, qkvl], m=om)],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.sharded_to_interleaved",
        f"{ATF}:1220",
        rf,
        ph,
        mesh,
        [T([1, 1, B, qkvl], m=om), M(L1), dt(BF16)],
        {},
        [T([1, 1, B, qkvl], m=L1)],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.reshape",
        f"{ATF}:774",
        rf,
        ph,
        mesh,
        [T([1, 1, B, qkvl], m=L1), lit([1, 1, B, qkvl]), lit([1, 1, 32, qkvl])],
        {},
        [T([1, 1, B, qkvl], m=L1)],
        conf,
        note + " | logical/padded reshape",
        count=count,
    )
    hsm = mem("HEIGHT_SHARDED", "L1", sh(num_to_corerange(B), [32, hd]))
    q = T([1, B, nhl, hd], m=hsm)
    k = T([1, B, nkvl, hd], m=hsm)
    add(
        "ttnn.experimental.nlp_create_qkv_heads_decode",
        f"{ATF}:777",
        rf,
        ph,
        mesh,
        [T([1, 1, B, qkvl], m=L1)],
        {
            "num_heads": lit(nhl),
            "num_kv_heads": lit(nkvl),
            "overlap_qk_coregrid": lit(True),
            "memory_config": M(mem("HEIGHT_SHARDED", "L1")),
        },
        [q, k, k],
        "inferred",
        note + " | output height-shard spec (32,hd) on batch cores inferred",
        count=count,
    )
    cs = T([1, B, 1, hd], m=hsm)
    tm = T([1, 1, B * 32, 32], m=mem("HEIGHT_SHARDED", "L1", sh(num_to_corerange(B), [32, 32])))
    for t in (q, k):
        add(
            "ttnn.experimental.rotary_embedding_llama",
            f"{ATF}:1118",
            rf,
            ph,
            mesh,
            [t, cs, cs, tm],
            {"is_decode_mode": lit(True)},
            [t],
            "inferred",
            note + " | decode trans_mat [1,1,32B,32] height-sharded inferred",
            count=count,
        )
    pos = T([B], I32, "ROW_MAJOR")
    if kv == "std":
        cache = T([kvB, nkvl, maxseq, hd], BF8)
        ptt = None
    else:
        cache = T([nblk, nkvl, 64, hd], BF8)
        ptt = T(list(ptab), I32, "ROW_MAJOR")
    for _ in range(2):
        add(
            "ttnn.experimental.paged_update_cache",
            f"{ATF}:1154",
            rf,
            ph,
            mesh,
            [cache, k],
            {"update_idxs_tensor": pos, "page_table": ptt if ptt else lit(None)},
            [cache],
            conf,
            note,
            count=count,
        )
    sdpa_out = T([1, B, nhl, hd])
    pcs = cfg(
        "SDPAProgramConfig",
        compute_with_storage_grid_size=[8, 8],
        q_chunk_size=0,
        k_chunk_size=0,
        exp_approx_mode=False,
    )
    if kv == "std":
        add(
            "ttnn.transformer.scaled_dot_product_attention_decode",
            f"{ATF}:944",
            rf,
            ph,
            mesh,
            [q, cache, cache],
            {
                "cur_pos_tensor": pos,
                "scale": lit(hd**-0.5),
                "sliding_window_size": lit(None),
                "program_config": pcs,
                "compute_kernel_config": CK,
                "memory_config": M(DRAM),
            },
            [sdpa_out],
            conf,
            note,
            count=count,
        )
    else:
        add(
            "ttnn.transformer.paged_scaled_dot_product_attention_decode",
            f"{ATF}:928",
            rf,
            ph,
            mesh,
            [q, cache, cache],
            {
                "page_table_tensor": ptt,
                "cur_pos_tensor": pos,
                "scale": lit(hd**-0.5),
                "sliding_window_size": lit(None),
                "program_config": pcs,
                "compute_kernel_config": CK,
                "memory_config": M(DRAM),
            },
            [sdpa_out],
            conf,
            note,
            count=count,
        )
    ahm = mem("HEIGHT_SHARDED", "L1", sh(num_to_corerange(B), [math.ceil(nhl / 32) * 32, hd]))
    add(
        "ttnn.to_memory_config",
        f"{ATF}:819",
        rf,
        ph,
        mesh,
        [sdpa_out, M(ahm)],
        {},
        [T([1, B, nhl, hd], m=ahm)],
        conf,
        note,
        count=count,
    )
    cat = T([1, 1, B, nhl * hd], m=mem("WIDTH_SHARDED", "L1"))
    add(
        "ttnn.experimental.nlp_concat_heads_decode",
        f"{ATF}:824",
        rf,
        ph,
        mesh,
        [T([1, B, nhl, hd], m=ahm)],
        {"num_heads": lit(nhl)},
        [cat],
        "inferred",
        note + " | output width-shard spec not resolved",
        count=count,
    )
    rr, rc = find_grid((dim // n) // 32)
    resm = mem("WIDTH_SHARDED", "L1", sh(grid_of(rr, rc), [32, dim // (rr * rc) // n]))
    if fused:
        agm = mem("WIDTH_SHARDED", "L1", sh([0, 0, 7, 0], [32, dim // 8]))
        add(
            "ttnn.to_memory_config",
            f"{ATF}:1307",
            rf,
            ph,
            mesh,
            [cat, M(agm)],
            {},
            [T([1, 1, B, nhl * hd], m=agm)],
            "inferred",
            note + " | decode_all_gather_matmul_memcfg shard (32, dim/8) sized for gathered width",
            count=count,
        )
        add(
            "ttnn.experimental.all_gather_matmul_async",
            f"{ATF}:1309",
            rf,
            ph,
            mesh,
            [T([1, 1, B, nhl * hd], m=agm), T([dim, dim // n], BF8)],
            {
                "persistent_output_buffer": lit(None),
                "dim": lit(3),
                "all_gather_core_grid_offset": lit([0, 4]),
                "num_links": lit(1),
                "memory_config_ag": M(agm),
                "memory_config_mm": M(resm),
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                    compute_with_storage_grid_size=[8, 1],
                    in0_block_w=dim // 32 // 8,
                    out_subblock_h=1,
                    out_subblock_w=out_subblock_w(dim // n // 32 // 8),
                    per_core_M=1,
                    per_core_N=dim // n // 32 // 8,
                    fuse_batch=True,
                    fused_activation=None,
                    mcast_in0=True,
                ),
                "compute_kernel_config": CK,
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T([1, 1, B, dim], m=agm), T([1, 1, B, dim // n], m=resm)],
            "inferred",
            note + " | fused AG+WO decode (Ring, 1x8)",
            ccl=cclb(1, topo, 1, 3, n),
            count=count,
        )
        add(
            "ttnn.to_memory_config",
            f"{ATF}:1327",
            rf,
            ph,
            mesh,
            [T([1, 1, B, dim // n], m=resm), M(resm)],
            {},
            [T([1, 1, B, dim // n], m=resm)],
            conf,
            note,
            count=count,
        )
        return
    wo_m = mem("WIDTH_SHARDED", "L1", sh(num_to_corerange(nhl), [32, math.ceil(dim / (32 * nhl)) * 32]))
    add(
        "ttnn.linear",
        f"{ATF}:1343",
        rf,
        ph,
        mesh,
        [cat, T([nhl * hd, dim], BF8, m=dram_ws(nhl * hd, dim))],
        {
            "program_config": dram_sharded_pc(32, nhl * hd, dim, nhl),
            "memory_config": M(mem("WIDTH_SHARDED", "L1")),
            "compute_kernel_config": CK,
        },
        [T([1, 1, B, dim], m=wo_m)],
        "inferred",
        note + " | wo DRAM-sharded pc with num_cores=n_local_heads; output shard spec inferred",
        count=count,
    )
    cur = T([1, 1, B, dim], m=wo_m)
    if n > 1:
        add(
            "ttnn.sharded_to_interleaved",
            f"{ATF}:1237",
            rf,
            ph,
            mesh,
            [cur, M(L1)],
            {},
            [T([1, 1, B, dim], m=L1)],
            conf,
            note,
            count=count,
        )
        add(
            "ttnn.experimental.reduce_scatter_minimal_async",
            f"{ATF}:1242",
            rf,
            ph,
            mesh,
            [T([1, 1, B, dim], m=L1)],
            {
                "persistent_output_buffers": lit(None),
                "dim": lit(3),
                "num_links": lit(1),
                "memory_config": M(resm),
                "intermediate_memory_config": M(DRAM),
                "topology": lit(topo),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [T([1, 1, B, dim // n], m=resm)],
            conf,
            note,
            ccl=cclb(1, topo, 1, 3, n),
            count=count,
        )
        cur = T([1, 1, B, dim // n], m=resm)
    add(
        "ttnn.to_memory_config",
        f"{ATF}:1091",
        rf,
        ph,
        mesh,
        [cur, M(resm)],
        {},
        [T([1, 1, B, dim // n], m=resm)],
        conf,
        note + " | decode_residual_memcfg",
        count=count,
    )


AV = "test_attention_1d_vs_reference"
for mesh, mdl, cid in (((1, 1), "1B", "1x1-1B"), ((1, 2), "8B", "1x2-8B"), ((1, 8), "8B", "1x8-8B")):
    for kv in ("std", "paged"):
        rf = f"{P}{ATT}::{AV}[{cid}-prefill-128-{kv}]"
        attn_prefill(mesh, mdl, 128, rf, kv=kv, maxseq=128)
        rf = f"{P}{ATT}::{AV}[{cid}-decode-32-{kv}]"
        attn_decode(mesh, mdl, 32, rf, kv=kv)
for kv in ("std", "paged"):
    attn_decode(
        (1, 2), "8B", 32, f"{P}{ATT}::{AV}[1x2-11B-decode-32-{kv}]", kv=kv, note="11B text attention geometry == 8B"
    )
    attn_prefill((1, 1), "1B", 8192, f"{P}{ATT}::{AV}[1x1-1B-prefill-8192-{kv}]", kv=kv, maxseq=8192)
for cs in (0, 4096):
    attn_prefill(
        (1, 1),
        "1B",
        4096,
        f"{P}{ATT}::{AV}[1x1-1B-prefill-8192-paged-chunked]",
        kv="paged",
        chunk_start=cs,
        ptab=(1, 64),
        note="chunked prefill: 2 chunks of 4096 (chunk_page_table [1,64])",
    )
    # chunked SDPA itself
    attn_prefill(
        (1, 1),
        "1B",
        4096,
        f"{P}{ATT}::{AV}[1x1-1B-prefill-8192-paged-chunked]",
        kv="chunked",
        chunk_start=cs,
        ptab=(1, 64),
        note="chunked prefill: 2 chunks of 4096 (chunk_page_table [1,64])",
    )

# prefill->decode transition (1B, B=32, 32 users x prefill 128, then 5 decode steps)
for mesh in ((1, 1), (1, 2), (1, 8)):
    n = mesh[1]
    topo = "Ring" if n > 1 else None
    for paged in (False, True):
        cid = f"{mesh[0]}x{n}-{'paged' if paged else 'nonpaged'}"
        rf = f"{P}{ATT}::test_attention_1d_prefill_decode_transition[{cid}]"
        nt = "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B"
        if paged:
            attn_prefill(mesh, "1B", 128, rf, kv="paged", kvB=32, ptab=(32, 4), topo=topo, note=nt, count="x32 users")
            attn_decode(
                mesh,
                "1B",
                32,
                rf,
                kv="paged",
                nblk=128,
                ptab=(32, 4),
                maxseq=192,
                topo=topo,
                note=nt,
                count="x5 decode steps",
            )
        else:
            attn_prefill(mesh, "1B", 128, rf, kv="std", kvB=32, maxseq=160, topo=topo, note=nt, count="x32 users")
            attn_decode(mesh, "1B", 32, rf, kv="std", maxseq=160, topo=topo, note=nt, count="x5 decode steps")

# WH gates (synthetic 8B geometry, 1x1, max_batch 1, max_seq 320)
wn = "WH gate synthetic 8B geometry (dim4096, 32/8/128); max_batch 1"
rf = f"{P}{ATT}::test_attention_1d_wormhole_correctness"
attn_prefill((1, 1), "8B", 256, rf, kv="std", maxseq=320, note=wn, count="x3 (cache check)")
attn_decode((1, 1), "8B", 1, rf, kv="std", maxseq=320, kvB=1, note=wn, count="x2 decode iterations")
rf = f"{P}{ATT}::test_attention_1d_wormhole_paged_transition"
attn_prefill((1, 1), "8B", 256, rf, kv="paged", ptab=(1, 32), note=wn + "; paged max_blocks 32", count="x2")
attn_decode(
    (1, 1), "8B", 1, rf, kv="paged", nblk=32, ptab=(1, 32), maxseq=320, note=wn + "; paged max_blocks 32", count="x2"
)
# sliding window (1x1 1B, max_seq 512)
for sw, S in ((64, 128), (64, 256), (128, 256)):
    attn_prefill(
        (1, 1),
        "1B",
        S,
        f"{P}{ATT}::test_attention_1d_sliding_window[sw{sw}-seq{S}]",
        kv="std",
        maxseq=512,
        sw=sw,
        note="sliding window prefill",
    )

# =============================================================== Sampling / penalties
SMF = SRC + "sampling/sampling_1d.py"
SMT = "tests/modules/sampling/test_sampling_1d.py"
PNF = SRC + "sampling/penalties_1d.py"
PNT = "tests/modules/sampling/test_penalties_1d.py"


def num_splits(V):
    n = 2
    while math.ceil(V / 32) * 32 // n > 65536:
        n *= 2
    return n


def untilize_chunks(w):
    if w <= 2 * 65536:
        return 1
    mn = math.ceil(w / 65536)
    for c in range(mn, 2 * mn + 1):
        if w % c == 0 and (w // c) % 32 == 0:
            return c
    return mn


def samp_params(mesh, rf, B=32):
    return (T([B], U32, "ROW_MAJOR"), T([B], BF16, "ROW_MAJOR"), T([B], BF16, "ROW_MAJOR"))


def sample_topk(mesh, V, rf, conf="resolved", note="", valid=None, count=None):
    n = max(mesh)
    ph = "sampling"
    B, K = 32, 32
    local = V // n if n > 1 else V
    x = T([1, 1, B, local])
    add(
        "ttnn.typecast",
        f"{SMF}:610",
        rf,
        ph,
        mesh,
        [x],
        {"dtype": dt(BF16), "sub_core_grids": lit(None)},
        [x],
        conf,
        note,
        count=count,
    )
    if valid is not None and valid < V:
        tw = V - valid
        vw = local - tw
        add(
            "ttnn.slice",
            f"{SMF}:700",
            rf,
            ph,
            mesh,
            [x, lit([0, 0, 0, 0]), lit([1, 1, B, vw])],
            {"memory_config": M(DRAM), "sub_core_grids": lit(None)},
            [T([1, 1, B, vw])],
            "inferred",
            note + " | compact invalid-vocab tail mask (tail width inferred = padded-valid)",
            count=count,
        )
        add(
            "ttnn.slice",
            f"{SMF}:707",
            rf,
            ph,
            mesh,
            [x, lit([0, 0, 0, vw]), lit([1, 1, B, local])],
            {"memory_config": M(DRAM), "sub_core_grids": lit(None)},
            [T([1, 1, B, tw])],
            "inferred",
            note,
            count=count,
        )
        add(
            "ttnn.add",
            f"{SMF}:714",
            rf,
            ph,
            mesh,
            [T([1, 1, B, tw]), T([1, 1, B, tw])],
            {"memory_config": M(DRAM), "sub_core_grids": lit(None)},
            [T([1, 1, B, tw])],
            "inferred",
            note,
            count=count,
        )
        add(
            "ttnn.concat",
            f"{SMF}:720",
            rf,
            ph,
            mesh,
            [TL(T([1, 1, B, vw]), T([1, 1, B, tw])), lit(3)],
            {"memory_config": M(DRAM), "sub_core_grids": lit(None)},
            [x],
            "inferred",
            note,
            count=count,
        )
    if n == 1:
        ns = num_splits(V)
        cw = V // ns
        add(
            "ttnn.split",
            f"{SMF}:775",
            rf,
            ph,
            mesh,
            [x, lit(cw)],
            {"dim": lit(3)},
            [T([1, 1, B, cw]) for _ in range(ns)],
            conf,
            note,
            count=count,
        )
        for _ in range(ns):
            add(
                "ttnn.topk",
                f"{SMF}:781",
                rf,
                ph,
                mesh,
                [T([1, 1, B, cw])],
                {"k": lit(K), "dim": lit(-1), "sub_core_grids": lit(None)},
                [T([1, 1, B, K]), T([1, 1, B, K], U16)],
                conf,
                note,
                count=f"x{ns} vocab chunks",
            )
        W = K * ns
        add(
            "ttnn.concat",
            f"{SMF}:794",
            rf,
            ph,
            mesh,
            [TL(*[T([1, 1, B, K])] * ns)],
            {"dim": lit(3)},
            [T([1, 1, B, W])],
            conf,
            note,
            count=count,
        )
        add(
            "ttnn.concat",
            f"{SMF}:795",
            rf,
            ph,
            mesh,
            [TL(*[T([1, 1, B, K], U16)] * ns)],
            {"dim": lit(3)},
            [T([1, 1, B, W], U16)],
            conf,
            note,
            count=count,
        )
    else:
        add(
            "ttnn.topk",
            f"{SMF}:817",
            rf,
            ph,
            mesh,
            [x],
            {"k": lit(K), "dim": lit(-1), "sub_core_grids": lit(None)},
            [T([1, 1, B, K]), T([1, 1, B, K], U16)],
            conf,
            note,
            count=count,
        )
        W = K * n
        for d in (BF16, U16):
            add(
                "ttnn.all_gather",
                f"{SMF}:877",
                rf,
                ph,
                mesh,
                [T([1, 1, B, K], d)],
                {
                    "dim": lit(3),
                    "num_links": lit(1),
                    "memory_config": M(DRAM),
                    "cluster_axis": lit(None),
                    "topology": lit("Linear"),
                },
                [T([1, 1, B, W], d)],
                conf,
                note + " | tt_ccl has no line_all_gather -> ttnn.all_gather fallback",
                ccl=cclb(None, "Linear", 1, 3, n),
                count=count,
            )
    add(
        "ttnn.typecast",
        f"{SMF}:613",
        rf,
        ph,
        mesh,
        [T([1, 1, B, W], U16)],
        {"dtype": dt(I32), "sub_core_grids": lit(None)},
        [T([1, 1, B, W], I32)],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.add",
        f"{SMF}:618",
        rf,
        ph,
        mesh,
        [T([1, 1, B, W], I32), T([1, 1, B, W], I32)],
        {"dtype": dt(I32), "memory_config": M(DRAM), "sub_core_grids": lit(None)},
        [T([1, 1, B, W], I32)],
        conf,
        note + " | index_offsets + local indices",
        count=count,
    )
    add(
        "ttnn.to_memory_config",
        f"{SMF}:629",
        rf,
        ph,
        mesh,
        [T([1, 1, B, W], I32), M(DRAM)],
        {},
        [T([1, 1, B, W], I32)],
        conf,
        note,
        count=count,
    )
    k_, p_, t_ = samp_params(mesh, rf)
    # greedy column
    add(
        "ttnn.reshape",
        f"{SMF}:132",
        rf,
        ph,
        mesh,
        [k_, lit([1, 1, 1, B])],
        {},
        [T([1, 1, 1, B], U32, "ROW_MAJOR")],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.to_layout",
        f"{SMF}:133",
        rf,
        ph,
        mesh,
        [T([1, 1, 1, B], U32, "ROW_MAJOR"), lay("TILE")],
        {},
        [T([1, 1, 1, B], U32)],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.typecast",
        f"{SMF}:134",
        rf,
        ph,
        mesh,
        [T([1, 1, 1, B], U32), dt(BF16)],
        {"sub_core_grids": lit(None)},
        [T([1, 1, 1, B])],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.eq",
        f"{SMF}:136",
        rf,
        ph,
        mesh,
        [T([1, 1, 1, B]), lit(1.0)],
        {"sub_core_grids": lit(None)},
        [T([1, 1, 1, B])],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.transpose",
        f"{SMF}:138",
        rf,
        ph,
        mesh,
        [T([1, 1, 1, B]), lit(-2), lit(-1)],
        {},
        [T([1, 1, B, 1])],
        conf,
        note,
        count=count,
    )
    # tiebreak
    v = T([1, 1, B, W])
    c1 = T([1, 1, B, 1])
    vi = T([1, 1, B, W], I32)
    sg = {"sub_core_grids": lit(None)}
    tb = [
        ("ttnn.max", 166, [v], {"dim": lit(3), "keepdim": lit(True)}, [c1]),
        ("ttnn.eq", 167, [v, c1], {}, [v]),
        ("ttnn.lt", 168, [v, c1], {}, [v]),
        ("ttnn.abs", 170, [c1], {}, [c1]),
        ("ttnn.multiply", 172, [c1, expr("TIEBREAK_DELTA_SCALE")], {}, [c1]),
        ("ttnn.add", 174, [c1, expr("TIEBREAK_DELTA_FLOOR")], {}, [c1]),
        ("ttnn.typecast", 177, [vi, dt(I32)], {}, [vi]),
        ("ttnn.multiply", 178, [v, expr("TIEBREAK_INDEX_SENTINEL")], {}, [v]),
        ("ttnn.typecast", 180, [v, dt(I32)], {}, [vi]),
        ("ttnn.add", 182, [vi, vi], {}, [vi]),
        ("ttnn.min", 184, [vi], {"dim": lit(3), "keepdim": lit(True)}, [T([1, 1, B, 1], I32)]),
        ("ttnn.eq", 187, [vi, T([1, 1, B, 1], I32)], {}, [vi]),
        ("ttnn.typecast", 190, [vi, dt(BF16)], {}, [v]),
        ("ttnn.multiply", 192, [v, v], {}, [v]),
        ("ttnn.multiply", 196, [v, c1], {}, [v]),
        ("ttnn.multiply", 198, [v, c1], {}, [v]),
        ("ttnn.add", 202, [v, v], {}, [v]),
    ]
    for op, ln, a, kw, o in tb:
        kk = dict(kw)
        kk.update(sg)
        add(op, f"{SMF}:{ln}", rf, ph, mesh, a, kk, o, conf, note + " | _adjust_values_for_tiebreak", count=count)
    add(
        "ttnn.untilize",
        f"{SMF}:641",
        rf,
        ph,
        mesh,
        [vi],
        {"use_multicore": lit(True), "sub_core_grids": lit(None)},
        [T([1, 1, B, W], I32, "ROW_MAJOR")],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.manual_seed",
        f"{SMF}:647",
        rf,
        ph,
        mesh,
        [],
        {"seeds": T([B], U32, "ROW_MAJOR"), "user_ids": T([B], U32, "ROW_MAJOR"), "sub_core_grids": lit(None)},
        [],
        conf,
        note,
        count=count,
    )
    add(
        "ttnn.sampling",
        f"{SMF}:652",
        rf,
        ph,
        mesh,
        [v, T([1, 1, B, W], I32, "ROW_MAJOR")],
        {"k": k_, "p": p_, "temp": t_, "sub_core_grids": lit(None), "output_tensor": lit(None)},
        [T([1, 1, 1, B], U32, "ROW_MAJOR")],
        "inferred" if conf == "resolved" else conf,
        note + " | output token tensor shape inferred",
        count=count,
    )


def sample_argmax(mesh, V, rf, local, valid=None, conf="resolved", note=""):
    n = max(mesh)
    ph = "sampling"
    B = 32
    x = T([1, 1, B, local])
    w = local
    if n > 1:
        w = local * n
        add(
            "ttnn.experimental.all_gather_async",
            f"{SMF}:550",
            rf,
            ph,
            mesh,
            [x],
            {
                "persistent_output_buffer": lit(None),
                "dim": lit(3),
                "num_links": lit(1),
                "memory_config": M(DRAM),
                "topology": lit("Linear"),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(1),
                "num_buffers_per_channel": lit(2),
            },
            [T([1, 1, B, w])],
            conf,
            note,
            ccl=cclb(None, "Linear", 1, 3, n),
        )
    if valid is not None and valid < w and valid % 32 == 0:
        add(
            "ttnn.slice",
            f"{SMF}:740",
            rf,
            ph,
            mesh,
            [T([1, 1, B, w]), lit([0, 0, 0, 0]), lit([1, 1, B, valid])],
            {"memory_config": M(DRAM), "sub_core_grids": lit(None)},
            [T([1, 1, B, valid])],
            conf,
            note,
        )
        w = valid
    nc = untilize_chunks(w)
    if nc == 1:
        add(
            "ttnn.untilize",
            f"{SMF}:510",
            rf,
            ph,
            mesh,
            [T([1, 1, B, w])],
            {"use_multicore": lit(True)},
            [T([1, 1, B, w], BF16, "ROW_MAJOR")],
            conf,
            note,
        )
    else:
        cw = math.ceil(math.ceil(w / nc) / 32) * 32
        add(
            "ttnn.split",
            f"{SMF}:512",
            rf,
            ph,
            mesh,
            [T([1, 1, B, w]), lit(cw)],
            {"dim": lit(3)},
            [T([1, 1, B, cw]) for _ in range(nc)],
            conf,
            note,
        )
        add(
            "ttnn.untilize",
            f"{SMF}:515",
            rf,
            ph,
            mesh,
            [T([1, 1, B, cw])],
            {"use_multicore": lit(True)},
            [T([1, 1, B, cw], BF16, "ROW_MAJOR")],
            conf,
            note,
            count=f"x{nc} chunks",
        )
        add(
            "ttnn.concat",
            f"{SMF}:517",
            rf,
            ph,
            mesh,
            [TL(*[T([1, 1, B, cw], BF16, "ROW_MAJOR")] * nc)],
            {"dim": lit(3)},
            [T([1, 1, B, w], BF16, "ROW_MAJOR")],
            conf,
            note,
        )
    add(
        "ttnn.argmax",
        f"{SMF}:490",
        rf,
        ph,
        mesh,
        [T([1, 1, B, w], BF16, "ROW_MAJOR")],
        {"dim": lit(-1), "keepdim": lit(False), "output_tensor": lit(None)},
        [T([1, 1, B], U32, "ROW_MAJOR")],
        "inferred" if conf == "resolved" else conf,
        note + " | output dtype inferred",
    )


SCASES = [
    ((1, 1), 32768, "1x1-Mistral7B-v32768-k1-p1.0-t1.0"),
    ((1, 1), 128256, "1x1-Llama8B-v128256-k1-p1.0-t1.0-argmax"),
    ((1, 2), 32768, "1x2-Mistral7B-v32768-k1-p1.0-t1.0"),
    ((1, 2), 128256, "1x2-Llama8B-v128256-k1-p1.0-t1.0-argmax"),
    ((1, 8), 32000, "1x8-Mixtral8x7B-v32000-k1-p0.08-t1.0"),
    ((1, 8), 32768, "1x8-Mistral7B-v32768-k1-p1.0-t1.0"),
    ((1, 8), 128256, "1x8-Llama8B-v128256-k1-p1.0-t1.0-argmax"),
    ((1, 8), 151936, "1x8-Qwen3-32B-v151936-k10-p0.9-t1.0"),
    ((1, 8), 152064, "1x8-Qwen2.5-72B-v152064-k1-p0.08-t1.0"),
]
for mesh, V, cid in SCASES:
    sample_topk(
        mesh,
        V,
        f"{P}{SMT}::test_sampling1d_topk1_vs_argmax[{cid}]",
        note="test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim"
        + ("; 151936/8 not tile-aligned (per-device 18992 logical)" if V == 151936 else ""),
    )
for mesh in ((1, 1), (1, 2), (1, 8)):
    m = f"{mesh[0]}x{mesh[1]}"
    for t in (
        "test_sampling1d_topk32_in_range",
        "test_sampling1d_token_in_valid_set",
        "test_sampling1d_deterministic_with_same_seed",
        "test_sampling1d_logprobs_topk",
    ):
        sample_topk(
            mesh,
            1024,
            f"{P}{SMT}::{t}[{m}]",
            note="vocab 1024; k/p/temp sweep values only change runtime tensors",
            count="x2 in deterministic test" if "deterministic" in t else None,
        )
    for t in (
        "TestSampling1DDevice::test_force_argmax",
        "test_sampling1d_argmax_vs_reference",
        "TestSampling1DDevice::test_forward_dispatches_to_decode_forward",
        "test_sampling1d_argmax_never_emits_logprobs",
    ):
        sample_argmax(
            mesh,
            1024,
            f"{P}{SMT}::{t}[{m}]",
            1024,
            note="force-argmax; logits replicated (shard_vocab=False) so gather concatenates n copies",
        )
sample_topk(
    (1, 8),
    152064,
    f"{P}{SMT}::test_sampling1d_topk_masks_qwen3_32b_padded_tail[1x8]",
    valid=151936,
    note="padded vocab 152064, valid 151936",
)
sample_topk(
    (1, 8),
    152064,
    f"{P}{SMT}::test_sampling1d_padded_tail_with_sub_core_grids_runs[1x8]",
    valid=151936,
    note="same as padded-tail test but with sub_core_grids=_sub_core_grids_for_32_users() on all ops (not encoded)",
)
sample_argmax(
    (1, 8), 152064, f"{P}{SMT}::test_sampling1d_argmax_slices_qwen3_32b_padded_tail[1x8]", 19008, valid=151936
)
for mesh in ((1, 1), (1, 2)):
    m = f"{mesh[0]}x{mesh[1]}"
    rf = f"{P}{SMT}::test_sampling1d_trace_capture[{m}]"
    sample_topk(mesh, 128256, rf, note="trace capture/replay (topk mode); trace ops not recorded", conf="inferred")
    sample_argmax(
        mesh,
        128256,
        rf,
        128256 // mesh[1],
        conf="inferred",
        note="trace capture (argmax mode); logits assumed vocab-sharded",
    )
# isolation tests (direct ttnn calls in test)
for mesh in ((1, 2), (1, 8)):
    n = mesh[1]
    for V in (1024, 32000):
        for tname, ln in (("test_topk_allgather_isolation", 1025), ("test_ttnn_sampling_isolation", 1174)):
            rf = f"{P}{SMT}::{tname}[{mesh[0]}x{n}-v{V}]"
            loc = V // n
            add(
                "ttnn.topk",
                f"{P}{SMT}:{ln}",
                rf,
                "sampling",
                mesh,
                [T([1, 1, 32, loc])],
                {"k": lit(32), "dim": lit(-1), "indices_tensor": T([1, 1, 32, loc], U16)},
                [T([1, 1, 32, 32]), T([1, 1, 32, 32], U16)],
                "resolved",
                "test-side direct op",
            )
            for d in (BF16, U16):
                add(
                    "ttnn.all_gather",
                    f"{P}{SMT}:{ln + 10}",
                    rf,
                    "sampling",
                    mesh,
                    [T([1, 1, 32, 32], d)],
                    {
                        "dim": lit(3),
                        "num_links": lit(1),
                        "memory_config": M(DRAM),
                        "cluster_axis": lit(None),
                        "topology": lit("Linear"),
                    },
                    [T([1, 1, 32, 32 * n], d)],
                    "resolved",
                    "test-side direct op",
                    ccl=cclb(None, "Linear", 1, 3, n),
                )
            add(
                "ttnn.typecast",
                f"{P}{SMT}:{ln + 44}",
                rf,
                "sampling",
                mesh,
                [T([1, 1, 32, 32 * n], U16)],
                {"dtype": dt(I32)},
                [T([1, 1, 32, 32 * n], I32)],
                "resolved",
                "test-side direct op",
            )
            add(
                "ttnn.add",
                f"{P}{SMT}:{ln + 45}",
                rf,
                "sampling",
                mesh,
                [T([1, 1, 32, 32 * n], I32), T([1, 1, 32, 32 * n], I32)],
                {"dtype": dt(I32)},
                [T([1, 1, 32, 32 * n], I32)],
                "resolved",
                "test-side direct op",
            )
            if tname == "test_ttnn_sampling_isolation":
                add(
                    "ttnn.untilize",
                    f"{P}{SMT}:1217",
                    rf,
                    "sampling",
                    mesh,
                    [T([1, 1, 32, 32 * n], I32)],
                    {"use_multicore": lit(True)},
                    [T([1, 1, 32, 32 * n], I32, "ROW_MAJOR")],
                    "resolved",
                    "",
                )
                add(
                    "ttnn.manual_seed",
                    f"{P}{SMT}:1240",
                    rf,
                    "sampling",
                    mesh,
                    [],
                    {"seeds": T([32], U32, "ROW_MAJOR"), "user_ids": T([32], U32, "ROW_MAJOR")},
                    [],
                    "inferred",
                    "",
                )
                add(
                    "ttnn.sampling",
                    f"{P}{SMT}:1267",
                    rf,
                    "sampling",
                    mesh,
                    [T([1, 1, 32, 32 * n]), T([1, 1, 32, 32 * n], I32, "ROW_MAJOR")],
                    {
                        "k": T([32], U32, "ROW_MAJOR"),
                        "p": T([32], BF16, "ROW_MAJOR"),
                        "temp": T([32], BF16, "ROW_MAJOR"),
                    },
                    [T([1, 1, 1, 32], U32, "ROW_MAJOR")],
                    "inferred",
                    "",
                )
for w in (512, 1024, 2048, 4096, 8192, 16384, 32768):
    for d in (BF16, BF8):
        add(
            "ttnn.topk",
            f"{P}{SMT}:1404",
            f"{P}{SMT}::test_ttnn_topk_correctness[w{w}-{'bf16' if d == BF16 else 'bf8b'}]",
            "sampling",
            (1, 1),
            [T([1, 1, 32, w], d)],
            {"k": lit(32), "dim": lit(-1), "indices_tensor": T([1, 1, 32, w], U16)},
            [T([1, 1, 32, 32], d), T([1, 1, 32, 32], U16)],
            "inferred",
            "test-side direct topk; batch 32 assumed",
        )


# Penalties decode_forward
def penalties(mesh, V, rf, conf="resolved", note=""):
    B = 32
    L = T([B, V])
    Li = T([B, V], I32)
    c = T([B, 1])
    ph = "sampling"
    seq = [
        ("ttnn.reshape", 292, [L, lit([-1, V])], {}, [L]),
        ("ttnn.typecast", 296, [Li, dt(BF16)], {}, [L]),
        ("ttnn.multiply", 295, [L, c], {}, [L]),
        ("ttnn.typecast", 298, [L, dt(BF16)], {}, [L]),
        ("ttnn.subtract", 300, [L, L], {"output_tensor": L}, [L]),
        ("ttnn.typecast", 304, [Li, dt(BF16)], {}, [L]),
        ("ttnn.multiply", 305, [L, c], {}, [L]),
        ("ttnn.typecast", 307, [L, dt(BF16)], {}, [L]),
        ("ttnn.subtract", 309, [L, L], {"output_tensor": L}, [L]),
        ("ttnn.add", 313, [Li, Li], {}, [Li]),
        ("ttnn.typecast", 314, [Li, dt(BF16)], {}, [L]),
        ("ttnn.where", 316, [L, c, lit(1.0)], {}, [L]),
        ("ttnn.where", 317, [L, c, lit(1.0)], {}, [L]),
        ("ttnn.typecast", 320, [L, dt(BF16)], {}, [L]),
        ("ttnn.gt", 321, [L, lit(0)], {}, [L]),
        ("ttnn.where", 323, [L, L, L], {}, [L]),
        ("ttnn.multiply", 327, [L, L], {"output_tensor": L}, [L]),
        ("ttnn.reshape", 330, [L, lit([B, V])], {}, [L]),
    ]
    for op, ln, a, kw, o in seq:
        add(
            op,
            f"{PNF}:{ln}",
            rf,
            ph,
            mesh,
            a,
            kw,
            o,
            conf,
            note
            + " | Penalties1D.decode_forward; logits replicated (test from_torch w/o mapper), masks assumed replicated [B,V]",
        )


PCASES = [
    ((1, 1), 32768, "1x1-Mistral7B-v32768-b32-s128-no-pen"),
    ((1, 1), 128256, "1x1-Llama8B-v128256-b1-s125-no-pen"),
    ((1, 2), 32768, "1x2-Mistral7B-v32768-b32-s128-no-pen"),
    ((1, 2), 128256, "1x2-Llama1B-v128256-b1-s71-no-pen"),
    ((1, 8), 32000, "1x8-Mixtral8x7B-v32000-b1-s87-no-pen"),
    ((1, 8), 32768, "1x8-Mistral7B-v32768-b32-s128-no-pen"),
    ((1, 8), 128256, "1x8-Llama1B-v128256-b1-s71-no-pen"),
    ((1, 8), 151936, "1x8-Qwen3-32B-v151936-b32-s128-pen"),
    ((1, 8), 152064, "1x8-Qwen2.5-72B-v152064-b1-s65-no-pen"),
]
for mesh, V, cid in PCASES:
    penalties(
        mesh,
        V,
        f"{P}{PNT}::test_penalties1d_vs_reference[{cid}]",
        conf="inferred",
        note="test hardcodes B=32 regardless of case batch",
    )
for mesh in ((1, 1), (1, 2), (1, 8)):
    penalties(mesh, 1024, f"{P}{PNT}::test_penalties1d_changes_argmax[{mesh[0]}x{mesh[1]}]", conf="inferred")

# coarse (unresolved) records for histogram + logprobs paths
for mesh in ((1, 1), (1, 2), (1, 8)):
    m = f"{mesh[0]}x{mesh[1]}"
    rf = f"{P}{PNT}::TestPenalties1DDevice::test_init_prompt_penalties[{m}]"
    for op, ln in (
        ("ttnn.scatter_add", 502),
        ("ttnn.add", 507),
        ("ttnn.slice", 549),
        ("ttnn.gt", 559),
        ("ttnn.tilize", 566),
        ("ttnn.reshape", 515),
    ):
        add(
            op,
            f"{PNF}:{ln}",
            rf,
            "sampling",
            mesh,
            [expr("[max_batch(1|32), vocab_per_device] int32 histogram tensors (vocab 1024)")],
            {},
            [],
            "unresolved",
            "Penalties1D._token_bin_counts_and_mask histogram path; shapes not traced",
        )
    rf = f"{P}{SMT}::test_sampling1d_logprobs_topk[{m}]"
    for op, ln in (
        ("ttnn.max", 373),
        ("ttnn.to_layout", 385),
        ("ttnn.reshape", 390),
        ("ttnn.subtract", 400),
        ("ttnn.exp", 401),
        ("ttnn.sum", 404),
        ("ttnn.typecast", 447),
        ("ttnn.remainder", 450),
        ("ttnn.gather", 466),
        ("ttnn.div", 477),
        ("ttnn.eq_", 485),
        ("ttnn.multiply", 488),
    ):
        add(
            op,
            f"{P}src/tt_transformers/sampling/tt_log_probs.py:{ln}",
            rf,
            "sampling",
            mesh,
            [expr("LogProbsCalculator internals over [1,1,32,1024/n] logits")],
            {},
            [],
            "unresolved",
            "log-probs path (enable_log_probs=True); shapes not traced",
        )
    if mesh != (1, 1):
        add(
            "ttnn.all_gather",
            f"{P}src/tt_transformers/sampling/tt_log_probs.py:297",
            rf,
            "sampling",
            mesh,
            [expr("per-device max / sum-exp stats")],
            {},
            [],
            "unresolved",
            "log-probs stats gather",
            ccl=cclb(None, "Linear", 1, None, mesh[1]),
        )

# =============================================================== Galaxy: RMSNorm2D
R2F = SRC + "rmsnorm/rmsnorm_2d.py"
R2T = "tests/modules/rmsnorm/test_rmsnorm_2d.py"
CK_R2P = ck("HiFi2", False, False, False)
for mesh in ((4, 8), (8, 4)):
    R, C = mesh
    dim = 4096
    hpd = dim // C
    gr = (min(4, hpd // 32 // 8), 8)
    ncores = gr[0] * gr[1]
    dm = mem("WIDTH_SHARDED", "L1", sh(grid_of(gr[0], gr[1]), [32, hpd // ncores]))
    stm = mem("WIDTH_SHARDED", "L1", sh([0, 0, 0, 0], [32, 32 * C]))
    pc = cfg(
        "LayerNormShardedMultiCoreProgramConfig",
        compute_with_storage_grid_size=[gr[1], gr[0]],
        subblock_w=(hpd // ncores) // 32,
        block_h=1,
        block_w=(hpd // ncores) // 32,
        inplace=False,
    )
    w = T([1, 1, dim // 32 // C, 32], BF16, "ROW_MAJOR")
    for mode, b, s in (
        ("decode", 1, 1),
        ("decode", 32, 1),
        ("prefill", 1, 128),
        ("prefill", 1, 512),
        ("prefill", 2, 128),
        ("prefill", 4, 64),
    ):
        rf = f"{P}{R2T}::test_rmsnorm_2d_vs_reference[{mode}-b{b}_s{s}-{R}x{C}]"
        nt = "HF_MODEL=Llama-3.1-8B (dim 4096, eps 1e-5); input sharded on last dim across mesh cols"
        if mode == "decode":
            x = T([1, 1, b, hpd], m=dm)
            add(
                "ttnn.to_memory_config",
                f"{R2F}:174",
                rf,
                mode,
                mesh,
                [x],
                {"memory_config": M(dm)},
                [x],
                "resolved",
                nt + "; input already loaded with decode_input_memcfg",
            )
            st = T([1, 1, b, 32], m=mem("WIDTH_SHARDED", "L1"))
            add(
                "ttnn.rms_norm_pre_all_gather",
                f"{R2F}:177",
                rf,
                mode,
                mesh,
                [x],
                {"program_config": pc},
                [st],
                "inferred",
                nt + "; stats output shard spec inferred",
            )
            add(
                "ttnn.experimental.all_gather_async",
                f"{R2F}:181",
                rf,
                mode,
                mesh,
                [st],
                {
                    "persistent_output_buffer": lit(None),
                    "dim": lit(3),
                    "num_links": lit(1),
                    "cluster_axis": lit(1),
                    "topology": lit("Linear"),
                    "memory_config": M(stm),
                    "chunks_per_sync": lit(10),
                    "num_workers_per_link": lit(2),
                    "num_buffers_per_channel": lit(2),
                },
                [T([1, 1, b, 32 * C], m=stm)],
                "inferred",
                nt,
                ccl=cclb(1, "Linear", 1, 3, C),
            )
            add(
                "ttnn.rms_norm_post_all_gather",
                f"{R2F}:197",
                rf,
                mode,
                mesh,
                [x],
                {"epsilon": lit(1e-5), "weight": w, "program_config": pc, "stats": T([1, 1, b, 32 * C], m=stm)},
                [x],
                "resolved",
                nt,
            )
        else:
            x = T([b, 1, s, hpd])
            add(
                "ttnn.rms_norm_pre_all_gather",
                f"{R2F}:223",
                rf,
                mode,
                mesh,
                [x],
                {"compute_kernel_config": CK_R2P, "dtype": dt(BF16)},
                [T([b, 1, s, 32])],
                "resolved",
                nt,
            )
            add(
                "ttnn.reshape",
                f"{R2F}:230",
                rf,
                mode,
                mesh,
                [T([b, 1, s, 32]), lit([b, 1, s, 32])],
                {},
                [T([b, 1, s, 32])],
                "resolved",
                nt,
            )
            add(
                "ttnn.experimental.all_gather_async",
                f"{R2F}:234",
                rf,
                mode,
                mesh,
                [T([b, 1, s, 32])],
                {
                    "persistent_output_buffer": lit(None),
                    "dim": lit(3),
                    "num_links": lit(1),
                    "cluster_axis": lit(1),
                    "topology": lit("Linear"),
                    "memory_config": M(DRAM),
                    "chunks_per_sync": lit(10),
                    "num_workers_per_link": lit(2),
                    "num_buffers_per_channel": lit(2),
                },
                [T([b, 1, s, 32 * C])],
                "resolved",
                nt,
                ccl=cclb(1, "Linear", 1, 3, C),
            )
            add(
                "ttnn.rms_norm_post_all_gather",
                f"{R2F}:251",
                rf,
                mode,
                mesh,
                [x, T([b, 1, s, 32 * C])],
                {"epsilon": lit(1e-5), "weight": w, "compute_kernel_config": CK_R2P},
                [x],
                "resolved",
                nt,
            )

# =============================================================== Galaxy: MLP2D
M2F = SRC + "mlp/mlp_2d.py"
M2T = "tests/modules/mlp/test_mlp_2d.py"
for mesh in ((4, 8), (8, 4)):
    R, C = mesh
    dim, hid = 4096, 14336
    dc, hr = dim // C, hid // R
    w13 = T([dc, hr], BF8)
    w2 = T([hr, dc], BF8)
    # topology-bug fixture linear (function scoped; runs before each vs_reference case and the xfail test)
    rfs = [f"{P}{M2T}::test_mlp_2d_vs_reference[{m}-bf8b-bs1-default-hf-{R}x{C}]" for m in ("prefill-512", "decode-32")]
    if mesh == (8, 4):
        rfs.append(f"{P}{M2T}::test_ttnn_linear_2d_mesh_topology_bug[8x4]")
    add(
        "ttnn.linear",
        f"{P}{M2T}:258",
        rfs,
        "setup",
        mesh,
        [T([1, 1, 32, dc]), T([dc, hr])],
        {},
        [T([1, 1, 32, hr])],
        "resolved",
        "ttnn_linear_2d_mesh_has_topology_bug fixture: x dims (None,3), w dims (-1,-2); default pc",
    )
    for mode, S in (("prefill", 512), ("decode", 32)):
        rf = f"{P}{M2T}::test_mlp_2d_vs_reference[{mode}-{S}-bf8b-bs1-default-hf-{R}x{C}]"
        nt = "MLP2D Llama-3.1-8B; w1/w3 [dim/C, hidden/R], w2 [hidden/R, dim/C]; default (None) program configs"
        if mode == "decode":
            om = mem("WIDTH_SHARDED", "L1")
            x = T([1, 1, S, dc], BF8, m=L1)
            for ln in (307, 316):
                add(
                    "ttnn.linear",
                    f"{M2F}:{ln}",
                    rf,
                    mode,
                    mesh,
                    [x, w13],
                    {
                        "dtype": dt(BF8),
                        "core_grid": lit(None),
                        "compute_kernel_config": CK,
                        "program_config": lit(None),
                        "memory_config": M(om),
                    },
                    [T([1, 1, S, hr], BF8, m=om)],
                    "inferred",
                    nt + "; L1_WIDTH_SHARDED output w/o shard spec (auto)",
                )
            src_in = T([1, 1, S, hr], BF8, m=om)
        else:
            x = T([1, 1, S, dc], BF8)
            om = DRAM
            for ln in (405, 414):
                add(
                    "ttnn.linear",
                    f"{M2F}:{ln}",
                    rf,
                    mode,
                    mesh,
                    [x, w13],
                    {
                        "dtype": dt(BF8),
                        "core_grid": lit(None),
                        "compute_kernel_config": CK,
                        "program_config": lit(None),
                        "memory_config": M(DRAM),
                    },
                    [T([1, 1, S, hr], BF8)],
                    "resolved",
                    nt,
                )
            src_in = T([1, 1, S, hr], BF8)
        rs1 = T([1, 1, S, hr // C], BF8, m=om)
        add(
            "ttnn.experimental.reduce_scatter_minimal_async",
            f"{M2F}:261",
            rf,
            mode,
            mesh,
            [src_in],
            {
                "persistent_output_buffers": lit(None),
                "dim": lit(3),
                "num_links": lit(1),
                "cluster_axis": lit(1),
                "memory_config": lit(None),
                "intermediate_memory_config": M(DRAM),
                "topology": lit("Linear"),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [rs1],
            "inferred",
            nt + "; x2 (w1,w3); memory_config None -> output follows input",
            ccl=cclb(1, "Linear", 1, 3, C),
            count="x2 (w1_out, w3_out)",
        )
        add(
            "ttnn.multiply",
            f"{M2F}:{334 if mode == 'decode' else 432}",
            rf,
            mode,
            mesh,
            [rs1, rs1],
            {"input_tensor_a_activations": acts("SILU"), "dtype": dt(BF8), "memory_config": M(om)},
            [rs1],
            "inferred",
            nt + "; ttnn.mul with SiLU",
        )
        g = T([1, 1, S, hr], BF8, m=om)
        add(
            "ttnn.experimental.all_gather_async",
            f"{M2F}:281",
            rf,
            mode,
            mesh,
            [rs1],
            {
                "persistent_output_buffer": lit(None),
                "dim": lit(3),
                "num_links": lit(2),
                "cluster_axis": lit(1),
                "topology": lit("Linear"),
                "memory_config": M(om),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [g],
            "inferred",
            nt,
            ccl=cclb(1, "Linear", 2, 3, C),
        )
        if mode == "decode":
            add(
                "ttnn.to_memory_config",
                f"{M2F}:347",
                rf,
                mode,
                mesh,
                [g, M(L1)],
                {},
                [T([1, 1, S, hr], BF8, m=L1)],
                "inferred",
                nt,
            )
            g = T([1, 1, S, hr], BF8, m=L1)
        o2 = T([1, 1, S, dc], BF8, m=om)
        add(
            "ttnn.linear",
            f"{M2F}:{350 if mode == 'decode' else 448}",
            rf,
            mode,
            mesh,
            [g, w2],
            {
                "compute_kernel_config": CK,
                "dtype": dt(BF8),
                "program_config": lit(None),
                "memory_config": M(om),
                "core_grid": lit(None),
            },
            [o2],
            "inferred" if mode == "decode" else "resolved",
            nt,
        )
        if mode == "prefill":
            add("ttnn.to_memory_config", f"{M2F}:213", rf, mode, mesh, [o2, M(DRAM)], {}, [o2], "resolved", nt)
        rs2 = T([1, 1, S, dc // R], BF8, m=om)
        add(
            "ttnn.experimental.reduce_scatter_minimal_async",
            f"{M2F}:220",
            rf,
            mode,
            mesh,
            [o2],
            {
                "persistent_output_buffers": lit(None),
                "dim": lit(3),
                "num_links": lit(1),
                "cluster_axis": lit(0),
                "memory_config": M(om),
                "intermediate_memory_config": M(DRAM),
                "topology": lit("Linear"),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [rs2],
            "inferred",
            nt + "; _all_reduce_tg axis 0 (RS+AG)",
            ccl=cclb(0, "Linear", 1, 3, R),
        )
        add(
            "ttnn.experimental.all_gather_async",
            f"{M2F}:236",
            rf,
            mode,
            mesh,
            [rs2],
            {
                "persistent_output_buffer": lit(None),
                "dim": lit(3),
                "num_links": lit(2),
                "cluster_axis": lit(0),
                "topology": lit("Linear"),
                "memory_config": M(om),
                "chunks_per_sync": lit(10),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
            },
            [o2],
            "inferred",
            nt,
            ccl=cclb(0, "Linear", 2, 3, R),
        )
        add(
            "ttnn.reshape",
            f"{M2F}:251",
            rf,
            mode,
            mesh,
            [o2, lit([1, 1, S, dc])],
            {},
            [o2],
            "resolved",
            nt,
            count="x2 (all-reduce restore + final flatten)",
        )

# =============================================================== emit
records = []
for r in RECS.values():
    out = OrderedDict()
    out["op"] = r["op"]
    out["source"] = "; ".join(r["_src"])
    out["reached_from"] = r["reached_from"]
    out["models"] = r["models"]
    out["phase"] = r["phase"]
    out["mesh"] = r["mesh"]
    out["multi_device"] = r["multi_device"]
    out["args"] = r["args"]
    out["kwargs"] = r["kwargs"]
    out["outs"] = r["outs"]
    if r["_count"]:
        out["count_hint"] = "; ".join(r["_count"])
    out["confidence"] = r["confidence"]
    out["notes"] = " | ".join(n.strip(" |") for n in r["_notes"] if n.strip(" |"))
    if "ccl" in r:
        out["ccl"] = r["ccl"]
    records.append(out)

skipped = [
    {"op": "ttnn.generic_op", "source": "n/a", "reason": "not reached by any scoped tt-transformers module test"},
    {
        "op": "ttnn.experimental.rotary_embedding_llama_fused_qk / ttnn.experimental.paged_fused_update_cache",
        "source": SRC + "attention/attention_1d.py:1109,1140",
        "reason": "use_qk_fused defaults False; no scoped test enables it",
    },
    {
        "op": "ttnn.experimental.minimal_matmul (attention qkv/wo)",
        "source": SRC + "attention/attention_1d.py:499,691",
        "reason": "minimal-matmul attention opt-in not set by any non-slow scoped case",
    },
    {
        "op": "ttnn.slice (lm_head)",
        "source": SRC + "lm_head/lm_head_1d.py:157",
        "reason": "logical split width == physical width in all scoped cases",
    },
    {
        "op": "ttnn.multiply (embedding scale)",
        "source": SRC + "embedding/embedding_1d.py:148",
        "reason": "embed_scale == 1 for all scoped cases",
    },
    {
        "op": "ttnn.sharded_to_interleaved (rmsnorm decode)",
        "source": SRC + "rmsnorm/rmsnorm_1d.py:218",
        "reason": "decode_out_sharded True in all sharded decode cases",
    },
    {
        "op": "trace ops (begin/end_trace_capture, execute_trace, release_trace)",
        "source": TST + "sampling/test_sampling_1d.py:1673-1684",
        "reason": "trace control, not compute ops",
    },
    {
        "op": "BH / from_model_args / retired / host-only tests",
        "source": "tests/modules/*",
        "reason": "skipped by pytest.skip or require_blackhole_mesh_device (MESH_DEVICE unset); test_params.py is all @host",
    },
]

notes = (
    "Fork C: tt-transformers (TTTv2) module tests via run_tt_transformers_tests.sh -m 'not slow'. "
    "Slow is applied only via pytest.param marks; conftest deselects items whose ttnn_mesh_device != mesh_shape. "
    "HF_MODEL is ignored by all 1D tests (cases hardcode models); rmsnorm_2d/mlp_2d use it (Llama-3.1-8B). "
    "Meshes: wh_llmbox T3K submeshes [1,1],[1,2],[1,4],[1,8] (1x8 Ring, else Linear; 1 link); "
    "wh_galaxy_perf [4,8] and [8,4] (Linear, cluster_axis 1 for norm/mlp scatter, axis 0 for mlp all-reduce). "
    "Coverage per file: mlp_1d = 16 non-slow vs_reference ids (1B/8B/11B/70B/90B/phi-4/Qwen3-32B/Qwen2.5-7B/DS-14B) + WH common (1x1 dim1280, x4) + prefill_override; "
    "BH/from_model_args/host deselected/skipped; rest slow. "
    "rmsnorm_1d = 19 non-slow ids + 2 WH common; multi-device prefill auto-distributes except 1x4. "
    "rope_1d = 5 decode ids + prefill on 1x1/1x2/1x8 + dispatch/bounds tests. "
    "lm_head_1d = 4 ids + WH common. embedding_1d = 9 ids + ttnn-tensor-input. "
    "attention_1d = 1B(1x1)/8B(1x2,1x8)/11B(1x2) prefill-128/decode-32/prefill-8192 x std/paged/chunked, "
    "transition (1B, 3 meshes x paged/nonpaged), WH gates (8B geometry), sliding window (3); Qwen2.5-7B decode skipped (#45980). "
    "sampling_1d = 9 collected ids (topk1 path), vocab-1024 device tests, Qwen padded-tail, isolation, topk_correctness widths, trace. "
    "penalties_1d = 9 non-slow ids (+ changes_argmax); histogram/logprobs paths recorded coarsely as unresolved. "
    "test_params.py: host-only, no device ops. "
    "Galaxy: rmsnorm_2d (6 cases x 2 meshes), mlp_2d (prefill-512/decode-32 x 2 meshes + topology-bug fixture linear). "
    "Confidence: 'resolved' = shapes/configs computed from code with test-hardcoded or 8B/1B dims; 'inferred' = HF dims from memory "
    "(phi-4, Qwen*, DeepSeek, Mistral, Mixtral, 70B/90B), output shard specs of sharded ops, test-helper table lengths; "
    "'unresolved' = log-probs + penalty histogram internals. WH compute grid 8x8, DRAM 12 banks assumed."
)

json.dump(
    {"cluster": "ttt_compat_common", "records": records, "skipped": skipped, "notes": notes}, open(OUT, "w"), indent=1
)
from collections import Counter

print(len(records), "records;", len(set(r["op"] for r in records)), "distinct ops")
print(Counter(r["confidence"] for r in records))
print(Counter(tuple(r["mesh"]["shape"]) for r in records))
