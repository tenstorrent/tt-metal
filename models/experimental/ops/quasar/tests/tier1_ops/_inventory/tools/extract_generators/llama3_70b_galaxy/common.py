# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math

RECS = []
SKIPPED = []

# ---------------------------------------------------------------- grids
SCG = [(1, 0, 3, 9), (5, 0, 6, 9)]  # sub_core_grids (WH galaxy llama/qwen)
SCG_BH = [(1, 0, 3, 7), (5, 0, 6, 7)]  # qwen BH: sub_core_max_y = 7 (inferred same x ranges)
RING24 = [
    (6, 6),
    (6, 7),
    (6, 9),
    (6, 0),
    (6, 1),
    (6, 2),
    (6, 4),
    (6, 5),
    (5, 5),
    (5, 6),
    (5, 7),
    (5, 9),
    (5, 0),
    (5, 1),
    (5, 2),
    (5, 4),
    (1, 4),
    (1, 5),
    (1, 9),
    (1, 0),
    (2, 0),
    (2, 4),
    (2, 5),
    (2, 9),
]
PF_RECV = [
    (1, 9),
    (2, 9),
    (1, 0),
    (2, 0),
    (1, 4),
    (2, 4),
    (1, 5),
    (2, 5),
    (5, 0),
    (6, 0),
    (5, 9),
    (6, 9),
    (5, 1),
    (6, 1),
    (5, 7),
    (6, 7),
    (5, 6),
    (6, 6),
    (5, 2),
    (6, 2),
    (5, 4),
    (6, 4),
    (5, 5),
    (6, 5),
]
RING24_BH = [(x, y) for y in range(8) for x in (1, 2, 3)]
PF_RECV_BH = RING24_BH
LM32 = [(1, y) for y in range(10)] + [(2, y) for y in range(10)] + [(3, y) for y in range(10)] + [(5, 0), (5, 1)]
LM32_BH = [(x, y) for x in (1, 2, 3) for y in range(8)] + [(5, y) for y in range(8)]
DRAM12 = [(0, 0, 11, 0)]
DRAM8 = [(0, 0, 7, 0)]


def pts(points):
    return [[x, y, x, y] for x, y in points]


def rect(*rs):
    return [list(r) for r in rs]


def subcores(n, row_wise=True, ranges=SCG, start=(1, 0)):
    """num_cores_to_corerangeset_in_subcoregrids: assumed to walk each sub-grid range in order."""
    out = []
    for x0, y0, x1, y1 in ranges:
        if row_wise:
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    out.append((x, y))
        else:
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    out.append((x, y))
    out = out[:n]
    # compress consecutive x runs on same y
    res = []
    for x, y in out:
        if res and res[-1][1] == y and res[-1][3] == y and res[-1][2] == x - 1:
            res[-1][2] = x
        else:
            res.append([x, y, x, y])
    return res


# ---------------------------------------------------------------- encoders
def mem(layout="INTERLEAVED", buffer="DRAM", grid=None, shape=None, orient="ROW_MAJOR"):
    m = {"layout": layout, "buffer": buffer, "shard": None}
    if grid is not None:
        m["shard"] = {"grid": grid, "shape": list(shape), "orientation": orient}
    return m


DRAM = mem()
L1 = mem("INTERLEAVED", "L1")


def W(grid, shape, buffer="L1"):
    return mem("WIDTH_SHARDED", buffer, grid, shape)


def H(grid, shape, buffer="L1"):
    return mem("HEIGHT_SHARDED", buffer, grid, shape)


def B(grid, shape, buffer="L1"):
    return mem("BLOCK_SHARDED", buffer, grid, shape)


def T(shape, dtype="BFLOAT16", m=DRAM, layout="TILE"):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": m}


def TL(*ts):
    return {"k": "tlist", "v": list(ts)}


def MEM(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def CFG(kind, **fields):
    return {"k": "cfg", "kind": kind, "fields": fields}


def LIT(v):
    return {"k": "lit", "v": v}


def DT(v):
    return {"k": "dtype", "v": v}


def LAY(v):
    return {"k": "layout", "v": v}


def ACTS(*v):
    return {"k": "acts", "v": list(v)}


def EXPR(v):
    return {"k": "expr", "v": v}


def WHCK(fid, approx, fp32, l1acc, dst_full_sync=None):
    f = dict(math_fidelity=fid, math_approx_mode=approx, fp32_dest_acc_en=fp32, packer_l1_acc=l1acc)
    if dst_full_sync is not None:
        f["dst_full_sync_en"] = dst_full_sync
    return CFG("WormholeComputeKernelConfig", **f)


def rec(
    op,
    source,
    reached,
    models,
    phase,
    mesh,
    args,
    kwargs=None,
    outs=None,
    conf="resolved",
    notes="",
    count=None,
    multi_device=False,
    ccl=None,
):
    r = {
        "op": op,
        "source": source,
        "reached_from": list(reached),
        "models": list(models),
        "phase": phase,
        "mesh": mesh,
        "multi_device": multi_device,
    }
    if multi_device:
        r["ccl"] = ccl
    r["args"] = args
    r["kwargs"] = kwargs or {}
    r["outs"] = outs or []
    if count:
        r["count_hint"] = count
    r["confidence"] = conf
    r["notes"] = notes
    RECS.append(r)
    return r


def ccl(axis, topo, links, dim, ring):
    return {"cluster_axis": axis, "topology": topo, "num_links": links, "dim": dim, "ring_size": ring}


def merge(records):
    out = {}
    order = []
    for r in records:
        key = json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]], sort_keys=True)
        if key not in out:
            out[key] = r
            order.append(key)
        else:
            o = out[key]
            for s in r["source"].split("; "):
                if s not in o["source"].split("; "):
                    o["source"] += "; " + s
            for x in r["reached_from"]:
                if x not in o["reached_from"]:
                    o["reached_from"].append(x)
            for x in r["models"]:
                if x not in o["models"]:
                    o["models"].append(x)
            if r["phase"] not in o["phase"].split("/"):
                o["phase"] += "/" + r["phase"]
            if r["notes"] and r["notes"] not in o["notes"]:
                o["notes"] += " | " + r["notes"]
            rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
            if rank[r["confidence"]] > rank[o["confidence"]]:
                o["confidence"] = r["confidence"]
    return [out[k] for k in order]


# ---------------------------------------------------------------- program config helpers
def num_to_coregrid(x):
    if x % 8 == 0:
        return (8, x // 8)
    if x == 12:
        return (6, 2)
    if x == 20:
        return (5, 4)


def ring_cfg(M, K, N, cores=24, prefetch=True, untilize_out=False, lm_head=False, hop=(3, 6), receivers=None):
    in0_block_w = K // cores // 32
    out_block_h = M // 32
    out_block_w = N // cores // 32
    sw = 8
    while out_block_w % sw:
        sw -= 1
    g = num_to_coregrid(cores)
    f = dict(
        compute_with_storage_grid_size=list(g),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=sw,
        per_core_M=out_block_h,
        per_core_N=out_block_w,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
        gather_in0=True,
        hop_cores=pts([hop]) if (prefetch or lm_head) else [],
    )
    if not lm_head:
        f["num_global_cb_receivers"] = receivers if receivers else (2 if prefetch else 1)
        f["untilize_out"] = untilize_out
    return CFG("MatmulMultiCoreReuseMultiCast1DProgramConfig", **f)


def mm1d_cfg(m, k, n, grid, overwrite_per_core_k=None, fp32=False):
    gx, gy = grid
    if n // 32 // (gx * gy) < 1:
        gy = n // 32 // gx
    ncores = gx * gy
    pm = m // 32
    pk = math.ceil(k / 32 / ncores)
    pn = math.ceil(n / 32 / ncores)
    mx = 4 if fp32 else 8
    sw = max(i for i in range(1, mx + 1) if pn % i == 0)
    sh = max(i for i in range(1, mx + 1) if pm % i == 0 and i * sw <= mx)
    if overwrite_per_core_k is not None:
        pk = overwrite_per_core_k
    return CFG(
        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
        compute_with_storage_grid_size=[gx, gy],
        in0_block_w=pk,
        out_subblock_h=sh,
        out_subblock_w=sw,
        per_core_M=pm,
        per_core_N=pn,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def mm2d_cfg(grid, in0_block_w, sh, sw, pm, pn, fuse_batch, out_block_h=None, out_block_w=None):
    f = dict(compute_with_storage_grid_size=list(grid), in0_block_w=in0_block_w, out_subblock_h=sh, out_subblock_w=sw)
    if out_block_h is not None:
        f["out_block_h"] = out_block_h
        f["out_block_w"] = out_block_w
    f.update(per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, fuse_batch=fuse_batch)
    return CFG("MatmulMultiCoreReuseMultiCastProgramConfig", **f)


def minimal_cfg(M, K, N, sh, sw, grid):
    return CFG(
        "MinimalMatmulConfig",
        M_block_size=M,
        K_block_size=K,
        N_block_size=N,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=list(grid),
    )


def sdpa_cfg(grid, q, k, approx=True, sub=None):
    f = dict(compute_with_storage_grid_size=list(grid), exp_approx_mode=approx, q_chunk_size=q, k_chunk_size=k)
    if sub is not None:
        f["sub_core_grids"] = sub
    return CFG("SDPAProgramConfig", **f)


def ln_cfg(grid, sw, bh, bw):
    return CFG(
        "LayerNormShardedMultiCoreProgramConfig",
        compute_with_storage_grid_size=list(grid),
        subblock_w=sw,
        block_h=bh,
        block_w=bw,
        inplace=False,
    )
