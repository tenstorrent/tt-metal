# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}


def T(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": dict(mem)}


def RM(shape, dtype="BFLOAT16", mem=DRAM):
    return T(shape, dtype, "ROW_MAJOR", mem)


def M(mem=DRAM):
    d = dict(mem)
    d["k"] = "mem"
    return d


def L(v):
    return {"k": "lit", "v": v}


def D(v):
    return {"k": "dtype", "v": v}


def LAY(v):
    return {"k": "layout", "v": v}


def SL(*v):
    return {"k": "slices", "v": [list(x) for x in v]}


def E(v):
    return {"k": "expr", "v": v}


def ACTS(*v):
    return {"k": "acts", "v": list(v)}


def TL(*ts):
    return {"k": "tlist", "v": list(ts)}


def CFG(kind, **fields):
    return {"k": "cfg", "kind": kind, "fields": fields}


SDPA_KCFG = CFG(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
)
NORM_PRECISE = CFG(
    "ComputeKernelConfig(init_device_compute_kernel_config, BH)",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
UP_SPANS = ACTS("CLAMP_TSS(-7.0,7.0)", "ADD_UNARY_SFPU(1.0)")
GATE_SPANS = ACTS("CLAMP_TSS(-1e30,7.0)", "MUL_UNARY_SFPU(1.702)", "SILU", "MUL_UNARY_SFPU(1/1.702)")

RECS = []


def rec(
    op,
    source,
    reached,
    args,
    kwargs=None,
    outs=None,
    phase="prefill",
    mesh=(1, 1),
    skus=("bh_p150",),
    conf="resolved",
    notes="",
    ccl=None,
    count_hint=None,
):
    r = {
        "op": op,
        "source": source,
        "reached_from": list(reached),
        "models": ["minimax-m3"],
        "phase": phase,
        "mesh": {"shape": list(mesh), "skus": list(skus)},
        "multi_device": ccl is not None,
        "args": args,
        "kwargs": kwargs or {},
        "outs": outs or [],
        "confidence": conf,
        "notes": notes,
    }
    if ccl is not None:
        r["ccl"] = ccl
    if count_hint:
        r["count_hint"] = count_hint
    RECS.append(r)


def merge(recs):
    out = {}
    order = []
    for r in recs:
        key = json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]["shape"]], sort_keys=True)
        if key not in out:
            out[key] = json.loads(json.dumps(r))
            order.append(key)
            continue
        m = out[key]
        for s in r["source"].split("; "):
            if s not in m["source"].split("; "):
                m["source"] += "; " + s
        for x in r["reached_from"]:
            if x not in m["reached_from"]:
                m["reached_from"].append(x)
        for s in r["mesh"]["skus"]:
            if s not in m["mesh"]["skus"]:
                m["mesh"]["skus"].append(s)
        if r["notes"] and r["notes"] not in m["notes"]:
            m["notes"] = (m["notes"] + " | " + r["notes"]).strip(" |")
        rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
        if rank[r["confidence"]] > rank[m["confidence"]]:
            m["confidence"] = r["confidence"]
        if r["phase"] not in m["phase"].split("/"):
            m["phase"] += "/" + r["phase"]
    return [out[k] for k in order]
