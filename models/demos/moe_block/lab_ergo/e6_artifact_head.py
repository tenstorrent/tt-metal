"""The MoE Block Timeline artifact's head speed of light (its schedule() and head ops, ported verbatim from the artifact's
script: lanes tp / sp / dram / math / lat, streamed "ss" / "last" / "gather" dependencies, shard arrival fractions),
with Ergo's shared expert non-gated (up: Is / TP columns, not 2 Is / TP). python3 e6_artifact_head.py [T ...]"""
import sys

CORES, CLK, FPC, LINK, PLANES, HOP = 120, 1.35e3, 4096, 25e3, 2, 0.65
FID = dict(LoFi=1, HiFi2=2, HiFi3=3, HiFi4=4)
BPE = dict(bf16=2, fp32=4, bf8=1.0625, bf4=0.5625)


def math_us(flop, fid):
    return flop * FID[fid] / (CORES * FPC * CLK)


def ag_load(n, wrap):
    return 0 if n <= 1 else ((n - 1) / 2 if wrap and n > 2 else n - 1)


def link_us(shards, shard_bytes):
    return shards * shard_bytes / (PLANES * LINK)


def arrivals(n, wrap):
    if n <= 1:
        return []
    if not wrap or n == 2:
        return [(k + 1) / (n - 1) for k in range(n - 1)]
    half, out = (n - 1) / 2, []
    for d in range(1, n // 2 + 1):
        f = min(1, d / half)
        out.append(f)
        if d < n - d:
            out.append(f)
    return out[: n - 1]


def op(id_, uses, deps=(), **info):
    lane, dur = None, 0.0
    for ln, u in uses.items():
        if u > dur or lane is None:
            lane, dur = ln, u
    return dict(id=id_, lane=lane, dur=dur, uses=uses, deps=list(deps), **info)


def schedule(ops, t0=0.0):
    free, done, joint = {}, {}, set()
    for o in ops:
        if o["id"] in joint:
            continue
        gdep = next((d for d in o["deps"] if d[1] == "gather"), None)
        if gdep and gdep[0] in done:
            d = done[gdep[0]]
            group = [x for x in ops if x["lane"] == o["lane"] and any(k == "gather" and i == gdep[0] for i, k in x["deps"])]
            t = max(t0, free.get(o["lane"], t0))
            pieces = []
            for x in group:
                w = x["dur"] / (len(x["arrive"]) + 1)
                pieces.append((t, ops.index(x), x, w))
                for f in x["arrive"]:
                    pieces.append((d["t0"] + f * (d["t1"] - d["t0"]), ops.index(x), x, w))
            pieces.sort(key=lambda p: (p[0], p[1]))
            for x in group:
                x["t0"] = None
                joint.add(x["id"])
            for r, _, x, w in pieces:
                t = max(t, r)
                if x["t0"] is None:
                    x["t0"] = t
                x["lastStart"] = t
                t += w
                x["t1"] = t
            for x in group:
                done[x["id"]] = x
            free[o["lane"]] = t
            continue
        s, min_end, pieces = max(t0, free.get(o["lane"], t0)), 0.0, None
        for i, kind in o["deps"]:
            d = done.get(i)
            if d is None:
                continue
            if kind == "ss":
                s, min_end = max(s, d["t0"]), max(min_end, d["t1"])
            elif kind == "last":
                s, min_end = max(s, d.get("lastStart", d["t0"])), max(min_end, d["t1"])
            elif kind == "gather":
                n = len(o["arrive"]) + 1
                w = o["dur"] / n
                pieces = sorted([s] + [d["t0"] + f * (d["t1"] - d["t0"]) for f in o["arrive"]])
                pieces = [(r, w) for r in pieces]
            else:
                s = max(s, d["t1"])
        if pieces:
            t = last = s
            for r, w in pieces:
                t = max(t, r)
                last = t
                t += w
            e = max(t, min_end)
            o["lastStart"] = last
        else:
            e = max(s + o["dur"], min_end)
        o["t0"], o["t1"] = s, e
        done[o["id"]] = o
        free[o["lane"]] = e if pieces else s + o["dur"]
    end = max([t0] + [x["t1"] for x in ops])
    demand = {}
    for x in ops:
        for ln, u in x["uses"].items():
            demand[ln] = demand.get(ln, 0) + u
    span = max([end - t0] + list(demand.values()))
    return span, ops


def head_sol(E, K, H, Is, SP, TP, wsp, wtp, T, gated=False, dram_gbs=512, fid_router="HiFi3", fid_se="HiFi2"):
    q, o = T / SP, T / (SP * TP)
    dram = dram_gbs * 1e3
    LAT = lambda us: {"lat": us}  # noqa: E731
    arr = arrivals(TP, wtp)
    x_shard = q * (H / TP) * BPE["bf16"]
    ops = [op("xag", {"tp": link_us(ag_load(TP, wtp), x_shard)})]
    ops.append(op("rlog", {"math": math_us(2 * q * (H / TP) * E, fid_router), "dram": (H / TP) * E * 2 / dram}))
    ops.append(op("lrs", {"tp": link_us(ag_load(TP, wtp), o * E * 4)}, [("rlog", "ss")]))
    ops.append(op("topk", LAT(1 + o * E / 2e5), [("lrs", "fs")]))
    diam_tp, diam_sp = (TP // 2 if wtp else TP - 1), (SP // 2 if wsp else SP - 1)
    rb = o * K * 8
    ops.append(op("rx", {"lat": (diam_tp + diam_sp) * HOP + link_us(ag_load(TP, wtp), rb) + link_us(ag_load(SP, wsp), rb * TP)},
                  [("topk", "fs")]))
    ops.append(op("plan", LAT(2 + T * K / 4e5), [("rx", "fs")]))
    gu = 2 if gated else 1
    ops.append(op("segu", {"math": math_us(2 * q * H * (gu * Is / TP), fid_se), "dram": H * (gu * Is / TP) * BPE["bf8"] / dram},
                  [("xag", "gather")], arrive=arr))
    ops.append(op("sedn", {"math": math_us(2 * q * (Is / TP) * H, fid_se), "dram": (Is / TP) * H * BPE["bf8"] / dram},
                  [("segu", "last")]))
    ops.append(op("sers", {"tp": link_us(ag_load(TP, wtp), q * (H / TP) * BPE["bf16"])}, [("sedn", "ss")]))
    order = ["xag", "rlog", "lrs", "topk", "rx", "plan", "segu", "sedn", "sers"]
    span, done = schedule([next(x for x in ops if x["id"] == i) for i in order])
    return span, {x["id"]: (round(x["t0"], 1), round(x["t1"], 1)) for x in done}


if __name__ == "__main__":
    for T in [int(t) for t in (sys.argv[1:] or ["640", "1280", "2560"])]:
        for name, p in (("Ergo-64 (non-gated SE)", dict(E=64, K=8, H=8192, Is=8192, gated=False)),
                        ("GLM-5.3-64", dict(E=64, K=8, H=6144, Is=2048, gated=True))):
            span, t = head_sol(p["E"], p["K"], p["H"], p["Is"], 1, 4, False, True, T, gated=p["gated"])
            print(f"{name:24} QB 1x4 T {T:5}: head SOL {span:7.1f} us   {t}")
