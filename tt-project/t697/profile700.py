#!/usr/bin/env python3
"""t700: coverage, per-stage device time and top ops from the streaming profiler's ops CSV (blx06 job 702).

Usage: python3 -I profile700.py <ops.csv> <gen_seed0.json> <names.pkl> [section ...]
Sections: coverage stages timeline top host (default: all). Prints summaries only.
"""
import json
import sys

import numpy as np
import pandas as pd

DUR = "DEVICE KERNEL DURATION [ns]"
pd.set_option("display.width", 250, "display.max_colwidth", 110, "display.max_rows", 200)


def load(ops_csv, gen_json, names_pkl):
    df = pd.read_csv(ops_csv)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"DEVICE ID": "dev", "GLOBAL CALL COUNT": "gcc", DUR: "dur"})
    gen = json.load(open(gen_json))
    names = pd.read_pickle(names_pkl).set_index("gcc")
    stages = [(k, v["op0"], v["op1"]) for k, v in gen["sections"].items() if k != "denoising"]
    stages += [(f"step{s['step']}", s["op0"], s["op1"]) for s in gen["steps"]]
    stages.sort(key=lambda s: s[1])
    walls = {k: v["s"] for k, v in gen["sections"].items()}
    walls.update({f"step{s['step']}": s["s"] for s in gen["steps"]})
    return df, gen, names, stages, walls


def stage_of(gcc, stages):
    out = np.full(len(gcc), "", dtype=object)
    for name, a, b in stages:
        out[(gcc >= a) & (gcc < b)] = name
    return out


def coverage(df, gen, names, stages, walls):
    print("== coverage ==")
    print("rows", len(df), "devices", df.dev.nunique(), "EXECUTION values", df.EXECUTION.value_counts().to_dict())
    dup = df.duplicated(["dev", "gcc"], keep=False)
    print("rows sharing (dev, gcc) with another row:", int(dup.sum()), "; distinct (dev, gcc):", len(df.drop_duplicates(["dev", "gcc"])))
    for tag, a, b in (("warm0", 1, gen["op0"]), ("seed0", gen["op0"], gen["op1"])):
        d = df[(df.gcc >= a) & (df.gcc < b)].drop_duplicates(["dev", "gcc"])
        ndev = d.groupby("gcc").dev.nunique().reindex(range(a, b), fill_value=0)
        print(f"{tag}: ops {b - a}; on all 32 devices {int((ndev == 32).sum())}; on 1-31 {int(((ndev > 0) & (ndev < 32)).sum())};"
              f" on none {int((ndev == 0).sum())}; per-device distinct ops min {d.groupby('dev').gcc.nunique().min()} max {d.groupby('dev').gcc.nunique().max()}")
    a, b = gen["op0"], gen["op1"]
    d = df[(df.gcc >= a) & (df.gcc < b)].drop_duplicates(["dev", "gcc"])
    ndev = d.groupby("gcc").dev.nunique().reindex(range(a, b), fill_value=0)
    t = pd.DataFrame({"ndev": ndev, "name": names.name.reindex(ndev.index), "stage": stage_of(ndev.index.values, stages)})
    t["state"] = np.where(t.ndev == 32, "full", np.where(t.ndev == 0, "none", "part"))
    print("\nseed0 ops per stage by coverage:")
    print(t.groupby(["stage", "state"], sort=False).size().unstack(fill_value=0).reindex([s[0] for s in stages]))
    print("\nseed0 ops per name by coverage (all stages):")
    c = t.groupby(["name", "state"]).size().unstack(fill_value=0)
    print(c.sort_values("none", ascending=False) if "none" in c else f"every op name fully covered ({len(c)} names)")
    w = df[df.gcc < gen["op0"]].drop_duplicates(["dev", "gcc"]).groupby("gcc").dev.nunique().reindex(range(1, gen["op0"]), fill_value=0)
    lost = w[w < 32]
    print("warm0 ops not on all 32 devices: first", int(lost.index.min()), "last", int(lost.index.max()), "; share of ops", round(len(lost) / len(w), 3))
    ex = df[df.EXECUTION > 0].gcc
    print("EXECUTION>0 rows:", len(ex), "names:", names.name.reindex(ex.unique()).value_counts().head(6).to_dict())
    part = t[t.state == "part"]
    if len(part):
        print("\npartly covered ops: ndev distribution", part.ndev.value_counts().sort_index().to_dict())
    miss = t[t.state == "none"]
    if len(miss):
        runs = (miss.index.to_series().diff() != 1).cumsum()
        rl = miss.groupby(runs).size()
        print("ops on no device: runs", len(rl), "run length min/median/max", int(rl.min()), float(rl.median()), int(rl.max()))


def per_op(df, a, b):
    """One row per op: mean and max kernel duration over the devices that reported it."""
    d = df[(df.gcc >= a) & (df.gcc < b)]
    d = d.groupby(["dev", "gcc"], as_index=False).dur.sum()  # several EXECUTION rows of one op add up
    return d.groupby("gcc").dur.agg(mean="mean", max="max", ndev="count")


def stages_sec(df, gen, names, stages, walls):
    print("\n== per-stage device time, seed0 (steady clip) ==")
    print("device time = kernel duration summed over the stage's ops; mean over devices and the slowest device per op")
    rows = []
    for name, a, b in stages:
        o = per_op(df, a, b)
        d = df[(df.gcc >= a) & (df.gcc < b)].groupby(["dev", "gcc"], as_index=False).dur.sum()
        perdev = d.groupby("dev").dur.sum() / 1e9
        wall = walls.get(name, float("nan"))
        rows.append({"stage": name, "ops": b - a, "ops_seen": len(o), "wall_s": wall, "dev_mean_s": o["mean"].sum() / 1e9,
                     "dev_maxop_s": o["max"].sum() / 1e9, "busiest_dev_s": perdev.max(), "idlest_dev_s": perdev.min()})
    t = pd.DataFrame(rows)
    t["gap_s"] = t.wall_s - t.dev_maxop_s
    t["dev_share"] = (t.dev_maxop_s / t.wall_s).round(3)
    print(t.round(3).to_string(index=False))
    tot = t[["wall_s", "dev_mean_s", "dev_maxop_s"]].sum()
    print("total: wall", round(tot.wall_s, 3), "device mean", round(tot.dev_mean_s, 3), "device max-op", round(tot.dev_maxop_s, 3))


def timeline(df, gen, names, stages, walls):
    """Per device: kernel busy time, and the gaps between one op's last kernel end and the next op's first start."""
    print("\n== device timeline per stage, seed0 (cycles are each chip's own clock; ns per cycle fitted per device) ==")
    d = df[(df.gcc >= gen["op0"]) & (df.gcc < gen["op1"])].copy()
    d["cyc"] = d["DEVICE KERNEL END CYCLE"] - d["DEVICE KERNEL START CYCLE"]
    ok = d[(d.cyc > 100000) & (d.dur > 0)]
    f = (ok.dur / ok.cyc).groupby(ok.dev).median()
    print("ns per cycle per device: min", round(f.min(), 5), "median", round(f.median(), 5), "max", round(f.max(), 5))
    d["f"] = d.dev.map(f)
    d["t0"] = d["DEVICE KERNEL START CYCLE"] * d.f
    d["t1"] = d["DEVICE KERNEL END CYCLE"] * d.f
    d = d.sort_values(["dev", "t0"])
    d["gap"] = d.groupby("dev").t0.shift(-1) - d.t1  # idle time after this op, before the next op's kernels start
    d["stage"] = stage_of(d.gcc.values, stages)
    d["name"] = names.name.reindex(d.gcc.values).values
    rows = []
    for name, a, b in stages:
        s = d[d.stage == name]
        g = s.groupby("dev")
        span = (g.t1.max() - g.t0.min()) / 1e9
        busy = g.dur.sum() / 1e9
        gap = s[s.gap > 0].groupby("dev").gap.sum() / 1e9
        over = -s[s.gap < 0].groupby("dev").gap.sum() / 1e9
        rows.append({"stage": name, "wall_s": walls.get(name), "span_med_s": span.median(), "span_max_s": span.max(), "busy_med_s": busy.median(),
                     "gaps_med_s": gap.median(), "gaps_max_s": gap.max(), "overlap_med_s": over.median() if len(over) else 0.0,
                     "gap_per_op_us": (gap.median() / max(1, b - a)) * 1e6})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("gaps_* = sum of idle time between consecutive ops on a device (dispatch + waiting for the host); overlap = next op started before this one's last kernel ended")
    for label, sel in (("steady denoise step (mean of steps 2-4)", ["step2", "step3", "step4"]), ("vae", ["vae"]), ("encoder", ["encoder"])):
        s = d[d.stage.isin(sel) & (d.gap > 0)]
        g = s.groupby("name").gap.agg(["size", "sum", "median", "max"])
        g["size"] = g["size"] / len(sel) / 32
        g["sum"] = g["sum"] / len(sel) / 32 / 1e9
        g["median"] /= 1e3
        g["max"] /= 1e6
        g.columns = ["calls", "idle_after_s", "median_us", "max_ms"]
        print(f"\nidle time after each op, by op name: {label}; total {g.idle_after_s.sum():.4f} s per device")
        print(g.sort_values("idle_after_s", ascending=False).head(10).round(4).to_string())
    big = d[(d.gap > 5e6) & (d.dev == 0)]
    print("\ndevice 0 gaps over 5 ms:", len(big))
    print(big[["gcc", "stage", "name", "gap"]].assign(gap_ms=lambda x: x.gap / 1e6).drop(columns="gap").head(40).round(2).to_string(index=False))


def top(df, gen, names, stages, walls):
    for label, sel in (("steady denoise step (mean of steps 2-4)", ["step2", "step3", "step4"]), ("vae", ["vae"]), ("encoder", ["encoder"]), ("step1", ["step1"])):
        parts = []
        for name, a, b in stages:
            if name in sel:
                o = per_op(df, a, b).join(names[["name", "hash", "inputs", "attrs"]])
                seen = len(o)
                allops = names.loc[a:b - 1]
                parts.append((o, seen, len(allops)))
        o = pd.concat([p[0] for p in parts])
        n = len(parts)
        print(f"\n== top ops by device time: {label}; ops seen {sum(p[1] for p in parts)} of {sum(p[2] for p in parts)} ==")
        g = o.groupby("name").agg(calls=("max", "size"), dev_s=("max", "sum"), mean_s=("mean", "sum"), per_call_ms=("max", "mean"))
        g["calls"] = g.calls / n
        g["dev_s"] = g.dev_s / 1e9 / n
        g["mean_s"] = g.mean_s / 1e9 / n
        g["per_call_ms"] = g.per_call_ms / 1e6
        g["share"] = g.dev_s / g.dev_s.sum()
        print(g.sort_values("dev_s", ascending=False).head(15).round(4).to_string())
        print("by name + program (top 15):")
        g = o.groupby(["name", "hash"]).agg(calls=("max", "size"), dev_s=("max", "sum"), per_call_ms=("max", "mean"), inputs=("inputs", "first"))
        g["calls"] = g.calls / n
        g["dev_s"] = g.dev_s / 1e9 / n
        g["per_call_ms"] = g.per_call_ms / 1e6
        print(g.sort_values("dev_s", ascending=False).head(15).round(4).reset_index().drop(columns="hash").to_string(index=False))


def host(df, gen, names, stages, walls):
    print("\n== host side from names.tracy (names job 695, same op ids): time from an op's first message to the next op's ==")
    n = names.loc[gen["op0"]:gen["op1"] - 1].copy()
    n["next"] = n.ts_min.shift(-1)
    n["wall"] = (n.next - n.ts_min) / 1e9
    n["fan"] = (n.ts_max - n.ts_min) / 1e9  # first to last of the 32 per-device messages
    n["stage"] = stage_of(n.index.values, stages)
    g = n.groupby("stage", sort=False).agg(ops=("wall", "size"), wall_s=("wall", "sum"), fan_s=("fan", "sum"))
    print(g.round(3).to_string())
    for label, sel in (("steady denoise step (mean of steps 2-4)", ["step2", "step3", "step4"]), ("vae", ["vae"]), ("step1", ["step1"])):
        s = n[n.stage.isin(sel)]
        k = len(sel)
        g = s.groupby("name").agg(calls=("wall", "size"), wall_s=("wall", "sum"), fan_s=("fan", "sum"), per_call_ms=("wall", "mean"), max_ms=("wall", "max"))
        g["calls"] /= k
        g["wall_s"] /= k
        g["fan_s"] /= k
        g["per_call_ms"] *= 1e3
        g["max_ms"] *= 1e3
        g["share"] = g.wall_s / g.wall_s.sum()
        print(f"\nhost wall per op name: {label}; total {g.wall_s.sum():.3f} s")
        print(g.sort_values("wall_s", ascending=False).head(15).round(4).to_string())


if __name__ == "__main__":
    data = load(*sys.argv[1:4])
    want = sys.argv[4:] or ["coverage", "stages", "timeline", "top", "host"]
    for name, fn in (("coverage", coverage), ("stages", stages_sec), ("timeline", timeline), ("top", top), ("host", host)):
        if name in want:
            fn(*data)
