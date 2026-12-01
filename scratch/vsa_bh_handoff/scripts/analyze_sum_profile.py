#!/usr/bin/env python3
"""Summarize a sparse_ring_sdpa sum-zone device profile (sum_zones_profiling.patch + TT_METAL_PROFILER_SUM=1).

Usage: analyze_sum_profile.py PROFILE_CSV [--trace-counter 3] [--device HOST_ID] [--roles ROLES_JSON] [--json OUT]

Roles come from which reader zone a core recorded. Each reader zone name appears twice in the patch: the consumer's copy
(inside `if (g_role == 2)`) has the smaller source line, the producer's the larger one, so roles survive line shifts.
Cores with neither are own-read cores (their K/V path is not instrumented). Values are ms (1 GHz cycles / 1e6)."""
import argparse
import collections
import csv
import json
import statistics as st


def load(path, counter):
    kern, sums, lines = {}, collections.defaultdict(dict), collections.defaultdict(set)
    with open(path) as f:
        next(f)
        r = csv.reader(f)
        next(r)
        for x in r:
            if len(x) < 13 or x[9].strip() != str(counter):
                continue
            key = (x[7], int(x[1]), int(x[2]))  # run host id (one per device), physical x, y
            risc, name, t = x[3], x[10], int(x[5])
            if name.endswith("-KERNEL"):
                kern.setdefault((key, risc), {}).setdefault(x[11], []).append(t)
            elif name.startswith("SR_"):
                sums[key][(risc, name, int(x[12]))] = int(x[6]) / 1e6
                lines[name].add(int(x[12]))
    return kern, sums, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--trace-counter", default=3, help="which traced replay to read (column 'trace id counter')")
    ap.add_argument("--device", help="run host id of one device for the per-core table (default: lowest)")
    ap.add_argument("--roles", help="JSON from core_roles.py, for the per-head-group table")
    ap.add_argument("--json", help="write the per-group numbers here")
    a = ap.parse_args()
    kern, sums, lines = load(a.csv, a.trace_counter)
    if not sums:
        raise SystemExit(
            "no SR_ sum zones for that trace counter: was the patch applied and TT_METAL_PROFILER_SUM=1 set?"
        )
    cons_line = {n: min(v) for n, v in lines.items()}
    prod_line = {n: max(v) for n, v in lines.items()}

    def dur(key, risc="TRISC_0"):
        d = kern.get((key, risc))
        return (max(d["ZONE_END"]) - min(d["ZONE_START"])) / 1e6 if d and "ZONE_END" in d else None

    def get(key, risc, name, line):
        return sums[key].get((risc, name, line))

    def role(key):
        if get(key, "NCRISC", "SR_RD_KV_WAIT", prod_line["SR_RD_KV_WAIT"]) is not None:
            return "producer"
        if get(key, "NCRISC", "SR_RD_KV_WAIT", cons_line["SR_RD_KV_WAIT"]) is not None:
            return "consumer"
        return "own-read"

    steps_line = max(lines["SR_C_STEPS"])
    spans = collections.defaultdict(lambda: [float("inf"), 0])
    for (key, risc), d in kern.items():
        if risc == "TRISC_0" and "ZONE_END" in d:
            s = spans[key[0]]
            s[0], s[1] = min(s[0], min(d["ZONE_START"])), max(s[1], max(d["ZONE_END"]))
    sp = [(e - s) / 1e6 for s, e in spans.values()]
    print(
        f"devices {len(sp)}; op span (first compute start to last compute end) min {min(sp):.1f} max {max(sp):.1f} ms"
    )

    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for key in sums:
        r = role(key)
        g = agg[r]
        g["kernel"].append(dur(key))
        if r == "producer":
            g["dram_fetch"].append(get(key, "NCRISC", "SR_RD_KV_WAIT", prod_line["SR_RD_KV_WAIT"]))
            g["credit_wait"].append(get(key, "NCRISC", "SR_RD_BACKPRESSURE", prod_line["SR_RD_BACKPRESSURE"]) or 0.0)
        if r == "consumer":
            g["multicast_wait"].append(get(key, "NCRISC", "SR_RD_KV_WAIT", cons_line["SR_RD_KV_WAIT"]))
            g["cb_backpressure"].append(
                get(key, "NCRISC", "SR_RD_BACKPRESSURE", cons_line["SR_RD_BACKPRESSURE"]) or 0.0
            )
        # The sum-zone names land on shuffled TRISC labels in the CSV; the largest SR_C_STEPS value is the one that tracks
        # the core's runtime (math thread). Treat it as time inside steps, stalls included.
        vals = [v for (ri, n, ln), v in sums[key].items() if n == "SR_C_STEPS"]
        if vals:
            g["inside_steps"].append(max(vals))
    print("\nper role, all devices (median / min / max ms):")
    for r, g in agg.items():
        print(f"  {r}: {len(g['kernel'])} cores")
        for k, v in g.items():
            v = [x for x in v if x is not None]
            print(f"    {k:16} {st.median(v):7.1f} {min(v):7.1f} {max(v):7.1f}")

    dev = a.device or sorted(spans)[0]
    print(f"\nper core, device {dev} (physical x, y):")
    for key in sorted(k for k in sums if k[0] == dev):
        r = role(key)
        extra = ""
        if r == "producer":
            extra = f"fetch {get(key, 'NCRISC', 'SR_RD_KV_WAIT', prod_line['SR_RD_KV_WAIT']):.1f}"
        elif r == "consumer":
            extra = f"mcast wait {get(key, 'NCRISC', 'SR_RD_KV_WAIT', cons_line['SR_RD_KV_WAIT']):.1f}"
        print(f"  ({key[1]},{key[2]}) {r:9} kernel {dur(key):6.1f}  {extra}")

    if a.roles:
        roles = json.load(open(a.roles))
        out = {}
        print(f"\nper head group, device {dev}:")
        for h in sorted({d["head"] for d in roles if d["head"] is not None}):
            mem = [d for d in roles if d["head"] == h]
            p = [d for d in mem if d["role"] == "P"][0]
            kp = (dev, *p["phys"])
            cons = [(dev, *d["phys"]) for d in mem if d["role"] == "C"]
            g = dict(
                n=len(mem),
                wrap=len({d["ly"] for d in mem}) > 1,
                kernel=dur(kp),
                fetch=get(kp, "NCRISC", "SR_RD_KV_WAIT", prod_line["SR_RD_KV_WAIT"]),
                credit=get(kp, "NCRISC", "SR_RD_BACKPRESSURE", prod_line["SR_RD_BACKPRESSURE"]) or 0.0,
                cwait=st.median(get(c, "NCRISC", "SR_RD_KV_WAIT", cons_line["SR_RD_KV_WAIT"]) for c in cons),
            )
            g["rest"] = g["kernel"] - g["fetch"] - g["credit"]
            out[h] = g
            print(
                f"  head {h:2} cores {g['n']} wrap {str(g['wrap']):5} kernel {g['kernel']:6.1f} fetch {g['fetch']:6.1f} "
                f"rest {g['rest']:6.1f} consumer wait {g['cwait']:6.1f}"
            )
        if a.json:
            json.dump(out, open(a.json, "w"), indent=1)


main()
