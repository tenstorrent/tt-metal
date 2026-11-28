#!/usr/bin/env python3
"""t873: the two-arm table of the sparse ring call, cross-chip row-block swap on against off.

Usage: table873.py <fetched run dir> [--json out.json] [--case sparse:sol:s5l24]

Reads, under the run dir: out_cut, out_nsw (and out_cutb, out_nswb when there) results.jsonl for the unprofiled op
totals; out_sprofg, out_nprofg results.jsonl and reduced.json (tt-project/t840/reduce840.py <out dir>) for the
buckets. Buckets are #840's (tt-project/t840/table840.py: same split and scaling), so the swap-on column sits beside
#840's table. Prints ms a call; x48 = a sparse step, x384 = a 10 s clip (8 steps).
"""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t840"))
from table840 import GROUP, LABEL, ROWS, case_split, read_results, scale, slot  # noqa: E402

CALLS, CLIP = 48, 384
REF840 = {"op_unprofiled": 11.608, "op_profiled": 12.053, "math": 6.122, "ring": 0.011, "mask pass": 2.282,
          "sync waits": 2.898, "rest": 0.295, "prepass": 1.13, "kq_wait": 0.97, "core_last": 1.05, "chip_last": 0.63}
BAL = {16: "wait: every SDPA core's unit costs", 17: "own page read + row sums", 18: "row tail write + writer flag 1",
       19: "wait: the other chips' pages (tables_arrived)", 20: "read the other chips' pages",
       21: "row copy + sort per chip", 22: "place_swaps", 23: "partner page write + flag 2 + imported unit costs",
       24: "plan_unit_tables", 25: "unit table writes + sem_table release",
       26: "wait: imports_arrived + sem_import release", 27: "wait: the imports' outputs (sem_outputs)",
       28: "writer flag 3 + wait: returns_arrived", 29: "wait: tables_read"}
BAL_MARK = ("costs in", "pages in", "flag 2 up", "unit tables out", "imports in", "outputs done", "returns in",
            "pages read by all")
GW = {17: "start to own slice sent", 18: "relay slices (incl wait for packets)", 19: "close (all of finish)",
      20: "close: states 1-2 (flags 1, 2; send table, swapped-out blocks)", 21: "close: wait for writer flag 3",
      22: "close: send swapped-in outputs home", 23: "advance() between K/V packets"}


def over_chips(chips, kind, f):
    v = [f(c[kind]) for c in chips.values() if kind in c]
    return (st.mean(v), max(v), min(v), len(v)) if v else (float("nan"),) * 3 + (0,)


def fmt(x, w=9):
    return f"{x:>{w}.3f}" if x == x else f"{'-':>{w}}"


def unprofiled(run, pairs):
    out = {}
    for tag, on, off in pairs:
        a, b = read_results(f"{run}/{on}/results.jsonl"), read_results(f"{run}/{off}/results.jsonl")
        for case in a:
            if case in b:
                d = b[case]["op_ms"] - a[case]["op_ms"]
                e = b[case].get("eager_op_ms", float("nan")) - a[case].get("eager_op_ms", float("nan"))
                out.setdefault(case, {})[tag] = {"on": a[case]["op_ms"], "off": b[case]["op_ms"], "off_minus_on": d,
                                                 "eager_on": a[case].get("eager_op_ms"), "eager_off": b[case].get("eager_op_ms"),
                                                 "eager_off_minus_on": e, "density": a[case].get("density")}  # fmt: skip
    return out


def arm(run, name, unprof_dir):
    red = json.load(open(f"{run}/{name}/reduced.json"))["cases"]
    prof, unprof = read_results(f"{run}/{name}/results.jsonl"), read_results(f"{run}/{unprof_dir}/results.jsonl")
    out = {}
    for case, chips in red.items():
        if case not in prof:
            continue
        parts, per = case_split(chips, prof[case]["op_ms"])
        if parts is None:
            continue
        u = unprof.get(case, {}).get("op_ms")
        scaled, cut, f = scale(parts, prof[case]["op_ms"], u) if u else (None, None, None)
        out[case] = {"chips": chips, "parts": parts, "scaled": scaled, "prof": prof[case]["op_ms"], "unprof": u,
                     "profiler_cost": prof[case]["op_ms"] - u if u else None, "cut_from_loop": cut, "per": per}
    return out


def kernel_rows(a, b, kind, names, title):
    """Sum slots of one kernel kind, mean over chips (max chip in brackets), swap on against off."""
    print(f"\n{title}: ms a call, mean over chips (slowest chip)")
    print(f"{'':<64}{'swap on':>18}{'swap off':>18}{'off - on':>10}")
    res = {}
    rows = [("life", lambda k: k["life"][0])] + [(s, (lambda k, s=s: slot(k, s))) for s in names]
    for key, f in rows:
        x, y = over_chips(a, kind, f), over_chips(b, kind, f)
        lab = "kernel life" if key == "life" else f"{key} {names[key]}"
        print(f"{lab:<64}{fmt(x[0])} ({fmt(x[1], 6)}){fmt(y[0])} ({fmt(y[1], 6)}){fmt(y[0] - x[0], 10)}")
        res[str(key)] = {"on": x[:3], "off": y[:3]}
    return res


def main(argv):
    run = argv[0]
    opt = {argv[i]: argv[i + 1] for i in range(1, len(argv) - 1, 2)}
    main_case = "9600/" + opt.get("--case", "sparse:sol:s5l24")
    res = {"run": run}

    # 1. unprofiled op totals
    un = unprofiled(run, [("before the profiles", "out_cut", "out_nsw"), ("after the profiles", "out_cutb", "out_nswb")])
    res["unprofiled"] = un
    print("1. Unprofiled op total, ms a call (traced replays; eager in brackets)")
    print(f"{'case':<26}{'pass':<22}{'swap on':>9}{'swap off':>9}{'off - on':>9}{'x48 ms':>9}{'x384 s':>9}   eager on / off / diff")
    for case, passes in un.items():
        for tag, r in passes.items():
            print(f"{case.split('/')[-1]:<26}{tag:<22}{fmt(r['on'])}{fmt(r['off'])}{fmt(r['off_minus_on'])}"
                  f"{r['off_minus_on'] * CALLS:>9.1f}{r['off_minus_on'] * CLIP / 1e3:>9.3f}"
                  f"   {r['eager_on'] or 0:.3f} / {r['eager_off'] or 0:.3f} / {r['eager_off_minus_on']:+.3f}")  # fmt: skip
    ctl = un.get(main_case, {}).get("before the profiles")
    if ctl:
        dev = (ctl["on"] / REF840["op_unprofiled"] - 1) * 100
        res["control"] = {"op_ms": ctl["on"], "ref_840": REF840["op_unprofiled"], "deviation_pct": dev, "within_5pct": abs(dev) <= 5}
        print(f"control: swap on {ctl['on']:.3f} ms against #840's {REF840['op_unprofiled']} ms: {dev:+.1f}% "
              f"({'within' if abs(dev) <= 5 else 'OUTSIDE'} 5%)")

    # 2. buckets
    if not (os.path.exists(f"{run}/out_sprofg/reduced.json") and os.path.exists(f"{run}/out_nprofg/reduced.json")):
        print("\nno reduced.json for both profiled arms yet: buckets left out")
        if "--json" in opt:
            json.dump(res, open(opt["--json"], "w"), indent=1)
        return
    A, B = arm(run, "out_sprofg", "out_cut"), arm(run, "out_nprofg", "out_nsw")
    res["buckets"] = {}
    for case in A:
        if case not in B:
            continue
        a, b = A[case], B[case]
        sa, sb = a["scaled"] or a["parts"], b["scaled"] or b["parts"]
        print(f"\n2. Buckets, {case}: ms a call, mean compute core of the mean chip"
              f" ({'scaled to the unprofiled call' if a['scaled'] and b['scaled'] else 'PROFILED, no unprofiled total'})")
        print(f"{'':<56}{'on prof':>9}{'off prof':>9}{'swap on':>9}{'swap off':>9}{'off - on':>9}{'x48 ms':>9}{'x384 s':>9}")
        rows = {}
        for g, ks in GROUP.items():
            x, y = sum(sa[k] for k in ks), sum(sb[k] for k in ks)
            print(f"{g:<56}{fmt(sum(a['parts'][k] for k in ks))}{fmt(sum(b['parts'][k] for k in ks))}{fmt(x)}{fmt(y)}"
                  f"{fmt(y - x)}{(y - x) * CALLS:>9.1f}{(y - x) * CLIP / 1e3:>9.3f}")
            rows[g] = {"on": x, "off": y, "off_minus_on": y - x}
            for k in ks if len(ks) > 1 else ():
                print(f"{'   ' + LABEL[k]:<56}{fmt(a['parts'][k])}{fmt(b['parts'][k])}{fmt(sa[k])}{fmt(sb[k])}"
                      f"{fmt(sb[k] - sa[k])}{(sb[k] - sa[k]) * CALLS:>9.1f}{(sb[k] - sa[k]) * CLIP / 1e3:>9.3f}")
                rows[k] = {"on": sa[k], "off": sb[k], "off_minus_on": sb[k] - sa[k]}
        tx, ty = sum(sa[k] for k in ROWS), sum(sb[k] for k in ROWS)
        print(f"{'sum = op total':<56}{fmt(sum(a['parts'][k] for k in ROWS))}{fmt(sum(b['parts'][k] for k in ROWS))}"
              f"{fmt(tx)}{fmt(ty)}{fmt(ty - tx)}{(ty - tx) * CALLS:>9.1f}{(ty - tx) * CLIP / 1e3:>9.3f}")
        print(f"{'op total by the driver: profiled / unprofiled':<56}{fmt(a['prof'])}{fmt(b['prof'])}"
              f"{fmt(a['unprof'] or float('nan'))}{fmt(b['unprof'] or float('nan'))}")
        print(f"{'profiler overhead (profiled - unprofiled)':<56}{fmt(a['profiler_cost'] or float('nan'))}"
              f"{fmt(b['profiler_cost'] or float('nan'))}   of it taken out of loop code: "
              f"{a['cut_from_loop'] or 0:.3f} / {b['cut_from_loop'] or 0:.3f}; the rest scaled out in proportion")
        cost = (sb["prepass"] - sa["prepass"]) + (sb["kq_wait"] - sa["kq_wait"])
        buys = (sb["core_last"] - sa["core_last"]) + (sb["chip_last"] - sa["chip_last"])
        print(f"swap costs (pre-pass + K/Q wait, on - off): {-cost:.3f} ms; buys (last core + slowest chip, off - on): "
              f"{buys:.3f} ms; other buckets (off - on): {ty - tx - cost - buys:+.3f} ms; net off - on: {ty - tx:+.3f} ms")
        rows["total"] = {"on": tx, "off": ty, "off_minus_on": ty - tx}
        res["buckets"][case] = {"rows": rows, "op": {"on_prof": a["prof"], "off_prof": b["prof"], "on_unprof": a["unprof"],
                                                     "off_unprof": b["unprof"]},
                                "swap_costs_ms": -cost, "swap_buys_ms": buys, "profiled_on": a["parts"], "profiled_off": b["parts"]}  # fmt: skip
        if case != main_case:
            continue
        print("beside #840 (a06u08, swap on, scaled): " + ", ".join(
            f"{k} {v} -> {x:.3f}" for k, v, x in (
                ("compute", REF840["math"], sa["math"]), ("pre-pass", REF840["prepass"], sa["prepass"]),
                ("K/Q wait", REF840["kq_wait"], sa["kq_wait"]), ("last core", REF840["core_last"], sa["core_last"]),
                ("slowest chip", REF840["chip_last"], sa["chip_last"]), ("profiled total", REF840["op_profiled"], a["prof"]))))

        # 3. the kernels the swap runs in
        ca, cb = a["chips"], b["chips"]
        k = res["kernels"] = {}
        k["balance"] = kernel_rows(ca, cb, "balance", BAL, "3. Balance kernel (one core a chip)")
        sw = [slot(c["balance"], 30, 2) for c in ca.values() if "balance" in c]
        sw_off = [slot(c["balance"], 30, 2) for c in cb.values() if "balance" in c]
        if sw:
            k["swapped_slots"] = {"on": sw, "off": sw_off}
            print(f"swapped slots a chip: swap on mean {st.mean(sw):.1f}, min {min(sw):.0f}, max {max(sw):.0f}, "
                  f"chips with any {sum(1 for x in sw if x)} of {len(sw)}; swap off max {max(sw_off or [0]):.0f}")
        print("balance timeline, ms since the kernel's start, mean over chips (latest chip): swap on | swap off")
        for i, name in enumerate(BAL_MARK):
            row = []
            for chips in (ca, cb):
                v = [m[1] for c in chips.values() if "balance" in c for m in c["balance"]["start"] if m[0] == i]
                row.append(f"{st.mean(v):.3f} ({max(v):.3f})" if v else "-")
            print(f"   {i} {name:<22}{row[0]:>18} | {row[1]:>18}")
            k.setdefault("balance_marks", {})[name] = row
        print("\n4. Waits on the swap inside the SDPA cores: ms a call, mean core, mean over chips (slowest chip)")
        for kind, s, name in (("reader", 32, "reader: wait for this chip's imported row blocks (sem_import)"),
                              ("compute", 20, "compute: K/Q wait"), ("compute", 16, "compute: mask read + step plan + ring")):
            x, y = over_chips(ca, kind, lambda q: slot(q, s)), over_chips(cb, kind, lambda q: slot(q, s))
            print(f"{name:<64}{fmt(x[0])} ({fmt(x[1], 6)}){fmt(y[0])} ({fmt(y[1], 6)}){fmt(y[0] - x[0], 10)}")
            k[f"{kind}_{s}"] = {"on": x[:3], "off": y[:3]}
        for g in ("g_writer0", "g_writer1"):
            k[g] = kernel_rows(ca, cb, g, GW, f"5. Gather writer {g[-1]} (K/V ring; then the swap's exchange in close)")
    if "--json" in opt:
        json.dump(res, open(opt["--json"], "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1:])
