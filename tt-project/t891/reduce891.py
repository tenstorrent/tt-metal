# FastH3 t891: reduce a t891 profile arm (exa891.sh; marks of t840's t767_prof.hpp plus prof891.py's marks inside
# the balance kernel) to the balance kernel's stage times per chip, split by chips that swap rows and chips that
# do not.   usage: python reduce891.py <out dir of the arm> [--chips <case substring>]
# CPU only; imports nothing of tt-metal. Uses t840's reduce840.py for the CSV. Writes <out dir>/reduced.json (the
# same file reduce840.py writes, so table840.py runs on the arm) and <out dir>/balance.json.
#
# All times are ms, the mean of a case's last 3 launches on a chip. A chip's kernels share one clock, so a reader's
# marks are put on the balance kernel's time line by the difference of the two kernels' start stamps.
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t840"))
import reduce840 as R  # noqa: E402

# the 16 stages up to the unit-table release (each ends at mark e<i>), then the 6 after it (f0-f5)
STAGES = [
    ("set-up (arguments, scratch buffer)", "other"),
    ("WAIT every SDPA core's unit costs (sem_costs)", "cost reads"),
    ("read own cost page", "exchange"),
    ("copy costs, row sums", "planning"),
    ("write row costs to own page (DRAM)", "exchange"),
    ("signal writers: cost pages go round", "exchange"),
    ("WAIT the 7 other chips' pages", "exchange"),
    ("read the 7 pages", "exchange"),
    ("chip loads, sort rows", "planning"),
    ("place_swaps", "planning"),
    ("write partner page (DRAM)", "swap set-up"),
    ("signal writers: swapped rows go", "swap set-up"),
    ("imported slots take partner costs", "planning"),
    ("plan_unit_tables", "planning"),
    ("write unit tables to the SDPA cores", "delivery"),
    ("release the tables (sem_table)", "delivery"),
    ("WAIT imports arrive", "after"),
    ("tell SDPA cores (sem_import)", "after"),
    ("WAIT outputs of imported rows", "after"),
    ("signal writers: outputs go home", "after"),
    ("WAIT returns arrive", "after"),
    ("WAIT other chips have read this chip's page", "after"),
]
PARTS = ("cost reads", "exchange", "planning", "swap set-up", "delivery", "other")
E_SLOT = [i if i < 8 else 26 + i for i in range(16)]
F_SLOT = [8 + j for j in range(6)]


def one_launch(launch, ms):
    """One launch on one chip -> dict of ms values, or None when the balance kernel's marks are missing."""
    kinds = {}
    for key, r in launch["cores"].items():
        kinds.setdefault(R.kind_of(key, r), []).append(r)
    bal = kinds.get("balance", [])
    if len(bal) != 1:
        return None
    b = bal[0]
    s = b["slots"]
    if any(s.get(x, (0, 0))[0] != 1 for x in E_SLOT + F_SLOT):
        return None
    e = [s[x][1] for x in E_SLOT] + [s[x][1] for x in F_SLOT]
    out = {"swaps": s.get(32, (0, 0))[1], "bal_life": ms(b["kern"]), "bal_start": ms(b["t0"] - launch["t0"])}
    out["at"] = [ms(v) for v in e]
    out["stage"] = [ms(v - p) for p, v in zip([0] + e[:-1], e)]
    rd = [r for r in kinds.get("reader", []) if r["slots"].get(32, (0, 0))[1]]
    if rd:
        w0 = [r["t0"] - b["t0"] + r["slots"][32][0] for r in rd]  # the table wait's start, balance kernel's clock
        w1 = [r["t0"] - b["t0"] + r["slots"][32][1] for r in rd]
        out["rd"] = {
            "cores": len(rd),
            "start": ms(st.mean(r["t0"] - b["t0"] for r in rd)),  # reader start - balance start
            "costs_posted": ms(st.mean(w0)), "costs_posted_last": ms(max(w0)),
            "table_seen": ms(st.mean(w1)), "table_seen_last": ms(max(w1)), "table_seen_first": ms(min(w1)),
            "wait": ms(st.mean(b_ - a_ for a_, b_ in zip(w0, w1))),
            "own": ms(st.mean(r["slots"][32][0] for r in rd)),  # reader start to its wait: mask row reads, costs
            "block29": ms(st.mean(r["slots"].get(29, (0, 0))[1] for r in rd)),
        }
        out["rd"]["after_release"] = out["rd"]["table_seen"] - out["at"][15]
        out["rd"]["last_cost_to_wake"] = out["at"][1] - out["rd"]["costs_posted_last"]
    co = kinds.get("compute", [])
    if co:
        g = lambda r, x: r["slots"].get(x, (0, 0))[1]
        out["co"] = {
            "cores": len(co), "life": ms(st.mean(r["kern"] for r in co)), "last": ms(max(r["kern"] for r in co)),
            "prepass": ms(st.mean(r["kern"] - (g(r, 16) + g(r, 31) + g(r, 29) + g(r, 28)) for r in co)),
            "plan_wait": ms(st.mean(g(r, 16) for r in co)), "kq_wait": ms(st.mean(g(r, 20) for r in co)),
            "pop_kv": ms(st.mean(g(r, 17) for r in co)), "tables": ms(st.mean(g(r, 32) for r in co)),
        }
    return out


def mean_tree(xs):
    """Mean of equal-shaped nested dicts / lists of numbers."""
    x = xs[0]
    if isinstance(x, dict):
        return {k: mean_tree([y[k] for y in xs]) for k in x if all(k in y for y in xs)}
    if isinstance(x, list):
        return [mean_tree([y[i] for y in xs]) for i in range(len(x))]
    return st.mean(xs)


def groups(chips):
    sw = {d: c for d, c in chips.items() if c["swaps"] > 0}
    no = {d: c for d, c in chips.items() if c["swaps"] == 0}
    return [("swap", sw), ("no swap", no), ("all", chips)]


def show(case, chips, verbose):
    gs = [(n, c, mean_tree(list(c.values()))) for n, c in groups(chips) if c]
    print(f"\n=== {case}: balance kernel, ms a call (mean over chips; chips: "
          + ", ".join(f"{n} {len(c)}" for n, c, _ in gs) + ")")
    print(f"{'':<50}" + "".join(f"{n:>10}" for n, _, _ in gs) + "   part")
    for i, (name, part) in enumerate(STAGES):
        if i == 16:
            print(f"{'= unit tables released at':<50}" + "".join(f"{m['at'][15]:>10.3f}" for _, _, m in gs))
        tag = "e%d" % i if i < 16 else "f%d" % (i - 16)
        print(f"{tag:<4}{name:<46}" + "".join(f"{m['stage'][i]:>10.3f}" for _, _, m in gs) + f"   {part}")
    print(f"{'= balance kernel ends at':<50}" + "".join(f"{m['bal_life']:>10.3f}" for _, _, m in gs))
    for part in PARTS:
        v = [sum(m["stage"][i] for i, (_, p) in enumerate(STAGES) if p == part) for _, _, m in gs]
        print(f"  sum {part:<44}" + "".join(f"{x:>10.3f}" for x in v))
    print(f"{'swapped row blocks a chip imports':<50}" + "".join(f"{m['swaps']:>10.1f}" for _, _, m in gs))
    rows = [("rd", "start", "reader start - balance start"),
            ("rd", "own", "reader: start to its table wait (mask rows, costs)"),
            ("rd", "costs_posted", "reader's costs posted at (mean core)"),
            ("rd", "costs_posted_last", "reader's costs posted at (last core)"),
            ("rd", "last_cost_to_wake", "balance wakes after the last core's costs"),
            ("rd", "table_seen", "reader sees its table at (mean core)"),
            ("rd", "table_seen_last", "reader sees its table at (last core)"),
            ("rd", "after_release", "reader sees its table after the release"),
            ("rd", "wait", "reader's table wait (mean core)"),
            ("rd", "block29", "reader slot 29 (t840: pre-pass block)"),
            ("co", "prepass", "compute: pre-pass residual (table840)"),
            ("co", "plan_wait", "compute: plan wait (slot 16)"),
            ("co", "kq_wait", "compute: K/Q wait (slot 20)"),
            ("co", "pop_kv", "compute: pop K/V (slot 17)"),
            ("co", "tables", "compute: member tables (slot 32)"),
            ("co", "life", "compute: lifetime, mean core"),
            ("co", "last", "compute: lifetime, chip's last core")]  # fmt: skip
    for k, f, name in rows:
        if all(k in m and f in m[k] for _, _, m in gs):
            print(f"{name:<50}" + "".join(f"{m[k][f]:>10.3f}" for _, _, m in gs))
    if verbose:
        print("  chip swaps  e1 costs in  e6 pages in  e9 swaps placed  e13 planned  e15 released  seen(mean)  "
              "kq_wait  prepass")
        for d, c in sorted(chips.items(), key=lambda kv: int(kv[0])):
            a, rd, co = c["at"], c.get("rd", {}), c.get("co", {})
            print(f"  {int(d):>4} {c['swaps']:>5.1f} {a[1]:>12.3f} {a[6]:>12.3f} {a[9]:>16.3f} {a[13]:>12.3f} "
                  f"{a[15]:>13.3f} {rd.get('table_seen', 0):>11.3f} {co.get('kq_wait', 0):>8.3f} "
                  f"{co.get('prepass', 0):>8.3f}")
    return {n: dict(m, chips=len(c)) for n, c, m in gs}


def main(out_dir, sub=None):
    red, bal, freq = {}, {}, None
    for path, order in R.sessions(out_dir):
        freq, chips = R.load(path)
        ms = lambda cyc: cyc / (freq * 1e3)
        typed = any(r["slots"].get(33, (0, 0))[1] for ls in chips.values() for l in ls for r in l["cores"].values())
        for dev, launches in sorted(chips.items()):
            for case, ls in R.assign(order, launches, typed).items():
                if not ls or len(ls) < 3:
                    print(f"note: {case} chip {dev}: launches not matched")
                    continue
                red.setdefault(case, {})[str(dev)] = R.reduce_case(ls, ms)
                per = [one_launch(l, ms) for l in ls[-3:]]
                if any(p is None for p in per):
                    print(f"note: {case} chip {dev}: no balance marks in {sum(p is None for p in per)} of 3 launches")
                    continue
                bal.setdefault(case, {})[str(dev)] = mean_tree(per)
    json.dump({"freq": freq, "cases": red}, open(f"{out_dir}/reduced.json", "w"))
    out = {"freq": freq, "stages": [list(s) for s in STAGES], "cases": {}}
    print(f"clock {freq} MHz; {len(red)} cases reduced, {len(bal)} with balance marks")
    for case, chips in bal.items():
        g = show(case, chips, sub is not None and sub in case)
        out["cases"][case] = {"groups": g, "chips": chips}
    json.dump(out, open(f"{out_dir}/balance.json", "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[2] if len(a) > 2 and a[1] == "--chips" else None)
