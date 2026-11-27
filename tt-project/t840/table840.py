# table840.py <profile out dir> [--unprof <results.jsonl>] [--json <out.json>] [--chips <case substring>]
# Task #840 step 2: the per-call bucket table from a reduced profile arm (reduce840.py -> reduced.json) and the
# driver's results.jsonl. All figures are ms a call, mean over the chips of the per-chip mean core unless said.
#
# A mean compute core's lifetime splits without overlap into (marks of t767_prof.hpp in sparse_ring_streaming.hpp):
#   start-up  = lifetime - (plan wait + loops + pooled + normalize): the wait for the reader's mask pre-pass
#   plan wait = slot 16; the reader's ring sync wait (reader slot 16) is the part of it that is the ring
#   math      = S1 + S2 + S2b + S3 + S5 + S6b (slots 21-26; the pooled section's calls are inside them) + normalize
#   K/V waits = K/Q wait (20) + pop_kv (17) + V wait (27)
#   tables    = member tables (32)
#   loop code = loops (31) + pooled (29) - (S sum + K/V waits + tables): loop code and the profiler's clock reads
# and the call adds: last core of the chip - mean core, slowest chip - mean chip, op - slowest chip (launch, finish).
import json
import statistics as st
import sys

S_SLOTS = ("21", "22", "23", "24", "25", "26")
ROWS = ("math", "ring", "prepass", "plan", "tables", "kq_wait", "pop_kv", "v_wait", "core_last", "chip_last", "loop", "launch")
LABEL = {
    "math": "1 compute on kept tiles (QK^T, max, exp, PV, normalize)",
    "ring": "2 ring K/V transfer: SDPA reader waits for a slice",
    "prepass": "3 mask pass: balance pre-pass (compute waits)",
    "plan": "3 mask pass: mask read + step plan (compute waits)",
    "tables": "3 mask pass: member tables per step group",
    "kq_wait": "4 sync: compute waits for K / Q from its reader",
    "pop_kv": "4 sync: popping K / V pieces (incl. unused ones)",
    "v_wait": "4 sync: compute waits for V",
    "core_last": "4 sync: chip's last core - its mean core",
    "chip_last": "4 sync: slowest chip - mean chip",
    "loop": "5 rest: loop code + profiler clock reads",
    "launch": "5 rest: launch and finish (op - slowest chip)",
}
GROUP = {"1 compute": ("math",), "2 ring K/V": ("ring",), "3 mask pass": ("prepass", "plan", "tables"),
         "4 sync waits": ("kq_wait", "pop_kv", "v_wait", "core_last", "chip_last"), "5 rest": ("loop", "launch")}


def slot(x, s, i=0):
    return x["slot"].get(str(s), [0, 0, 0])[i]


def chip_split(ch):
    """One chip's mean compute core -> exclusive parts (ms)."""
    co, re = ch["compute"], ch.get("reader")
    s_sum = sum(slot(co, s) for s in S_SLOTS)
    kv = slot(co, 20) + slot(co, 17) + slot(co, 27)
    life = co["life"][0]
    ring = min(slot(re, 16), slot(co, 16)) if re else 0.0
    return {
        "math": s_sum + slot(co, 28), "ring": ring,
        "prepass": life - (slot(co, 16) + slot(co, 31) + slot(co, 29) + slot(co, 28)),
        "plan": slot(co, 16) - ring, "tables": slot(co, 32),
        "kq_wait": slot(co, 20), "pop_kv": slot(co, 17), "v_wait": slot(co, 27),
        "loop": slot(co, 31) + slot(co, 29) - (s_sum + kv + slot(co, 32)),
        "core_last": co["life"][1] - life, "life": life, "last": co["life"][1],
        "steps": slot(co, 25, 2), "pieces": slot(co, 17, 2), "s1_max": slot(co, 21, 1),
    }


def case_split(chips, op_ms):
    per = {d: chip_split(c) for d, c in chips.items() if "compute" in c}
    if not per:
        return None, per
    out = {k: st.mean(p[k] for p in per.values()) for k in ROWS if k not in ("chip_last", "launch")}
    last = [p["last"] for p in per.values()]
    out["chip_last"] = max(last) - st.mean(last)
    ends = [c[k]["life"][1] for c in chips.values() for k in ("compute", "reader", "writer") if k in c]
    out["launch"] = op_ms - max(ends)
    # the mean core of the mean chip ends before the op does by core_last + chip_last + launch; the SDPA kernels of
    # other kinds can outlast the compute kernel: that part is in "launch"
    out["launch"] += max(ends) - max(last)
    return out, per


def scale(parts, prof, unprof):
    """Profiler cost (prof - unprof) comes out of loop code first; what is left is scaled over all parts."""
    p = dict(parts)
    cost = prof - unprof
    cut = min(max(cost, 0.0), max(p["loop"], 0.0))
    p["loop"] -= cut
    f = unprof / (prof - cut)
    return {k: v * f for k, v in p.items()}, cut, f


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def read_results(path):
    out = {}
    try:
        for line in open(path):
            r = json.loads(line)
            out[r["case"]] = r
    except FileNotFoundError:
        pass
    return out


def main(argv):
    out_dir = argv[0]
    opt = {argv[i]: argv[i + 1] for i in range(1, len(argv) - 1, 2)}
    red = json.load(open(f"{out_dir}/reduced.json"))["cases"]
    prof = read_results(f"{out_dir}/results.jsonl")
    unprof = read_results(opt["--unprof"]) if "--unprof" in opt else {}
    table, res = {}, {}
    for case, chips in red.items():
        if case not in prof:
            continue
        parts, per = case_split(chips, prof[case]["op_ms"])
        if parts is None:
            continue
        u = unprof.get(case, {}).get("op_ms")
        scaled, cut, f = scale(parts, prof[case]["op_ms"], u) if u else (None, None, None)
        table[case] = (parts, scaled, per)
        res[case] = {"density": prof[case].get("density"), "op_ms_profiled": prof[case]["op_ms"], "op_ms_unprofiled": u,
                     "profiled": parts, "scaled_to_unprofiled": scaled, "profiler_cost_cut_from_loop": cut,
                     "scale_factor": f, "per_chip": per}
    cases = list(table)
    short = [c.split("/")[-1].replace("sparse:", "") for c in cases]
    w = 13
    print("ms a call, profiled" + " " * 37 + "".join(f"{s[-w + 1:]:>{w}}" for s in short))
    print(f"{'density':<56}" + "".join(f"{res[c]['density'] or 0:>{w}.4f}" for c in cases))
    for k in ROWS:
        print(f"{LABEL[k]:<56}" + "".join(f"{table[c][0][k]:>{w}.3f}" for c in cases))
    print(f"{'sum = op_ms profiled':<56}" + "".join(f"{sum(table[c][0][k] for k in ROWS):>{w}.3f}" for c in cases))
    print(f"{'op_ms profiled (driver)':<56}" + "".join(f"{res[c]['op_ms_profiled']:>{w}.3f}" for c in cases))
    print(f"{'op_ms unprofiled (driver)':<56}" + "".join(f"{res[c]['op_ms_unprofiled'] or float('nan'):>{w}.3f}" for c in cases))
    if any(table[c][1] for c in cases):
        print("\nscaled to the unprofiled call (profiler cost out of loop code, the rest in proportion)")
        for g, ks in GROUP.items():
            print(f"{g:<56}" + "".join(f"{sum(table[c][1][k] for k in ks) if table[c][1] else float('nan'):>{w}.3f}" for c in cases))
        for k in ROWS:
            print(f"  {LABEL[k]:<54}" + "".join(f"{table[c][1][k] if table[c][1] else float('nan'):>{w}.3f}" for c in cases))
        print(f"{'sum = op_ms unprofiled':<56}" + "".join(f"{sum(table[c][1].values()) if table[c][1] else float('nan'):>{w}.3f}" for c in cases))
    # fixed and per-kept parts: a line through the random masks of the sweep (every piece is in use there)
    sweep = [c for c in cases if "rand" in c and res[c]["density"]]
    if len(sweep) >= 2:
        src = 1 if all(table[c][1] for c in sweep) else 0
        xs = [res[c]["density"] for c in sweep]
        print(f"\nfit over {', '.join(c.split('/')[-1] for c in sweep)} ({'scaled' if src else 'profiled'}): ms = fixed + per_kept x kept share")
        fits = {}
        for g, ks in list(GROUP.items()) + [("total", ROWS)]:
            a, b = fit(xs, [sum(table[c][src][k] for k in ks) for c in sweep])
            fits[g] = [a, b]
            line = f"{g:<16} fixed {a:7.3f}  per kept share {b:7.3f} (x0.21 = {b * 0.21:6.3f})"
            for c in cases:
                if c not in sweep and table[c][src]:
                    got = sum(table[c][src][k] for k in ks)
                    line += f" | {c.split('/')[-1][-12:]} got {got:6.3f} line {a + b * res[c]['density']:6.3f}"
            print(line)
        res["fit"] = {"cases": sweep, "source": "scaled" if src else "profiled", "groups": fits}
    # gather kernels, reader passes and dense kernels: whatever the arm holds
    print("\nkernel lifetimes (mean over chips of the chip's mean core / max over chips of the chip's last core)")
    for case, chips in red.items():
        line = f"{case.split('/')[-1][-22:]:<24}"
        for kind in ("reader", "compute", "writer", "dreader", "dcompute", "dwriter", "g_reader0", "g_writer0", "g_reader1", "g_writer1"):
            v = [c[kind]["life"] for c in chips.values() if kind in c]
            if v:
                line += f" {kind} {st.mean(x[0] for x in v):.3f}/{max(x[1] for x in v):.3f}"
        print(line)
        g = {}
        for kind in ("g_reader0", "g_reader1", "g_writer0", "g_writer1"):
            v = [c[kind] for c in chips.values() if kind in c]
            if v:
                g[kind] = {s: [st.mean(slot(x, s, 0) for x in v), st.mean(slot(x, s, 2) for x in v)] for s in (16, 17, 18, 19, 20)}
        rd = [c["reader"] for c in chips.values() if "reader" in c]
        passes = {}
        if rd:
            mark = lambda nm, i: st.mean([m[1] for x in rd for m in x[nm] if m[0] == i] or [float("nan")])
            passes = {"pass1": [mark("start", 0), mark("end", 7)], "pass2": [mark("start", 8), mark("end", 15)]}
            print(f"    reader pass 1 {passes['pass1'][0]:.3f} -> {passes['pass1'][1]:.3f}, pass 2 {passes['pass2'][0]:.3f} -> {passes['pass2'][1]:.3f}"
                  f"; ring sync wait max on a chip {max(slot(x, 16) for x in rd):.3f}, DRAM fetch {st.mean(slot(x, 23) for x in rd):.3f},"
                  f" multicast {st.mean(slot(x, 25) for x in rd):.3f}, consumer wait {st.mean(slot(x, 26) for x in rd):.3f}, credit wait {st.mean(slot(x, 24) for x in rd):.3f}")
        for kind, sl in g.items():
            print(f"    {kind}: " + "  ".join(f"slot {s} {a:.3f} ms x{n:.1f}" for s, (a, n) in sl.items() if n))
        res.setdefault(case, {}).update({"gather": g, "reader_passes": passes, "op_ms_profiled": prof.get(case, {}).get("op_ms")})
    sub = opt.get("--chips")
    if sub:
        c = next(c for c in cases if sub in c)
        print(f"\nper chip, {c}: chip | life mean last | math (S1 max core) | ring | prepass | plan | tables | KQ wait | pop_kv | loop | steps pieces")
        for d, p in sorted(table[c][2].items(), key=lambda kv: int(kv[0])):
            print(f"{int(d):>3} | {p['life']:6.3f} {p['last']:6.3f} | {p['math']:6.3f} ({p['s1_max']:5.3f}) | {p['ring']:5.3f} | {p['prepass']:5.3f} | {p['plan']:5.3f} | "
                  f"{p['tables']:5.3f} | {p['kq_wait']:5.3f} | {p['pop_kv']:5.3f} | {p['loop']:5.3f} | {p['steps']:6.1f} {p['pieces']:6.1f}")
    if "--json" in opt:
        json.dump(res, open(opt["--json"], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
