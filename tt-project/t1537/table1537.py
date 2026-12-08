#!/usr/bin/env python3
"""Task 1537: the tables of RULE-pop-L.txt and RULE-pan.txt, applied as written (no number is chosen here).
  table1537.py noise KIND LDIR SDIR                    same start noise per seed? one line a seed, exit 0
  table1537.py pop KIND POP.jsonl TPDIP.jsonl NOISE.txt   the start-pop table; last line "VERDICT <HOLDS|MISS|NOT MEASURED>"
  table1537.py bg ROWS.jsonl                           line 2 of RULE-pan.txt from bgstab.py's rows
  table1537.py secs LDIR SDIR                          seconds per timed clip of both arms, from the render records
KIND is the request, e.g. ex4s; clips are named <arm>-<KIND>-10-f4-eu-s<seed>, arm L or srv (= S)."""
import json, math, os, sys

SEEDS = {"ex4s": (44, 42, 43), "ex4fl": (44, 42, 43), "ex2s": (42, 43, 44)}
ARMS = (("S", "srv"), ("L", "L"))


def stem(arm, kind, seed):
    return f"{arm}-{kind}-10-f4-eu-s{seed}"


def lines(path):
    out = []
    if os.path.exists(path):
        for ln in open(path):
            ln = ln.strip()
            if ln.startswith("{"):
                out.append(json.loads(ln))
    return out


def noise(kind, ldir, sdir):
    for s in SEEDS[kind]:
        try:
            a = json.load(open(f"{ldir}/{stem('L', kind, s)}.json"))["noise_sha256"]
            b = json.load(open(f"{sdir}/{stem('srv', kind, s)}.json"))["noise_sha256"]
            print(f"{kind} s{s} {'same' if a == b and a else 'DIFFERENT'} {json.dumps(a)[:60]}")
        except Exception as e:  # a missing record is "not measured", never a pass
            print(f"{kind} s{s} MISSING {type(e).__name__}: {e}")


def mag(v):
    return math.hypot(v[0], v[1])


def pop(kind, popf, tpf, noisef):
    rows = {r["name"]: r for r in lines(popf)}
    tp = {r["name"]: r for r in lines(tpf)}
    same = {ln.split()[1]: ln.split()[2] for ln in open(noisef) if ln.startswith(kind + " ")} if os.path.exists(noisef) else {}
    out, over, unmeasured = [], 0, 0
    out.append(f"Start-pop table, request {kind}, by tt-project/t1537/RULE-pop-L.txt (rows from the export; luma only).")
    out.append("L = v1n + LightX2V x1.0, 4 forwards, one pass.  S = v1t as served, 4 forwards, one pass.  Limit = S + 1 px / S + 0.05.")
    out.append("")
    out.append(f"{'':34}{'S':>8}{'L':>8}{'limit':>8}   read")
    cells = (("H2", "head move, frames 1-2 (px)", 1.0, "{:8.1f}"), ("H8", "head move, frames 1-8 (px)", 1.0, "{:8.1f}"),
             ("O2", "eye opening change, frames 1-2", 0.05, "{:8.3f}"), ("O8", "eye opening change, frames 1-8", 0.05, "{:8.3f}"))  # fmt: skip
    beside = []
    for s in SEEDS[kind]:
        why = []
        if same.get(f"s{s}") != "same":
            why.append(f"start noise {same.get(f's{s}', 'not read')}")
        e, y = {}, {}
        for lab, arm in ARMS:
            e[lab], y[lab] = rows.get(stem(arm, kind, s) + "-raw.mp4"), rows.get(stem(arm, kind, s) + ".yuv")
            r, t = e[lab], tp.get(stem(arm, kind, s))
            if r is None:
                why.append(f"{lab}: no export row")
                continue
            if r["shift"][0] != [0, 0] or abs(r["E"][0] - r["E_picture"]) > 0.01:
                why.append(f"{lab}: check a fails (frame 0 shift {r['shift'][0]}, E0 {r['E'][0]:.3f})")
            if t is None:
                why.append(f"{lab}: check b not run (no tpdip row)")
            elif abs(r["D24"] - t["picture"]["D"]) > 1:
                why.append(f"{lab}: check b fails (D24 {r['D24']} against {t['picture']['D']})")
            if y[lab] is None:
                why.append(f"{lab}: check c not run (no row from the lossless frames)")
            elif any(abs(r[k] - y[lab][k]) > lim for k, lim in (("H2", 1), ("H8", 1), ("O2", 0.01), ("O8", 0.01))):
                why.append(f"{lab}: check c fails (lossless {[round(y[lab][k], 3) for k in ('H2', 'H8', 'O2', 'O8')]})")
        out.append(f"seed {s}" + ("   NOT MEASURED: " + "; ".join(why) if why else ""))
        if e["S"] is None or e["L"] is None:
            unmeasured += 1
            continue
        seed_over = 0
        for k, title, m, fmt in cells:
            sv, lv = e["S"][k], e["L"][k]
            both_edge = k in ("H2", "H8") and e["S"].get("edge") and e["L"].get("edge")
            ok = both_edge or lv <= sv + m
            seed_over += 0 if ok else 1
            out.append(f"  {title:32}" + fmt.format(sv) + fmt.format(lv) + fmt.format(sv + m) + "   "
                       + ("holds" + (" (both on the edge)" if both_edge else "") if ok else "OVER"))  # fmt: skip
        if why:
            unmeasured += 1
            out.append("  (the cells above are listed only: the seed is not measured)")
        else:
            over += seed_over
        for lab in ("S", "L"):
            r = e[lab]
            beside.append(f"  {lab} s{s}: |shift| frames 0-8 " + " ".join(f"{mag(v):.1f}" for v in r["shift"])
                          + f"; largest one-frame step {r['step']:.1f} px; edge {bool(r.get('edge'))}; D24 {r['D24']}")  # fmt: skip
            beside.append(f"  {lab} s{s}: eye share frames 0-8 " + " ".join(f"{v:.3f}" for v in r["E"]) + f" (picture {r['E_picture']:.3f})")
    verdict = "MISS" if over else ("NOT MEASURED" if unmeasured else "HOLDS")
    out += ["", "Beside the line (not part of it):"] + beside + [""]
    out.append(f"Cells over the limit on measured seeds: {over}; seeds not measured: {unmeasured} of {len(SEEDS[kind])}.")
    out.append(f"VERDICT {verdict}")
    print("\n".join(out))


def bg(rowsf):
    rows = {r["label"]: r for r in lines(rowsf)}
    print("Background (RULE-pan.txt line 2): bgstab.py --yplane, S on the dense side, L the arm. Line 1.10, narrow miss to 1.20.")
    print(f"{'seed':6}{'BG-S':>7}{'BG-own':>8}{'cam S/L px':>14}{'counts':>8}   read")
    worst = "holds"
    for s in SEEDS["ex2s"]:
        r = rows.get(f"s{s}")
        if r is None:
            print(f"s{s:<5} no row: not measured")
            worst = "not measured" if worst == "holds" else worst
            continue
        cd, ca = (r["dense"].get("cam_px") or 0.0), (r["arm"].get("cam_px") or 0.0)
        counts = bool(r.get("valid")) and min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca)
        vm, vo = r.get("ratio_mean"), r.get("ratio_own")
        if not counts:
            read = "does not count" + (": L does not follow the pan" if cd >= 0.5 and ca < 0.5 else "") + " (the look decides)"
        elif vm is None or vo is None:
            read = "no value"
        elif max(vm, vo) > 1.20:
            read, worst = "MISS (swims)", "MISS"
        elif max(vm, vo) > 1.10:
            read = "narrow miss"
            worst = "narrow miss" if worst == "holds" else worst
        else:
            read = "holds"
        f = lambda v: "   n/a" if v is None else f"{v:6.3f}"
        print(f"s{s:<5}{f(vm):>7}{f(vo):>8}{cd:8.2f}/{ca:5.2f}{str(counts):>8}   {read}")
    print(f"LINE2 {worst}")


def secs(ldir, sdir):
    for lab, arm, d in (("L", "L", ldir), ("S", "srv", sdir)):
        for kind in ("ex4s", "ex2s"):
            v = []
            for r in lines(f"{d}/renders.jsonl"):
                if str(r.get("name", "")).startswith(f"{arm}-{kind}-") and r.get("timed") and not r.get("warmup") and str(r.get("job")) in JOBS:
                    v.append((r["seed"], r["render_s"], (r.get("host") or {}).get("load1")))
            print(f"{lab} {kind}: " + ("  ".join(f"s{s} {t:.2f} s (load {l:.0f})" for s, t, l in v) or "no timed clip")
                  + (f"   mean {sum(t for _, t, _ in v) / len(v):.2f} s over {len(v)}" if v else ""))  # fmt: skip


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "noise":
        noise(*a[1:4])
    elif a[0] == "pop":
        pop(*a[1:5])
    elif a[0] == "bg":
        bg(a[1])
    elif a[0] == "secs":
        JOBS = set(os.environ.get("JOBS", "").split(","))  # the broker job ids of this task's two renders
        secs(a[1], a[2])
