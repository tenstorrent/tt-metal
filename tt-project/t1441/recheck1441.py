#!/usr/bin/env python3
"""recheck1441.py [samplers]: tables of task 1441's Euler recheck of task 1418's locked-text cells on the hedgehog scene.
Cells: LK (Chili's locked text, first and last picture pinned), LKs (the same text from the start picture alone),
LKN (LKs without the plant-shelving clause). Reads the measure files postk1441.sh wrote for the Euler clips
(control2/rows/euler), task 1418's rows of its res_multistep clips (rows/arms) and of Chili's locked clips (rows/basech),
all read only, and prints the record check, the rows and the lines of RULE-ADDENDUM-EULER-RECHECK.txt that are numbers.
The looks (A7, and the looks of finding B) are read by eye and are not in this table.
`samplers`: which of task 1418's clips ran which sampler, from the `sampler` field of each clip's record."""
import glob, importlib.util, json, os, sys

G = "/home/smarton/fasth3/tt-metal"
M = "/home/smarton/fasth3/private/mystic-chili"
B = M + "/control2/rows/euler"
D = "/home/smarton/fasth3/data"
SEEDS = (44, 42, 43)
CELLS = (("LK", "ex4lk", "Ek", "Sk"), ("LKs", "ex4lks", "E", "S"), ("LKN", "ex4lkn", "E", "S"))
_s = importlib.util.spec_from_file_location("t18", G + "/tt-project/t1418/table1418.py")
t18 = importlib.util.module_from_spec(_s); _s.loader.exec_module(t18)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def near(p):
    o = {}
    for d in jl(p):
        w = d["whole"]["d"]
        pk = max(range(len(w)), key=lambda i: w[i])
        o[os.path.basename(d["path"])[:-4]] = {"C1": round(w[pk], 1), "C1_frame": pk + 1, "near_n": d["whole"]["near_n"]}
    return o


def crisp(p):
    o = {}
    for d in jl(p):
        e, q = d["win"]["eyes"]["c"], d["win"]["quill"]["c"]
        o[d["label"]] = {"eyes_c": round(sum(e[1:]) / len(e[1:]), 3), "quill_c": round(sum(q[1:]) / len(q[1:]), 3)}
    return o


def swim(p):
    return {"cam": json.load(open(p)).get("cam_px_s")} if os.path.exists(p) else {}


COLS = ["sign", "leaves", "fur_flicker", "det8", "det24", "det120", "luma24", "luma120", "kept_min", "C1", "C1_frame", "near_n", "cam", "pulse", "held", "eyes_c", "quill_c"]


def rows():
    nE, nR, nC = near(B + "/nearcopy.jsonl"), near(M + "/rows/arms/nearcopy.jsonl"), near(M + "/rows/basech/nearcopy.jsonl")
    cr = crisp(B + "/crisp-recheck.jsonl")
    out = {}
    for cell, case, ea, ra in CELLS:
        for s in SEEDS:
            e, r = "mys-%s-10-%s-s%d" % (case, ea, s), "mys-%s-10-%s-s%d" % (case, ra, s)
            out[cell, "Euler", s] = {**t18.row(B, e), **nE.get(e, {}), **swim(B + "/" + e + ".swim.json"), **cr.get("E-%s-s%d" % (cell, s), {})}
            out[cell, "res_multistep", s] = {**t18.row(M + "/rows/arms", r), **nR.get(r, {}), **swim(M + "/rows/swim/" + r + ".json"), **cr.get("R-%s-s%d" % (cell, s), {})}
            if cell == "LK":
                c = "chlk-s%d-re" % s
                out[cell, "Chili", s] = {**t18.row(M + "/rows/basech", c), **nC.get("chlk-s%d" % s, {}), **swim(M + "/rows/swim/" + c + ".json"), **cr.get(c, {})}
    return out


def record_check():
    ok = {}
    print("%-22s %-28s %4s %4s %5s %-13s %-13s %-10s %-9s %7s  %s" % ("clip", "sampler", "fwd", "warn", "shift", "text sha256", "1418's text", "noise", "crc32", "render", "judged"))
    for cell, case, ea, ra in CELLS:
        for s in SEEDS:
            e, r = "mys-%s-10-%s-s%d" % (case, ea, s), "mys-%s-10-%s-s%d" % (case, ra, s)
            pe, pr = "%s/t1441/out/mys/%s.json" % (D, e), "%s/t1418/out/mys/%s.json" % (D, r)
            if not (os.path.exists(pe) and os.path.exists(pe[:-5] + ".yuv") and os.path.getsize(pe[:-5] + ".yuv") == 376233984):
                print("%-22s not rendered" % e); ok[cell, s] = False; continue
            a, b = json.load(open(pe)), json.load(open(pr))
            noise = a["noise_sha256"] == b["noise_sha256"]
            good = ("euler" in a["sampler"].lower() and a.get("res_multistep_steps") == 0 and a["ran_forwards"] == 8 and not a["warnings"]
                    and a["prompt_sha256"] == b["prompt_sha256"] and noise and a["video_shift"] == b["video_shift"] == 12.0
                    and a["audio_shift"] == 3.0 and a["weights"] == b["weights"] and sorted(a["pictures"]) == sorted(b["pictures"])
                    and not a["two_passes"] and a["frames"] == 243)
            ok[cell, s] = good
            print("%-22s %-28s %4d %4d %5s %-13s %-13s %-10s %-9s %6.1fs  %s" % (e, a["sampler"][:28], a["ran_forwards"], len(a["warnings"]), "%g/%g" % (a["video_shift"], a["audio_shift"]),
                  a["prompt_sha256"], b["prompt_sha256"], "same" if noise else "DIFFERS", a["crc32"], a["render_s"], "yes" if good else "NOT JUDGED"))
    return ok


def table(R):
    print("%-5s %-14s %-4s " % ("cell", "sampler", "seed") + " ".join("%8s" % c[:8] for c in COLS))
    for cell, _, _, _ in CELLS:
        for who in ("Euler", "res_multistep", "Chili"):
            rs = [R[cell, who, s] for s in SEEDS if (cell, who, s) in R]
            if not rs: continue
            for s in SEEDS:
                r = R[cell, who, s]
                print("%-5s %-14s %-4d " % (cell, who, s) + " ".join("%8s" % r.get(c, "-") for c in COLS))
            m = []
            for c in COLS:
                v = [x[c] for x in rs if isinstance(x.get(c), (int, float))]
                m.append("%8.3f" % (sum(v) / len(v)) if v and c != "C1_frame" else "%8s" % "-")
            print("%-5s %-14s %-4s " % (cell, who, "mean") + " ".join(m))
        print()


def lines(R, ok):
    def v(cell, who, c):
        return [R[cell, who, s].get(c) for s in SEEDS]
    def have(cell, cols):
        return all(ok.get((cell, s)) for s in SEEDS) and all(isinstance(x, (int, float)) for c in cols for x in v(cell, "Euler", c))
    hm = lambda b: "HOLDS" if b else "MISSES"
    mean = lambda x: sum(x) / len(x)
    print("== finding A (LK under Euler against Chili's locked clip chlk-sNN-re): the number lines ==")
    if have("LK", ["sign", "leaves", "fur_flicker", "kept_min", "near_n", "eyes_c"]):
        for name, c, lim in (("A1 sign flicker, mean of three seeds", "sign", 0.593), ("A2 leaves flicker, mean", "leaves", 0.433), ("A3 fur-window flicker, mean", "fur_flicker", 1.617)):
            x = mean(v("LK", "Euler", c))
            print("%-40s Euler %.3f (res_multistep %.3f), line: not above %.3f: %s" % (name, x, mean(v("LK", "res_multistep", c)), lim, hm(x <= lim + 1e-9)))
        k, ch = v("LK", "Euler", "kept_min"), (0.625, 0.629, 0.625)
        print("%-40s Euler %s (res_multistep %s), line: not below Chili's %s: %s" % ("A4 kept_min, seeds 44/42/43", "/".join("%.3f" % x for x in k), "/".join("%.3f" % x for x in v("LK", "res_multistep", "kept_min")),
              "/".join("%.3f" % x for x in ch), hm(all(a >= b for a, b in zip(k, ch)))))
        n = v("LK", "Euler", "near_n")
        print("%-40s Euler %s (Chili %s), line: none on any seed: %s" % ("A5 near-copy frames", "/".join(str(x) for x in n), "/".join(str(x) for x in v("LK", "Chili", "near_n")), hm(all(x == 0 for x in n))))
        e, c = v("LK", "Euler", "eyes_c"), v("LK", "Chili", "eyes_c")
        if all(isinstance(x, (int, float)) for x in c):
            ratio = [a / b for a, b in zip(e, c)]
            print("%-40s Euler %s, Chili %s, ratio %s, line: not more than 5 %% under Chili's: %s%s" % ("A6 band c at the eyes (all frames)", "/".join("%.3f" % x for x in e), "/".join("%.3f" % x for x in c),
                  "/".join("%.2f" % x for x in ratio), hm(all(x >= 0.95 for x in ratio)), "; over 5 % above on a seed: the 2x eye crop says which (look/eyes-lk.png)" if any(x > 1.05 for x in ratio) else ""))
        else:
            print("A6: Chili's eyes row is missing")
        print("A7 (looks at frames 24, 120, 200 and the last frame, diff videos): by eye, not in this table")
    else:
        print("LK: not all three seeds rendered, judged and measured: no line computed")
    print()
    print("== finding B (the repaint follows the clause): the number lines ==")
    for name, cell, want in (("B1 LKs repaints on at least one seed", "LKs", True), ("B2 LKN holds on all three", "LKN", False)):
        if not have(cell, ["kept_min", "C1"]):
            print("%s: not all three seeds rendered, judged and measured: no line computed" % name); continue
        k, c = v(cell, "Euler", "kept_min"), v(cell, "Euler", "C1")
        rep = [a < 0.50 or b > 10 for a, b in zip(k, c)]
        res = any(rep) if want else not any(rep)
        print("%-40s Euler kept_min %s, largest whole-frame change %s (res_multistep %s, %s); repaint by the two lines on seeds %s: %s" % (name, "/".join("%.3f" % x for x in k), "/".join("%.1f" % x for x in c),
              "/".join("%.3f" % x for x in v(cell, "res_multistep", "kept_min")), "/".join("%.1f" % x for x in v(cell, "res_multistep", "C1")),
              ",".join(str(s) for s, r in zip(SEEDS, rep) if r) or "none", hm(res)))
    print("the looks of B (frames 24, 120, 200, 242 and the diff videos): by eye, not in this table")


def samplers():
    print("Task 1418's clips by sampler, from the `sampler` field of each clip's record under /home/smarton/fasth3/data/t1418/out (read only).")
    print("%-5s %-9s %-5s %-14s %3s %-12s %-22s %s" % ("label", "case", "arm", "kind", "fwd", "seeds", "shift video/audio", "sampler"))
    g = {}
    for p in sorted(glob.glob(D + "/t1418/out/*/*.json")):
        try: d = json.load(open(p))
        except Exception: continue
        if "sampler" not in d: continue
        k = (os.path.basename(os.path.dirname(p)), d.get("case"), d.get("arm"), d.get("kind"), d.get("ran_forwards"), "%s/%s" % (d.get("video_shift"), d.get("audio_shift")),
             d.get("sampler") + (" + refine %s" % d["refine_forwards"] if d.get("refine_forwards") else "") + (" (two passes)" if d.get("two_passes") else ""))
        g.setdefault(k, []).append(d.get("seed"))
    for k, s in sorted(g.items(), key=lambda x: (x[0][0], str(x[0][1]), str(x[0][2]))):
        print("%-5s %-9s %-5s %-14s %3s %-12s %-22s %s" % (k[0], k[1], k[2], k[3], k[4], ",".join(str(x) for x in s), k[5], k[6]))


if __name__ == "__main__":
    if sys.argv[1:] == ["samplers"]:
        samplers(); sys.exit(0)
    import subprocess
    now = subprocess.run(["date", "+%H:%M PST %m-%d"], env={"TZ": "America/Los_Angeles"}, capture_output=True, text=True).stdout.strip()
    print("EULER-RECHECK.txt written %s by tt-project/t1441/recheck1441.py (task 1441, coordinator update of 08:57 PST 12-07)" % now)
    print("Mystic 8 as served (v1tm025, shift 12/3, Euler step, 8 forwards, one pass, 10 s 1344x768) on task 1418's locked-text cells,")
    print("requests, seeds and start noise of task 1418's res_multistep clips; rule: control2/RULE-ADDENDUM-EULER-RECHECK.txt (09:03 PST, before the job).")
    print("Every row is measured on x264 crf 17 frames with no filter (ours: from the lossless frames; Chili: its delivered mp4 encoded again the same way).")
    print("sign, leaves: first.py still windows; fur_flicker, det, luma: perframe.py BOX 100,330,320,240; kept_min: bgkept.py; C1 = largest whole-frame")
    print("change with its frame, near_n = near-copy frames (lossless frames); cam = swim.py camera path px/s; pulse, held %: cadence.py;")
    print("eyes_c, quill_c: crisp.py v2 band c, mean of frames 1-242 (Euler, res_multistep LK and Chili measured in one call here).")
    print()
    print("== records of the Euler clips against task 1418's records of the same cell and seed ==")
    ok = record_check()
    print()
    R = rows()
    table(R)
    lines(R, ok)
