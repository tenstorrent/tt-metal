#!/usr/bin/env python3
"""Task 1332: the fur-window table of the old Eros arms (RULE-OLDEROS-FUR.txt), with the whole-frame second view.

  furtable1332.py     -> <result>/TABLE-FUR.txt and rows-fur.json

Reads the rows fur1332.sh wrote with the chat's perframe.py (fur/ = BOX 100,330,320,240; pf16/ = whole frame; both
MARGIN=16), head.jsonl, rows.jsonl and pairs.jsonl of this task, the records of this task's clips, and task 1315's
TABLE-BLUR.txt and rows.jsonl for the arms it rendered (read only). An arm with a seed missing is listed as not
rendered. CPU only, seconds. Run through harness/bin/fasth3-cpu with python -I.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table1332 import ARMS, B, CHAT, R, SEEDS, mean, pair_rows, pst, read, seconds, sha  # noqa: E402

O = Path("/home/smarton/fasth3/data/t1332/out")
F7 = (0, 2, 4, 8, 12, 24, 120)
J = (8, 24, 120)
FUR = {8: 2.09, 24: 2.15, 120: 2.01}  # RULE-OLDEROS-FUR.txt F1: Console's fur row 2.39 / 2.45 / 2.31 less 0.3
WHOLE = {8: 1.20, 24: 1.32, 120: 1.22}  # RULE-OLDEROS.txt line 1 (the second view)
NOISE = {44: "66c38c4a09d8", 42: "86f4a49fd5b0", 43: "bf2f6280ec4b"}  # task 1315's start noise per seed
NEW = [  # key, clip stem, (label, arm), what it is, what shipping it would take
    ("g31", "q7a-ex4fl-10-g31", ("q7a", "g31"), "4 forwards on nodes 0 12 24 31 32 (last forward from 0.279)", "a tree change (the grid)"),
    ("g30", "q7a-ex4fl-10-g30", ("q7a", "g30"), "4 forwards on nodes 0 12 24 30 32 (last forward from 0.444)", "a tree change (the grid)"),
    ("p3031", "q7a-ex4fl-10-p3031", ("q7a", "p3031"), "served + 2 forwards from 0.444 then 0.279", "a tree change"),
    ("h-p31", "q7ah-ex4fl-10-p31", ("q7ah", "p31"), "served + 1 forward from 0.279, higher-fidelity matmuls", "a tree change + a load switch"),
]
ALL = list(ARMS) + NEW
REF = [("Console", "ttc", "TT Console LightX2V, its own export"), ("soe", "soe", "the chat's old Eros stream clip"),
       ("sem", "sem", "the chat's ErosMax stream clip (sharpened by serving)")]


def three(folder, stem, ext=""):
    rows = {}
    for s in SEEDS:
        p = folder / f"{stem}-s{s}{ext}.txt"
        if not p.exists() or not p.stat().st_size:
            return None
        rows[s] = read(p)
    fr = [f for f in (0, 2, 4, 8, 12, 24, 120) if all(f in rows[s]["detail"] for s in SEEDS)]
    return {"seeds": rows, "detail": {f: mean(rows[s]["detail"][f] for s in SEEDS) for f in fr},
            "luma": {f: mean(rows[s]["luma"][f] for s in SEEDS) for f in fr}, "flicker": mean(rows[s]["flicker"] for s in SEEDS)}


def jl(path, key):
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r[key]] = r
    return out


def record_seconds(label, arm):
    """Timed clips of one of this task's arms: the split 1315's table uses, means over the timed clips."""
    recs = [json.loads(p.read_text()) for s in SEEDS for p in [O / label / f"{label}-ex4fl-10-{arm}-s{s}.json"] if p.exists()]
    t = [r for r in recs if r.get("timed")]
    if not t:
        return recs, None
    def m(f):
        return mean(f(r) for r in t)
    sec = lambda r: r["sections_s"]  # noqa: E731
    return recs, {"n": len(t), "fwd": len(t[0]["step_s"]), "text": m(lambda r: sec(r)["encoder"]), "picture": m(lambda r: sec(r)["vae_encode"]),
                  "forwards": m(lambda r: sum(r["step_s"])), "setup": m(lambda r: sec(r)["denoising"] - sum(r["step_s"])),
                  "sound": m(lambda r: sec(r)["audio"]), "decode": m(lambda r: sec(r)["vae"]),
                  "residue": m(lambda r: r["render_s"] - sum(sec(r).values())), "clip": m(lambda r: r["render_s"]),
                  "dn_dec": m(lambda r: sec(r)["denoising"] + sec(r)["vae"]), "load1": m(lambda r: float(r["host"]["load1"]))}


def main():
    tool = CHAT / "perframe.py"
    fur = {k: (three(R / "fur", st), three(R / "fur", st, ".sharp")) for k, st, *_ in ALL}
    pf = {k: (three(R / "pf16", st), three(R / "pf16", st, ".sharp")) for k, st, *_ in ALL}
    rfur = {k: three(R / "fur", st) for k, st, _ in REF}
    rpf = {k: three(R / "pf16", st) for k, st, _ in REF}
    head, mine, old, pairs, oldpairs, oldsec = jl(R / "head.jsonl", "name"), jl(R / "rows.jsonl", "name"), jl(B / "rows.jsonl", "name"), jl(R / "pairs.jsonl", "label"), pair_rows(), seconds()
    sv, svw = fur["sv"][0], pf["sv"][0]
    out = [f"TABLE-FUR.txt  task 1332, old Eros (h3-10eros, q7a) against TT Console; written {pst(time.time())}",
           f"tool {tool} sha256 {sha(tool)}; MARGIN=16; fur window BOX=100,330,320,240; whole frame = no BOX",
           f"rule {R / 'RULE-OLDEROS-FUR.txt'} sha256 {sha(R / 'RULE-OLDEROS-FUR.txt')[:16]} (written 06:31 PST, before any fur read)",
           "export of every arm: x264 veryfast crf 17 mbtree=0 from the lossless frames (raw); 'sharp' = the same with unsharp=5:5:0.5:5:5:0",
           "clips: ex4 first+last-frame, 10 s (243 frames), 1344x768, seeds 44 42 43, same start noise; means are three-seed means", "",
           "1. Fur window: detail against the start picture at frames 0 2 4 8 12 24 120 | fur flicker | F1 at 8/24/120 against 2.09 / 2.15 / 2.01 | short by"]
    res = {"tool_sha256": sha(tool), "box": "100,330,320,240", "margin": 16, "fur_line": FUR, "arms": {}}
    for k, st, what in REF:
        if rfur[k]:
            out.append("  %-13s %s | %.3f   %s" % (k, " ".join("%.2f" % rfur[k]["detail"][f] for f in F7), rfur[k]["flicker"], what))
    verdict = {}
    for k, st, _cell, what, ship in ALL:
        raw, shp = fur[k]
        if not raw:
            out.append("  %-13s not rendered (a seed has no row)   %s" % (k, what))
            continue
        ok = {x: [r is not None and r["detail"][f] >= FUR[f] for f in J] for x, r in (("raw", raw), ("sharp", shp))}
        verdict[k] = "raw export" if all(ok["raw"]) else "with the sharpen only" if all(ok["sharp"]) else "not at all"
        for x, r in (("raw", raw), ("sharp", shp)):
            if r:
                out.append("  %-13s %s | %.3f | %s | %s" % (k + " " + x, " ".join("%.2f" % r["detail"][f] for f in F7), r["flicker"],
                           " ".join("pass" if o else "miss" for o in ok[x]), " ".join("%.2f" % max(0, FUR[f] - r["detail"][f]) for f in J)))
        res["arms"][k] = {"what": what, "ship": ship, "fur_raw": raw["detail"], "fur_sharp": shp and shp["detail"], "fur_flicker_raw": raw["flicker"],
                          "f1": verdict[k], "seeds_raw": {s: {f: raw["seeds"][s]["detail"][f] for f in J} for s in SEEDS}}
    out += ["", "2. Fur window per seed, raw, frames 8 / 24 / 120 (seed 44 | 42 | 43)"]
    for k, st, *_ in [(k, st) for k, st, _ in REF] + ALL:
        r = rfur.get(k) or (fur.get(k) or (None,))[0]
        if r:
            out.append("  %-9s %s" % (k, " | ".join(" / ".join("%.2f" % r["seeds"][s]["detail"][f] for f in J) for s in SEEDS)))
    out += ["", "3. Whole frame (the rule as first written, the second view): raw detail 0 / 8 / 24 / 120 | line 1.20 / 1.32 / 1.22 | flicker (ratio to served) | luma 8 / 24 / 120 | sharpened detail | sharpened flicker"]
    for k, st, _ in REF:
        if rpf[k]:
            out.append("  %-9s %s | - | %.3f | %s" % (k, " / ".join("%.2f" % rpf[k]["detail"][f] for f in (0, 8, 24, 120)), rpf[k]["flicker"], " / ".join("%+.1f" % rpf[k]["luma"][f] for f in J)))
    for k, *_ in ALL:
        raw, shp = pf[k]
        if not raw:
            continue
        ratio = raw["flicker"] / svw["flicker"] if svw else float("nan")
        out.append("  %-9s %s | %s | %.3f (%.3f) | %s | %s | %s" % (
            k, " / ".join("%.2f" % raw["detail"][f] for f in (0, 8, 24, 120)), " ".join("pass" if raw["detail"][f] >= WHOLE[f] else "miss" for f in J),
            raw["flicker"], ratio, " / ".join("%+.1f" % raw["luma"][f] for f in J),
            " / ".join("%.2f" % shp["detail"][f] for f in (0, 8, 24, 120)) if shp else "-", "%.3f" % shp["flicker"] if shp else "-"))
        if k in res["arms"]:
            res["arms"][k].update(whole_raw=raw["detail"], whole_flicker=raw["flicker"], whole_flicker_ratio=ratio, luma=raw["luma"])
    out += ["", "4. F4 flicker, raw: whole picture ratio to served (pass at or under 1.000) | fur window against served's %.3f" % (sv["flicker"] if sv else float("nan"))]
    for k, *_ in ALL[1:]:
        if fur[k][0] and pf[k][0] and sv and svw:
            a, b = pf[k][0]["flicker"] / svw["flicker"], fur[k][0]["flicker"]
            f4 = a <= 1.0 and b <= sv["flicker"]
            out.append("  %-9s %.3f %s | %.3f %s | F4 %s" % (k, a, "ok" if a <= 1.0 else "above", b, "ok" if b <= sv["flicker"] else "above", "pass" if f4 else "miss"))
            res["arms"][k]["f4"] = f4
    out += ["", "5. Head window shift (measure1260's shift, window 240,328,224,208): dy at frames 1 2 3 4 | D over frames 1-8, per seed 44 | 42 | 43 (positive = lower than frame 0)"]
    for k, st, *_ in ALL:
        h = [head.get(f"{st}-s{s}") for s in SEEDS]
        if all(h):
            out.append("  %-9s %s" % (k, " | ".join("%s  D %s" % (" ".join("%+d" % int(v) for v in x["dy_1_8"][:4]), x["D"]) for x in h)))
    out += ["", "6. Beside the served clip of the same seed (seeds 44 / 42 / 43): PSNR dB | PCC ; still-pixel flicker sign / leaves and last-frame PSNR (three-seed mean; measure1315's rows)"]
    for k, st, cell, *_ in ALL:
        rr = [mine.get(f"{st}-s{s}") or old.get(f"{st}-s{s}") for s in SEEDS]
        if k in dict((n[0], 1) for n in NEW):
            pp = [pairs.get(f"{st}-s{s}") for s in SEEDS]
        else:
            pp = [oldpairs.get((cell[0], cell[1], s)) for s in SEEDS]
            pp = [None if x and x.get("self") else x for x in pp]  # 1315's served row is raw against its own sharpened export
        a = " / ".join("%.1f" % p["psnr"] for p in pp) + " | " + " / ".join("%.4f" % p["pcc"] for p in pp) if all(pp) else "-"
        b = "%.2f / %.2f  last frame %.1f dB" % (mean(r["flicker"]["sign"] for r in rr), mean(r["flicker"]["leaves"] for r in rr), mean(r["last_psnr"] for r in rr)) if all(rr) else "-"
        if a != "-" or b != "-":
            out.append("  %-9s %s ; %s" % (k, a, b))
    out += ["", "7. Seconds, blx04 broker jobs, warm clips only (an arm's first clip in a process is left out): n | forwards x per-forward + text + picture + set-up + sound + decode + residue = clip | denoise + decode | over 8.0 s | host load1",
            "   (the arms task 1315 rendered: its jobs, from TABLE-BLUR.txt; this task's arms: its own jobs' records)"]
    for k, st, cell, *_ in ALL:
        recs, t = record_seconds(*cell) if k in [n[0] for n in NEW] else ([], oldsec.get(cell))
        if t:
            out.append("  %-9s %d | %d x %.2f + %.2f + %.2f + %.2f + %.2f + %.2f + %.2f = %.2f | %.2f | %+.2f | %.0f" % (
                k, t["n"], t["fwd"], t["forwards"] / t["fwd"], t["text"], t["picture"], t["setup"], t["sound"], t["decode"], t["residue"], t["clip"], t["dn_dec"], t["dn_dec"] - 8.0, t["load1"]))
            if k in res["arms"]:
                res["arms"][k]["seconds"] = t
    out += ["", "8. Records of this task's clips: seed | forwards run (+ refine) | video sigmas | refine sigmas | start noise as task 1315's | warnings"]
    for k, st, cell, *_ in NEW:
        recs, _t = record_seconds(*cell)
        for r in recs:
            n0 = r["noise_sha256"][0]["video"] if r.get("noise_sha256") else "?"
            out.append("  %-6s s%s | %s (+%s) %s| %s | %s | %s | %s" % (
                k, r["seed"], r.get("ran_forwards"), r.get("refine_forwards"), "timed " if r.get("timed") else "untimed ",
                " ".join("%.4g" % v for v in r.get("video_sigmas") or []), " ".join("%.4g" % v for v in r.get("refine_video_sigmas") or []) or "-",
                "same" if n0.startswith(NOISE[int(r["seed"])]) else "DIFFERENT " + n0[:12], r.get("warnings") or "none"))
    out += ["", "9. F1 per arm (fur line on the three-seed mean): passes on the raw export / with the sharpen only (never a pass by itself) / not at all"]
    out += ["  %-9s %s" % (k, v) for k, v in verdict.items()]
    out += ["  F3 (single strands in the 2x crops beside Console's, an AI look), F5 (window) and F6 (frames 0-11 sheets) are judged from crops/ and first/ and written in NOTES.md."]
    (R / "TABLE-FUR.txt").write_text("\n".join(out) + "\n")
    (R / "rows-fur.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
