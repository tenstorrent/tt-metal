#!/usr/bin/env python3
"""table1318.py: TABLE-3SEEDS.txt, pairs.html and rows-3seeds.json of task #1318.

Reads the row files measure1318.py wrote (rows/<cell>-s<seed>.json and -sharp.json), the clip records, the four broker
logs, perframe.txt (the chat's tool as fixed 02:50 PST 12-05) and looks.json (what was seen on the sheets: seam, still
windows, the look, the recommendation). Judges each cell per seed and in the mean by RULE-SHAPES.txt as written, with
its sound line read as RULE-SHAPES-READING.txt says. `table1318.py draft` prints the verdicts without writing.
"""
import datetime
import hashlib
import html
import json
import re
import statistics
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/t1318")
S = Path("/home/smarton/fasth3/private/two-pass-shapes")
X = S / "three-seeds"
T = Path(__file__).resolve().parent
LOGS = Path("/var/log/tt-device-broker")
SEEDS = (42, 44, 43)
CELLS = {
    "p768x1344-4s": (4, 768, 1344, 107),
    "p768x1344-5s": (5, 768, 1344, 124),
    "p768x1344-6s": (6, 768, 1344, 158),
    "p768x1344-8s": (8, 768, 1344, 192),
    "sq768x768-4s": (4, 768, 768, 107),
    "sq768x768-8s": (8, 768, 768, 192),
    "sq768x768-10s": (10, 768, 768, 243),
    "sq768x768-15s": (15, 768, 768, 362),
}
JOBS = {716: "2026-12-05_105838_716.log", 717: "2026-12-05_105930_717.log", 719: "2026-12-05_111844_719.log",
        721: "2026-12-05_113331_721.log"}
ONE_SEED = {  # TABLE-SHAPES.txt, seed 44 on tree 68ead95632ea (two-pass | one pass seconds, verdict)
    "p768x1344-4s": "7.27 | 5.63, NOT WORSE", "p768x1344-5s": "8.31 | 6.41, NOT WORSE",
    "p768x1344-6s": "9.64 | 8.33, BETTER", "p768x1344-8s": "11.20 | 9.76, NOT WORSE",
    "sq768x768-4s": "6.15 | 3.18, BETTER", "sq768x768-8s": "picture better; left off for the sound line's old reading",
    "sq768x768-10s": "7.40 | 6.10, BETTER", "sq768x768-15s": "11.68 | 10.82, BETTER",
}


def label(cell):
    sec, w, h, _ = CELLS[cell]
    return f"{sec} s {w}x{h}"


def names(cell, seed):
    sec, w, h, _ = CELLS[cell]
    return f"v1t-ex4s-{sec}-{w}x{h}-f6-eu-s{seed}", f"v1t-ex4s-{sec}-{w}x{h}-f8-2p-s{seed}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pst(ts=None):
    t = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc) if ts else datetime.datetime.now(datetime.timezone.utc)
    return (t - datetime.timedelta(hours=8)).strftime("%H:%M PST %Y-%m-%d")


def jobs():
    """Per job: status, exit code, wait, runtime, and the seconds of each clip it kept."""
    out = {}
    for j, f in JOBS.items():
        text = (LOGS / f).read_text(errors="replace")
        tail = text[-3000:]
        g = lambda pat: (re.search(pat, tail) or [None, "?"])[1]
        kept = {m[1]: float(m[2]) for m in re.finditer(r"T1253 kept (\S+): ([0-9.]+) s", text)}
        errs = [l for l in text.splitlines() if re.search(r"\| *(error|ERROR|critical) *\||Traceback", l)]
        out[j] = {"status": g(r"STATUS:\s*(\S+)"), "exit": g(r"EXIT CODE:\s*(-?\d+)"), "wait_s": g(r"WAIT TIME:\s*([0-9.]+)"),
                  "runtime_s": g(r"RUNTIME:\s*([0-9.]+)"), "kept": kept, "error_lines": len(errs),
                  "tracebacks": sum("Traceback" in l for l in errs), "log": str(LOGS / f)}
    return out


def job_of(clip, render_s, J):
    hit = [j for j, v in J.items() if clip in v["kept"] and abs(v["kept"][clip] - render_s) < 0.0015]
    return hit[-1] if hit else None


def dv(one, two):
    """RULE-SHAPES.txt (iv) on detail and luma; the same lines as measure1318.detail_verdict, with the figures named."""
    worse, better, why = [], [], []
    at = one["at"]
    for k in ("hair", "edge"):
        r = [two[k][i] / one[k][i] for i in (1, 2, 3)]
        if min(r) < 0.9:
            worse.append(f"{k} detail")
            why.append(f"{k} x" + " ".join(f"{x:.2f}" for x in r) + f" at frames {at[1]} {at[2]} {at[3]} (bound x0.90)")
        elif min(r) > 1.1:
            better.append(f"{k} detail")
    d = [abs(two["luma"][i]) - abs(one["luma"][i]) for i in (1, 2, 3)]
    if max(d) > 2:
        worse.append("luma")
        why.append("luma " + " ".join(f"{x:+.1f}" for x in d) + f" grey levels further at frames {at[1]} {at[2]} {at[3]} (bound +2)")
    elif max(d) < -2:
        better.append("luma")
    v = ("worse: " + ", ".join(worse)) if worse else ("better: " + ", ".join(better)) if better else "same"
    return v, "; ".join(why)


def ratios(one, two):
    h = " ".join(f"{two['hair'][i] / one['hair'][i]:.2f}" for i in (1, 2, 3))
    e = " ".join(f"{two['edge'][i] / one['edge'][i]:.2f}" for i in (1, 2, 3))
    d = " ".join(f"{abs(two['luma'][i]) - abs(one['luma'][i]):+.1f}" for i in (1, 2, 3))
    return f"hair x{h}, edge x{e}, luma {d} grey levels further (+) or closer (-)"


def nums(v, f="{:g}"):
    return " ".join(f.format(x) for x in v)


def perframe():
    """perframe.txt -> {mp4 name: {"still": .., "flicker": .., "detail": {frame: v}, "luma": {frame: v}}}"""
    p = X / "perframe.txt"
    out, cur, frames = {}, None, []
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        m = re.match(r"(\S+\.mp4) frames (\d+) still ([0-9.]+)% flicker ([0-9.]+)", line.strip())
        if m:
            cur = out.setdefault(Path(m[1]).name, {"still": float(m[3]), "flicker": float(m[4])})
            continue
        m = re.match(r"\s*(frame|detail|luma)\s*:(.*)", line)
        if m and cur is not None:
            v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m[2])]
            if m[1] == "frame":
                frames = [int(x) for x in v]
            else:
                cur[m[1]] = dict(zip(frames, v))
    return out


def timeline(tag, t, steps, rec, job):
    sec = t["sections_s"]
    dp = rec.get("decode_profile") or {}
    if len(steps) == 6:
        fw = statistics.median(steps[1:])
        split = f"set-up {steps[0] - fw:.2f} s (first step minus a steady forward), a forward {fw:.3f} s"
    else:
        sm, fu = statistics.median(steps[1:8]), statistics.median(steps[9:])
        split = (f"small pass: set-up {steps[0] - sm:.2f} s, a forward {sm:.3f} s; first full step {steps[8]:.3f} s "
                 f"(it holds the learned upscale and the full pass's set-up), a full forward {fu:.3f} s")
    dec = (f"decode device {dp.get('device', 0):.2f} s, read-back {dp.get('readback', 0):.2f} s, joining {dp.get('blend', 0):.2f} s"
           if dp else "decode split not recorded")
    return (f"  {tag}: {t['render_s']:.3f} s a clip ({t['forwards']} forwards, {t['sampler']}); steps {t['steps_sum_s']:.3f} s over {t['steps']}; "
            f"stages {sec} = {t['sections_sum_s']:.3f} s; residue {t['residue_s']:.3f} s; compiled or traced again: "
            f"{'no' if not t['cache_misses'] else 'YES (' + str(t['cache_misses']) + ')'}\n"
            f"      {split}; {dec}; host load {rec.get('host', {}).get('load1', 0):.0f}; blx04 job {job}")


def soundline(s):
    return (f"      sound: peak {s['peak']:.3f}, rms {s['rms']:.4f}, samples at full scale (>= 0.999) {s['full_scale_samples']}, "
            f"longest run {s['longest_run']} (on the sound as saved before export; exported mp4 peak {s['mp4_peak']:.3f}): "
            f"{'present' if s['present'] else 'SILENT'}, {'not clipped' if s['longest_run'] < 3 else 'CLIPPED'} by the reading")


def picline(tag, a, mo):
    return (f"  {tag}: hair {nums(a['hair'])} | edge {nums(a['edge'])} | luma {nums(a['luma'])} | windows text {a['flicker_text']:g} "
            f"leaves {a['flicker_leaves']:g} (drift {mo['drift_text']:g} {mo['drift_leaves']:g}) | block shake {mo['shake_q25_med'][1]:g}, "
            f"after a shift {mo['moved_q25_med'][1]:g}")


def endline(a):
    b, r = a["bottom_rows"], a["right_cols"]
    return (f"      last 8 frames: step/median {nums(a['end_step'])}; luma {nums(a['end_luma'])}; bottom rows jump "
            f"{b['edge16_max_jump']:g} (inside p99 {b['inside_p99_jump']:g}), right columns {r['edge16_max_jump']:g} ({r['inside_p99_jump']:g})")


def seamflags(a):
    f = []
    if a["bottom_rows"]["edge16_max_jump"] > a["bottom_rows"]["inside_p99_jump"]:
        f.append("bottom rows above the inside p99")
    if a["right_cols"]["edge16_max_jump"] > a["right_cols"]["inside_p99_jump"]:
        f.append("right columns above the inside p99")
    if min(a["end_step"]) < 0.03:
        f.append("a last-8 step under 0.03 of the median (frozen frame?)")
    if max(a["end_step"]) > 4:
        f.append("a last-8 step over 4x the median (flash?)")
    if max(abs(x - y) for x, y in zip(a["end_luma"], a["end_luma"][1:])) > 3:
        f.append("a last-8 luma step over 3 grey levels (flash?)")
    return f


def judge(cell, seed, J, L, PF):
    rp, sp = D / "rows" / f"{cell}-s{seed}.json", D / "rows" / f"{cell}-s{seed}-sharp.json"
    if not rp.exists():
        return {"cell": cell, "seed": seed, "verdict": "NOT MEASURED", "pass": None, "lines": [f"{cell} seed {seed}: row file missing"]}
    r = json.loads(rp.read_text())
    if "one" not in r:
        return {"cell": cell, "seed": seed, "verdict": "NOT RENDERED", "pass": None, "lines": [f"{cell} seed {seed}: {json.dumps(r)[:300]}"]}
    s = json.loads(sp.read_text()) if sp.exists() else None
    c1, c2 = names(cell, seed)
    rec1, rec2 = (json.loads((D / "out" / "v1t" / f"{c}.json").read_text()) for c in (c1, c2))
    j1, j2 = job_of(c1, r["one_time"]["render_s"], J), job_of(c2, r["two_time"]["render_s"], J)
    look = (L.get("cells", {}).get(cell, {}).get("seeds", {}) or {}).get(str(seed), {})
    one, two = r["one"], r["two"]
    v, why = dv(one, two)
    assert v == r["detail_verdict"], (cell, seed, v, r["detail_verdict"])
    still_t, still_l = look.get("text_still", False), look.get("leaves_still", False)
    fl = []
    if still_t and two["flicker_text"] > 1.15 * one["flicker_text"]:
        fl.append(f"text flicker {two['flicker_text']:g} | {one['flicker_text']:g} (bound x1.15)")
    if still_l and two["flicker_leaves"] > 1.15 * one["flicker_leaves"]:
        fl.append(f"leaves flicker {two['flicker_leaves']:g} | {one['flicker_leaves']:g} (bound x1.15)")
    a_ok = j2 is not None and J[j2]["exit"] == "0"
    b_ok, c_ok = r["log_ok"], r["frames_ok"] and r["two_sound"]["ok"]
    seam = look.get("seam")
    letters = {"a": a_ok, "b": b_ok, "c": c_ok, "d": (None if seam is None else not seam),
               "e": not (v.startswith("worse") or fl)}
    if not a_ok:
        verdict = "FAILS (ii) a"
    elif not b_ok:
        verdict = "FAILS (ii) b"
    elif not c_ok:
        verdict = "FAILS (ii) c"
    elif seam:
        verdict = "FAILS (ii) d: seam"
    elif seam is None:
        verdict = "LOOK NOT RECORDED"
    elif not letters["e"]:
        verdict = "MISS: runs, worse than one pass (" + "; ".join([why] * bool(why) + fl) + ")"
    else:
        verdict = "PASS: " + ("better (" + v[8:] + ")" if v.startswith("better") else "same as one pass")
    ok = None if verdict == "LOOK NOT RECORDED" else verdict.startswith("PASS")
    served = flip = None
    if s:
        sv, swhy = dv(s["one_sharp"], two)
        served = {"verdict": sv, "why": swhy, "ratios": ratios(s["one_sharp"], two)}
        flip = bool(ok) and sv.startswith("worse")
    t1, t2 = r["one_time"], r["two_time"]
    w = [f"{label(cell)} seed {seed}: {verdict}"]
    w.append(f"  two-pass | one pass: {t2['render_s']:.2f} | {t1['render_s']:.2f} s a clip. Against one pass: {ratios(one, two)} "
             f"at frames {one['at'][1]} {one['at'][2]} {one['at'][3]}.")
    w.append(f"  (ii) a job {j2} exit {J[j2]['exit'] if j2 else '?'} (one pass: job {j1} exit {J[j1]['exit'] if j1 else '?'}); "
             f"b the three log lines: {'yes' if b_ok else 'NO'}; c {two['frames']} frames at {r['size'][0]}x{r['size'][1]} "
             f"(asked {r['asked_frames']}), sound {'present, not clipped' if r['two_sound']['ok'] else 'NOT OK'}; "
             f"d seam: {'not recorded' if seam is None else ('SEAM' if seam else 'none')}"
             f"{' (' + look['seam_note'] + ')' if look.get('seam_note') else ''}; same start noise: {'yes' if r['same_start_noise'] else 'NO'}")
    w.append(f"  log: {t2['log']}")
    w.append(timeline("one pass", t1, r["one_steps"], rec1, j1))
    w.append(soundline(r["one_sound"]))
    w.append(timeline("two-pass", t2, r["two_steps"], rec2, j2))
    w.append(soundline(r["two_sound"]))
    w.append(f"  frames {one['at']}; detail = share of the start picture's, luma = offset in grey levels")
    w.append(picline("one pass", one, r["one_motion"]))
    w.append(endline(one))
    if s:
        w.append(picline("one pass sharpened as served", s["one_sharp"], s["one_sharp_motion"]))
    w.append(picline("two-pass", two, r["two_motion"]))
    w.append(endline(two))
    fl2 = seamflags(two)
    if fl2:
        w.append(f"      seam numbers to look at (two-pass): {'; '.join(fl2)}; one pass: {'; '.join(seamflags(one)) or 'none'}")
    w.append(f"  windows: text {'still' if still_t else 'not still'}, leaves {'still' if still_l else 'not still'} in both clips"
             f"{' (their numbers are not flicker numbers, RULE addition of 15:16 PST 12-03)' if not (still_t and still_l) else ''}; "
             f"block shake two-pass over one pass x{r['two_motion']['shake_q25_med'][1] / max(r['one_motion']['shake_q25_med'][1], 1e-9):.2f}, "
             f"after a shift x{r['two_motion']['moved_q25_med'][1] / max(r['one_motion']['moved_q25_med'][1], 1e-9):.2f} (supporting, no bound)")
    if PF:
        sec, wd, ht, _ = CELLS[cell]
        row = []
        for tag, nm in (("one pass", r["clips"][0]), ("one pass sharpened", s["clips"][0] if s else None), ("two-pass", r["clips"][1])):
            p = PF.get(nm or "")
            if p and "detail" in p:
                fr = [f for f in (0, 8, 24, 120) if f in p["detail"]]
                row.append(f"{tag} " + " ".join(f"{p['detail'][f]:.2f}" for f in fr) + f" (still-pixel flicker {p['flicker']:g})")
        if row:
            w.append("  perframe.py (the chat's tool as fixed, true units; detail at frames 0 8 24 120 where the clip has them): " + " | ".join(row))
    if served:
        w.append(f"  against one pass as served (sharpened): {served['verdict']}. {served['ratios']}."
                 f"{' THE RESULT FLIPS when one pass is read as served.' if flip else ''}")
    w.append(f"  look: {look.get('look', 'not recorded')}")
    w.append(f"  first pass only: PSNR {r['first_pass']['psnr_db']} dB, PCC {r['first_pass']['pcc']}, audio cosine {r['first_pass']['audio_cos']}")
    w.append(f"  pair: clips/{r['clips'][2]}" + (f"\n  pair, one pass as served: clips/{s['clips'][1]}" if s else ""))
    return {"cell": cell, "seed": seed, "verdict": verdict, "pass": ok, "letters": letters, "detail_verdict": v, "why": why,
            "two_s": t2["render_s"], "one_s": t1["render_s"], "jobs": [j1, j2], "served": served, "flips_as_served": flip,
            "one": one, "two": two, "one_sharp": s["one_sharp"] if s else None, "clips": r["clips"] + (s["clips"] if s else []),
            "shake_ratio": r["two_motion"]["shake_q25_med"][1] / max(r["one_motion"]["shake_q25_med"][1], 1e-9),
            "host_load": [rec1.get("host", {}).get("load1"), rec2.get("host", {}).get("load1")], "lines": w}


def mean_of(rows, key):
    out = {"at": rows[0][key]["at"]}
    for k in ("hair", "edge", "luma"):
        out[k] = [round(statistics.mean(r[key][k][i] for r in rows), 3) for i in range(4)]
    return out


def cell_block(cell, J, L, PF):
    rows = [judge(cell, s, J, L, PF) for s in SEEDS]
    done = [r for r in rows if r.get("one")]
    mean = None
    if len(done) == len(SEEDS):
        m1, m2 = mean_of(done, "one"), mean_of(done, "two")
        v, why = dv(m1, m2)
        mean = {"one": m1, "two": m2, "verdict": v, "why": why, "pass": not v.startswith("worse"),
                "two_s": round(statistics.mean(r["two_s"] for r in done), 2), "one_s": round(statistics.mean(r["one_s"] for r in done), 2)}
        if all(r["one_sharp"] for r in done):
            sv, swhy = dv(mean_of(done, "one_sharp"), m2)
            mean["served"] = {"verdict": sv, "why": swhy, "ratios": ratios(mean_of(done, "one_sharp"), m2)}
    lc = L.get("cells", {}).get(cell, {})
    passes = [r["pass"] for r in rows]
    return {"cell": cell, "rows": rows, "mean": mean, "passes": passes, "recommendation": lc.get("recommendation", "NOT WRITTEN"),
            "note": lc.get("note", "")}


def short(r):
    v = r["verdict"]
    return ("PASS better" if v.startswith("PASS: better") else "PASS same" if v.startswith("PASS") else
            "MISS " + r["detail_verdict"][7:] if v.startswith("MISS") else v)


def table(blocks, J, L):
    o = []
    o.append("TABLE-3SEEDS.txt  task #1318: two passes for portrait (768x1344) and square (768x768) on three seeds, ErosMax")
    o.append(f"Written {pst()}. Rule: ../RULE-SHAPES.txt as written (sha256 {sha(S / 'RULE-SHAPES.txt')[:16]}, not rewritten);")
    o.append("its sound line (ii) c is read as ../RULE-SHAPES-READING.txt says (no run of 3 or more samples in a row at full scale,")
    o.append("0.999 and above, in one channel; checked on the sound as saved before export). The one-seed rows are in ../TABLE-SHAPES.txt.")
    o.append("")
    o.append("Tree: ltx-rt landing f08d45a1ebf12d3838515acd790ec42a60e6e1cf as built")
    o.append("      https://github.com/tenstorrent/tt-metal/commit/f08d45a1ebf12d3838515acd790ec42a60e6e1cf")
    o.append("      The clips are without the three later ltx-rt commits d38be857ad21, 988af3f8762d and 1f60777b73a1 (the chunk-join fix).")
    o.append("      Seed 44 was rendered again on this tree (TABLE-SHAPES.txt's seed-44 clips are of tree 68ead95632ea).")
    o.append("Device: blx04, through its broker, four jobs of 600 s at most, one model load each:")
    for j, v in J.items():
        o.append(f"      job {j}: {v['status']}, exit {v['exit']}, waited {v['wait_s']} s, ran {v['runtime_s']} s, {len(v['kept'])} clips kept, "
                 f"error-level lines {v['error_lines']}, tracebacks {v['tracebacks']}")
    o.append("      Job 717 ended with exit 7: its own planned stop by the clock before a clip that no longer fitted (resumable; the")
    o.append("      test itself passed). Job 719 rendered the rest. Because (ii) a asks for exit 0, the square 4 s and 8 s clips of job")
    o.append("      717 were rendered again in job 721 (exit 0) and the rows use job 721's clips. The square 10 s one-pass clips are job")
    o.append("      717's (finished and kept before the stop); their two-pass clips are job 719's (exit 0). Each row names its jobs.")
    o.append("      Each job's log has one error-level line, 'mesh_partition of tensor dim 3 along mesh axis 0, which already shards dim")
    o.append("      0', logged (not raised) while the job's first warm-up clip traced its first decode. It belongs to an untimed warm-up")
    o.append("      clip, to no clip in a row. No traceback in any job.")
    o.append("Request: start-picture job, hedgehog ex4 first.jpg cover-cropped to the size, seeds 42, 44 and 43, the same start noise")
    o.append("  in both arms of a seed (the noise hashes are equal in every row).")
    o.append("  one pass  = as served: ErosMax (file v1t) 6 Euler forwards, served load switches.")
    o.append("  two-pass  = the recipe's keys: 8 LCM forwards at 2/3 size, learned latent upscale, 3 LCM forwards at full size.")
    o.append("Seconds a clip are blx04's, the timed request of a shape (a warm-up request of the same shape and arm ran before it;")
    hl = [x for bl in blocks for r in bl["rows"] for x in (r.get("host_load") or []) if x is not None]
    o.append(f"  arms ran as blocks). Host load was {min(hl):.0f} to {max(hl):.0f} from other projects' work while the clips rendered, and this task's own")
    sp = max(max(r[k] for r in bl["rows"]) - min(r[k] for r in bl["rows"]) for bl in blocks for k in ("two_s", "one_s"))
    o.append(f"  CPU measure ran beside jobs 719 and 721, so the seconds are rough: the same shape and arm spread by up to {sp:.1f} s over")
    o.append("  its three seeds. Each row gives the host load.")
    o.append("Measured on the export: x264 veryfast crf 17, mbtree=0, yuv420p, no sharpen, from the lossless frames.")
    o.append("One pass as served: serving exports one-pass ErosMax clips with -vf unsharp=5:5:0.5:5:5:0 and two-pass clips without it")
    o.append("  (serving's main aca13af825f1, read by run 4799). The rule is judged on the unsharpened pair, as written. Beside each")
    o.append("  one-pass row stands the same clip exported with that sharpen, and each row says whether the result flips when one")
    o.append("  pass is read as served. The sharpen raises the detail measure by itself: frame 0 of the sharpened one pass reads 1.7")
    o.append("  times the unsharpened one (1.4 to 2.0 times the picture). Two passes with the same sharpen was not measured.")
    o.append("Scale (the chat's finding of 02:50 PST 12-05): these rows do not use perframe.py or bands.py. They use")
    o.append("  tt-project/t1253/measure1253.py, the code of TABLE-SHAPES.txt's rows: it reads the Y plane as stored and expands it to")
    o.append("  0..255 before comparing with the picture, so detail is in true units, the same scale as TABLE-SHAPES.txt's rows and as")
    o.append("  the fixed perframe.py. Luma offsets are in full-range grey levels. The window numbers and block shake are read on")
    o.append("  ffmpeg's grey conversion (window numbers 1.164, block figures 1.356 times stored-Y levels, both arms alike; used as")
    if (X / "perframe.txt").exists():
        o.append("  ratios). As a cross-check every export was also read with perframe.py as it is now, all arms in one run: perframe.txt.")
    else:
        o.append("  ratios). A cross-check read of every export with perframe.py as it is now (all arms in one run, perframe.txt beside")
        o.append("  this table) was still running when this table was written; no verdict uses it.")
    for p in ("/home/smarton/chat-run/perframe.py", "/home/smarton/chat-run/bands.py", "/home/smarton/chat-run/first.py",
              str(T.parent / "t1253" / "measure1253.py"), str(T / "measure1318.py")):
        o.append(f"  sha256 {sha(p)}  {p}")
    o.append("Flicker: at 768x1344 and 768x768 the rule's two windows do not sit on a still region in either arm (RULE addition of")
    o.append("  15:16 PST 12-03; looked at again on the window sheets of 768x1344 5 s and 768x768 10 s on all three seeds, crops/<cell>-win3.png;")
    o.append("  the other shapes rest on that addition and on the drift figures of their rows), so their numbers are")
    o.append("  not flicker numbers and do not enter the verdict. Block shake and block step after a shift stand beside them as")
    o.append("  supporting figures without a bound.")
    o.append("VBench is not run in this task (the rule's own line). PSNR, PCC and audio cosine are first pass only.")
    o.append(f"Looked at: {L.get('watched', 'not recorded')}")
    o.append("")
    o.append("=== SUMMARY (by the rule as written; one row per shape) ===")
    o.append(f"{'shape':<14}{'seed 42':<31}{'seed 44':<31}{'seed 43':<31}{'mean of 3':<22}{'two | one (s, mean)':<21}{'one pass as served':<37}recommendation")
    for b in blocks:
        m = b["mean"]
        mv = "-" if not m else ("PASS " + m["verdict"].split(":")[0] if m["pass"] else "MISS " + m["verdict"][7:])
        fl = [r["seed"] for r in b["rows"] if r.get("flips_as_served")]
        sw = sum(1 for r in b["rows"] if r.get("served") and r["served"]["verdict"].startswith("worse"))
        sv = f"worse on {sw} of 3" + (f", flips s{' s'.join(map(str, fl))}" if fl else "")
        o.append(f"{label(b['cell']):<14}" + "".join(f"{short(r):<31}" for r in b["rows"]) + f"{mv:<22}"
                 + (f"{m['two_s']:.2f} | {m['one_s']:.2f}" if m else "-").ljust(21) + f"{sv:<37}{b['recommendation']}")
    o.append("")
    o.append("PASS = runs two-pass and is not worse than one pass by (iv); MISS = runs, worse than one pass (the measure is named).")
    o.append("One-seed rows of TABLE-SHAPES.txt (seed 44, tree 68ead95632ea; two-pass | one pass seconds, verdict):")
    for c, v in ONE_SEED.items():
        o.append(f"  {label(c):<13} {v}")
    o.append("")
    o.append("=== PER SHAPE ===")
    for b in blocks:
        m = b["mean"]
        o.append(f"{label(b['cell'])} ({b['cell']}): seeds 42 | 44 | 43: " + " | ".join(short(r) for r in b["rows"]))
        if m:
            o.append(f"  mean of the three seeds: {'PASS' if m['pass'] else 'MISS'} ({m['verdict']}{'; ' + m['why'] if m['why'] else ''}). "
                     f"{ratios(m['one'], m['two'])}. Seconds {m['two_s']:.2f} | {m['one_s']:.2f}.")
            if m.get("served"):
                o.append(f"  mean against one pass as served: {m['served']['verdict']}. {m['served']['ratios']}.")
        o.append(f"  recommendation: {b['recommendation']}")
        if b["note"]:
            o.append(f"  {b['note']}")
        o.append(f"  sheets: crops/{b['cell']}-open3.png, -end3.png, -win3.png, -hair3.png (rows: seed 42, 44, 43; one pass above two-pass)")
    o.append("")
    o.append("=== ROWS (every number) ===")
    for b in blocks:
        for r in b["rows"]:
            o.extend(r["lines"])
            o.append("")
    return "\n".join(o) + "\n"


def page(blocks):
    e = html.escape
    o = ["<!doctype html><meta charset='utf-8'><title>Two passes on three seeds: portrait and square (task 1318)</title>",
         "<style>body{font:15px sans-serif;margin:20px;max-width:1320px}video{display:block;margin:6px 0 4px}h2{margin-top:36px}"
         ".miss{color:#b00020;font-weight:bold}.pass{color:#0a6b2d;font-weight:bold}p{margin:4px 0}small{color:#444}</style>",
         "<h1>Two passes against one pass, ErosMax, portrait 768x1344 and square 768x768, seeds 42, 44, 43</h1>",
         f"<p>Task 1318, written {pst()}. In every pair: <b>left one pass</b> (6 Euler forwards, as served), <b>right two passes</b> "
         "(8 small + 3 full LCM forwards). Same start noise per seed. Export: x264 veryfast crf 17, no sharpen. The second pair of "
         "each seed has the one-pass side exported with serving's sharpen (unsharp 5:5:0.5), as a user gets it today. "
         "Rows: <a href='TABLE-3SEEDS.txt'>TABLE-3SEEDS.txt</a>.</p>"]
    for b in blocks:
        o.append(f"<h2 id='{b['cell']}'>{e(label(b['cell']))}</h2><p>Recommendation: {e(b['recommendation'])}</p>")
        o.append(f"<p><small>sheets: " + " ".join(f"<a href='crops/{b['cell']}-{k}3.png'>{k}</a>" for k in ("open", "end", "win", "hair")) + "</small></p>")
        for r in b["rows"]:
            if not r.get("clips"):
                o.append(f"<p>seed {r['seed']}: {e(r['verdict'])}</p>")
                continue
            cls = "pass" if r["pass"] else "miss"
            o.append(f"<h3>{e(label(b['cell']))}, seed {r['seed']}: <span class='{cls}'>{e(r['verdict'])}</span></h3>")
            o.append(f"<p>two-pass {r['two_s']:.2f} s | one pass {r['one_s']:.2f} s a clip. Left one pass | right two passes.</p>")
            o.append(f"<video controls loop muted preload='none' width='1280' src='clips/{r['clips'][2]}'></video>")
            if len(r["clips"]) > 4:
                sv = r["served"]["verdict"] if r.get("served") else ""
                o.append(f"<p>Left one pass sharpened as served | right two passes. Against one pass as served: {e(sv)}.</p>")
                o.append(f"<video controls loop muted preload='none' width='1280' src='clips/{r['clips'][4]}'></video>")
            o.append("<p><small>single clips: " + " ".join(f"<a href='clips/{c}'>{e(c)}</a>" for c in r["clips"][:2]) + "</small></p>")
    return "\n".join(o) + "\n"


def main():
    J = jobs()
    lp = T / "looks.json"
    L = json.loads(lp.read_text()) if lp.exists() else {}
    PF = perframe()
    blocks = [cell_block(c, J, L, PF) for c in CELLS]
    if sys.argv[1:2] == ["draft"]:
        for b in blocks:
            m = b["mean"]
            print(b["cell"], "|", " | ".join(f"s{r['seed']} {r['verdict'][:110]}" for r in b["rows"]))
            if m:
                print("   mean:", m["verdict"], m["why"], "| served:", (m.get("served") or {}).get("verdict"), "| s", m["two_s"], m["one_s"])
            for r in b["rows"]:
                if r.get("one"):
                    print(f"   s{r['seed']} {ratios(r['one'], r['two'])} | served {r['served']['verdict'] if r['served'] else '-'} | "
                          f"shake x{r['shake_ratio']:.2f} | flags {seamflags(r['two'])} | {r['two_s']} {r['one_s']}")
        return 0
    bad = [f"{b['cell']} s{r['seed']}: {r['verdict']}" for b in blocks for r in b["rows"] if r["pass"] is None]
    bad += [f"{b['cell']}: no recommendation" for b in blocks if b["recommendation"] == "NOT WRITTEN"]
    if bad:
        print("table1318: not written, open points:", *bad, sep="\n  ")
        return 1
    for name, text in (("TABLE-3SEEDS.txt", table(blocks, J, L)), ("pairs.html", page(blocks))):
        tmp = X / (name + ".tmp")
        tmp.write_text(text)
        tmp.rename(X / name)
    slim = [{"cell": b["cell"], "recommendation": b["recommendation"], "mean": b["mean"],
             "seeds": {str(r["seed"]): {k: r[k] for k in r if k != "lines"} for r in b["rows"]}} for b in blocks]
    (X / "rows-3seeds.json").write_text(json.dumps({"written": pst(), "jobs": {j: {k: v[k] for k in v if k != "kept"} for j, v in J.items()},
                                                    "cells": slim}, indent=1))
    missing = [c for b in blocks for r in b["rows"] for c in r.get("clips", []) if not (X / "clips" / c).exists()]
    print(f"table1318: wrote {X}/TABLE-3SEEDS.txt ({len(table(blocks, J, L).splitlines())} lines), pairs.html, rows-3seeds.json; "
          f"clips missing: {missing or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
