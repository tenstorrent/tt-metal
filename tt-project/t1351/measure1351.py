#!/usr/bin/env python3
"""Task 1351: head rows, the table against RULE-ADD2 (control = 3 + 1 Euler) and RULE-ADD (served), and the note texts.

    measure1351.py head   <result> SHORT=<frames path without extension>...   -> <result>/rows/<SHORT>.json
    measure1351.py table  <result>                                             -> TABLE.txt, table.json, FIRST.txt
    measure1351.py bg     <result> <job text>                                  -> background/BACKGROUND.txt
    measure1351.py window <out.jpg> LABEL=<clip.yuv>...                        -> fur window drawn on frames 0 and 9
    measure1351.py vb     <result> <folder of VB logs E-s*.log S-s*.log>       -> RECIPE-VBENCH.txt

CPU only (python -I, under fasth3-cpu). The readings are perframe.py's printed decimals (tools/pf/<SHORT>.<export>.<window>.txt,
written by postg1351.sh) and task 1324's head reading (48 px search) on the raw export `st` and on the lossless frames.
exit of `table`: 0 = every arm has its 3 seeds (or the chain ended), 3 = still partial.
"""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1324"))
import measure1324 as M  # noqa: E402  (reading, planes, seconds, ACC, KEEP)

W, H = 1344, 768
SEEDS = (44, 42, 43)
F3 = (8, 24, 120)
BOX = (100, 330, 320, 240)
ARMS = [
    ("SRV", "served: one pass, 4 Euler"),
    ("CTL", "3 + 1 Euler (the recipe at sulphur)"),
    ("ALO", "a-lo: 3 + 1, full forward from 0.533"),
    ("AHI", "a-hi: 3 + 1, full forward from 0.975"),
    ("C41", "c-4p1: 4 + 1, full forward from 0.719"),
    ("D41", "d-4p1-lo: 4 + 1, full forward from 0.533"),
    ("E80", "e-s80 (own): 3 + 1, full forward from 0.80"),
    ("F88", "f-s88 (own): 3 + 1, full forward from 0.875"),
    ("BIG", "b-big: 3 + 1, small pass at 1120x640"),
]
TEXT = dict(ARMS)
NEEDS_TREE = ("E80", "F88")  # no serving key for their start level: a follow-up, not a recipe (RULE-ADD2 B2)
EPS = 1e-9


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def pf_read(path):
    """The first clip of one perframe.py output file."""
    out, cols = None, None
    for line in Path(path).read_text().splitlines():
        if line and not line[0].isspace() and " frames " in line:
            if out is not None:
                break
            m = re.search(r"still (\d+)% flicker ([\d.]+)", line)
            out = {"still": int(m.group(1)), "flicker": float(m.group(2))}
        elif out is not None and line.strip().startswith("frame"):
            cols = [int(x) for x in line.split(":", 1)[1].split()]
        elif out is not None and line.strip().startswith("detail"):
            out["detail"] = dict(zip(cols, [float(x) for x in line.split(":", 1)[1].split()]))
        elif out is not None and line.strip().startswith("luma"):
            out["luma"] = dict(zip(cols, [float(x) for x in line.split(":", 1)[1].split()]))
    assert out and "detail" in out and "luma" in out, path
    return out


# ---------------------------------------------------------------- head


def cmd_head(a):
    X = Path(a[0])
    (X / "rows").mkdir(parents=True, exist_ok=True)
    for item in a[1:]:
        short, base = item.split("=", 1)
        out = X / "rows" / f"{short}.json"
        if out.exists():
            continue
        rec = json.loads(Path(base + ".json").read_text())
        row = {"short": short, "token": rec.get("token"), "seed": rec.get("seed"), "seconds": M.seconds(rec),
               "to_denoise_s": rec.get("to_denoise_s"), "request_env": rec.get("request_env"),
               "video_sigmas": rec.get("video_sigmas"), "noise_sha256": rec.get("noise_sha256"),
               "upscale_log": rec.get("upscale_log"), "lowres_latent": rec.get("lowres_latent"),
               "program_cache_misses": rec.get("program_cache_misses"), "warnings": rec.get("warnings")}
        if not short.startswith("X6"):  # the head box is the hedgehog's
            with open(base + ".yuv", "rb") as f:
                raw = f.read(M.KEEP * W * H * 3 // 2)
            row["lossless"] = M.reading(M.planes(raw, W, H))
            mp4 = X / "clips" / f"{short}.st.mp4"
            got = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-frames:v", str(M.KEEP), "-vf", "scale=flags=" + M.ACC,
                                  "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
            row["export"] = M.reading(M.planes(got, W, H))
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.rename(out)
        print("head", short, "ok", flush=True)


# ---------------------------------------------------------------- table


def load(X):
    data = {}
    kinds = ("st.fur", "st.whole", "st.sharp.fur", "st.sharp.whole", "as8.fur", "as8.whole")
    for short, _ in ARMS:
        for s in SEEDS:
            name = f"{short}-s{s}"
            row = X / "rows" / f"{name}.json"
            files = {k: X / "tools" / "pf" / f"{name}.{k}.txt" for k in kinds}
            if not row.exists() or not all(files[k].exists() for k in kinds[:4]):
                continue
            d = {"row": json.loads(row.read_text())}
            if "export" not in d["row"]:
                continue
            for k, p in files.items():
                d[k] = pf_read(p) if p.exists() else None
            data.setdefault(short, {})[s] = d
    return data


def head_of(d, which="export"):
    r = d["row"][which]["r48"]
    sh = r["shift"]
    return {"T": r["T"], "D": r["D"], "pulse": r["pulse"], "edge": r["edge"],
            "J": round(max(math.hypot(*sh["1"]), math.hypot(*sh["2"])), 2)}


def stats(arm, seeds):
    det = lambda k: [round(mean(arm[s][k]["detail"][f] for s in seeds), 2) for f in F3]  # noqa: E731
    lum = lambda k: [round(mean(arm[s][k]["luma"][f] for s in seeds), 2) for f in F3]  # noqa: E731
    fl = lambda k: round(mean(arm[s][k]["flicker"] for s in seeds), 3)  # noqa: E731
    has8 = all(arm[s]["as8.fur"] and arm[s]["as8.whole"] for s in seeds)
    r_seed, r2_seed = {}, {}
    for s in seeds:
        p = arm[s]["st.fur"]
        r_seed[s] = p["flicker"] / mean(p["detail"][f] for f in F3)
        r2_seed[s] = p["flicker"] / mean(p["detail"][f] for f in (24, 120))
    sec = [arm[s]["row"]["seconds"] for s in seeds]
    steps = [x["step_s"] for x in sec]
    out = {
        "seeds": list(seeds),
        "fur_raw": det("st.fur"), "fur_sharp": det("st.sharp.fur"), "fur_as8": det("as8.fur") if has8 else None,
        "flick_fur_raw": fl("st.fur"), "flick_fur_sharp": fl("st.sharp.fur"),
        "flick_whole_raw": fl("st.whole"), "flick_whole_sharp": fl("st.sharp.whole"),
        "flick_fur_as8": fl("as8.fur") if has8 else None,
        "luma_raw": lum("st.whole"), "luma_as8": lum("as8.whole") if has8 else None,
        "R": round(mean(r_seed.values()), 3), "R2": round(mean(r2_seed.values()), 3),
        "R_seed": {s: round(v, 3) for s, v in r_seed.items()}, "R2_seed": {s: round(v, 3) for s, v in r2_seed.items()},
        "flick_fur_raw_seed": {s: arm[s]["st.fur"]["flicker"] for s in seeds},
        "head": {s: head_of(arm[s]) for s in seeds}, "head_lossless": {s: head_of(arm[s], "lossless") for s in seeds},
        "render_s": round(mean(x["render_s"] for x in sec), 3),
        "render_each": [x["render_s"] for x in sec],
        "sections_s": {k: round(mean(x["sections_s"].get(k, 0.0) for x in sec), 3) for k in sec[0]["sections_s"]},
        "step_s": [round(mean(st[i] for st in steps), 3) for i in range(min(len(st) for st in steps))],
        "upscaler_s": round(mean(x["upscaler_s"] for x in sec), 3),
        "residue_s": round(mean(x["residue_s"] for x in sec), 3),
        "decode": {k: round(mean((x.get("decode_profile") or {}).get(k, 0.0) for x in sec), 3)
                   for k in ("device", "host_prep", "readback", "readback_join", "blend", "total")},
        "load1": [round((x.get("host") or {}).get("load1", 0.0), 1) for x in sec],
        "forwards": ([sec[0]["lowres_forwards"], sec[0]["refine_forwards"]] if sec[0]["lowres_forwards"] or sec[0]["refine_forwards"]
                     else [len(sec[0]["step_s"]), 0]),  # one pass: all its forwards at full size, shown as N+0
    }
    return out


def head_cmp(a, ref, seeds):
    diff = {s: round(a["head"][s]["T"] - ref["head"][s]["T"], 2) for s in seeds}
    worse = sum(1 for v in diff.values() if v > 1.0)
    better = sum(1 for v in diff.values() if v < -1.0)
    jumps = [s for s in seeds if a["head"][s]["J"] >= 3.0 and a["head"][s]["J"] - ref["head"][s]["J"] > 1.0]
    return {"diff": diff, "worse": worse, "better": better, "mean": round(mean(diff.values()), 2), "jumps": jumps}


def no_loss(a, ref, seeds, with_fur_flicker):
    """The no-loss rows of an arm against a reference; returns (list of (row, ok, text), head compare)."""
    rows = []
    for name, key in (("fur detail raw", "fur_raw"), ("fur detail sharpened", "fur_sharp")):
        for f, x, y in zip(F3, a[key], ref[key]):
            rows.append((f"{name} f{f}", x - y >= -0.10 - EPS, f"{x:.2f} against {y:.2f} (limit {y - 0.10:.2f})"))
    for f, x, y in zip(F3, a["luma_raw"], ref["luma_raw"]):
        rows.append((f"brightness f{f}", abs(x) - abs(y) <= 1.0 + EPS, f"|{x:+.2f}| against |{y:+.2f}| (limit +1.0)"))
    keys = [("whole-frame flicker raw", "flick_whole_raw"), ("whole-frame flicker sharpened", "flick_whole_sharp")]
    if with_fur_flicker:
        keys += [("fur-window flicker raw", "flick_fur_raw"), ("fur-window flicker sharpened", "flick_fur_sharp")]
    for name, key in keys:
        x, y = a[key], ref[key]
        rows.append((name, x / y - 1.0 < 0.03 - EPS, f"{x:.3f} against {y:.3f} ({(x / y - 1) * 100:+.1f}%, limit under +3.0%)"))
    h = head_cmp(a, ref, seeds)
    rows.append(("head travel not worse", h["worse"] - h["better"] <= 0 and h["mean"] <= 1.0 + EPS,
                 f"worse {h['worse']}, better {h['better']}, mean diff {h['mean']:+.2f} px"))
    rows.append(("frame 1-2 step (D5 (e))", not h["jumps"], "no jump" if not h["jumps"] else f"jump on seed {h['jumps']}"))
    return rows, h


def judge(S, short, seeds):
    a, ctl, srv = S[short], S["CTL"], S["SRV"]
    v = {}
    # RULE-ADD2 B2 against CONTROL
    h1 = a["render_s"] <= 8.0 + EPS
    rows, h = no_loss(a, ctl, seeds, True)
    ga = a["flick_fur_raw"] <= ctl["flick_fur_raw"] * 0.970 + EPS
    gb = h["better"] - h["worse"] >= 1 and h["mean"] <= -1.0 + EPS
    v["B2"] = {"H1": h1, "H2a": ga, "H2b": gb, "H3": [(n, ok, t) for n, ok, t in rows], "head": h,
               "flick_ratio": round(a["flick_fur_raw"] / ctl["flick_fur_raw"], 3),
               "pass": bool(h1 and (ga or gb) and all(ok for _, ok, _ in rows))}
    # RULE-ADD A2 against SERVED (P1 fur, P2 flicker with the fur window, P3 brightness, P4 head, P5 seconds)
    rows2, h2 = no_loss(a, srv, seeds, True)
    v["A2"] = {"rows": rows2, "head": h2, "P5": h1, "pass": bool(h1 and all(ok for _, ok, _ in rows2))}
    return v


def fmt3(v, f="%.2f"):
    return " / ".join(f % x for x in v) if v else "-"


def cmd_table(a):
    X = Path(a[0])
    data = load(X)
    chain_done = (HERE / "g.done").exists() or os.environ.get("T1351_COMPLETE") == "1"
    L = []
    P = L.append
    P("TASK 1351: arms on top of two passes 3 small + 1 full Euler (ErosMax v1t, hedgehog ex4 first+last-frame clip,")
    P("10 s 243 frames 1344x768, seeds 44 42 43, the same start noise per seed in every arm, Euler everywhere).")
    P("Tree ltx-rt 4601c870464c (decode overlap 64 in every arm), blx04. Rules: RULE-ADD.txt, RULE-ADD2.txt (this folder).")
    P("Readings: /home/smarton/chat-run/perframe.py, fur window BOX=100,330,320,240 MARGIN=16, whole frame MARGIN=16;")
    P("3-seed means (detail, brightness 2 decimals; flicker 3). Exports: raw = `st` (serving's encoder settings, frames as")
    P("they are), sharpened = `st.sharp` (unsharp=5:5:0.5:5:5:0), as served = as8 (tone lift + 8-frame fade; shown, not judged).")
    P("Blur line (no verdict): fur detail raw 2.09 / 2.15 / 2.01; TT Console's own fur row 2.39 / 2.45 / 2.31.")
    P("")
    have = [s for s, _ in ARMS if s in data]
    full = [s for s in have if len(data[s]) == 3]
    missing = [s for s, _ in ARMS if s not in full]
    if missing:
        P("NOT COMPLETE: " + ", ".join(f"{s} ({len(data.get(s, {}))} of 3 seeds)" for s in missing))
        P("")
    S = {s: stats(data[s], SEEDS) for s in full}
    P("SECONDS A CLIP ON THE DEVICE (mean of the 3 timed clips; each block's first clip is a warm clip, not timed)")
    P("arm   small+full  render s   per clip           forwards s (mean per position)        enc   pic   denoise audio decode  upscaler residue | decode device / join / total | load1")
    for s in full:
        x = S[s]
        sec = x["sections_s"]
        P(f"{s:<5} {x['forwards'][0]}+{x['forwards'][1]:<8} {x['render_s']:>7.3f}   {fmt3(x['render_each'], '%.2f'):<18} "
          f"{' '.join('%.3f' % t for t in x['step_s']):<36} {sec.get('encoder', 0):.3f} {sec.get('vae_encode', 0):.3f} "
          f"{sec.get('denoising', 0):>6.3f} {sec.get('audio', 0):.3f} {sec.get('vae', 0):.3f}  {x['upscaler_s']:>6.3f}  {x['residue_s']:>6.3f}  | "
          f"{x['decode']['device']:.3f} / {x['decode']['readback_join']:.3f} / {x['decode']['total']:.3f} | {fmt3(x['load1'], '%.0f')}")
    P("reconcile: render = enc + pic + denoise + audio + decode + residue; denoise = sum of the forwards + what lies before the")
    P("first step end and between the passes (picture rows, upscaler, second-pass set-up: inside the first full forward's time).")
    P("")
    P("FUR DETAIL at frames 8 / 24 / 120 (fur window)")
    P("arm   raw (st)             sharpened (st.sharp)    as served (as8)")
    for s in full:
        x = S[s]
        P(f"{s:<5} {fmt3(x['fur_raw']):<20} {fmt3(x['fur_sharp']):<23} {fmt3(x['fur_as8'])}")
    P("")
    P("STILL-PIXEL FLICKER (3-seed mean) and FLICKER / DETAIL (RULE-ADD2 B3: R = F / mean(detail 8, 24, 120), R2 = F / mean(detail 24, 120);")
    P("fur window, raw export, mean of the per-seed ratios)")
    P("arm   fur raw (per seed 44 42 43)      xCTL   xSRV   fur sharp  whole raw  whole sharp  fur as8 |  R      xCTL   xSRV    R2     xCTL   xSRV")
    for s in full:
        x = S[s]
        rc = lambda k: (x[k] / S["CTL"][k] if "CTL" in S else float("nan"), x[k] / S["SRV"][k] if "SRV" in S else float("nan"))  # noqa: E731
        f8 = "%.3f" % x["flick_fur_as8"] if x["flick_fur_as8"] is not None else "-"
        P(f"{s:<5} {x['flick_fur_raw']:.3f} ({fmt3([x['flick_fur_raw_seed'][k] for k in SEEDS])})   {rc('flick_fur_raw')[0]:.3f}  {rc('flick_fur_raw')[1]:.3f}  "
          f"{x['flick_fur_sharp']:.3f}      {x['flick_whole_raw']:.3f}      {x['flick_whole_sharp']:.3f}        {f8:<6} | {x['R']:.3f}  {rc('R')[0]:.3f}  {rc('R')[1]:.3f}   "
          f"{x['R2']:.3f}  {rc('R2')[0]:.3f}  {rc('R2')[1]:.3f}")
    P("")
    P("BRIGHTNESS against the start picture at frames 8 / 24 / 120 (whole frame, grey levels)")
    P("arm   raw (st)                 as served (as8)")
    for s in full:
        P(f"{s:<5} {fmt3(S[s]['luma_raw'], '%+.2f'):<24} {fmt3(S[s]['luma_as8'], '%+.2f')}")
    P("")
    P("HEAD (task 1324's reading, 48 px search; raw export st; T = travel over frames 1..8 in px, D = duck, J = the frame 1-2 step of D5 (e),")
    P("pulse = task 1324's pose count; lossless T beside). Per seed 44 / 42 / 43.")
    P("arm   T                      diff to CTL (mean)          diff to SRV (mean)          D                J                pulse                 T lossless")
    for s in full:
        x = S[s]
        hv = lambda k, src="head": fmt3([x[src][q][k] for q in SEEDS], "%.1f")  # noqa: E731
        dc = head_cmp(x, S["CTL"], SEEDS) if "CTL" in S else None
        ds = head_cmp(x, S["SRV"], SEEDS) if "SRV" in S else None
        t = lambda h: (fmt3([h["diff"][q] for q in SEEDS], "%+.1f") + " (%+.2f)" % h["mean"]) if h else "-"  # noqa: E731
        edge = " edge!" if any(x["head"][q]["edge"] for q in SEEDS) else ""
        P(f"{s:<5} {hv('T'):<22} {t(dc):<27} {t(ds):<27} {hv('D'):<16} {hv('J'):<16} {hv('pulse'):<21} {hv('T', 'head_lossless')}{edge}")
    P("")
    pj = X / "pairs.jsonl"
    if pj.exists():
        P("FIRST PASS (PSNR mean over all frames, PCC every 8th frame; raw export; left clip named in the label)")
        for line in pj.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            P("  " + "  ".join(f"{k}={r[k]}" for k in r if not isinstance(r[k], (dict, list)))[:200])
        P("")
    verdicts, through = {}, []
    if "CTL" in S and "SRV" in S:
        P("VERDICTS")
        for s in full:
            if s in ("SRV", "CTL"):
                continue
            v = judge(S, s, SEEDS)
            verdicts[s] = v
            b = v["B2"]
            bad = [f"{n}: {t}" for n, ok, t in b["H3"] if not ok]
            gain = []
            if b["H2a"]:
                gain.append(f"fur-window flicker x{b['flick_ratio']:.3f} of control")
            if b["H2b"]:
                gain.append(f"head travel {b['head']['mean']:+.2f} px")
            P(f"{s} ({TEXT[s]}):")
            P(f"  RULE-ADD2 B2 against 3 + 1 Euler: {'THROUGH' if b['pass'] else 'NOT THROUGH'}; H1 seconds {S[s]['render_s']:.2f} "
              f"{'ok' if b['H1'] else 'OVER 8.0'}; H2 gain: {', '.join(gain) if gain else 'none (fur flicker x%.3f, head %+.2f px)' % (b['flick_ratio'], b['head']['mean'])}; "
              f"H3 losses: {'; '.join(bad) if bad else 'none'}")
            bad2 = [f"{n}: {t}" for n, ok, t in v["A2"]["rows"] if not ok]
            P(f"  RULE-ADD A2 against served: {'PASS' if v['A2']['pass'] else 'FAIL'}; misses: {'; '.join(bad2) if bad2 else 'none'}")
            if b["pass"]:
                through.append(s)
        # the control itself against served (the recipe's own 3-seed rows on this tree)
        rows2, h2 = no_loss(S["CTL"], S["SRV"], SEEDS, True)
        bad2 = [f"{n}: {t}" for n, ok, t in rows2 if not ok]
        P(f"CTL (3 + 1 Euler) against served, RULE-ADD A2 rows: misses: {'; '.join(bad2) if bad2 else 'none'}")
        verdicts["CTL"] = {"A2": {"rows": rows2, "head": h2}}
        through.sort(key=lambda s: verdicts[s]["B2"]["flick_ratio"])
        P("")
        if through:
            P(f"THROUGH ON 3 SEEDS: {', '.join(through)}; the 10 seeds go to {through[0]} (lowest raw fur-window flicker ratio, RULE-ADD A3)."
              + (" It needs a tree change for its key (a follow-up, RULE-ADD2 B2)." if through[0] in NEEDS_TREE else ""))
        else:
            P("THROUGH ON 3 SEEDS: none.")
    complete = not missing or chain_done
    (X / "TABLE.txt").write_text("\n".join(L) + "\n")
    (X / "table.json").write_text(json.dumps({"stats": S, "verdicts": verdicts, "through": through, "missing": missing,
                                              "complete": complete}, default=str))
    # the FIRST note
    if "CTL" in S and "SRV" in S:
        n = ["FIRST: task 1351, 3 seeds (44 42 43) of every arm, ex4 first+last 10 s 1344x768, same noise, Euler, ltx-rt 4601c870464c, raw export. "
             "arm: s a clip | fur-window flicker (x 3+1) | fur detail 8/24/120 | whole-frame flicker | brightness 8/24/120 | head travel diff to 3+1 | flicker/detail R"]
        for s in full:
            x = S[s]
            hc = head_cmp(x, S["CTL"], SEEDS)
            tail = ""
            if s in verdicts and "B2" in verdicts[s]:
                b = verdicts[s]["B2"]
                tail = " | " + ("THROUGH" if b["pass"] else "not through: " + ("over 8.0 s; " if not b["H1"] else "")
                                + ("no gain; " if not (b["H2a"] or b["H2b"]) else "")
                                + ", ".join(nm for nm, ok, _ in b["H3"] if not ok))
            n.append(f"{s} {x['forwards'][0]}+{x['forwards'][1]}: {x['render_s']:.2f} | {x['flick_fur_raw']:.3f} (x{x['flick_fur_raw'] / S['CTL']['flick_fur_raw']:.3f}) | "
                     f"{fmt3(x['fur_raw'])} | {x['flick_whole_raw']:.3f} | {fmt3(x['luma_raw'], '%+.1f')} | {hc['mean']:+.1f} px | {x['R']:.3f}{tail}")
        if missing:
            n.append("not measured: " + ", ".join(missing))
        n.append(("Through on 3 seeds: " + ", ".join(through) + f"; 10 seeds next for {through[0]}.") if through else "No arm is through on 3 seeds (rule RULE-ADD2 B2).")
        n.append("SRV = served one pass 4 Euler, CTL = 3 + 1 Euler; arms: ALO/AHI full forward from 0.53/0.975, C41/D41 4 + 1, E80/F88 from 0.80/0.875, BIG small pass 1120x640. "
                 f"Table: {X}/TABLE.txt")
        (X / "FIRST.txt").write_text("\n".join(n) + "\n")
    print("\n".join(L))
    return 0 if complete and "CTL" in S and "SRV" in S else 3


# ---------------------------------------------------------------- background


def cmd_bg(a):
    X = Path(a[0])
    job = a[1] if len(a) > 1 else ""
    rows = [json.loads(x) for x in (X / "background" / "rows.jsonl").read_text().splitlines() if x.strip()]
    out, states = [], []
    for r in rows:
        if not r.get("valid", True) or "ratio_own" not in r or "arm" not in r:
            why = r.get("why") or (r.get("dense") or {}).get("why") or (r.get("arm") or {}).get("why") or "pair does not count"
            states.append("not counted")
            out.append(f"{r.get('label')}: not counted ({why})")
            continue
        d, ar = r["dense"], r["arm"]
        cd, ca = d.get("cam_px", 0.0), ar.get("own", {}).get("cam_px", ar.get("cam_px", 0.0))
        keep = ar["static_frac"] / d["static_frac"] if d.get("static_frac") else float("nan")
        counted = min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca)
        outside = (r["ratio_own"] - 1 > 0.5) or (d.get("static_frac", 0) >= 0.15 and keep < 0.7)
        st = "not counted" if not counted else ("OUTSIDE" if outside else "inside")
        states.append(st)
        out.append(f"{r.get('label')}: swim ratio (3+1 over served, own mask) {r['ratio_own']:.2f}, still area kept {keep:.2f} "
                   f"(served {d.get('static_frac', 0):.2f}), camera px a frame served {cd:.2f} / 3+1 {ca:.2f}: {st}")
    if "OUTSIDE" in states:
        verdict = "FAILS (a pair is outside: the background swims)"
    elif states and all(s == "inside" for s in states):
        verdict = "HOLDS (every pair counts and is inside)"
    else:
        verdict = "OPEN (a pair does not count; not passed)"
    text = ("BACKGROUND: two passes 3 small + 1 full Euler against the served one-pass clip on a second scene with camera motion "
            "(mode-matrix case ex6, handheld orbit, first+last-frame, 10 s 1344x768, seeds 44 and 42, same noise, ErosMax v1t, "
            f"ltx-rt 4601c870464c, {job}). Tool tt-project/t990/bgstab.py, served as dense; raw and sharpened exports. "
            + " | ".join(out) + f". Row: {verdict}. Rule RULE-ADD2 B6 (written before the clips): a pair counts when both cameras "
            "move 0.5 px a frame or more and within 3x; outside when the swim ratio is over 1.5 or under 0.7 of the still area is kept. "
            f"Rows and pictures: {X}/background/")
    (X / "background" / "BACKGROUND.txt").write_text(text + "\n")
    (X / "background" / "verdict.json").write_text(json.dumps({"verdict": verdict, "states": states, "rows": rows}))
    print(text)


# ---------------------------------------------------------------- window sheet, VBench of the recipe


def cmd_window(a):
    out, items = a[0], [x.split("=", 1) for x in a[1:]]
    sw, sh = W // 2, H // 2
    sheet = Image.new("RGB", (2 * sw, len(items) * (sh + 18)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, (label, yuv) in enumerate(items):
        for j, n in enumerate((0, 9)):
            with open(yuv, "rb") as f:
                f.seek(n * W * H * 3 // 2)
                y = np.frombuffer(f.read(W * H), np.uint8).reshape(H, W)
            im = Image.fromarray(y, "L").convert("RGB").resize((sw, sh), Image.BICUBIC)
            d2 = ImageDraw.Draw(im)
            x0, y0, w, h = (v // 2 for v in BOX)
            d2.rectangle([x0, y0, x0 + w, y0 + h], outline=(255, 0, 0), width=2)
            sheet.paste(im, (j * sw, i * (sh + 18) + 18))
            dr.text((j * sw + 4, i * (sh + 18) + 3), f"{label}  frame {n}  (fur window in red)", fill="black")
    sheet.save(out, quality=90)
    print(out, sheet.size)


def cmd_vb(a):
    X, V = Path(a[0]), Path(a[1])
    got = {}
    for p in sorted(V.glob("*.log")):
        for line in p.read_text().splitlines():
            if line.startswith("VB "):
                r = json.loads(line[3:])
                arm, seed = r["tag"].split(".")[0].split("-s")
                got.setdefault(arm, {})[int(seed)] = r
    seeds = sorted(set(got.get("E", {})) & set(got.get("S", {})))
    dims = ("subject_consistency", "background_consistency", "imaging_quality")
    L = [f"VBench of the recipe (3 + 1 Euler = E) against served (S), sharpened exports, {len(seeds)} seeds {seeds}; logs {V}"]
    ok_all = bool(seeds)
    for dname in dims:
        e, s = mean(got["E"][k][dname] for k in seeds), mean(got["S"][k][dname] for k in seeds)
        ok = e - s >= -0.005
        ok_all = ok_all and ok
        L.append(f"  {dname}: 3+1 {e:.4f}, served {s:.4f}, diff {e - s:+.4f} ({'ok' if ok else 'LOWER by more than 0.005'}); "
                 f"per seed diff " + " ".join("%+.3f" % (got["E"][k][dname] - got["S"][k][dname]) for k in seeds))
    L.append("  row (D7 (5): not lower than served by more than 0.005 on each dimension): " + ("HOLDS" if ok_all else "FAILS"))
    (X / "RECIPE-VBENCH.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit({"head": cmd_head, "table": cmd_table, "bg": cmd_bg, "window": cmd_window, "vb": cmd_vb}[sys.argv[1]](sys.argv[2:]) or 0)
