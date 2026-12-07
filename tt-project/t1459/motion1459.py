#!/usr/bin/env python3
"""t1459: the motion-scene rows and the price rows of RULE.txt Addenda 4 and 5 (arm B1 = the first-latent hold).

  motion1459.py grid
      2x grids of the hedgehog's head window and of the motion scene's start picture, to place the eye and
      subject windows by eye (look/tmp/).
  motion1459.py scene TAG LABEL DENSE [SEED,SEED]
      motion scene ex2 of one label (mys with dense eu, v1td with dense lc): raw exports and over-diff videos,
      m1 bgstab ratio_own of S and B1 against dense, m2 mean |frame - previous| of the whole clip and of frames
      1-4 and 5-8, m3 the subject's frames 0-12 of the arms one above the other, m4 seconds, m5 kept_min.
  motion1459.py price TAG S=label:token B1=label:token P=label:token
      hedgehog ex4 clips already exported: head-window mean |frame - previous| over frames 1-4 and 5-8 with B1
      and P as shares of S, kept_min, and 2x eye crops at frames 4, 6 and 8 (start picture | S | B1 | P).
Run through fasth3-cpu with python -I. Writes under /home/smarton/fasth3/private/head-dip/t1459/."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure1459 as ms  # noqa: E402  (the export's encoder line, over-diff, grey, bgstab, seconds)

m, X, W, H = ms.m, ms.X, ms.W, ms.H
OUT = Path(os.environ.get("T1459_OUT") or "/home/smarton/fasth3/data/t1459/out")
EX2 = "/home/smarton/fasth3/data/t1431/frames/ex2-first.png"
REF_OUT = Path("/home/smarton/fasth3/data/t1431/out")  # task 1431's records and clips: read only, never written
REF_CLIPS = Path("/home/smarton/fasth3/private/head-dip/t1431/clips")


def locate(name):
    """(record, exported clip, own) of a clip name: this task's own under OUT and X/clips (exported here when
    absent), else task 1431's record and export of the same name, read only. None when neither holds it."""
    label = name.split("-")[0]
    rec = OUT / label / f"{name}.json"
    if rec.exists():
        r = json.loads(rec.read_text())
        mp4 = X / "clips" / f"{name}.mp4"
        return r, (mp4 if mp4.exists() else ms.export(OUT / label, name, r, OUT / label / f"{name}.yuv")), True
    rec, mp4 = REF_OUT / label / f"{name}.json", REF_CLIPS / f"{name}.mp4"
    if rec.exists() and mp4.exists():
        return json.loads(rec.read_text()), mp4, False
    return None
KEPT = "/home/smarton/chat-run/bgkept.py"
EYE = (272, 384, 160, 96)  # x, y, w, h: the hedgehog's eyes, inside the head window
Z = 2  # the eye crops are enlarged 2x
SUBJECT = (592, 80, 384, 384)  # ex2: the man's head and chest
ARMS = (("S", "2p"), ("B1", "2k"))
SEEDS = (44, 42, 43)


def mad(g, win=None):
    """mean |frame - previous| per frame t >= 1 (grey levels), whole frame or one window."""
    if win:
        x0, y0, w, h = win
        g = g[:, y0 : y0 + h, x0 : x0 + w]
    return [float(np.abs(g[t].astype(np.int16) - g[t - 1].astype(np.int16)).mean()) for t in range(1, len(g))]


def kept(clips):
    p = subprocess.run([sys.executable, "-I", KEPT, *map(str, clips)], capture_output=True, text=True)
    res = {}
    for ln in p.stdout.splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        res[r["clip"]] = r
    return [res.get(Path(c).name, {}) for c in clips]


def strip(mp4, win, n=13, scale=0.5):
    x0, y0, w, h = win
    g = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(mp4), "-map", "0:v:0", "-vf",
                        f"select='lt(n\\,{n})',crop={w}:{h}:{x0}:{y0}", "-vsync", "0", "-frames:v", str(n), "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout  # fmt: skip
    q = np.frombuffer(g, np.uint8).reshape(-1, h, w, 3)
    tw, th = int(w * scale), int(h * scale)
    out = Image.new("RGB", (tw * len(q), th))
    for i, f in enumerate(q):
        out.paste(Image.fromarray(f).resize((tw, th), Image.BICUBIC), (i * tw, 0))
    return out


def stack(rows, dst):
    bar = 20
    out = Image.new("RGB", (max(im.width for _, im in rows), sum(im.height + bar for _, im in rows)), "black")
    dr, y = ImageDraw.Draw(out), 0
    for name, im in rows:
        dr.text((6, y + 4), name, fill="white")
        out.paste(im, (0, y + bar))
        y += im.height + bar
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    return str(dst)


def do_grid():
    tmp = X / "look" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    x0, y0, w, h = m.HEAD
    im = Image.open(ms.PIC).convert("RGB").resize((W, H), Image.BICUBIC).crop((x0, y0, x0 + w, y0 + h)).resize((4 * w, 4 * h))
    dr = ImageDraw.Draw(im)
    for gx in range(0, w, 16):
        dr.line([(4 * gx, 0), (4 * gx, 4 * h)], fill=(255, 255, 0))
        dr.text((4 * gx + 2, 2), str(x0 + gx), fill=(255, 255, 0))
    for gy in range(0, h, 16):
        dr.line([(0, 4 * gy), (4 * w, 4 * gy)], fill=(255, 255, 0))
        dr.text((2, 4 * gy + 2), str(y0 + gy), fill=(255, 255, 0))
    im.save(tmp / "eye-grid.png")
    im = Image.open(EX2).convert("RGB").resize((W, H), Image.BICUBIC)
    dr = ImageDraw.Draw(im)
    for gx in range(0, W, 96):
        dr.line([(gx, 0), (gx, H)], fill=(255, 255, 0))
        dr.text((gx + 2, 2), str(gx), fill=(255, 255, 0))
    for gy in range(0, H, 96):
        dr.line([(0, gy), (W, gy)], fill=(255, 255, 0))
        dr.text((2, gy + 2), str(gy), fill=(255, 255, 0))
    im.save(tmp / "ex2-grid.png")
    print("wrote", tmp / "eye-grid.png", tmp / "ex2-grid.png")


def do_scene(tag, label, dense, seeds):
    # T1459_SCENE_BASE: the label of an earlier job that holds S and the dense clip; T1459_SCENE_B: the token read
    # in the B1 column (2j = MINIMAX_H3_FIRST_LATENT_HOLD=small, the rule's B6)
    base, tok_b = os.environ.get("T1459_SCENE_BASE", label), os.environ.get("T1459_SCENE_B", "2k")
    hold = {"2k": "1", "2j": "small"}.get(tok_b, "?")
    src = OUT / label
    arms = (("S", "2p"), ("B1", tok_b), (ms.ARM[dense], dense))
    for d in ("clips", "look"):
        (X / d).mkdir(parents=True, exist_ok=True)
    res, pairs, lines = {}, [], []
    for seed in seeds:
        # S of the same job where it rendered one (RULE.txt Addendum 7), else the base job's
        own = {a for a, tok in arms if (OUT / label / f"{label}-ex2s-10-f8-{tok}-s{seed}.json").exists()} | {"B1"}
        names = {a: f"{label if a in own else base}-ex2s-10-f8-{tok}-s{seed}" for a, tok in arms}
        if base != label:
            print(f"scene: seed {seed} S from {'the same job' if 'S' in own else 'job ' + base}", flush=True)
        if not all((OUT / n.split("-")[0] / f"{n}.json").exists() for n in names.values()):
            print(f"scene: seed {seed} lacks an arm under {src}, left out", flush=True)
            continue
        row, sheet = {}, []
        for a, name in names.items():
            t0 = time.time()
            src = OUT / name.split("-")[0]
            rec = json.loads((src / f"{name}.json").read_text())
            mp4 = X / "clips" / f"{name}.mp4"
            mp4 = mp4 if mp4.exists() else ms.export(src, name, rec, src / f"{name}.yuv")
            ms.over_diff(mp4, name)
            g = ms.grey(mp4)
            assert len(g) == rec["frames"], (name, len(g), rec["frames"])
            d, ds = mad(g), mad(g[:13], SUBJECT)
            row[a] = {"name": name, "clip": str(mp4), "frames": len(g), "render_s": float(rec["render_s"]),
                      "timed": bool(rec.get("timed")), "noise": (rec.get("noise_sha256") or [{}])[0].get("video"),
                      "anchors": rec.get("anchors"), "mad_all": float(np.mean(d)), "mad_1_4": float(np.mean(d[0:4])),
                      "mad_5_8": float(np.mean(d[4:8])), "mad_t1_12": [round(v, 2) for v in d[:12]],
                      "subject_t1_12": [round(v, 2) for v in ds[:12]]}  # fmt: skip
            sheet.append((f"{tag} motion scene seed {seed}  {a}  frames 0-12 of the subject window {SUBJECT}", strip(mp4, SUBJECT)))
            del g
            print(f"scene {name}: mad all {row[a]['mad_all']:.3f} f1-4 {row[a]['mad_1_4']:.3f} ({time.time() - t0:.0f} s)", flush=True)
        for a, k in zip(names, kept([row[a]["clip"] for a in names])):
            row[a]["kept"] = k
        row["sheet"] = stack(sheet, X / "look" / f"ex2-{label}-s{seed}-f0-12.png")
        dn = ms.ARM[dense]
        pairs += [(f"{a}-s{seed}", row[dn]["clip"], row[a]["clip"]) for a, _ in ARMS]
        res[seed] = row
    bg = {}
    if pairs:
        ms.background(f"motion-{label}", pairs)
        for ln in (X / f"bg-motion-{label}.jsonl").read_text().splitlines():
            r = json.loads(ln)
            bg[r["label"]] = {"valid": r.get("valid"), "ratio_own": r.get("ratio_own"), "ratio": r.get("ratio"),
                              "cam_dense": (r.get("dense") or {}).get("cam_px"), "cam_arm": (r.get("arm") or {}).get("cam_px"),
                              "swim_dense": (r.get("dense") or {}).get("swim_mean"), "swim_arm": (r.get("arm") or {}).get("swim_mean")}  # fmt: skip
    dn = ms.ARM[dense]
    lines.append(f"{tag}, motion scene ex2 (beach bar, the man breathes and turns), 10 s 1344x768, start-picture job; "
                 f"S two passes as served, B1 = S + MINIMAX_H3_FIRST_LATENT_HOLD={hold} (token {tok_b}), {dn} dense one pass; "
                 f"written {time.strftime('%Y-%m-%d %H:%M PST', time.gmtime(time.time() - 8 * 3600))}")  # fmt: skip
    lines.append("seed arm  m2 mean |frame - previous|: whole clip | frames 1-4 | frames 5-8 (share of S)   "
                 "per frame t1..t12   m5 kept_min (25/50/75/100 %)   m4 s/clip   same noise as S")
    for seed, row in res.items():
        s = row["S"]
        for a in row:
            if a == "sheet":
                continue
            r, k = row[a], row[a].get("kept") or {}
            lines.append(f"{seed}  {a:3s}  {r['mad_all']:.3f} ({r['mad_all'] / s['mad_all']:.2f}) | {r['mad_1_4']:.3f} "
                         f"({r['mad_1_4'] / s['mad_1_4']:.2f}) | {r['mad_5_8']:.3f} ({r['mad_5_8'] / s['mad_5_8']:.2f})   "
                         + " ".join(f"{v:.2f}" for v in r["mad_t1_12"])
                         + f"   {k.get('kept_min')} ({k.get('kept_25')}/{k.get('kept_50')}/{k.get('kept_75')}/{k.get('kept_100')})"
                         f"   {r['render_s']:.2f}{'' if r['timed'] else ' (untimed)'}   {'yes' if r['noise'] == s['noise'] else 'no'}")  # fmt: skip
    lines.append("m1 bgstab against the dense clip (a pair counts only when both cameras move 0.5 px a frame or more)")
    for label_, b in bg.items():
        lines.append(f"  {label_}: valid {b['valid']} ratio_own {b['ratio_own']} ratio {b['ratio']} camera px/frame dense "
                     f"{b['cam_dense']} arm {b['cam_arm']} swim dense {b['swim_dense']} arm {b['swim_arm']}")  # fmt: skip
    lines.append("subject window per frame t1..t12 (mean |frame - previous|)")
    for seed, row in res.items():
        for a in row:
            if a != "sheet":
                lines.append(f"  {seed} {a:3s} " + " ".join(f"{v:.2f}" for v in row[a]["subject_t1_12"]))
    lines.append("Files (raw x264 veryfast crf 17 mbtree=0; <clip>-over-diff.mp4 = the colour video with |frame - the one before| x8 below)")
    for seed, row in res.items():
        lines.append(f"  seed {seed} f0-12: {row['sheet']}")
        for a in row:
            if a != "sheet":
                lines.append(f"  seed {seed} {a}: {row[a]['clip']}  {row[a]['clip'][:-4]}-over-diff.mp4")
    ms.save(X / f"rows-motion-{label}.json", {"rows": {str(k): v for k, v in res.items()}, "bg": bg})
    (X / f"rows-motion-{label}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(ln[:260] for ln in lines))


def do_price(tag, arms):
    (X / "look").mkdir(parents=True, exist_ok=True)
    pic = Image.open(ms.PIC).convert("RGB").resize((W, H), Image.BICUBIC)
    ex, ey, ew, eh = EYE
    cols = (4, 6, 8)
    sel = "+".join(f"eq(n\\,{t})" for t in cols)
    lines = [f"{tag}, hedgehog ex4, 10 s 1344x768: the price of the hold. Head window {m.HEAD}, mean |frame - previous| "
             f"in grey levels over frames 1-4 and 5-8 (share of S), per frame t1..t8, kept_min; written "
             f"{time.strftime('%Y-%m-%d %H:%M PST', time.gmtime(time.time() - 8 * 3600))}"]  # fmt: skip
    res = {}
    for seed in SEEDS:
        clips = {a: X / "clips" / f"{label}-ex4s-10-f8-{tok}-s{seed}.mp4" for a, label, tok in arms}
        clips = {a: c for a, c in clips.items() if c.exists()}
        if "S" not in clips:
            continue
        row = {}
        for a, c in clips.items():
            g = ms.grey(c, "select='lt(n\\,9)'")
            d = mad(g, m.HEAD)
            row[a] = {"f1_4": float(np.mean(d[0:4])), "f5_8": float(np.mean(d[4:8])), "t": [round(v, 2) for v in d]}
        for a, k in zip(clips, kept(list(clips.values()))):
            row[a]["kept"] = k
        sheet = Image.new("RGB", (Z * ew * (len(clips) + 1), Z * eh * len(cols)))
        for ci, (a, c) in enumerate([("picture", None)] + list(clips.items())):
            if c is None:
                q = [pic.crop((ex, ey, ex + ew, ey + eh))] * len(cols)
            else:
                raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(c), "-map", "0:v:0", "-vf",
                                      f"select='{sel}',crop={ew}:{eh}:{ex}:{ey}", "-vsync", "0", "-frames:v", str(len(cols)),
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout  # fmt: skip
                q = [Image.fromarray(v) for v in np.frombuffer(raw, np.uint8).reshape(-1, eh, ew, 3)]
            for ri, im in enumerate(q):
                im = im.resize((Z * ew, Z * eh), Image.BICUBIC)
                ImageDraw.Draw(im).text((4, 4), f"{a} s{seed} f{cols[ri]}", fill=(255, 255, 0))
                sheet.paste(im, (ci * Z * ew, ri * Z * eh))
        row["sheet"] = str(X / "look" / f"eyes-{tag}-s{seed}.png")
        sheet.save(row["sheet"])
        res[seed] = row
        s = row["S"]
        for a in clips:
            r, k = row[a], row[a].get("kept") or {}
            lines.append(f"  s{seed} {a:3s} f1-4 {r['f1_4']:.3f} ({r['f1_4'] / s['f1_4']:.2f})  f5-8 {r['f5_8']:.3f} "
                         f"({r['f5_8'] / s['f5_8']:.2f})  t1..t8 " + " ".join(f"{v:.2f}" for v in r["t"])
                         + f"  kept_min {k.get('kept_min')}")  # fmt: skip
        lines.append(f"  s{seed} eyes at frames 4, 6, 8 (2x crops of window {EYE}; picture | " + " | ".join(clips) + f"): {row['sheet']}")
    for a, _, _ in arms:
        v = [res[s][a]["kept"].get("kept_min") for s in res if a in res[s] and res[s][a].get("kept")]
        if v and all(x is not None for x in v):
            lines.append(f"  kept_min {a}: mean {np.mean(v):.3f} over seeds " + " ".join(f"{x:.3f}" for x in v))
    ms.save(X / f"rows-price-{tag}.json", {str(k): v for k, v in res.items()})
    (X / f"rows-price-{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(ln[:260] for ln in lines))


def copies(d, lim):
    """near-copy frames (RULE.txt Addendum 6): t with d[t] under lim x the median of its neighbours, median >= 2.0."""
    out = []
    for i, v in enumerate(d):
        nb = [d[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(d)]
        med = float(np.median(nb))
        if med >= 2.0 and v < lim * med:
            out.append(i + 1)  # d[0] is frame 1
    return out


def do_copies(tag, cells):
    """m6: near-copy frames of each exported clip, frames 1-12 and 13 to the end."""
    lines = [
        f"{tag}: near-copy frames (m6, RULE.txt Addendum 6): frame t whose whole-frame mean |frame - previous| is under "
        f"0.25 of the median of frames t-2, t-1, t+1, t+2 when that median is 2.0 grey levels or more; "
        f"count in frames 1-12 | 13-end (the same at 0.50, decides nothing); written {time.strftime('%Y-%m-%d %H:%M PST', time.gmtime(time.time() - 8 * 3600))}"  # fmt: skip
    ]
    res = {}
    for cell, names in cells:
        res[cell] = {}
        for arm, name in names:
            mp4 = locate(name)[1]  # this task's own clip (exported here when absent), else task 1431's, read only
            d = mad(ms.grey(mp4))
            c25, c50 = copies(d, 0.25), copies(d, 0.50)
            a, b = [t for t in c25 if t <= 12], [t for t in c25 if t > 12]
            a5, b5 = [t for t in c50 if t <= 12], [t for t in c50 if t > 12]
            res[cell][arm] = {"name": name, "frames": len(d) + 1, "early": a, "late": b, "early50": a5, "late50": b5}
            lines.append(
                f"  {cell} {arm:<3} {len(a)} | {len(b)}  ({len(a5)} | {len(b5)})  frames 1-12: {a or '-'}  "
                f"first of 13-end: {b[:8] or '-'}  [{name}]"
            )
            print(lines[-1], flush=True)
        for b in ("B1", "B6", "B7", "B8"):
            if "S" not in res[cell] or b not in res[cell]:
                continue
            s_, b_ = res[cell]["S"], res[cell][b]
            slack = 1 if b == "B1" else 0  # B6, B7, B8: no more near copies than S (RULE.txt Addenda 7, 8)
            ok = len(b_["early"]) <= len(s_["early"]) + slack and len(b_["late"]) <= len(s_["late"]) + slack
            res[cell]["pass" if b == "B1" else f"pass_{b}"] = ok
            lines.append(f"  {cell} m6 {b} against S: {'pass' if ok else 'MISS'}")
    (X / f"rows-copies-{tag}.txt").write_text("\n".join(lines) + "\n")
    (X / f"rows-copies-{tag}.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines[-len(cells):]))


def do_cmp(tag, label, scene, seeds):
    """RULE.txt Addendum 8, one scene (ex2 = the pan, ex4 = the hedgehog): S, B7 and B8 of job label LABEL beside task
    1431's S and B6 of job 635 and its one-pass P, all from the same start noise. Rows: m2 motion (whole clip, frames
    1-4 and 5-8 as shares of S), m5 kept_min, m4 seconds with each forward, m6 near-copy frames, and on the pan m1
    bgstab against P. Where the job holds no S of a seed, job 635's S of that seed is the base and the row says so."""
    win, dense = (SUBJECT, "v1td") if scene == "ex2" else (m.HEAD, "v1t")
    what = "pan" if scene == "ex2" else "hedgehog"
    (X / "look").mkdir(parents=True, exist_ok=True)
    res, pairs, lines = {}, [], []
    for seed in seeds:
        cand = (("S", f"{label}-{scene}s-10-f8-2p-s{seed}"), ("S635", f"v1ts-{scene}s-10-f8-2p-s{seed}"),
                ("B6", f"v1ts-{scene}s-10-f8-2j-s{seed}"), ("B7", f"{label}-{scene}s-10-f8-2u-s{seed}"),
                ("B8", f"{label}-{scene}s-10-f8-2v-s{seed}"), ("P", f"{dense}-{scene}s-10-f8-lc-s{seed}"))  # fmt: skip
        row, sheet = {}, []
        for a, name in cand:
            t0, loc = time.time(), locate(name)
            if not loc:
                continue
            rec, mp4, own = loc
            if own:
                ms.over_diff(mp4, name)
            g = ms.grey(mp4)
            d, ds = mad(g), mad(g[:13], win)
            del g
            c25, c50 = copies(d, 0.25), copies(d, 0.50)
            row[a] = {"name": name, "clip": str(mp4), "own": own, "frames": len(d) + 1, "render_s": float(rec["render_s"]),
                      "timed": bool(rec.get("timed")), "step_s": [round(float(v), 3) for v in rec.get("step_s") or []],
                      "noise": (rec.get("noise_sha256") or [{}])[0].get("video"), "warnings": rec.get("warnings"),
                      "hold": (rec.get("request_env") or {}).get("MINIMAX_H3_FIRST_LATENT_HOLD"),
                      "mad_all": float(np.mean(d)), "mad_1_4": float(np.mean(d[0:4])), "mad_5_8": float(np.mean(d[4:8])),
                      "mad_t1_12": [round(v, 2) for v in d[:12]], "subject_t1_12": [round(v, 2) for v in ds[:12]],
                      "early": [t for t in c25 if t <= 12], "late": [t for t in c25 if t > 12],
                      "early50": [t for t in c50 if t <= 12], "late50": [t for t in c50 if t > 12]}  # fmt: skip
            sheet.append((f"{tag} {what} seed {seed}  {a}  [{name}]  frames 0-12 of window {win}", strip(mp4, win)))
            print(f"cmp {name}: mad all {row[a]['mad_all']:.3f} f1-4 {row[a]['mad_1_4']:.3f} ({time.time() - t0:.0f} s)", flush=True)
        base = "S" if "S" in row else "S635"
        if base not in row or not ({"B7", "B8"} & set(row)):
            print(f"cmp: {what} seed {seed} lacks S or both arms, left out", flush=True)
            continue
        for a, k in zip(list(row), kept([row[a]["clip"] for a in row])):
            row[a]["kept"] = k
        row["base"] = base
        row["sheet"] = stack(sheet, X / "look" / f"cmp-{scene}-{label}-s{seed}-f0-12.png")
        if scene == "ex2" and "P" in row:
            pairs += [(f"{a}-s{seed}", row["P"]["clip"], row[a]["clip"]) for a in (base, "B7", "B8") if a in row]
        res[seed] = row
    bg = {}
    if pairs:
        ms.background(f"cmp-{scene}-{label}", pairs)
        for ln in (X / f"bg-cmp-{scene}-{label}.jsonl").read_text().splitlines():
            r = json.loads(ln)
            bg[r["label"]] = {"valid": r.get("valid"), "ratio_own": r.get("ratio_own"), "ratio": r.get("ratio"),
                              "cam_dense": (r.get("dense") or {}).get("cam_px"), "cam_arm": (r.get("arm") or {}).get("cam_px"),
                              "swim_dense": (r.get("dense") or {}).get("swim_mean"), "swim_arm": (r.get("arm") or {}).get("swim_mean")}  # fmt: skip
    arms = [a for a in ("S", "S635", "B6", "B7", "B8", "P") if any(a in row for row in res.values())]
    lines.append(f"{tag}, {what} {scene}, 10 s 1344x768, start-picture job, ErosMax v1t: S two passes as served, B7 / B8 = S + "
                 f"MINIMAX_H3_FIRST_LATENT_HOLD=small:4 / small:2 (job label {label}); S635 and B6 = job 635's S and "
                 f"hold=small, P = the dense one pass (task 1431's clips, read only); "
                 f"written {time.strftime('%Y-%m-%d %H:%M PST', time.gmtime(time.time() - 8 * 3600))}")  # fmt: skip
    lines.append("seed arm  m2 mean |frame - previous|: whole clip | frames 1-4 | frames 5-8 (share of the base S)   "
                 "per frame t1..t12   m5 kept_min (25/50/75/100 %)   m4 s/clip   same noise as S   hold")
    for seed, row in res.items():
        s = row[row["base"]]
        for a in arms:
            if a not in row:
                continue
            r, k = row[a], row[a].get("kept") or {}
            lines.append(f"{seed}  {a:4s}{'*' if a == row['base'] else ' '} {r['mad_all']:.3f} ({r['mad_all'] / s['mad_all']:.2f}) | "
                         f"{r['mad_1_4']:.3f} ({r['mad_1_4'] / s['mad_1_4']:.2f}) | {r['mad_5_8']:.3f} ({r['mad_5_8'] / s['mad_5_8']:.2f})   "
                         + " ".join(f"{v:.2f}" for v in r["mad_t1_12"])
                         + f"   {k.get('kept_min')} ({k.get('kept_25')}/{k.get('kept_50')}/{k.get('kept_75')}/{k.get('kept_100')})"
                         f"   {r['render_s']:.2f}{'' if r['timed'] else ' (untimed)'}   {'yes' if r['noise'] == s['noise'] else 'NO'}"
                         f"   {r['hold'] or '-'}")  # fmt: skip
    lines.append("  (* = the base S of that seed: the same job's S, or job 635's where the job holds none)")
    lines.append(f"window {win} per frame t1..t12 (mean |frame - previous|)")
    for seed, row in res.items():
        for a in arms:
            if a in row:
                lines.append(f"  {seed} {a:4s} " + " ".join(f"{v:.2f}" for v in row[a]["subject_t1_12"]))
    lines.append("m6 near-copy frames at 0.25: count in frames 1-12 | 13-end (the same at 0.50, decides nothing), the frames")
    verdict = {}
    for seed, row in res.items():
        s = row[row["base"]]
        for a in arms:
            if a not in row:
                continue
            r = row[a]
            lines.append(f"  {seed} {a:4s} {len(r['early'])} | {len(r['late'])}  ({len(r['early50'])} | {len(r['late50'])})  "
                         f"frames 1-12: {r['early'] or '-'}  13-end: {r['late'][:10] or '-'}")  # fmt: skip
            if a in ("B7", "B8"):
                ok = len(r["early"]) <= len(s["early"]) and len(r["late"]) <= len(s["late"])
                verdict.setdefault(a, {}).setdefault("m6", {})[seed] = ok
                lines.append(f"  {seed} m6 {a} against {row['base']}: {'pass' if ok else 'MISS'}")
    lines.append("m4 forwards in seconds (8 small, then the full-size ones); a stalled forward is read here")
    for seed, row in res.items():
        for a in arms:
            if a in row and row[a]["own"]:
                st = row[a]["step_s"]
                lines.append(f"  {seed} {a:4s} " + " ".join(f"{v:.2f}" for v in st[:8]) + " | " + " ".join(f"{v:.2f}" for v in st[8:])
                             + f"   render {row[a]['render_s']:.2f}{'' if row[a]['timed'] else ' (untimed)'}"
                             + (f"   warnings {row[a]['warnings']}" if row[a]["warnings"] else ""))  # fmt: skip
    for a in arms:
        t = [row[a]["render_s"] for row in res.values() if a in row and row[a]["timed"]]
        k = [(row[a].get("kept") or {}).get("kept_min") for row in res.values() if a in row]
        k = [v for v in k if v is not None]
        sm = [row[a]["mad_all"] / row[row["base"]]["mad_all"] for row in res.values() if a in row]
        lines.append(f"  {a:4s} mean s/clip over timed clips {np.mean(t):.2f} (n {len(t)})" if t else f"  {a:4s} no timed clip")
        if a in ("B7", "B8"):
            v = verdict.setdefault(a, {})
            v["m2_min_share"] = round(min(sm), 3) if sm else None
            v["m2"] = bool(sm) and min(sm) >= 0.90
            ks = [(row[row["base"]].get("kept") or {}).get("kept_min") for row in res.values() if a in row]
            ks = [x for x in ks if x is not None]
            if k and ks:
                v["m5_mean"], v["m5_S"] = round(float(np.mean(k)), 4), round(float(np.mean(ks)), 4)
                v["m5"] = v["m5_mean"] >= v["m5_S"] - 0.005
    if bg:
        lines.append("m1 bgstab against P (a pair counts only when both cameras move 0.5 px a frame or more; an arm passes when its "
                     "ratio_own is not more than 0.05 above S's, and by eye)")  # fmt: skip
        for label_, b in bg.items():
            lines.append(f"  {label_}: valid {b['valid']} ratio_own {b['ratio_own']} ratio {b['ratio']} camera px/frame dense "
                         f"{b['cam_dense']} arm {b['cam_arm']} swim dense {b['swim_dense']} arm {b['swim_arm']}")  # fmt: skip
    lines.append("Automatic lines (the look decides first; nothing here is a verdict until the sheets and the diff videos are read)")
    for a in ("B7", "B8"):
        v = verdict.get(a)
        if v:
            lines.append(f"  {a}: m6 per seed {v.get('m6')}; m2 lowest share of S over the clip {v.get('m2_min_share')} "
                         f"({'pass' if v.get('m2') else 'MISS'} at 0.90); m5 kept_min mean {v.get('m5_mean')} against S "
                         f"{v.get('m5_S')} ({'pass' if v.get('m5') else 'MISS' if 'm5' in v else 'not read'})")  # fmt: skip
    lines.append("Files (raw x264 veryfast crf 17 mbtree=0; <clip>-over-diff.mp4 = the colour video with |frame - the one before| x8 below)")
    for seed, row in res.items():
        lines.append(f"  seed {seed} f0-12: {row['sheet']}")
        for a in arms:
            if a in row:
                lines.append(f"  seed {seed} {a}: {row[a]['clip']}" + (f"  {row[a]['clip'][:-4]}-over-diff.mp4" if row[a]["own"] else ""))
    ms.save(X / f"rows-cmp-{scene}-{label}.json", {"rows": {str(k): v for k, v in res.items()}, "bg": bg, "verdict": verdict})
    (X / f"rows-cmp-{scene}-{label}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(ln[:260] for ln in lines))


def main():
    cmd = sys.argv[1]
    if cmd == "grid":
        return do_grid()
    if cmd == "scene":
        seeds = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else SEEDS
        return do_scene(sys.argv[2], sys.argv[3], sys.argv[4], seeds)
    if cmd == "price":
        arms = [(n, *v.split(":")) for n, v in (a.split("=") for a in sys.argv[3:])]
        return do_price(sys.argv[2], arms)
    if cmd == "cmp":  # cmp TAG LABEL ex2|ex4 [seeds]
        seeds = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else SEEDS
        return do_cmp(sys.argv[2], sys.argv[3], sys.argv[4], seeds)
    if cmd == "copies":  # copies TAG CELL:ARM=clip,ARM=clip ...
        cells = [(c, [tuple(a.split("=")) for a in v.split(",")]) for c, v in (x.split(":", 1) for x in sys.argv[3:])]
        return do_copies(sys.argv[2], cells)
    raise SystemExit(__doc__)


main()
