#!/usr/bin/env python3
"""measure1187.py <seed> [numbers|stills|crops|pairs ...]: what RULE.txt names, for one seed (task #1187; host CPU).

Written before any clip of the task existed. The arms are this task's own renders (clips/index.jsonl of the result
folder: a, b, bs, bp, bv, d, t; bh, bq, bf, bx were added as arms on 12-02 after the first tables, with RULE.txt's
lines and limits as they were) and, read only, the clips of earlier tasks named in EARLIER (seed 44: tt-metal main of
job 163, the seven off of job 142 and the tree defaults of job 156; seed 42: the seven off of job 175).

numbers  measure/s<seed>.json and TABLE-s<seed>.txt. For every arm, on the crf 17 export, with task #1140's
         method1140.py (first.py's sharpness and windows, dark.py's luma read and fit) and page1140.py's cut detector:
         the scene cut (a frame whose whole-frame change is over 6 times the clip's median change and over 8 grey
         levels, after frame 30), the two still windows from frame 24 up to that cut, the sharpness of frames 0-24 as
         a share of the start picture's own (its lowest), the mean luma at frames 0, 8, 24, 120, the luma fit of
         frame 8 against the start picture, and the PSNR of the gray frames against arm d of the seed.
         For every pair of PAIRS (reference, arm): lines 1 to 4 of the rule from those numbers, each 'holds' or 'MISS'.
         The cut line is half of line 1: the content of the six frames and line 5 (the crops) are read by the reader
         and written into CONCLUSION.txt, never computed here.
stills   stills/s<seed>-content.jpg (one row an arm: frames 0, 24, 60, 120, 200, 242) and stills/s<seed>-<x>-vs-<y>.jpg
         (the pair's two rows at twice the size), stills/s<seed>-cut.jpg (12 frames before and after each arm's cut)
crops    tcrop/s<seed>-<region>-f<start>.jpg: a 256 px region, 8 consecutive frames at 4x (exact pixels), one line an
         arm, the x8 change to the next frame under it; tcrop/read/: the 1x and the middle-128-px 4x reading sheets
pairs    pairs/s<seed>-<x>-vs-<y>.mp4: playable, the reference left, the arm right, labelled, 1280 px wide, the
         right clip's sound

Reads clips only. Run with `python -I` from another folder than the clips, through fasth3-cpu."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1140"))  # -I leaves the script's folder out
import method1140 as M  # noqa: E402

O = Path("/home/smarton/fasth3/private/sulphur3/full-default")
OLD = Path("/home/smarton/fasth3/private/sulphur3/clips")
PICTURE = "/home/smarton/fasth3/data/t1187/frames/ex4-first.png"
FPS, FRAMES, AT = 24, (0, 24, 60, 120, 200, 242), (0, 8, 24, 120)
S, N, Z = 256, 8, 4
EARLIER = {
    44: {"main": (OLD / "s3h-ex4s-10-f49-e-s44.mp4", "tt-metal main (job 163)"),
         "d142": (OLD / "s3-ex4s-10-f49-d-s44.mp4", "the seven off, the earlier tree (job 142)"),
         "a156": (OLD / "s3-ex4s-10-f49-a-s44.mp4", "tree defaults, the earlier tree (job 156)")},
    42: {"d175": (OLD / "s3-ex4s-10-f49-d-s42.mp4", "the seven off, the earlier tree (job 175)")},
}
DESC = {"a": "tree defaults", "b": "the four off", "bs": "the four and the step cache off", "bp": "the four and AdaLN precompute off",
        "bv": "the four off, VAE decoder HiFi4", "bh": "the four off, their three fidelities at HiFi4",
        "bq": "the four off, QKV at HiFi4", "bf": "the four off, feed-forward at HiFi4", "bx": "the four off, attention at HiFi4", "d": "the seven off", "t": "the default path on the landing head"}
ORDER = ("main", "d142", "d175", "d", "bh", "bq", "bf", "bx", "b", "bs", "bp", "bv", "t", "a", "a156")
# (reference, arm, the rule's condition it decides or 'reported')
PAIRS = {44: [("d", "b", "A"), ("d", "bs", "A (b missed)"), ("d", "bp", "A (b missed)"), ("d", "bv", "A (b missed)"), ("d", "bh", "A (b missed)"),
              ("d", "bq", "A (b missed)"), ("d", "bf", "A (b missed)"), ("d", "bx", "A (b missed)"), ("main", "bh", "reported"), ("main", "d", "C"),
              ("d", "t", "landing"), ("d", "a", "reported"), ("main", "b", "reported"), ("main", "a", "reported"),
              ("main", "d142", "reported"), ("d142", "d", "reported"), ("a156", "a", "reported")],
         42: [("d", "b", "B"), ("d", "bs", "B"), ("d", "bp", "B"), ("d", "bv", "B"), ("d", "bh", "B"), ("d", "a", "reported"), ("d175", "d", "reported")]}
REGIONS = [("sign", 1118, 268, 60), ("hedgehog", 190, 290, 60), ("late", 120, 330, 200)]  # task #1177's three


def arms(seed):
    """{arm: (clip, label, index row or None)} of a seed, the task's own renders after the earlier ones."""
    out = {k: (p, label, None) for k, (p, label) in EARLIER[seed].items() if p.exists()}
    index = O / "clips" / "index.jsonl"
    for line in index.read_text().splitlines() if index.exists() else []:
        row = json.loads(line)
        if int(row.get("seed", -1)) == seed and Path(row["clip"]).exists():
            arm = row["name"].split("-")[-2]
            out[arm] = (Path(row["clip"]), f"{DESC.get(arm, arm)}, tip (job {row.get('job')})", row)
    return {k: out[k] for k in ORDER if k in out}


def window(g, x0, y0, side, a, b):  # page1140.py's
    d = np.diff(g[a:b, y0 : y0 + side, x0 : x0 + side], axis=0)
    return round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 3) if len(d) else None


def gray(clip):
    return M.read(str(clip), *M.size(clip), "gray")


def numbers(seed):
    A = arms(seed)
    ref = gray(A["d"][0]) if "d" in A else None
    out = {}
    for arm, (clip, label, row) in A.items():
        g = gray(clip)
        assert g.shape[1:] == (768, 1344), (clip, g.shape)
        whole = np.abs(np.diff(g, axis=0)).mean((1, 2))
        limit = max(8.0, 6 * float(np.median(whole)))
        flagged = [int(t) + 1 for t in np.nonzero(whole > limit)[0]]
        late = [c for c in flagged if c > 30]
        end = late[0] if late else len(g)
        m = M.method(str(clip), PICTURE)
        fit = m["luma_fit_against_picture"]["f8"]
        n = {"clip": str(clip), "label": label, "frames": len(g), "cut": late[0] if late else None, "flagged": flagged,
             "window_text": window(g, *M.WINDOWS["text"], 24, end), "window_leaves": window(g, *M.WINDOWS["leaves"], 24, end),
             "sharp_low": min(m["sharpness_f0_24_share_of_picture"]), "sharp_f0": m["sharpness_f0_24_share_of_picture"][0],
             "luma": {str(i): m["mean_luma"][i] for i in AT}, "fit8_gain": fit["gain"], "fit8_offset": fit["offset"]}
        if ref is not None and len(g) == len(ref):
            mse = ((g - ref) ** 2).mean((1, 2))
            psnr = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-6))
            n["psnr_d"] = {"mean": round(float(psnr.mean()), 2), "to_cut": round(float(psnr[:min(end, len(psnr))].mean()), 2),
                           **{str(i): round(float(psnr[i]), 2) for i in FRAMES}}
        if row:
            steps = sorted(row.get("step_s") or [])
            n.update(job=row.get("job"), commit=row.get("commit"), latent=row.get("latent_sha256"), noise=row.get("noise_sha256"),
                     applied=row.get("applied"), load_switches=row.get("load_switches"), render_s=row.get("render_s"),
                     step_s_median=steps[len(steps) // 2] if steps else None, clip_sha256=row.get("clip_sha256"))
        out[arm] = n
        print(f"NUM s{seed} {arm}: cut {n['cut']} windows {n['window_text']}/{n['window_leaves']} sharp {n['sharp_low']} "
              f"luma {n['luma']} fit8 {n['fit8_gain']} x + {n['fit8_offset']} psnr {n.get('psnr_d', {}).get('mean')}", flush=True)
    verdicts = []
    for r, a, why in PAIRS[seed]:
        if r in out and a in out:
            verdicts.append(judge(r, a, why, out[r], out[a]))
    (O / "measure").mkdir(exist_ok=True)
    tmp = O / "measure" / f".s{seed}.json"
    tmp.write_text(json.dumps({"seed": seed, "arms": out, "pairs": verdicts}, indent=1))
    os.replace(tmp, O / "measure" / f"s{seed}.json")
    table(seed, out, verdicts)


def judge(r, a, why, R, X):
    """Lines 1 (its cut half) to 4 of the rule, the arm X against the reference R."""
    L = {}
    cr, cx = R["cut"], X["cut"]
    L["1 cut"] = (cr is None and cx is None) or (cr is not None and cx is not None and abs(cr - cx) <= 3), f"reference {cr}, arm {cx} (line: both, within 3 frames)"
    ok, text = True, []
    for w in ("window_text", "window_leaves"):
        hold = (X[w] <= 0.20 or X[w] <= R[w] + 0.05) and X[w] <= 0.30
        ok &= hold
        text.append(f"{w[7:]} {X[w]} against {R[w]}" + ("" if hold else " MISS") + (" (shimmer)" if X[w] > 0.30 else ""))
    L["2 flicker"] = ok, "; ".join(text) + " (line: at most 0.20, or at most 0.05 above the reference; above 0.30 is shimmer)"
    L["3 sharpness"] = X["sharp_low"] >= R["sharp_low"] - 0.10, f"lowest share {X['sharp_low']} against {R['sharp_low']} (line: no more than 0.10 below)"
    d = {i: round(X["luma"][i] - R["luma"][i], 2) for i in X["luma"]}
    dg, do = round(X["fit8_gain"] - R["fit8_gain"], 3), round(X["fit8_offset"] - R["fit8_offset"], 1)
    L["4 brightness"] = (all(abs(v) <= 4 for v in d.values()) and abs(dg) <= 0.03 and abs(do) <= 2,
                         f"mean luma arm minus reference at frames 0/8/24/120: {'/'.join(f'{d[str(i)]:+.1f}' for i in AT)} (line: within 4); "
                         f"fit of frame 8 gain {dg:+.3f}, offset {do:+.1f} (line: 0.03 and 2)")
    return {"reference": r, "arm": a, "decides": why, "numbers_hold": all(v[0] for v in L.values()),
            "one_clip": bool(R.get("latent")) and R.get("latent") == X.get("latent"),
            "lines": {k: {"holds": bool(v[0]), "text": v[1]} for k, v in L.items()}}


def table(seed, out, verdicts):
    t = [f"Seed {seed}: Sulphur 3 (s3.safetensors), 50 steps (49 forwards), hedgehog start frame, 10 s, 1344x768. Measures on the crf 17 exports.",
         "", f"{'arm':6} {'what':46} {'cut':>5} {'text':>6} {'leaves':>6} {'sharp':>6} {'luma f0/8/24/120':>24} {'fit of frame 8':>16} "
         f"{'PSNR d':>7} {'to cut':>7} {'s/fwd':>6} {'render s':>8} {'latent':>17}"]
    for arm, n in out.items():
        luma = "/".join(f"{n['luma'][str(i)]:.1f}" for i in AT)
        p = n.get("psnr_d", {})
        t.append(f"{arm:6} {n['label'][:46]:46} {str(n['cut'] or 'none'):>5} {n['window_text']:>6} {n['window_leaves']:>6} {n['sharp_low']:>6} "
                 f"{luma:>24} {n['fit8_gain']:.3f} x {n['fit8_offset']:+5.1f} {str(p.get('mean', '')):>7} {str(p.get('to_cut', '')):>7} "
                 f"{str(n.get('step_s_median') or ''):>6} {str(n.get('render_s') or ''):>8} {str(n.get('latent') or ''):>17}")
    t += ["", "cut: frame of the scene cut. text, leaves: still windows, mean change a frame in grey levels, frames 24 to the cut.",
          "sharp: lowest sharpness of frames 0-24 as a share of the start picture's own. PSNR d: gray frames against arm d of this seed,",
          "mean over the clip and over the frames before the arm's cut. s/fwd, render s: copied from the job's record (median step), not a measurement.", ""]
    for arm, n in out.items():
        if n.get("applied") is not None:
            t.append(f"{arm}: commit {str(n.get('commit'))[:12]}, built: {json.dumps(n['applied'], sort_keys=True)}")
            t.append(f"{'':{len(arm)}}  switches set: {n.get('load_switches')}; start noise {n.get('noise')}")
    t.append("")
    for v in verdicts:
        t.append(f"{v['arm']} against {v['reference']} ({v['decides']}): lines 1-4 by the numbers: {'hold' if v['numbers_hold'] else 'MISS'}"
                 + ("; ONE CLIP (the same latent hash)" if v["one_clip"] else ""))
        t += [f"    {k}: {'holds' if x['holds'] else 'MISS'}: {x['text']}" for k, x in v["lines"].items()]
    t += ["", "Line 1's content (frames 0, 24, 60, 120, 200, 242) and line 5 (temporal crops) are read from the stills and crops: CONCLUSION.txt."]
    tmp = O / f".TABLE-s{seed}.txt"
    tmp.write_text("\n".join(t) + "\n")
    os.replace(tmp, O / f"TABLE-s{seed}.txt")
    print(f"TABLE {O / f'TABLE-s{seed}.txt'}")


def frames_of(clip, ks, width):
    """RGB frames ks of a clip scaled to width: uint8 [len(ks), h, width, 3]."""
    h = width * 768 // 1344 // 2 * 2
    sel = "+".join(f"eq(n\\,{k})" for k in ks)
    raw = subprocess.run([M.FFMPEG, "-v", "error", "-i", str(clip), "-vf", f"select='{sel}',scale={width}:{h}:flags=lanczos", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, width, 3)
    assert len(a) == len(ks), (clip, ks, len(a))
    return a


def bar(w, text, h=24):
    im = Image.new("RGB", (w, h), (0, 0, 0))
    ImageDraw.Draw(im).text((6, 6), text, fill=(255, 255, 255))
    return np.asarray(im)


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name)
    Image.fromarray(np.concatenate(rows, axis=0)).save(tmp, format="JPEG", quality=90)
    os.replace(tmp, path)
    print(f"SHEET {path}", flush=True)


def stills(seed):
    A, rows = arms(seed), {}
    num = json.loads((O / "measure" / f"s{seed}.json").read_text())["arms"]
    for arm, (clip, label, _) in A.items():
        f = frames_of(clip, FRAMES, 672)
        rows[arm] = [bar(672 * 6, f"{arm}: {label} | {clip.name} | frames {', '.join(map(str, FRAMES))}"), np.concatenate(list(f), axis=1)]
    save([np.concatenate([bar(448 * 6, t[:440]), np.concatenate([np.asarray(Image.fromarray(x).resize((448, 256), Image.LANCZOS)) for x in np.split(r, 6, axis=1)], axis=1)])
          for t, r in ((f"{a}: {A[a][1]} | frames {', '.join(map(str, FRAMES))}", rows[a][1]) for a in A)], O / "stills" / f"s{seed}-content.jpg")
    for r, a, _ in PAIRS[seed]:
        if r in rows and a in rows:
            save(rows[r] + rows[a], O / "stills" / f"s{seed}-{r}-vs-{a}.jpg")
    cut = []
    for arm, (clip, label, _) in A.items():
        c = num[arm]["cut"]
        ks = [max(0, c - 12), c - 2, c - 1, c, c + 1, min(num[arm]["frames"] - 1, c + 12)] if c else [60, 100, 110, 120, 180, 242]
        cut += [bar(448 * 6, f"{arm}: {label} | cut {c} | frames {', '.join(map(str, ks))}"), np.concatenate(list(frames_of(clip, ks, 448)), axis=1)]
    save(cut, O / "stills" / f"s{seed}-cut.jpg")


def crop(clip, x, y, start, n):
    vf = f"select='between(n\\,{start}\\,{start + n - 1})',crop={S}:{S}:{x}:{y}"
    raw = subprocess.run([M.FFMPEG, "-v", "error", "-i", str(clip), "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)
    assert len(a) == n, (clip, start, len(a))
    return a


def up(a, z):
    return np.repeat(np.repeat(a, z, axis=0), z, axis=1)


def diff8(a, b):
    return np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * 8, 0, 255).astype(np.uint8)


def crops(seed):  # task #1177's tcrop1177.py, for this task's arms
    A, lines = arms(seed), []
    for name, x, y, start in REGIONS:
        full, native, zoom = [], [], []
        for arm, (clip, label, _) in A.items():
            f = crop(clip, x, y, start, N + 1)  # one more for the last change
            g = f @ np.array([0.299, 0.587, 0.114], np.float32)
            flick, step = float(np.abs(g[2:N] - 2 * g[1 : N - 1] + g[: N - 2]).mean()), float(np.abs(g[1:N] - g[: N - 1]).mean())
            sharp = float(np.mean([M.lap(g[i]) for i in range(N)]))
            lines.append(f"CROP s{seed} {name} f{start} {arm}: flicker {flick:.3f} step {step:.3f} sharpness {sharp:.0f} mean luma {g[:N].mean():.1f}")
            head = f"{arm}: {label} | region {x},{y} {S} px | frames {start}-{start + N - 1}"
            full += [bar(S * Z * N, head + f" | {Z}x"), np.concatenate([up(f[i], Z) for i in range(N)], axis=1),
                     bar(S * Z * N, "change to the next frame, x8"), np.concatenate([up(diff8(f[i + 1], f[i]), Z) for i in range(N)], axis=1)]
            native += [bar(S * 6, f"{arm}: {label} | {name} {x},{y} | frames {start}-{start + 5} | 1x, then the x8 change", 20),
                       np.concatenate(list(f[:6]), axis=1), np.concatenate([diff8(f[i + 1], f[i]) for i in range(6)], axis=1)]
            m = slice(S // 4, S // 4 + S // 2)
            zoom += [bar(S // 2 * Z * 3, f"{arm}: {label} | {name}, middle {S // 2} px at {Z}x | frames {start + 3}, {start + 4}, their x8 change", 20),
                     np.concatenate([up(f[i][m, m], Z) for i in (3, 4)] + [up(diff8(f[4], f[3])[m, m], Z)], axis=1)]
        base = f"s{seed}-{name}-f{start}"
        save(full, O / "tcrop" / f"{base}.jpg")
        save(native, O / "tcrop" / "read" / f"{base}-native.jpg")
        save(zoom, O / "tcrop" / "read" / f"{base}-zoom.jpg")
    tmp = O / "tcrop" / f".s{seed}.txt"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, O / "tcrop" / f"s{seed}.txt")
    print("\n".join(lines))


def pairs(seed):
    A = arms(seed)
    (O / "pairs").mkdir(exist_ok=True)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    draw = "drawtext=fontfile={f}:textfile={t}:x=8:y=8:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6"
    for r, a, _ in PAIRS[seed]:
        out = O / "pairs" / f"s{seed}-{r}-vs-{a}.mp4"
        if r not in A or a not in A or out.exists():
            continue
        with tempfile.TemporaryDirectory(dir="/home/smarton/fasth3/data/t1187/tmp") as tmp:
            tl, tr = Path(tmp) / "l.txt", Path(tmp) / "r.txt"
            tl.write_text(f"{r}: {A[r][1]}")
            tr.write_text(f"{a}: {A[a][1]}")
            part = out.with_name("." + out.name)
            subprocess.run([M.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(A[r][0]), "-i", str(A[a][0]), "-filter_complex",
                            f"[0:v]scale=640:-2,{draw.format(f=font, t=tl)}[l];[1:v]scale=640:-2,{draw.format(f=font, t=tr)}[r];[l][r]hstack=shortest=1[v]",
                            "-map", "[v]", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy",
                            "-threads", "4", "-f", "mp4", str(part)], check=True, stdin=subprocess.DEVNULL)
            os.replace(part, out)
        print(f"PAIR {out}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    for stage in sys.argv[2:] or ["numbers", "stills", "crops", "pairs"]:
        {"numbers": numbers, "stills": stills, "crops": crops, "pairs": pairs}[stage](seed)
