"""t1003: LightX2V LoFi ring attention matmuls beside HiFi2 and dense: pairs, first pass, look strips, VBench, sheet.

CPU only. Clips: the step 4 jobs' under /home/smarton/fasth3/data/t1003/out/<ten|six>/clips/<task>_<arm>_s<seed>.mp4
(task t2v, fl2v, sf; arm def = the default path, hifi, dense, lofi), and where a job made none, task 916's
(/home/smarton/fasth3/data/t916/out: hifi tip1 and dense ref of the first-and-last-frame cell, same seeds).
  post1003.py pairs <image|text> <file>   the background tool's pair lines (t990/bgstab.py --pairs)
  post1003.py match                       the step 4 clips against task 916's of the same arm and seed (luma PSNR)
  post1003.py first                       LoFi against HiFi2, first pass: luma PSNR and PCC, audio cosine
  post1003.py strips <folder>             per seed: dense, HiFi2, LoFi rows; 4 frames, an x-t slice, the worst crop
  post1003.py vblist <file> <logs>        fasth3-score list lines of the clips not scored yet
  post1003.py vbsum <logs>                VBench, LoFi against HiFi2 per cell, by task 707's rule
  post1003.py sheet <folder>              the side-by-side page from the files the commands above left in data/t1003
Run the heavy ones as: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1003/post1003.py ...
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

NEW = Path("/home/smarton/fasth3/data/t1003/out")
OLD = Path("/home/smarton/fasth3/data/t916/out")
W, H = 1344, 768
TAG = {243: "ten", 158: "six"}
SECONDS = {243: "10 s", 158: "6 s"}
KIND = {"fl2v": "first and last frame", "sf": "start frame", "t2v": "text"}
ARMS = ("dense", "hifi", "lofi")
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
CELLS = [(243, "fl2v", (0, 1)), (243, "sf", (0, 1)), (158, "fl2v", (0, 1)), (158, "sf", (0, 1)), (243, "t2v", (0, 1, 2, 3, 4))]


def clip(n, kind, arm, seed):
    """The clip of this arm: the step 4 job's own first, else task 916's. None when neither has it."""
    image = kind != "t2v"
    name = {"lofi": "def" if image else "lofi", "hifi": "hifi" if image else "def", "dense": "dense"}[arm]
    cands = [NEW / TAG[n] / "clips" / f"{kind}_{name}_s{seed}.mp4"]
    if kind == "fl2v":
        cands.append(OLD / "dense" / f"f{n}" / "ref" / f"fl2v_s{seed}.mp4" if arm == "dense" else OLD / arm / f"f{n}" / "tip1" / f"fl2v_s{seed}.mp4")
    return next((p for p in cands if p.exists()), None)


def source(p):
    return "t916" if str(p).startswith(str(OLD)) else "t1003"


def luma(path, step=1):
    vf = ["-vf", f"select=not(mod(n\\,{step}))", "-vsync", "0"] if step > 1 else []
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), *vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W)


def rgb(path, step):
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", f"select=not(mod(n\\,{step}))", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W, 3)


def psnr_pcc(a, b):
    k = min(len(a), len(b))
    psnr, pcc = [], []
    for i in range(k):
        x, y = a[i].astype(np.float32), b[i].astype(np.float32)
        psnr.append(float(10 * np.log10(255.0**2 / max(float(np.mean((x - y) ** 2)), 1e-9))))
        pcc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    return psnr, pcc


def cosine(pa, pb):
    a, b = (np.load(str(p)[:-4] + ".npy").astype(np.float64).ravel() for p in (pa, pb))
    m = min(len(a), len(b))
    return float(a[:m] @ b[:m] / max(np.linalg.norm(a[:m]) * np.linalg.norm(b[:m]), 1e-12))


def cells(group):
    return [c for c in CELLS if (c[1] == "t2v") == (group == "text")]


def do_pairs(group, out):
    lines = []
    for n, kind, seeds in cells(group):
        for s in seeds:
            c = {arm: clip(n, kind, arm, s) for arm in ARMS}
            for ref, arm, name in (("dense", "lofi", "lofi_vs_dense"), ("dense", "hifi", "hifi2_vs_dense"), ("hifi", "lofi", "lofi_vs_hifi2")):
                if c[ref] and c[arm]:
                    lines.append(f"f{n}.{kind}.s{s}.{name} {c[ref]} {c[arm]}\n")
    Path(out).write_text("".join(lines))
    print(f"{out}: {len(lines)} pairs")


def do_match():
    for n in (243, 158):
        for arm, name in (("lofi", "def"), ("hifi", "hifi"), ("dense", "dense")):
            for s in (0, 1):
                new = NEW / TAG[n] / "clips" / f"fl2v_{name}_s{s}.mp4"
                old = OLD / "dense" / f"f{n}" / "ref" / f"fl2v_s{s}.mp4" if arm == "dense" else OLD / arm / f"f{n}" / "tip1" / f"fl2v_s{s}.mp4"
                if new.exists() and old.exists():
                    p, _ = psnr_pcc(luma(new, 8), luma(old, 8))
                    print(f"match f{n} fl2v {arm} s{s}: PSNR mean {np.mean(p):.2f} min {np.min(p):.2f} dB against task 916's clip", flush=True)
    for name in ("t2v_def", "fl2v_def", "sf_def"):  # the rebased head's 10 s job against the job before the rebase
        for s in (0, 1):
            new, old = NEW / "tenr" / "clips" / f"{name}_s{s}.mp4", NEW / "ten" / "clips" / f"{name}_s{s}.mp4"
            if new.exists() and old.exists():
                p, _ = psnr_pcc(luma(new, 8), luma(old, 8))
                print(f"match f243 {name} s{s}: PSNR mean {np.mean(p):.2f} min {np.min(p):.2f} dB, rebased head against the head before", flush=True)
    for s in (0, 1):  # text, HiFi2: task 916's `tip` clips
        new, old = NEW / "ten" / "clips" / f"t2v_def_s{s}.mp4", OLD / "hifi" / "f243" / "tip" / f"t2v_s{s}.mp4"
        if new.exists() and old.exists():
            p, _ = psnr_pcc(luma(new, 8), luma(old, 8))
            print(f"match f243 t2v hifi s{s}: PSNR mean {np.mean(p):.2f} min {np.min(p):.2f} dB against task 916's clip", flush=True)


def do_first(out):
    res = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    for n, kind, seeds in CELLS:
        for s in seeds:
            key = f"f{n}.{kind}.s{s}"
            a, b = clip(n, kind, "hifi", s), clip(n, kind, "lofi", s)
            if key in res or not (a and b):
                continue
            p, c = psnr_pcc(luma(a, 3), luma(b, 3))
            res[key] = dict(psnr_mean=float(np.mean(p)), psnr_min=float(np.min(p)), pcc_mean=float(np.mean(c)), pcc_min=float(np.min(c)),
                            audio_cos=cosine(a, b), worst=int(np.argmin(p)) * 3, hifi=source(a), lofi=source(b))
            Path(out).write_text(json.dumps(res, indent=1))
            r = res[key]
            print(f"first {key}: PSNR mean {r['psnr_mean']:.2f} min {r['psnr_min']:.2f} dB, PCC {r['pcc_mean']:.4f}, audio cos {r['audio_cos']:.4f}", flush=True)


def do_strips(folder, group):
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tw, th = 448, 256
    for n, kind, seeds in cells(group):
        for s in seeds:
            out = folder / f"f{n}_{kind}_s{s}.jpg"
            paths = {arm: clip(n, kind, arm, s) for arm in ARMS}
            if out.exists() or not (paths["hifi"] and paths["lofi"]):
                continue
            vids = {arm: rgb(p, 2) for arm, p in paths.items() if p}
            k = min(len(v) for v in vids.values())
            picks = [int(k * f) for f in (0.15, 0.4, 0.65, 0.9)]
            d = np.abs(vids["hifi"][picks[2]].astype(np.float32) - vids["lofi"][picks[2]]).mean(axis=2)
            c = np.pad(d, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            _, x0, y0 = max((c[y + th, x + tw] - c[y, x + tw] - c[y + th, x] + c[y, x], x, y) for y in range(0, H - th + 1, 32) for x in range(0, W - tw + 1, 32))
            sheet = Image.new("RGB", (6 * tw, len(vids) * th))
            for row, (arm, v) in enumerate(vids.items()):
                tiles = [Image.fromarray(v[i]).resize((tw, th), Image.LANCZOS) for i in picks]
                tiles.append(Image.fromarray(v[:k, H // 4]).resize((tw, th), Image.LANCZOS))  # x-t slice at a quarter height
                tiles.append(Image.fromarray(v[picks[2]][y0 : y0 + th, x0 : x0 + tw]))  # where HiFi2 and LoFi differ most, full size
                for col, t in enumerate(tiles):
                    sheet.paste(t, (col * tw, row * th))
            sheet.save(out, quality=88)
            print(f"strip {out}: rows {list(vids)}, frames {[2 * i for i in picks]}, crop at {x0},{y0}", flush=True)


def vbtag(n, kind, arm, seed):
    return f"t1003.f{n}.{kind}.{arm}.s{seed}"


def do_vblist(out, logs, group):
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    lines = []
    for n, kind, seeds in cells(group):
        for s in seeds:
            for arm in ("hifi", "lofi", "dense"):
                p, log = clip(n, kind, arm, s), logs / (vbtag(n, kind, arm, s) + ".log")
                if p and not (log.exists() and "VB {" in log.read_text(errors="replace")):
                    lines.append(f"{p} {vbtag(n, kind, arm, s)} {','.join(DIMS)} {log}\n")
    Path(out).write_text("".join(lines))
    print(f"{out}: {len(lines)} clips")


def do_vbsum(logs):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
    from vbsum707 import pooled_sd

    vb, res = {}, {}  # a clip's quick dimensions and its motion_smoothness come from rows (and logs) of their own
    for p in sorted(Path(logs).glob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                r = json.loads(line[3:])
                vb.setdefault(r["tag"], {}).update(r)
    print(f"{'cell':16} {'dimension':23} {'dense':>8} {'HiFi2':>8} {'LoFi':>8} {'gap':>9} {'seed sd':>8} {'gap se':>8} {'n':>3} {'lower':>6}  verdict")
    for n, kind, seeds in CELLS:
        for dim in DIMS:
            pairs = [(vb[vbtag(n, kind, "hifi", s)][dim], vb[vbtag(n, kind, "lofi", s)][dim]) for s in seeds
                     if dim in vb.get(vbtag(n, kind, "hifi", s), {}) and dim in vb.get(vbtag(n, kind, "lofi", s), {})]
            if len(pairs) < 2:
                continue
            h, l = np.asarray(pairs).T
            gaps = l - h
            sd, gap, se = pooled_sd([list(h)]), float(gaps.mean()), float(gaps.std(ddof=1) / np.sqrt(len(gaps)))
            verdict = "within spread" if abs(gap) <= sd else ("lower" if gap < 0 else "higher") if abs(gap) > 2 * se else "outside spread, not significant"
            dense = [vb[vbtag(n, kind, "dense", s)][dim] for s in seeds if dim in vb.get(vbtag(n, kind, "dense", s), {})]
            dense = float(np.mean(dense)) if len(dense) == len(seeds) else float("nan")  # the same seeds, or nothing
            res[f"f{n}.{kind}.{dim}"] = dict(dense=dense, hifi=float(h.mean()), lofi=float(l.mean()), gap=gap, seed_sd=sd, gap_se=se, n=len(h),
                                            lower=int((gaps < 0).sum()), per_seed=[[float(a), float(b)] for a, b in pairs], verdict=verdict)
            print(f"{'f%d.%s' % (n, kind):16} {dim:23} {dense:8.4f} {h.mean():8.4f} {l.mean():8.4f} {gap:+9.4f} {sd:8.4f} {se:8.4f} {len(h):3d} {int((gaps < 0).sum()):6d}  {verdict}")
    (Path(logs).parent / "vbench.json").write_text(json.dumps(res, indent=1))


def do_sheet(folder):
    """The side-by-side page: per cell and seed dense, HiFi2 and LoFi (same seed, same frames), the look strip, the
    first pass and the background rows; then the verdict, timing and VBench texts kept beside the data."""
    import html
    import shutil

    folder, data = Path(folder), NEW.parent
    (folder / "mp4").mkdir(parents=True, exist_ok=True)
    (folder / "img").mkdir(exist_ok=True)
    first = json.loads((data / "first.json").read_text()) if (data / "first.json").exists() else {}
    rows = {}
    if (data / "bg" / "rows.jsonl").exists():
        for line in (data / "bg" / "rows.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows[r["label"]] = r
    text = lambda name: html.escape((data / name).read_text()) if (data / name).exists() else "(not made)"
    out = ["<!doctype html><meta charset=utf-8><title>LightX2V: LoFi ring attention matmuls beside HiFi2 and dense (task 1003)</title>",
           "<style>body{font:14px sans-serif;margin:16px;background:#111;color:#ddd}video{width:32%}img{max-width:100%}pre{background:#1c1c1c;padding:8px;overflow:auto}h2{margin-top:28px}</style>",
           "<h1>LightX2V, 4 steps, Sol on, 1344x768: ring attention matmuls at LoFi beside HiFi2 and dense</h1>",
           "<p>Every row: dense (no Sol, HiFi2) | HiFi2 with Sol | LoFi with Sol, same seed, same frames. Image cells: LoFi is the default path of the landing head. Strip columns: 4 frames, an x-t slice at a quarter height, the crop where HiFi2 and LoFi differ most.</p>",
           f"<h2>Verdict</h2><pre>{text('verdict.txt')}</pre>"]
    for n, kind, seeds in CELLS:
        out.append(f"<h2>{SECONDS[n]}, {KIND[kind]}</h2>")
        for s in seeds:
            key = f"f{n}.{kind}.s{s}"
            out.append(f"<h3>seed {s}</h3><div>")
            for arm in ARMS:
                src = clip(n, kind, arm, s)
                if src is None:
                    continue
                dst = folder / "mp4" / f"f{n}_{kind}_{arm}_s{s}.mp4"
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copyfile(src, dst)
                out.append(f'<video src="mp4/{dst.name}" controls loop muted preload="none" title="{arm} ({source(src)})"></video>')
            out.append("</div>")
            strip = data / "strips" / f"f{n}_{kind}_s{s}.jpg"
            if strip.exists():
                shutil.copyfile(strip, folder / "img" / strip.name)
                out.append(f'<img src="img/{strip.name}" loading="lazy">')
            lines = []
            if key in first:
                r = first[key]
                lines.append(f"first pass, LoFi against HiFi2: PSNR mean {r['psnr_mean']:.2f} min {r['psnr_min']:.2f} dB, PCC mean {r['pcc_mean']:.4f}, audio cosine {r['audio_cos']:.4f}")
            for cmp in ("lofi_vs_hifi2", "lofi_vs_dense", "hifi2_vs_dense"):
                r = rows.get(f"{key}.{cmp}")
                if r and r.get("valid"):
                    d, m = r["dense"], r["arm"]
                    lines.append(f"background {cmp}: swim px a frame {d['swim_mean']:.3f} -> {m.get('own', {}).get('swim_mean', float('nan')):.3f}, ratio {r.get('ratio_own') or float('nan'):.2f}, "
                                 f"camera {d['cam_px']:.2f}/{m['cam_px']:.2f} px, static share {d['static_frac']:.2f}/{m['static_frac']:.2f}")
            out.append(f"<pre>{html.escape(chr(10).join(lines))}</pre>")
    out += [f"<h2>Background rows by the sheet's rule</h2><pre>{text('bg/table.txt')}</pre>",
            f"<h2>VBench, LoFi against HiFi2</h2><pre>{text('vb/vbench.txt')}</pre>",
            f"<h2>Seconds a clip, per job</h2><pre>{text('timings.txt')}</pre>"]
    (folder / "index.html").write_text("\n".join(out))
    print(f"{folder / 'index.html'}: {sum(1 for _ in (folder / 'mp4').iterdir())} clips")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"pairs": lambda: do_pairs(*args), "match": do_match, "first": lambda: do_first(*args), "strips": lambda: do_strips(*args),
     "vblist": lambda: do_vblist(*args), "vbsum": lambda: do_vbsum(*args), "sheet": lambda: do_sheet(*args)}[cmd]()
