#!/usr/bin/env python3
"""t914 offline steps (CPU, through fasth3-cpu): each arm's saved planes against the default decode of the same latents.

usage: post914.py first|mp4|vblist|sheet [...]   (several steps run in the order given)
  first   PSNR, tile-seam numbers and the 16x difference panels (t792's seam792.py) plus PCC, per arm and clip
          -> out/first.json; also how far a 6 s clip (the first 9 chunks of a 10 s latent) is from the 10 s decode
  mp4     every arm's clips as mp4 (libx264 crf 12, 24 fps, no audio) and, per arm and clip, 2x crops of
          default | arm on the arm's strongest new column and row seam (LoFi arm: where it differs most), with one
          still of each -> the sheet folder
  vblist  the fasth3-score list of all clips -> vb914.list beside this file
  sheet   the sheet folder's index.html (first pass, timings, the verdict once out/verdict.json is there, clips)
Planes are yuv420 planar (T, H*3//2, W) uint8, as drive_t914.py saves them.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
R = Path(os.environ.get("T914_OUT", "/home/smarton/fasth3/data/t914/out"))
S = Path(os.environ.get("T914_SHEET", "/home/smarton/fasth3/private/vae-cuts-sheet"))
ARMS = ["default", "o32", "lofi", "both"]
ARM_TEXT = {
    "default": "default (overlap 64, HiFi)",
    "o32": "tile overlap 32",
    "lofi": "LoFi decoder matmuls",
    "both": "overlap 32 + LoFi",
}
H, W, FPS = 768, 1344, 24
CW, CH = 336, 192  # the crop, shown at 2x
DIMS = "subject_consistency,background_consistency,imaging_quality,motion_smoothness"


def planes(arm, clip):
    return np.load(R / arm / "planes" / f"{clip}.npy", mmap_mode="r")


def clips(arm="default"):
    return sorted(p.stem for p in (R / arm / "planes").glob("*.npy"))


def psnr(mse):
    return round(float(10 * np.log10(255.0**2 / max(mse, 1e-12))), 2)


def pcc(a, r):
    n = sx = sy = sxx = syy = sxy = 0.0
    for i in range(0, len(a), 16):
        x, y = a[i : i + 16].astype(np.float64).ravel(), r[i : i + 16].astype(np.float64).ravel()
        n, sx, sy, sxx, syy, sxy = n + x.size, sx + x.sum(), sy + y.sum(), sxx + x @ x, syy + y @ y, sxy + x @ y
    return round(float((n * sxy - sx * sy) / np.sqrt((n * sxx - sx**2) * (n * syy - sy**2))), 6)


def first():
    report = {}
    for arm in ARMS[1:]:
        if not clips(arm):
            continue
        out = S / "seam" / arm
        seam = [sys.executable, str(D.parent / "t792" / "seam792.py"), str(R / "default"), str(R / arm), str(out), str(H)]
        subprocess.run(seam, check=True, stdout=subprocess.DEVNULL)
        report[arm] = json.loads((out / "seam.json").read_text())
        for clip, row in report[arm].items():
            row["pcc"] = pcc(planes(arm, clip), planes("default", clip))
            print(arm, clip, row["psnr_db"], row["pcc"], flush=True)
    cut = {}
    for clip in clips():
        if "6_" in clip:
            a, r = planes("default", clip), planes("default", clip.replace("6_", "10_"))
            mse = [float(((a[i].astype(np.float32) - r[i]) ** 2).mean()) for i in range(len(a))]
            same = next((i for i, m in enumerate(mse) if m > 0), len(mse))
            cut[clip] = {"frames": len(a), "psnr_db": psnr(float(np.mean(mse))), "frames_equal_from_start": same}
    report["six_s_against_ten_s_default"] = cut
    (R / "first.json").write_text(json.dumps(report, indent=1))


def encode(chunks, w, h, path, scale=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p"]
    cmd += ["-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
    if scale != 1:
        cmd += ["-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor"]
    cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for chunk in chunks:
            proc.stdin.write(chunk)
        proc.stdin.close()
    assert proc.returncode == 0, cmd
    tmp.rename(path)


def window(arm, clip, at, axis):
    """A CW x CH crop centred on line `at` of `axis` (0: a column, 1: a row), placed along it where the arm differs
    most from the default decode."""
    a, r = planes(arm, clip), planes("default", clip)
    idx = np.linspace(0, len(a) - 1, 8).astype(int)
    size, full, other = ((CW, W, CH), (CH, H, CW))[axis]
    lo = int(np.clip(at - size // 2, 0, full - size)) & ~1
    sel = (slice(None), slice(0, H), slice(lo, lo + CW)) if axis == 0 else (slice(None), slice(lo, lo + CH))
    d = np.abs(a[idx][sel].astype(np.int16) - r[idx][sel]).mean(axis=(0, 2 - axis))
    along = int(np.convolve(d, np.ones(other), mode="valid").argmax()) & ~1
    return (lo, along) if axis == 0 else (along, lo)


def side_by_side(arm, clip, x0, y0):
    a, r = planes(arm, clip), planes("default", clip)
    for i in range(0, len(a), 16):
        ys, cs = [], []
        for block in (r[i : i + 16], a[i : i + 16]):
            ys.append(block[:, y0 : y0 + CH, x0 : x0 + CW])
            chroma = np.ascontiguousarray(block[:, H:]).reshape(len(block), 2, H // 2, W // 2)
            cs.append(chroma[:, :, y0 // 2 : (y0 + CH) // 2, x0 // 2 : (x0 + CW) // 2])
        y, c = np.concatenate(ys, axis=2), np.concatenate(cs, axis=3)
        for k in range(len(y)):
            yield y[k].tobytes() + c[k].tobytes()


def mp4():
    report = json.loads((R / "first.json").read_text())
    crops = {}
    for arm in ARMS:
        for clip in clips(arm):
            path = S / "clips" / arm / f"{clip}.mp4"
            if not path.exists():
                a = planes(arm, clip)
                encode((a[i : i + 16].tobytes() for i in range(0, len(a), 16)), W, H, path)
                print(path, flush=True)
            if arm == "default":
                continue
            row = report[arm][clip]
            spots = [("diff", row["diff_col_peak"][0], 0)]
            if arm != "lofi":
                spots = [(k, row[f"seam_{k}"]["arm_over_ref_top5"][0][0], axis) for axis, k in enumerate(("col", "row"))]
            for label, at, axis in spots:
                x0, y0 = window(arm, clip, at, axis)
                stem = f"{arm}_{clip}_{label}"
                path = S / "crops" / f"{stem}.mp4"
                if not path.exists():
                    encode(side_by_side(arm, clip, x0, y0), 2 * CW, CH, path, scale=2)
                    still = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-vf"]
                    still += [f"select=eq(n\\,{min(row['worst_frame'], row['frames'] - 1)})", "-vframes", "1"]
                    subprocess.run(still + [str(S / "crops" / f"{stem}.png")], check=True)
                crops[stem] = {"arm": arm, "clip": clip, "line": label, "at": at, "x0": x0, "y0": y0}
    (R / "crops.json").write_text(json.dumps(crops, indent=1))


def vblist():
    vb = R.parent / "vb"
    vb.mkdir(exist_ok=True)
    lines = [
        f"{S / 'clips' / arm / (clip + '.mp4')} t914_{arm}_{clip} {DIMS} {vb / f'{arm}_{clip}.log'}\n"
        for arm in ARMS
        for clip in clips(arm)
    ]
    (D / "vb914.list").write_text("".join(lines))
    print(len(lines), "clips in", D / "vb914.list")


def timings():
    path = R / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    out = {}
    for row in rows:
        out.setdefault((row["arm"], row["chunks"]), []).append({"wall": row["wall_s"], "load1": row["load1"], **row["profile"]})
    return {k: {f: round(float(np.mean([r.get(f, 0) for r in v])), 3) for f in v[0]} | {"n": len(v)} for k, v in out.items()}


def table(head, rows):
    cells = lambda tag, row: "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>"
    return "<table>" + cells("th", head) + "".join(cells("td", row) for row in rows) + "</table>"


def sheet():
    report = json.loads((R / "first.json").read_text())
    crops = json.loads((R / "crops.json").read_text()) if (R / "crops.json").exists() else {}
    html = [
        "<!doctype html><meta charset=utf-8><title>H3 VAE decode cuts: tile overlap 32 and LoFi decoder matmuls</title>",
        "<style>body{font:14px sans-serif;margin:20px}table{border-collapse:collapse;margin:8px 0}"
        "td,th{border:1px solid #999;padding:3px 7px}.v{display:flex;gap:8px;flex-wrap:wrap}figure{margin:6px 0}"
        "video,img{max-width:100%}</style>",
        "<h1>H3 VAE decode cuts: tile overlap 32 and LoFi decoder matmuls (task 914)</h1>",
        "<p>Every arm decodes the same saved latents on the 4x8 Blackhole Galaxy at 1344x768, as the pipeline serves "
        "the decode. eros = 10Eros-Max, hf = HyperFlow; 10 = 243 frames, 6 = 158 frames (the first 9 chunks of the "
        "10 s latents). The audio decoder is not changed, so the clips carry no audio. Crops are 2x, default on the "
        "left, the arm on the right, on the arm's strongest new tile seam.</p>",
    ]
    verdict = R / "verdict.json"
    if verdict.exists():
        v = json.loads(verdict.read_text())
        html += ["<h2>Verdict</h2>", table(v["head"], v["rows"]), f"<p>{v.get('note', '')}</p>"]
    t = timings()
    if t:
        keys = ["n", "wall", "device", "readback", "readback_join", "blend", "total", "waves", "load1"]
        html += ["<h2>Decode time (s, mean of the timed repetitions, 10Eros seed 0)</h2>"]
        html += [table(["arm", "chunks"] + keys, [[ARM_TEXT[a], c] + [row.get(k, "") for k in keys] for (a, c), row in sorted(t.items())])]
    rows = []
    for arm in ARMS[1:]:
        for clip, row in report.get(arm, {}).items():
            col, line = row["seam_col"], row["seam_row"]
            rows.append([ARM_TEXT[arm], clip, row["psnr_db"], row["worst_frame_luma_psnr_db"], row["pcc"]]
                        + [f"{s['arm_max']} / {s['ref_max']}, new: {s['arm_over_ref_top5'][0][1]}x at {s['arm_over_ref_top5'][0][0]}" for s in (col, line)]
                        + [f"<a href='seam/{arm}/{row['png'].split()[0]}'>panel</a>"])
    html += ["<h2>First pass against the default decode</h2>",
             "<p>Seam: the largest one-line luma step over the 16 lines around it, arm / default, and the line where "
             "the arm stands furthest above the default. Panel: default | arm | 16x difference.</p>",
             table(["arm", "clip", "PSNR dB", "worst frame luma PSNR dB", "PCC", "column seam", "row seam", "16x"], rows)]
    for clip in clips():
        html += [f"<h2>{clip}</h2><div class=v>"]
        for arm in ARMS:
            if (S / "clips" / arm / f"{clip}.mp4").exists():
                src = f"clips/{arm}/{clip}.mp4"
                html += [f"<figure><video src='{src}' width=640 controls loop muted playsinline preload=metadata></video>"
                         f"<figcaption>{ARM_TEXT[arm]} (<a href='{src}'>1x</a>)</figcaption></figure>"]
        html += ["</div><div class=v>"]
        for stem, c in crops.items():
            if c["clip"] == clip:
                html += [f"<figure><video src='crops/{stem}.mp4' controls loop muted playsinline preload=metadata></video>"
                         f"<figcaption>default | {ARM_TEXT[c['arm']]}, 2x at x {c['x0']}, y {c['y0']} ({c['line']} {c['at']}; "
                         f"<a href='crops/{stem}.png'>still</a>)</figcaption></figure>"]
        html += ["</div>"]
    S.mkdir(parents=True, exist_ok=True)
    (S / "index.html").write_text("\n".join(html))
    print(S / "index.html")


if __name__ == "__main__":
    for step in sys.argv[1:]:
        {"first": first, "mp4": mp4, "vblist": vblist, "sheet": sheet}[step]()
