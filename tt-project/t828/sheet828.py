"""t828: build the sheet's pictures and numbers. Run as `fasth3-cpu python -I sheet828.py [--main] [cell id ...]`.

Per cell and Sol arm (cells828.py says which clips):
- <PUB>/png/<cell>_<arm>.png: 5 frames at the same indices (first, 25%, 50%, 75%, last), full resolution, in columns
  dense | Sol | absolute difference x4, and a last row with the 672x384 window of largest mean difference among those
  frames at 2x (nearest neighbour);
- <PUB>/thumb/<cell>_<arm>.jpg: the PNG at 1/4 size, for the page;
- <PUB>/mp4/<cell>_<arm>.mp4: dense left, Sol right, the same frames, the dense clip's audio;
- <WORK>/look/<cell>_<arm>/*.png: full-resolution tiles the worker reads for the written look;
- <WORK>/cells/<cell>_<arm>.json: PSNR, PCC and audio cosine against dense, frame-to-frame change and block-edge
  ratios of both clips. PSNR = 10 log10(255^2 / mean per-frame MSE), as tt-project/t807/eval807.py.
A cell and arm whose json is newer than both clips is skipped. --main: main arms only.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import cells828 as C  # noqa: E402

W, H = 1344, 768
CW, CH = 672, 384  # crop window
GAP, BAND, TITLE = 8, 44, 64
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def frames(path):
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE
    )
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close()
    p.wait()


def count(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    return int(out.stdout.strip().strip(","))


def grid_ratio(luma, period):
    """Mean gradient across the lines of a `period`-pixel grid over the mean gradient elsewhere (1.0 = no grid)."""
    gx = np.abs(np.diff(luma, axis=1)).mean(axis=0)  # W-1 column boundaries; boundary c sits between c and c+1
    gy = np.abs(np.diff(luma, axis=0)).mean(axis=1)
    out = []
    for g in (gx, gy):
        on = (np.arange(1, g.size + 1) % period) == 0
        out.append(g[on].mean() / max(g[~on].mean(), 1e-9))
    return float(np.mean(out))


def diff4(a, b):
    return np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * 4, 0, 255).astype(np.uint8)


def best_window(d):
    """(mean, x0, y0) of the CWxCH window with the largest mean of d (H, W), on a 16-pixel grid."""
    s = np.pad(d.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys, xs = np.arange(0, H - CH + 1, 16), np.arange(0, W - CW + 1, 16)
    win = s[ys[:, None] + CH, xs[None, :] + CW] - s[ys[:, None], xs[None, :] + CW] - s[ys[:, None] + CH, xs[None, :]] + s[ys[:, None], xs[None, :]]
    j, i = np.unravel_index(int(win.argmax()), win.shape)
    return float(win[j, i] / (CW * CH)), int(xs[i]), int(ys[j])


def build(cell, arm):
    cid = f"{cell['id']}_{arm['arm']}"
    out = C.WORK / "cells" / f"{cid}.json"
    dense, sol = cell["dense"] + ".mp4", arm["stem"] + ".mp4"
    if out.exists() and out.stat().st_mtime > max(Path(dense).stat().st_mtime, Path(sol).stat().st_mtime) and json.loads(out.read_text()).get("dense") == dense:
        return False
    n = count(dense)
    assert n == count(sol) == cell["frames"], f"{cid}: frame counts {n} {count(sol)} {cell['frames']}"
    idx = [round(q * (n - 1)) for q in (0, 0.25, 0.5, 0.75, 1)]
    keep, mse = {}, []
    sa = sb = saa = sbb = sab = 0.0
    change = {"dense": [], "sol": []}
    grid = {k: {16: [], 32: []} for k in ("dense", "sol", "diff")}
    prev = None
    for i, (a, b) in enumerate(zip(frames(dense), frames(sol))):
        fa, fb = a.astype(np.float64), b.astype(np.float64)
        mse.append(float(((fa - fb) ** 2).mean()))
        sa += fa.sum(); sb += fb.sum(); saa += (fa * fa).sum(); sbb += (fb * fb).sum(); sab += (fa * fb).sum()
        la, lb = fa.mean(axis=2), fb.mean(axis=2)
        if prev is not None:
            change["dense"].append(float(np.abs(la - prev[0]).mean()))
            change["sol"].append(float(np.abs(lb - prev[1]).mean()))
        prev = (la, lb)
        if i % 8 == 0 or i in idx:
            for p in (16, 32):
                grid["dense"][p].append(grid_ratio(la, p))
                grid["sol"][p].append(grid_ratio(lb, p))
                grid["diff"][p].append(grid_ratio(np.abs(la - lb), p))
        if i in idx:
            keep[i] = (a.copy(), b.copy())
    assert len(mse) == n, f"{cid}: decoded {len(mse)} of {n} frames"
    N = n * W * H * 3
    cov = sab / N - (sa / N) * (sb / N)
    pcc = cov / np.sqrt((saa / N - (sa / N) ** 2) * (sbb / N - (sb / N) ** 2))
    wa, wb = (np.load(s + ".npy").astype(np.float64).ravel() for s in (cell["dense"], arm["stem"]))
    m = min(wa.size, wb.size)
    cos = float(np.dot(wa[:m], wb[:m]) / (np.linalg.norm(wa[:m]) * np.linalg.norm(wb[:m]) + 1e-12))

    # the window of largest mean difference among the 5 frames
    best = max((best_window(np.abs(keep[i][0].astype(np.int16) - keep[i][1].astype(np.int16)).mean(axis=2)) + (i,) for i in idx), key=lambda t: t[0])
    cmean, x0, y0, ci = best

    font, small = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 24)
    width = 3 * W + 2 * GAP
    sheet = Image.new("RGB", (width, TITLE + 6 * (BAND + H)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    name = f"{C.MODELS[cell['model']]}, {C.LENGTH[cell['frames']]} ({n} frames), {C.JOB[cell['task']]} job, seed {cell['seed']}"
    draw.text((12, 14), f"{name}   |   dense against Sol arm {arm['arm']}   |   PSNR {10 * np.log10(255 ** 2 / np.mean(mse)):.2f} dB, audio cosine {cos:.3f}", font=font, fill=(255, 255, 255))
    y = TITLE
    for i in idx:
        a, b = keep[i]
        for k, (label, img) in enumerate((("dense", a), (f"Sol {arm['arm']}", b), ("absolute difference x4", diff4(a, b)))):
            x = k * (W + GAP)
            draw.text((x + 10, y + 8), f"frame {i + 1} of {n} (t = {i / 24:.2f} s)   {label}", font=small, fill=(230, 230, 230))
            sheet.paste(Image.fromarray(img), (x, y + BAND))
        if i == ci:
            x = 2 * (W + GAP)
            draw.rectangle((x + x0, y + BAND + y0, x + x0 + CW - 1, y + BAND + y0 + CH - 1), outline=(255, 255, 0), width=2)
        y += BAND + H
    a, b = keep[ci]
    crops = [im[y0 : y0 + CH, x0 : x0 + CW] for im in (a, b, diff4(a, b))]
    for k, (label, img) in enumerate(zip(("dense", f"Sol {arm['arm']}", "absolute difference x4"), crops)):
        x = k * (W + GAP)
        draw.text((x + 10, y + 8), f"2x crop of frame {ci + 1}, window x {x0}-{x0 + CW}, y {y0}-{y0 + CH} (largest difference)   {label}", font=small, fill=(255, 255, 0))
        sheet.paste(Image.fromarray(img).resize((W, H), Image.NEAREST), (x, y + BAND))
    for d in ("png", "thumb", "mp4"):
        (C.PUB / d).mkdir(parents=True, exist_ok=True)
    sheet.save(C.PUB / "png" / f"{cid}.png", compress_level=3)
    sheet.resize((width // 4, sheet.height // 4), Image.LANCZOS).save(C.PUB / "thumb" / f"{cid}.jpg", quality=85)

    # tiles for the written look, each at native resolution
    look = C.WORK / "look" / cid
    look.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(look / "frame_dense.png")
    Image.fromarray(b).save(look / "frame_sol.png")
    Image.fromarray(diff4(a, b)).save(look / "frame_diff4.png")
    tile = Image.new("RGB", (W, H), (20, 20, 20))
    tile.paste(Image.fromarray(crops[0]), (0, 0)); tile.paste(Image.fromarray(crops[1]), (CW, 0))
    mid = idx[2] if ci != idx[2] else idx[3]
    tile.paste(Image.fromarray(crops[2]), (0, CH))
    tile.paste(Image.fromarray(diff4(*keep[mid])).resize((CW, CH), Image.LANCZOS), (CW, CH))
    tile.save(look / "crop_dense_sol_diff.png")
    # the four other frames at half size (2x2), one tile per clip
    others = [i for i in idx if i != ci][:4]
    for which, name in ((1, "sol_other_frames.png"), (0, "dense_other_frames.png")):
        strip = Image.new("RGB", (W, H), (20, 20, 20))
        for k, i in enumerate(others):
            strip.paste(Image.fromarray(keep[i][which]).resize((CW, CH), Image.LANCZOS), ((k % 2) * CW, (k // 2) * CH))
        strip.save(look / name)

    txt = "drawtext=fontfile=%s:text='%s':x=16:y=16:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=6"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", dense, "-i", sol, "-filter_complex",
         f"[0:v]{txt % (FONT, 'dense')}[a];[1:v]{txt % (FONT, 'Sol ' + arm['arm'].replace('@', ' tau '))}[b];[a][b]hstack=inputs=2[v]",
         "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy",
         "-movflags", "+faststart", str(C.PUB / "mp4" / f"{cid}.mp4")],
        check=True,
    )
    rec = dict(
        id=cid, cell=cell["id"], arm=arm["arm"], source=cell["source"], dense=dense, sol=sol, frames=n, idx=idx,
        psnr=float(10 * np.log10(255 ** 2 / np.mean(mse))), psnr_min_frame=float(10 * np.log10(255 ** 2 / max(mse))),
        psnr_by_frame=[round(float(10 * np.log10(255 ** 2 / max(v, 1e-9))), 2) for v in mse],
        pcc=float(pcc), audio_cos=cos,
        audio_rms=[float(np.sqrt((w ** 2).mean())) for w in (wa, wb)],
        change={k: float(np.mean(v)) for k, v in change.items()},
        change_max={k: float(np.max(v)) for k, v in change.items()},
        grid={k: {str(p): float(np.mean(v)) for p, v in g.items()} for k, g in grid.items()},
        crop=dict(frame=ci, x0=x0, y0=y0, mean_abs_diff=cmean),
    )
    (C.WORK / "cells").mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.rename(out)
    print(f"[sheet828] {cid}: PSNR {rec['psnr']:.2f} dB, PCC {rec['pcc']:.4f}, audio cosine {cos:.3f}, crop frame {ci + 1} at {x0},{y0}", flush=True)
    return True


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for main_only in (True, False):
        if not main_only and "--main" in sys.argv:
            break
        for cell in C.cells():
            if args and cell["id"] not in args:
                continue
            for k, arm in enumerate(cell["arms"]):
                if (k == 0) == main_only:
                    build(cell, arm)
    print("[sheet828] done", flush=True)


if __name__ == "__main__":
    main()
