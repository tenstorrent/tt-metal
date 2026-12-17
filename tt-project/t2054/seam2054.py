#!/usr/bin/env python3
"""Task 2054: the seam line of NOTES.md (lines 73-79): decode tile overlap 32 (`srv`) against 64 (`ov64`), same seed.

python3 seam2054.py [--out DIR] [<srv.mp4> <ov64.mp4> ...]
No clips given: clip-srv-s<seed>.mp4 and clip-ov64-s<seed>.mp4 of /home/smarton/fasth3/data/t2054/out/j1*/ (each from
the last folder that holds it). The seed is read from the first file's name (-s<seed>).

Task 1066's step measure (seamlook.py `steps`, seamcols.py): d = luma of srv minus ov64 on every 4th frame; the step
across the edge x|x+1 = mean of the K=4 columns after it minus the K=4 before it, in SEG=64-row pieces, then the mean
over time; the same along rows (d transposed, 64-column pieces). q[edge] = mean over the pieces of |time-mean step|.
At the 32 px decode's own borders (columns 208-256, 416-464, 640-672, 864-896, 1088-1120; rows 160-256, 336-416,
512-592; each band with 2 px either side, seamcols.py's own reading) it prints per seed:
- the widest time-mean |step| of a piece and its place; verdict: not above 2.0 grey levels;
- the bands' mean of q and the median of q over all edges (the floor), per axis; verdict: mean not above 2 x median;
- the three widest places (not within 64 px along and 128 px across of one another), each with a sheet
  DIR/seam-s<seed>-<n>.png: srv | ov64 at 2x, and both again at contrast x8, on the frame where the step there is largest;
- luma PSNR of srv against ov64 over all frames (a row).
Luma is the Y plane of the decoded mp4 as it is (limited range, no scaling), as task 1066 read its raw frames."""
import argparse
import glob
import re
import subprocess
from pathlib import Path

import numpy as np

W, H = 1344, 768
SEG, K = 64, 4
BANDS = {
    "column": ((208, 256), (416, 464), (640, 672), (864, 896), (1088, 1120)),
    "row": ((160, 256), (336, 416), (512, 592)),
}
PAD = 2  # seamcols.py: range(s - 2, s + w + 3)
WIDEST, FLOOR = 2.0, 2.0
D = Path("/home/smarton/fasth3/data/t2054")


def steps(d):
    """d: frames x H x W (arm - control). Step across each vertical edge x|x+1, per frame, in SEG-row pieces."""
    c = np.cumsum(d, axis=2, dtype=np.float32)
    after = (c[:, :, 2 * K :] - c[:, :, K:-K]) / K  # mean of x+1..x+K
    before = (c[:, :, K:-K] - c[:, :, : -2 * K]) / K  # mean of x-K+1..x
    st = after - before  # edge index e -> between columns e+K and e+K+1
    f, h, w = st.shape
    return st[:, : h // SEG * SEG].reshape(f, h // SEG, SEG, w).mean(2)  # frames x pieces x edges


def yuv(clip):
    """The clip's frames as they are: frames x (W*H*3/2) of yuv420p."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    assert len(raw) and len(raw) % (W * H * 3 // 2) == 0, (clip, len(raw))
    return np.frombuffer(raw, np.uint8).reshape(-1, W * H * 3 // 2)


def rgb(frame):
    """score1066.rgb: one yuv420p frame, BT.601 limited range, as uint8 RGB."""
    f = frame.astype(np.float32)
    y = (f[: W * H].reshape(H, W) - 16) * (255 / 219)
    u, v = (
        (f[a : a + W * H // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1) - 128) * (255 / 224)
        for a in (W * H, W * H * 5 // 4)
    )
    x = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def read(srv, ov, out):
    from PIL import Image, ImageDraw

    seed = (re.search(r"-s(\d+)", Path(srv).name) or [None, "?"])[1]
    a, b = yuv(srv), yuv(ov)
    n = min(len(a), len(b))
    ya, yb = a[:, : W * H].reshape(-1, H, W), b[:, : W * H].reshape(-1, H, W)
    psnr = []
    for i in range(n):
        mse = float(np.mean((ya[i].astype(np.float32) - yb[i].astype(np.float32)) ** 2))
        psnr.append(99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse))
    idx = list(range(0, n, 4))
    d = ya[idx].astype(np.float32) - yb[idx].astype(np.float32)
    print("s%s: %s (%d frames) against %s (%d frames), %d frames measured" % (seed, srv, len(a), ov, len(b), len(idx)))
    cands, ok_floor, widest = [], True, None
    for axis, dd in (("column", d), ("row", d.transpose(0, 2, 1))):
        st = steps(dd)
        m = np.abs(st.mean(0))  # pieces x edges: a seam that stays in place
        q = m.mean(0)  # per edge
        edges = sorted({e for s, t in BANDS[axis] for e in range(s - PAD, t + PAD + 1)})
        ix = [e - K for e in edges]
        mean, med = float(q[ix].mean()), float(np.median(q))
        p, e = np.unravel_index(m[:, ix].argmax(), m[:, ix].shape)
        top = (float(m[p, ix[e]]), axis, edges[e], int(p * SEG))
        widest = max(widest, top) if widest else top
        pa, ea = np.unravel_index(m.argmax(), m.shape)
        hold = mean <= FLOOR * med + 1e-9
        ok_floor &= hold
        other = "columns" if axis == "row" else "rows"
        print(
            "s%s %-6s edges: widest piece at the borders %.3f (edge %d|%d, %s %d-%d) | bands' mean %.3f | median of all %d edges %.3f | "
            "mean / median %.2f, bar %.1f: %s | row: widest anywhere %.3f (edge %d, %s from %d)"
            % (
                seed,
                axis,
                top[0],
                top[2],
                top[2] + 1,
                other,
                top[3],
                top[3] + SEG - 1,
                mean,
                len(q),
                med,
                mean / med if med > 0 else float("inf"),
                FLOOR,
                "hold" if hold else "MISS",
                float(m.max()),
                int(ea + K),
                other,
                int(pa * SEG),
            )
        )
        for e in edges:
            for p in range(m.shape[0]):
                cands.append((float(m[p, e - K]), axis, e, p * SEG, idx[int(np.abs(st[:, p, e - K]).argmax())]))
        del st
    ok_wide = widest[0] <= WIDEST + 1e-9
    print(
        "s%s widest time-mean step of a piece at the borders: %.3f grey levels (%s edge %d, piece from %d) | bar %.1f (one-pass record 1.74): %s"
        % (seed, widest[0], widest[1], widest[2], widest[3], WIDEST, "hold" if ok_wide else "MISS")
    )
    print("s%s bands' mean against 2 x the median of all edges, both axes: %s" % (seed, "hold" if ok_floor else "MISS"))
    cands.sort(reverse=True)
    picks = []
    for c in cands:
        if all(not (c[1] == x[1] and abs(c[2] - x[2]) < 64 and abs(c[3] - x[3]) < 128) for x in picks):
            picks.append(c)
        if len(picks) == 3:
            break
    S = 256  # the crop's side in the clip; shown at 2x
    for k, (step, axis, e, p, fr) in enumerate(picks, 1):
        x0, y0 = (e - S // 2, p + SEG // 2 - S // 2) if axis == "column" else (p + SEG // 2 - S // 2, e - S // 2)
        x0, y0 = int(np.clip(x0, 0, W - S)), int(np.clip(y0, 0, H - S))
        fa, fb = rgb(a[fr]), rgb(b[fr])
        base = fa[y0 : y0 + S, x0 : x0 + S].astype(np.float32).mean((0, 1))
        sheet = Image.new("RGB", (4 * S, 2 * (2 * S + 14)))
        dr = ImageDraw.Draw(sheet)
        for j, (who, im, gain) in enumerate(
            (("srv (32)", fa, 1), ("ov64", fb, 1), ("srv (32) x8", fa, 8), ("ov64 x8", fb, 8))
        ):
            crop = im[y0 : y0 + S, x0 : x0 + S].astype(np.float32)
            if gain > 1:
                crop = (crop - base) * gain + 128
            ox, oy = (j % 2) * 2 * S, (j // 2) * (2 * S + 14)
            sheet.paste(
                Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize((2 * S, 2 * S), Image.NEAREST),
                (ox, oy + 14),
            )
            at = "x %d" % (2 * (e + 1 - x0)) if axis == "column" else "y %d" % (2 * (e + 1 - y0))
            dr.text(
                (ox + 3, oy + 1),
                "%s s%s frame %d x%d y%d 2x | %s edge %d at %s here | step %.2f"
                % (who, seed, fr, x0, y0, axis, e, at, step),
                fill=(255, 255, 255),
            )
        png = out / ("seam-s%s-%d.png" % (seed, k))
        sheet.save(png)
        print(
            "s%s place %d: %s edge %d|%d, piece from %d, time-mean step %.3f, frame %d, crop x%d y%d -> %s"
            % (seed, k, axis, e, e + 1, p, step, fr, x0, y0, png)
        )
    print(
        "s%s luma PSNR of srv against ov64 (a row, first pass only): mean %.2f dB, lowest %.2f dB at frame %d"
        % (seed, float(np.mean(psnr)), float(np.min(psnr)), int(np.argmin(psnr)))
    )
    return seed, widest, ok_wide, ok_floor


ap = argparse.ArgumentParser()
ap.add_argument("clips", nargs="*")
ap.add_argument("--out", default=str(D / "read" / "seam"))
a = ap.parse_args()
clips = a.clips
if not clips:
    dirs = sorted(glob.glob(str(D / "out" / "j1*")), key=lambda p: (len(p), p))
    held = lambda name: next((str(Path(o) / name) for o in reversed(dirs) if (Path(o) / name).exists()), None)
    for s in (42, 43, 44):
        pair = [held("clip-%s-s%d.mp4" % (arm, s)) for arm in ("srv", "ov64")]
        if all(pair):
            clips += pair
        else:
            print("s%d: not read (clip of srv or ov64 missing)" % s)
assert clips and len(clips) % 2 == 0, "give pairs: <srv.mp4> <ov64.mp4> ..."
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
res = [read(clips[i], clips[i + 1], out) for i in range(0, len(clips), 2)]
print(
    "SEAM LINE over seeds %s: widest %s (bar %.1f): %s | bands' mean <= %.0f x median: %s | the look at the places above is the worker's"
    % (
        ",".join(r[0] for r in res),
        " ".join("s%s %.3f" % (r[0], r[1][0]) for r in res),
        WIDEST,
        "hold" if all(r[2] for r in res) else "MISS s" + ",s".join(r[0] for r in res if not r[2]),
        FLOOR,
        "hold" if all(r[3] for r in res) else "MISS s" + ",s".join(r[0] for r in res if not r[3]),
    )
)
