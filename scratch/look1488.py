"""t1488: look at Flash ON against Flash OFF, the same clips from the same start noise.

Run:  fasth3-cpu python scratch/look1488.py [sheets|mp4|all]      (default: all)
Reads raw I420 frames (BT.601 limited range, what utils/yuv_d2h.py writes) through np.memmap.
Writes crops-s<seed>.png, frames-s<seed>.png, diff.txt and, for seed 44, diff-s44.mp4.
The mp4 step replaces this process with ffmpeg (os.execvp), so there is one CPU process at a time.
"""

import os
import shutil
import sys

import cv2
import numpy as np

cv2.setNumThreads(4)

ROOT = os.environ.get("LOOK_ROOT", "/home/smarton/fasth3/data/t1488/out-98a330c029b2")
OUT = os.environ.get("LOOK_OUT", "/home/smarton/fasth3/data/t1488/post-look")
ON = os.environ.get("LOOK_ON", "on")  # the arm set beside off: on, or ld (the 15 s spread arm)
SUF = os.environ.get("LOOK_SUF", "1")  # label suffix: flashon1 / flashoff1, or 15 for flashon15 / flashoff15
W, H, N = 1344, 768, int(os.environ.get("LOOK_N", "243"))
FRAME_BYTES = W * H * 3 // 2
SEEDS = (42, 43, 44)
CROP_FRAMES = (8, 24, 120)
SHEET_FRAMES = (0, 8, 24, 60, 120, 180, 242) if N == 243 else (0, 8, 24, 60, 120, 240, N - 1)
CX, CY, CW, CH = 100, 330, 320, 240
PANE = (448, 256)
GAIN = 8


def path(arm, seed):
    return f"{ROOT}/flash{arm}{SUF}/frames/flash{arm}{SUF}-ex4s-n{N}-f6-e-s{seed}.yuv"


def arm_frames(arm, seed):
    p = path(arm, seed)
    size = os.path.getsize(p)
    if size != FRAME_BYTES * N:
        raise SystemExit(f"{p}: {size} bytes, expected {FRAME_BYTES * N} ({W}x{H} yuv420p x {N})")
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(N, H * 3 // 2, W))


def rgb(frame):
    return cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_YUV2RGB_I420)  # BT.601 limited


def luma_diff(a, b):
    return np.abs(a[:H].astype(np.int16) - b[:H].astype(np.int16))


def diff_pane(d):
    g = np.clip(d * GAIN, 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def caption_pane(img, text):
    band = np.zeros((26, img.shape[1], 3), np.uint8)
    cv2.putText(band, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def write_png(name, img):
    cv2.imwrite(f"{OUT}/{name}", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def crop2x(img):
    c = img[CY : CY + CH, CX : CX + CW]
    return cv2.resize(c, (CW * 2, CH * 2), interpolation=cv2.INTER_LANCZOS4)


def small(img):
    return cv2.resize(img, PANE, interpolation=cv2.INTER_AREA)


def sharp(y):
    return float(cv2.Laplacian(y[CY : CY + CH, CX : CX + CW].astype(np.float32), cv2.CV_32F).var())


def sheets():
    os.makedirs(OUT, exist_ok=True)
    lines = [
        f"t1488 Flash ON vs OFF, {W}x{H} yuv420p, {N} frames, luma in grey levels (0-255 scale)",
        f"inputs: {ROOT}/flash{{on,off}}1/frames/",
        "",
    ]
    for seed in SEEDS:
        on, off = arm_frames(ON, seed), arm_frames("off", seed)

        rows = []
        for f in CROP_FRAMES:
            d = luma_diff(on[f], off[f])
            panes = [
                caption_pane(crop2x(rgb(on[f])), f"s{seed} f{f} ON"),
                caption_pane(crop2x(rgb(off[f])), f"s{seed} f{f} OFF"),
                caption_pane(crop2x(diff_pane(d)), f"s{seed} f{f} |ON-OFF| x{GAIN} luma"),
            ]
            rows.append(np.hstack(panes))
        write_png(f"crops-s{seed}.png", np.vstack(rows))

        r_on, r_off, r_d = [], [], []
        for f in SHEET_FRAMES:
            r_on.append(caption_pane(small(rgb(on[f])), f"s{seed} f{f} ON"))
            r_off.append(caption_pane(small(rgb(off[f])), f"s{seed} f{f} OFF"))
            r_d.append(caption_pane(small(diff_pane(luma_diff(on[f], off[f]))), f"f{f} |ON-OFF| x{GAIN}"))
        write_png(f"frames-s{seed}.png", np.vstack([np.hstack(r_on), np.hstack(r_off), np.hstack(r_d)]))

        mad = np.zeros(N)
        sq = 0.0
        signed = np.zeros(3)  # mean ON-OFF for Y, U, V
        peak = 0
        for f in range(N):
            a, b = on[f].astype(np.int16), off[f].astype(np.int16)
            dy = a[:H] - b[:H]
            mad[f] = np.abs(dy).mean()
            sq += float((dy.astype(np.int32) ** 2).sum())
            peak = max(peak, int(np.abs(dy).max()))
            dc = (a[H:] - b[H:]).reshape(2, H // 4, W)
            signed += (dy.mean(), dc[0].mean(), dc[1].mean())
        mse = sq / (N * H * W)
        psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
        signed /= N
        lines += [
            f"seed {seed}",
            "  mean |ON-OFF| luma per frame: " + "  ".join(f"f{f}={mad[f]:.3f}" for f in SHEET_FRAMES),
            f"  over all {N} frames: mean={mad.mean():.3f}  max={mad.max():.3f} (frame {int(mad.argmax())})"
            f"  min={mad.min():.3f} (frame {int(mad.argmin())})",
            f"  PSNR ON vs OFF luma, all frames: {psnr:.2f} dB   largest single-pixel luma difference: {peak}",
            f"  mean signed ON-OFF: Y={signed[0]:+.3f}  U={signed[1]:+.3f}  V={signed[2]:+.3f}",
            "  crop sharpness (Laplacian variance of luma, ON / OFF): "
            + "  ".join(f"f{f}={sharp(on[f][:H]):.1f}/{sharp(off[f][:H]):.1f}" for f in CROP_FRAMES),
            f"  identical bytes: {'yes' if peak == 0 and not signed.any() else 'no'}",
            "",
        ]
        del on, off
    with open(f"{OUT}/diff.txt", "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


def mp4(seed=44):
    if not shutil.which("ffmpeg"):
        print("ffmpeg is not on PATH: diff-s44.mp4 skipped")
        return
    os.makedirs(OUT, exist_ok=True)
    raw = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24"]
    pw, ph = PANE
    graph = (
        "[0:v]split=2[a0][a1];[1:v]split=2[b0][b1];"
        f"[a1][b1]blend=all_mode=difference,lutyuv=y='clip(val*{GAIN},0,255)':u=128:v=128,"
        f"scale={pw}:{ph}:flags=area[d];"
        f"[a0]scale={pw}:{ph}:flags=area[a];[b0]scale={pw}:{ph}:flags=area[b];"
        "[a][b][d]hstack=inputs=3,format=yuv420p[o]"
    )
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", "4", "-filter_complex_threads", "4"]
    cmd += raw + ["-i", path(ON, seed)] + raw + ["-i", path("off", seed)]
    cmd += ["-filter_complex", graph, "-map", "[o]", "-c:v", "libx264", "-crf", "18", "-r", "24"]
    cmd += ["-threads", "4", f"{OUT}/diff-s{seed}.mp4"]
    sys.stdout.flush()
    os.execvp("ffmpeg", cmd)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("sheets", "all"):
        sheets()
    if what in ("mp4", "all"):
        mp4()
