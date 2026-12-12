# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Background stability of a clip, alone or against a dense clip on the same seed (OpenCV; no device, no model).

Ported from FastH3's bgstab.py, numbers unchanged. Library: dense_side(), analyze(), bg_mask(), stats(),
camera(). Command line, one JSON line per clip or pair:

    python -m models.tt_dit.tests.models.ltx.tools.h3_bg_stability --one clip.mp4 [--yplane]
    python -m models.tt_dit.tests.models.ltx.tools.h3_bg_stability --pair dense.mp4 arm.mp4 [--yplane]

The measure, per clip (all clips scaled to 1344 px wide; frame pairs t, t+12, every 4th t; a clip whose dense side
leaves no background at 12 frames, a fast camera, is scored at t, t+4: the row's `stride` says which, and rows of
different stride do not compare):
  1. dense optical flow t -> t+12 (OpenCV DIS, medium preset), kept at half size;
  2. static-background mask, from the dense clip and used for the arm too: fit the camera motion (step 3) to all
     textured points, keep the pixels whose residual is under 1.5 px a frame in 60% of the pairs, refit on those,
     keep the pixels under 1 px a frame in 70% of the pairs, grow the rest by 48 px and drop a 16 px border;
  3. camera motion of a pair: a RANSAC homography (3 px) on the textured points of a 16 px grid inside the mask; a
     pair with under 30% inliers takes the camera of the pair before it (counted as no_fit);
  4. residual = flow - camera flow, averaged over a 32 px window, in px a frame; only textured pixels in the mask count;
  5. swim_mean / swim_p95: mean and 95th percentile of the residual inside the mask, averaged over the pairs;
     warp_err: mean |frame t - frame t+12 warped back by the camera motion| inside the mask (8-bit luma, half size).
  static_frac: the share of the frame inside the clip's OWN mask (how much of the picture follows one camera).
  arm.own, ratio_own: the arm scored in its own mask over dense in dense's; arm.mask_iou: overlap of the two masks.
  cam_px: mean camera motion (px a frame; under about 0.3 the camera is still).
  One homography fits one plane: under parallax the mask holds the largest rigid background plane only.
  Read a row as arm against dense on the same seed (ratio_mean), never across clips.
--yplane reads the luma plane of the clip's frames (ffmpeg extractplanes=y) instead of grey made from the decoded BGR;
rows then carry reading=yplane. Heavy: run on a CPU host, not beside a serving worker.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import cv2
import numpy as np

W = 1344
STRIDES, GRID = (12, 4), 16  # frames apart; the shorter one only when the longer finds no background (fast camera)
FG1, FRAC1, FG2, FRAC2, GROW, BORDER = 1.5, 0.6, 1.0, 0.7, 48, 16
RANSAC_PX, MIN_INL = 3.0, 0.3
SMOOTH = 32  # px: the residual is averaged over this window before its length is taken
TEX = 5.0  # local luma std (levels, 15 px window at half size) over which a pixel counts as textured


def y_frames(path):
    """Luma (Y) plane of each frame, untouched by chroma, through ffmpeg."""
    pr = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    w, h = map(int, pr.stdout.strip().split(",")[:2])
    p = subprocess.Popen(
        [
            "nice",
            "-n",
            "19",
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            path,
            "-vf",
            "extractplanes=y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    while len(buf := p.stdout.read(w * h)) == w * h:
        yield np.frombuffer(buf, np.uint8).reshape(h, w).copy()
    p.stdout.close()
    p.wait()


def bgr_frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    cap.release()


def read_gray(path, yplane=False):
    out = []
    for g in y_frames(path) if yplane else bgr_frames(path):
        if g.shape[1] != W:
            g = cv2.resize(g, (W, int(round(g.shape[0] * W / g.shape[1] / 2)) * 2), interpolation=cv2.INTER_AREA)
        out.append(g)
    if len(out) <= max(STRIDES):
        raise SystemExit(f"{path}: {len(out)} frames read")
    return out


def analyze(path, stride=STRIDES[0], fr=None, yplane=False):
    """Flow of every frame pair at half size (full-size px, float16), textured pixels, half-size frames."""
    fr = fr or read_gray(path, yplane)
    step = max(2, stride // 3)
    h, w = fr[0].shape
    half = (w // 2, h // 2)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    small = [cv2.resize(f, half, interpolation=cv2.INTER_AREA) for f in fr]
    flow, tex = [], []
    for t in range(0, len(fr) - stride, step):
        flow.append(
            cv2.resize(dis.calc(fr[t], fr[t + stride], None), half, interpolation=cv2.INTER_AREA).astype(np.float16)
        )
        af = small[t].astype(np.float32)
        tex.append(np.sqrt(np.maximum(cv2.blur(af * af, (15, 15)) - cv2.blur(af, (15, 15)) ** 2, 0)) > TEX)
    return {
        "flow": np.stack(flow),
        "tex": np.stack(tex),
        "frames": len(fr),
        "mid": fr[len(fr) // 2],
        "frs": small,
        "full": fr,
        "stride": stride,
        "step": step,
    }


def camera(an, sel=None, n=None, err=False):
    """Step 3 and 4 of the module text: per pair the residual (px a frame, half size) to the camera motion
    fitted on the textured grid points inside `sel` (anywhere when None)."""
    n = n or len(an["flow"])
    stride, step = an["stride"], an["step"]
    hh, ww = an["tex"].shape[1:]
    g = GRID // 2
    ys, xs = np.mgrid[g // 2 : hh : g, g // 2 : ww : g]
    gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32) * 2, np.arange(hh, dtype=np.float32) * 2)
    last, nofit, res, cam, werr = np.eye(3), 0, [], [], []
    for i in range(n):
        f = an["flow"][i].astype(np.float32)
        ok = an["tex"][i][ys, xs]
        if sel is not None:
            ok &= sel[ys, xs]
        p = np.stack([xs[ok] * 2, ys[ok] * 2], 1).astype(np.float32)
        H = None
        if len(p) >= 30:
            H, inl = cv2.findHomography(p, p + f[ys[ok], xs[ok]], cv2.RANSAC, RANSAC_PX)
            if H is not None and inl.sum() < MIN_INL * len(p):
                H = None
        if H is None:
            H, nofit = last, nofit + 1
        last = H
        d = H[2, 0] * gx + H[2, 1] * gy + H[2, 2]
        mx = (H[0, 0] * gx + H[0, 1] * gy + H[0, 2]) / d
        my = (H[1, 0] * gx + H[1, 1] * gy + H[1, 2]) / d
        rx, ry = f[..., 0] - (mx - gx), f[..., 1] - (my - gy)
        rx, ry = cv2.blur(rx, (SMOOTH // 2 | 1, SMOOTH // 2 | 1)), cv2.blur(ry, (SMOOTH // 2 | 1, SMOOTH // 2 | 1))
        res.append((np.hypot(rx, ry) / stride).astype(np.float16))
        cam.append(float(np.hypot(mx - gx, my - gy).mean()) / stride)
        if err:
            a, b = an["frs"][i * step], an["frs"][i * step + stride]
            werr.append(cv2.absdiff(a, cv2.remap(b, mx / 2, my / 2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)))
    return {"res": np.stack(res), "err": werr, "cam": float(np.mean(cam)), "no_fit": nofit}


def bg_mask(an):
    """Static-background mask (half size) of a clip: see the module text, step 2."""
    m1 = (camera(an)["res"] < FG1).mean(0) >= FRAC1
    m2 = (camera(an, m1)["res"] < FG2).mean(0) >= FRAC2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GROW + 1, GROW + 1))  # GROW px each way at full size
    m = cv2.dilate((~m2).astype(np.uint8), k) == 0
    b = BORDER // 2
    m[:b], m[-b:], m[:, :b], m[:, -b:] = False, False, False, False
    return m


def stats(an, mask, n=None):
    c = camera(an, mask, n, err=True)
    mean, p95, werr, frac = [], [], [], []
    for r, e, tx in zip(c["res"], c["err"], an["tex"]):
        m = mask & tx
        frac.append(m.mean())
        if m.sum() < 500:
            continue
        v = r[m].astype(np.float32)
        mean.append(v.mean())
        p95.append(np.percentile(v, 95))
        werr.append(e[m].mean())
    an["map"] = c["res"].astype(np.float32).mean(0)
    if len(mean) < 0.5 * len(c["res"]):
        return {"valid": False, "why": "no textured static background", "mask_frac": round(float(mask.mean()), 3)}
    return {
        "valid": True,
        "swim_mean": round(float(np.mean(mean)), 4),
        "swim_p95": round(float(np.mean(p95)), 4),
        "warp_err": round(float(np.mean(werr)), 3),
        "cam_px": round(c["cam"], 3),
        "mask_frac": round(float(mask.mean()), 3),
        "scored_frac": round(float(np.mean(frac)), 3),
        "pairs": len(mean),
        "frames": an["frames"],
        "no_fit": c["no_fit"],
        "stride": an["stride"],
        "series": [round(float(x), 3) for x in mean],
    }


def dense_side(path, yplane=False):
    """The dense clip's flow and mask: at 12 frames apart, at 4 when that leaves no background to score."""
    fr = None
    for stride in STRIDES:
        an = analyze(path, stride, fr, yplane)
        fr = an["full"]
        mask = bg_mask(an)
        if stats(an, mask)["valid"] and mask.mean() >= 0.03:
            break
    return an, mask


def pair(dense, arm, yplane=False):
    """Arm against dense on the same seed: the arm is scored in the dense clip's mask and in its own."""
    dn, mask = dense_side(dense, yplane)
    ar = analyze(arm, dn["stride"], yplane=yplane)
    if ar["tex"].shape[1:] != dn["tex"].shape[1:]:
        return {"valid": False, "why": "frame sizes differ"}
    n = min(len(dn["flow"]), len(ar["flow"]))  # same frames for both
    own_mask = bg_mask(ar)
    own = stats(ar, own_mask, n)  # the arm in its own mask: for arms that change the picture's layout
    sd, sa = stats(dn, mask, n), stats(ar, mask, n)
    sd["static_frac"], sa["static_frac"] = round(float(mask.mean()), 3), round(float(own_mask.mean()), 3)
    sa["own"] = {k: own[k] for k in ("swim_mean", "swim_p95", "cam_px") if k in own}
    sa["mask_iou"] = round(float((mask & own_mask).sum() / max((mask | own_mask).sum(), 1)), 3)
    row = {"valid": sd["valid"] and sa["valid"], "dense": sd, "arm": sa}
    if row["valid"]:
        row["ratio_mean"] = round(sa["swim_mean"] / max(sd["swim_mean"], 1e-6), 3)
        if own["valid"]:
            row["ratio_own"] = round(own["swim_mean"] / max(sd["swim_mean"], 1e-6), 3)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--one", help="CLIP: its own background stability")
    ap.add_argument("--pair", nargs=2, metavar=("DENSE", "ARM"), help="the arm against the dense clip of the same seed")
    ap.add_argument(
        "--yplane",
        action="store_true",
        help="read the luma (Y) plane of the clip's frames (lossless wrap), not grey from BGR; rows then carry reading=yplane",
    )
    a = ap.parse_args()
    if not (a.one or a.pair):
        ap.error("give --one CLIP or --pair DENSE ARM")
    cv2.setNumThreads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    reading = {"reading": "yplane"} if a.yplane else {}
    if a.one:
        an, mask = dense_side(a.one, a.yplane)
        row = stats(an, mask)
        row["static_frac"] = row["mask_frac"]
        print(json.dumps({"clip": a.one, **reading, **row}))
    else:
        print(json.dumps({"dense_clip": a.pair[0], "arm_clip": a.pair[1], **reading, **pair(*a.pair, a.yplane)}))


if __name__ == "__main__":
    main()
