#!/usr/bin/env python3
"""bgstab.py: background-stability score of a speed arm against dense on the same seeds
(FastH3 task 990, user msg 1532: "A speed gain that makes the background swim does not ship").

  bgstab.py DENSE_DIR ARM_DIR [--out rows.jsonl] [--viz DIR] [--arm-glob G] [--dense-glob G]
  bgstab.py --pairs FILE [--out rows.jsonl] [--viz DIR]     # lines: <label> <dense.mp4> <arm.mp4>
  bgstab.py --one clip.mp4                                   # a clip alone (its own mask)
  --yplane [--size WxH]   read the luma (Y) plane of raw I420 (.yuv/.i420/.raw, --size needed) or of a clip's
                          frames (a lossless wrap; ffmpeg extractplanes=y) instead of grey made from the BGR of a
                          decoded mp4. Default stays the BGR grey: rows without `reading` are that. Task 1531.

Clips pair by the seed in their name (`s<N>`; else by equal file name).

The measure, per clip (all clips scaled to 1344 px wide; frame pairs t, t+12, every 4th t; a pair of
clips whose dense clip leaves no background at 12 frames, a fast camera, is scored at t, t+4 instead:
the row's `stride` says which, and rows of different stride do not compare):
  1. dense optical flow t -> t+12 (OpenCV DIS, medium preset), kept at half size. Half a second
     apart because swim is slow: against 4 frames apart, a re-encode of the same clip moves the
     score by 1% instead of 8%, and an added 3 px wobble by 26% instead of 21% (swimtest.py);
  2. static-background mask, from the DENSE clip and used for the arm too: fit the camera motion
     (step 3) to all textured points, keep the pixels whose residual is under 1.5 px a frame in
     60% of the pairs, refit on those, keep the pixels under 1 px a frame in 70% of the pairs,
     grow the rest by 48 px and drop a 16 px border;
  3. camera motion of a pair: a RANSAC homography (3 px) fitted to the flow at the textured
     points of a 16 px grid inside the mask; a pair with under 30% inliers takes the camera of
     the pair before it (counted as no_fit);
  4. residual = flow - camera flow, averaged over a 32 px window, as px a frame (divided by the stride);
     per pair only textured pixels in the mask count (flat areas cannot swim, their flow is noise);
  5. swim_mean / swim_p95: mean and 95th percentile of the residual inside the mask, averaged
     over the pairs (px a frame at 1344x768); warp_err: mean |frame t - frame t+12 warped back
     by the camera motion| inside the mask (8-bit luma levels, half size).
  static_frac: the share of the frame inside the clip's OWN static-background mask (step 2 on that
     clip): how much of the picture follows one camera. A background that travels or morphs
     against the foreground leaves it small. Sulphur's fixture 4, start frame, 6 s, seed 42:
     Chili's clip 0.61, our Mystic 8-step clips 0.10 (dense) and 0.12 (Sol): there the background
     slides away behind the counter in both, and step 5 alone (same mask for both) cannot see it.
     Read both numbers: swim against dense on the dense mask, and static_frac of each clip.
  arm.own, ratio_own: the arm scored inside its OWN mask, over dense in dense's. Use it where the arm changes the
     picture's layout (low-res first steps on text jobs: another horizon, other trees), so dense's mask does not
     fit it; arm.mask_iou (overlap of the two masks, 0 to 1) says when that is.
  cam_px is the mean camera motion (px a frame): under about 0.3 the clip has a still camera.
  Limits: one homography fits one plane, so under camera motion with parallax the mask holds the
  largest rigid background plane only (the ground in a tracking shot, not a far tree line).
  Read a row as arm against dense on the same seed (ratio_mean), never across clips.
  With --viz: <label>.mask.jpg (dense mid frame, mask, crop box) and <label>.swim.jpg (mean
  residual per pixel, dense beside arm, black 0 to white 1 px a frame).
Run on blx04 only as `fasth3-cpu python bgstab.py ...` (4 threads, cores 16-23).
"""
import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

W = 1344
STRIDES, GRID = (12, 4), 16  # frames apart; the shorter one only when the longer finds no background (fast camera)
FG1, FRAC1, FG2, FRAC2, GROW, BORDER = 1.5, 0.6, 1.0, 0.7, 48, 16
RANSAC_PX, MIN_INL = 3.0, 0.3
SMOOTH = int(os.environ.get("BGSTAB_SMOOTH", "32"))  # px: the residual is averaged over this window before its length is taken
TEX = 5.0  # local luma std (levels, 15 px window at half size) over which a pixel counts as textured


YPLANE = None  # None: grey from the BGR of the decoded clip (the default, what earlier rows used); else (w, h) or (0, 0)


def y_frames(path):
    """Luma (Y) plane of each frame, untouched by chroma: raw I420 (needs --size) or any clip, through ffmpeg."""
    import subprocess

    w, h = YPLANE
    if path.endswith((".yuv", ".i420", ".raw")):
        if not w:
            raise SystemExit("--yplane on raw I420 needs --size WxH")
        n = w * h * 3 // 2
        with open(path, "rb") as f:
            while len(buf := f.read(n)) == n:
                yield np.frombuffer(buf, np.uint8, w * h).reshape(h, w).copy()
        return
    if not w:
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
        w, h = map(int, pr.stdout.strip().split(",")[:2])
    p = subprocess.Popen(["nice", "-n", "19", "ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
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


def read_gray(path):
    out = []
    for g in (y_frames(path) if YPLANE else bgr_frames(path)):
        if g.shape[1] != W:
            g = cv2.resize(g, (W, int(round(g.shape[0] * W / g.shape[1] / 2)) * 2), interpolation=cv2.INTER_AREA)
        out.append(g)
    if len(out) <= max(STRIDES):
        raise SystemExit(f"{path}: {len(out)} frames read")
    return out


def analyze(path, stride=STRIDES[0], fr=None):
    """Flow of every frame pair at half size (full-size px, float16), textured pixels, half-size frames."""
    fr = fr or read_gray(path)
    step = max(2, stride // 3)
    h, w = fr[0].shape
    half = (w // 2, h // 2)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    small = [cv2.resize(f, half, interpolation=cv2.INTER_AREA) for f in fr]
    flow, tex = [], []
    for t in range(0, len(fr) - stride, step):
        flow.append(cv2.resize(dis.calc(fr[t], fr[t + stride], None), half, interpolation=cv2.INTER_AREA).astype(np.float16))
        af = small[t].astype(np.float32)
        tex.append(np.sqrt(np.maximum(cv2.blur(af * af, (15, 15)) - cv2.blur(af, (15, 15)) ** 2, 0)) > TEX)
    return {"flow": np.stack(flow), "tex": np.stack(tex), "frames": len(fr), "mid": fr[len(fr) // 2], "frs": small,
            "full": fr, "stride": stride, "step": step}


def camera(an, sel=None, n=None, err=False):
    """Step 3 and 4 of the module text: per pair the residual (px a frame, half size) to the camera motion
    fitted on the textured grid points inside `sel` (anywhere when None)."""
    n = n or len(an["flow"])
    stride, step = an["stride"], an["step"]
    hh, ww = an["tex"].shape[1:]
    g = GRID // 2
    ys, xs = np.mgrid[g // 2:hh:g, g // 2:ww:g]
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
        if SMOOTH:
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
    return {"valid": True, "swim_mean": round(float(np.mean(mean)), 4), "swim_p95": round(float(np.mean(p95)), 4),
            "warp_err": round(float(np.mean(werr)), 3), "cam_px": round(c["cam"], 3),
            "mask_frac": round(float(mask.mean()), 3), "scored_frac": round(float(np.mean(frac)), 3),
            "pairs": len(mean), "frames": an["frames"], "no_fit": c["no_fit"], "stride": an["stride"],
            "series": [round(float(x), 3) for x in mean]}


def dense_side(path):
    """The dense clip's flow and mask: at 12 frames apart, at 4 when that leaves no background to score."""
    fr = None
    for stride in STRIDES:
        an = analyze(path, stride, fr)
        fr = an["full"]
        mask = bg_mask(an)
        if stats(an, mask)["valid"] and mask.mean() >= 0.03:
            break
    return an, mask


def crop_box(an, mask, cw=448, ch=256):
    """The cw x ch window (full-size px) holding the most textured static background."""
    cover = (mask & (an["tex"].mean(0) > 0.5)).astype(np.float32)
    s = cv2.blur(cover, (cw // 2, ch // 2))
    hh, ww = cover.shape
    s[: ch // 4], s[hh - ch // 4:], s[:, : cw // 4], s[:, ww - cw // 4:] = -1, -1, -1, -1
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return int(x * 2 - cw // 2) // 2 * 2, int(y * 2 - ch // 2) // 2 * 2, cw, ch


def viz(tag, clips, mask, box, out_dir):
    """clips: [(name, an)] after stats(): the swim maps side by side, and the mask and crop box over the dense mid frame."""
    os.makedirs(out_dir, exist_ok=True)
    x, y, cw, ch = box
    maps = []
    for name, an in clips:
        m = cv2.applyColorMap(np.clip(an["map"] * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        m[~mask] = m[~mask] // 4
        cv2.putText(m, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        maps.append(m)
    cv2.imwrite(os.path.join(out_dir, tag + ".swim.jpg"), np.hstack(maps))
    mid = cv2.cvtColor(clips[0][1]["mid"], cv2.COLOR_GRAY2BGR)
    mfull = cv2.resize(mask.astype(np.uint8), (mid.shape[1], mid.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    mid[~mfull] = (mid[~mfull] * 0.35).astype(np.uint8)
    cv2.rectangle(mid, (x, y), (x + cw, y + ch), (0, 255, 255), 3)
    cv2.imwrite(os.path.join(out_dir, tag + ".mask.jpg"), cv2.resize(mid, (672, mid.shape[0] // 2)))


def seed_of(path):
    m = re.findall(r"(?<![a-z0-9])s(\d+)(?![0-9])", os.path.basename(path))
    return m[-1] if m else os.path.basename(path)


def pairs_from_dirs(dense_dir, arm_dir, dense_glob, arm_glob):
    d = {seed_of(f): f for f in sorted(glob.glob(os.path.join(dense_dir, dense_glob)))}
    a = {seed_of(f): f for f in sorted(glob.glob(os.path.join(arm_dir, arm_glob)))}
    both = [s for s in d if s in a and d[s] != a[s]]
    if not both:
        raise SystemExit(f"no seed in both {dense_dir}/{dense_glob} ({sorted(d)}) and {arm_dir}/{arm_glob} ({sorted(a)})")
    return [(f"s{s}", d[s], a[s]) for s in both]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dense_dir", nargs="?")
    ap.add_argument("arm_dir", nargs="?")
    ap.add_argument("--dense-glob", default="*.mp4")
    ap.add_argument("--arm-glob", default="*.mp4")
    ap.add_argument("--pairs")
    ap.add_argument("--one")
    ap.add_argument("--out")
    ap.add_argument("--viz")
    ap.add_argument("--cell", default="")
    ap.add_argument("--yplane", action="store_true", help="read the luma (Y) plane of raw I420 (.yuv/.i420/.raw, with --size) or of a clip's frames (lossless wrap), not grey from BGR; rows then carry reading=yplane")
    ap.add_argument("--size", help="WxH of raw I420 input")
    a = ap.parse_args()
    global YPLANE
    if a.yplane:
        YPLANE = tuple(map(int, a.size.lower().split("x"))) if a.size else (0, 0)
    cv2.setNumThreads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    if a.one:
        an, mask = dense_side(a.one)
        row = stats(an, mask)
        row["static_frac"] = row["mask_frac"]
        if row["valid"]:
            row["crop"] = crop_box(an, mask)
            if a.viz:
                viz(a.cell or os.path.basename(a.one)[:-4], [("clip", an)], mask, row["crop"], a.viz)
        line = json.dumps({"label": a.cell or os.path.basename(a.one)[:-4], "clip": a.one, **({"reading": "yplane"} if YPLANE else {}), **row})
        print(line)
        if a.out:
            with open(a.out, "a") as f:
                f.write(line + "\n")
        return
    if a.pairs:
        todo = [ln.split() for ln in open(a.pairs) if ln.strip() and not ln.startswith("#")]
    elif a.dense_dir and a.arm_dir:
        todo = pairs_from_dirs(a.dense_dir, a.arm_dir, a.dense_glob, a.arm_glob)
    else:
        ap.error("give DENSE_DIR ARM_DIR, --pairs FILE or --one CLIP")
    done = set()
    if a.out and os.path.exists(a.out):
        done = {json.loads(ln)["label"] for ln in open(a.out) if ln.strip()}
    cache = {}
    for label, dense, arm in todo:
        if label in done:
            continue
        if cache.get("path") != dense:
            an, mask = dense_side(dense)
            cache = {"path": dense, "an": an, "mask": mask}
        dn, mask = cache["an"], cache["mask"]
        ar = analyze(arm, dn["stride"])
        if ar["tex"].shape[1:] != dn["tex"].shape[1:]:
            row = {"valid": False, "why": "frame sizes differ"}
        else:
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
                box = crop_box(dn, mask)
                row["crop"] = box
                if a.viz:
                    viz(label, [("dense", dn), ("arm", ar)], mask, box, a.viz)
        row = {"label": label, "cell": a.cell, **({"reading": "yplane"} if YPLANE else {}), "dense_clip": dense, "arm_clip": arm, **row}
        line = json.dumps(row)
        print(line, flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())


if __name__ == "__main__":
    main()
