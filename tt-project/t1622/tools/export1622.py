#!/usr/bin/env python3
"""[t1622 copy of tt-project/t1345/measure1345.py: env CANVAS=WxH is the size of the lossless frames; only `export ... --arms raw` is used by task 1622; with nothing set it computes what the original does]
measure1345.py: serving's first-frames post-processing on our own lossless frames, CPU only (task 1345).

  export YUV PICTURE OUTDIR [--arms raw,as8,as16] [--sharp] [--no-tone]
      One mp4 per arm from lossless yuv420p frames (1344x768, 24 fps), with serving's encoder settings
      (ltx-server 371c38d2 h3.py X264_ARGS: libx264 veryfast crf 17, no B-frames, mbtree off).
      raw: the frames as they are. asN: as served with an N-frame fade: tone lift (ToneHold), frame 0 replaced by
      the picture, "picture - lifted frame 0" added to frames 1..N-1 with the cosine fade (as8 is what serving runs).
      --sharp: also each arm with unsharp=5:5:0.5:5:5:0 (serving then takes the sharpen out of the pinned picture).
  rows PICTURE CLIP...      the chat's perframe.py with the frame list from FRAMES (env BOX, MARGIN as there;
                            PASS=1 reads the clip without repeating frames)
  flick RAWCLIP CLIP...     still-pixel flicker over frames 0-24 (mask from RAWCLIP), whole frame and two windows
  crops PICTURE OUT.jpg LABEL=CLIP...   the fur window at 2x at frames 2, 4, 6, 8, 10, one row per clip
  stale YUV                 how far the fur window has moved from frame 0 (correlation of fine detail), frames 1-16

The tone lift and the pin are ported from ltx-server 371c38d226007386503b3a1a70a376c57f447631, ltx_server/h3.py
(ToneHold, StartFix's order, pin_first_frame, _unsharp_undo, _yuv420p_frame) and ref_fl_colour.py (the matrix)."""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

W, H = [int(v) for v in os.environ.get("CANVAS", "1344x768").split("x")]  # t1622
FPS = 24
X264 = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24").split()
SHARPEN_AMOUNT = 0.5
SHARPEN = f"unsharp=5:5:{SHARPEN_AMOUNT}:5:5:0"
BOX = (100, 330, 320, 240)      # the fur window of the blur rule (x, y, w, h)
WINDOWS = {"text": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)}     # first.py's two still windows
FRAMES = [int(f) for f in os.environ.get("FRAMES", "0,1,2,3,4,5,6,7,8,9,10,11,12,16,24,120").split(",")]

# ---- serving's code, ported ----
_M = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
_O = np.array([16.0, 128.0, 128.0])
TONE_HOLD_FRAMES, TONE_HOLD_CAP = 16, 12.0


def yuv420p_frame(rgb):
    """(H, W, 3) uint8 RGB -> one yuv420p planar frame (H*3//2, W) uint8: BT.601 limited range, chroma the 2x2 mean."""
    yuv = np.asarray(rgb, dtype=np.float64) @ _M.T + _O
    y, cb, cr = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    h, w = y.shape

    def sub(c):
        return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    planes = [np.clip(np.rint(c), 0, 255).astype(np.uint8).ravel() for c in (y, sub(cb), sub(cr))]
    return np.concatenate(planes).reshape(h * 3 // 2, w)


class ToneHold:
    """Serving's ToneHold: every frame's luma lifted by frame 0's mean offset from the picture plus the drift of the
    calm pixels over the next 16 frames, at most 12 levels. Edits the run in place."""

    def __init__(self, rgb):
        self._rgb, self._n, self._prev, self._off, self._drift, self.lifts = rgb, 0, None, 0.0, 0.0, []

    def __call__(self, run):
        h = run.shape[1] * 2 // 3
        for i in range(run.shape[0]):
            y = run[i, :h]
            if self._n <= TONE_HOLD_FRAMES:
                small = y[::4, ::4].astype(np.int16)
                if self._n == 0:
                    pic = yuv420p_frame(self._rgb)[:h]
                    self._off = float(pic[::4, ::4].mean()) - float(small.mean())
                else:
                    step = small - self._prev
                    calm = np.abs(step) <= 8
                    if calm.any():
                        self._drift += float(step[calm].mean())
                self._prev = small
            lift = int(round(max(-TONE_HOLD_CAP, min(TONE_HOLD_CAP, self._off - self._drift))))
            if lift > 0:
                np.minimum(y, 255 - lift, out=y)
                y += np.uint8(lift)
            elif lift < 0:
                np.maximum(y, -lift, out=y)
                y -= np.uint8(-lift)
            if self._n <= TONE_HOLD_FRAMES:
                self.lifts.append(lift)
            self._n += 1
        return run


def unsharp_undo(y, amount):
    f = y.astype(np.float32)
    k = (1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16)
    pad = np.pad(f, 2, mode="edge")
    rows = sum(k[i] * pad[:, i:i + f.shape[1]] for i in range(5))
    blur = sum(k[i] * rows[i:i + f.shape[0]] for i in range(5))
    return np.clip(np.rint(f - amount / (1 + amount) * (f - blur)), 0, 255).astype(np.uint8)


def pin_first_frame(v, rgb, fade=8, undo_sharpen=0.0):
    """Serving's pin_first_frame on yuv420p planar frames (T, H*3//2, W) uint8, with PIN_HANDOFF_FRAMES = fade."""
    frame = yuv420p_frame(rgb)
    if undo_sharpen:
        rows = frame.shape[0] * 2 // 3
        frame[:rows] = unsharp_undo(frame[:rows], undo_sharpen)
    res = frame.astype(np.float32) - v[0].astype(np.float32)
    v[0] = frame
    for i in range(1, min(fade, v.shape[0])):
        x = v[i].astype(np.float32) + 0.5 * (1.0 + math.cos(math.pi * i / fade)) * res
        v[i] = np.clip(np.rint(x), 0, 255)
    return v
# ---- end of the port ----


def encode(v, out, vf=None):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *(["-vf", vf] if vf else []), *X264, "-an", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(v.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit(f"ffmpeg failed on {out}")


def cmd_export(a):
    yuv, pic, outdir = a[:3]
    arms, sharp, tone = "raw,as8,as16", "--sharp" in a, "--no-tone" not in a
    if "--arms" in a:
        arms = a[a.index("--arms") + 1]
    name = os.path.basename(yuv)[:-4]
    src = np.fromfile(yuv, np.uint8).reshape(-1, H * 3 // 2, W)
    rgb = np.asarray(Image.open(pic).convert("RGB"), dtype=np.uint8)
    if rgb.shape[:2] != (H, W):
        raise SystemExit(f"picture {rgb.shape[1]}x{rgb.shape[0]} is not {W}x{H}")
    os.makedirs(outdir, exist_ok=True)
    for arm in arms.split(","):
        for vf in ([None, SHARPEN] if sharp else [None]):
            v, rec = src.copy(), {"clip": name, "arm": arm, "sharpen": bool(vf), "frames": int(src.shape[0]),
                                  "encoder": " ".join(X264), "bframes": 0}
            if arm != "raw":
                fade = int(arm[2:])
                if tone:
                    hold = ToneHold(rgb)
                    hold(v)
                    rec.update(tone_off=round(hold._off, 2), tone_drift=round(hold._drift, 2), tone_lifts=hold.lifts)
                pin_first_frame(v, rgb, fade, SHARPEN_AMOUNT if vf else 0.0)
                rec.update(fade=fade, tone=tone)
            out = os.path.join(outdir, f"{name}-{arm}{'-sharp' if vf else ''}.mp4")
            encode(v, out, vf)
            rec["out"] = out
            print(json.dumps(rec), flush=True)


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def read_y(c, passthrough=False):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,color_range", "-of", "json", c],
                                  capture_output=True, text=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", c, "-vf", "extractplanes=y",
                          *(["-vsync", "passthrough"] if passthrough else []),
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w).astype(np.float32), w, h, full


def cmd_rows(a):
    """perframe.py's figures (same picture fit, same windows, same still mask) at FRAMES."""
    pic, clips = a[0], a[1:]
    M = int(os.environ.get("MARGIN", "16"))
    for c in clips:
        Y, w, h, full = read_y(c, os.environ.get("PASS") == "1")
        n = Y.shape[0]
        rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
        yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        if not full:
            yp = 16 + yp * 219 / 255
        if M:
            Y = Y[:, M:-M, M:-M]; yp = yp[M:-M, M:-M]
        if os.environ.get("BOX"):
            bx, by, bw, bh = [int(v) for v in os.environ["BOX"].split(",")]
            bx, bw = bx * w // 1344, bw * w // 1344; by, bh = by * h // 768, bh * h // 768
            Y = Y[:, by - M:by - M + bh, bx - M:bx - M + bw]; yp = yp[by - M:by - M + bh, bx - M:bx - M + bw]
        still = np.abs(blur(Y[24]) - blur(Y[8])) < 3
        lp = lap(yp)
        fl = float(np.mean([np.abs(Y[i + 1] - Y[i])[still].mean() for i in range(24, n - 1, 4)]))
        print(c.split("/")[-1], "frames", n, "still %.0f%%" % (100 * still.mean()), "flicker %.2f" % fl)
        print("  frame :", " ".join("%5d" % f for f in FRAMES if f < n))
        print("  detail:", " ".join("%5.2f" % (lap(Y[f]) / lp) for f in FRAMES if f < n))
        print("  luma  :", " ".join("%+5.1f" % float((Y[f] - yp)[still].mean()) for f in FRAMES if f < n))


def cmd_flick(a):
    """Still-pixel flicker over frames 0-24: mean |Y[n+1] - Y[n]|, n = 0..23, on the raw clip's still pixels
    (perframe.py's mask, whole frame at MARGIN=16), and in first.py's two windows on their still pixels."""
    M = 16
    Yr = read_y(a[0])[0][:25, M:-M, M:-M]
    still = np.abs(blur(Yr[24]) - blur(Yr[8])) < 3
    for c in a:
        Y = read_y(c)[0][:25, M:-M, M:-M]
        d = np.abs(Y[1:] - Y[:-1])
        row = {"clip": c.split("/")[-1], "still_share": round(float(still.mean()), 3),
               "flicker_0_24": round(float(np.mean([d[n][still].mean() for n in range(24)])), 4),
               "flicker_0_8": round(float(np.mean([d[n][still].mean() for n in range(8)])), 4),
               "flicker_8_16": round(float(np.mean([d[n][still].mean() for n in range(8, 16)])), 4),
               "flicker_16_24": round(float(np.mean([d[n][still].mean() for n in range(16, 24)])), 4)}
        for k, (x, y, w, h) in WINDOWS.items():
            m = still[y - M:y - M + h, max(0, x - M):x - M + w]
            dw = d[:, y - M:y - M + h, max(0, x - M):x - M + w]
            row[k + "_0_24"] = round(float(np.mean([dw[n][m].mean() for n in range(24)])), 4) if m.any() else None
        print(json.dumps(row), flush=True)


def grab(c, frames):
    sel = "+".join(f"eq(n\\,{f})" for f in frames)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", c, "-vf", f"select={sel}", "-vsync",
                          "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def cmd_crops(a):
    pic, out, clips = a[0], a[1], [c.split("=", 1) for c in a[2:]]
    frames = [int(f) for f in os.environ.get("CROP_FRAMES", "2,4,6,8,10").split(",")]
    x, y, w, h = [int(v) for v in os.environ["BOX"].split(",")] if os.environ.get("BOX") else BOX
    z = int(os.environ.get("ZOOM", "2"))
    p = np.asarray(Image.open(pic).convert("RGB"))[y:y + h, x:x + w]
    sheet = Image.new("RGB", ((len(frames) + 1) * w * z, len(clips) * h * z))
    d = ImageDraw.Draw(sheet)
    for r, (label, c) in enumerate(clips):
        g = grab(c, frames)
        tiles = [("picture", p)] + [(f"{label} f{f}", g[i][y:y + h, x:x + w]) for i, f in enumerate(frames)]
        for k, (t, im) in enumerate(tiles):
            sheet.paste(Image.fromarray(im).resize((w * z, h * z), Image.NEAREST), (k * w * z, r * h * z))
            d.rectangle((k * w * z, r * h * z, k * w * z + 8 * len(t) + 6, r * h * z + 14), fill=(0, 0, 0))
            d.text((k * w * z + 3, r * h * z + 2), t, fill=(255, 255, 0))
    sheet.save(out, quality=95)
    print(out, sheet.size)


def cmd_stale(a):
    """How far the fur window has moved from frame 0 in the lossless frames: the correlation of the fine detail
    (frame minus its 5x5 mean) of frame n with frame 0's, and the mean |frame n - frame 0|. A fade adds frame 0's
    missing detail at frame 0's place: where the correlation has dropped, that detail lands on moved fur."""
    for yuv in a:
        src = np.fromfile(yuv, np.uint8, count=17 * H * 3 // 2 * W).reshape(-1, H * 3 // 2, W)
        x, y, w, h = BOX
        f = src[:, y:y + h, x:x + w].astype(np.float32)
        hp = np.stack([g - blur(g) for g in f])

        def ncc(u, v):
            u, v = u - u.mean(), v - v.mean()
            return float((u * v).sum() / math.sqrt(float((u * u).sum()) * float((v * v).sum())))
        print(os.path.basename(yuv))
        print("  frame   :", " ".join("%5d" % n for n in range(1, 17)))
        print("  corr f0 :", " ".join("%5.2f" % ncc(hp[n], hp[0]) for n in range(1, 17)))
        print("  |d| f0  :", " ".join("%5.1f" % float(np.abs(f[n] - f[0]).mean()) for n in range(1, 17)))


if __name__ == "__main__":
    {"export": cmd_export, "rows": cmd_rows, "flick": cmd_flick, "crops": cmd_crops,
     "stale": cmd_stale}[sys.argv[1]](sys.argv[2:])
