#!/usr/bin/env python3
"""Task 2056: the clip read of one same-noise pair (PASSLINE.md lines 4, 5, 7, 8's motion row, 9, 10's worst frame,
and the first pass). From task 2054's pic2054.py / flk2054.py, with both clips read from the mp4 (lib2056.yuv).

    fasth3-cpu python pic2056.py <model> <seed>            -> <read>/pic-s<seed>.json, <priv>/worst-s<seed>.png
    fasth3-cpu python pic2056.py <model> <seed> side       -> <priv>/side-s<seed>.mp4, <read>/side-s<seed>.json

Per arm (h3tools/h3_clip_measures.py's own lap, band_vars, still_mask, picture_luma, unchanged):
  luma     frame mean at frames 0 / 8 / 24 / 120 / last (line 7)
  detail   Laplacian variance and the finest (hair) band, 16 px border left out, at frames 0 / 8 / 24 / 120, each as
           a share of the start picture's (its luma cover-cropped to the clip, in the clip's range) (line 4)
  flicker  still-pixel: mean |frame n+1 - frame n|, every 4th n from 24, on the clip's OWN still mask
           (|frame 24 - frame 8| < 3 in a 5x5 mean, 16 px border left out): h3 still_flicker's numbers.
           still-quarter: mean |frame - previous| from frame 24 on a 672x384 copy (2x2 mean of Y) in 32x32 blocks
           (measure1923.flick's form on Y); COMMON mask = the quarter of the blocks with the least mean of the two
           arms' block values, the same blocks for both arms (line 5). Each arm's own stillest quarter is a row.
  motion   mean |frame - previous frame| over the whole clip (line 8's motion row)
  sound    from audio-<arm>-s<seed>.npy (the exported track, 32 kHz; the mp4's track when the file is missing):
           gated LUFS (BS.1770), peak, clipped samples (|x| >= 0.999, every channel) (line 9)
Pair: luma PSNR of ov32 against srv per frame (mean, min, worst frame), PCC (every 8th frame), audio cosine.
Sheet: the worst frame (lowest frame PSNR), srv left | ov32 right at the clip's own size, labelled."""
import subprocess
import sys

import numpy as np

import lib2056 as L

RATE = 32000


def kw(x, fs=RATE):
    """K-weighting (BS.1770), loud1966.py's coefficients."""
    from scipy import signal

    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = 10 ** (G / 20)
    w = np.tan(np.pi * f0 / fs)
    vb = K**0.499666774155
    a0 = 1 + w / Q + w * w
    sh = (
        np.array([(K + vb * w / Q + w * w) / a0, 2 * (w * w - K) / a0, (K - vb * w / Q + w * w) / a0]),
        np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]),
    )
    f0, Q = 38.13547087602444, 0.5003270373238773
    w = np.tan(np.pi * f0 / fs)
    a0 = 1 + w / Q + w * w
    hp = (np.array([1, -2, 1.0]), np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    return signal.lfilter(hp[0], hp[1], signal.lfilter(sh[0], sh[1], x))


def track(model, arm, seed):
    """channels x samples (float64) and where it came from."""
    p = L.out_dir(model) / ("audio-%s-s%s.npy" % (arm, seed))
    if p.exists():
        x = np.load(str(p), allow_pickle=False).astype(np.float64)
        x = x.reshape(-1, x.shape[-1]) if x.ndim != 2 else (x if x.shape[0] < x.shape[1] else x.T)
        return x, str(p)
    q = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(L.clip(model, arm, seed)), "-map", "0:a:0", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"],
        capture_output=True,
    )
    if q.returncode or not q.stdout:
        return None, None
    return np.frombuffer(q.stdout, np.float32).reshape(-1, 2).T.astype(np.float64), "mp4 track"


def sound(ch):
    x = ch.mean(0)
    y = kw(x)
    n, hop = int(0.4 * RATE), int(0.1 * RATE)
    z = np.array([np.mean(y[i : i + n] ** 2) for i in range(0, y.size - n + 1, hop)])
    lk = -0.691 + 10 * np.log10(z + 1e-12)
    g = z[lk > -70]
    lufs = None
    if g.size:
        sp = lk > max(-70, -0.691 + 10 * np.log10(g.mean()) - 10)
        lufs = round(float(-0.691 + 10 * np.log10(z[sp].mean())), 3)
    return {
        "lufs": lufs,
        "peak": round(float(np.abs(ch).max()), 4),
        "clipped": int((np.abs(ch) >= 0.999).sum()),
        "samples": int(ch.size),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)), 2),
        "dur_s": round(x.size / RATE, 2),
    }


def blocks(y):
    """Mean |frame - previous| from frame 24 on the 2x2-mean copy, per 32x32 block (measure1923.flick's map)."""
    acc, prev, k = np.zeros((L.H // 2, L.W // 2), np.float64), None, 0
    for i in range(24, len(y)):
        f = y[i].astype(np.float32).reshape(L.H // 2, 2, L.W // 2, 2).mean((1, 3))
        if prev is not None:
            acc += np.abs(f - prev)
            k += 1
        prev = f
    return (acc / max(k, 1)).reshape(L.H // 64, 32, L.W // 64, 32).mean((1, 3))


def arm_read(m, y, pic):
    n = len(y)
    f32 = lambda i: y[i].astype(np.float32)
    at = [(str(f), f) for f in L.AT if f < n]
    out = {"frames": n}
    out["luma_mean"] = {k: L.r(y[i].mean(dtype=np.float64), 3) for k, i in at + [("last", n - 1)]}
    pt = pic[16:-16, 16:-16]
    plap, phair = m.lap(pic, 16), m.band_vars(pt)[0]
    out["lap"] = {k: L.r(m.lap(f32(i), 16), 2) for k, i in at}
    out["lap_share"] = {k: L.r(m.lap(f32(i), 16) / plap, 5) for k, i in at}
    hair = {k: m.band_vars(f32(i)[16:-16, 16:-16])[0] for k, i in at}
    out["hair"] = {k: L.r(v, 3) for k, v in hair.items()}
    out["hair_share"] = {k: L.r(v / phair, 5) for k, v in hair.items()}
    if n > 25:
        mask = m.still_mask({8: f32(8)[16:-16, 16:-16], 24: f32(24)[16:-16, 16:-16]})
        out["still_share"] = L.r(mask.mean())
        out["flicker_own"] = L.r(
            np.mean([np.abs(f32(i + 1) - f32(i))[16:-16, 16:-16][mask].mean() for i in range(24, n - 1, 4)]), 5
        )
    mo = [np.abs(y[i].astype(np.int16) - y[i - 1].astype(np.int16)).mean(dtype=np.float64) for i in range(1, n)]
    out["motion"] = L.r(np.mean(mo), 5)
    return out


def measure(model, seed):
    import h3_clip_measures as m
    from PIL import Image, ImageDraw, ImageFont

    res = {"model": model, "seed": seed, "note": L.NOTE, "clips": {}}
    pic_path = L.start_picture(model)
    ys, raw, snd = {}, {}, {}
    for arm in L.ARMS:
        c = L.clip(model, arm, seed)
        raw[arm] = L.yuv(c)
        ys[arm] = L.luma(raw[arm])
        pic = m.picture_luma(str(pic_path), L.W, L.H, L.full_range(c))
        res[arm] = arm_read(m, ys[arm], pic)
        res["clips"][arm] = str(c)
        ch, src = track(model, arm, seed)
        snd[arm] = ch
        if ch is not None:
            res[arm]["sound"] = dict(sound(ch), source=src)
        print("pic %s s%s %s: %d frames" % (model, seed, arm, len(ys[arm])), flush=True)
    res["start_picture"] = str(pic_path)
    a, b = ys["srv"], ys["ov32"]
    n = min(len(a), len(b))
    if n > 25:
        ba, bb = blocks(a[:n]), blocks(b[:n])
        order = np.argsort(((ba + bb) / 2).ravel())[: max(1, ba.size // 4)]
        for arm, bm in (("srv", ba), ("ov32", bb)):
            res[arm]["still_quarter_common"] = L.r(bm.ravel()[order].mean(), 5)
            res[arm]["still_quarter_own"] = L.r(np.sort(bm.ravel())[: max(1, bm.size // 4)].mean(), 5)
    mse = np.array([np.mean((a[i].astype(np.float32) - b[i].astype(np.float32)) ** 2, dtype=np.float64) for i in range(n)])
    ps = np.where(mse > 0, 10 * np.log10(255.0**2 / np.maximum(mse, 1e-12)), 99.0)
    worst = int(ps.argmin())
    pair = {
        "frames": [len(a), len(b)],
        "psnr_mean": L.r(ps.mean(), 3),
        "psnr_min": L.r(ps.min(), 3),
        "worst_frame": worst,
        "pcc": L.r(np.corrcoef(a[:n:8].ravel(), b[:n:8].ravel())[0, 1], 6),
    }
    xa, xb = snd["srv"], snd["ov32"]
    if xa is not None and xb is not None:
        k = min(xa.shape[1], xb.shape[1])
        u, v = xa[:, :k].ravel(), xb[:, :k].ravel()
        pair["audio_cosine"] = L.r(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12), 6)
        pair["audio_equal"] = bool(xa.shape == xb.shape and np.array_equal(xa, xb))
    res["pair"] = pair
    font = ImageFont.truetype(L.FONT, 22)
    sides = []
    for arm in L.ARMS:
        im = Image.fromarray(L.rgb(raw[arm][worst]))
        d = ImageDraw.Draw(im)
        text = "%s  s%s frame %d (lowest frame PSNR %.2f dB)" % (L.LABEL[arm], seed, worst, ps[worst])
        d.rectangle((0, 0, 14 + int(d.textlength(text, font=font)), 32), fill=(0, 0, 0))
        d.text((6, 4), text, fill=(255, 255, 255), font=font)
        sides.append(np.asarray(im))
    png = L.priv_dir(model) / ("worst-s%s.png" % seed)
    Image.fromarray(np.concatenate(sides, axis=1)).save(png)
    res["worst_sheet"] = str(png)
    L.save(L.read_dir(model) / ("pic-s%s.json" % seed), res)
    print("pic %s s%s: PSNR %.2f dB (min %.2f at frame %d), PCC %.5f -> %s" % (model, seed, ps.mean(), ps.min(), worst, pair["pcc"], png))


def side(model, seed):
    dt = lambda t: (
        "drawtext=fontfile=%s:text='%s  f%%{n}':x=10:y=10:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=5"
        % (L.FONT, t)
    )
    g = "[0:v]format=yuv420p,setsar=1,%s[l];[1:v]format=yuv420p,setsar=1,%s[r];[l][r]hstack=shortest=1,format=yuv420p[v]" % (
        dt(L.LABEL["srv"]),
        dt(L.LABEL["ov32"]),
    )
    dst = L.priv_dir(model) / ("side-s%s.mp4" % seed)
    part = dst.with_name("part-" + dst.name)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(L.clip(model, "srv", seed)), "-i", str(L.clip(model, "ov32", seed))]
    cmd += ["-filter_complex", g, "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "fast", "-crf", "17"]
    # no -shortest: with the sound copied it ends the file while x264 still holds its look-ahead frames (38 lost)
    cmd += ["-pix_fmt", "yuv420p", "-threads", "4", "-c:a", "copy", "-movflags", "+faststart", str(part)]
    subprocess.run(cmd, check=True)
    probe = lambda p: subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames", "-of", "csv=p=0", str(p)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    q = probe(part)
    want = min(int(probe(L.clip(model, arm, seed)).split(",")[2]) for arm in L.ARMS)
    if int(q.split(",")[2]) != want:
        sys.exit("side %s s%s: %s frames in %s, the pair has %d" % (model, seed, q.split(",")[2], part, want))
    part.rename(dst)
    L.save(L.read_dir(model) / ("side-s%s.json" % seed), {"file": str(dst), "video": q, "left": L.LABEL["srv"], "right": L.LABEL["ov32"]})
    print("side %s s%s: %s (%s; sound: the left clip's)" % (model, seed, dst, q))


if __name__ == "__main__":
    what = sys.argv.pop() if sys.argv[-1] == "side" else "measure"
    (side if what == "side" else measure)(*L.args())
