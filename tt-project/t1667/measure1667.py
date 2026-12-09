#!/usr/bin/env python3
"""measure1667.py OLD_DIR NEW_DIR OUT_DIR [--bgstab PATH] [--ffmpeg PATH] [--no-videos] [--pair-max-width 2688]
                  [--old-rung 240640] [--new-rung 212992]

FastH3 task 1667: the numbers and the by-eye material of RULE-1667.txt for one same-noise pair of clips
(arm OLD = rung 240,640, arm NEW = rung 212,992). Host CPU only: numpy, PIL and the ffmpeg binary.

Input, one folder an arm:
  arm.json    width, height, frames, fps, pix_fmt ("yuv420p" = planar I420, or "rgb24"), audio_sr, audio_channels,
              steps (seconds of each denoise step), step_mean_2_8, stages (dict of seconds), load1_start, load1_end,
              rung, packed
  frames.raw  every frame back to back, uint8        audio.f32  float32 LE, interleaved

Output in OUT_DIR:
  measure.json  one object: per rule line the numbers of both arms, the threshold and "pass" / "miss" / "not run";
                `verdict` is "pass", "miss" or "open" (no miss, but the lines of `open_lines` are not read yet)
  old.mp4, new.mp4  each arm with its sound (libx264 crf 12, yuv420p, aac): for bgstab.py and VBench
  pair.mp4      ONE encode of both clips (x264 veryfast crf 17, the rule's export), 3 rows of 2 tiles:
                  OLD | NEW                                    the colour clips
                  OLD change | NEW change                      each clip's frame minus the one before, x8: the
                                                               difference video of the model accuracy method
                                                               (t1124/method1124.py difference_video, t1427 DIFF)
                  |OLD - NEW| x8 | |OLD - NEW| x32             the two arms against each other
                half size when the two tiles are wider than --pair-max-width
  crops/        PNGs at frames 8 and 120 (and at the frame of the lowest luma PSNR): f<N>-old.png, f<N>-new.png,
                f<N>-diff8.png (|OLD - NEW| x8), and 2x nearest crops, OLD | NEW | difference x8, of the centre
                336x192 (f<N>-centre-2x.png), of the window with the largest difference (f<N>-maxdiff-2x.png) and of
                the window with the most still pixels, a background patch (f<N>-still-2x.png)
  bgstab.jsonl, bgstab/  the row and the pictures of t990/bgstab.py, when it ran

Definitions kept from earlier tasks, so the numbers compare:
  PSNR             t1605/psnr1605.py: per frame, 10 log10(255^2 / mse), 99.0 for two equal frames; mean over frames
  detail           variance of the Laplacian: lap() of t1124/method1124.py (first.py's)
  flicker          the rule's own: mean |frame t+1 - frame t| (grey levels, every t) over the quarter of the pixels
                   with the smallest range over time in OLD, one mask for both arms. Beside it, not judged,
                   perframe.py's figure (t1420/perframe1420.py): each clip's own mask |frame 24 - frame 8| < 3 in a
                   5x5 mean, 16 px border left out, frames 24 on, every 4th
  sound            RMS and log-mel as t707/audio707.py (mono mix, 2048-point hann STFT, hop 512, 80 slaney mels,
                   floor -80 dB), the mel bank and STFT written in numpy; the judged cosine is taken on the log-mel
                   above the floor (dB + 80, never negative); waveform cosine as t1261/measure1261.py cosine()
  background       t990/bgstab.py --pairs with OLD on the dense side, on old.mp4 / new.mp4 (its default grey
                   reading); without ffmpeg, on the I420 frames with --yplane (the row then says reading=yplane)
"""
import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# the rule's lines
GAIN_S = 1.5
PSNR_SAME, PSNR_MISS, PSNR_NO_VBENCH, PSNR_CAP = 30.0, 18.0, 40.0, 99.0
FLICKER_RATIO = 1.05
FIRST_FRAMES, LUMA_LEVELS, DETAIL_RATIO = (0, 8, 24), 1.0, 0.90
BG_RATIO_OWN, BG_MIN_STATIC = 1.100, 0.05
RMS_DB, MEL_COS = 1.5, 0.85
EYE_FRAMES, BOX = (8, 120), (336, 192)
VBENCH_DROP = 0.01

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FFMPEG_PLACES = ("/usr/bin/ffmpeg", "/mnt/raid/smarton/ttproject-cache/ffmpeg/bin/ffmpeg")
# colour tags of the served export (t1427/measure1427.py X264): the Y plane goes into the mp4 as stored
TAGS = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
X264_ARM = ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-x264-params", TAGS]
X264_PAIR = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
             TAGS + ":bframes=0:mbtree=0"]  # fmt: skip
LUMA601 = np.array([0.299, 0.587, 0.114], np.float32)
SR_NFFT, SR_HOP, SR_NMEL, SR_FLOOR = 2048, 512, 80, -80.0  # t707/audio707.py
PF_MARGIN = 16  # perframe.py's MARGIN


def r(x, k=3):
    return None if x is None else round(float(x), k)


def st(ok):
    return "pass" if ok else "miss"


def as_int(v):
    """240640 from 240640, "240640" or "240,640"; None when it is no number"""
    try:
        return int(str(v).replace(",", "").replace("_", "").strip())
    except ValueError:
        return None


def clean(o):
    """Plain JSON types; a float that is not finite becomes null."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    return o


class Clip:
    def __init__(self, folder, name):
        self.dir, self.name, self.notes = folder, name, []
        with open(os.path.join(folder, "arm.json")) as f:
            self.meta = m = json.load(f)
        self.w, self.h, self.fmt, self.fps = int(m["width"]), int(m["height"]), m["pix_fmt"], m.get("fps", 24)
        if self.fmt not in ("yuv420p", "rgb24"):
            raise SystemExit(f"{folder}: pix_fmt {self.fmt!r} is neither yuv420p nor rgb24")
        self.yuv = self.fmt == "yuv420p"
        if self.yuv and (self.w % 2 or self.h % 2):
            raise SystemExit(f"{folder}: yuv420p needs an even width and height")
        self.wh = self.w * self.h
        self.fb = self.wh * 3 // 2 if self.yuv else self.wh * 3
        self.path = os.path.join(folder, "frames.raw")
        size = os.path.getsize(self.path)
        self.n = min(int(m["frames"]), size // self.fb)
        if size != int(m["frames"]) * self.fb:
            self.notes.append(f"frames.raw holds {size} bytes = {size / self.fb:.3f} frames, arm.json says {m['frames']}")
        if self.n < 2:
            raise SystemExit(f"{folder}: under 2 frames in frames.raw")
        self.mm = np.memmap(self.path, np.uint8, "r", shape=(size // self.fb, self.fb))

    def frame(self, t):
        """every byte of frame t (a view)"""
        return np.asarray(self.mm[t])

    def y(self, t):
        """luma of frame t, uint8 h x w: the Y plane as stored, or BT.601 luma (full range) of rgb24"""
        f = self.frame(t)
        if self.yuv:
            return f[: self.wh].reshape(self.h, self.w)
        return (f.reshape(self.h, self.w, 3) @ LUMA601 + 0.5).astype(np.uint8)

    def planes(self, t):
        f, w, h = self.frame(t), self.w, self.h
        if not self.yuv:
            return [f.reshape(h, w, 3)]
        q = self.wh // 4
        return [f[: self.wh].reshape(h, w), f[self.wh : self.wh + q].reshape(h // 2, w // 2), f[self.wh + q :].reshape(h // 2, w // 2)]

    def rgb(self, t):
        """frame t as RGB for a PNG: BT.601 TV range (the tags of the export), chroma repeated 2x2"""
        if not self.yuv:
            return self.frame(t).reshape(self.h, self.w, 3)
        return i420_to_rgb(self.frame(t), self.w, self.h)


def i420_to_rgb(buf, w, h):
    q = w * h // 4
    c = (buf[: w * h].reshape(h, w).astype(np.float32) - 16) * (255 / 219)
    u = (buf[w * h : w * h + q].reshape(h // 2, w // 2).astype(np.float32) - 128).repeat(2, 0).repeat(2, 1)
    v = (buf[w * h + q : w * h + 2 * q].reshape(h // 2, w // 2).astype(np.float32) - 128).repeat(2, 0).repeat(2, 1)
    rgb = np.stack([c + 1.596027 * v, c - 0.391762 * u - 0.812968 * v, c + 2.017232 * u], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def psnr(mse):  # t1605/psnr1605.py
    return PSNR_CAP if mse == 0 else min(PSNR_CAP, 10 * math.log10(255.0**2 / mse))


def lap(f):  # t1124/method1124.py lap() (first.py's): variance of the Laplacian
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def blur(a, k=5):  # t1420/perframe1420.py blur() (dark.py's 5x5 mean), in float64
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def perframe_still(clip):
    """perframe.py's still pixels of one clip: |frame 24 - frame 8| < 3 in a 5x5 mean, 16 px border left out"""
    m = PF_MARGIN
    if clip.n <= 26 or min(clip.w, clip.h) <= 2 * m + 5:
        return None
    still = np.abs(blur(clip.y(24)[m:-m, m:-m]) - blur(clip.y(8)[m:-m, m:-m])) < 3
    return still if still.any() else None


# ---------------------------------------------------------------- arms and the gain line


def arms_line(old, new, want_old, want_new):
    po, pn, ro, rn = (c.meta.get(k) for k in ("packed", "rung") for c in (old, new))
    out = {"packed": {"old": po, "new": pn}, "rung": {"old": ro, "new": rn}, "rung_expected": {"old": want_old, "new": want_new},
           "start_noise": "not in arm.json: not checked here"}  # fmt: skip
    for key in ("noise_sha256", "noise_sha", "noise"):
        if key in old.meta and key in new.meta:
            out["start_noise"] = "same" if old.meta[key] == new.meta[key] else "DIFFERENT"
    if None in (po, pn, ro, rn):
        return {"status": "not run", "why": "arm.json of an arm has no rung or no packed", **out}
    why = []
    if po != pn:
        why.append(f"packed sequence differs: {po} against {pn}")
    if as_int(ro) != want_old or as_int(rn) != want_new:
        why.append(f"rungs {ro} / {rn}, the rule wants {want_old} / {want_new}")
    if out["start_noise"] == "DIFFERENT":
        why.append("start noise differs")
    return {"status": st(not why), **({"why": "; ".join(why)} if why else {}), **out}


def step_mean(meta):
    s = meta.get("steps")
    if isinstance(s, list) and len(s) >= 2:
        tail = [float(x) for x in s[1:8]]
        return sum(tail) / len(tail), len(tail)
    v = meta.get("step_mean_2_8")
    return (None if v is None else float(v)), 0


def gain_line(old, new):
    out = {"threshold_s_a_step": GAIN_S, "step_s": {}, "step_mean_2_8": {}, "step_mean_2_8_in_arm_json": {},
           "first_step_s": {}, "first_step_extra_s": {}, "denoise_steps_sum_s": {}, "stages_s": {}, "load1": {}}  # fmt: skip
    means, notes = {}, []
    for c in (old, new):
        m, k = c.meta, c.name
        mean, cnt = step_mean(m)
        means[k] = mean
        steps = m.get("steps") if isinstance(m.get("steps"), list) else None
        out["step_s"][k] = steps
        out["step_mean_2_8"][k] = r(mean, 4)
        out["step_mean_2_8_in_arm_json"][k] = m.get("step_mean_2_8")
        if steps:
            out["first_step_s"][k] = r(steps[0], 4)
            out["first_step_extra_s"][k] = r(steps[0] - mean, 4)
            out["denoise_steps_sum_s"][k] = r(sum(float(x) for x in steps), 3)
            if cnt != 7:
                notes.append(f"{k}: {len(steps)} step times, the mean is over steps 2-{cnt + 1}")
        else:
            notes.append(f"{k}: no list `steps`, the mean is arm.json's step_mean_2_8")
        given = m.get("step_mean_2_8")
        if steps and given is not None and abs(float(given) - mean) > 0.005:
            notes.append(f"{k}: step_mean_2_8 in arm.json ({given}) is not the mean of steps 2-8 ({mean:.4f}); the steps are used")
        out["stages_s"][k] = m.get("stages")
        out["load1"][k] = {"start": m.get("load1_start"), "end": m.get("load1_end")}
    so, sn = out["stages_s"]["old"], out["stages_s"]["new"]
    if isinstance(so, dict) and isinstance(sn, dict):
        out["stages_s"]["new_minus_old"] = {k: r(float(sn[k]) - float(so[k]), 3) for k in so if k in sn
                                            and all(isinstance(x[k], (int, float)) for x in (so, sn))}  # fmt: skip
    if notes:
        out["notes"] = notes
    if means["old"] is None or means["new"] is None:
        return {"status": "not run", "why": "no step times in arm.json", **out}
    save = means["old"] - means["new"]
    return {"status": st(save >= GAIN_S), "saving_s_a_step": r(save, 4), "saving_x8_s_a_clip": r(8 * save, 3), **out}


# ---------------------------------------------------------------- picture lines 1-3


def picture_lines(old, new, n):
    w, h, wh = old.w, old.h, old.wh
    # the still mask: the quarter of the pixels with the smallest range over time in OLD
    mn, mx = np.full((h, w), 255, np.uint8), np.zeros((h, w), np.uint8)
    for t in range(n):
        y = old.y(t)
        np.minimum(mn, y, out=mn)
        np.maximum(mx, y, out=mx)
    rng = mx - mn
    k = (rng.size - 1) // 4
    thr = int(np.partition(rng.ravel(), k)[k])
    mask = rng <= thr  # ties at the threshold are kept, so the share can be over a quarter: it is reported
    pf_mask = {"old": perframe_still(old), "new": perframe_still(new)}
    m = PF_MARGIN

    ps_y, ps_all, mad, mse_y = [], [], [], []
    mean = {"old": [], "new": []}
    flat, fl, fc, pf = ({"old": [], "new": []} for _ in range(4))
    prev, maxabs = None, 0
    for t in range(n):
        fo, fn = old.frame(t), new.frame(t)
        d = fo.astype(np.int32) - fn
        maxabs = max(maxabs, int(np.abs(d).max()))
        sq = d * d
        if old.yuv:
            yo, yn = fo[:wh].reshape(h, w), fn[:wh].reshape(h, w)
            dy, sy = d[:wh], sq[:wh]
        else:
            yo, yn = old.y(t), new.y(t)
            dy = yo.astype(np.int32) - yn
            sy = dy * dy
        mse_y.append(float(sy.sum()) / wh)
        ps_y.append(psnr(mse_y[-1]))
        ps_all.append(psnr(float(sq.sum()) / sq.size))
        mad.append(float(np.abs(dy).mean()))
        cur = {"old": (yo, yo[mask]), "new": (yn, yn[mask])}
        for key, (yy, _) in cur.items():
            mean[key].append(float(yy.mean()))
            if int(yy.max()) - int(yy.min()) < 4:
                flat[key].append(t)
        if prev is not None:
            for key in ("old", "new"):
                fl[key].append(float(np.abs(cur[key][1].astype(np.int16) - prev[key][1]).mean()))
                df = np.abs(cur[key][0].astype(np.int16) - prev[key][0])
                fc[key].append(float(df.mean()))
                if pf_mask[key] is not None and t - 1 >= 24 and (t - 1 - 24) % 4 == 0:  # perframe.py: range(24, n - 1, 4)
                    pf[key].append(float(df[m:-m, m:-m][pf_mask[key]].mean()))
        prev = cur

    # line 1
    ymean, ymin_i, amin_i = float(np.mean(ps_y)), int(np.argmin(ps_y)), int(np.argmin(ps_all))
    new_flat = sorted(set(flat["new"]) - set(flat["old"]))
    if ymean < PSNR_MISS:
        s1, reading = "miss", f"mean under {PSNR_MISS:g} dB"
    elif new_flat:
        s1, reading = "miss", f"NEW has flat (broken) frames that OLD has not: {new_flat[:8]}"
    elif ymean >= PSNR_SAME:
        s1, reading = "pass", "the same clip"
    else:
        s1, reading = "pass", "two renders of one scene: the pair passes only on lines 2-6"
    line1 = {"status": s1, "reading": reading,
             "thresholds_db": {"same_clip_from": PSNR_SAME, "miss_under": PSNR_MISS, "no_vbench_from": PSNR_NO_VBENCH},
             "luma": {"mean": r(ymean), "min": r(ps_y[ymin_i]), "min_frame": ymin_i,
                      "of_mean_mse": r(psnr(float(np.mean(mse_y))))},
             "all_channels": {"mean": r(np.mean(ps_all)), "min": r(ps_all[amin_i]), "min_frame": amin_i,
                              "over": "every stored sample of the frame: " + ("Y, U and V bytes of I420" if old.yuv else "R, G and B")},
             "cap_db": PSNR_CAP, "identical": maxabs == 0, "max_abs_diff": maxabs, "mean_abs_diff_luma": r(np.mean(mad), 4),
             "frames_at_cap": int(sum(p >= PSNR_CAP for p in ps_y)), "flat_frames": {k: v[:16] for k, v in flat.items()},
             "psnr_by_frame": [{"frame": t, "luma": r(ps_y[t], 2), "all": r(ps_all[t], 2)} for t in range(0, n, 8)],
             "by_eye_part": "another subject, another layout or a broken frame in NEW is a miss: read with line 6"}  # fmt: skip

    # line 2
    fo_, fn_ = float(np.mean(fl["old"])), float(np.mean(fl["new"]))
    line2 = {"status": st(fn_ <= FLICKER_RATIO * fo_ + 1e-12), "threshold_ratio": FLICKER_RATIO, "old": r(fo_, 4), "new": r(fn_, 4),
             "ratio": r(fn_ / fo_, 4) if fo_ > 0 else None, "still_share": r(mask.mean(), 4), "still_range_at_most": thr,
             "whole_frame_change": {k: r(np.mean(v), 4) for k, v in fc.items()},
             "perframe_py": {k: (None if pf_mask[k] is None or not pf[k] else
                                 {"flicker": r(np.mean(pf[k]), 4), "still_share": r(pf_mask[k].mean(), 4)}) for k in ("old", "new")},
             "note": "old/new: the rule's flicker, grey levels a frame, OLD's mask for both. perframe_py: each clip's own "
                     "8/24 mask, frames 24 on, every 4th, as earlier tasks (not judged)"}  # fmt: skip

    # line 3
    rows, ok3 = {}, True
    for t in FIRST_FRAMES:
        if t >= n:
            rows[str(t)] = "no such frame"
            continue
        yo, yn = old.y(t).astype(np.float32), new.y(t).astype(np.float32)
        lo, ln = lap(yo), lap(yn)
        dl = float(yn.mean()) - float(yo.mean())
        ok = abs(dl) <= LUMA_LEVELS and ln >= DETAIL_RATIO * lo
        ok3 &= ok
        rows[str(t)] = {"status": st(ok), "psnr_luma": r(ps_y[t], 2), "luma_old": r(yo.mean()), "luma_new": r(yn.mean()),
                        "luma_new_minus_old": r(dl), "detail_old": r(lo, 2), "detail_new": r(ln, 2),
                        "detail_ratio": r(ln / lo, 4) if lo > 0 else None}  # fmt: skip
    line3 = {"status": st(ok3), "thresholds": {"luma_levels": LUMA_LEVELS, "detail_ratio_at_least": DETAIL_RATIO}, "frames": rows}
    extra = {"mean_luma_clip": {k: r(np.mean(v)) for k, v in mean.items()}, "ps_y": ps_y}
    return line1, line2, line3, mask, extra


# ---------------------------------------------------------------- sound, line 5


def mel_bank(sr, nfft=SR_NFFT, nmel=SR_NMEL):
    """librosa.filters.mel(sr=sr, n_fft=nfft, n_mels=nmel) (slaney scale and norm) in numpy"""
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, math.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp

    def to_mel(f):
        return f / f_sp if f < min_log_hz else min_log_mel + math.log(f / min_log_hz) / logstep

    mels = np.linspace(to_mel(0.0), to_mel(sr / 2), nmel + 2)
    hz = np.where(mels < min_log_mel, f_sp * mels, min_log_hz * np.exp(logstep * (mels - min_log_mel)))
    ramps = hz[:, None] - np.linspace(0, sr / 2, 1 + nfft // 2)[None, :]
    fd = np.diff(hz)
    bank = np.maximum(0, np.minimum(-ramps[:-2] / fd[:-1, None], ramps[2:] / fd[1:, None]))
    return bank * (2.0 / (hz[2:] - hz[:-2]))[:, None]


def stft_power(x, nfft=SR_NFFT, hop=SR_HOP):
    """|scipy.signal.stft(x, window="hann", nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)|^2"""
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nfft) / nfft)
    idx = np.arange(nfft)[None, :] + hop * np.arange(1 + (len(x) - nfft) // hop)[:, None]
    return (np.abs(np.fft.rfft(x[idx] * win, axis=1) / win.sum()) ** 2).T  # (freq, frames)


def log_mel(mono, sr):  # t707/audio707.py analyse() and db()
    return np.maximum(10.0 * np.log10(np.maximum(mel_bank(sr) @ stft_power(mono), 1e-12)), SR_FLOOR)


def cosine(a, b):  # t1261/measure1261.py cosine(); two silent signals read 1, one silent 0
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    na, nb = float((a * a).sum()), float((b * b).sum())
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return float((a * b).sum() / math.sqrt(na * nb))


def sound_line(old, new):
    out = {"thresholds": {"rms_db": RMS_DB, "logmel_cosine_at_least": MEL_COS}}
    wave, sr = {}, {}
    for c in (old, new):
        p = os.path.join(c.dir, "audio.f32")
        ch = int(c.meta.get("audio_channels") or 1)
        a = np.fromfile(p, "<f4") if os.path.exists(p) else np.zeros(0, np.float32)
        if len(a) < ch:
            return {"status": "not run", "why": f"{c.name}: audio.f32 is missing or empty", **out}
        wave[c.name], sr[c.name] = a[: len(a) // ch * ch].reshape(-1, ch).astype(np.float64), int(c.meta.get("audio_sr") or 0)
    if sr["old"] != sr["new"] or not sr["old"]:
        return {"status": "not run", "why": f"audio_sr {sr['old']} against {sr['new']}", **out}
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in wave.items()}
    wave = {k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for k, v in wave.items()}
    rms = {k: 10.0 * math.log10(max(float((v**2).mean()), 1e-12)) for k, v in wave.items()}
    mono = {k: v.mean(1) for k, v in wave.items()}
    mel = {k: log_mel(v, sr["old"]) for k, v in mono.items()}
    k = min(mel["old"].shape[1], mel["new"].shape[1])
    a, b = mel["old"][:, :k].ravel(), mel["new"][:, :k].ravel()
    cos = cosine(a - SR_FLOOR, b - SR_FLOOR)
    pcc = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    dr = rms["new"] - rms["old"]
    ok = abs(dr) <= RMS_DB and cos >= MEL_COS and not bad["new"]
    return {"status": st(ok), "rms_dbfs": {k: r(v) for k, v in rms.items()}, "rms_new_minus_old_db": r(dr),
            "logmel_cosine": r(cos, 4), "waveform_cosine": r(cosine(mono["old"], mono["new"]), 4),
            "logmel_pcc": r(pcc, 4), "logmel_mean_abs_db": r(np.abs(a - b).mean()),
            "peak": {k: r(np.abs(v).max(), 4) for k, v in wave.items()}, "nonfinite_samples": bad,
            "samples": {k: int(len(v)) for k, v in wave.items()}, "audio_sr": sr["old"], "mel_frames": int(k),
            "note": "logmel_cosine: on (dB + 80) of the two log-mel spectrograms, the shorter length. waveform_cosine, "
                    "logmel_pcc (mean removed) and logmel_mean_abs_db (t707's distance) are reported, not judged", **out}  # fmt: skip


# ---------------------------------------------------------------- by-eye material, line 6


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        try:
            return ImageFont.load_default(size)
        except TypeError:
            return ImageFont.load_default()


def window_argmax(a, cw, ch):
    """x, y of the cw x ch window of the 2-D array with the largest sum, and that sum"""
    c = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    c[1:, 1:] = np.cumsum(np.cumsum(a, 0, dtype=np.float64), 1)
    s = c[ch:, cw:] - c[:-ch, cw:] - c[ch:, :-cw] + c[:-ch, :-cw]
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)
    return int(x), int(y), float(s[y, x])


def panel(tiles, title):
    gap, bar = 4, 22
    hh, ww = tiles[0].shape[:2]
    im = Image.new("RGB", (len(tiles) * ww + (len(tiles) - 1) * gap, hh + bar), (0, 0, 0))
    for i, t in enumerate(tiles):
        im.paste(Image.fromarray(t), (i * (ww + gap), bar))
    ImageDraw.Draw(im).text((4, 3), title, fill=(255, 255, 255), font=font(14))
    return im


def eye_crops(old, new, n, mask, worst, out_dir):
    w, h = old.w, old.h
    cw, ch = min(BOX[0], w), min(BOX[1], h)
    todo = {}
    for want in EYE_FRAMES:
        todo.setdefault(min(want, n - 1), []).append(f"frame {want}")
    todo.setdefault(worst, []).append("lowest luma PSNR")
    files, boxes = [], {}
    sx, sy, ssum = window_argmax(mask, cw, ch)
    for t, why in todo.items():
        ro, rn = old.rgb(t), new.rgb(t)
        d8 = np.minimum(np.abs(ro.astype(np.int16) - rn) * 8, 255).astype(np.uint8)  # method1124: per colour channel, x8
        tag = f"f{t:03d}"
        for name, img in (("old", ro), ("new", rn), ("diff8", d8)):
            Image.fromarray(img).save(os.path.join(out_dir, f"{tag}-{name}.png"))
            files.append(f"crops/{tag}-{name}.png")
        mx, my, msum = window_argmax(np.abs(old.y(t).astype(np.int16) - new.y(t)), cw, ch)
        if msum == 0:
            mx, my = (w - cw) // 2, (h - ch) // 2
        box = {"centre": ((w - cw) // 2, (h - ch) // 2), "maxdiff": (mx, my), "still": (sx, sy)}
        boxes[tag] = {"for": why, "size": [cw, ch], **{k: list(v) for k, v in box.items()},
                      "maxdiff_mean_abs_luma": r(msum / (cw * ch), 3), "still_share_in_box": r(ssum / (cw * ch), 3)}  # fmt: skip
        for name, (x, y) in box.items():
            tiles = [a[y : y + ch, x : x + cw].repeat(2, 0).repeat(2, 1) for a in (ro, rn, d8)]
            title = f"frame {t} {name} x{x} y{y} {cw}x{ch}, 2x nearest: OLD | NEW | |OLD-NEW| x8"
            panel(tiles, title).save(os.path.join(out_dir, f"{tag}-{name}-2x.png"))
            files.append(f"crops/{tag}-{name}-2x.png")
    return files, boxes


# ---------------------------------------------------------------- videos


def find_ffmpeg(arg):
    for c in ((arg,) if arg else (shutil.which("ffmpeg"), *FFMPEG_PLACES)):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def encode_arm(ff, clip, n, out, threads, log):
    # the length is set on each input (-t before -i): an output -frames:v would close the sound stream of ffmpeg 4.4
    # as soon as the video is through. ffmpeg rounds the -t of an input to the nearest frame, so n / fps keeps n frames
    fps = float(clip.fps)
    cut = ["-t", f"{n / fps:.6f}"] if clip.mm.shape[0] > n else []
    cmd = [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", clip.fmt, "-s", f"{clip.w}x{clip.h}", "-r", str(clip.fps),
           *cut, "-i", clip.path]  # fmt: skip
    audio = os.path.join(clip.dir, "audio.f32")
    has_audio = os.path.exists(audio) and os.path.getsize(audio) > 0 and clip.meta.get("audio_sr")
    if has_audio:
        cmd += ["-f", "f32le", "-ar", str(int(clip.meta["audio_sr"])), "-ac", str(int(clip.meta.get("audio_channels") or 1)),
                "-t", f"{n / fps:.6f}", "-i", audio]  # fmt: skip
    cmd += ["-threads", str(threads), *X264_ARM]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    tmp = out[:-4] + ".tmp.mp4"
    with open(log, "ab") as lf:
        rc = subprocess.run([*cmd, tmp], stdin=subprocess.DEVNULL, stdout=lf, stderr=lf).returncode
    if rc:
        return f"failed: ffmpeg exit {rc}, see {os.path.basename(log)}"
    os.replace(tmp, out)
    return None


def label_img(text, size, max_w, tv):
    """white text on a black box, uint8, even width and height; tv: mapped to 16..235 for a Y plane"""
    f = font(size)
    box = f.getbbox(text)
    lw, lh = min(box[2] + 10, max_w), box[3] + 8
    lw, lh = lw - lw % 2, lh + lh % 2
    im = Image.new("L", (lw, lh), 0)
    ImageDraw.Draw(im).text((4, 2), text, fill=255, font=f)
    a = np.asarray(im)
    return (16 + a.astype(np.float32) * (219 / 255) + 0.5).astype(np.uint8) if tv else a


TV_Y = (16 + np.arange(256) * 219 / 255 + 0.5).astype(np.uint8)  # a 0..255 brightness as a TV-range Y (16 is black)


def gained(ad, gain, yuv):
    """difference tile from |a - b| planes (int16). rgb24: gain x |diff|, clipped at 255. I420: the Y plane shows
    gain x |diff of Y| as a brightness (black at Y 16), chroma = 128 + gain x |diff| (clipped), so a chroma change
    shows as a tint on the grey difference"""
    out = []
    for i, d in enumerate(ad):
        g = d * gain
        if not yuv:
            out.append(np.minimum(g, 255).astype(np.uint8))
        elif i == 0:
            out.append(TV_Y[np.minimum(g, 255)])
        else:
            out.append((128 + np.minimum(g, 112)).astype(np.uint8))
    return out


def absdiff(a, b):
    return [np.abs(x.astype(np.int16) - y) for x, y in zip(a, b)]


def encode_pair(ff, old, new, n, out, max_w, threads, log):
    w, h, yuv = old.w, old.h, old.yuv
    rows, cols = 3, 2
    shapes = [(h, w), (h // 2, w // 2), (h // 2, w // 2)] if yuv else [(h, w, 3)]
    black = [(128 if i else 16) if yuv else 0 for i in range(len(shapes))]
    canv = [np.full((rows * s[0], cols * s[1], *s[2:]), black[i], np.uint8) for i, s in enumerate(shapes)]
    texts = [f"OLD rung {old.meta.get('rung')}", f"NEW rung {new.meta.get('rung')}", "OLD frame minus the one before, x8",
             "NEW frame minus the one before, x8", "|OLD - NEW| x8", "|OLD - NEW| x32"]  # fmt: skip
    stamps = [label_img(t, max(12, h // 32), w, yuv) for t in texts]
    half = cols * w > max_w
    cmd = [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", old.fmt, "-s", f"{cols * w}x{rows * h}", "-r", str(old.fps),
           "-i", "pipe:0"]  # fmt: skip
    if half:
        cmd += ["-vf", "scale=trunc(iw/4)*2:trunc(ih/4)*2:flags=lanczos"]
    tmp = out[:-4] + ".tmp.mp4"
    cmd += ["-threads", str(threads), *X264_PAIR, "-an", tmp]
    blank = [np.full(s, black[i], np.uint8) for i, s in enumerate(shapes)]
    with open(log, "ab") as lf:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=lf, stderr=lf)
        prev = None
        try:
            for t in range(n):
                po, pn = old.planes(t), new.planes(t)
                between = absdiff(po, pn)
                tiles = [po, pn, blank if prev is None else gained(absdiff(po, prev[0]), 8, yuv),
                         blank if prev is None else gained(absdiff(pn, prev[1]), 8, yuv),
                         gained(between, 8, yuv), gained(between, 32, yuv)]  # fmt: skip
                for k, tile in enumerate(tiles):
                    row, col = divmod(k, cols)
                    for cv, s, pl in zip(canv, shapes, tile):
                        cv[row * s[0] : (row + 1) * s[0], col * s[1] : (col + 1) * s[1]] = pl
                    lab, y0, x0 = stamps[k], row * h, col * w
                    lh, lw = lab.shape
                    if yuv:
                        canv[0][y0 : y0 + lh, x0 : x0 + lw] = lab
                        for cv in canv[1:]:
                            cv[y0 // 2 : (y0 + lh) // 2, x0 // 2 : (x0 + lw) // 2] = 128
                    else:
                        canv[0][y0 : y0 + lh, x0 : x0 + lw] = lab[..., None]
                for cv in canv:
                    p.stdin.write(cv.tobytes())
                prev = (po, pn)
            p.stdin.close()
        except BrokenPipeError:
            pass
        rc = p.wait()
    if rc:
        return f"failed: ffmpeg exit {rc}, see {os.path.basename(log)}", None
    os.replace(tmp, out)
    size = [cols * w // 4 * 2, rows * h // 4 * 2] if half else [cols * w, rows * h]
    return None, {"size": size, "half_size": half, "rows": [texts[0:2], texts[2:4], texts[4:6]]}


def make_videos(a, old, new, n, out_dir):
    if a.no_videos:
        return "not run: --no-videos", {}
    ff = find_ffmpeg(a.ffmpeg)
    if not ff:
        return "not run: no ffmpeg", {}
    threads = min(8, len(os.sched_getaffinity(0)))
    log = os.path.join(out_dir, "ffmpeg.log")
    open(log, "w").close()
    vid, secs = {"ffmpeg": ff, "threads": threads, "recipe_arm": " ".join(X264_ARM) + " -c:a aac -b:a 192k",
                 "recipe_pair": " ".join(X264_PAIR)}, {}  # fmt: skip
    for c in (old, new):
        t0 = time.time()
        err = encode_arm(ff, c, n, os.path.join(out_dir, c.name + ".mp4"), threads, log)
        vid[c.name], secs["encode_" + c.name] = err or c.name + ".mp4", time.time() - t0
    t0 = time.time()
    err, lay = encode_pair(ff, old, new, n, os.path.join(out_dir, "pair.mp4"), a.pair_max_width, threads, log)
    vid["pair"], secs["encode_pair"] = err or "pair.mp4", time.time() - t0
    if lay:
        vid["pair_layout"] = lay
    vid["probe"] = {k: probe(ff, os.path.join(out_dir, k + ".mp4")) for k in ("old", "new", "pair") if vid[k] == k + ".mp4"}
    notes = []
    for k, p in vid["probe"].items():
        if isinstance(p, dict) and p.get("video_frames") != n:
            notes.append(f"{k}.mp4 holds {p.get('video_frames')} frames, {n} were compared")
        if isinstance(p, dict) and k != "pair" and p.get("audio_s") is not None and p["audio_s"] < 0.9 * n / float(old.fps):
            notes.append(f"{k}.mp4: {p['audio_s']} s of sound for {n / float(old.fps):.2f} s of video")
    if notes:
        vid["notes"] = notes
    return vid, secs


def probe(ff, path):
    """frames, size and seconds of sound of an mp4, by the ffprobe beside ffmpeg; a note when there is none"""
    fp = os.path.join(os.path.dirname(ff), "ffprobe")
    fp = fp if os.path.isfile(fp) else shutil.which("ffprobe")
    out = {"bytes": os.path.getsize(path)}
    if not fp:
        return {**out, "note": "no ffprobe: frames and sound not counted"}
    pr = subprocess.run([fp, "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames,duration",
                         "-of", "json", path], stdin=subprocess.DEVNULL, capture_output=True, text=True)  # fmt: skip
    try:
        streams = json.loads(pr.stdout)["streams"]
    except (ValueError, KeyError):
        return {**out, "note": f"ffprobe exit {pr.returncode}"}
    for s in streams:
        if s.get("codec_type") == "video":
            out.update(video=s.get("codec_name"), video_frames=as_int(s.get("nb_frames")), size=[s.get("width"), s.get("height")])
        elif s.get("codec_type") == "audio":
            out.update(audio=s.get("codec_name"), audio_s=r(s.get("duration"), 3))
    return out


# ---------------------------------------------------------------- background, line 4


def background_line(a, old, new, videos, out_dir):
    out = {"threshold_ratio_own": BG_RATIO_OWN, "min_static_frac_old": BG_MIN_STATIC}
    path = a.bgstab or os.path.join(os.path.dirname(os.path.abspath(__file__)), "bgstab.py")
    if not os.path.isfile(path):
        return {"status": "not run", "why": f"no bgstab.py at {path} (give --bgstab PATH)", **out}
    have_mp4 = isinstance(videos, dict) and videos.get("old") == "old.mp4" and videos.get("new") == "new.mp4"
    if have_mp4:
        clips, more, reading = [os.path.join(out_dir, "old.mp4"), os.path.join(out_dir, "new.mp4")], [], "grey of the mp4 (default)"
    elif old.yuv:
        clips, more, reading = [old.path, new.path], ["--yplane", "--size", f"{old.w}x{old.h}"], "yplane of frames.raw (no mp4)"
    else:
        return {"status": "not run", "why": "no old.mp4 / new.mp4 and the frames are rgb24", **out}
    clips = [os.path.abspath(c) for c in clips]
    if any(" " in c for c in clips):
        return {"status": "not run", "why": "a clip path holds a space: bgstab's pairs file cannot name it", **out}
    pairs, rows = os.path.join(out_dir, "bgstab.pairs"), os.path.join(out_dir, "bgstab.jsonl")
    with open(pairs, "w") as f:
        f.write(f"pair {clips[0]} {clips[1]}\n")  # <label> <dense = OLD> <arm = NEW>
    if os.path.exists(rows):
        os.remove(rows)  # bgstab skips a label its --out file already holds
    cmd = [sys.executable, path, "--pairs", pairs, "--out", rows, "--viz", os.path.join(out_dir, "bgstab"), *more]
    pr = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    out["bgstab"], out["reading"] = path, reading
    if pr.returncode or not os.path.exists(rows):
        tail = (pr.stderr or pr.stdout or "").strip().splitlines()[-1:] or [""]
        return {"status": "not run", "why": f"bgstab.py exit {pr.returncode}: {tail[0][:200]}", **out}
    with open(rows) as f:
        row = json.loads(f.read().strip().splitlines()[-1])
    for side in ("dense", "arm"):
        if isinstance(row.get(side), dict):
            row[side].pop("series", None)
    out["row"] = row
    dense, arm = row.get("dense") or {}, row.get("arm") or {}
    sf, ratio = dense.get("static_frac"), row.get("ratio_own")
    out.update(static_frac_old=sf, static_frac_new=arm.get("static_frac"), ratio_own=ratio, ratio_mean=row.get("ratio_mean"),
               swim_mean_old=dense.get("swim_mean"), swim_mean_new_own=(arm.get("own") or {}).get("swim_mean"))
    if sf is None or sf < BG_MIN_STATIC or ratio is None:
        why = (f"OLD static_frac {sf} is under {BG_MIN_STATIC}" if sf is not None and sf < BG_MIN_STATIC else
               "no ratio_own: " + str(row.get("why") or dense.get("why") or arm.get("why") or "NEW has no static background of its own"))  # fmt: skip
        return {"status": "miss", "unreadable": True, "why": why + ": the row is unreadable and the rung does not land without it", **out}
    return {"status": st(ratio <= BG_RATIO_OWN), **out}


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old_dir")
    ap.add_argument("new_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--bgstab", help="path of t990/bgstab.py (default: bgstab.py beside this script)")
    ap.add_argument("--ffmpeg", help="ffmpeg binary (default: PATH, then " + ", ".join(FFMPEG_PLACES) + ")")
    ap.add_argument("--no-videos", action="store_true", help="numbers and PNGs only")
    ap.add_argument("--pair-max-width", type=int, default=2688, help="pair.mp4 goes to half size when wider than this")
    ap.add_argument("--old-rung", type=int, default=240640)
    ap.add_argument("--new-rung", type=int, default=212992)
    a = ap.parse_args()
    t0, secs = time.time(), {}
    old, new = Clip(a.old_dir, "old"), Clip(a.new_dir, "new")
    for key in ("w", "h", "fmt"):
        if getattr(old, key) != getattr(new, key):
            raise SystemExit(f"the arms differ in {key}: {getattr(old, key)} against {getattr(new, key)}")
    n = min(old.n, new.n)
    out_dir = a.out_dir
    os.makedirs(os.path.join(out_dir, "crops"), exist_ok=True)
    res = {"task": 1667, "rule": "RULE-1667.txt", "script": os.path.basename(__file__), "made_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "host": platform.node(), "cpus": len(os.sched_getaffinity(0)), "load1_start": r(os.getloadavg()[0], 2),
           "inputs": {c.name: {"dir": os.path.abspath(c.dir), "frames_read": c.n, "notes": c.notes, "arm_json": c.meta} for c in (old, new)},
           "frames_compared": n, "size": [old.w, old.h], "pix_fmt": old.fmt,
           "luma_reading": "Y plane as stored" if old.yuv else "BT.601 luma of rgb24, full range (levels are 255/219 of a TV-range Y)"}  # fmt: skip
    if old.n != new.n:
        res["inputs"]["note"] = f"frame counts differ ({old.n} against {new.n}): the first {n} are compared"
    res["arms"] = arms_line(old, new, a.old_rung, a.new_rung)
    res["gain"] = gain_line(old, new)

    t1 = time.time()
    res["line1_psnr"], res["line2_flicker"], res["line3_first_frames"], mask, extra = picture_lines(old, new, n)
    res["mean_luma_clip"] = extra["mean_luma_clip"]
    secs["picture_lines"] = time.time() - t1

    t1 = time.time()
    res["line5_sound"] = sound_line(old, new)
    secs["sound"] = time.time() - t1

    t1 = time.time()
    worst = res["line1_psnr"]["luma"]["min_frame"]
    files, boxes = eye_crops(old, new, n, mask, worst, os.path.join(out_dir, "crops"))
    secs["crops"] = time.time() - t1

    res["videos"], vsecs = make_videos(a, old, new, n, out_dir)
    secs.update(vsecs)

    t1 = time.time()
    line4 = background_line(a, old, new, res["videos"], out_dir)
    secs["bgstab"] = time.time() - t1

    same = res["line1_psnr"]["identical"]
    pair = res["videos"].get("pair") if isinstance(res["videos"], dict) else None
    line6 = {"status": "pass" if same else "not run",
             "why": "the two clips are equal byte for byte: NEW shows nothing that OLD does not" if same else
                    "by eye: open the pair and the crops; a seam, tile step, ghost, double subject, haze, repaint or "
                    "wrongly placed reference content that OLD does not show is a miss",
             "pair": pair if pair == "pair.mp4" else f"no pair.mp4 ({pair or res['videos']})", "crops": files, "boxes": boxes}  # fmt: skip
    ymean = res["line1_psnr"]["luma"]["mean"]
    need_vb = ymean < PSNR_NO_VBENCH
    vbench = {"status": "not run", "needed": need_vb, "threshold_drop": VBENCH_DROP,
              "why": (f"line 1 reads {ymean} dB, under {PSNR_NO_VBENCH:g}: run fasth3-score on old.mp4 and new.mp4 (subject_consistency, "
                      "background_consistency, imaging_quality of NEW not more than 0.01 under OLD's)") if need_vb else
                     f"line 1 reads {ymean} dB, {PSNR_NO_VBENCH:g} or more: the same picture, VBench is not run"}  # fmt: skip
    # the rule's order
    line5 = res.pop("line5_sound")
    res.update(line4_background=line4, line5_sound=line5, line6_by_eye=line6, vbench=vbench)

    names = ["arms", "gain", "line1_psnr", "line2_flicker", "line3_first_frames", "line4_background", "line5_sound", "line6_by_eye"]
    status = {k: res[k]["status"] for k in names}
    if need_vb:
        status["vbench"] = "not run"
    miss, opened = [k for k, v in status.items() if v == "miss"], [k for k, v in status.items() if v == "not run"]
    res["status"] = status
    res["miss_lines"], res["open_lines"] = miss, opened
    res["verdict"] = "miss" if miss else "open" if opened else "pass"
    secs["total"] = time.time() - t0
    res["seconds"] = {k: r(v, 1) for k, v in secs.items()}
    res["load1_end"] = r(os.getloadavg()[0], 2)
    tmp = os.path.join(out_dir, "measure.json.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(clean(res), indent=1, allow_nan=False) + "\n")
    os.replace(tmp, os.path.join(out_dir, "measure.json"))

    g, l1, l2 = res["gain"], res["line1_psnr"], res["line2_flicker"]
    print(f"verdict {res['verdict']}  miss {miss}  open {opened}")
    print(f"gain {g['status']}: saving {g.get('saving_s_a_step')} s a step (line {GAIN_S}), steps 2-8 {g['step_mean_2_8']}")
    print(f"1 psnr {l1['status']}: luma mean {l1['luma']['mean']} min {l1['luma']['min']} at frame {l1['luma']['min_frame']} ({l1['reading']})")
    print(f"2 flicker {l2['status']}: OLD {l2['old']} NEW {l2['new']} ratio {l2['ratio']} (still share {l2['still_share']})")
    print(f"3 first frames {res['line3_first_frames']['status']}; 4 background {line4['status']} ratio_own {line4.get('ratio_own')} "
          f"{line4.get('why', '')}")  # fmt: skip
    print(f"5 sound {line5['status']}: rms {line5.get('rms_new_minus_old_db')} dB, log-mel cosine {line5.get('logmel_cosine')}; "
          f"6 by eye {line6['status']}; vbench needed {need_vb}")  # fmt: skip
    print(f"seconds {res['seconds']}  -> {os.path.join(out_dir, 'measure.json')}")


if __name__ == "__main__":
    main()
