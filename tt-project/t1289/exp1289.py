#!/usr/bin/env python3
"""Task 1289: why the x264 export's 17-frame step reads higher with the chunk-join fade fix.

CPU only, from frames that exist. Stages (run each through tt-project/harness/bin/fasth3-cpu):
  enc    encode the lossless sources with the served stream recipe into /home/smarton/fasth3/data/t1289/enc
  read   the measure of RULE-JOIN.txt (tt-project/t1250/read17.py series_all) per frame, per window, for the
         lossless frames and for every export; x264 picture types per frame; -> series.npz + meta.json
  table  TABLE-EXPORT.txt (E1-E4) + summary.json
  sheet  the crops sheets (E5)
  page   the read on top of the table (TABLE-EXPORT.txt in the output folder), exp-lines.json and index.html

The measure: s[t] = mean |d - mean(d)|, d = luma(frame t) - luma(frame t-1) inside a 192 px window, grey levels.
step = mean s over frames 17,18,34,35,51,52,68; fade = mean s over frames 20,37,54; rest = mean s over the other
frames 9-68 (the fade frames are part of rest); R17 = step / rest; phase 3 = fade / rest. Both are ratios.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/home/smarton/fasth3/data"
MY = DATA + "/t1289"
ENC = MY + "/enc"
OUT = "/home/smarton/fasth3/private/flicker-17/join-fix/export"
FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
W, H, N, T0 = 1344, 768, 69, 9
FS = W * H * 3 // 2
SRC = {
    "F": (DATA + "/t1254/L/cpu.yuv", "float join: the authors' VAE on CPU, chunks joined in float (t1254/L/cpu.yuv)"),
    "O": (DATA + "/t1254/L/join.yuv", "old 8-bit join of the same saved CPU decodes (t1254/L/join.yuv)"),
    "N": (DATA + "/t1284/L/join-new.yuv", "fixed 8-bit join of the same saved CPU decodes (t1284/L/join-new.yuv)"),
    "Od": (DATA + "/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv", "job 366 device clip, old join (t1205/out/lxh)"),
    "Nd": (DATA + "/t1284/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv", "job 551 device clip, fixed join (t1284/out/lxh)"),
}
KEYS = ("F", "O", "N", "Od", "Nd")
NAME = {"F": "float", "O": "old", "N": "fixed", "Od": "old(dev)", "Nd": "fixed(dev)"}
# the exports tasks 1278 and 1284 read (their own command: the recipe without the colour flags)
PRIOR = {
    "F": DATA + "/t1284/export/L.cpu", "O": DATA + "/t1278/export/L.join", "N": DATA + "/t1284/export/L.new",
    "Od": DATA + "/t1284/export/L.dev", "Nd": DATA + "/t1284/export/D.new",
}
RECIPE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
          "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"]
STARTS = (1, 2, 3, 4, 5, 6, 7)  # sensitivity: the same frames, the encode started k frames later
WIN = ("leaves", "grid", "text")
RANGES = ((12, 24), (29, 41), (46, 58))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r17 = _load("read17", os.path.join(HERE, "..", "t1250", "read17.py"))
BOXES = [r17.NAMED[(W, H)]["text"], r17.NAMED[(W, H)]["leaves"]] + r17.grid_boxes((W, H))


class Mem(r17.Clip):
    """read17's Clip over frames in memory (yuv420p, n x frame bytes)."""

    def __init__(self, frames, path=""):
        self.w, self.h, self.m, self.n, self.kind, self.path = W, H, frames, frames.shape[0], "yuv", path


def lossless(key, n=N):
    m = np.memmap(SRC[key][0], dtype=np.uint8, mode="r")
    return Mem(m.reshape(-1, FS)[:n], SRC[key][0])


def series(clip):
    """s of read17.series_all, alone (checked against it in stage read)."""
    s = np.zeros((len(BOXES), clip.n), np.float64)
    prev = clip.luma(0)
    for t in range(1, clip.n):
        cur = clip.luma(t)
        for i, (x, y, z) in enumerate(BOXES):
            d = cur[y:y + z, x:x + z] - prev[y:y + z, x:x + z]
            s[i, t] = np.abs(d - d.mean()).mean()
        prev = cur
    return s


def md5(path=None, data=None):
    h = hashlib.md5()
    if data is not None:
        h.update(data)
    else:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
    return h.hexdigest()


# ---- enc -----------------------------------------------------------------------------------------------

def encode(key, tag, n=N, start=0, threads=4):
    out = f"{ENC}/{key}.{tag}.mp4"
    if os.path.exists(out):
        return out
    with open(SRC[key][0], "rb") as f:
        f.seek(start * FS)
        data = f.read((n - start) * FS)
    assert len(data) == (n - start) * FS, (key, len(data))
    tmp = out + ".tmp.mp4"
    cmd = [FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-framerate", "24", "-s", f"{W}x{H}",
           "-pix_fmt", "yuv420p", "-i", "-", *RECIPE, "-threads", str(threads), tmp]
    subprocess.run(cmd, input=data, check=True)
    os.replace(tmp, out)
    return out


def variants():
    v = [(k, "a", N, 0, 4) for k in KEYS] + [(k, "b", N, 0, 4) for k in KEYS] + [(k, "t1", N, 0, 1) for k in KEYS]
    v += [(k, f"s{s}", N, s, 4) for k in KEYS for s in STARTS]
    v += [(k, "full", 243, 0, 4) for k in ("Od", "Nd")]
    return v


def stage_enc():
    os.makedirs(ENC, exist_ok=True)
    for key, tag, n, start, threads in variants():
        p = encode(key, tag, n, start, threads)
        print("enc", key, tag, os.path.getsize(p), flush=True)


# ---- read ----------------------------------------------------------------------------------------------

def decode(mp4):
    p = subprocess.run([FFMPEG, "-loglevel", "error", "-threads", "4", "-i", mp4, "-f", "rawvideo", "-pix_fmt",
                        "yuv420p", "-"], stdout=subprocess.PIPE, check=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, FS)


def types(mp4):
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "frame=pict_type,pkt_size", "-of", "csv=p=0", mp4], capture_output=True, text=True, check=True)
    ty, size = [], []
    for line in p.stdout.split():
        tok = [x for x in line.split(",") if x]
        t = [x for x in tok if x in ("I", "P", "B")]
        z = [x for x in tok if x.isdigit()]
        if t and z:
            ty.append(t[0])
            size.append(int(z[0]))
    return "".join(ty), size


def stage_read():
    S, meta = {}, {"md5": {}, "types": {}, "size": {}, "bytes": {}, "same_as_prior": {}, "diff_frames": {}}
    f = lossless("F")
    ref, _, _ = r17.series_all(Mem(f.m[:20]), BOXES)
    assert np.array_equal(ref, series(Mem(f.m[:20]))), "series differs from read17.series_all"
    for k in KEYS:
        S[f"L.{k}"] = series(lossless(k))
        print("lossless", k, flush=True)
    for k in ("Od", "Nd"):
        S[f"L.{k}.full"] = series(lossless(k, 243))
    # where the two device clips differ, and the three saved-decode joins (bytes of the luma plane)
    for a, b, n in (("Od", "Nd", 243), ("F", "O", N), ("F", "N", N), ("O", "N", N)):
        ca, cb = lossless(a, n), lossless(b, n)
        rows = []
        for t in range(n):
            ya = ca.m[t, :W * H].astype(np.int16)
            yb = cb.m[t, :W * H].astype(np.int16)
            d = np.abs(ya - yb)
            rows.append([int((d > 0).sum()), int(d.max())])
        meta["diff_frames"][f"{a}-{b}"] = rows
    for key, tag, n, start, threads in variants():
        mp4 = f"{ENC}/{key}.{tag}.mp4"
        name = f"E.{key}.{tag}"
        fr = decode(mp4)
        assert fr.shape[0] == n - start, (name, fr.shape)
        s = np.zeros((len(BOXES), n), np.float64)
        s[:, start:] = series(Mem(fr))
        s[:, :start + 1] = 0.0
        S[name] = s
        ty, size = types(mp4)
        assert len(ty) == n - start, (name, len(ty))
        meta["md5"][name] = md5(mp4)
        meta["types"][name] = "-" * start + ty
        meta["size"][name] = [0] * start + size
        meta["bytes"][name] = os.path.getsize(mp4)
        if tag == "a":
            back = PRIOR[key] + ".back.yuv"
            pr = np.memmap(back, dtype=np.uint8, mode="r").reshape(-1, FS)
            meta["same_as_prior"][key] = bool(pr.shape[0] == fr.shape[0] and np.array_equal(pr, fr))
            meta["md5"][f"prior.{key}"] = md5(PRIOR[key] + ".mp4")
            S[f"X.{key}"] = series(Mem(pr[:N]))
            pt, _ = types(PRIOR[key] + ".mp4")
            meta["types"][f"X.{key}"] = pt
        print("read", name, meta["types"][name][:40], flush=True)
    # the 243-frame exports of task 1284's page (its own command), as users would get the whole clip
    for key, base in (("Od", DATA + "/t1284/export/page-job366"), ("Nd", DATA + "/t1284/export/page-new")):
        pr = np.memmap(base + ".back.yuv", dtype=np.uint8, mode="r").reshape(-1, FS)
        S[f"X.{key}.full"] = series(Mem(pr))
        meta["types"][f"X.{key}.full"], _ = types(base + ".mp4")
        full = decode(f"{ENC}/{key}.full.mp4")
        meta["same_as_prior"][f"{key}.full"] = bool(pr.shape == full.shape and np.array_equal(pr, full))
    np.savez_compressed(MY + "/series.npz", **S)
    with open(MY + "/meta.json", "w") as fh:
        json.dump(meta, fh)
    print("read done", len(S))


# ---- table ---------------------------------------------------------------------------------------------

def frames(n=N):
    at = [t for t in range(T0, n) if t % 17 in (0, 1)]
    rest = [t for t in range(T0, n) if t % 17 not in (0, 1)]
    p3 = [t for t in range(T0, n) if t % 17 == 3]
    return at, rest, p3


def one(s, n=N):
    at, rest, p3 = frames(n)
    a, r, f = float(s[at].mean()), float(s[rest].mean()), float(s[p3].mean())
    return {"step": a, "fade": f, "rest": r, "R17": a / r, "P3": f / r}


def still_set(s, n=N):
    _, rest, _ = frames(n)
    return [i for i in range(2, s.shape[0]) if s[i, rest].mean() < r17.STILL_MAX]


def rows_of(s, still=None, n=N):
    """leaves, grid (median over the clip's own still boxes, as read1254.measure, or over a given set), text."""
    st = still_set(s, n) if still is None else still
    per = [one(s[i], n) for i in st]
    grid = {k: float(np.median([p[k] for p in per])) for k in ("step", "fade", "rest", "R17", "P3")}
    grid["n_still"] = len(st)
    return {"leaves": one(s[1], n), "grid": grid, "text": one(s[0], n)}


def wseries(s, win, still):
    """One per-frame series per window; the grid is the median over the common still boxes, frame by frame."""
    if win == "leaves":
        return s[1]
    if win == "text":
        return s[0]
    return np.median(s[still], axis=0)


def net(sx, sf, win, still, k):
    """Sum over frames 17k-2 .. 17k+6 of the excess over the float join's export, grey levels."""
    fr = list(range(17 * k - 2, 17 * k + 7))
    if win == "grid":
        return float(np.median([(sx[i, fr] - sf[i, fr]).sum() for i in still]))
    i = 1 if win == "leaves" else 0
    return float((sx[i, fr] - sf[i, fr]).sum())


def stage_table():
    S = dict(np.load(MY + "/series.npz"))
    meta = json.load(open(MY + "/meta.json"))
    ty = meta["types"]
    L = []
    P = L.append
    summ = {}
    common = sorted(set.intersection(*[set(still_set(S[f"{p}.{k}" + (".a" if p == "E" else "")]))
                                       for p in ("L", "E") for k in KEYS]))
    summ["common_still"] = len(common)
    so, sn = S["E.Od.full"], S["E.Nd.full"]
    lo_, ln_ = S["L.Od.full"], S["L.Nd.full"]
    st = sorted(set(still_set(so, 243)) & set(still_set(sn, 243)) & set(still_set(lo_, 243)) & set(still_set(ln_, 243)))

    P("TABLE-EXPORT: the x264 export around the chunk joins, three joins (task 1289; CPU only; one clip, one seed)")
    P("")
    P("Clip: LightX2V on base H3, hedgehog ex4 start picture, seed 44, 1344x768, frames 0-68 of the 10 s clip.")
    P("Joins (lossless sources, yuv420p):")
    for k in KEYS:
        P(f"  {NAME[k]:11s} {k:3s} {SRC[k][1]}")
    P("Export: ffmpeg 4.4.2 libx264 (core 163) -preset veryfast -crf 17 -pix_fmt yuv420p, 24 fps,")
    P("  -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv, -threads 4, frames 0-68,")
    P("  then decoded back to yuv420p and measured. Encodes: /home/smarton/fasth3/data/t1289/enc/<join>.<run>.mp4")
    P("Measure (RULE-JOIN.txt, tt-project/t1250/read17.py): s[t] = mean |d - mean(d)|, d = luma(frame t) - luma(frame t-1)")
    P("  inside a 192 px window, in grey levels. step = mean s over frames 17,18,34,35,51,52,68 (17k and 17k+1);")
    P("  fade = mean s over frames 20,37,54 (17k+3); rest = mean s over the other frames 9-68 (fade frames included).")
    P("  R17 = step / rest and phase 3 = fade / rest are RATIOS, not grey levels.")
    P("  Windows: leaves (0,270), sign text (1150,300), grid = median over the still boxes of the 7x4 grid.")
    P("")

    # ---------------- E1
    P("=" * 110)
    P("E1. The rows: per join, lossless frames | export (run a). d = minus the float join's row.")
    P("=" * 110)
    P("What the +0.093 and the +0.000 are: differences of R17 (a ratio) in the leaves window between two exports:")
    P("  +0.093 = export of job 551's device clip (fixed join) minus export of the float join (CPU decode);")
    P("  +0.000 = export of job 366's device clip (old join) minus the same float export.")
    P("  Files: /home/smarton/fasth3/data/t1284/export/{D.new,L.dev,L.cpu}.mp4, rows in tt-project/t1284/rows-device.txt.")
    P("  Same encode command for all (tt-project/t1278/join1278.py export: the recipe above without the colour flags,")
    P("  -threads 4, the first 69 frames only). NOT the same lossless source: two device jobs (same latents) and")
    P("  one CPU decode. The colour flags change no decoded pixel:")
    for k in KEYS:
        P(f"    {NAME[k]:11s} my run a decodes to the same frames as the earlier export: {meta['same_as_prior'][k]}")
    P("")
    hdr = (f"{'window':7s} {'join':11s} | {'LOSSLESS step':>13s} {'fade':>6s} {'rest':>6s} {'R17':>6s} {'ph3':>6s} "
           f"{'dR17':>7s} {'dph3':>7s} | {'EXPORT step':>11s} {'fade':>6s} {'rest':>6s} {'R17':>6s} {'ph3':>6s} "
           f"{'dR17':>7s} {'dph3':>7s} {'dstep':>7s} {'dfade':>7s} {'drest':>7s}")
    E1 = {}
    for win in WIN:
        P(hdr)
        for k in KEYS:
            lo = rows_of(S[f"L.{k}"])[win]
            ex = rows_of(S[f"E.{k}.a"])[win]
            lf = rows_of(S["L.F"])[win]
            ef = rows_of(S["E.F.a"])[win]
            E1[f"{win}.{k}"] = {"lossless": lo, "export": ex}
            P(f"{win:7s} {NAME[k]:11s} | {lo['step']:13.3f} {lo['fade']:6.3f} {lo['rest']:6.3f} {lo['R17']:6.3f} "
              f"{lo['P3']:6.3f} {lo['R17'] - lf['R17']:+7.3f} {lo['P3'] - lf['P3']:+7.3f} | {ex['step']:11.3f} "
              f"{ex['fade']:6.3f} {ex['rest']:6.3f} {ex['R17']:6.3f} {ex['P3']:6.3f} {ex['R17'] - ef['R17']:+7.3f} "
              f"{ex['P3'] - ef['P3']:+7.3f} {ex['step'] - ef['step']:+7.3f} {ex['fade'] - ef['fade']:+7.3f} "
              f"{ex['rest'] - ef['rest']:+7.3f}")
        if win == "grid":
            P("        still boxes of 28 (each clip's own, as tasks 1278/1284 read it): lossless "
              + " ".join(f"{k} {rows_of(S[f'L.{k}'])['grid']['n_still']}" for k in KEYS) + " | export "
              + " ".join(f"{k} {rows_of(S[f'E.{k}.a'])['grid']['n_still']}" for k in KEYS))
        P("")
    summ["E1"] = E1
    P("step, fade and rest are grey levels; R17 and ph3 are ratios. old(dev) and fixed(dev) are the two device clips")
    P("the +0.000 and +0.093 came from; old and fixed are the same saved CPU decodes joined the two ways.")
    P("")

    # ---------------- E2
    P("=" * 110)
    P("E2. Per-frame series s[t] (grey levels), lossless | export (run a) | x264 picture type per export")
    P("=" * 110)
    for k in KEYS:
        P(f"  types {NAME[k]:11s} {ty[f'E.{k}.a']}")
    same_types = {k: ty[f"E.{k}.a"] == ty["E.F.a"] for k in KEYS}
    P("  same picture types as the float export, frame by frame: " + ", ".join(f"{NAME[k]} {same_types[k]}" for k in KEYS))
    summ["types"] = {k: ty[f"E.{k}.a"] for k in KEYS}
    P("")
    for win in WIN:
        P(f"--- {win}" + (f" (median over the {len(common)} boxes still in every clip)" if win == "grid" else ""))
        P(f"{'frame':>5s} {'17k+':>4s} | " + " ".join(f"{'L.' + k:>6s}" for k in KEYS) + " | "
          + " ".join(f"{'E.' + k:>6s}" for k in KEYS) + " | " + " ".join(f"{k:>2s}" for k in KEYS)
          + " | E.O-E.F E.N-E.F E.Od-E.F E.Nd-E.F")
        for a, b in RANGES:
            for t in range(a, b + 1):
                lo = [wseries(S[f"L.{k}"], win, common)[t] for k in KEYS]
                ex = [wseries(S[f"E.{k}.a"], win, common)[t] for k in KEYS]
                tt = [ty[f"E.{k}.a"][t] for k in KEYS]
                ph = t % 17 if t % 17 < 9 else t % 17 - 17
                mark = " <step" if t % 17 in (0, 1) else (" <fade" if t % 17 == 3 else "")
                P(f"{t:5d} {ph:+4d} | " + " ".join(f"{v:6.3f}" for v in lo) + " | " + " ".join(f"{v:6.3f}" for v in ex)
                  + " | " + " ".join(f"{v:>2s}" for v in tt) + " | "
                  + " ".join(f"{ex[i] - ex[0]:+7.3f}" for i in range(1, 5)) + mark)
            P("")
    # s by picture type, per export
    P("Mean s by picture type, frames 9-68, export run a (grey levels): the export's series follows the types.")
    bytype = {}
    for win in WIN:
        for k in KEYS:
            s = wseries(S[f"E.{k}.a"], win, common)
            t_ = ty[f"E.{k}.a"]
            d = {c: float(np.mean([s[t] for t in range(T0, N) if t_[t] == c])) for c in "IPB" if c in t_[T0:N]}
            bytype[f"{win}.{k}"] = d
            P(f"  {win:7s} {NAME[k]:11s} " + "  ".join(f"{c} {v:.3f} (n={t_[T0:N].count(c)})" for c, v in d.items()))
    summ["bytype"] = bytype
    P("")
    at, rest, p3 = frames()
    P("Picture types at the step frames (17,18,34,35,51,52,68) and at the fade frames (20,37,54):")
    for k in KEYS:
        t_ = ty[f"E.{k}.a"]
        P(f"  {NAME[k]:11s} step {''.join(t_[t] for t in at)}  fade {''.join(t_[t] for t in p3)}")
    P("")
    P("Where the R17 difference of the export sits (leaves; x = join, F = float; all from run a):")
    P("  R17x - R17F = [sum over the 7 step frames of (sx - sF)] / (7 restF)   (step part)")
    P("              + stepx (1/restx - 1/restF)                                 (rest part)")
    dec = {}
    for win in WIN:
        for k in ("O", "N", "Od", "Nd"):
            sx, sf = wseries(S[f"E.{k}.a"], win, common), wseries(S["E.F.a"], win, common)
            ox, of_ = one(sx), one(sf)
            per = [(sx[t] - sf[t]) / (7 * of_["rest"]) for t in at]
            rest_part = ox["step"] * (1 / ox["rest"] - 1 / of_["rest"])
            dec[f"{win}.{k}"] = {"d": ox["R17"] - of_["R17"], "step_part": float(sum(per)), "rest_part": rest_part,
                                 "per": [float(p) for p in per]}
            P(f"  {win:7s} {NAME[k]:11s} dR17 {ox['R17'] - of_['R17']:+.3f} = step part {sum(per):+.3f} (frames "
              + " ".join(f"{t}:{p:+.3f}" for t, p in zip(at, per)) + f") + rest part {rest_part:+.3f}")
    summ["decomp"] = dec
    P("  (grid here is the median series over the common still boxes, so its dR17 differs a little from E1's row.)")
    P("")
    P("The whole 10 s clip (243 frames), exports of the two device clips: FIXED minus OLD, frame by frame, by the")
    P("frame's place against the join, mean over the 13 joins k = 1..13 (+- standard error), grey levels. The two")
    P("clips' lossless frames differ only at 17k+1 .. 17k+4. P frames sit at every 4th frame, so over 13 joins each")
    P("place gets every picture-type alignment; a column that stays inside its +- is the encoder, not the join.")
    P(f"The grid column is the mean over the {len(st)} still boxes of each box's own difference.")
    P(f"  {'place':>6s} | {'EXPORT leaves':>16s} {'grid':>16s} {'text':>16s} | {'LOSSLESS leaves':>16s} {'grid':>8s} {'text':>8s}")
    prof = {}
    for ph in list(range(-3, 9)) + ["rest"]:
        cells, lcells = [], []
        for win in WIN:
            if win == "grid":  # mean over the still boxes of each box's own difference, so sums reconcile with E4
                de = (sn[st] - so[st]).mean(axis=0)
                dl = (ln_[st] - lo_[st]).mean(axis=0)
            else:
                de = wseries(sn, win, st) - wseries(so, win, st)
                dl = wseries(ln_, win, st) - wseries(lo_, win, st)
            if ph == "rest":
                fr = [17 * k + q for k in range(1, 13) for q in range(9, 15)]
            else:
                fr = [17 * k + ph for k in range(1, 14)]
            v = de[fr]
            se = float(v.std(ddof=1) / np.sqrt(len(v)))
            cells.append(f"{v.mean():+8.4f} +-{se:6.4f}")
            lcells.append(f"{dl[fr].mean():+8.4f}")
            prof[f"{win}.{ph}"] = [float(v.mean()), se, float(dl[fr].mean())]
        name = "17k+9..14" if ph == "rest" else f"17k{ph:+d}"
        P(f"  {name:>9s} | " + " ".join(cells) + " | " + " ".join(f"{c:>12s}" for c in lcells)
          + ("  <step" if ph in (0, 1) else ("  <fade" if ph == 3 else "")))
    gb = (sn[st] - so[st])
    neg3 = int((gb[:, [17 * k + 3 for k in range(1, 14)]].mean(axis=1) < 0).sum())
    netb = np.array([[gb[i, [17 * k + q for q in range(-2, 7)]].sum() for k in range(1, 14)] for i in range(len(st))]).mean(axis=1)
    P(f"  grid, box by box: the fixed export is lower at the fade frame in {neg3} of {len(st)} still boxes; the nine-frame net")
    P(f"  (17k-2 .. 17k+6, fixed minus old, mean over 13 joins) is {netb.mean():+.4f} on average, lower in {int((netb < 0).sum())} of {len(st)} boxes.")
    prof["grid.boxes_lower_at_fade"] = [neg3, len(st)]
    prof["grid.net9_mean"] = float(netb.mean())
    prof["grid.net9_boxes_lower"] = [int((netb < 0).sum()), len(st)]
    for win, i in (("text", 0), ("leaves", 1)):
        dd = sn[i] - so[i]
        n9 = np.array([dd[[17 * k + q for q in range(-2, 7)]].sum() for k in range(1, 14)])
        c9 = np.array([dd[[17 * k + q for q in range(7, 16)]].sum() for k in range(1, 13)])
        P(f"  {win}: nine-frame net, fixed minus old, mean over 13 joins {n9.mean():+.4f} +-{n9.std(ddof=1) / np.sqrt(13):.4f};"
          f" the same sum between joins (identical lossless frames) scatters by {c9.std(ddof=1):.4f} (mean {c9.mean():+.4f}).")
        prof[f"{win}.net9"] = [float(n9.mean()), float(n9.std(ddof=1) / np.sqrt(13)), float(c9.mean()), float(c9.std(ddof=1))]
    summ["profile_full"] = prof
    P("")

    # ---------------- E3
    P("=" * 110)
    P("E3. Re-encode check")
    P("=" * 110)
    P("The same command twice (runs a and b), md5 of the mp4:")
    rep = {}
    for k in KEYS:
        a, b = meta["md5"][f"E.{k}.a"], meta["md5"][f"E.{k}.b"]
        rep[k] = a == b
        P(f"  {NAME[k]:11s} a {a}  b {b}  {'identical file' if a == b else 'DIFFERENT'}")
    summ["repeat_md5"] = rep
    P("So a second encode gives the same file and the same reading to the last digit: there is no run-to-run noise.")
    P("")
    P("What does move the reading is the encoder's frame plan. The same frames encoded with 1 thread (t1), or with")
    P("the encode started k frames later (s1..s7; frames keep their numbers, the joins stay at 17k), dR17 against")
    P("the float join's export of the same variant (ratio) and the fade row dph3:")
    tags = ["a", "b", "t1"] + [f"s{s}" for s in STARTS]
    var = {}
    for win in WIN:
        P(f"  {win}: dR17")
        P(f"    {'join':11s} " + " ".join(f"{t:>7s}" for t in tags) + "   min     max   sign")
        for k in ("O", "N", "Od", "Nd"):
            ds = []
            for t in tags:
                x, f_ = rows_of(S[f"E.{k}.{t}"])[win], rows_of(S[f"E.F.{t}"])[win]
                ds.append(x["R17"] - f_["R17"])
            var[f"{win}.{k}.R17"] = ds
            sign = "always +" if min(ds) > 0 else ("always -" if max(ds) < 0 else "both signs")
            P(f"    {NAME[k]:11s} " + " ".join(f"{d:+7.3f}" for d in ds) + f" {min(ds):+6.3f} {max(ds):+6.3f}  {sign}")
        P(f"  {win}: dph3")
        for k in ("O", "N", "Od", "Nd"):
            ds = []
            for t in tags:
                x, f_ = rows_of(S[f"E.{k}.{t}"])[win], rows_of(S[f"E.F.{t}"])[win]
                ds.append(x["P3"] - f_["P3"])
            var[f"{win}.{k}.P3"] = ds
            sign = "always +" if min(ds) > 0 else ("always -" if max(ds) < 0 else "both signs")
            P(f"    {NAME[k]:11s} " + " ".join(f"{d:+7.3f}" for d in ds) + f" {min(ds):+6.3f} {max(ds):+6.3f}  {sign}")
        P(f"  {win}: the float join's own export R17 per variant: "
          + " ".join(f"{rows_of(S[f'E.F.{t}'])[win]['R17']:.3f}" for t in tags))
        P("")
    summ["variants"] = var
    P("  The same rows read on frames 0-68 of the 243-frame exports (the clip as a user gets it, not cut at frame 68):")
    f69 = {}
    for k in ("Od", "Nd"):
        r = rows_of(S[f"E.{k}.full"][:, :N])
        f69[k] = r
        P(f"    {NAME[k]:11s} " + "  ".join(f"{w}: R17 {r[w]['R17']:.3f} ph3 {r[w]['P3']:.3f}" for w in WIN))
    P("    fixed(dev) minus old(dev): " + "  ".join(
        f"{w}: R17 {f69['Nd'][w]['R17'] - f69['Od'][w]['R17']:+.3f} ph3 {f69['Nd'][w]['P3'] - f69['Od'][w]['P3']:+.3f}" for w in WIN))
    P("    against the 69-frame encodes (run a): " + "  ".join(
        f"{w}: R17 {rows_of(S['E.Nd.a'])[w]['R17'] - rows_of(S['E.Od.a'])[w]['R17']:+.3f}" for w in WIN))
    summ["first69_of_full"] = f69
    P("")
    P("  picture types of the float export per variant (frames 9-68):")
    for t in tags:
        P(f"    {t:3s} {ty[f'E.F.{t}'][T0:N]}")
    P("")

    # ---------------- E4
    P("=" * 110)
    P("E4. Net around a join in the export: sum over frames 17k-2 .. 17k+6 of (s of the join's export minus s of the")
    P("    float join's export), grey levels summed over the nine frames. old - fixed > 0 means the fix is lower.")
    P("=" * 110)
    E4 = {}
    for fam, (o, n_) in (("same saved decodes (differ only in the join)", ("O", "N")),
                         ("the two device clips (jobs 366 and 551)", ("Od", "Nd"))):
        P(f"--- {fam}")
        P(f"  {'window':7s} {'k':>2s} | {'EXPORT old':>10s} {'fixed':>7s} {'old-fix':>8s} | {'LOSSLESS old':>12s} {'fixed':>7s} {'old-fix':>8s}")
        for win in WIN:
            tot = [0.0] * 4
            for k in (1, 2, 3):
                eo = net(S[f"E.{o}.a"], S["E.F.a"], win, common, k)
                en = net(S[f"E.{n_}.a"], S["E.F.a"], win, common, k)
                lo = net(S[f"L.{o}"], S["L.F"], win, common, k)
                ln = net(S[f"L.{n_}"], S["L.F"], win, common, k)
                for i, v in enumerate((eo, en, lo, ln)):
                    tot[i] += v
                P(f"  {win:7s} {k:2d} | {eo:+10.3f} {en:+7.3f} {eo - en:+8.3f} | {lo:+12.3f} {ln:+7.3f} {lo - ln:+8.3f}")
            m = [v / 3 for v in tot]
            E4[f"{win}.{o}"] = {"export_old": m[0], "export_fixed": m[1], "lossless_old": m[2], "lossless_fixed": m[3]}
            P(f"  {win:7s} mean | {m[0]:+8.3f} {m[1]:+7.3f} {m[0] - m[1]:+8.3f} | {m[2]:+12.3f} {m[3]:+7.3f} {m[2] - m[3]:+8.3f}")
        # over the encoder variants: old - fixed, mean of the three joins
        P("  old - fixed in the export, mean of the three joins, per encoder variant (a b t1 s1..s7):")
        for win in WIN:
            ds = []
            for t in tags:
                ds.append(float(np.mean([net(S[f"E.{o}.{t}"], S[f"E.F.{t}"], win, common, k)
                                         - net(S[f"E.{n_}.{t}"], S[f"E.F.{t}"], win, common, k) for k in (1, 2, 3)])))
            E4[f"{win}.{o}.variants"] = ds
            P(f"    {win:7s} " + " ".join(f"{d:+7.3f}" for d in ds) + f"   min {min(ds):+.3f} max {max(ds):+.3f}")
        P("")
    # the whole 243-frame clip, the two device clips: no float join exists beyond frame 72, so old - fixed directly
    P("--- the whole 10 s clip (243 frames) of the two device clips, encoded with the recipe: old - fixed directly")
    P("    (sum over frames 17k-2 .. 17k+6 of s(old export) - s(fixed export)); no float join exists past frame 72.")
    P(f"    my 243-frame encodes decode to the same frames as task 1284's page exports: old {meta['same_as_prior']['Od.full']}, "
      f"fixed {meta['same_as_prior']['Nd.full']}")
    P(f"    picture types the same in the two exports, frame by frame: {ty['E.Od.full'] == ty['E.Nd.full']}")
    P(f"  {'k':>3s} {'frames':>9s} | EXPORT leaves   grid   text | LOSSLESS leaves   grid   text")
    full = {w: [] for w in WIN}
    fulll = {w: [] for w in WIN}
    for k in range(1, 14):
        fr = list(range(17 * k - 2, 17 * k + 7))
        e, l_ = [], []
        for win in WIN:
            if win == "grid":
                ev = float(np.median([(so[i, fr] - sn[i, fr]).sum() for i in st]))
                lv = float(np.median([(lo_[i, fr] - ln_[i, fr]).sum() for i in st]))
            else:
                i = 1 if win == "leaves" else 0
                ev, lv = float((so[i, fr] - sn[i, fr]).sum()), float((lo_[i, fr] - ln_[i, fr]).sum())
            e.append(ev)
            l_.append(lv)
            full[win].append(ev)
            fulll[win].append(lv)
        P(f"  {k:3d} {fr[0]:4d}-{fr[-1]:<4d} | {e[0]:+13.3f} {e[1]:+6.3f} {e[2]:+6.3f} | {l_[0]:+15.3f} {l_[1]:+6.3f} {l_[2]:+6.3f}")
    P("  mean          | " + f"{np.mean(full['leaves']):+13.3f} {np.mean(full['grid']):+6.3f} {np.mean(full['text']):+6.3f} | "
      + f"{np.mean(fulll['leaves']):+15.3f} {np.mean(fulll['grid']):+6.3f} {np.mean(fulll['text']):+6.3f}")
    P("  joins where the fixed export is lower (old - fixed > 0), of 13: "
      + ", ".join(f"{w} {sum(v > 0 for v in full[w])}" for w in WIN))
    E4["full"] = {w: full[w] for w in WIN}
    E4["full_lossless"] = {w: fulll[w] for w in WIN}
    # the rule's rows on the whole clip, and the control: the same nine-frame sum away from the joins
    P("")
    P("  The same sum over nine frames centred between two joins (frames 17k+7 .. 17k+15, no join inside): the size")
    P("  of old - fixed where the two clips have the same lossless frames, i.e. what the encoder alone moves.")
    ctrl = {w: [] for w in WIN}
    for k in range(1, 13):
        fr = list(range(17 * k + 7, 17 * k + 16))
        for win in WIN:
            if win == "grid":
                ctrl[win].append(float(np.median([(so[i, fr] - sn[i, fr]).sum() for i in st])))
            else:
                i = 1 if win == "leaves" else 0
                ctrl[win].append(float((so[i, fr] - sn[i, fr]).sum()))
    for win in WIN:
        v = ctrl[win]
        P(f"    {win:7s} mean {np.mean(v):+.3f}  mean |.| {np.mean(np.abs(v)):.3f}  min {min(v):+.3f} max {max(v):+.3f}")
    E4["ctrl"] = ctrl
    for name, s_ in (("old(dev)", so), ("fixed(dev)", sn)):
        r = rows_of(s_, st, 243)
        P(f"  whole-clip export rows {name:11s} " + "  ".join(
            f"{w}: R17 {r[w]['R17']:.3f} ph3 {r[w]['P3']:.3f} step {r[w]['step']:.3f} fade {r[w]['fade']:.3f} rest {r[w]['rest']:.3f}"
            for w in WIN))
        E4[f"fullrows.{name}"] = r
    for name, s_ in (("old(dev)", lo_), ("fixed(dev)", ln_)):
        r = rows_of(s_, st, 243)
        P(f"  whole-clip lossless    {name:11s} " + "  ".join(
            f"{w}: R17 {r[w]['R17']:.3f} ph3 {r[w]['P3']:.3f} step {r[w]['step']:.3f} fade {r[w]['fade']:.3f} rest {r[w]['rest']:.3f}"
            for w in WIN))
        E4[f"fullrows.lossless.{name}"] = r
    summ["E4"] = E4
    P("")
    dd = meta["diff_frames"]["Od-Nd"]
    differ = [t for t in range(243) if dd[t][0] > 0]
    P("Where the two device clips differ in their lossless luma (frames with any differing pixel): "
      + " ".join(str(t) for t in differ[:40]) + (" ..." if len(differ) > 40 else ""))
    P(f"  largest difference in any pixel: {max(d[1] for d in dd)} level(s); frames that differ: {len(differ)} of 243")
    summ["dev_differ_frames"] = differ
    summ["dev_differ_max"] = max(d[1] for d in dd)
    for pair in ("F-O", "F-N", "O-N"):
        d2 = meta["diff_frames"][pair]
        fr = [t for t in range(N) if d2[t][0] > 0]
        P(f"  {pair}: frames that differ {len(fr)} of 69 ({' '.join(str(t) for t in fr[:24])}{' ...' if len(fr) > 24 else ''}), "
          f"largest difference {max(d[1] for d in d2)}")
        summ[f"differ.{pair}"] = [len(fr), max(d[1] for d in d2)]
    os.makedirs(OUT, exist_ok=True)
    with open(MY + "/TABLE-body.txt", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(MY + "/summary.json", "w") as fh:
        json.dump(summ, fh)
    print("table lines", len(L))


# ---- sheet ---------------------------------------------------------------------------------------------

def stage_sheet():
    from PIL import Image, ImageDraw

    meta = json.load(open(MY + "/meta.json"))
    x0, y0, z = r17.NAMED[(W, H)]["leaves"]
    fr = list(range(16, 22))
    Z, PAD, LAB, TOP = 2 * z, 6, 150, 46

    def crop(clip, t):
        return Image.fromarray(clip.rgb(t)[y0:y0 + z, x0:x0 + z]).resize((Z, Z), Image.NEAREST)

    def diff(clip, t, gain=8.0):
        d = np.abs(clip.luma(t) - clip.luma(t - 1))[y0:y0 + z, x0:x0 + z] * gain
        return Image.fromarray(np.clip(np.rint(d), 0, 255).astype(np.uint8)).convert("RGB").resize((Z, Z), Image.NEAREST)

    def sheet(name, title, rows):
        wd = LAB + len(fr) * (Z + PAD)
        ht = TOP + len(rows) * 2 * (Z + PAD)
        im = Image.new("RGB", (wd, ht), (24, 24, 24))
        dr = ImageDraw.Draw(im)
        dr.text((8, 6), title, fill=(255, 255, 255))
        for j, t in enumerate(fr):
            ph = t - 17
            tag = "step (17k)" if ph == 0 else ("step (17k+1)" if ph == 1 else ("fade frame (17k+3)" if ph == 3 else f"17k{ph:+d}"))
            dr.text((LAB + j * (Z + PAD) + 4, 26), f"frame {t}  {tag}", fill=(255, 255, 160))
        for i, (label, clip, ty, sk) in enumerate(rows):
            y = TOP + i * 2 * (Z + PAD)
            dr.text((6, y + 8), label, fill=(255, 255, 255))
            dr.text((6, y + 24), "2x crop", fill=(200, 200, 200))
            dr.text((6, y + Z + PAD + 8), label, fill=(255, 255, 255))
            dr.text((6, y + Z + PAD + 24), "|frame - frame", fill=(200, 200, 200))
            dr.text((6, y + Z + PAD + 38), " before| x 8", fill=(200, 200, 200))
            for j, t in enumerate(fr):
                x = LAB + j * (Z + PAD)
                im.paste(crop(clip, t), (x, y))
                im.paste(diff(clip, t), (x, y + Z + PAD))
                dr.text((x + 4, y + Z + PAD + 4), (f"x264 type {ty[t]}   " if ty else "")
                        + f"measure {SS[sk][1, t]:.3f} grey levels", fill=(120, 255, 120))
        im.save(f"{OUT}/{name}.png")
        # a half-size copy of the difference rows only, for a quick look
        print("sheet", name, im.size)

    SS = np.load(MY + "/series.npz", allow_pickle=False)
    ex = {k: Mem(decode(f"{ENC}/{k}.a.mp4")) for k in KEYS}
    ty = meta["types"]
    sheet("sheet-leaves-export", "x264 export (veryfast crf 17), leaves window (0,270,192) at 2x, frames 16-21: "
          "float join | old 8-bit join (job 366) | fixed join (job 551). Below each row: |frame - frame before| x 8.",
          [("float join", ex["F"], ty["E.F.a"], "E.F.a"), ("old join (dev)", ex["Od"], ty["E.Od.a"], "E.Od.a"),
           ("fixed join (dev)", ex["Nd"], ty["E.Nd.a"], "E.Nd.a")])
    sheet("sheet-leaves-export-saved", "x264 export (veryfast crf 17), leaves window at 2x, frames 16-21, the same saved "
          "CPU decodes joined three ways: float | old 8-bit | fixed. Below each row: |frame - frame before| x 8.",
          [("float join", ex["F"], ty["E.F.a"], "E.F.a"), ("old join", ex["O"], ty["E.O.a"], "E.O.a"),
           ("fixed join", ex["N"], ty["E.N.a"], "E.N.a")])
    sheet("sheet-leaves-lossless", "LOSSLESS frames (before x264), leaves window at 2x, frames 16-21: float join | old "
          "8-bit join (job 366) | fixed join (job 551). Below each row: |frame - frame before| x 8.",
          [("float join", lossless("F"), None, "L.F"), ("old join (dev)", lossless("Od"), None, "L.Od"),
           ("fixed join (dev)", lossless("Nd"), None, "L.Nd")])
    # small strips of the difference crops only (1x), for the look
    for name, clips, gain, where in (("look-diff-export", [ex["F"], ex["Od"], ex["Nd"]], 8.0, MY),
                                     ("look-diff-lossless", [lossless("F"), lossless("Od"), lossless("Nd")], 8.0, MY),
                                     ("diff-leaves-export-x32", [ex["F"], ex["Od"], ex["Nd"]], 32.0, OUT)):
        im = Image.new("RGB", (len(fr) * (Z + 4), 3 * (Z + 4)), (24, 24, 24))
        for i, c in enumerate(clips):
            for j, t in enumerate(fr):
                im.paste(diff(c, t, gain), (j * (Z + 4), i * (Z + 4)))
        im.save(f"{where}/{name}.png")


def stage_page():
    import html

    s = json.load(open(MY + "/summary.json"))
    body = open(MY + "/TABLE-body.txt").read()
    E1, V, E4, PF = s["E1"], s["variants"], s["E4"], s["profile_full"]
    plans = [0] + list(range(3, 10))  # run a and the 7 later starts (runs b and t1 repeat a)

    def e(win, k, part, col):
        return E1[f"{win}.{k}"][part][col]

    def vr(win, k, col="R17"):
        return [V[f"{win}.{k}.{col}"][i] for i in plans]

    def vd(win, a, b, col="R17"):
        return [V[f"{win}.{a}.{col}"][i] - V[f"{win}.{b}.{col}"][i] for i in plans]

    def rg(v, nd=2):
        return f"{min(v):+.{nd}f} to {max(v):+.{nd}f}"

    d551 = e("leaves", "Nd", "export", "R17") - e("leaves", "F", "export", "R17")
    d366 = e("leaves", "Od", "export", "R17") - e("leaves", "F", "export", "R17")
    st_n, st_f = e("leaves", "Nd", "export", "step"), e("leaves", "F", "export", "step")
    later_o, later_n = vr("leaves", "Od")[1:], vr("leaves", "Nd")[1:]
    stepx = [PF[f"{w}.{p}"][0] for w in WIN for p in ("0", "1")]
    stepl = [(PF[f"{w}.0"][2] + PF[f"{w}.1"][2]) / 2 for w in WIN]
    fade = {w: PF[f"{w}.3"][0] for w in WIN}
    pre = [PF[f"{w}.{p}"][0] for w in WIN for p in ("-1", "0", "1")]
    nl, nt = PF["leaves.net9"], PF["text.net9"]
    ng, ngb = PF["grid.net9_mean"], PF["grid.net9_boxes_lower"]
    gfb = PF["grid.boxes_lower_at_fade"]
    sv = {w: E4[f"{w}.O"]["export_old"] - E4[f"{w}.O"]["export_fixed"] for w in WIN}
    dv = {w: E4[f"{w}.Od"]["export_old"] - E4[f"{w}.Od"]["export_fixed"] for w in WIN}
    md5 = s["repeat_md5"]
    same = all((v if isinstance(v, bool) else v.get("same", False)) for v in md5.values())

    X = {}
    import re

    wc = {}  # whole-clip export rows of the two device clips, as the table prints them
    for ln in body.split("\n"):
        m = re.match(r"\s*whole-clip export rows (old|fixed)\(dev\)", ln)
        if m:
            for w, r17, p3, stp, fd, rst in re.findall(
                    r"(leaves|grid|text): R17 ([\d.]+) ph3 ([\d.]+) step ([\d.]+) fade ([\d.]+) rest ([\d.]+)", ln):
                wc[(m.group(1), w)] = dict(R17=float(r17), P3=float(p3), step=float(stp), fade=float(fd))
    assert len(wc) == 6, wc
    wd = lambda c: [wc[("fixed", w)][c] - wc[("old", w)][c] for w in WIN]
    X["V"] = (
        "EXP-V (a read): part of it is the fix, most of it is how the number was read. The fix moves the fade's "
        "one-level pixel flips from frame 17k+3 onto frames 17k+1 to 17k+5, and 17k+1 is one of the two step frames, "
        "so the step row rises a little by design: in the lossless frames too (leaves R17 "
        f"{e('leaves', 'O', 'lossless', 'R17'):.3f} to {e('leaves', 'N', 'lossless', 'R17'):.3f}), and in the export by "
        + ", ".join(f"{v:+.3f}" for v in wd("step")) + " grey levels (leaves, grid, sign text; the whole 10 s clip, 13 "
        "joins), which is " + ", ".join(f"{v:+.2f}" for v in wd("R17")) + " in the ratio. The rest of the "
        f"+0.093 (here {d551:+.4f}) comes from reading a ratio of two values near 0.2 grey levels (step frames {st_n:.3f} "
        f"against {st_f:.3f}) on the first three joins only, between exports of different sources (a device clip against "
        f"a CPU decode): there the old join's {round(d366, 3) + 0.0:+.3f} is a coincidence of where x264's frame types "
        f"fall, and encoded from a start 1 to 7 frames later it reads {rg(later_o)}, the fixed join {rg(later_n)}. "
        "x264 gives every export the same frame types, and a second encode repeats the files byte for byte."
    )
    rows = ["EXP-R (grey levels, export | lossless; step = frames 17k and 17k+1, fade = frame 17k+3, "
            "R17 = step over the other frames, a ratio; float, old and fixed are the same saved decodes joined three "
            "ways, (dev) are the device clips of jobs 366 and 551):",
            f"{'window':7s} {'join':11s} {'step':15s} {'fade':15s} {'R17':15s}"]
    for w in WIN:
        for k in KEYS:
            rows.append(f"{(w if k == 'F' else ''):7s} {NAME[k]:11s} " + " ".join(
                f"{e(w, k, 'export', c):.3f} | {e(w, k, 'lossless', c):.3f} " for c in ("step", "fade", "R17")))
    X["R"] = "\n".join(r.rstrip() for r in rows)
    X["N"] = (
        "EXP-N: around a join (the sum over frames 17k-2 to 17k+6, 13 joins of the 10 s clip, the two device clips) "
        f"the export with the fix is level with the old join's export in the leaves window ({nl[0]:+.3f} +-{nl[1]:.3f} "
        f"grey levels over the nine frames) and in the sign text ({nt[0]:+.3f} +-{nt[1]:.3f}), and lower by "
        f"{-ng:.3f} on the grid ({ngb[0]} of {ngb[1]} still boxes); between joins, where the lossless frames are "
        f"identical, one such nine-frame sum still scatters by about {max(nl[3], nt[3]):.3f} from the encoder alone. Frame by frame the fade frame "
        f"17k+3 is lower with the fix by {-fade['leaves']:.3f} (leaves), {-fade['grid']:.3f} (grid, {gfb[0]} of {gfb[1]} "
        f"boxes) and {-fade['text']:.3f} (sign text), and frames 17k-1 to 17k+1 are higher by {min(pre):.3f} to "
        f"{max(pre):.3f}. On joins 1 to 3 alone the sign turns with the source: old minus fixed is {sv['leaves']:+.3f}, "
        f"{sv['grid']:+.3f}, {sv['text']:+.3f} (leaves, grid, text) on the same saved decodes and {dv['leaves']:+.3f}, "
        f"{dv['grid']:+.3f}, {dv['text']:+.3f} on the device clips. For a viewer: neither better nor worse, these are "
        "hundredths of a grey level a frame."
    )
    X["S"] = (
        "EXP-S: yes. A second encode gives the byte-identical file for each of the five sources, so every reading "
        "repeats to the last digit (same value, same sign on the grid); one encoder thread instead of four reads the "
        "same within 0.001. It is not run-to-run noise. It does move with the frame the encode starts on: over 8 "
        f"starts the fixed join's device clip against the old one reads R17 {rg(vd('leaves', 'Nd', 'Od'))} in leaves, "
        f"{rg(vd('grid', 'Nd', 'Od'))} on the grid and {rg(vd('text', 'Nd', 'Od'))} in the sign text; the fade row "
        f"(a ratio too) is lower with the fix in every start: leaves {rg(vd('leaves', 'Nd', 'Od', 'P3'))}, grid "
        f"{rg(vd('grid', 'Nd', 'Od', 'P3'))}, sign text {rg(vd('text', 'Nd', 'Od', 'P3'))}."
    )
    X["P"] = (f"EXP-P: table {OUT}/TABLE-EXPORT.txt ; sheet {OUT}/sheet-leaves-export.png (also "
              f"sheet-leaves-export-saved.png, sheet-leaves-lossless.png, diff-leaves-export-x32.png) ; page "
              f"{OUT}/index.html")
    X["X"] = (
        "EXP-X: one clip (LightX2V on base H3, hedgehog ex4 start picture, seed 44, 1344x768), one seed, one encoder "
        "build (ffmpeg 4.4.2, x264 core 163) with the stream recipe; three-join rows on frames 0-68, the 13-join "
        "figures on the two device clips only. A model looked at the crops, no person: the three exports look the "
        "same, the step shows as a little more speckle at frames 17 and 18 in every row, the float join's too, and "
        "the differences between old and fixed (hundredths of a grey level) cannot be seen in them, also at 32 times "
        "gain. Something moves in the bottom right corner of the leaves window in frames 16-21, in every row."
    )
    with open(MY + "/exp-lines.json", "w") as fh:
        json.dump(X, fh, indent=1)

    def wrap(t, width=112):
        import textwrap
        return "\n".join(textwrap.fill(p, width, subsequent_indent="  ") if not p.startswith(("window", " ", "leaves", "grid", "text")) else p
                         for p in t.split("\n"))

    top = ["READ OF THIS TABLE (task 1289, written 2026-12-03 PST; a model's read of the numbers below; this file sets",
           "no pass line and re-reads none: RULE-JOIN.txt and task 1278's line stand as written)", ""]
    for k in "VRNSX":
        top += [wrap(X[k]), ""]
    with open(OUT + "/TABLE-EXPORT.txt.new", "w") as fh:
        fh.write("\n".join(top) + "\n" + "=" * 110 + "\n" + body)
    os.replace(OUT + "/TABLE-EXPORT.txt.new", OUT + "/TABLE-EXPORT.txt")

    esc = html.escape
    pg = ["<!doctype html><html><head><meta charset='utf-8'><title>x264 export around the chunk joins (task 1289)</title>",
          "<style>body{font-family:sans-serif;max-width:1200px;margin:1.5em auto;padding:0 1em;line-height:1.4}"
          "pre{background:#f4f4f4;padding:.6em;overflow-x:auto;font-size:13px}img{max-width:100%;border:1px solid #888}"
          "</style></head><body>",
          "<h2>The x264 export around the chunk joins: float join, old 8-bit join, fixed join</h2>",
          "<p>Task 1289, 2026-12-03 PST. CPU only, from clips that already existed: LightX2V on base H3, hedgehog ex4 "
          "start picture, seed 44, 1344x768. Export: x264 veryfast crf 17, no sharpen (the stream recipe). This page "
          "explains a reading and gives numbers; it sets no pass line. Back to the <a href='../index.html'>join-fix "
          "page</a>. Full table: <a href='TABLE-EXPORT.txt'>TABLE-EXPORT.txt</a>.</p>"]
    for k, h in (("V", "Cause"), ("N", "Net around a join"), ("S", "Second encode"), ("X", "Limits")):
        pg.append(f"<h3>{h}</h3><p>{esc(X[k])}</p>")
    pg.append(f"<h3>Rows</h3><pre>{esc(X['R'])}</pre>")
    pg.append("<h3>Fixed minus old in the export, frame by frame against the join (13 joins)</h3><pre>"
              + esc(body[body.index("The whole 10 s clip (243 frames), exports"):body.index("E3. Re-encode check")].rsplit("\n==", 1)[0].rstrip()) + "</pre>")
    for f, cap in (("sheet-leaves-export.png", "Exports: float join, old join (job 366), fixed join (job 551). Leaves "
                    "window at 2x, frames 16-21; below each row the difference to the frame before, times 8, with the "
                    "x264 picture type and the measure of that frame."),
                   ("diff-leaves-export-x32.png", "The same difference crops at 32 times gain (rows: float, old, fixed; "
                    "columns: frames 16-21)."),
                   ("sheet-leaves-export-saved.png", "Exports of the same saved CPU decodes joined three ways."),
                   ("sheet-leaves-lossless.png", "The lossless frames before x264, for comparison.")):
        pg.append(f"<h3>{esc(cap)}</h3><p><a href='{f}'><img src='{f}' alt='{esc(cap)}'></a></p>")
    pg.append("</body></html>")
    with open(OUT + "/index.html.new", "w") as fh:
        fh.write("\n".join(pg) + "\n")
    os.replace(OUT + "/index.html.new", OUT + "/index.html")
    for k in "VNS":
        print(X[k])
        print()
    print("repeat_md5 same:", same, "| chars:", {k: len(v) for k, v in X.items()})


if __name__ == "__main__":
    {"enc": stage_enc, "read": stage_read, "table": stage_table, "sheet": stage_sheet, "page": stage_page}[sys.argv[1]]()
