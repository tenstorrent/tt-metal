#!/usr/bin/env python3
"""Task 1254: the reads RULE-VAE17 names, from the decodes vae17.py saved. No decode runs here.

  fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B read1254.py <stage> [<stage> ...]
Stages (each needs vae17.py's stage of the same name finished):
  S    the static clip's round trip, the four joins of its saved decodes, and the real clip as it is (R.in)
  R7   the real clip from its frame 7 on: input against round trip, old step (phases 10, 11) and new (0, 1)
  R    the real clip whole: input against round trip
  L    job 366's latents: the device's frames, the authors' decode, the device's 8-bit join, the four joins

Each stage writes rows-<stage>.txt and its strips to PRIV and read-<stage>.json to OUT. The measure is
tt-project/t1250/read17.py's, imported. Exports are x264 veryfast crf 17 yuv420p 24 fps from the lossless
frames, decoded back and measured the same way.
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r17 = _load("read17", os.path.join(HERE, "..", "t1250", "read17.py"))
v17 = _load("vae17", os.path.join(HERE, "vae17.py"))
OUT = v17.OUT
PRIV = "/home/smarton/fasth3/private/flicker-17/vae"
SMALL, BIG = (448, 256), (1344, 768)
FFMPEG = "/usr/bin/ffmpeg"
AT_L, P3_L = (17, 18, 34, 35, 51, 52, 68), (20, 37, 54)
TAIL_WEIGHTS = {"J1": [0.0] * 5, "J2": [1.0] * 5, "J3": [5 / 6, 4 / 6, 3 / 6, 2 / 6, 1 / 6]}
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


class Mem:
    """A clip in memory: RGB uint8 [T, H, W, 3]."""

    def __init__(self, rgb):
        self.a, self.n = rgb, rgb.shape[0]

    def luma(self, t):
        return self.a[t].astype(np.float32) @ LUMA

    def rgb(self, t):
        return self.a[t]


class Cut:
    """Frames start .. start+n-1 of another clip."""

    def __init__(self, clip, n, start=0, yuv=None):
        self.c, self.n, self.s, self.yuv = clip, n, start, yuv

    def luma(self, t):
        return self.c.luma(t + self.s)

    def rgb(self, t):
        return self.c.rgb(t + self.s)


def yuv_clip(path, n=69):
    return Cut(r17.Clip(path, BIG), n, 0, path)


# ---- the measure ---------------------------------------------------------------------------------------

def all_boxes(size):
    return [r17.NAMED[size]["text"], r17.NAMED[size]["leaves"]] + r17.grid_boxes(size)


def measure(clip, size, t0):
    s, skip, det = r17.series_all(clip, all_boxes(size))
    rows = []
    for i in range(s.shape[0]):
        _, rest, _ = r17.ratio(s[i], 17, t0)
        if not rest > 0:
            rows.append(None)
            continue
        b = r17.read_box(s[i], skip[i], det[i], t0)
        b["excess"] = round(b["at"] - b["rest"], 4)
        b["verdict"] = r17.verdict(b) if b["still"] else "moving"
        rows.append(b)
    still = [i for i in range(2, len(rows)) if rows[i] and rows[i]["still"]]
    grid = {"n_still": len(still), "n": len(rows) - 2, "still": still}
    if still:
        for k in ("R13", "R15", "R17", "R19", "rest", "at", "excess"):
            grid[k] = round(float(np.median([rows[i][k] for i in still])), 4)
        grid["prof17"] = [round(float(np.median([rows[i]["prof17"][p] for i in still])), 3) for p in range(17)]
        grid["verdict"] = r17.verdict(grid)
        grid["counts"] = {v: sum(rows[i]["verdict"] == v for i in still) for v in ("shows it", "weak", "does not")}
    return {"n": clip.n, "t0": t0, "text": rows[0], "leaves": rows[1], "grid": grid, "boxes": rows, "s": s}


def fmt_box(name, b):
    if b is None:
        return f"  {name:<7} no change at all in this window"
    p = b["prof17"]
    return (f"  {name:<7} at {b['at']:.3f} rest {b['rest']:.3f} excess {b['excess']:+.3f} (n_at {b['n_at']})  "
            f"R17 {b['R17']:.2f}  controls 13/15/19 {b['R13']:.2f} {b['R15']:.2f} {b['R19']:.2f}  {b['verdict']}"
            f"  | phase 3 {p[3]:.2f}, 5 {p[5]:.2f}, 9 {p[9]:.2f}, 13 {p[13]:.2f}")


def block(name, m):
    out = [f"{name}   frames {m['n']}, t0 {m['t0']}", fmt_box("text", m["text"]), fmt_box("leaves", m["leaves"])]
    g = m["grid"]
    if "R17" in g:
        c, p = g["counts"], g["prof17"]
        out.append(f"  grid    median of the {g['n_still']} still boxes of {g['n']}: rest {g['rest']:.3f} excess "
                   f"{g['excess']:+.3f}  R17 {g['R17']:.2f}  controls 13/15/19 {g['R13']:.2f} {g['R15']:.2f} "
                   f"{g['R19']:.2f}  {g['verdict']}  | boxes: shows it {c['shows it']}, weak {c['weak']}, does not "
                   f"{c['does not']}  | phase 3 {p[3]:.2f}, 5 {p[5]:.2f}, 9 {p[9]:.2f}, 13 {p[13]:.2f}")
    else:
        out.append(f"  grid    no still box of {g['n']}")
    for w in ("text", "leaves"):
        if m[w]:
            out.append(f"  profile by t mod 17, {w:<6} " + " ".join(f"{x:.2f}" for x in m[w]["prof17"]))
    return "\n".join(out)


def export(clip, size, name, slot="a"):
    """The served stream's recipe from the lossless frames; returns the decoded-back clip."""
    os.makedirs(os.path.join(OUT, "export"), exist_ok=True)
    mp4 = os.path.join(OUT, "export", name + ".mp4")
    tmp = os.path.join(OUT, f"tmp-export-{slot}.yuv")
    w, h = size
    head = [FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-framerate", "24", "-s", f"{w}x{h}"]
    enc = ["-frames:v", str(clip.n), "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
           "-threads", "4", mp4]
    if getattr(clip, "yuv", None):
        subprocess.run(head + ["-pix_fmt", "yuv420p", "-i", clip.yuv] + enc, check=True, stdin=subprocess.DEVNULL)
    else:
        raw = b"".join(np.ascontiguousarray(clip.rgb(t)).tobytes() for t in range(clip.n))
        subprocess.run(head + ["-pix_fmt", "rgb24", "-i", "pipe:0"] + enc, check=True, input=raw)
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "yuv420p", tmp],
                   check=True, stdin=subprocess.DEVNULL)
    back = r17.Clip(tmp, size)
    assert back.n == clip.n, (back.n, clip.n)
    return back


def both(name, clip, size, t0, text, store, slot="a"):
    """Measure a clip on its lossless frames and on its export; returns the lossless measure."""
    m = measure(clip, size, t0)
    e = measure(export(clip, size, name, slot), size, t0)
    text.append(block(f"{name}  lossless", m))
    text.append(block(f"{name}  export", e))
    share = []
    for w in ("text", "leaves", "grid"):
        if m[w] and e[w] and "R17" in m[w] and "R17" in e[w]:
            share.append(f"{w} R17 {e[w]['R17'] - m[w]['R17']:+.2f}, excess {e[w]['excess'] - m[w]['excess']:+.3f}, "
                         f"rest {e[w]['rest'] - m[w]['rest']:+.3f}")
    text.append(f"  export share of {name} (export - lossless): " + "; ".join(share) + "\n")
    store[name] = {"lossless": m, "export": e}
    return m


# ---- strips --------------------------------------------------------------------------------------------

def tile(a, t=192):
    return Image.fromarray(a).convert("RGB").resize((t, t), Image.NEAREST)


def look(clip, size, name, starts=(13, 30), marks=(0, 1), marks2=(), gain=8):
    """read17.look's layout: the sign-text window in colour, |change into the frame| x gain under it."""
    x, y, z = r17.NAMED[size]["text"]
    t_px = 192
    sheet = Image.new("RGB", (t_px * 10, (t_px * 2 + 16) * len(starts)))
    dr = ImageDraw.Draw(sheet)
    for bi, st in enumerate(starts):
        y0 = bi * (t_px * 2 + 16)
        for i in range(10):
            t = st + i
            d = clip.luma(t)[y:y + z, x:x + z] - clip.luma(t - 1)[y:y + z, x:x + z]
            d = np.abs(d - d.mean())
            sheet.paste(tile(clip.rgb(t)[y:y + z, x:x + z]), (i * t_px, y0 + 16))
            sheet.paste(tile(np.clip(d * gain, 0, 255).astype(np.uint8)), (i * t_px, y0 + 16 + t_px))
            m1, m2 = t % 17 in marks, t % 17 in marks2
            dr.text((i * t_px + 2, y0 + 2), f"frame {t}  s={float(d.mean()):.2f}" + (" <" if m1 else " o" if m2 else ""),
                    fill=(255, 255, 0) if m1 else (0, 255, 255) if m2 else (255, 255, 255))
    path = os.path.join(PRIV, f"look-{name}.png")
    sheet.save(path)
    return path


def diff_strip(a, b, size, name, labels, starts=(13, 30)):
    """The text window: a, b, |a - b| x 8 and x 32 of luma."""
    x, y, z = r17.NAMED[size]["text"]
    t_px = 192
    sheet = Image.new("RGB", (t_px * 10, (t_px * 4 + 16) * len(starts)))
    dr = ImageDraw.Draw(sheet)
    for bi, st in enumerate(starts):
        y0 = bi * (t_px * 4 + 16)
        for i in range(10):
            t = st + i
            d = np.abs(a.luma(t)[y:y + z, x:x + z] - b.luma(t)[y:y + z, x:x + z])
            sheet.paste(tile(a.rgb(t)[y:y + z, x:x + z]), (i * t_px, y0 + 16))
            sheet.paste(tile(b.rgb(t)[y:y + z, x:x + z]), (i * t_px, y0 + 16 + t_px))
            sheet.paste(tile(np.clip(d * 8, 0, 255).astype(np.uint8)), (i * t_px, y0 + 16 + 2 * t_px))
            sheet.paste(tile(np.clip(d * 32, 0, 255).astype(np.uint8)), (i * t_px, y0 + 16 + 3 * t_px))
            mark = t % 17 in (0, 1)
            dr.text((i * t_px + 2, y0 + 2), f"frame {t}  D={float(d.mean()):.2f}" + (" <" if mark else ""),
                    fill=(255, 255, 0) if mark else (255, 255, 255))
    dr.text((2, 20), f"rows: {labels[0]}, {labels[1]}, |difference| x 8, x 32", fill=(255, 255, 0))
    path = os.path.join(PRIV, f"diff-{name}.png")
    sheet.save(path)
    return path


# ---- differences between two clips -----------------------------------------------------------------------

def stand_out(values):
    m = float(np.median(values))
    return m, [i for i, v in enumerate(values) if v >= 1.30 * m and v - m >= 0.10]


def diff_read(a, b, n, size, name, text, store, map_png=False):
    boxes = all_boxes(size)
    psnr, whole, per, acc = [], [], np.zeros((len(boxes), n)), 0.0
    for t in range(n):
        d = a.luma(t).astype(np.float64) - b.luma(t)
        ad = np.abs(d)
        acc = acc + ad
        psnr.append(float(10 * np.log10(255.0 ** 2 / max(float((d * d).mean()), 1e-12))))
        whole.append(float(ad.mean()))
        for i, (x, y, z) in enumerate(boxes):
            per[i, t] = ad[y:y + z, x:x + z].mean()
    by_phase = [float(np.mean([whole[t] for t in range(n) if t % 17 == p])) for p in range(17)]
    med_p, out_p = stand_out(by_phase)
    box_mean = per[2:].mean(axis=1)
    med_b, out_b = stand_out(list(box_mean))
    worst = int(np.argmin(psnr))
    miss = []
    if min(psnr) < 30:
        miss.append(f"PSNR under 30 dB (frame {worst})")
    for i, w in ((0, "text"), (1, "leaves")):
        if per[i].max() > 2.0:
            miss.append(f"D over 2.0 in the {w} window (frame {int(per[i].argmax())}: {per[i].max():.2f})")
    text.append(
        f"{name}   frames 0-{n - 1}\n"
        f"  PSNR of luma per frame: lowest {min(psnr):.2f} dB (frame {worst}), median {np.median(psnr):.2f}, highest "
        f"{max(psnr):.2f}\n"
        f"  D = mean |difference| in grey levels: whole frame {np.mean(whole):.3f}, text window {per[0].mean():.3f}, "
        f"leaves window {per[1].mean():.3f}\n"
        f"  first-pass miss: {'; '.join(miss) if miss else 'none'}\n"
        f"  D by t mod 17 (whole frame): " + " ".join(f"{v:.3f}" for v in by_phase) + f"\n"
        f"    median phase {med_p:.3f}; phases that stand out: {out_p if out_p else 'none'}\n"
        f"  D by box (7x4 grid, row by row): " + " ".join(f"{v:.2f}" for v in box_mean) + f"\n"
        f"    median box {med_b:.3f}; boxes that stand out: {out_b if out_b else 'none'}\n"
        f"  D per frame (whole frame): " + " ".join(f"{v:.2f}" for v in whole) + "\n")
    store[name] = {"psnr": psnr, "whole": whole, "per_box": per, "by_phase": by_phase, "phases_out": out_p,
                   "boxes_out": out_b, "miss": miss}
    if map_png:
        mean = acc / n
        img = Image.fromarray(np.clip(mean * 32, 0, 255).astype(np.uint8))
        img.save(os.path.join(PRIV, f"map-{name}-x32.png"))
        img.resize((size[0] // 2, size[1] // 2), Image.BILINEAR).save(os.path.join(PRIV, f"map-{name}-x32-half.png"))
        text.append(f"  map of the mean |difference| over frames 0-{n - 1}, x 32: map-{name}-x32.png\n")


def pair(na, ma, nb, mb, text, store):
    """RULE-VAE17 section 5: does arm a change the step, or add at 17k+3, against arm b (t0 9, frames 0-68)."""
    rows = {}
    common = [i for i in ma["grid"]["still"] if i in mb["grid"]["still"]]
    for w, idx in (("text", [0]), ("leaves", [1]), ("grid", common)):
        a, b = ma[w], mb[w]
        if not a or not b or "R17" not in a or "R17" not in b or not idx:
            continue
        ds = lambda t: float(np.median([ma["s"][i][t] - mb["s"][i][t] for i in idx]))
        d_r = a["R17"] - b["R17"]
        sign = sum((ds(t) > 0) == (d_r > 0) and ds(t) != 0 for t in AT_L)
        d_p = a["prof17"][3] - b["prof17"][3]
        up3 = sum(ds(t) > 0 for t in P3_L)
        rows[w] = {"R17a": a["R17"], "R17b": b["R17"], "dR17": round(d_r, 3), "sign": sign, "P3a": a["prof17"][3],
                   "P3b": b["prof17"][3], "dP3": round(d_p, 3), "up3": up3}
    if any(abs(r["dR17"]) >= 0.15 and r["sign"] >= 6 for r in rows.values()):
        step = "changes the step"
    elif all(abs(r["dR17"]) < 0.05 for r in rows.values()):
        step = "same step"
    else:
        step = "weak"
    if any(r["dP3"] >= 0.15 and r["up3"] == 3 for r in rows.values()):
        p3 = "adds at 17k+3"
    elif all(r["dP3"] < 0.05 for r in rows.values()):
        p3 = "does not add at 17k+3"
    else:
        p3 = "weak"
    out = [f"{na} against {nb}: the step: {step}; the 17k+3 phase: {p3}"]
    for w, r in rows.items():
        out.append(f"  {w:<7} R17 {r['R17a']:.2f} against {r['R17b']:.2f} ({r['dR17']:+.2f}; s differs that way on "
                   f"{r['sign']} of 7 frames)   phase 3 {r['P3a']:.2f} against {r['P3b']:.2f} ({r['dP3']:+.2f}; "
                   f"s higher on {r['up3']} of 3 frames)")
    text.append("\n".join(out) + "\n")
    store[f"pair {na} / {nb}"] = {"rows": rows, "step": step, "p3": p3}


# ---- joining the saved single decodes again ----------------------------------------------------------------

def decodes(stage):
    folder = os.path.join(OUT, stage, "dec")
    for name in json.load(open(os.path.join(folder, "calls.json"))):
        yield torch.from_numpy(np.load(os.path.join(folder, name), allow_pickle=False))


def join_float(stage, how):
    """The clip joined from its single decodes, in decoder-output space. J0 is the authors' join."""
    chunks, overlap = [], None
    for clip in decodes(stage):
        head, tail = clip[:, :, 3:20].clone(), clip[:, :, 23:28]
        if overlap is not None:
            if how == "J0":
                positions = torch.arange(5, dtype=head.dtype)
                wa, wb = (1 - positions / 5).view(1, 1, 5, 1, 1), (positions / 5).view(1, 1, 5, 1, 1)
                head[:, :, :5] = overlap * wa + head[:, :, :5] * wb
            else:
                wa = torch.tensor(TAIL_WEIGHTS[how], dtype=head.dtype).view(1, 1, 5, 1, 1)
                head[:, :, :5] = overlap * wa + head[:, :, :5] * (1 - wa)
        chunks.append(head)
        overlap = tail
    chunks.append(overlap)
    return torch.cat(chunks, dim=2)


def join_device(stage):
    """The device's join: each decode to 8-bit YUV first, then its cross-fade of 8-bit planes."""
    planes, overlap = [[], [], []], None
    pos = np.arange(5, dtype=np.float32)
    fade_out, fade_in = 1.0 - pos / 5, pos / 5
    for clip in decodes(stage):
        head = [p.copy() for p in v17.bt601(v17.to_unit(clip[:, :, 3:20]))]
        tail = v17.bt601(v17.to_unit(clip[:, :, 23:28]))
        if overlap is not None:
            for c in range(3):
                for k in range(5):
                    a = np.multiply(overlap[c][k], fade_out[k], dtype=np.float32)
                    b = np.multiply(head[c][k], fade_in[k], dtype=np.float32)
                    head[c][k] = np.clip(np.rint(a + b), 0, 255).astype(np.uint8)
        for c in range(3):
            planes[c].append(head[c])
        overlap = tail
    return [np.concatenate(planes[c] + [overlap[c]]) for c in range(3)]


def to_u8(video):
    return torch.round(v17.to_unit(video)[0] * 255).to(torch.uint8).permute(1, 2, 3, 0).numpy()


def join_lines(base, ms, text):
    out = ["Joins against J0 (R17 lower by 0.15 or more in text and leaves = 'a join change helps'):"]
    for name, m in ms.items():
        d = {w: m[w]["R17"] - base[w]["R17"] for w in ("text", "leaves") if m[w] and base[w]}
        helps = len(d) == 2 and all(v <= -0.15 for v in d.values())
        out.append(f"  {name}: " + ", ".join(f"{w} R17 {m[w]['R17']:.2f} ({v:+.2f}), excess {m[w]['excess']:+.3f} "
                                             f"({m[w]['excess'] - base[w]['excess']:+.3f})" for w, v in d.items())
                   + f"  -> {'helps' if helps else 'does not help'} (before the look)")
    text.append("\n".join(out) + "\n")


def finish(stage, text, store):
    os.makedirs(PRIV, exist_ok=True)
    body = "\n".join(text) + "\n"
    open(os.path.join(PRIV, f"rows-{stage}.txt"), "w").write(body)
    json.dump(store, open(os.path.join(OUT, f"read-{stage}.json"), "w"),
              default=lambda o: np.round(o, 4).tolist() if isinstance(o, np.ndarray) else float(o))
    print(body, flush=True)


def need(stage):
    if not os.path.exists(os.path.join(OUT, stage, "done")):
        raise SystemExit(f"stage {stage}: vae17.py has not finished it")


# ---- stages ------------------------------------------------------------------------------------------------

def stage_S():
    need("S")
    text, store = ["== S: the ex4 start picture x 124, round trip through the authors' VAE (448x256, t0 25) ==\n"], {}
    rt = r17.Clip(os.path.join(OUT, "S", "frames"), SMALL)
    calls = json.load(open(os.path.join(OUT, "S", "dec", "calls.json")))
    text.append(f"single decodes, in order: {' '.join(calls)}")
    rep = {k: max(int(np.abs(rt.rgb(t).astype(int) - rt.rgb(t + 17)).max()) for t in range(k, rt.n - 17))
           for k in (17, 34)}
    text.append(f"largest |frame t - frame t+17| (8 bit): {rep[17]} from frame 17 on, {rep[34]} from frame 34 on\n")
    ms = {}
    m_rt = both("S.rt", rt, SMALL, 25, text, store)
    look(rt, SMALL, "S.rt")
    for how in ("J0", "J1", "J2", "J3"):
        u8 = to_u8(join_float("S", how))
        if how == "J0":
            worst = max(int(np.abs(u8[t].astype(int) - rt.rgb(t)).max()) for t in range(rt.n))
            text.append(f"J0 (the authors' join, redone from the saved decodes) against the VAE's own frames: "
                        f"largest |difference| {worst} (8 bit)\n")
            continue
        clip = Mem(u8)
        ms[f"S.{how}"] = both(f"S.{how}", clip, SMALL, 25, text, store)
        look(clip, SMALL, f"S.{how}")
    join_lines(m_rt, ms, text)
    picture = np.asarray(Image.open(v17.PICTURE).convert("RGB"))
    diff_read(rt, Mem(np.broadcast_to(picture, (rt.n,) + picture.shape)), rt.n, SMALL, "S.rt against the picture",
              text, store)
    rin = r17.Clip(v17.REAL, SMALL)
    m_in = both("R.in", rin, SMALL, 25, text, store)
    look(rin, SMALL, "R.in")
    v = [m_rt[w]["verdict"] if m_rt[w] else "none" for w in ("text", "leaves")] + [m_rt["grid"].get("verdict", "none")]
    word = "yes" if all(x == "shows it" for x in v) else "no" if all(x == "does not" for x in v) else "weak"
    out = [f"V before the look: {word} (text: {v[0]}, leaves: {v[1]}, grid median: {v[2]})"]
    for w in ("text", "leaves", "grid"):
        if m_rt[w] and m_in[w] and "excess" in m_rt[w] and "excess" in m_in[w]:
            a, b = m_rt[w]["excess"], m_in[w]["excess"]
            share = a / b if b > 0 else float("nan")
            how_much = "all of it" if share >= 0.5 else "part of it" if share >= 0.1 else "a trace"
            out.append(f"  how much, {w}: excess S.rt {a:+.3f} beside R.in {b:+.3f} = {share:.2f} x -> {how_much}")
            side = [p for p in (3, 5, 9, 13) if m_rt[w]["prof17"][p] >= 1.15]
            out.append(f"  side phases of S.rt at 1.15 or more, {w}: {side if side else 'none'}")
    text.append("\n".join(out) + "\n")
    finish("S", text, store)


def r7_numbers(m, name, text, store):
    s, g = m["s"], m["grid"]["still"]
    out, rec = [f"{name}: old step (phases 10, 11) and new chunk starts (phases 0, 1), against the other phases"], {}
    for w, idx in (("text", [0]), ("leaves", [1]), ("grid", g)):
        vals = []
        for i in idx:
            ts = range(25, s.shape[1])
            rest7 = float(np.mean([s[i][t] for t in ts if t % 17 not in (0, 1, 10, 11)]))
            new = float(np.mean([s[i][t] for t in ts if t % 17 in (0, 1)]))
            old = float(np.mean([s[i][t] for t in ts if t % 17 in (10, 11)]))
            if rest7 > 0:
                vals.append((rest7, new / rest7, old / rest7))
        if vals:
            rest7, r_new, r_old = (float(np.median([v[k] for v in vals])) for k in range(3))
            still = m[w]["still"] if w != "grid" else True
            rec[w] = {"rest7": rest7, "Rnew": r_new, "Rold": r_old, "still": still}
            out.append(f"  {w:<7} rest7 {rest7:.3f}  Rnew {r_new:.2f}  Rold {r_old:.2f}" + ("" if still else "  (moving)"))
    text.append("\n".join(out) + "\n")
    store[f"r7 {name}"] = rec
    return rec


def stage_R7():
    need("R7")
    text, store = ["== R7: the authors' HyperFlow CPU clip from its frame 7 on (107 frames), round trip (t0 25) ==\n"], {}
    rin = Cut(r17.Clip(v17.REAL, SMALL), 107, 7)
    rt = r17.Clip(os.path.join(OUT, "R7", "frames"), SMALL)
    recs = {}
    for name, clip in (("R7.in", rin), ("R7.rt", rt)):
        recs[name] = r7_numbers(both(name, clip, SMALL, 25, text, store), name, text, store)
        look(clip, SMALL, name, starts=(13, 23, 30), marks2=(10, 11))
    for how in ("J1", "J2", "J3"):
        clip = Mem(to_u8(join_float("R7", how)))
        r7_numbers(both(f"R7.{how}", clip, SMALL, 25, text, store), f"R7.{how}", text, store)
        look(clip, SMALL, f"R7.{how}", starts=(13, 23, 30), marks2=(10, 11))
    new = [w for w in ("text", "leaves") if w in recs["R7.rt"] and recs["R7.rt"][w]["still"]
           and recs["R7.rt"][w]["Rnew"] >= 1.30 and recs["R7.in"][w]["Rnew"] < 1.15]
    text.append(f"R7 support before the look: the VAE makes a new step at its own chunk starts: "
                f"{'yes, in ' + ' and '.join(new) if new else 'no'}\n")
    diff_read(rt, rin, 107, SMALL, "R7.rt against R7.in", text, store)
    finish("R7", text, store)


def stage_R():
    need("R")
    text, store = ["== R: the authors' HyperFlow CPU clip whole (124 frames), round trip, chunks aligned (t0 25) ==\n"], {}
    rin = r17.Clip(v17.REAL, SMALL)
    rt = r17.Clip(os.path.join(OUT, "R", "frames"), SMALL)
    m_in = both("R.in", rin, SMALL, 25, text, store)
    m_rt = both("R.rt", rt, SMALL, 25, text, store)
    look(rt, SMALL, "R.rt")
    out = ["R support before the look ('the round trip adds' at 1.25 x or more):"]
    for w in ("text", "leaves", "grid"):
        if m_rt[w] and m_in[w] and "excess" in m_rt[w] and "excess" in m_in[w]:
            a, b = m_rt[w]["excess"], m_in[w]["excess"]
            share = a / b if b > 0 else float("nan")
            out.append(f"  {w}: excess round trip {a:+.3f} against input {b:+.3f} = {share:.2f} x -> "
                       f"{'adds' if share >= 1.25 else 'does not add'}")
    text.append("\n".join(out) + "\n")
    diff_read(rt, rin, 124, SMALL, "R.rt against R.in", text, store)
    finish("R", text, store)


def stage_L():
    need("L")
    text, store = ["== L: LightX2V blx04 job 366, latent frames 0-21, 1344x768, frames 0-68, t0 9 (7 samples at "
                   "17k, 17k+1; 3 at 17k+3: thin) ==\n"], {}
    w, h = BIG
    folder = os.path.join(OUT, "L")
    j0 = v17.bt601(v17.to_unit(join_float("L", "J0")))[0]
    own = np.memmap(os.path.join(folder, "cpu.yuv"), dtype=np.uint8, mode="r").reshape(j0.shape[0], -1)
    worst = int(np.abs(own[:, : w * h].reshape(j0.shape).astype(int) - j0).max())
    text.append(f"J0 (the authors' join, redone from the saved decodes) against the VAE's own frames, luma: largest "
                f"|difference| {worst} (8 bit)\n")
    del j0, own
    if not os.path.exists(os.path.join(folder, "join.yuv")):
        v17.write_yuv(join_device("L"), os.path.join(folder, "join.yuv"))
    for how in ("J1", "J2", "J3"):
        if not os.path.exists(os.path.join(folder, how + ".yuv")):
            v17.write_yuv(v17.bt601(v17.to_unit(join_float("L", how))), os.path.join(folder, how + ".yuv"))
    clips = {"L.dev": yuv_clip(v17.DEV_YUV), "L.cpu": yuv_clip(os.path.join(folder, "cpu.yuv")),
             "L.join": yuv_clip(os.path.join(folder, "join.yuv"))}
    for how in ("J1", "J2", "J3"):
        clips[f"L.{how}"] = yuv_clip(os.path.join(folder, how + ".yuv"))
    ms = {}
    for name, clip in clips.items():
        ms[name] = both(name, clip, BIG, 9, text, store)
        look(clip, BIG, name)
    for a, b in (("L.dev", "L.cpu"), ("L.join", "L.cpu"), ("L.dev", "L.join")):
        pair(a, ms[a], b, ms[b], text, store)
        diff_read(clips[a], clips[b], 69, BIG, f"{a} against {b}", text, store, map_png=True)
    diff_strip(clips["L.dev"], clips["L.cpu"], BIG, "L.dev-L.cpu", ("L.dev", "L.cpu"))
    join_lines(ms["L.cpu"], {k: ms[k] for k in ("L.J1", "L.J2", "L.J3")}, text)
    ea, eb = export(clips["L.dev"], BIG, "L.dev", "a"), export(clips["L.cpu"], BIG, "L.cpu", "b")
    diff_read(ea, eb, 69, BIG, "export of L.dev against export of L.cpu", text, store)
    finish("L", text, store)


def main():
    torch.set_num_threads(4)
    for s in sys.argv[1:]:
        {"S": stage_S, "R7": stage_R7, "R": stage_R, "L": stage_L}[s]()


if __name__ == "__main__":
    main()
