#!/usr/bin/env python3
"""measure1216.py: the join measures of chain4/RULE.txt (task #1216) on a chain of four 243-frame 1344x768 clips.

  read NAME OUT.json (--yuv K1.yuv K2.yuv K3.yuv K4.yuv [--pin] | --mp4 CHAIN.mp4)   the measures, series in OUT.npz
  compare A.json B.json                                 the rule's (a)-(e), A = LightX2V, B = h3-10eros
  stills NAME OUTDIR --yuv ... [--pin]                  per join a sheet of frames and window crops; the windows sheet
  diffvid NAME OUTDIR --yuv ... [--pin] [--whole]       per join: colour over the x8 frame difference, 4x slow
  export OUT.mp4 --yuv ... --pin                        the pinned frames through the served encode (export1216.sh's)
  plot OUT.png A.json [B.json ...]                      mean luma, frame change, window flicker; joins marked

--pin: serving's frame-0 pin done here as sulphur ltx_server/h3.py pin_first_frame does it (frame 0 = the start picture
through its BT.601 conversion, frames 1..7 take the difference over on a cosine fade). The picture is the clip's
<clip>.start.png, the one the render was started from. Luma only for every measure. Run through harness/bin/fasth3-cpu.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import argparse
import json
import math
import subprocess
import sys

import numpy as np

W, H, N, FPS = 1344, 768, 243, 24
FB = W * H * 3 // 2
WIN = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192)}        # the rule's two windows: x, y, side
ALLWIN = dict(WIN, centre=(576, 288, 192))                             # centre: not in the rule, for the look
SHARP_AT = (0, 24, 120, 242)
REF = "/home/smarton/fasth3/data/t1216/frames/ex4-first.png"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
M601 = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
O601 = np.array([16.0, 128.0, 128.0])
PIN_HANDOFF_FRAMES = 8
X264 = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-r", "24"]


def yuv420p_frame(rgb):
    """h3.py _yuv420p_frame: (H, W, 3) uint8 RGB -> one yuv420p planar frame, BT.601 limited, chroma the 2x2 mean."""
    yuv = np.asarray(rgb, dtype=np.float64) @ M601.T + O601
    y, cb, cr = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    h, w = y.shape

    def sub(c):
        return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    planes = [np.clip(np.rint(c), 0, 255).astype(np.uint8).ravel() for c in (y, sub(cb), sub(cr))]
    return np.concatenate(planes).reshape(h * 3 // 2, w)


def pin_first_frame(v, rgb):
    """h3.py pin_first_frame for yuv420p planar uint8 (T, H*3//2, W)."""
    frame = yuv420p_frame(rgb)
    res = frame.astype(np.float32) - v[0].astype(np.float32)
    v[0] = frame
    for i in range(1, min(PIN_HANDOFF_FRAMES, v.shape[0])):
        x = v[i].astype(np.float32) + 0.5 * (1.0 + math.cos(math.pi * i / PIN_HANDOFF_FRAMES)) * res
        v[i] = np.clip(np.rint(x), 0, 255)
    return v


def clips_yuv(paths, pin):
    from PIL import Image
    for p in paths:
        v = np.fromfile(p, dtype=np.uint8)
        if v.size != N * FB:
            sys.exit(f"{p}: {v.size} bytes, not {N} frames of {W}x{H} yuv420p")
        v = v.reshape(N, H * 3 // 2, W)
        if pin:
            v = pin_first_frame(v, np.asarray(Image.open(p[:-4] + ".start.png").convert("RGB"), dtype=np.uint8))
        yield v


def clips_mp4(path, n=4):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p",
                          "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    for _ in range(n):
        b = p.stdout.read(N * FB)
        if len(b) != N * FB:
            sys.exit(f"{path}: fewer than {n} clips of {N} frames")
        yield np.frombuffer(b, np.uint8).reshape(N, H * 3 // 2, W)
    if p.stdout.read(1):
        sys.exit(f"{path}: more than {n * N} frames")
    p.wait()


def clips_of(a):
    return clips_mp4(a.mp4) if a.mp4 else clips_yuv(a.yuv, a.pin)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def ref_lap():
    from PIL import Image
    rgb = np.asarray(Image.open(REF).convert("RGB"), dtype=np.float64)
    return lap(np.rint(rgb @ M601[0] + 16.0).astype(np.float32))


def read(a):
    ml, d, wd, sharp = [], [], {w: [] for w in ALLWIN}, []
    prev = prevg = None
    nclips = 0
    for v in clips_of(a):
        nclips += 1
        sh = {}
        for n in range(N):
            y = v[n, :H].astype(np.float32)
            ml.append(float(y.mean(dtype=np.float64)))
            g = y.reshape(H // 4, 4, W // 4, 4).mean((1, 3))
            if prev is not None:
                d.append(float(np.abs(g - prevg).mean()))
                s = y - prev
                s -= s.mean()                               # the frame's mean step removed (method.py's static)
                for name, (x0, y0, q) in ALLWIN.items():
                    wd[name].append(float(np.abs(s[y0:y0 + q, x0:x0 + q]).mean()))
            if n in SHARP_AT:
                sh[n] = lap(y)
            prev, prevg = y, g
        sharp.append(sh)
    ml, d = np.array(ml), np.array(d)                       # d[i]: frame i -> i+1 over the whole chain
    wd = {k: np.array(x) for k, x in wd.items()}
    ref = ref_lap()
    out = {"name": a.name, "source": a.mp4 or a.yuv, "pin": bool(a.pin), "clips": nclips, "frames": len(ml),
           "sharp_ref": ref, "joins": [], "clip": []}
    flash = []
    for n in range(len(ml)):
        nb = np.concatenate([ml[max(0, n - 4):n], ml[n + 1:n + 5]])
        if abs(ml[n] - np.median(nb)) >= 3.0:
            flash.append(n)
    out["flash_frames"] = [[n // N + 1, n % N, round(float(ml[n] - np.median(np.concatenate(
        [ml[max(0, n - 4):n], ml[n + 1:n + 5]]))), 2)] for n in flash]           # clip, frame, levels off
    for k in range(nclips):
        s = k * N
        out["clip"].append({
            "clip": k + 1, "mean_luma": round(float(ml[s:s + N].mean()), 3),
            "first8": round(float(ml[s:s + 8].mean()), 3), "last8": round(float(ml[s + N - 8:s + N].mean()), 3),
            "drift": round(float(ml[s + N - 8:s + N].mean() - ml[:8].mean()), 3),
            "flashes": sum(1 for n in flash if s <= n < s + N),
            "change_median": round(float(np.median(d[s:s + N - 1])), 4),
            "static": {w: round(float(wd[w][s + 24:s + N - 1].mean()), 4) for w in ALLWIN},      # frames 24..242
            "static_first24": {w: round(float(wd[w][s:s + 24].mean()), 4) for w in ALLWIN},      # not in the rule
            "sharp_share": {str(n): round(sharp[k][n] / ref, 4) for n in SHARP_AT}})
    for k in range(1, nclips):
        b = k * N                                           # chain index of clip k+1's frame 0
        inside = np.concatenate([d[b - N:b - 1], d[b:b + N - 1]])
        med = float(np.median(inside))
        out["joins"].append({
            "join": f"{k}>{k + 1}", "change": round(float(d[b - 1]), 4), "inside_median": round(med, 4),
            "ratio": round(float(d[b - 1]) / med, 3),
            "after_ratio": [round(float(x) / med, 2) for x in d[b:b + 8]],      # frames 0>1 .. 7>8 of the new clip
            "brightness_step": round(float(ml[b:b + 8].mean() - ml[b - 8:b].mean()), 3),
            "step_at_join": round(float(ml[b] - ml[b - 1]), 3),
            "flashes_within_8": [[n // N + 1, n % N] for n in flash if b - 8 <= n < b + 8],
            "static_at_join": {w: round(float(wd[w][b - 1]), 4) for w in ALLWIN},
            "static_after_over_before": {w: round(float(wd[w][b:b + 24].mean() / wd[w][b - 25:b - 1].mean()), 3)
                                         for w in ALLWIN}})
    c = out["clip"]
    out["static_growth"] = {w: round(c[-1]["static"][w] / c[0]["static"][w], 3) for w in ALLWIN}
    out["sharp_decay"] = round(c[-1]["sharp_share"]["120"] / c[0]["sharp_share"]["120"], 3)
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez(a.out[:-5] + ".npz", ml=ml, d=d, **{"w_" + k.replace(" ", "_"): x for k, x in wd.items()})
    show(out)


def show(o):
    print(f"== {o['name']} ({'pinned' if o['pin'] else 'as rendered'}; {o['clips']} clips, {o['frames']} frames)")
    for j in o["joins"]:
        print(f" join {j['join']}: change {j['change']} / inside median {j['inside_median']} = {j['ratio']}; next 8 "
              f"{j['after_ratio']}; brightness step {j['brightness_step']} (frame to frame {j['step_at_join']}); "
              f"flashes within 8: {j['flashes_within_8'] or 'none'}; static at join {j['static_at_join']}; "
              f"static 24 after / 24 before {j['static_after_over_before']}")
    for c in o["clip"]:
        print(f" clip {c['clip']}: luma {c['mean_luma']} first8 {c['first8']} last8 {c['last8']} drift {c['drift']}; "
              f"flashes {c['flashes']}; static {c['static']} (first 24: {c['static_first24']}); sharp {c['sharp_share']}")
    print(f" static growth clip 4 / clip 1: {o['static_growth']}; sharpness decay: {o['sharp_decay']}; "
          f"flash frames (clip, frame, levels): {o['flash_frames'] or 'none'}")


def compare(a):
    A, B = json.load(open(a.files[0])), json.load(open(a.files[1]))
    hit = []
    over = 0
    for ja, jb in zip(A["joins"], B["joins"]):
        ra, rb = ja["ratio"], jb["ratio"]
        if ra > 1.5 and rb < 1.5:
            hit.append(f"(a) join {ja['join']}: join change {ra} against {rb}")
        over += ra >= 1.5 * rb
        sa, sb = abs(ja["brightness_step"]), abs(jb["brightness_step"])
        if sa >= 2.0 and sa >= 2 * sb:
            hit.append(f"(b) join {ja['join']}: brightness step {ja['brightness_step']} against {jb['brightness_step']}")
        if ja["flashes_within_8"] and not jb["flashes_within_8"]:
            hit.append(f"(c) join {ja['join']}: flash at {ja['flashes_within_8']}, none in B")
    if over >= 2:
        hit.append(f"(a) join change 1.5 times B's or more at {over} of {len(A['joins'])} joins")
    for w in WIN:
        ga, gb = A["static_growth"][w], B["static_growth"][w]
        if ga >= 1.5 and gb < 1.25:
            hit.append(f"(d) static flicker growth in '{w}': {ga} against {gb}")
    if A["sharp_decay"] < 0.6 and B["sharp_decay"] >= 0.8:
        hit.append(f"(e) sharpness decay {A['sharp_decay']} against {B['sharp_decay']}")
    print(f"A = {A['name']}, B = {B['name']}")
    print("join   | change A | change B | step A | step B | flash A | flash B")
    for ja, jb in zip(A["joins"], B["joins"]):
        print(f"{ja['join']:6} | {ja['ratio']:8} | {jb['ratio']:8} | {ja['brightness_step']:6} | {jb['brightness_step']:6} | "
              f"{len(ja['flashes_within_8']):7} | {len(jb['flashes_within_8']):7}")
    print("clip | drift A | drift B | sign A | sign B | leaves A | leaves B | sharp120 A | sharp120 B")
    for ca, cb in zip(A["clip"], B["clip"]):
        print(f"{ca['clip']:4} | {ca['drift']:7} | {cb['drift']:7} | {ca['static']['sign text']:6} | "
              f"{cb['static']['sign text']:6} | {ca['static']['leaves']:8} | {cb['static']['leaves']:8} | "
              f"{ca['sharp_share']['120']:10} | {cb['sharp_share']['120']:10}")
    print(f"static growth A {A['static_growth']} B {B['static_growth']}; sharpness decay A {A['sharp_decay']} B "
          f"{B['sharp_decay']}")
    print("rule: " + ("A worse than B at the joins by the numbers: " + "; ".join(hit) if hit
                      else "no difference at the joins by the numbers"))


def to_rgb(f):
    """One yuv420p frame -> (H, W, 3) uint8, BT.601 limited, chroma repeated."""
    y = (f[:H].astype(np.float32) - 16.0) * 1.164383
    u = np.repeat(np.repeat(f[H:H + H // 4].reshape(H // 2, W // 2), 2, 0), 2, 1).astype(np.float32) - 128.0
    v = np.repeat(np.repeat(f[H + H // 4:].reshape(H // 2, W // 2), 2, 0), 2, 1).astype(np.float32) - 128.0
    rgb = np.stack([y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u], -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def ends(a):
    """Per clip: frames 0..24, frame 120 and frames 218..242 (copies)."""
    return [{**{n: v[n].copy() for n in range(25)}, 120: v[120].copy(), **{n: v[n].copy() for n in range(218, N)}}
            for v in clips_of(a)]


def stills(a):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(FONT, 20)
    E = ends(a)
    os.makedirs(a.out, exist_ok=True)
    tw, th, q = 448, 256, 384
    for k in range(1, len(E)):
        cols = [(k, n) for n in (238, 240, 242)] + [(k + 1, n) for n in (0, 1, 2, 4, 8, 12)]
        sheet = Image.new("RGB", (tw * len(cols), 28 + th + len(ALLWIN) * (q + 28)), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for i, (c, n) in enumerate(cols):
            im = Image.fromarray(to_rgb(E[c - 1][n]))
            dr.text((i * tw + 6, 3), f"clip {c} frame {n}", fill=(255, 255, 255), font=font)
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (i * tw, 28))
            for r, (w, (x0, y0, s)) in enumerate(ALLWIN.items()):
                top = 28 + th + r * (q + 28)
                dr.text((i * tw + 6, top + 3), w, fill=(200, 200, 200), font=font)
                sheet.paste(im.crop((x0, y0, x0 + s, y0 + s)).resize((q, q), Image.NEAREST), (i * tw + 32, top + 28))
        p = f"{a.out}/{a.name}-join{k}.png"
        sheet.save(p)
        print(p)
    sheet = Image.new("RGB", (tw * 3, (th + 28) * len(E)), (24, 24, 24))      # are the two windows static?
    dr = ImageDraw.Draw(sheet)
    for k, e in enumerate(E):
        for i, n in enumerate((24, 120, 242)):
            im = Image.fromarray(to_rgb(e[n]))
            d2 = ImageDraw.Draw(im)
            for x0, y0, s in WIN.values():
                d2.rectangle((x0, y0, x0 + s - 1, y0 + s - 1), outline=(255, 0, 0), width=4)
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (i * tw, k * (th + 28) + 28))
            dr.text((i * tw + 6, k * (th + 28) + 3), f"clip {k + 1} frame {n}", fill=(255, 255, 255), font=font)
    p = f"{a.out}/{a.name}-windows.png"
    sheet.save(p)
    print(p)


def diffvid(a):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(FONT, 28)
    os.makedirs(a.out, exist_ok=True)

    def writer(path, rate):
        return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W}x{2 * H}", "-r", str(rate), "-i", "-", "-an", "-c:v", "libx264", "-preset",
                                 "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)

    def frame(f, prev, label):
        top = Image.fromarray(to_rgb(f))
        ImageDraw.Draw(top).text((12, 8), label, fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        dd = np.zeros((H, W), np.uint8) if prev is None else np.clip(
            np.abs(f[:H].astype(np.int16) - prev[:H].astype(np.int16)) * 8, 0, 255).astype(np.uint8)
        return np.concatenate([np.asarray(top), np.repeat(dd[..., None], 3, -1)], 0).tobytes()

    if a.whole:
        p = f"{a.out}/{a.name}-chain-diff.mp4"
        w, prev = writer(p, 24), None
        for k, v in enumerate(clips_of(a)):
            for n in range(N):
                w.stdin.write(frame(v[n], prev, f"clip {k + 1} frame {n}"))
                prev = v[n]
        w.stdin.close()
        w.wait()
        print(p)
        return
    E = ends(a)
    for k in range(1, len(E)):
        p = f"{a.out}/{a.name}-join{k}-diff-slow4x.mp4"
        w, prev = writer(p, 6), None
        for c, n in [(k, n) for n in range(218, N)] + [(k + 1, n) for n in range(25)]:
            w.stdin.write(frame(E[c - 1][n], prev, f"clip {c} frame {n}"))
            prev = E[c - 1][n]
        w.stdin.close()
        w.wait()
        print(p)


def export(a):
    d, parts = os.path.dirname(a.out), []
    for k, v in enumerate(clips_of(a)):
        m = f"{a.out[:-4]}-k{k + 1}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                        f"{W}x{H}", "-r", "24", "-i", "-"] + X264 + [m], input=v.tobytes(), check=True)
        parts.append(m)
    lst = a.out[:-4] + ".txt"
    open(lst, "w").write("".join(f"file '{m}'\n" for m in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", a.out],
                   stdin=subprocess.DEVNULL, check=True)
    print(a.out, d)


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(18, 14), sharex=True)
    for f in a.files:
        o, z = json.load(open(f)), np.load(f[:-5] + ".npz")
        lab = o["name"] + (" pinned" if o["pin"] else "")
        ax[0].plot(z["ml"], label=lab, lw=0.9)
        ax[1].semilogy(z["d"], label=lab, lw=0.9)
        ax[2].plot(z["w_sign_text"], label=lab, lw=0.9)
        ax[3].plot(z["w_leaves"], label=lab, lw=0.9)
    for x, t in zip(ax, ("mean luma (grey levels)", "frame change on 336x192 grey", "static flicker, window 'sign text'",
                         "static flicker, window 'leaves'")):
        x.set_ylabel(t)
        x.legend(loc="upper right")
        for k in (1, 2, 3):
            x.axvline(k * N - 0.5, color="k", ls=":", lw=0.8)
    ax[3].set_xlabel("frame of the chain (dotted: joins)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=80)
    print(a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["read", "compare", "stills", "diffvid", "export", "plot"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--yuv", nargs="+")
    ap.add_argument("--mp4")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--whole", action="store_true")
    a = ap.parse_args()
    if a.mode in ("read", "stills", "diffvid"):
        a.name, a.out = a.args
    elif a.mode in ("export", "plot"):
        a.out, a.files = a.args[0], a.args[1:]
    else:
        a.files = a.args
    {"read": read, "compare": compare, "stills": stills, "diffvid": diffvid, "export": export, "plot": plot}[a.mode](a)


if __name__ == "__main__":
    main()
