#!/usr/bin/env python3
"""read17.py: the still-pixel flicker step every 17 frames, read on base H3 clips already on disk.

FastH3 task 1250. The rule is /home/smarton/fasth3/private/flicker-17/RULE-17.txt (written before any
clip was opened); this script only applies it. The measure is task 1236's `series`
(tt-project/t1236/extra1236.py): s[t] = mean |frame t - frame t-1| inside a window, the window's mean
change taken off, in grey levels.

Run only through tt-project/harness/bin/fasth3-cpu (CPU only, no device):
  fasth3-cpu python3 -I -B read17.py rows  OUT.jsonl      every clip of CLIPS, one JSON line each
  fasth3-cpu python3 -I -B read17.py look  NAME OUTDIR    the colour strip, its difference strip and video
No ErosMax, Mystic or other variant clip is in CLIPS.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

D = "/home/smarton/fasth3/data"
PERIODS = (8, 13, 15, 17, 19)
STILL_MAX = 2.0  # grey levels: RULE-17.txt
NAMED = {  # RULE-17.txt: task 1236's two windows on the ex4 start picture
    (1344, 768): {"text": (1150, 300, 192), "leaves": (0, 270, 192)},
    (448, 256): {"text": (383, 100, 64), "leaves": (0, 90, 64)},
}


def clips():
    """(name, group, model, forwards, source, size, path, scene). Source names the task and blx04 job."""
    out = []
    lx = "LightX2V"
    hf = "HyperFlow"
    big, small = (1344, 768), (448, 256)
    # LightX2V 4 forwards on blx04, ltx-rt 51a4e808fa4c (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0)
    for m, kind in (("a", "start frame"), ("e", "first+last")):
        out.append((f"LX.{m}", "lightx2v", lx, 4, f"task 1205 blx04 job 366, {kind}", big,
                    f"{D}/t1205/out/lxh/lxh-ex4s-n243-f4-{m}-s44.yuv", "ex4"))
    for k in range(1, 5):
        out.append((f"LX.fl-chain.k{k}", "lightx2v", lx, 4, f"task 1203 blx04 job 371, first+last chain clip {k}", big,
                    f"{D}/t1203/out/lxhc/lxhc-ex4s-n243-f4-e-s44-k{k}.yuv", "ex4" if k == 1 else "chain"))
    for p in sorted(glob.glob(f"{D}/t1205/out/lxhc/lxhc-a-k?.yuv")):
        k = p[-5]
        out.append((f"LX.a-chain.k{k}", "lightx2v", lx, 4, f"task 1205 blx04 job 397, start-frame chain clip {k}", big,
                    p, "ex4" if k == "1" else "chain"))
    # tt-metal main (tree ef845e9eb28a), LightX2V 4 forwards, the same start noise as LX.a / LX.e
    for m, kind in (("a", "start frame"), ("e", "first+last")):
        out.append((f"MAIN.{m}", "main", lx, 4, f"task 1205 blx04 job 370, tt-metal main, {kind}", big,
                    f"{D}/t1205/out/mlx/frames/main-lx-ex4s-n243-f4-{m}-s44.yuv", "ex4"))
    # HyperFlow 8 forwards on blx04, ltx-rt 51a4e808fa4c
    for k in range(1, 9):
        p = f"{D}/t1216/out/hfhc/hfhc-ex4s-n243-f8-a-s44-k{k}.yuv"
        job = json.load(open(p[:-4] + ".json")).get("job", "?")
        out.append((f"HF.chain.k{k}", "hyperflow", hf, 8, f"task 1216 blx04 job {job}, start-frame chain clip {k}", big,
                    p, "ex4" if k == 1 else "chain"))
    # the authors' code on CPU (diffusers 0.40.0, torch CPU), and the device twins from the same start noise
    out.append(("CPU.L1", "cpu-ref", lx, 4, "task 1185 CPU run, 39 frames", big, f"{D}/t1185/cpu-lx/frames", "ex4"))
    out.append(("TWIN.L1", "twin", lx, 4, "task 1194 blx04 job 350, 39 frames", big,
                f"{D}/t1194/out/lx/lx-ex4s-n39-f4-a-s44.yuv", "ex4"))
    for name, folder, model, fw, scene, tw, tclip in (
        ("L2", "ref-ex4-lx", lx, 4, "ex4", "lx", "ex4-s44"),
        ("L3", "ref-r3", lx, 4, "text c4", "lx", "c4-s42"),
        ("H2", "ref-ex4-hf", hf, 8, "ex4", "hf", "ex4-s44"),
        ("H3", "ref-r1", hf, 8, "text c4", "hf", "c4-s42"),
    ):
        out.append((f"CPU.{name}", "cpu-ref", model, fw, f"task 1124 CPU run {folder}, 124 frames", small,
                    f"{D}/t1124/{folder}/frames", scene))
        for v in ("s", "d", "e"):
            p = f"{D}/t1124/out/{tw}.{v}/{tw}.{v}-{tclip}.yuv"
            job = json.load(open(p[:-4] + ".json")).get("job", "?")
            out.append((f"TWIN.{name}.{v}", "twin", model, fw, f"task 1124 blx04 job {job}, twin '{v}'", small, p, scene))
    return out


class Clip:
    """Luma frames, full range grey levels, float32, one at a time."""

    def __init__(self, path, size):
        self.w, self.h = size
        self.path = path
        if os.path.isdir(path):
            self.files = sorted(glob.glob(os.path.join(path, "*.png")))
            self.n = len(self.files)
            self.kind = "png"
        else:
            fs = self.w * self.h * 3 // 2
            nbytes = os.path.getsize(path)
            assert nbytes % fs == 0, (path, nbytes)
            self.n = nbytes // fs
            self.m = np.memmap(path, dtype=np.uint8, mode="r", shape=(self.n, fs))
            self.kind = "yuv"

    def luma(self, t):
        if self.kind == "yuv":
            y = self.m[t, : self.w * self.h].reshape(self.h, self.w).astype(np.float32)
            return (y - 16.0) * (255.0 / 219.0)
        rgb = self.rgb(t).astype(np.float32)
        return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114

    def rgb(self, t):
        if self.kind == "png":
            from PIL import Image

            im = Image.open(self.files[t]).convert("RGB")
            assert im.size == (self.w, self.h), (self.files[t], im.size)
            return np.asarray(im)
        w, h = self.w, self.h
        f = self.m[t]
        y = (f[: w * h].reshape(h, w).astype(np.float32) - 16.0) * (255.0 / 219.0)
        u = f[w * h : w * h * 5 // 4].reshape(h // 2, w // 2).astype(np.float32) - 128.0
        v = f[w * h * 5 // 4 :].reshape(h // 2, w // 2).astype(np.float32) - 128.0
        u = np.repeat(np.repeat(u, 2, 0), 2, 1) * (255.0 / 224.0)
        v = np.repeat(np.repeat(v, 2, 0), 2, 1) * (255.0 / 224.0)
        rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def grid_boxes(size):
    w, h = size
    s = NAMED[size]["text"][2]
    return [(x, y, s) for y in range(0, h - s + 1, s) for x in range(0, w - s + 1, s)]


def box_blur3(a):
    p = np.pad(a, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


def series_all(clip, boxes):
    """Per box: s[t] (the change into frame t), skip[t] (frame t+1 against t-1), detail[t]. Index 0 unused."""
    n = clip.n
    s = np.zeros((len(boxes), n), np.float64)
    skip = np.zeros((len(boxes), n), np.float64)
    det = np.zeros((len(boxes), n), np.float64)
    prev2 = None
    prev = clip.luma(0)
    for i, (x, y, z) in enumerate(boxes):
        w = prev[y : y + z, x : x + z]
        det[i, 0] = np.abs(w - box_blur3(w)).mean()
    for t in range(1, n):
        cur = clip.luma(t)
        for i, (x, y, z) in enumerate(boxes):
            w = cur[y : y + z, x : x + z]
            d = w - prev[y : y + z, x : x + z]
            s[i, t] = np.abs(d - d.mean()).mean()
            det[i, t] = np.abs(w - box_blur3(w)).mean()
            if prev2 is not None:
                d2 = w - prev2[y : y + z, x : x + z]
                skip[i, t - 1] = np.abs(d2 - d2.mean()).mean()
        prev2, prev = prev, cur
    return s, skip, det


def ratio(s, period, t0):
    n = len(s)
    at = [s[t] for t in range(t0, n) if t % period in (0, 1)]
    rest = [s[t] for t in range(t0, n) if t % period not in (0, 1)]
    return float(np.mean(at)), float(np.mean(rest)), len(at)


def profile(s, period, t0, base):
    n = len(s)
    return [round(float(np.mean([s[t] for t in range(t0, n) if t % period == p])) / base, 3) for p in range(period)]


def read_box(s, skip, det, t0):
    at, rest, n_at = ratio(s, 17, t0)
    out = {"at": round(at, 4), "rest": round(rest, 4), "n_at": n_at, "still": rest < STILL_MAX}
    for p in PERIODS:
        a, r, _ = ratio(s, p, t0)
        out[f"R{p}"] = round(a / r, 3) if r > 0 else None
    prof = profile(s, 17, t0, rest)
    out["prof17"] = prof
    order = sorted(range(17), key=lambda p: -prof[p])
    out["top17"] = order[:2]
    _, rest8, _ = ratio(s, 8, t0)
    out["prof8"] = profile(s, 8, t0, rest8)
    # extras, added after the rule: is frame 17k one odd frame, or a step that stays?
    n = len(s)
    sk = skip[: n - 1]
    sk_at = [sk[t] for t in range(t0, n - 1) if t % 17 == 0]  # frame 17k+1 against frame 17k-1
    sk_rest = [sk[t] for t in range(t0, n - 1) if t % 17 not in (0, 1, 16)]
    out["skip17"] = round(float(np.mean(sk_at)) / float(np.mean(sk_rest)), 3) if sk_at and np.mean(sk_rest) > 0 else None
    dm = float(np.mean([det[t] for t in range(t0, n) if t % 17 not in (0, 1)]))
    out["detail17"] = [round(float(np.mean([det[t] for t in range(t0, n) if t % 17 == p])) / dm, 3) for p in range(17)]
    return out


def verdict(b):
    r = b["R17"]
    controls = [b["R13"], b["R15"], b["R19"]]
    if r >= 1.30 and all(r - c >= 0.20 for c in controls):
        return "shows it"
    if r < 1.15:
        return "does not"
    return "weak"


def read_clip(entry):
    name, group, model, forwards, source, size, path, scene = entry
    clip = Clip(path, size)
    t0 = 25 if clip.n >= 60 else 9
    named = NAMED[size] if scene in ("ex4", "chain") else {}
    grid = grid_boxes(size)
    boxes = list(named.values()) + grid
    s, skip, det = series_all(clip, boxes)
    row = {"name": name, "group": group, "model": model, "forwards": forwards, "source": source, "path": path,
           "size": f"{size[0]}x{size[1]}", "frames": clip.n, "frames_17n5": (clip.n - 5) % 17 == 0, "scene": scene,
           "t0": t0, "named": {}, "kind": clip.kind}
    for i, key in enumerate(named):
        b = read_box(s[i], skip[i], det[i], t0)
        b["verdict"] = verdict(b) if b["still"] else "moving"
        row["named"][key] = b
    g = [read_box(s[len(named) + i], skip[len(named) + i], det[len(named) + i], t0) for i in range(len(grid))]
    still = [b for b in g if b["still"]]
    row["thin"] = (g[0]["n_at"] < 12)
    row["n_at"] = g[0]["n_at"]
    gr = {"windows": len(g), "still": len(still)}
    if still:
        for p in PERIODS:
            gr[f"R{p}"] = round(float(np.median([b[f"R{p}"] for b in still])), 3)
        gr["rest"] = round(float(np.median([b["rest"] for b in still])), 3)
        gr["R17_min"] = round(float(min(b["R17"] for b in still)), 3)
        gr["R17_max"] = round(float(max(b["R17"] for b in still)), 3)
        gr["prof17"] = [round(float(np.median([b["prof17"][p] for b in still])), 3) for p in range(17)]
        gr["prof8"] = [round(float(np.median([b["prof8"][p] for b in still])), 3) for p in range(8)]
        gr["top17"] = sorted(range(17), key=lambda p: -gr["prof17"][p])[:2]
        gr["skip17"] = round(float(np.median([b["skip17"] for b in still])), 3)
        gr["detail17"] = [round(float(np.median([b["detail17"][p] for b in still])), 3) for p in range(17)]
        gr["windows_showing"] = sum(1 for b in still if verdict(b) == "shows it")
        gr["windows_not"] = sum(1 for b in still if verdict(b) == "does not")
        gr["verdict"] = verdict(gr)
    row["grid"] = gr
    row["grid_moving"] = {"n": len(g) - len(still),
                          "R17_median": round(float(np.median([b["R17"] for b in g if not b["still"]])), 3)
                          if len(still) < len(g) else None}
    # the clip's verdict: RULE-17.txt (the weaker of the still named windows; the grid median when none is still)
    nv = [b["verdict"] for b in row["named"].values() if b["still"]]
    if nv:
        rank = {"does not": 0, "weak": 1, "shows it": 2}
        if all(v == "shows it" for v in nv):
            row["verdict"] = "shows it"
        elif all(v == "does not" for v in nv):
            row["verdict"] = "does not"
        else:
            row["verdict"] = "weak" if min(rank[v] for v in nv) >= 1 or "shows it" in nv else "does not"
        row["verdict_from"] = "named windows"
    elif still:
        row["verdict"] = gr["verdict"]
        row["verdict_from"] = "grid median"
    else:
        row["verdict"] = "no still window"
        row["verdict_from"] = "-"
    return row


def look(name, outdir, window="text", starts=(13, 30), video=True):
    """A named window (the rule's look: sign text, frames 13-22 and 30-39) in colour, the difference into each frame
    under it; and a video. Other windows and bands are extras made after the rule; their file names carry both."""
    from PIL import Image, ImageDraw

    entry = [c for c in clips() if c[0] == name][0]
    size, path = entry[5], entry[6]
    clip = Clip(path, size)
    x, y, z = NAMED[size][window]
    scale = 192 // z
    tag = name if (window, tuple(starts)) == ("text", (13, 30)) else f"{name}-{window}-{starts[0]}-{starts[1]}"

    def tiles(t):
        rgb = clip.rgb(t)[y : y + z, x : x + z]
        d = clip.luma(t)[y : y + z, x : x + z] - clip.luma(t - 1)[y : y + z, x : x + z]
        d = np.clip(np.abs(d - d.mean()) * 8.0, 0, 255).astype(np.uint8)
        a = Image.fromarray(rgb).resize((z * scale, z * scale), Image.NEAREST)
        b = Image.fromarray(d).convert("RGB").resize((z * scale, z * scale), Image.NEAREST)
        return a, b, float(np.abs(d.astype(np.float32)).mean()) / 8.0

    bands = [list(range(st, st + 10)) for st in starts]
    sheet = Image.new("RGB", (192 * 10, (192 * 2 + 16) * 2), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for bi, band in enumerate(bands):
        y0 = bi * (192 * 2 + 16)
        for i, t in enumerate(band):
            a, b, m = tiles(t)
            sheet.paste(a, (i * 192, y0 + 16))
            sheet.paste(b, (i * 192, y0 + 16 + 192))
            mark = " <" if t % 17 in (0, 1) else ""
            draw.text((i * 192 + 4, y0 + 2), f"frame {t}  s={m:.2f}{mark}", fill=(255, 255, 0) if mark else (255, 255, 255))
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, f"look-{tag}.png")
    sheet.save(png)
    mp4 = os.path.join(outdir, f"diff-{tag}.mp4")
    for fps, out in ((24, mp4), (4, mp4[:-4] + "-slow.mp4")) if video else ():
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "384x208", "-r", str(fps),
               "-i", "-", "-threads", "2", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", out]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for t in range(1, clip.n):
            a, b, m = tiles(t)
            fr = Image.new("RGB", (384, 208), (0, 0, 0))
            fr.paste(a, (0, 16))
            fr.paste(b, (192, 16))
            mark = t % 17 in (0, 1)
            ImageDraw.Draw(fr).text((4, 2), f"frame {t}  s={m:.2f}" + ("  17k / 17k+1" if mark else ""),
                                    fill=(255, 255, 0) if mark else (255, 255, 255))
            proc.stdin.write(np.asarray(fr).tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    print(png, mp4 if video else "")


def joins(names):
    """Extra, made after the rule: join by join, are the changes into frames 17k and 17k+1 above the median of the
    chunk's frames that start no latent group (phases 2-4, 6-8, 10-12, 14-16)? Named windows only."""
    plain = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16)
    for name in names:
        entry = [c for c in clips() if c[0] == name][0]
        size, path = entry[5], entry[6]
        clip = Clip(path, size)
        t0 = 25 if clip.n >= 60 else 9
        boxes = list(NAMED[size].items())
        s, _, _ = series_all(clip, [b for _, b in boxes])
        for i, (wname, _) in enumerate(boxes):
            rows = []
            for k in range(1, clip.n // 17 + 1):
                if 17 * k < t0 or 17 * k + 16 >= clip.n:
                    continue
                base = float(np.median([s[i, 17 * k + p] for p in plain]))
                rows.append((k, s[i, 17 * k] / base, s[i, 17 * k + 1] / base,
                             [s[i, 17 * k + p] / base for p in (5, 9, 13)]))
            both = sum(1 for r in rows if r[1] > 1.15 and r[2] > 1.15)
            starts = sum(1 for r in rows for v in r[3] if v > 1.15)
            print(json.dumps({"name": name, "window": wname, "joins": len(rows), "both_17k_17k1_over_1.15": both,
                              "min_17k": round(min(r[1] for r in rows), 2), "min_17k1": round(min(r[2] for r in rows), 2),
                              "median_17k": round(float(np.median([r[1] for r in rows])), 2),
                              "median_17k1": round(float(np.median([r[2] for r in rows])), 2),
                              "starts_5_9_13_over_1.15": f"{starts} of {3 * len(rows)}"}), flush=True)


def main():
    if sys.argv[1] == "rows":
        out = sys.argv[2]
        done = set()
        if os.path.exists(out):
            done = {json.loads(line)["name"] for line in open(out) if line.strip()}
        with open(out, "a") as f:
            for entry in clips():
                if entry[0] in done:
                    continue
                row = read_clip(entry)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(row["name"], row["frames"], row["verdict"], row["grid"].get("R17"), flush=True)
        print("DONE", flush=True)
    elif sys.argv[1] == "look":
        if len(sys.argv) > 4:  # extra: look NAME OUTDIR WINDOW START1 START2 (no video)
            look(sys.argv[2], sys.argv[3], sys.argv[4], (int(sys.argv[5]), int(sys.argv[6])), video=False)
        else:
            look(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "joins":
        joins(sys.argv[2:])
    elif sys.argv[1] == "list":
        for c in clips():
            print(c[0], c[2], c[3], c[4], c[6], os.path.exists(c[6]))


if __name__ == "__main__":
    main()
