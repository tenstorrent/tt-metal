"""Task 1342: task 1360's pulse measure (RULE-SEEDS.txt) on the first 22 frames of a clip, a second view.

  pulse1342.py OUT.jsonl LABEL=PATH...   PATH: a 1344x768 yuv420p file, an mp4, or a folder of NNNN.png frames
  pulse1342.py table OUT.jsonl
  pulse1342.py selftest

s[t] = mean over the window of |d - mean d|, d = Y of frame t - Y of frame t-1 (the stored Y plane), windows sign text
(1150,300,192) and leaves (0,270,192) in 1344x768 pixels. A VAE chunk is 17 frames; a new latent frame starts at the
phases t mod 17 = 5, 9, 13. RULE-SEEDS.txt reads only 243-frame clips and only the frames after 24. A 22-frame clip
holds 3 such starts (frames 5, 9, 13), all before frame 24, so the row here is another read, named `first 22`:
  L      mean s at frames 5, 9, 13
  plain  mean s at the frames 1..21 whose phase is outside {0, 1, 3, 5, 9, 13} (13 frames)
  R22    L / max(plain, 0.02)
  share  the share of all 560 choices of 3 of those 16 frames whose mean s is at least L (1/560 = 0.002: frames 5, 9
         and 13 are the three largest; near 0.5: no sign of a pulse)
  still  the window after an 8x8 mean, each frame's mean removed: correlation of frame 21 with frames 1 and 8, both
         >= 0.90
A clip with more than 25 frames also gets the rule's own ratio on its frames after 24 (Rrule), so the two reads can be
set side by side on clips where both exist.
"""
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H = 1344, 768
WINDOWS = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}
LATENT, SKIP = (5, 9, 13), (0, 1, 3, 5, 9, 13)
PNG = "scale=out_color_matrix=bt601:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p"


def luma(path):
    """The stored Y plane, (frames, h, w) uint8, with the clip's size."""
    p = Path(path)
    if p.suffix == ".yuv":
        raw = np.fromfile(p, np.uint8)
        return np.ascontiguousarray(raw.reshape(-1, H * W * 3 // 2)[:, :H * W]).reshape(-1, H, W)
    if p.is_dir():
        from PIL import Image
        w, h = Image.open(sorted(p.glob("*.png"))[0]).size
        src = ["-framerate", "24", "-i", str(p / "%04d.png"), "-vf", PNG]
    else:
        s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                       "-of", "json", str(p)], capture_output=True, text=True, check=True).stdout)["streams"][0]
        w, h = int(s["width"]), int(s["height"])
        src = ["-i", str(p)]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", *src, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    return np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(-1, h * w * 3 // 2)[:, :h * w]).reshape(-1, h, w)


def series(win):
    win = win.astype(np.float32)
    d = win[1:] - win[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return np.concatenate([[np.nan], np.abs(d).mean((1, 2))])


def corr(win, a, b):
    t, h, w = win.shape
    k = h // 24
    pooled = win[[a, b], :24 * k, :24 * k].astype(np.float32).reshape(2, 24, k, 24, k).mean((2, 4))
    pooled = pooled - pooled.mean((1, 2), keepdims=True)
    return float(np.corrcoef(pooled[0].ravel(), pooled[1].ravel())[0, 1])


def first22(s):
    t = np.arange(1, 22)
    lat, plain = s[t[np.isin(t % 17, LATENT)]], s[t[~np.isin(t % 17, SKIP)]]
    both = np.concatenate([lat, plain])
    picks = [np.mean(c) for c in itertools.combinations(both, 3)]
    return {"L": float(lat.mean()), "plain": float(plain.mean()), "R22": float(lat.mean() / max(plain.mean(), 0.02)),
            "share": float(np.mean(np.array(picks) >= lat.mean() - 1e-9)), "starts": int(len(lat)), "plain_frames": int(len(plain))}


def rule(s):
    t = np.arange(25, len(s))
    lat, plain = s[t[np.isin(t % 17, LATENT)]], s[t[~np.isin(t % 17, SKIP)]]
    return {"L": float(lat.mean()), "plain": float(plain.mean()), "Rrule": float(lat.mean() / max(plain.mean(), 0.02)),
            "starts": int(len(lat))}


def read(out, pairs):
    with open(out, "a") as f:
        for pair in pairs:
            label, path = pair.split("=", 1)
            y = luma(path)
            n, h, w = y.shape
            assert n >= 22, (path, n)
            rec = {"label": label, "path": path, "frames": int(n), "size": f"{w}x{h}"}
            for name, (x0, y0, size) in WINDOWS.items():
                a, b, q = int(x0 * w / W), int(y0 * h / H), int(size * w / W)
                win = y[:, b:b + q, a:a + q]
                s = series(win[:22])
                rec[name] = {**first22(s), "still": [round(corr(win, 1, 21), 3), round(corr(win, 8, 21), 3)],
                             "s": [round(float(v), 3) for v in s[1:]]}
                if n > 60:
                    rec[name]["rule"] = {**rule(series(win)), "still": [round(corr(win, 24, k), 3) for k in (133, 242) if k < n]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(label, n, "frames", " ".join(f"{k} R22 {rec[k]['R22']:.2f}" for k in WINDOWS), flush=True)


def table(path):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[r["label"]] = r
    print("pulse at latent-frame starts, first 22 frames (3 starts: frames 5, 9, 13; 13 plain frames); present from 1.3")
    print(f"{'clip':34s} {'window':6s} {'R22':>5s} {'L':>6s} {'plain':>6s} {'share':>6s} still  | Rrule (frames after 24) | s at frames 4 5 6 / 8 9 10 / 12 13 14")
    for label, r in recs.items():
        for name in WINDOWS:
            v = r[name]
            s = [None] + v["s"]
            still = "yes" if min(v["still"]) >= 0.90 else "NO "
            full = f"{v['rule']['Rrule']:.2f} ({v['rule']['starts']} starts)" if "rule" in v else "-"
            trip = " / ".join(" ".join(f"{s[i]:.2f}" for i in (k - 1, k, k + 1)) for k in LATENT)
            print(f"{label:34s} {name:6s} {v['R22']:5.2f} {v['L']:6.3f} {v['plain']:6.3f} {v['share']:6.3f} {still}    | {full:23s} | {trip}")


def selftest():
    rng = np.random.default_rng(0)
    base = rng.integers(60, 180, (24, 24)).repeat(8, 0).repeat(8, 1).astype(np.float32)
    steps = {t: 3.0 * rng.normal(0, 1, base.shape) for t in LATENT}     # a change that stays: one high s[t] a start
    clip = np.stack([base + rng.normal(0, 1.0, base.shape) + sum(v for k, v in steps.items() if k <= t) for t in range(22)])
    s = series(clip)
    r = first22(s)
    assert r["starts"] == 3 and r["plain_frames"] == 13, r
    assert r["R22"] > 1.3 and r["share"] < 0.01, r
    flat = first22(series(np.stack([base + rng.normal(0, 1.0, base.shape) for _ in range(22)])))
    assert 0.9 < flat["R22"] < 1.1, flat
    assert corr(clip, 1, 21) > 0.9
    print("selftest ok", round(r["R22"], 2), round(flat["R22"], 2))


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "table":
        table(sys.argv[2])
    else:
        read(sys.argv[1], sys.argv[2:])
