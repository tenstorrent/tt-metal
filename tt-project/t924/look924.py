#!/usr/bin/env python3
"""look924.py SEED [prep|measure|rows|publish ...]: FastH3 task 924, the look at one seed of the Flash 10 s text clip
(1344x768, 243 frames): today's decoder against Sol-H3-VAE on the same latent. Host CPU only; run it through fasth3-cpu.

  prep     arm folders for t1667/measure1667.py under /home/smarton/fasth3/data/t924/look/s<SEED>/{today,sol}:
           today = the served I420 frames of the Flash arm of job t924-a1 (a link); sol = Sol-H3-VAE's uint8 RGB frames of the
           same job, converted here to I420 (BT.601, TV range, 2x2 chroma mean: the inverse of measure1667's i420_to_rgb), so
           both arms are read as a stored Y plane. The device export of today's decoder rounds in its own kernel: the rows
           below carry that conversion as well as the decoders' difference.
  measure  t1667/measure1667.py on the two folders, unchanged but for the tile labels and 4 encode threads (PATCH below):
           measure.json (luma PSNR, still-pixel flicker of both arms on today's mask, t990/bgstab.py row), old.mp4 = today,
           new.mp4 = Sol, crops/, and pair.mp4: ONE encode, today's decoder left, Sol-H3-VAE right, under each its difference
           video (frame minus the one before, x8), under those |today - Sol| x8 and x32; half size (1344 px wide).
           Its rule lines for task 1667 (gain, arms, sound, verdict) do not apply here and are not read.
  rows     rows.json: the first-pass rows of RULE-924.md: luma PSNR, frame PCC (Pearson of the two Y planes, a frame), flicker
           ratio, bgstab row, and the background-kept share of each arm (/home/smarton/chat-run/bgkept.py on old.mp4 / new.mp4)
  publish  copies pair.mp4, rows.json, measure.json and crops/ to /home/smarton/fasth3/private/sol-vae-1210 as s<SEED>-*
"""
import json
import os
import shutil
import subprocess
import sys
import types

import numpy as np

T = "/home/smarton/fasth3/tt-metal/tt-project"
DATA = "/home/smarton/fasth3/data/t924"
LANE = DATA + "/lane-yyz2-c21u08"
PRIV = "/home/smarton/fasth3/private/sol-vae-1210"
W, H, N, FPS = 1344, 768, 243, 24
PATCH = [
    ("f\"OLD rung {old.meta.get('rung')}\"", "\"today's decoder\""),
    ("f\"NEW rung {new.meta.get('rung')}\"", '"Sol-H3-VAE"'),
    ('"OLD frame minus the one before, x8"', '"today\'s decoder: frame minus the one before, x8"'),
    ('"NEW frame minus the one before, x8"', '"Sol-H3-VAE: frame minus the one before, x8"'),
    ('"|OLD - NEW| x8"', '"|today - Sol| x8"'),
    ('"|OLD - NEW| x32"', '"|today - Sol| x32"'),
    ("2x nearest: OLD | NEW | |OLD-NEW| x8", "2x nearest: today's decoder | Sol-H3-VAE | |difference| x8"),
    ("threads = min(8, len(os.sched_getaffinity(0)))", "threads = min(4, len(os.sched_getaffinity(0)))"),
]


def rgb_to_i420(rgb):  # (H, W, 3) uint8 -> one I420 frame
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    y = 16 + (65.481 * r + 128.553 * g + 24.966 * b) / 255
    u = 128 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255
    v = 128 + (112.0 * r - 93.786 * g - 18.214 * b) / 255
    planes = (y, *(c.reshape(H // 2, 2, W // 2, 2).mean((1, 3)) for c in (u, v)))
    return np.concatenate([np.clip(p + 0.5, 0, 255).astype(np.uint8).ravel() for p in planes])


def prep(seed, base):
    src = {"today": f"{LANE}/look/t924l/frames/t924l-ex4s-n243-f6-t-s{seed}.yuv", "sol": f"{LANE}/look/t924v/sol/s{seed}.npy"}
    for arm, what in (("today", "today's decoder (MiniMaxH3Vae as served, device YUV export)"), ("sol", "Sol-H3-VAE (H3_VAE_SOL=1)")):
        d = f"{base}/{arm}"
        os.makedirs(d, exist_ok=True)
        raw = f"{d}/frames.raw"
        if arm == "today":
            assert os.path.getsize(src[arm]) == N * W * H * 3 // 2, src[arm]
            if not os.path.islink(raw):
                os.symlink(src[arm], raw)
        elif not os.path.exists(raw):
            a = np.load(src[arm], mmap_mode="r")
            assert a.shape == (N, H, W, 3) and a.dtype == np.uint8, (a.shape, a.dtype)
            with open(raw + ".tmp", "wb") as f:
                for t in range(N):
                    f.write(rgb_to_i420(np.asarray(a[t])).tobytes())
            os.replace(raw + ".tmp", raw)
        with open(f"{d}/arm.json", "w") as f:
            json.dump({"width": W, "height": H, "frames": N, "fps": FPS, "pix_fmt": "yuv420p", "decoder": what, "seed": seed,
                       "source": src[arm], "job": "t924-a1 (yyz2-c21u08)"}, f, indent=1)  # fmt: skip
    print("prep done", base)


def measure(base):
    path = f"{T}/t1667/measure1667.py"
    with open(path) as f:
        code = f.read()
    for a, b in PATCH:
        assert code.count(a) == 1, a
        code = code.replace(a, b)
    mod = types.ModuleType("measure1667")
    mod.__file__ = path
    exec(compile(code, path, "exec"), mod.__dict__)
    sys.argv = [path, f"{base}/today", f"{base}/sol", f"{base}/out", "--bgstab", f"{T}/t990/bgstab.py", "--pair-max-width", "1400"]
    mod.main()


def rows(seed, base):
    with open(f"{base}/out/measure.json") as f:
        m = json.load(f)
    fb = W * H * 3 // 2
    a, b = (np.memmap(f"{base}/{arm}/frames.raw", np.uint8, "r", shape=(N, fb)) for arm in ("today", "sol"))
    pcc = []
    for t in range(N):
        x, y = (np.asarray(c[t, : W * H], np.float64) for c in (a, b))
        x, y = x - x.mean(), y - y.mean()
        pcc.append(float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())))
    kept = {}
    for arm, name in (("today", "old"), ("sol", "new")):
        pr = subprocess.run([sys.executable, "-I", "/home/smarton/chat-run/bgkept.py", f"{base}/out/{name}.mp4"], capture_output=True, text=True)
        try:
            kept[arm] = json.loads(pr.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            kept[arm] = {"error": (pr.stderr or pr.stdout)[-200:]}
    l1, l2 = m["line1_psnr"], m["line2_flicker"]
    out = {"task": 924, "seed": seed, "clip": "Flash 10 s text, 1344x768, 243 frames, 6 forwards", "arms": "today = today's decoder, sol = Sol-H3-VAE; same latent",
           "luma_psnr_db": {"mean": l1["luma"]["mean"], "min": l1["luma"]["min"], "min_frame": l1["luma"]["min_frame"]},
           "frame_pcc_luma": {"mean": round(float(np.mean(pcc)), 5), "min": round(float(np.min(pcc)), 5), "min_frame": int(np.argmin(pcc))},
           "flicker_still_pixels": {"today": l2["old"], "sol": l2["new"], "ratio_sol_over_today": l2["ratio"], "still_share": l2["still_share"]},
           "bgstab": {k: v for k, v in m["line4_background"].items() if k not in ("bgstab", "why")},
           "background_kept": kept, "first_frames": m.get("line3_first_frames"), "mean_luma_clip": m.get("mean_luma_clip"),
           "pair": m["videos"].get("pair_layout") if isinstance(m["videos"], dict) else m["videos"]}  # fmt: skip
    with open(f"{base}/out/rows.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("seed", "luma_psnr_db", "frame_pcc_luma", "flicker_still_pixels", "background_kept")}))


def publish(seed, base):
    os.makedirs(PRIV, exist_ok=True)
    for name in ("pair.mp4", "rows.json", "measure.json"):
        shutil.copyfile(f"{base}/out/{name}", f"{PRIV}/s{seed}-{name}")
    shutil.copytree(f"{base}/out/crops", f"{PRIV}/s{seed}-crops", dirs_exist_ok=True)
    print("published", PRIV)


def main():
    seed = int(sys.argv[1])
    base = f"{DATA}/look/s{seed}"
    for step in sys.argv[2:] or ["prep", "measure", "rows", "publish"]:
        {"prep": lambda: prep(seed, base), "measure": lambda: measure(base), "rows": lambda: rows(seed, base),
         "publish": lambda: publish(seed, base)}[step]()  # fmt: skip


if __name__ == "__main__":
    main()
