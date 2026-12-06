#!/usr/bin/env python3
"""Task 1377: the same filter in latent space, before the authors' decoder (RULE-FILTER.txt, LATENT SPACE).

  decode ARM [ARM...]   ARM = lz25 | lz50: z'[j] = (1-a) z[j] + (a/2)(z[j-1] + z[j+1]) along latent time on the
                        normalized latents of one pass 6 Euler, seed 44 (task 1320's rows), a = 0.25 | 0.5, latent
                        frame 0 and the last one unchanged; first 37 latent frames, sign-text tiles only, through
                        diffusers AutoencoderKLMiniMaxH3 in fp32 on CPU (task 1340's tile subset). Resumes.
  read OUT.json         frames 25..118 of the sign-text window: task 1340's own-text.yuv and each arm on disk
CPU only; run through harness/bin/fasth3-cpu.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1360"))
sys.path.insert(0, os.path.join(HERE, "..", "t1340"))

OUT = "/home/smarton/fasth3/data/t1377"
OWN = "/home/smarton/fasth3/data/t1340/own-text.yuv"
ARMS = {"lz25": 0.25, "lz50": 0.5}
KEEP, FRAMES = 37, 119
FAR = (2, 7, 11, 15, 16)


def smooth(z, a):
    """z [24, T, H, W], normalized. The ends stay as they are."""
    out = z.clone()
    out[:, 1:-1] = (1 - a) * z[:, 1:-1] + (a / 2) * (z[:, :-2] + z[:, 2:])
    return out


def decode(arms):
    import torch

    import pulse1340 as p

    torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_grad_enabled(False)
    os.makedirs(OUT, exist_ok=True)
    todo = [a for a in arms if not os.path.exists(f"{OUT}/{a}-text.yuv")]
    if not todo:
        return p.log("all there")
    vae = p.load_vae()
    full = p.unpack(p.T1320 % "f6-eu")
    for arm in todo:
        z = smooth(full, ARMS[arm])[:, :KEEP].clone()
        moved = float((z - full[:, :KEEP]).abs().mean() / full[:, :KEEP].abs().mean())
        p.wait_for_memory()
        stats = {}
        p.subset(vae, ("text",), stats)
        t0 = time.time()
        video = vae.decode(p.denorm(z).contiguous(), return_dict=False)[0]
        p.log(arm, "decoded", tuple(video.shape), f"{time.time() - t0:.0f} s", json.dumps(stats))
        assert video.shape[2] >= FRAMES, video.shape
        planes, _ = p.bt601(p.to_unit(video[:, :, :FRAMES]))
        p.write_yuv(planes, f"{OUT}/{arm}-text.yuv")
        json.dump({"arm": arm, "a": ARMS[arm], "latent_frames": KEEP, "frames": FRAMES, "seconds": time.time() - t0,
                   "latent_change_rel": moved, **stats}, open(f"{OUT}/{arm}-text.json", "w"))
        p.log(arm, "written")


def read(out):
    from seeds1360 import H0, JOIN, LATENT, T0, W0, WINDOWS, lap, level, load_y, series

    a, b, q = WINDOWS["text"]
    rows = {}
    for name, path in [("own", OWN)] + [(arm, f"{OUT}/{arm}-text.yuv") for arm in ARMS]:
        if not os.path.exists(path):
            continue
        y = load_y(path, W0, H0)
        win = np.asarray(y[:FRAMES, b:b + q, a:a + q])
        s = series(win)
        L, plain, far = level(s, LATENT), level(s, JOIN + LATENT, inside=False), level(s, FAR)
        rows[name] = dict(path=path, frames=len(y), L=L, plain=plain, R=L / max(plain, 0.02), far=far,
                          R_far=L / max(far, 0.02), F=float(s[T0 + 1:].mean()),
                          lap=float(np.mean([lap(win[t]) for t in range(T0 + 1, FRAMES)])),
                          phase=[round(level(s, (k,)), 4) for k in range(17)])
    own = rows.get("own")
    for name, r in rows.items():
        if name != "own" and own:
            r["lap_rel"] = r["lap"] / own["lap"]
            r["worth_3_seeds"] = bool(r["R"] < 1.3 and r["plain"] <= own["plain"] and r["F"] <= own["F"]
                                      and r["lap"] >= 0.9 * own["lap"])
    json.dump(rows, open(out, "w"), indent=1)
    print(f"{'arm':5} {'L':>6} {'plain':>6} {'R':>5} {'far':>6} {'R_far':>5} {'F':>6} {'lap':>6} {'lap/own':>7}  worth 3 seeds")
    for name, r in rows.items():
        print(f"{name:5} {r['L']:6.3f} {r['plain']:6.3f} {r['R']:5.2f} {r['far']:6.3f} {r['R_far']:5.2f} {r['F']:6.3f} "
              f"{r['lap']:6.3f} {r.get('lap_rel', 1.0):7.3f}  {r.get('worth_3_seeds', '-')}")
        print("      phases " + " ".join(f"{v:5.2f}" for v in r["phase"]))


if __name__ == "__main__":
    if sys.argv[1] == "decode":
        decode(sys.argv[2:])
    else:
        read(sys.argv[2])
