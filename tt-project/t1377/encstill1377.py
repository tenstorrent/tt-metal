#!/usr/bin/env python3
"""Task 1377: the still round trip of RULE-DECODE.txt on two more scenes (and scene 1's leaves).

  run     per scene: pick the windows by the rule, read the clip's own pulse there, then a perfectly still 256x256
          crop of frame 70 through the authors' VAE (encode, the posterior's mode, then decode), fp32 on the CPU.
          The chunks of a still video are identical, so each is computed once. Resumes per window.
  table   the rows and the words of RULE-DECODE.txt
CPU only; run through harness/bin/fasth3-cpu.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1340"))

OUT = "/home/smarton/fasth3/data/t1377/still"
PRIV = "/home/smarton/fasth3/private/erosmax-pulse-filter"
W, H, T, FRAME, T0, Q = 1344, 768, 243, 70, 24, 192
FB = W * H * 3 // 2
# scene, the lossless device clip, fixed windows (name, window origin, crop origin, round trip on disk) or how many to pick
SCENES = [
    ("ex4", "/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.yuv",
     [("text", (1150, 300), (1088, 272), "/home/smarton/fasth3/data/t1340/enc-still-text.yuv"),
      ("leaves", (0, 270), (0, 256), None)]),
    ("ex2", "/home/smarton/fasth3/data/t1360/out/v1t/v1t-ex2fl-10-f8-2p-s42.yuv", 2),
    ("ex6", "/home/smarton/fasth3/data/t1351/out/srv/srv-ex6fl-10-f4-eu-s42.yuv", 1),
]
ORDER = ("ex4-text", "ex2-w1", "ex6-w1", "ex4-leaves", "ex2-w2")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_y(path):
    size = os.path.getsize(path)
    assert size % FB == 0 and size // FB >= 119, (path, size)
    return np.memmap(path, np.uint8, "r").reshape(size // FB, FB)[:, :W * H].reshape(-1, H, W)


def maps(y):
    """How still each pixel is (mean |Y[t] - Y[24]| over four far frames) and |Laplacian| of Y at frame 24."""
    ref = y[T0].astype(np.float32)
    far = [t for t in (72, 120, 168, 240) if t < len(y)]
    still = np.mean([np.abs(y[t].astype(np.float32) - ref) for t in far], axis=0)
    lap = np.zeros_like(ref)
    lap[1:-1, 1:-1] = np.abs(4 * ref[1:-1, 1:-1] - ref[:-2, 1:-1] - ref[2:, 1:-1] - ref[1:-1, :-2] - ref[1:-1, 2:])
    return still, lap


def pick(still, lap, n):
    cands = [(float(still[wy:wy + Q, wx:wx + Q].mean()), float(lap[wy:wy + Q, wx:wx + Q].mean()), wx, wy)
             for wy in range(0, H - Q + 1, 64) for wx in range(0, W - Q + 1, 64)]
    med = float(np.median([c[1] for c in cands]))
    out = []
    for m, tex, wx, wy in sorted(c for c in cands if c[1] >= med):
        if all(abs(wx - o[0]) >= Q or abs(wy - o[1]) >= Q for o in out):
            out.append((wx, wy))
        if len(out) == n:
            break
    return out, med


def plan():
    """All windows: {tag: dict(scene, clip, win, crop, disk, picked, m, tex)} and the own levels, no VAE."""
    from encstill1340 import levels

    jobs = {}
    for scene, clip, wins in SCENES:
        try:
            y = load_y(clip)
            still, lap = maps(y)
            med = None
            if isinstance(wins, int):
                got, med = pick(still, lap, wins)
                wins = [(f"w{i + 1}", w, (min(max(w[0] - 32, 0), W - 256), min(max(w[1] - 32, 0), H - 256)), None)
                        for i, w in enumerate(got)]
                picked = True
            else:
                picked = False
            for name, (wx, wy), (x0, y0), disk in wins:
                assert x0 % 2 == 0 and y0 % 2 == 0 and x0 <= wx and y0 <= wy and wx + Q <= x0 + 256 and wy + Q <= y0 + 256
                jobs[f"{scene}-{name}"] = dict(
                    scene=scene, clip=clip, frames=int(len(y)), win=[wx, wy, Q], crop=[x0, y0, 256], disk=disk,
                    picked=picked, m=float(still[wy:wy + Q, wx:wx + Q].mean()),
                    tex=float(lap[wy:wy + Q, wx:wx + Q].mean()), tex_median=med,
                    own=levels(np.asarray(y[:, wy:wy + Q, wx:wx + Q])))
        except Exception as e:  # one scene failing must not stop the others
            log(scene, "FAILED in plan:", repr(e))
    return jobs


def crop_rgb(path, x0, y0):
    import torch

    buf = np.fromfile(path, np.uint8, count=FB, offset=FRAME * FB)
    y = buf[:W * H].reshape(H, W)[y0:y0 + 256, x0:x0 + 256].astype(np.float32)
    c = buf[W * H:].reshape(2, H // 2, W // 2)[:, y0 // 2:y0 // 2 + 128, x0 // 2:x0 // 2 + 128].astype(np.float32)
    u, v = (c[i].repeat(2, 0).repeat(2, 1) for i in (0, 1))
    yy, cb, cr = (y - 16) / 219, (u - 128) / 224, (v - 128) / 224
    rgb = np.stack([yy + 1.402 * cr, yy - 0.344136 * cb - 0.714136 * cr, yy + 1.772 * cb]).clip(0, 1)
    return torch.from_numpy(rgb)


def run():
    import torch

    import pulse1340 as p
    from encstill1340 import levels, once

    torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_grad_enabled(False)
    os.makedirs(OUT, exist_ok=True)
    jobs = plan()
    json.dump(jobs, open(f"{OUT}/plan.json", "w"), indent=1)
    log("plan", {k: (v["win"], v["crop"]) for k, v in jobs.items()})
    vae = None
    for tag in [t for t in ORDER if t in jobs]:
        out = f"{OUT}/{tag}.json"
        if os.path.exists(out):
            log(tag, "already there")
            continue
        j = jobs[tag]
        (wx, wy, _), (x0, y0, _) = j["win"], j["crop"]
        t0 = time.time()
        rec = dict(j)
        if j["disk"]:
            sy = load_y(j["disk"])
            rec["still_stored"] = levels(np.asarray(sy[:, wy:wy + Q, wx:wx + Q]))
            rec["still_frames"] = int(len(sy))
        else:
            if vae is None:
                vae = p.load_vae()
                p.wait_for_memory()
                stats = {}
                vae._encode_clip = once(vae._encode_clip, stats, "encode")
                vae._decode_clip = once(vae._decode_clip, stats, "decode")
            rgb = crop_rgb(j["clip"], x0, y0)
            x = ((rgb[None, :, None] - p.PIXEL_MEAN) / p.PIXEL_STD).repeat(1, 1, T, 1, 1).contiguous()
            z = vae.encode(x).latent_dist.mode()
            video = vae.decode(z.contiguous(), return_dict=False)[0]
            frames = min(T, video.shape[2])
            assert frames >= 119 and video.shape[-2:] == (256, 256), video.shape
            planes, yf = p.bt601(p.to_unit(video[:, :, :frames]))
            a, b = wy - y0, wx - x0
            stored = planes[0][:, a:a + Q, b:b + Q]
            np.save(f"{OUT}/{tag}.stored-y.npy", stored)
            src_y = 16 + 219 * (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])
            rec.update(still_stored=levels(stored), still_float=levels(yf[:, a:a + Q, b:b + Q].numpy()),
                       still_frames=int(frames), round_trip_mean_abs_error_y=float((yf - src_y[None]).abs().mean()),
                       passes=dict(stats))
        rec["seconds"] = time.time() - t0
        json.dump(rec, open(out + ".part", "w"), indent=1)
        os.replace(out + ".part", out)
        log(tag, "written", f"{rec['seconds']:.0f} s")
        table()


def word(r):
    own, st = r["own"], r["still_stored"]
    if own["R"] < 1.3:
        return "not counted (no pulse in the clip here)"
    if r["picked"] and r["m"] > 4.0:
        return "not counted (window not still)"
    s = st["P"] / own["P"]
    if s <= 0.40:
        return "latent-carried"
    if s >= 0.60 and st["R"] >= 1.3:
        return "decode-made"
    return "undecided"


def table():
    recs = {t: json.load(open(f"{OUT}/{t}.json")) for t in ORDER if os.path.exists(f"{OUT}/{t}.json")}
    lines = ["RULE-DECODE rows: the clip's own pulse and the still round trip through the authors' VAE (stored Y, frames after 24)",
             f"{'window':11} {'at':>9} {'m':>5} {'tex':>5} | {'own L':>6} {'plain':>6} {'P':>6} {'R':>5} | {'still L':>7} {'plain':>6} "
             f"{'P':>6} {'R':>5} | {'S':>5} {'S float':>7} | word (task 1340's bands)"]
    words = {}
    for t, r in recs.items():
        o, s = r["own"], r["still_stored"]
        share = s["P"] / o["P"] if o["P"] else float("nan")
        fl = r.get("still_float")
        words[t] = word(r)
        old = "the VAE's" if share >= 0.67 else ("the model's" if share <= 0.33 else "both")
        lines.append(f"{t:11} {r['win'][0]:4d},{r['win'][1]:<4d} {r['m']:5.2f} {r['tex']:5.2f} | {o['L_latent']:6.3f} {o['plain']:6.3f} "
                     f"{o['P']:+6.3f} {o['R']:5.2f} | {s['L_latent']:7.3f} {s['plain']:6.3f} {s['P']:+6.3f} {s['R']:5.2f} | "
                     f"{share:5.2f} {(fl['P'] / o['P'] if fl else float('nan')):7.2f} | {words[t]} ({old})")
    counted = {t: w for t, w in words.items() if not w.startswith("not counted")}
    scenes = {recs[t]["scene"] for t in counted}
    if len(scenes) < 2:
        overall = "cannot be decided (fewer than two scenes counted so far)"
    elif all(w == "latent-carried" for w in counted.values()):
        overall = "latent-carried"
    elif all(w == "decode-made" for w in counted.values()):
        overall = "decode-made"
    else:
        overall = "cannot be decided"
    lines.append(f"windows read {len(recs)} of {len(ORDER)}; counted {len(counted)} in scenes {sorted(scenes)}")
    lines.append(f"OVERALL: {overall}")
    open(f"{PRIV}/TABLE-DECODE.part", "w").write("\n".join(lines) + "\n")
    os.replace(f"{PRIV}/TABLE-DECODE.part", f"{PRIV}/TABLE-DECODE.txt")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
