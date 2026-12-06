#!/usr/bin/env python3
"""Task 1383: what task 1377's latent read (latent1377.py, RULE-FILTER.txt LATENT SPACE) does not print.

  text      sign-text window, frames 25..118: the neighbour frames (N_prev, N_next), hair and edge detail, PSNR and PCC
            against the unsmoothed CPU decode (own-text.yuv), a still check, the same rows on serving's export (esrv)
            of the tile-only frames, and a 4x pair. The device decode of the same latents is the calibration row.
  decode    ONE more decode, the leaves tiles (tile rows 1-2, columns 0-1; valid box x 0..384, y 256..576) of the arm
            picked by rows-latent.json: the weakest arm that is "worth 3 seeds", else lz50.
  leaves    that decode against the device decode of the unsmoothed latents (device-own-119.yuv; no CPU decode of
            these tiles is on disk): the leaves window's pulse rows and detail, and the HEAD box (the hedgehog, moving):
            detail, PSNR and a ghost fit arm[t] = c0 ref[t] + c1 ref[t-4] + c2 ref[t+4] + c3; 2x crops and a pair.
HEAD was fixed from the device decode's motion map before any arm existed. CPU only; run through harness/bin/fasth3-cpu.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1377"))
import latent1377 as l7  # noqa: E402  (adds t1360 and t1340 to the path)
from seeds1360 import ESRV, H0, JOIN, LATENT, T0, W0, WINDOWS, cells, corr, lap, level, load_y, series  # noqa: E402

P = "/home/smarton/fasth3/private/erosmax-pulse-filter"
B = os.environ.get("B1383", f"{P}/latent-b")
TAB = B if "B1383" in os.environ else P        # a smoke run keeps its tables apart
DEV = "/home/smarton/fasth3/data/t1340/device-own-119.yuv"
FRAMES = l7.FRAMES
BOX = (0, 352, 256, 512)            # x0, x1, y0, y1: where the leaves tiles alone equal the full decode (valid_box)
HEAD = (256, 352, 320, 480)         # x0, x1, y0, y1, full-frame: the moving hedgehog inside BOX (was x..384: outside valid_box)
LAG = 4                             # frames per latent frame
PREV, NEXT = (4, 8, 12), (6, 10, 14)


def gauss(x, sigma):
    """scipy.ndimage.gaussian_filter(x, sigma, mode="reflect", truncate=4.0) over the last two axes."""
    r = int(4.0 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for ax in (-2, -1):
        pad = [(0, 0)] * x.ndim
        pad[ax] = (r, r)
        xp = np.pad(x, pad, mode="symmetric")
        n = x.shape[ax]
        x = sum(k[i] * np.take(xp, range(i, i + n), axis=ax) for i in range(2 * r + 1))
    return x


def bands(win):
    """lx1321.bands on a window stack [T, h, w] in grey levels: mean square of the hair and of the edge band."""
    y = win.astype(np.float32)
    b1, b3 = gauss(y, 0.8), gauss(y, 3.0)
    return float(((y - b1) ** 2).mean()), float(((b1 - b3) ** 2).mean())


def pulse(win):
    s = series(win)
    L, plain, far = level(s, LATENT), level(s, JOIN + LATENT, inside=False), level(s, l7.FAR)
    return dict(L=L, plain=plain, R=L / max(plain, 0.02), far=far, R_far=L / max(far, 0.02),
                N_prev=level(s, PREV) / max(far, 0.02), N_next=level(s, NEXT) / max(far, 0.02),
                F=float(s[T0 + 1:].mean()))


def detail(win):
    w = win[T0 + 1:]
    hair, edge = bands(w)
    return dict(lap=float(np.mean([lap(f) for f in w])), hair=hair, edge=edge)


def against(win, ref):
    a, b = win[T0 + 1:].astype(np.float32), ref[T0 + 1:].astype(np.float32)
    mse = float(((a - b) ** 2).mean())
    return dict(psnr=10 * np.log10(255.0 ** 2 / max(mse, 1e-9)), pcc=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                mean_diff=float((a - b).mean()))


def rel(rows, base):
    for name, r in rows.items():
        for k in ("lap", "hair", "edge"):
            r[k + "_rel"] = r[k] / rows[base][k]


def table(rows, cols, title):
    out = [title, f"{'row':14} " + " ".join(f"{c:>8}" for c in cols)]
    for name, r in rows.items():
        out.append(f"{name:14} " + " ".join(f"{r[c]:8.3f}" if c in r else f"{'-':>8}" for c in cols))
    return out


def export(src, dst, size=(W0, H0)):
    tmp = dst + ".part.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                    "%dx%d" % size, "-r", "24", "-i", src, "-an", *ESRV, "-threads", "4", tmp], check=True)
    os.replace(tmp, dst)


def pair(srcs, size, crop, scale, dst):
    """hstack of the same crop of each raw yuv, enlarged with nearest neighbour."""
    cmd, parts = ["ffmpeg", "-y", "-v", "error", "-threads", "4"], []
    for i, src in enumerate(srcs):
        cmd += ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % size, "-r", "24", "-i", src]
        parts.append(f"[{i}:v]crop={crop},scale=iw*{scale}:ih*{scale}:flags=neighbor[v{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(srcs))) + f"hstack=inputs={len(srcs)}"
    tmp = dst + ".part.mp4"
    subprocess.run(cmd + ["-filter_complex", graph, "-frames:v", str(FRAMES), "-an", "-c:v", "libx264", "-preset",
                          "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", "mbtree=0", "-threads", "4",
                          tmp], check=True)
    os.replace(tmp, dst)


def text():
    os.makedirs(B, exist_ok=True)
    a, b, q = WINDOWS["text"]
    paths = {"own": l7.OWN, **{arm: f"{l7.OUT}/{arm}-text.yuv" for arm in l7.ARMS}}
    paths = {k: v for k, v in paths.items() if os.path.exists(v)}
    wins = {k: np.asarray(load_y(v, W0, H0)[:FRAMES, b:b + q, a:a + q]) for k, v in paths.items()}
    wins["device-own"] = np.asarray(load_y(DEV, W0, H0)[:FRAMES, b:b + q, a:a + q])
    rows, served = {}, {}
    for name, win in wins.items():
        rows[name] = {**pulse(win), **detail(win), **against(win, wins["own"]),
                      "still": corr(cells(win[T0 + 1]), cells(win[FRAMES - 1])),
                      "bg_vs_own": corr(cells(win[FRAMES - 1]), cells(wins["own"][FRAMES - 1]))}
    rel(rows, "own")
    for name, path in paths.items():
        mp4 = f"{B}/{name}-text-esrv.mp4"
        export(path, mp4)
        win = np.asarray(load_y(mp4, W0, H0)[:FRAMES, b:b + q, a:a + q])
        served[name] = {**pulse(win), **detail(win)}
    for name, r in served.items():
        r["psnr"] = against(np.asarray(load_y(f"{B}/{name}-text-esrv.mp4", W0, H0)[:FRAMES, b:b + q, a:a + q]),
                            np.asarray(load_y(f"{B}/own-text-esrv.mp4", W0, H0)[:FRAMES, b:b + q, a:a + q]))["psnr"]
    rel(served, "own")
    order = [k for k in ("own", "lz25", "lz50") if k in paths]
    if len(order) > 1:
        pair([paths[k] for k in order], (W0, H0), f"{q}:{q}:{a}:{b}", 4, f"{B}/pair-text-4x-{'_'.join(order)}.mp4")
    json.dump({"lossless": rows, "esrv": served}, open(f"{TAB}/rows-latent-extra.json", "w"), indent=1)
    cols = ["L", "plain", "R", "R_far", "N_prev", "N_next", "F", "lap_rel", "hair_rel", "edge_rel", "psnr", "pcc",
            "mean_diff", "still", "bg_vs_own"]
    out = table(rows, cols, "sign-text window (1150,300,192), frames 25..118, lossless; detail and PSNR/PCC against own "
                "(the CPU decode of the unsmoothed latents); device-own = the device's decode of the same latents")
    out += table(served, cols[:10] + ["psnr"], "the same after serving's export settings (esrv) of the tile-only "
                 "frame (black outside the tiles); detail against own's export")
    open(f"{TAB}/TABLE-LATENT-EXTRA.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def pick():
    rows = json.load(open(f"{P}/rows-latent.json"))
    holds = [a for a in l7.ARMS if rows.get(a, {}).get("worth_3_seeds")]
    return holds[0] if holds else "lz50"


def decode():
    import torch

    import pulse1340 as p

    os.makedirs(B, exist_ok=True)
    arm = pick()
    dst = f"{B}/{arm}-leaves-crop.yuv"
    if os.path.exists(dst):
        return p.log(arm, "leaves crop is there")
    torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_grad_enabled(False)
    vae = p.load_vae()
    (yi, yl, yo), (xi, xl, xo) = p.layout(vae, H0, W0)
    ys, xs = p.GROUPS["leaves"]
    box = (*p.valid_box(xi, xl, xo, xs), *p.valid_box(yi, yl, yo, ys))
    assert box[0] <= BOX[0] and BOX[1] <= box[1] and box[2] <= BOX[2] and BOX[3] <= box[3], box
    full = p.unpack(p.T1320 % "f6-eu")
    z = l7.smooth(full, l7.ARMS[arm])[:, :l7.KEEP].clone()
    p.wait_for_memory()
    stats = {}
    p.subset(vae, ("leaves",), stats)
    t0 = time.time()
    video = vae.decode(p.denorm(z).contiguous(), return_dict=False)[0]
    p.log(arm, "leaves decoded", tuple(video.shape), f"{time.time() - t0:.0f} s", json.dumps(stats))
    (y, u, v), _ = p.bt601(p.to_unit(video[:, :, :FRAMES]))
    x0, x1, y0, y1 = BOX
    p.write_yuv([y[:, y0:y1, x0:x1], u[:, y0 // 2:y1 // 2, x0 // 2:x1 // 2], v[:, y0 // 2:y1 // 2, x0 // 2:x1 // 2]], dst)
    json.dump({"arm": arm, "a": l7.ARMS[arm], "box": BOX, "valid_box": box, "frames": FRAMES,
               "seconds": time.time() - t0, **stats}, open(f"{B}/{arm}-leaves-crop.json", "w"))
    p.log(arm, "leaves crop written")


def planes(path, w, h, n):
    raw = np.memmap(path, np.uint8, "r").reshape(-1, w * h * 3 // 2)[:n]
    c = w * h // 4
    return (raw[:, :w * h].reshape(-1, h, w), raw[:, w * h:w * h + c].reshape(-1, h // 2, w // 2),
            raw[:, w * h + c:].reshape(-1, h // 2, w // 2))


def rgb(y, u, v):
    yy = (y.astype(np.float32) - 16) / 219
    cb, cr = [(c.astype(np.float32).repeat(2, 0).repeat(2, 1) - 128) / 224 for c in (u, v)]
    out = np.stack([yy + 1.402 * cr, yy - 0.344136 * cb - 0.714136 * cr, yy + 1.772 * cb], -1)
    return (out.clip(0, 1) * 255 + 0.5).astype(np.uint8)


def crops(ref, arm, t, box, dst, scale=2):
    """ref | arm of one frame and one box (crop coordinates, even), enlarged with nearest neighbour."""
    from PIL import Image

    x0, x1, y0, y1 = box
    tiles = [rgb(p[0][t, y0:y1, x0:x1], p[1][t, y0 // 2:y1 // 2, x0 // 2:x1 // 2], p[2][t, y0 // 2:y1 // 2, x0 // 2:x1 // 2])
             for p in (ref, arm)]
    gap = np.full((y1 - y0, 4, 3), 255, np.uint8)
    img = np.concatenate([tiles[0], gap, tiles[1]], 1).repeat(scale, 0).repeat(scale, 1)
    Image.fromarray(img).save(dst)


def leaves(arm=None, arm_path=None):
    os.makedirs(B, exist_ok=True)
    arm = arm or pick()
    arm_path = arm_path or f"{B}/{arm}-leaves-crop.yuv"
    x0, x1, y0, y1 = BOX
    w, h = x1 - x0, y1 - y0
    dev = planes(DEV, W0, H0, FRAMES)
    ref = (np.ascontiguousarray(dev[0][:, y0:y1, x0:x1]), np.ascontiguousarray(dev[1][:, y0 // 2:y1 // 2, x0 // 2:x1 // 2]),
           np.ascontiguousarray(dev[2][:, y0 // 2:y1 // 2, x0 // 2:x1 // 2]))
    ref_path = f"{B}/own-device-leaves-crop.yuv"
    with open(ref_path, "wb") as f:
        for t in range(FRAMES):
            for pl in ref:
                f.write(pl[t].tobytes())
    arm_p = planes(arm_path, w, h, FRAMES)
    a, b, q = WINDOWS["leaves"]
    lw = (a - x0, a - x0 + q, b - y0, b - y0 + q)
    hd = (HEAD[0] - x0, HEAD[1] - x0, HEAD[2] - y0, HEAD[3] - y0)
    rows = {}
    for box_name, (bx0, bx1, by0, by1) in (("leaves", lw), ("head", hd)):
        wr, wa = np.asarray(ref[0][:, by0:by1, bx0:bx1]), np.asarray(arm_p[0][:, by0:by1, bx0:bx1])
        for name, win in ((f"{box_name} own-dev", wr), (f"{box_name} {arm}", wa)):
            f32 = win.astype(np.float32)
            rows[name] = {**pulse(win), **detail(win), **against(win, wr),
                          "motion": float(np.abs(f32[T0 + 1:] - f32[T0:-1]).mean())}
        for k in ("lap", "hair", "edge"):
            rows[f"{box_name} {arm}"][k + "_rel"] = rows[f"{box_name} {arm}"][k] / rows[f"{box_name} own-dev"][k]
            rows[f"{box_name} own-dev"][k + "_rel"] = 1.0
    # ghost fit on the head: the arm's frame as a mix of the reference's frame and its frames one latent step away
    hr = ref[0][:, hd[2]:hd[3], hd[0]:hd[1]].astype(np.float32)
    ha = arm_p[0][:, hd[2]:hd[3], hd[0]:hd[1]].astype(np.float32)
    ts = np.arange(T0 + 1 + LAG, FRAMES - LAG)
    A = np.stack([hr[ts].ravel(), hr[ts - LAG].ravel(), hr[ts + LAG].ravel(), np.ones(hr[ts].size, np.float32)], 1)
    c, *_ = np.linalg.lstsq(A.astype(np.float64), ha[ts].ravel().astype(np.float64), rcond=None)
    res_mix = float(np.sqrt(((A @ c - ha[ts].ravel()) ** 2).mean()))
    res_plain = float(np.sqrt(((hr[ts] - ha[ts]) ** 2).mean()))
    move = np.abs(hr[ts] - hr[ts - LAG]).mean((1, 2))
    ghost = dict(c0=float(c[0]), c_prev=float(c[1]), c_next=float(c[2]), offset=float(c[3]),
                 share=float((c[1] + c[2]) / (c[0] + c[1] + c[2])), rms_after_fit=res_mix, rms_against_ref=res_plain,
                 head_change_over_4_frames=float(move.mean()))
    # 2x crops: the three frames where the head moved most over one latent step (12 or more frames apart), one leaves frame
    picked = []
    for i in np.argsort(-move):
        if all(abs(int(ts[i]) - t) >= 12 for t in picked):
            picked.append(int(ts[i]))
        if len(picked) == 3:
            break
    files = []
    for t in picked:
        files.append(f"{B}/crop-head-2x-f{t:03d}-own-device_{arm}.png")
        crops(ref, arm_p, t, hd, files[-1])
    files.append(f"{B}/crop-leaves-2x-f{picked[0]:03d}-own-device_{arm}.png")
    crops(ref, arm_p, picked[0], lw, files[-1])
    mp4 = f"{B}/pair-leaves-head-2x-own-device_{arm}.mp4"
    pair([ref_path, arm_path], (w, h), f"{w}:{h}:0:0", 2, mp4)
    files.append(mp4)
    json.dump({"arm": arm, "box": BOX, "head": HEAD, "rows": rows, "ghost": ghost, "crop_frames": picked, "files": files},
              open(f"{TAB}/rows-latent-b.json", "w"), indent=1)
    cols = ["L", "plain", "R", "R_far", "N_prev", "N_next", "F", "motion", "lap_rel", "hair_rel", "edge_rel", "psnr",
            "pcc", "mean_diff"]
    out = table(rows, cols, f"{arm} decode of the leaves tiles against the DEVICE decode of the unsmoothed latents "
                f"(own-dev), frames 25..118, lossless. leaves = window (0,270,192), still; head = box x {HEAD[0]}..{HEAD[1]} "
                f"y {HEAD[2]}..{HEAD[3]}, moving. The pulse rows on the head are motion, not the pulse.")
    out.append("ghost fit on the head, arm[t] = c0 ref[t] + c_prev ref[t-4] + c_next ref[t+4] + offset: "
               + " ".join(f"{k} {v:.3f}" for k, v in ghost.items()))
    out.append("crops (left the device decode unsmoothed, right the arm): " + " ".join(os.path.basename(f) for f in files))
    open(f"{TAB}/TABLE-LATENT-B.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"text": text, "decode": decode, "leaves": leaves}[sys.argv[1]](*sys.argv[2:])
