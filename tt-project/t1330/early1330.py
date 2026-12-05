"""early1330.py: task #1330's early read on the chunks decoded before the chain was stopped (frames 0 to 17*N - 1).

  fasth3-cpu python -I -B early1330.py

The sign-text region of each overlap's CPU decode is pasted into the device's float-join frames (the same background
for every arm), then every arm goes through serving's export (x264, and x264 with the sharpen), as chain1330.sh
would have done on the whole clip. Rows: change per frame on the sign-text window, from frame 25 on.
Writes OUT/early-export.json, keeps two exported clips for a look and removes the rest.
"""
import json
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ovl1330 as o  # noqa: E402
import vae17  # noqa: E402
import wobble1320 as w  # noqa: E402

OUT = "/home/smarton/fasth3/private/erosmax-wobble-overlap"
DATA = "/home/smarton/fasth3/data/t1330/early"


def levels(win):
    s = w.series(win)
    t = np.arange(len(s))
    late = t >= 25
    return {"frames": int(len(s)), "mean": round(float(s[late].mean()), 3),
            "chunk_starts": [round(float(s[i]), 3) for i in t[late & np.isin(t % 17, (0, 1))]],
            "latent_starts_5_9_13": round(float(s[late & np.isin(t % 17, (5, 9, 13))].mean()), 3),
            "plain": round(float(s[late & ~np.isin(t % 17, (0, 1, 5, 9, 13))].mean()), 3)}


def main():
    os.makedirs(DATA, exist_ok=True)
    geo, dev = o.Geo(), o.device_clip()
    n = min(sum(os.path.exists(o.reg_path(k, "text", i)) for i in range(o.CLIPS)) for k in o.OVERLAPS)
    frames = 17 * n
    y0, y1, x0, x1 = geo.valid("text")
    wx, wy, size = w.WINDOWS["text"]
    srcs = {"dev": f"{DATA}/dev.yuv"}
    with open(srcs["dev"], "wb") as f:
        f.write(np.asarray(dev[:frames]).tobytes())
    for k in o.OVERLAPS:
        real = [torch.from_numpy(np.load(o.reg_path(k, "text", i))) for i in range(n)]
        dec = o.Join(k, iter(real + [real[-1]] * (o.CLIPS - n)))._decode(torch.zeros(1, 1, 72, 1, 1))[:, :, :frames]
        y, u, v = vae17.bt601(vae17.to_unit(dec))
        srcs[f"ov{k}"] = f"{DATA}/ov{k}.yuv"
        with open(srcs[f"ov{k}"], "wb") as f:
            for t in range(frames):
                fr = np.array(dev[t])
                yp = fr[: o.H]
                up = fr[o.H : o.H + o.H // 4].reshape(o.H // 2, o.W // 2)
                vp = fr[o.H + o.H // 4 :].reshape(o.H // 2, o.W // 2)
                yp[y0:y1, x0:x1] = y[t]
                up[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = u[t]
                vp[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = v[t]
                f.write(fr.tobytes())
    res = {"what": f"task 1330 early read: frames 0-{frames - 1} ({n} of {o.CLIPS} chunks), sign-text window, change per frame "
                   "from frame 25 on; a part of the clip, not the rule's whole-clip F",
           "wobble1320_sha256": o.WOBBLE_SHA, "rows": {}, "psnr_window_vs_ov2_same_export": {}}
    wins = {}
    for e in ("lossless", "x264", "sharp"):
        for name, src in srcs.items():
            path = src
            if e != "lossless":
                path = f"{DATA}/{name}.{e}.mp4"
                w.export(src, path, e == "sharp")
            for scale in ("gray", "y"):
                win = w.gray(path, scale)[:, wy : wy + size, wx : wx + size]
                res["rows"][f"{name}/{e}/{scale}"] = levels(win)
                if scale == "y":
                    wins[name, e] = win
            r = res["rows"][f"{name}/{e}/gray"]
            print(f"{name:4s} {e:8s} mean {r['mean']:.3f} chunk starts {r['chunk_starts']} latent starts {r['latent_starts_5_9_13']:.3f}"
                  f" plain {r['plain']:.3f} | stored Y mean {res['rows'][f'{name}/{e}/y']['mean']:.3f}", flush=True)
        for k in (3, 4):
            res["psnr_window_vs_ov2_same_export"][f"ov{k}/{e}"] = o.psnr(wins[f"ov{k}", e], wins["ov2", e])
        b = {name: res["rows"][f"{name}/{e}/gray"]["mean"] for name in srcs}
        print(f"  {e}: change against overlap 2: overlap 3 {100 * (b['ov3'] / b['ov2'] - 1):+.0f}%, overlap 4 "
              f"{100 * (b['ov4'] / b['ov2'] - 1):+.0f}%; PSNR to overlap 2 {res['psnr_window_vs_ov2_same_export'][f'ov3/{e}']} / "
              f"{res['psnr_window_vs_ov2_same_export'][f'ov4/{e}']} dB", flush=True)
    json.dump(res, open(f"{OUT}/early-export.json", "w"), indent=1)
    for name in ("ov2", "ov4"):
        shutil.copyfile(f"{DATA}/{name}.sharp.mp4", f"{OUT}/early-{name}.sharp.mp4")
    shutil.rmtree(DATA)
    print("done", flush=True)


if __name__ == "__main__":
    main()
