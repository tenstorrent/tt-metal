# SPDX-License-Identifier: Apache-2.0
"""E1/E2: device vision tower (tt/vision_tt.py) vs the fp32 oracle rows, side by side with the served host tower
(fp32 on vLLM's bf16 pixels), plus warm timings for a typical (~1K tokens) and the max (8 MP cap) image.

Gate (BRIEF): device rows at least as close to the oracle as the host tower. Metrics per image: rel Frobenius error,
per-row cosine min / mean, max |d|.
Synthetic images (typ1k: 64x64 patches = 1024 tokens; max8mp: 180x182 patches = 8190 tokens): random uint8 pixels;
reference = host fp32 tower on the exact pixels (== HF eager bit-exact, F1), cached under results/.

Run: python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_vision_tt [--cases ...] [--synth typ1k,max8mp]
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

V = os.environ.get("QWEN4_VIS_HOME", "/home/mvasiljev/qwen4_runner/vision")


def metrics(y, ref):
    d = y.float() - ref.float()
    cos = F.cosine_similarity(y.float(), ref.float(), dim=-1)
    return dict(rel=float(d.norm() / ref.norm()), cos_min=float(cos.min()), cos_mean=float(cos.mean()),
                maxabs=float(d.abs().max()))  # fmt: skip


def synth(name):
    h, w = {"typ1k": (64, 64), "max8mp": (180, 182), "typ300": (30, 40)}[name]
    g = torch.Generator().manual_seed(1234)
    u = torch.randint(0, 256, (h * w, 1536), generator=g).float()
    return u / 127.5 - 1, torch.tensor([[1, h, w]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="chart,text,shapes,table,tall")
    ap.add_argument("--synth", default="typ1k,max8mp")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--no-px32", action="store_true")
    ap.add_argument("--out", default=f"{V}/results/e1_vision_tt.json")
    a = ap.parse_args()

    from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT
    from models.autoports.qwen_qwen4_35b_a3b.tt import vision_host as VH
    from models.autoports.qwen_qwen4_35b_a3b.tt import vision_tt as VT
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    torch.set_num_threads(int(os.environ.get("QWEN4_VENC_THREADS", "8")))
    host = VH.Qwen4VisionHost.from_checkpoint(os.environ.get("QWEN4_CKPT", CKPT))
    items = []
    for cs in [c for c in a.cases.split(",") if c]:
        px = torch.load(f"{V}/ref/pixels/{cs}.pt")
        items.append((cs, px["pixel_values"], px["image_grid_thw"], torch.load(f"{V}/ref/oracle/{cs}.pt")["img_emb"]))
    for sn in [s for s in a.synth.split(",") if s]:
        pix, g = synth(sn)
        cache = f"{V}/results/e1_ref_{sn}.pt"
        if os.path.exists(cache):
            ref = torch.load(cache)
        else:
            t0 = time.time()
            ref = host(pix, g)
            torch.save(ref, cache)
            print(f"[e1] host fp32 reference {sn}: {ref.shape[0]} tok in {time.time() - t0:.0f} s", flush=True)
        items.append((sn, pix, g, ref))

    import ttnn

    from models.autoports.qwen_qwen4_35b_a3b.tt.generator import DramPeak, _alloc_bytes

    mesh = open_mesh("torus")
    res = {}
    try:
        d0 = _alloc_bytes(mesh)[0]  # per chip
        t0 = time.time()
        dev = VT.Qwen4VisionTT(mesh, host, px_exact=not a.no_px32)
        d1 = _alloc_bytes(mesh)[0]
        res["_dram"] = dict(weights_gb_per_chip=(d1 - d0) / 1e9)
        print(f"[e1] device tower loaded in {time.time() - t0:.0f} s; weights {(d1 - d0) / 1e9:.3f} GB/chip "
              f"(sp={dev.sp}, split={VT.SPLIT})", flush=True)  # fmt: skip
        for name, pix, g, ref in items:
            pix16 = pix.to(torch.bfloat16)  # what vLLM hands the model
            r = {"tokens": int(ref.shape[0]), "grid": g.reshape(-1).tolist()}
            if name in a.cases.split(","):  # served host tower numbers (synthetic refs ARE the host tower)
                t0 = time.time()
                r["host"] = metrics(host(pix16, g), ref)
                r["host_s"] = time.time() - t0
            times = []
            pk = DramPeak(mesh)
            for k in range(a.reps):
                t0 = time.time()
                y = dev(pix16, g)
                ttnn.synchronize_device(mesh)
                times.append(time.time() - t0)
            pk.stop()
            r["dev"] = metrics(y, ref)
            r["dev_s"] = times
            r["peak_act_gb_per_chip"] = (pk.peak - d1) / 1e9
            res[name] = r
            hs = r.get("host")
            print(f"[e1] {name:7s} tok {r['tokens']:5d}  dev rel {r['dev']['rel']:.2e} cos_min {r['dev']['cos_min']:.6f}"
                  f" max {r['dev']['maxabs']:.3f}  |  host rel {hs['rel'] if hs else float('nan'):.2e}"
                  f" cos_min {hs['cos_min'] if hs else float('nan'):.6f}  |  dev s {['%.2f' % t for t in times]}"
                  f" host s {r.get('host_s', float('nan')):.1f}  peak act {r['peak_act_gb_per_chip']:.2f} GB/chip", flush=True)  # fmt: skip
    finally:
        json.dump(res, open(a.out, "w"), indent=1)
        close_mesh(mesh)


if __name__ == "__main__":
    main()
