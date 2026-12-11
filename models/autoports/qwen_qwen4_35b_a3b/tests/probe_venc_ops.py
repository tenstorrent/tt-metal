# SPDX-License-Identifier: Apache-2.0
"""Op-level time profile of the device vision tower (tt/vision_tt.py) for one image size: every ttnn op the tower
calls is wrapped with a device synchronize + timer (inflates totals by the sync cost, but ranks the ops).
Run: python -m models.autoports.qwen_qwen4_35b_a3b.tests.probe_venc_ops --synth max8mp [--synth2 typ1k]"""

import argparse
import collections
import json
import os
import time

import torch

V = os.environ.get("QWEN4_VIS_HOME", "/home/mvasiljev/qwen4_runner/vision")
OPS = ("matmul", "max", "subtract", "exp", "typecast", "slice", "add", "multiply", "reciprocal", "concat", "transpose",
       "all_gather", "permute", "reshape", "gelu", "clone", "deallocate", "from_torch", "to_torch", "rsqrt", "sum")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="max8mp,typ1k")
    ap.add_argument("--out", default=f"{V}/results/probe_venc_ops.json")
    a = ap.parse_args()
    from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT
    from models.autoports.qwen_qwen4_35b_a3b.tests.test_vision_tt import synth
    from models.autoports.qwen_qwen4_35b_a3b.tt import vision_host as VH
    from models.autoports.qwen_qwen4_35b_a3b.tt import vision_tt as VT
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    import ttnn

    host = VH.Qwen4VisionHost.from_checkpoint(os.environ.get("QWEN4_CKPT", CKPT))
    mesh = open_mesh("torus")
    res = {}
    try:
        dev = VT.Qwen4VisionTT(mesh, host)
        orig = {n: getattr(ttnn, n) for n in OPS if hasattr(ttnn, n)}
        acc = collections.defaultdict(lambda: [0, 0.0])

        def wrap(n, f):
            def g(*args, **kw):
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                r = f(*args, **kw)
                ttnn.synchronize_device(mesh)
                e = acc[n]
                e[0] += 1
                e[1] += time.perf_counter() - t0
                return r
            return g

        for sn in a.synth.split(","):
            pix, g = synth(sn)
            dev(pix, g)  # warm (compile)
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            dev(pix, g)
            ttnn.synchronize_device(mesh)
            plain = time.perf_counter() - t0
            for n, f in orig.items():
                setattr(ttnn, n, wrap(n, f))
            acc.clear()
            t0 = time.perf_counter()
            dev(pix, g)
            synced = time.perf_counter() - t0
            for n, f in orig.items():
                setattr(ttnn, n, f)
            top = sorted(((n, c, s) for n, (c, s) in acc.items()), key=lambda x: -x[2])
            res[sn] = dict(tokens=int(g.prod()) // 4, plain_s=plain, synced_s=synced,
                           ops={n: dict(calls=c, s=round(s, 4)) for n, c, s in top})
            print(f"[ops] {sn}: plain {plain:.2f} s, synced {synced:.2f} s", flush=True)
            for n, c, s in top[:12]:
                print(f"   {n:12s} {c:6d} calls {s:8.3f} s", flush=True)
        dev.close()
    finally:
        close_mesh(mesh)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
