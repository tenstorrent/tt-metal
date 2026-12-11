# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PfTopK (kernels/prefill/pf_topk.cpp) vs ttnn.topk(8, sorted, stable) on fp32 logits [1, 1, Sl, 256]: values and
ids of columns 0..7 bitwise equal (random rows, rows with ties, +-0, all-equal rows), and device time per call.

  tools/devrun.sh NAME 600 bash run.sh  (python models/autoports/qwen_qwen4_35b_a3b/tests/test_pf_topk.py)
"""

from __future__ import annotations

import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gr import PfTopK


def timed(fn, n=50):
    fn()
    ttnn.synchronize_device(fn.mesh)
    t0 = time.time()
    for _ in range(n):
        fn()
    ttnn.synchronize_device(fn.mesh)
    return (time.time() - t0) / n * 1e6


def main():
    mesh = open_mesh()
    ok = True
    try:
        tk = PfTopK(mesh)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        torch.manual_seed(0)
        for Sl in (32, 128, 256, 1024, 2048):
            x = torch.randn(Sl, 256) * 3
            x[1, :] = 0.5  # all equal
            x[2, 10:20] = x[2].max() + 1  # ties at the top
            x[3, 5] = -0.0
            x[3, 9] = 0.0
            x[3, :] = torch.where(torch.arange(256) % 3 == 0, torch.zeros(256), -torch.rand(256))
            x[4, :] = torch.round(x[4] * 2) / 2  # many ties
            if Sl > 40:
                x[40:, :] = torch.round(x[40:] * 4) / 4
            lg = ttnn.from_torch(x.reshape(1, 1, Sl, 256), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 mesh_mapper=rep)  # fmt: skip
            v0, i0 = ttnn.topk(lg, 8, dim=-1, largest=True, sorted=True, stable=True)
            v1, i1 = tk.run(lg)
            a = ttnn.to_torch(ttnn.get_device_tensors(v0)[0]).reshape(Sl, -1)[:, :8]
            b = ttnn.to_torch(ttnn.get_device_tensors(v1)[0]).reshape(Sl, -1)[:, :8]
            ia = ttnn.to_torch(ttnn.get_device_tensors(i0)[0]).reshape(Sl, -1)[:, :8].long()
            ib = ttnn.to_torch(ttnn.get_device_tensors(i1)[0]).reshape(Sl, -1)[:, :8].long()
            veq = torch.equal(a.view(torch.int32), b.view(torch.int32))
            ieq = torch.equal(ia, ib)
            bad = (ia != ib).any(1).nonzero().flatten()[:5].tolist()
            print(
                f"Sl {Sl}: ttnn ids dtype {i0.dtype}; values bitwise {veq}, ids equal {ieq}; first differing rows {bad}"
            )
            for r in bad[:2]:
                print(f"  row {r}: ttnn {ia[r].tolist()} / {a[r].tolist()}\n  ours {ib[r].tolist()} / {b[r].tolist()}")
            ok = ok and veq and ieq

            def f0():
                ttnn.topk(lg, 8, dim=-1, largest=True, sorted=True, stable=True)

            def f1():
                tk.run(lg)

            f0.mesh = f1.mesh = mesh
            print(f"Sl {Sl}: us/call ttnn.topk {timed(f0):.1f}, PfTopK {timed(f1):.1f}", flush=True)
        print("PASS" if ok else "FAIL")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
