# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill dense weights from the decode copy: a decode Matvec (tt/mk/matvec.py, built by MkBuilder) gathered to a
standard [K, N] TILE tensor (tt/prefill_gather.py) must equal ttnn.from_torch of the same weight byte for byte;
then the gather's time per layer-sized weight (the cost prefill pays per layer and chunk for holding one copy).

  tools/devjob.sh pf_gather 600 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_gather.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, XFeed  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import (  # noqa: E402
    Gather,
    inv_perm_table,
    matvec_words,
    unpermute_cols,
    upload_table,
)

PRODUCER = (4, 4)
SHAPES = {"gdn_in": (2048, 3088), "gdn_out": (1024, 2048), "sh_gu": (2048, 256), "qsa_qkv": (2048, 3200)}
DT = {"bf8": (ttnn.bfloat8_b, 1088), "bf16": (ttnn.bfloat16, 2048)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wdtype", default="bf8")
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    dt, tb = DT[a.wdtype]
    mesh = open_mesh()
    ok = True
    try:
        g = Gather(mesh)
        for name, (K, N) in SHAPES.items():
            torch.manual_seed(0)
            b = MkBuilder(mesh, batch=1, rpb=3)
            xp = torch.zeros(1, 1, b.tr, K)
            xd = ttnn.from_torch(xp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([b.tr, TILE]),
                                 device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
            w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
            xf = b.add(XFeed("x", PRODUCER, K, x_dram=xd))
            mv = b.add(Matvec("mv", w, xf, wdtype=a.wdtype, out_dtype="bf16"))
            b.build()
            kt, nt = K // 32, -(-N // 32)
            s, d = matvec_words(mv)
            tab = upload_table(mesh, s, d)
            out = ttnn.empty([1, 1, kt * 32, nt * 32], dt, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)

            def run():
                g.run(tab, len(s), tb, [(mv.wt, 1, mv.shard_tiles), (out, 0, 1)])

            run()
            ttnn.synchronize_device(mesh)
            t0 = time.time()
            for _ in range(a.reps):
                run()
            ttnn.synchronize_device(mesh)
            dtm = (time.time() - t0) / a.reps
            wp = torch.zeros(4, 1, kt * 32, nt * 32)
            for c in range(4):
                wp[c, 0, :K, :N] = w[c]
            ref = ttnn.from_torch(
                wp, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
            )
            eq = []
            for c, (o, r) in enumerate(zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(ref))):
                eq.append(bool(torch.equal(ttnn.to_torch(o), ttnn.to_torch(r))))
            byts = len(s) * tb
            print(f"{name} [{K}, {N}] {a.wdtype}: equal per chip {eq}; gather {dtm * 1e6:.1f} us for {byts / 1e6:.2f} MB "
                  f"({2 * byts / dtm / 1e9:.0f} GB/s read+write)", flush=True)  # fmt: skip
            ok &= all(eq)
            if name == "gdn_in":  # the decode in_proj columns are permuted inside tiles: gather + exact un-permute
                from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import in_proj_perm

                perm = in_proj_perm()
                inv = inv_perm_table(mesh, perm, nt * 32)
                u = unpermute_cols(out, inv)
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                for _ in range(a.reps):
                    ttnn.deallocate(unpermute_cols(out, inv))
                ttnn.synchronize_device(mesh)
                du = (time.time() - t0) / a.reps
                # reference: the decode weight is w[:, perm] (layer.GdnLayerWeights); natural = dequantized[:, inv]
                eqp = []
                for c, (o, r) in enumerate(zip(ttnn.get_device_tensors(u), ttnn.get_device_tensors(ref))):
                    dq = ttnn.to_torch(r).float().reshape(kt * 32, nt * 32)
                    nat = torch.zeros_like(dq)
                    nat[:, perm] = dq[:, : len(perm)]
                    nat[:, len(perm) :] = dq[:, len(perm) :]
                    eqp.append(bool(torch.equal(ttnn.to_torch(o).float().reshape(kt * 32, nt * 32), nat)))
                print(f"  gdn_in un-permute to bf16: equal per chip {eqp}; {du * 1e3:.3f} ms", flush=True)
                ok &= all(eqp)
                ttnn.deallocate(u)
                ttnn.deallocate(inv)
            for t in (tab, out, xd):
                ttnn.deallocate(t)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
