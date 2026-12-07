# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Chunk-length buckets (Prefill(buckets=...)): (1) a chunk padded up to a bucket == the same chunk at its ROWQ
padding (stream_out per layer on the N valid rows, GDN state, PLE carry) on layers 0-3 (GDN, PLE, QSA device stage);
(2) after warm(), prompts of other lengths (partial chunks, a continuation chunk) add no program-cache entries (no
program compiled, no CCL semaphore created at serve time).

  SNAPSHOT=1 tools/devjob.sh pf_bucket 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_bucket.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

GOLD = "/home/ubuntu/bringup/ref/goldens/prefill_S4096"


def cmp(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    if torch.equal(a, b):
        return "bitwise", True
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rel = ((a - b).norm() / b.norm()).item()
    return f"pcc {pcc:.7f} rel {rel:.1e}", pcc > 0.99999


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--N", type=int, default=1000)
    a = ap.parse_args()
    ids_all = torch.tensor(json.load(open(os.path.join(GOLD, "index.json")))["token_ids"])
    mesh = open_mesh()
    ok = True
    try:
        from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

        qls = [L for L in range(a.layers) if L in PF.QSA_LAYERS]
        st = DeviceState(mesh, B=2, max_ctx=4096, layers=qls)
        qsa = QsaPrefill(mesh, st, layers=qls) if qls else None
        pf = PF.Prefill(mesh, layers=range(a.layers), head=True, qsa=qsa)  # embedding (no stream) + warm()'s logits
        pfb = PF.Prefill(mesh, layers=range(a.layers), head=True, qsa=qsa, buckets=(128, 512, 2048))
        ids = ids_all[: a.N]
        # (1) padded to the 2048 bucket == ROWQ padding (1024 rows)
        ra, rb = {}, {}
        ca, _ = pf.run(ids, chunk=2048, rec=ra, logits=False)
        cb, _ = pfb.run(ids, chunk=2048, rec=rb, logits=False)
        print(f"N {a.N}: rows {pf.padded(a.N)} (ROWQ) vs {pfb.padded(a.N)} (bucket)")
        for L in range(a.layers):
            s, good = cmp(rb[L][0]["stream_out"][: a.N], ra[L][0]["stream_out"][: a.N])
            print(f"  layer {L} stream_out: {s}")
            ok &= good
        ea, eb = pf.export_state(ca), pfb.export_state(cb)
        for L in ea:
            for k in ea[L]:
                s, good = cmp(eb[L][k], ea[L][k])
                print(f"  layer {L} {k}: {s}")
                ok &= good
        ca.release()
        cb.release()
        # (2) program cache after warm()
        pfb.warm(slot=1)
        ttnn.synchronize_device(mesh)
        n0 = mesh.num_program_cache_entries()
        for name, n, chunk in (("N 1000", 1000, 2048), ("N 300", 300, 2048), ("N 130", 130, 2048),
                               ("N 1700 in chunks of 512", 1700, 512), ("N 2048", 2048, 2048)):  # fmt: skip
            c, _ = pfb.run(ids_all[:n], chunk=chunk, slot=1, logits=False)
            c.release()
            ttnn.synchronize_device(mesh)
            n1 = mesh.num_program_cache_entries()
            print(f"after warm(): {name}: program cache entries {n0} -> {n1}")
            ok &= n1 == n0
            n0 = n1
        # a prefix-cache resume (continuation chunks at a nonzero position; with Opts.abs_cuts a short first chunk)
        for cut, n, chunk in ((300, 1700, 512), (1000, 2000, 2048)):
            c, _ = pfb.run(ids_all[:cut], chunk=chunk, slot=1, logits=False)
            c, _ = pfb.run(ids_all[cut:n], carry=c, chunk=chunk, slot=1, logits=False)
            chs = [s for s, _ in pfb.timing["chunks"][-4:]]
            c.release()
            ttnn.synchronize_device(mesh)
            n1 = mesh.num_program_cache_entries()
            print(f"after warm(): resume at {cut} to {n} in chunks of {chunk} (abs_cuts {int(pfb.o.abs_cuts)}, last "
                  f"chunks {chs}): program cache entries {n0} -> {n1}")  # fmt: skip
            ok &= n1 == n0
            n0 = n1
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
