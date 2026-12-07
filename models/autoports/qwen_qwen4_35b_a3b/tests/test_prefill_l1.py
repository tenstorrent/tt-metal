# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Serving requirement: after a prefill call returns, prefill holds NO plain-L1 allocations (the decode stack
re-allocates its L1 at fixed addresses after prefill; cached program semaphores etc. must live in L1_SMALL or DRAM).
Checks ttnn.get_memory_view(mesh, L1) before the first prefill call == after the first (compile) and the second call,
on layers 0-3 (GDN, PLE, QSA with the device QSA stage) and a chunked call (chunk < prompt); and that DRAM bytes
allocated after a repeated call (carry.release()) == after the first call of that chunk size (no per-call buffer
survives run(); a new chunk size adds programs, whose kernel binaries live in DRAM).

  SNAPSHOT=1 tools/devjob.sh pf_l1 600 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_l1.py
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


def view(mesh, bt=None):
    v = ttnn.get_memory_view(mesh, bt or ttnn.BufferType.L1)
    keys = [k for k in dir(v) if not k.startswith("_")]
    return {k: str(getattr(v, k)) for k in keys if not callable(getattr(v, k))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=1000)
    ap.add_argument("--layers", type=int, default=4)
    a = ap.parse_args()
    ids = torch.tensor(json.load(open(os.path.join(GOLD, "index.json")))["token_ids"][: a.S])
    mesh = open_mesh()
    ok = True
    try:
        from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

        qls = [L for L in range(a.layers) if L in PF.QSA_LAYERS]
        st = DeviceState(mesh, B=1, max_ctx=a.S + 256, layers=qls)
        qsa = QsaPrefill(mesh, st, layers=qls) if qls else None
        pf = PF.Prefill(mesh, layers=range(a.layers), head=False, qsa=qsa)
        stream = torch.randn(a.S, 4 * 2048, generator=torch.Generator().manual_seed(0))  # no embedding without the head
        ttnn.synchronize_device(mesh)
        v0 = view(mesh)
        print("L1 before:", v0)
        dref = {}
        calls = (("first call (compile)", 1024), ("second call", 1024), ("chunked call (512, compile)", 512),
                 ("chunked call (512) again", 512))  # fmt: skip
        for name, chunk in calls:
            carry, _ = pf.run(ids, chunk=chunk, logits=False, stream=stream)
            carry.release()
            ttnn.synchronize_device(mesh)
            v = view(mesh)
            same = v == v0
            ok &= same
            diff = {k: (v0.get(k), v[k]) for k in v if v0.get(k) != v[k]}
            print(f"L1 after {name}: equal {same}" + ("" if same else f"; changed {diff}"))
            # DRAM: the first call of a chunk shape creates persistent caches (programs incl. their DRAM kernel
            # binaries, CCL semaphores, lazily built kernels); a repeat (after carry.release()) must leave DRAM as the
            # first call of that shape left it (no per-call leak)
            d = view(mesh, ttnn.BufferType.DRAM)
            d1 = dref.setdefault(chunk, d)
            if d1 is not d:
                dsame = {k: d[k] for k in d if "allocated" in k} == {k: d1[k] for k in d1 if "allocated" in k}
                ok &= dsame
                print(f"DRAM allocated after {name} == after the first call of chunk {chunk}: {dsame}"
                      + ("" if dsame else f" ({d1.get('total_bytes_allocated_per_bank')} -> "
                                          f"{d.get('total_bytes_allocated_per_bank')})"))  # fmt: skip
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
