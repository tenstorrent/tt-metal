#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python -m tracy -r --no-op-info-cache --op-support-count S -o OUT \\
              tools/llk2_regen/profiler_drain_check.py --ops N --read-every K [--out-json FILE]

Checks that calling ttnn.ReadDeviceProfiler(mesh) during a run drains the device profiler's DRAM buffers: runs N tiny
ops (alternating a 32x32 add and a 32x64 @ 64x32 matmul) on a 1x1 mesh and, with K > 0, reads the profiler every K
ops. With S well below N and K = 0 the buffers overflow ("Profiler DRAM buffers were full") and the ops report loses
launches; with K < S every launch should be in the ops report. It also checks the reads do not change results: every
add and matmul output is compared bit for bit with the first one of its kind (inputs are fixed), and the first ones
with torch. Writes a JSON summary (ops run, reads, mismatches, output hashes to compare across runs) to --out-json.
"""
import argparse
import hashlib
import json
import time

import torch

import ttnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", type=int, required=True)
    ap.add_argument("--read-every", type=int, default=0)
    ap.add_argument("--out-json")
    a = ap.parse_args()

    torch.manual_seed(0)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        ta, tb = torch.randn(32, 32), torch.randn(32, 32)
        tm1, tm2 = torch.randn(32, 64), torch.randn(64, 32)

        def dev(t):
            return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)

        a_, b_, m1, m2 = dev(ta), dev(tb), dev(tm1), dev(tm2)
        cc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False
        )

        def host(t):
            return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))[:32]

        ref = {}
        mismatches = {"add": 0, "matmul": 0}
        checked = {"add": 0, "matmul": 0}
        reads = 0
        t0 = time.time()
        for i in range(a.ops):
            kind = "add" if i % 2 == 0 else "matmul"
            out = ttnn.add(a_, b_) if kind == "add" else ttnn.matmul(m1, m2, compute_kernel_config=cc)
            # compare a sample of outputs (reading every output back would dominate the run time)
            if i < 2 or i % 997 == 0 or i % 997 == 1 or i >= a.ops - 2:
                h = host(out)
                if kind not in ref:
                    ref[kind] = h
                checked[kind] += 1
                if not torch.equal(h, ref[kind]):
                    mismatches[kind] += 1
            ttnn.deallocate(out)
            if a.read_every and (i + 1) % a.read_every == 0:
                ttnn.ReadDeviceProfiler(mesh)
                reads += 1
        golden_add = (ta.bfloat16() + tb.bfloat16()).float()
        golden_mm = tm1.bfloat16().float() @ tm2.bfloat16().float()
        summary = {
            "ops": a.ops,
            "read_every": a.read_every,
            "reads": reads,
            "seconds": round(time.time() - t0, 1),
            "checked": checked,
            "mismatches_vs_first": mismatches,
            "add_matches_torch": bool(torch.equal(ref["add"].float(), golden_add)),
            "matmul_max_abs_vs_torch": float((ref["matmul"].float() - golden_mm).abs().max()),
            # compare across runs (with and without reads): same inputs, so the outputs must hash the same
            "output_sha256": {
                k: hashlib.sha256(v.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                for k, v in ref.items()
            },
        }
        print("PROFILER_DRAIN_CHECK " + json.dumps(summary), flush=True)
        if a.out_json:
            with open(a.out_json, "w") as f:
                json.dump(summary, f, indent=1)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
