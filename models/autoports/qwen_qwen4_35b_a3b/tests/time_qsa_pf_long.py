# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA prefill time per chunk at long contexts, by section (QsaPrefill.prof: a device sync between sections): one QSA
layer (random weights), the user's caches filled with random k / v / compressed keys up to the chunk, then a chunk of
n rows ending at context T. Used to bound a 1M prefill by stage (doc/AB_long1m.md). Timing only.

  tools/devjob.sh qpf_long 1800 env QSA_PF_LONG=1 python -m models.autoports.qwen_qwen4_35b_a3b.tests.time_qsa_pf_long \
      --at 262144:4096 524288:2048 1048576:1024 1048576:2048
"""

import argparse
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bt-perm", action="store_true", help="permute slot 0's block table")
    ap.add_argument("--at", nargs="+", default=["262144:4096", "1048576:1024"], help="T:n (context end : chunk rows)")
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill, random_host_weights

    pts = [tuple(int(v) for v in s.split(":")) for s in a.at]
    tmax = max(t for t, _ in pts)
    mesh = open_mesh()
    try:
        hw = random_host_weights(0)
        w = R.Weights(hw["q_norm"], hw["k_norm"], hw["iq_norm"], hw["ik_norm"])
        st = DeviceState(mesh, B=1, max_ctx=tmax, layers=[3], qsa_weights={3: w})
        g = torch.Generator().manual_seed(3)
        t = st.qsa[3]
        nr = st.num_blocks * 32
        # random caches (slot 0 owns blocks 0 .. bpu-1): k / v rows and compressed keys at unit scale
        kv = (torch.randn(nr, 2048, generator=g) * 0.5).to(torch.bfloat16)
        kc = (torch.randn(nr, 128, generator=g) * 0.5).to(torch.bfloat16)
        st.qsa_stage.write(t, "kv", [kv] * st.ndev)
        st.qsa_stage.write(t, "kc", [kc] * st.ndev)
        del kv, kc
        if a.bt_perm:  # slot 0's blocks in a random order (exercises the block-table indexing of the gathers)
            nb = st.bpu
            st.bt[0, :nb] = st.bt[0, :nb][torch.randperm(nb, generator=g)]
        qp = QsaPrefill(mesh, st, layers=[3], host_w={3: hw})
        for T, n in pts:
            x = torch.randn(1, 1, n, 2048, generator=g)
            xd = ttnn.to_device(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), mesh)  # fmt: skip
            for rep in range(a.reps + 1):  # rep 0 compiles
                qp.prof = None
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                y = qp(3, xd, slot=0, pos0=T - n, S=n)
                ttnn.synchronize_device(mesh)
                dt = time.time() - t0
                ttnn.deallocate(y)
                qp.release()
                print(f"T {T} n {n} rep {rep}: {dt * 1e3:.1f} ms ({dt / n * 1e6:.1f} us/row)", flush=True)
            qp.prof = {}
            qp._t = time.time()
            y = qp(3, xd, slot=0, pos0=T - n, S=n)
            ttnn.deallocate(y)
            qp.release()
            tot = sum(qp.prof.values())
            print(f"T {T} n {n} profiled {tot * 1e3:.1f} ms: " + ", ".join(
                f"{k.strip()} {v * 1e3:.1f}" for k, v in sorted(qp.prof.items(), key=lambda kv: -kv[1])), flush=True)  # fmt: skip
            qp.prof = None
            ttnn.deallocate(xd)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
