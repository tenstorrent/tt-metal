# SPDX-License-Identifier: Apache-2.0
"""Per-program overhead of the real layer programs: traced time per program (x10, as time_decoder PROG=1) against the
device span (first stamp -> last stamp over all cores, per chip) of one run. Env: B (1), CTX (4096), NL (5 layers)."""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)


def main():
    B = int(os.environ.get("B", "1"))
    CTX = int(os.environ.get("CTX", "4096"))
    NL = int(os.environ.get("NL", "5"))
    from tt.fused.common import open_q4_mesh, ts_read
    from tt.fused.decoder import Qwen4Decoder
    from tt.prefill import BLOCK, Qwen4State
    from tt.weights import WeightLoader

    import ttnn

    md = open_q4_mesh(512 << 20)
    try:
        L = WeightLoader(md)
        mbu = (CTX + 200 + BLOCK - 1) // BLOCK
        state = Qwen4State(md, L.cfg, num_blocks=mbu * B, max_blocks_per_user=mbu)
        for u in range(32):
            state.page_table[u, :] = [(u % B) * mbu + j for j in range(mbu)]
        dec = Qwen4Decoder(md, L, state, B=B, n_layers=NL, lm_head=False)
        pos = torch.zeros(1, 32, dtype=torch.int32)
        pos[0, :B] = CTX - 1
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
            ),
            state.qsa_pos,
        )
        dec.write_tokens(torch.randint(0, 248000, (32,)))
        progs = dict(dec.prog_a + dec.prog_b)
        for _, f in dec.prog_a + dec.prog_b:
            f()
        ttnn.synchronize_device(md)
        zeros = ttnn.from_torch(
            torch.zeros(2 * 2 * 110, 1024, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
        )
        for name in os.environ.get("PROGS", "L1.attn,L1.moe,L3.attn,L3.moe").split(","):
            f = progs[name]
            spans = []
            for rep in range(3):
                ttnn.copy_host_to_device_tensor(zeros, dec.sh.ts)
                f()
                ttnn.synchronize_device(md)
                ts = ts_read(dec.sh.ts, md).astype(np.float64)
                sp = []
                for ch in range(2):
                    a = ts[ch]
                    nz = a[a > 0]
                    st = a[:, :, 0][a[:, :, 0] > 0].min()
                    sp.append((nz.max() - st) / 1350.0)
                spans.append(sp)
                np.save(os.path.join(MODEL, "logs", f"progspan_{name}.npy"), ts)
            tr = ttnn.begin_trace_capture(md, cq_id=0)
            for _ in range(10):
                f()
            ttnn.end_trace_capture(md, tr, cq_id=0)
            ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
            t0 = time.time()
            ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
            tp = (time.time() - t0) / 10 * 1e6
            ttnn.release_trace(md, tr)
            sp = np.array(spans).min(axis=0)
            print(
                f"PROG {name:8s}: traced {tp:6.1f} us/prog; device span chip0 {sp[0]:6.1f} chip1 {sp[1]:6.1f} us; "
                f"overhead vs max span {tp - sp.max():5.1f} us",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
