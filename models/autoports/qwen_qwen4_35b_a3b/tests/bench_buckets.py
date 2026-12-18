# SPDX-License-Identifier: Apache-2.0
"""Decode-bucket cost: a second Qwen4Decoder (small B) next to the B=32 one, on one shared Qwen4State.

Prints DRAM per chip after each step (weights shared through WeightLoader's device memo or duplicated per instance),
trace-region bytes per captured decoder, build / warm-up / capture times, and the traced step of each decoder with
ACTIVE=n slots marked active (default 1). Per-program traced times with PROG=1 (as time_decoder PROG=1).
Env: BUCKETS (default "32,4,8"), CTX (4096), N (20 timed steps), ACTIVE (1), PROG (0)."""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)


def main():
    from tt.fused.common import open_q4_mesh, write_active
    from tt.fused.decoder import Qwen4Decoder
    from tt.prefill import BLOCK, Qwen4State
    from tt.weights import WeightLoader

    import ttnn

    buckets = [int(v) for v in os.environ.get("BUCKETS", "32,4,8").split(",")]
    CTX = int(os.environ.get("CTX", "4096"))
    N = int(os.environ.get("N", "20"))
    nact = int(os.environ.get("ACTIVE", "1"))
    md = open_q4_mesh(512 << 20)

    def mb(bt):
        mv = ttnn.get_memory_view(md, bt)
        return mv.num_banks * mv.total_bytes_allocated_per_bank / 2**20

    def show(tag):
        print(
            f"MEM {tag}: DRAM {mb(ttnn.BufferType.DRAM):.0f} MiB/chip, trace {mb(ttnn.BufferType.TRACE):.1f} MiB",
            flush=True,
        )

    try:
        show("open")
        L = WeightLoader(md)
        mbu = (CTX + 4 * N + 64 + BLOCK - 1) // BLOCK
        state = Qwen4State(md, L.cfg, num_blocks=mbu * 32, max_blocks_per_user=mbu)
        for u in range(32):
            state.page_table[u, :] = [u * mbu + j for j in range(mbu)]
        for li, t in state.idx_comp.items():
            x = (torch.randn(*list(t.shape)) * 0.5).bfloat16()
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(x, dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(md)), t
            )
        show("state")
        pos = torch.zeros(1, 32, dtype=torch.int32)
        pos[0, :] = CTX - 1

        def set_pos():
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
                ),
                state.qsa_pos,
            )

        decs = {}
        for B in buckets:
            t0 = time.time()
            dec = Qwen4Decoder(md, L, state, B=B)
            tb = time.time() - t0
            show(f"B={B} built ({tb:.1f} s)")
            write_active(dec.active, [1] * min(nact, B), md)
            dec.write_tokens(torch.randint(0, 248000, (32,)))
            set_pos()
            t0 = time.time()
            dec.run_a()
            dec.run_b()
            ttnn.synchronize_device(md)
            tw = time.time() - t0
            set_pos()
            t0 = time.time()
            dec.capture()
            tc = time.time() - t0
            show(f"B={B} warm-up {tw:.1f} s, captured {tc:.1f} s")
            decs[B] = dec
        for B, dec in decs.items():
            set_pos()
            dec.exec_a()
            dec.exec_b()
            ttnn.synchronize_device(md)
            set_pos()
            t0 = time.time()
            for _ in range(N):
                dec.exec_a()
                dec.exec_b()
            ttnn.synchronize_device(md)
            print(f"RESULT B={B} ACTIVE={min(nact, B)}: traced step {(time.time() - t0) / N * 1e3:.3f} ms", flush=True)
        if os.environ.get("PROG", "0") == "1":
            for B, dec in decs.items():
                dec.release()
                for name, f in dec.prog_a + dec.prog_b:
                    tr = ttnn.begin_trace_capture(md, cq_id=0)
                    for _ in range(10):
                        f()
                    ttnn.end_trace_capture(md, tr, cq_id=0)
                    ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
                    t0 = time.time()
                    ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
                    print(f"PROG B={B} {name}: {(time.time() - t0) / 10 * 1e6:.0f} us", flush=True)
                    ttnn.release_trace(md, tr)
        for dec in decs.values():
            dec.release()
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
