# SPDX-License-Identifier: Apache-2.0
"""Whole-model decode step timing (all 40 layers + LM head with device sampling), traced, at one batch and context.

K/V caches are zero, compressed indexer keys random so QSA selects its real top-512 (timing only; accuracy in
tests/acc_decode.py). ZEROCACHE=1 keeps them zero: every score ties and every block is selected (inflated). Every user sits at position CTX-1, so QSA
layers read their full KV / indexer span (sparse top-512 path above 2048 tokens). Two traces per step as served
(trace A = layer 0, then the PLE upload, then trace B); the PLE upload itself is left out here.
Env: B (users, default 1), CTX (default 4096), N (timed steps, default 20), PROG=1 (per-program traced time),
HOST=n (n steps of the served loop: token read + PLE upload between the two traces, no sync),
ROUTES=text (MoE routes forced to fp32 routes of B random acc_text positions: realistic expert union at B=32).
Prints ms/step and the DRAM utilization against tools/roofline.py's floor."""
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)


def floor_ms(B, ctx, experts=None):
    """DRAM floor from tools/roofline.py. experts: routed-expert union per layer (None: roofline's uniform-routing
    estimate, ~163 at B=32, which overstates real traffic; REPORT uses the measured served union)."""
    cmd = [sys.executable, os.path.join(MODEL, "tools", "roofline.py"), "--json"]
    if experts and B > 1:
        cmd += ["--experts", f"{experts:.2f}"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    try:
        import json

        d = json.loads(out.stdout)
        return d[f"{B}:{ctx}"]
    except Exception:
        return None


def main():
    B = int(os.environ.get("B", "1"))
    CTX = int(os.environ.get("CTX", "4096"))
    N = int(os.environ.get("N", "20"))
    from tt.fused.common import open_q4_mesh
    from tt.fused.decoder import Qwen4Decoder
    from tt.prefill import BLOCK, Qwen4State
    from tt.weights import WeightLoader

    import ttnn

    md = open_q4_mesh(512 << 20)
    try:
        L = WeightLoader(md)
        # capacity for every step this script runs (warm-up, capture, timed, PROG): the device advances positions each
        # step and a position past the allocated pages / rope table reads garbage
        mbu = (CTX + N + 64 + BLOCK - 1) // BLOCK
        # ALIAS=1: every user's page table names the same blocks (timing only: the reads are the same bytes per user as
        # unaliased; for B x CTX whose KV does not fit the DRAM pool, e.g. B=32 at 32K)
        nu = 1 if os.environ.get("ALIAS", "0") == "1" else B
        state = Qwen4State(md, L.cfg, num_blocks=mbu * nu, max_blocks_per_user=mbu)
        for u in range(32):
            state.page_table[u, :] = [(u % nu) * mbu + j for j in range(mbu)]
        if os.environ.get("ZEROCACHE", "0") != "1":
            # random compressed indexer keys: with zero caches every indexer score ties and QSA selects every block
            # (not its top 512), which inflates its time several-fold
            for li, t in state.idx_comp.items():
                x = (torch.randn(*list(t.shape)) * 0.5).bfloat16()
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(x, dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(md)), t
                )
        t0 = time.time()
        union = None
        routes = os.environ.get("ROUTES", "")  # "text": MoE routes forced to fp32 routes of B random acc_text positions
        dec = Qwen4Decoder(md, L, state, B=B, forced=bool(routes))
        if routes:
            r = torch.load(
                "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/acc_text_router_ids.pt", weights_only=False
            )
            g = torch.Generator().manual_seed(0)
            sel = torch.randperm(next(iter(r.values())).shape[0], generator=g)[:B]
            for li in dec.moe:
                dec.set_forced(li, r[li][sel])
            un = [len(set(r[li][sel].flatten().tolist())) for li in dec.moe]
            union = sum(un) / len(un)
            print(f"ROUTES text: experts per layer mean {sum(un)/len(un):.1f} (fp32 routes of {B} random positions)")
        print(f"build {time.time()-t0:.1f} s: programs A {len(dec.prog_a)}, B {len(dec.prog_b)}")
        pos = torch.zeros(1, 32, dtype=torch.int32)
        pos[0, :B] = CTX - 1

        def set_pos():
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
                ),
                state.qsa_pos,
            )

        dec.write_tokens(torch.randint(0, 248000, (32,)))
        set_pos()
        if os.environ.get("DIAG", "0") == "1":  # magnitude of the hyper state after each program, first steps
            for step in range(3):
                for name, f in dec.prog_a + dec.prog_b:
                    f()
                    if name == "lmhead":
                        continue
                    hx = [
                        ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))[:32].float() for t in dec.hx
                    ]
                    m = max(x[:B].abs().max().item() for x in hx)
                    print(f"DIAG step {step} after {name}: max|hx| {m:.3g}")
                print(f"DIAG step {step} tokens {dec.read_tokens()[:4].tolist()}")
            return
        t0 = time.time()
        dec.run_a()
        dec.run_b()
        ttnn.synchronize_device(md)
        print(f"first untraced step {time.time()-t0:.2f} s (compile + run)")
        set_pos()
        dec.capture()  # runs 2 steps (warm-up + capture); positions advanced on device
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
        ms = (time.time() - t0) / N * 1e3
        fl = floor_ms(B, CTX, union)
        how = (
            f"real-route union {union:.1f}"
            if union
            else ("top-8" if B == 1 else "UNIFORM-routing union; synthetic routes, use ROUTES=text")
        )
        util = f", DRAM util {fl / ms:.3f} (floor {fl:.3f} ms, {how})" if fl else ""
        print(f"RESULT B={B} CTX={CTX}: traced decode step {ms:.3f} ms{util}; tokens {dec.read_tokens()[:4].tolist()}")
        nh = int(os.environ.get("HOST", "0"))
        if nh:  # served loop: exec_a, token read (chip 0), PLE row upload, exec_b; no device sync between steps
            from tt.fused.ple import write_emb

            set_pos()
            t0 = time.time()
            for i in range(nh):
                dec.exec_a()
                tk = dec.read_tokens()
                write_emb(dec.ple_emb, torch.randn(32, 2048) * 0.02, md)
                dec.exec_b()
                if i % 25 == 0:
                    print(f"HOST step {i} tok {int(tk[0])} {(time.time()-t0)/(i+1)*1e3:.2f} ms/step", flush=True)
                    set_pos() if (i and i % 50 == 0) else None
            ttnn.synchronize_device(md)
            print(f"HOST loop {nh} steps OK, {(time.time()-t0)/nh*1e3:.3f} ms/step", flush=True)
        dec.release()
        h = dec.hyper()
        nan = bool(torch.isnan(h[:B]).any() or torch.isinf(h[:B]).any())
        uni = []
        for li in sorted(dec.moe):
            ids = ttnn.to_torch(ttnn.get_device_tensors(dec.moe[li].t["ids"])[0]).reshape(-1)[: B * 8].long()
            uni.append(len(set(ids.tolist())))
        print(
            f"CHECK final hyper NaN/Inf {nan}, |h| {h[:B].abs().max():.3g}; distinct experts per MoE layer "
            f"min {min(uni)} mean {sum(uni)/len(uni):.1f} max {max(uni)} (B*8={B*8})"
        )
        if os.environ.get("PROG", "0") == "1":
            for name, f in dec.prog_a + dec.prog_b:
                tr = ttnn.begin_trace_capture(md, cq_id=0)
                for _ in range(10):
                    f()
                ttnn.end_trace_capture(md, tr, cq_id=0)
                ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
                t0 = time.time()
                ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
                print(f"prog {name}: {(time.time()-t0)/10*1e6:.0f} us")
                ttnn.release_trace(md, tr)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
