"""Readout + norm + LM head program: logits vs fp64 golden (PCC, gain), time vs DRAM floor.

    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_lm_head B VOCAB_PER_CHIP [H]
"""
import sys
import time
import traceback

import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.dense_ffn import default_cores
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import D, HubPlan, ResidualState
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.lm_head import LMHead, logits_tensor
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import GAIN_TOL, gain, round_srcb
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_dense_ffn import fp8_like
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import (
    bfp8_roundtrip, pcc, span_cycles)


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    Vc = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    H = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    torch.manual_seed(0)
    mesh = fmesh.open_mesh()
    try:
        TP = int(mesh.shape[1])
        X = torch.randn(B, 3, D)
        gamma = 1 + 0.2 * torch.randn(D)
        ro = torch.tensor([1.27, -2.84, 0.079])
        W = [fp8_like(torch.randn(Vc, D) * D ** -0.5) for _ in range(TP)]
        placement, hub_cores, _, _ = default_cores(mesh, 4, H)
        plan = HubPlan(mesh, B, hub_cores)
        state = ResidualState(plan)
        state.write_x(X)
        logits = logits_tensor(mesh, Vc)
        t0 = time.time()
        lm = LMHead(mesh, state, W, gamma=gamma, readout_logits=ro.tolist(), placement=placement, logits=logits,
                    trace=True)
        print(f"RES build {time.time() - t0:.1f} s; weight MB/chip {lm.floor_bytes / 1e6:.2f} "
              f"floor_us@512 {lm.floor_bytes / 512e3:.2f}", flush=True)
        lm.run()
        ttnn.synchronize_device(mesh)
        a = torch.einsum("s,bsd->bd", torch.sigmoid(ro), X).double()
        o = round_srcb((a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5) * gamma.double()).float()).double()
        ok = True
        for chip in range(TP):
            dev = ttnn.to_torch(ttnn.get_device_tensors(logits)[chip]).float()[:B]
            ref = o @ bfp8_roundtrip(W[chip]).double().T
            reff = o @ W[chip].double().T
            g, gf = gain(dev, ref), gain(dev, reff)
            ok &= abs(g - 1) <= GAIN_TOL and abs(gf - 1) <= GAIN_TOL and pcc(dev, ref) > 0.9999
            print(f"RES B={B} chip {chip} pcc {pcc(dev, ref):.6f} max|err| {float((dev - ref).abs().max()):.4g} "
                  f"max|ref| {float(ref.abs().max()):.3g} gain {g:.5f} gain(fp32 w) {gf:.5f}", flush=True)
        print(f"RES lm_head {'PASS' if ok else 'FAIL'}", flush=True)
        d = lm.prog.descriptor()
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(10):
            lm.prog.run(descriptor=d)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t = time.perf_counter()
        for _ in range(5):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        us = (time.perf_counter() - t) / 50 * 1e6
        ttnn.release_trace(mesh, tid)
        sp = span_cycles(lm.prog)
        print(f"RES TIME B={B} Vc={Vc} us/program={us:.2f} floor_ratio={us / (lm.floor_bytes / 512e3):.3f} "
              f"span us {[round(v / 1350, 1) for v in sp]}", flush=True)
    except Exception:
        traceback.print_exc()
        print("RES ERROR", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
