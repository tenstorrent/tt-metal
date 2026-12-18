# SPDX-License-Identifier: Apache-2.0
"""Trace capture/replay of fused GDN attention-half programs (fabric + global semaphores) and traced timing.
Env: B, NL (number of layer programs chained in the trace, all built from layer LI's weights), NREP."""
import os
import sys
import time

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from tt.fused.gdn_layer import GdnAttnLayer, GdnShared, dev  # noqa: E402
from tt.weights import WeightLoader  # noqa: E402


def main():
    B = int(os.environ.get("B", "1"))
    li = int(os.environ.get("LI", "0"))
    NL = int(os.environ.get("NL", "8"))
    nrep = int(os.environ.get("NREP", "20"))
    torch.manual_seed(0)
    h = torch.zeros(32, 8192)
    h[:B] = torch.randn(B, 8192) * torch.linspace(0.2, 3.0, 8192)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20)
    try:
        L = WeightLoader(md)
        sh = GdnShared(md)
        ha = dev(torch.cat([h, h]), md, ttnn.float32, shard=True)
        hb = dev(torch.zeros(64, 8192), md, ttnn.float32, shard=True)
        S = dev(torch.randn(2 * 32 * 16 * 128, 128) * 0.02, md, ttnn.float32, shard=True)
        cs = dev(torch.randn(2 * 96, 4096) * 0.5, md, shard=True)
        # ping-pong: even programs a->b, odd b->a (same weights, distinct programs)
        lays = [GdnAttnLayer(sh, L, li, B, S, cs, ha if i % 2 == 0 else hb, hb if i % 2 == 0 else ha) for i in range(2)]

        def step():
            for i in range(NL):
                lays[i % 2].run(i % 2)

        step()
        ttnn.synchronize_device(md)
        t0 = time.time()
        for _ in range(3):
            step()
        ttnn.synchronize_device(md)
        print(f"untraced: {(time.time()-t0)/3/NL*1e6:.1f} us per layer program")
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        step()
        ttnn.end_trace_capture(md, tid, cq_id=0)
        ttnn.synchronize_device(md)
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
        t0 = time.time()
        for _ in range(nrep):
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        dt = (time.time() - t0) / nrep
        print(f"traced: {dt*1e6:.1f} us per trace of {NL} programs -> {dt/NL*1e6:.1f} us per layer program")
        out = ttnn.to_torch(ha, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
        print(
            "finite:", bool(torch.isfinite(out[:B]).all()), "chips equal:", bool((out[:32] - out[32:]).abs().max() == 0)
        )
        ttnn.release_trace(md, tid)
        print("TRACE OK")
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
