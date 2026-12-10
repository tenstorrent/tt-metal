# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Measures the per-step cost of the estimator's op graph at several sequence lengths in a trace. At T=32 there is
almost no data, so what remains is launch/dependency latency of the ~800 ops: the floor for this op graph."""

import os
import time

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.estimator import TtCfmEstimator


def main():
    from chatterbox.vc import ChatterboxVC

    est = ChatterboxVC.from_pretrained("cpu").s3gen.flow.decoder.estimator.eval()
    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), trace_region_size=1 << 29)
    try:
        for t in (32, 128, 256, 512, 1024, 2048):
            tt = TtCfmEstimator(dev, est, t, sdpa_chunk=min(256, t))
            tt.set_length(t)
            temb = tt.time_embeddings([0.5])[0]
            x = ttnn.from_torch(torch.randn(2, 1, t, 320), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            y = tt.forward(x, temb)
            ttnn.synchronize_device(dev)
            ttnn.deallocate(y)
            n = 5
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(n):
                y = tt.forward(x, temb)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            dt = (time.perf_counter() - t0) / n
            print(f"step T={t}: {dt*1000:.2f} ms/step -> x10 = {dt*10000:.0f} ms", flush=True)
            ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
