# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Traced time of the device work ahead of the first attention, at all rows and at half of them (what could start while
the second half of the pixels is still on its way)."""

import statistics
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.vision.tilize_pieces import tilize_pieces


def main():
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev).model
        fv, mem = m.fast_vision, ttnn.L1_MEMORY_CONFIG
        fv.load_device_weights()
        g = torch.Generator().manual_seed(0)

        def traced(name, fn):
            for _ in range(2):  # compile, then once more with the caches filled
                ttnn.deallocate(fn())
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            out = fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ts = []
            for _ in range(40):
                ttnn.synchronize_device(dev)
                t = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                ts.append(time.perf_counter() - t)
            ttnn.release_trace(dev, tid)
            print(f"PREFIX {name:<34} {(statistics.median(ts) - base) * 1e6:7.1f} us", flush=True)
            return out

        ts = []
        for _ in range(40):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t)
        base = statistics.median(ts)
        for n in (4096, 2048):
            for dt, tt in ((torch.uint8, ttnn.uint8), (torch.bfloat16, ttnn.bfloat16)):
                px = [
                    ttnn.from_torch(
                        torch.randint(0, 256, (1, 1, 512, 768), generator=g).to(dt),
                        dtype=tt,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=dev,
                    )
                    for _ in range(n // 512)
                ]
                p = traced(f"{n} rows: tilize {str(dt)[6:]}", lambda: tilize_pieces(px, n, mem))
                if dt == torch.uint8:
                    e = traced(f"{n} rows: patch embed", lambda: fv._mm(p, fv.w["patch"], "hifi4", "bf16", mem))
                    ttnn.deallocate(e)
                ttnn.deallocate(p)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
