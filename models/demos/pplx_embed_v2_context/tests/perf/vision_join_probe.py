# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""join_rows against untilize + reshape + tilize: equality and traced time. python vision_join_probe.py"""

import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.vision.join_rows import join_rows


def main():
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    mem = ttnn.L1_MEMORY_CONFIG
    for n in (4096, 1024, 128):
        t = torch.randn(1, 1, n, 768).to(torch.bfloat16)
        x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)

        def old():
            r = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=mem)
            return ttnn.tilize_with_zero_padding(
                ttnn.reshape(r, (1, 1, n // 4, 3072), memory_config=mem), memory_config=mem
            )

        for name, fn in (("old", old), ("join_rows", lambda: join_rows([x], 4, mem))):
            same = torch.equal(ttnn.to_torch(fn()), t.reshape(1, 1, n // 4, 3072))
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(12):
                ttnn.deallocate(fn())
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ts = []
            for _ in range(30):
                s = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - s) / 12 * 1e6)
            print(f"JOIN {n} rows, {name}: exact {same}, min {min(ts):.1f} median {sorted(ts)[15]:.1f} us", flush=True)
            ttnn.release_trace(dev, tid)
        ttnn.deallocate(x)
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
