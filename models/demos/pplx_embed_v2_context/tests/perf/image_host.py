# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side steps of a traced image call: python image_host.py (random pixels of a 1024x1024 image, batch 1 and 4)."""

import statistics
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em


def main():
    print("HOST torch threads", torch.get_num_threads(), flush=True)
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)

    def med(name, fn, n=15):
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            r = fn()
            ts.append(time.perf_counter() - t)
        print(f"HOST {name:<56} {statistics.median(ts) * 1e3:8.3f} ms", flush=True)
        return r

    for b in (1, 4):
        n = 4096 * b
        f = torch.randint(0, 256, (n, 3, 1, 256)).float() / 127.5 - 1
        x = f.expand(n, 3, 2, 256).reshape(n, 1536).clone()
        v = x.view(n, 3, 2, 256)
        med(f"B{b} frames equal", lambda: torch.equal(v[:, :, 0], v[:, :, 1]))
        h = med(f"B{b} frame to bf16", lambda: v[:, :, 0].to(torch.bfloat16).reshape(n, 768))
        med(f"B{b} frame to bf16, contiguous first", lambda: v[:, :, 0].contiguous().to(torch.bfloat16))
        med(f"B{b} frame to uint8", lambda: v[:, :, 0].mul(127.5).add_(128.0).to(torch.uint8))
        t = med(
            f"B{b} from_torch bf16 RM",
            lambda: ttnn.from_torch(h.reshape(1, 1, n, 768), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        )
        d = ttnn.to_device(t, dev)

        def copy():
            ttnn.copy_host_to_device_tensor(t, d)
            ttnn.synchronize_device(dev)

        med(f"B{b} copy to device bf16 RM", copy)
        t8 = ttnn.from_torch(
            h.reshape(1, 1, n, 768).float().to(torch.uint8), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        d8 = ttnn.to_device(t8, dev)

        def copy8():
            ttnn.copy_host_to_device_tensor(t8, d8)
            ttnn.synchronize_device(dev)

        med(f"B{b} copy to device uint8 RM", copy8)
        for r in (1024, 256, 64):
            t2 = ttnn.from_torch(h.reshape(1, 1, r * b, -1), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            d2 = ttnn.to_device(t2, dev)

            def copy2():
                ttnn.copy_host_to_device_tensor(t2, d2)
                ttnn.synchronize_device(dev)

            med(f"B{b} copy to device bf16 RM, {r * b} pages", copy2)
        o = ttnn.from_torch(torch.zeros(1, b, 32, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        med(f"B{b} readback", lambda: ttnn.to_torch(o))
        med(f"B{b} clone + sync", lambda: (ttnn.clone(o), ttnn.synchronize_device(dev)))
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
