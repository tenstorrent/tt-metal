# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pixels to device with cold caches: 12 different images in turn, 15 ms of polling between calls (as in a real loop)."""

import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em

N = 4096


def main():
    torch.manual_seed(0)
    imgs = []
    for _ in range(12):
        f = torch.randint(0, 256, (N, 3, 1, 256)).float() / 127.5 - 1
        imgs.append(f.expand(N, 3, 2, 256).reshape(N, 1536).clone())
    frame = lambda i: imgs[i % 12].view(N, 3, 2, 256)[:, :, 0]  # noqa: E731
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)

    def med(name, fn, reps=24):
        """fn(i) -> optional dict of partial times"""
        ts, parts = [], {}
        for i in range(reps):
            ttnn.synchronize_device(dev)
            end = time.perf_counter() + 0.015
            while time.perf_counter() < end:
                pass
            t = time.perf_counter()
            r = fn(i)
            ts.append(time.perf_counter() - t)
            for k, v in (r if isinstance(r, dict) else {}).items():
                parts.setdefault(k, []).append(v)
        extra = "  ".join(f"{k} {statistics.median(v) * 1e3:.3f}" for k, v in parts.items())
        print(f"COLD {name:<50} {statistics.median(ts) * 1e3:7.3f} ms  min {min(ts) * 1e3:7.3f}  {extra}", flush=True)

    try:
        c = torch.tensor(128.0)
        pool = ThreadPoolExecutor(1)

        def variant(dt, k, nbuf, threaded, threads=8):
            """k pieces through nbuf host buffers; threaded: the copies into the command queue run on a second thread"""
            torch.set_num_threads(threads)
            r, tt = N // k, {torch.bfloat16: ttnn.bfloat16, torch.uint8: ttnn.uint8}[dt]
            bufs = [torch.zeros(r, 3, 256, dtype=dt) for _ in range(nbuf)]
            spec = ttnn.TensorSpec(ttnn.Shape([1, 1, r, 768]), tt, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
            hs = [ttnn.host_tensor_from_bytes(b.view(torch.uint8).view(-1).numpy(), spec) for b in bufs]
            ds = [ttnn.to_device(hs[0], dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) for _ in range(k)]
            y = torch.zeros(r, 3, 256)

            def full(i):
                f, conv, wait, futs = frame(i), 0.0, 0.0, []
                for j in range(k):
                    b = j % nbuf
                    t = time.perf_counter()
                    if threaded and j >= nbuf:
                        futs[j - nbuf].result()
                    t1 = time.perf_counter()
                    x = f[j * r : (j + 1) * r]
                    if dt == torch.uint8:
                        torch.add(c, x, alpha=127.5, out=y)
                        bufs[b].copy_(y)
                    else:
                        bufs[b].copy_(x)
                    t2 = time.perf_counter()
                    if threaded:
                        futs.append(pool.submit(ttnn.copy_host_to_device_tensor, hs[b], ds[j], cq_id=1))
                    else:
                        ttnn.copy_host_to_device_tensor(hs[b], ds[j], cq_id=1)
                    wait += t1 - t + time.perf_counter() - t2
                    conv += t2 - t1
                for x in futs:
                    x.result()
                t = time.perf_counter()
                ttnn.synchronize_device(dev)
                return {"convert": conv, "copy/wait": wait, "sync": time.perf_counter() - t}

            med(f"{str(dt)[6:]} {k} pieces, {nbuf} buffers, thread {int(threaded)}, omp {threads}", full)
            full(3)
            got = torch.cat([ttnn.to_torch(d).view(r, 3, 256).float() for d in ds])
            want = frame(3).to(torch.bfloat16).float() if dt != torch.uint8 else torch.round((frame(3) + 1) * 127.5)
            if not torch.equal(got, want):
                print("COLD   WRONG DATA", flush=True)

        for rep in range(2):
            for dt in (torch.bfloat16, torch.uint8):
                variant(dt, 8, 8, False)
                variant(dt, 8, 1, False)
                variant(dt, 16, 1, False)
                variant(dt, 8, 2, True)
                variant(dt, 16, 2, True)
                variant(dt, 16, 3, True)
                variant(dt, 16, 3, True, 7)
                variant(dt, 16, 3, True, 4)
                variant(dt, 16, 1, False, 4)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
