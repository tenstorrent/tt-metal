# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""merge_rows against untilize + concat + ttnn.embedding: equality on random rows, and the time of both (us)."""

import statistics
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.vision import merge_rows as op

D, L1, DRAM = 1024, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


def case(dev, name, text, images, idx, mem, out_mem):
    up = lambda t, d, lay, m: ttnn.from_torch(t, dtype=d, layout=lay, device=dev, memory_config=m)  # noqa: E731
    table = torch.randn(text + sum(images), D).to(torch.bfloat16)
    e = up(table[:text][None, None], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mem)
    parts, s = [], text
    for n in images:
        parts.append(up(table[s : s + n][None, None], ttnn.bfloat16, ttnn.TILE_LAYOUT, mem))
        s += n
    x = up(idx.to(torch.int32)[None], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, DRAM)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, len(idx), D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mem)
    assert op.supported(e, parts, x)

    def old():
        rm = [e, *(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=mem) for t in parts)]
        c = ttnn.concat(rm, dim=2, memory_config=mem)
        ttnn.embedding(x, c, layout=ttnn.TILE_LAYOUT, memory_config=out_mem, output_tensor=out)
        for t in (*rm[1:], c):
            ttnn.deallocate(t)

    def new():
        op.merge_rows(e, parts, x, out)

    for label, fn in (("old", old), ("new", new)):
        zero = up(torch.zeros(1, len(idx), D), ttnn.bfloat16, ttnn.TILE_LAYOUT, out_mem)
        ttnn.copy(zero, out)
        ttnn.deallocate(zero)
        for _ in range(3):
            fn()
        ok = torch.equal(ttnn.to_torch(out)[0].to(torch.bfloat16), table[idx])
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(10):
            fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t0) * 1e5)
        ttnn.release_trace(dev, tid)
        print(f"{name:28s} {label} equal {ok}  {statistics.median(ts):7.1f} us", flush=True)
    for t in (e, x, out, *parts):
        ttnn.deallocate(t)


def main():
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        r = torch.arange
        for mem, where in ((L1, "L1"), (DRAM, "DRAM")):
            one = torch.cat([r(4), r(32, 32 + 1024), r(4, 32), r(32, 64)])[:1088]
            case(dev, f"1 image {where}", 32, [1024], one, mem, L1)
            four = torch.cat([torch.cat([r(4), 32 + r(1024) + 1024 * i, r(4, 32), r(0, 32)]) for i in range(4)])[:4352]
            case(dev, f"4 images {where}", 32, [1024] * 4, four, mem, L1)
        torch.manual_seed(0)
        case(dev, "scattered", 96, [64, 256, 1024, 32, 96], torch.randint(0, 96 + 1472, (2048,)), DRAM, DRAM)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
