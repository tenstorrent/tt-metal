# SPDX-License-Identifier: Apache-2.0
"""Gemma4Core decode chain: 48 fused layer programs + LM head, untraced and traced step time.

GEMMA4_DECODE_ATTN=dram gives the M-engine-only chain (attention output fixed). Run via devjob.sh:
  python -m models.autoports.google_gemma_4_12b_it.tests.test_decode_core --batch 1
"""
import argparse
import math
import time

import torch

import ttnn

from ..tt.core import Gemma4Core
from ..tt.kv_layout import standalone_layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        t0 = time.time()
        core = Gemma4Core(dev, max_seq_len=8192, load_prefill=False)
        print(f"core load {time.time() - t0:.1f}s, weight DRAM {core.weight_dram_bytes() / 1e9:.2f} GB", flush=True)
        layout = standalone_layout(num_blocks=512, max_seq_len=8192)
        kv = core.allocate_kv_cache(layout)
        inp = core.decode_inputs(16)
        tok = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        tok[0, 0, 0, :16] = torch.tensor(
            [2, 818, 5279, 529, 506, 1802, 563, 236761, 108, 106, 2364, 107, 3048, 563, 9079, 236881]
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["tokens"]
        )
        out = ttnn.from_torch(
            torch.zeros(1, 1, 32, 262144),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for B in args.batch:
            t0 = time.time()
            core.decode_step(kv, B, out)
            ttnn.synchronize_device(dev)
            print(f"B={B}: first step (build+compile) {time.time() - t0:.1f}s", flush=True)
            lg = ttnn.to_torch(out).float()[0, 0]
            print(
                f"B={B}: logits finite {torch.isfinite(lg[:B]).all().item()}, |max| {lg[:B].abs().max():.2f}, "
                f"argmax {lg[:B].argmax(-1).tolist()}",
                flush=True,
            )
            t0 = time.time()
            for _ in range(args.iters):
                core.decode_step(kv, B, out)
            ttnn.synchronize_device(dev)
            dt = (time.time() - t0) / args.iters
            print(f"B={B}: untraced step {dt * 1e3:.2f} ms", flush=True)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            core.decode_step(kv, B, out)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            t0 = time.time()
            for _ in range(args.iters):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            dt = (time.time() - t0) / args.iters
            nbytes = core.weight_dram_bytes() - 256 * 1024 * 1024 - math.prod(core.w.embed.shape) * 2
            print(
                f"B={B}: traced step {dt * 1e3:.3f} ms; weight bytes {nbytes / 1e9:.2f} GB -> floor "
                f"{nbytes / 512e9 * 1e3:.2f} ms, util {nbytes / 512e9 / dt:.3f}",
                flush=True,
            )
            lg2 = ttnn.to_torch(out).float()[0, 0]
            print(f"B={B}: traced logits equal untraced: {torch.equal(lg2[:B], lg[:B])}", flush=True)
            ttnn.release_trace(dev, tid)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
