# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gemma3-4B text prefill latency on one chip, at π0.7-sized prefixes.

π0.7 never decodes text: per inference it runs one prefill of ~830-1,860 tokens. This times exactly that,
warm, eager and (where it captures) traced, without the demo's decode warmup.

    HF_MODEL=/path/to/gemma-3-4b-it TT_VISIBLE_DEVICES=0 MESH_DEVICE=P150 \
    python models/experimental/pi0_7/tests/perf/bench_gemma3_4b_prefill.py --seq 128 1024 2048
"""
import argparse
import statistics
import time

import torch
import ttnn

from models.demos.multimodal.gemma3.demo.text_demo import create_tt_model
from models.tt_transformers.tt.model_config import DecodersPrecision


def timed(fn, device, iters):
    out = []
    for _ in range(iters):
        ttnn.synchronize_device(device)
        t = time.perf_counter()
        fn()
        ttnn.synchronize_device(device)
        out.append((time.perf_counter() - t) * 1000)
    return statistics.median(out), min(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", type=int, nargs="+", default=[128, 1024, 2048])
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--precision", choices=["performance", "accuracy"], default="performance")
    p.add_argument("--no-trace", action="store_true")
    a = p.parse_args()

    device = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 1), l1_small_size=24576, trace_region_size=200_000_000, num_command_queues=1
    )
    try:
        prec = getattr(DecodersPrecision, a.precision)
        args, model, _, _ = create_tt_model(
            device,
            instruct=True,
            max_batch_size=1,
            optimizations=lambda m: prec(m.n_layers, m.model_name),
            max_seq_len=max(a.seq),
        )
        print(f"model {args.base_model_name} layers={args.n_layers} dim={args.dim} device={args.device_name}")
        rows = []
        for S in a.seq:
            tokens = torch.randint(0, 1000, (1, S))
            x, rg, rl = model.prepare_inputs_prefill(tokens)[:3]

            def run():
                o = model.ttnn_prefill_forward(x, rot_mats_global=rg, rot_mats_local=rl, user_id=0, get_last_token=-1)
                ttnn.deallocate(o)

            run()  # compile
            eager_med, eager_min = timed(run, device, a.iters)
            traced = None
            if not a.no_trace:
                try:
                    tid = ttnn.begin_trace_capture(device, cq_id=0)
                    o = model.ttnn_prefill_forward(
                        x, rot_mats_global=rg, rot_mats_local=rl, user_id=0, get_last_token=-1
                    )
                    ttnn.end_trace_capture(device, tid, cq_id=0)
                    traced = timed(lambda: ttnn.execute_trace(device, tid, cq_id=0, blocking=False), device, a.iters)
                    ttnn.release_trace(device, tid)
                    ttnn.deallocate(o)
                except Exception as e:  # report and keep the eager number
                    print(f"S={S}: trace failed: {type(e).__name__}: {str(e)[:200]}")
            rows.append((S, eager_med, eager_min, traced))
            print(
                f"S={S}: eager median {eager_med:.2f} ms (min {eager_min:.2f})"
                + (f", traced median {traced[0]:.2f} ms (min {traced[1]:.2f})" if traced else "")
            )
        print("\nseq_len | eager ms | traced ms")
        for S, em, _, tr in rows:
            print(f"{S:7d} | {em:8.2f} | {tr[0]:9.2f}" if tr else f"{S:7d} | {em:8.2f} |       n/a")
    finally:
        ttnn.close_mesh_device(device)


if __name__ == "__main__":
    main()
