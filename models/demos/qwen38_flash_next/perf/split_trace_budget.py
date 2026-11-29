# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Trace region and DRAM the row-split step traces need, on the Galaxy with real weights: the serving start-up order
(decode widths compiled, warm_up_prefill, Qwen38FlashNextModel.capture_split_traces, then the decode traces through
capture_decode_traces), then row-split prompts of the --prompts lengths, each twice, with the trace events.

What it answers: the trace region bytes and capture seconds of every row-split key a served prompt can take (in
start-up order), the decode traces' bytes next to them, the DRAM left per chip, and whether a served prompt captures
anything after start-up (it must not) or runs eager steps (keys left out by the budget). To measure every key, open a
large region and lift the bounds:

    QWEN38_MAX_SPLIT_TRACES=1000 python models/demos/qwen38_flash_next/perf/split_trace_budget.py \\
        --region-mb 6144 --reserve-mb 700 --out generated/split_trace_budget

With the serving region (--region-mb 900, the default bounds) it shows what the server would trace.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Sweep prompt lengths as the server sees them: the benchmark ISL plus the chat template's 52 tokens.
DEFAULT_PROMPTS = "2100,4148,8244,16436,32820,65588,131124"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-seq-len", type=int, default=1048576)
    p.add_argument("--region-mb", type=int, default=900, help="trace region the mesh opens with (MiB)")
    p.add_argument("--reserve-mb", type=int, default=None, help="QWEN38_DECODE_TRACE_RESERVE_MB (default: estimate)")
    p.add_argument("--prompts", default=DEFAULT_PROMPTS, help="row-split prompt lengths to run after start-up")
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.prompts = [int(x) for x in a.prompts.split(",") if x]
    return a


def main(argv=None):
    a = parse_args(argv)
    # Read when the modules import: set first (run_config imports nothing of the model).
    from models.demos.qwen38_flash_next.tt.run_config import TRACE_REGION_SIZE_ENV

    os.environ[TRACE_REGION_SIZE_ENV] = str(a.region_mb << 20)
    if a.reserve_mb is not None:
        os.environ["QWEN38_DECODE_TRACE_RESERVE_MB"] = str(a.reserve_mb)
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    import torch

    from models.demos.qwen38_flash_next.perf.bench import close_mesh, open_mesh
    from models.demos.qwen38_flash_next.tt.device_memory import dram_line, dram_per_chip
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
    from models.demos.qwen38_flash_next.tt.run_config import prefix_snapshots
    from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace
    from models.demos.qwen38_flash_next.tt.split_trace import trace_memory

    a.out.mkdir(parents=True, exist_ok=True)
    result = {"argv": sys.argv, "region_mb": a.region_mb, "max_seq_len": a.max_seq_len, "prompts": {}}
    mesh = open_mesh()
    try:
        args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=a.max_seq_len)
        model = Qwen38FlashNextModel(
            mesh,
            args,
            args.checkpoint(),
            n_layers=a.n_layers,
            cache_dir=args.weight_cache_path(),
            slot_users=True,
            prefix_snapshots=prefix_snapshots(),
        )
        decode = SlotDecodeTrace(model)
        t0 = time.perf_counter()
        decode.warm_up_programs()
        decode.prepare_capture_inputs()
        result["warm_up_prefill"] = model.warm_up_prefill()
        result["startup_seconds_before_split"] = time.perf_counter() - t0
        split = model.capture_split_traces()
        tracer = model.split_trace
        need = dict(model.startup_split_keys())
        result["split"] = {
            "traced": len(split["traced"]) if split else 0,
            "eager": len(split["eager"]) if split else 0,
            "seconds": split["seconds"] if split else 0,
            "trace_bytes": split["trace_bytes"] if split else 0,
            "keys": [
                {
                    "key": repr(k),
                    "from_tokens": n,
                    "step": i,
                    "traced": tracer is not None and tracer.has(k),
                    **((tracer.capture_stats.get(k) or {}) if tracer is not None else {}),
                    "eager_reason": (split or {}).get("eager", {}).get(k),
                }
                for k, (n, i) in need.items()
            ],
        }
        result["decode"] = model.capture_decode_traces(decode)
        result["split_live_after_decode"] = len(tracer.traces) if tracer is not None else 0
        result["trace_region"] = trace_memory(mesh)
        free = dram_per_chip(mesh)
        result["dram_per_chip"] = list(free) if free else None
        result["startup_seconds"] = time.perf_counter() - t0
        print(f"start-up done in {result['startup_seconds']:.0f} s; {dram_line(mesh)}")

        before = tracer.events() if tracer is not None else None
        gen = torch.Generator().manual_seed(0)
        for n in a.prompts:
            if not model.split_fits(n):
                print(f"{n}: does not fit the row split, skipped")
                continue
            runs = []
            for _ in range(2):
                tokens = torch.randint(0, model.vocab, (n,), generator=gen)
                model.slots.live[:] = False
                events = tracer.events() if tracer is not None else None
                t = time.perf_counter()
                model.prefill_slot_split(0, tokens)
                runs.append(
                    {
                        "seconds": time.perf_counter() - t,
                        "events": {k: v - events[k] for k, v in tracer.events().items() if k != "live"}
                        if tracer is not None
                        else None,
                    }
                )
            model.slots.live[:] = False
            steps = model._row_split_plan(n)
            keys = [tuple(warm_key[1:]) for warm_key, _ in model._split_step_keys(steps)]  # the trace keys
            eager = sum(1 for k in keys if tracer is None or not tracer.has(k))
            result["prompts"][n] = {"steps": len(steps), "eager_steps": eager, "runs": runs}
            print(
                f"{n} tokens: {len(steps)} steps ({eager} eager), "
                + ", ".join(f"{r['seconds']:.2f} s {r['events']}" for r in runs)
            )
        after = tracer.events() if tracer is not None else None
        result["captures_after_startup"] = after["captures"] - before["captures"] if tracer is not None else 0
        print(f"split captures after start-up: {result['captures_after_startup']} (must be 0)")
    finally:
        (a.out / "budget.json").write_text(json.dumps(result, indent=2, default=str))
        close_mesh(mesh)
    print(f"written: {a.out / 'budget.json'}")


if __name__ == "__main__":
    main()
