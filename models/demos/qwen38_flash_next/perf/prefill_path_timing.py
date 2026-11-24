# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Warm timings of the two prefill paths of a single request at concurrency 1 (TEN-96), on the Galaxy with real
weights: the inputs of the cost table run_config.PREFILL_PATH_COSTS that chooses between them.

- resume: prefill_slots of one user from a prefix snapshot at each --resume-at position, with --left tokens of its
  prompt left (the passes a prefix-cache hit runs; a pass attends to everything before it, so the deeper the snapshot
  the dearer the pass),
- row split: prefill_slot_split of a whole --split-token prompt on all mesh rows,
- snapshot: snapshot_slot after each of those splits (what a split conversation turn adds between its split and its
  resume), each timed run after its own untimed split.

The model is the served one (all 48 layers unless --n-layers, the switches of tt/run_config.py from the environment)
with a prefix snapshot pool. warm_up_prefill runs first, as on the server, and every configuration runs once untimed
before its --reps timed runs, so only warm programs are timed; each run ends with the host logits read back, so it is
the whole prefill. The prompts are real prose (bench.long_text_tokens): the routed experts see real routing.

The resume prompts all extend one prompt, prefilled once from 0 with a snapshot at every --resume-at position (that
prefill is timed too: a full prefill for reference). A resume drops the snapshots past its prompt, so the positions
run deepest first, each --left ascending: every snapshot still needed stays valid. The row splits run last: a split
overwrites every chip's KV and drops every snapshot.

    python models/demos/qwen38_flash_next/perf/prefill_path_timing.py --out generated/prefill_path_timing
    # long context (warm-up and the first prefill grow with the length):
    python models/demos/qwen38_flash_next/perf/prefill_path_timing.py --resume-at 8192,65536,131072 \
        --left 1024,4096,16384 --split 65536,131072,262144 --reps 2

Writes timings.json (every run, the medians, the setup) and prints the medians and the cost table rows.
"""

import argparse
import datetime
import json
import os
import statistics
import sys
import time
from pathlib import Path

from models.demos.qwen38_flash_next.perf.bench import close_mesh, long_text_tokens, open_mesh

SLOT = 0  # chip (0, 0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume-at", default="8192", help="snapshot positions the resumes start from, comma-separated")
    p.add_argument("--left", default="128,256,512,1024,2048,4096", help="tokens left after the resume, comma-separated")
    p.add_argument("--split", default="4096,8192,16384,32768,65536", help="row-split prompt lengths, comma-separated")
    p.add_argument("--reps", type=int, default=3, help="timed runs per configuration (after one untimed)")
    p.add_argument("--n-layers", type=int, default=None, help="first n decoder layers (default: all 48)")
    p.add_argument("--max-seq-len", type=int, default=None, help="KV length (default: room for the longest prompt)")
    p.add_argument("--snapshots", type=int, default=None, help="prefix snapshots per chip (default: one per position)")
    p.add_argument("--out", type=Path, help="output directory (default: generated/prefill_path_timing/<time>)")
    a = p.parse_args(argv)
    a.resume_at = sorted((int(x) for x in a.resume_at.split(",") if x), reverse=True)  # deepest first
    a.left = sorted(int(x) for x in a.left.split(",") if x)
    a.snapshots = a.snapshots or len(a.resume_at)
    a.split = [int(x) for x in a.split.split(",") if x]
    return a


def default_max_seq_len(a, split_chunk_tokens):
    """Room for the longest prompt: its row split pads the last step to a whole step of all rows, and a prompt must
    end before max_seq_len."""
    longest = max([max(a.resume_at) + max(a.left, default=0), *a.split])
    return -(-(longest + 1) // split_chunk_tokens) * split_chunk_tokens + split_chunk_tokens


def build_model(mesh, a):
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs

    args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=a.max_seq_len)
    return Qwen38FlashNextModel(
        mesh,
        args,
        args.checkpoint(),
        n_layers=a.n_layers,
        cache_dir=args.weight_cache_path(),
        slot_users=True,
        prefix_snapshots=a.snapshots,
    )


def timed(fn, reps, check=None):
    """One untimed run (warm programs, warm caches), then reps timed ones -> [seconds]. check(), untimed, runs before
    every run: every run starts from the same state."""
    out = []
    for i in range(reps + 1):
        if check is not None:
            check()
        t0 = time.perf_counter()
        fn()
        if i:
            out.append(time.perf_counter() - t0)
    return out


def summary(runs):
    return {"median_s": statistics.median(runs), "min_s": min(runs), "max_s": max(runs), "runs_s": runs}


def main(argv=None):
    a = parse_args(argv)
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    from transformers import AutoTokenizer

    from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK_TOKENS
    from models.demos.qwen38_flash_next.tt.run_config import active_config

    if a.max_seq_len is None:
        a.max_seq_len = default_max_seq_len(a, 8 * PREFILL_CHUNK_TOKENS)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = a.out or Path(__file__).resolve().parents[4] / "generated/prefill_path_timing" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output: {out_dir}, max_seq_len {a.max_seq_len}")
    tokenizer = AutoTokenizer.from_pretrained(os.environ["HF_MODEL"])
    result = {"argv": sys.argv, "setup": {k: str(v) for k, v in vars(a).items()}}

    mesh = open_mesh()
    try:
        t0 = time.perf_counter()
        model = build_model(mesh, a)
        result["setup"]["load_s"] = time.perf_counter() - t0
        result["setup"]["prefill_chunk"] = model.prefill_chunk
        assert all(
            q % model.prefill_chunk == 0 for q in a.resume_at
        ), f"--resume-at: multiples of {model.prefill_chunk}"
        result["warm_up_prefill"] = model.warm_up_prefill()
        result["config"] = active_config(model, traced=False)
        print(f"warm-up: {result['warm_up_prefill']}")

        # Resume: one prompt prefilled from 0 with a snapshot at every --resume-at, then its prefixes resumed from them.
        base = long_text_tokens(tokenizer, 1, max(a.resume_at) + max(a.left))[0]
        model.slots.live[:] = False
        t0 = time.perf_counter()
        model.prefill_slots({SLOT: base}, save_at={SLOT: {q: {"stride"} for q in a.resume_at}})
        result["full_prefill"] = {"tokens": base.numel(), "seconds": time.perf_counter() - t0}
        print(f"full prefill of {base.numel()} tokens (setup, cold): {result['full_prefill']['seconds']:.2f} s")
        chip = model.slots.chip(SLOT)

        def resume(start, n):
            def run():
                model.slots.free(SLOT)
                model.prefill_slots({SLOT: base[:n]}, start=start)

            return run

        def snapshot_ready(start):
            def check():
                # The same cache state for every run: the snapshot at start, and the KV of base's first start tokens.
                assert model.prefix_cache.find(chip, start) is not None, f"no snapshot at {start}"
                held = model.prefix_cache.held(chip, base[:start])
                assert held >= start, f"the chip's KV holds {held} tokens of the prompt, the resume needs {start}"

            return check

        result["resume"] = {}
        for start in a.resume_at:  # deepest first: a resume drops the snapshots past its prompt
            result["resume"][start] = {}
            for left in a.left:
                runs = timed(resume(start, start + left), a.reps, check=snapshot_ready(start))
                result["resume"][start][left] = summary(runs)
                print(f"resume at {start:>6}, {left:>6} left: median {statistics.median(runs):7.2f} s  {runs}")

        # Row split: last, it drops every snapshot.
        result["split"] = {}
        for n in a.split:
            prompt = long_text_tokens(tokenizer, 1, n)[0]
            if not model.split_fits(n):
                print(f"row split of {n}: does not fit max_seq_len {a.max_seq_len}, skipped")
                continue

            def split(prompt=prompt):
                model.slots.live[:] = False
                model.prefill_slot_split(SLOT, prompt)

            runs = timed(split, a.reps)
            result["split"][n] = summary(runs)
            print(f"row split {n:>6}: median {statistics.median(runs):7.2f} s  {runs}")
            # The snapshot a split conversation turn saves after its split (PREFILL_PATH_COSTS.snapshot): each timed
            # snapshot_slot follows its own untimed split.
            if n % model.prefill_chunk == 0:
                runs = timed(lambda: model.snapshot_slot(SLOT), a.reps, check=split)
                result.setdefault("snapshot", {})[n] = summary(runs)
                print(f"snapshot after the split {n:>6}: median {statistics.median(runs):7.3f} s  {runs}")
    finally:
        (out_dir / "timings.json").write_text(json.dumps(result, indent=2, default=str))
        close_mesh(mesh)

    print("\nrun_config.PREFILL_PATH_COSTS (tokens, median seconds):")
    for start, by_left in sorted(result["resume"].items()):
        print(f"    resume at {start} (tokens left):", tuple((k, round(v["median_s"], 2)) for k, v in by_left.items()))
    print("    split (prompt tokens):", tuple((k, round(v["median_s"], 2)) for k, v in result["split"].items()))
    snapshots = [v["median_s"] for v in result.get("snapshot", {}).values()]
    if snapshots:
        print(f"    snapshot: {max(snapshots):.3f} (the largest median over the splits)")
    print(f"written: {out_dir / 'timings.json'}")


if __name__ == "__main__":
    main()
