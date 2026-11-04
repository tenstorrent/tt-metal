# SPDX-License-Identifier: Apache-2.0
"""TEN-39: benchmark raw contiguous little-endian BF16 N-gram tables.

Examples (run from TT-Metal repository root):
  python models/demos/qwen38_flash_next/tests/benchmark_ngram_full.py \
    --path /data/ngram.bf16 --modes mmap pread --repeats 30 --output /tmp/ten39.json
  python models/demos/qwen38_flash_next/tests/benchmark_ngram_full.py \
    --path /data/ngram.bf16 --modes copy --repeats 30 --output /tmp/ten39-copy.json

The input MUST be raw BF16 rows, not a safetensors container. Cold-first-touch
is not a verified cold-page-cache run; see the report template for limitations.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding


class RawBF16Checkpoint:
    def __init__(self, path, offset, rows, width):
        # mode='c' is copy-on-write, but reads are backed by the original file.
        # int16 preserves all BF16 bits without numeric conversion.
        self.array = np.memmap(path, mode="c", dtype="<i2", offset=offset, shape=(rows, width))
        self.tensor = torch.from_numpy(self.array).view(torch.bfloat16)

    def ngram_table(self):
        return self.tensor


def rss_bytes():
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def quantile_ms(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * p)))]


def timed_lookup(embedding, indices):
    start = time.perf_counter_ns()
    result = embedding.lookup(indices)
    duration_ms = (time.perf_counter_ns() - start) / 1e6
    return result, duration_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--offset", type=int, default=0, help="Byte offset of raw BF16 payload")
    parser.add_argument("--rows", type=int, default=None, help="Row count; defaults to file payload size / 320")
    parser.add_argument("--modes", nargs="+", choices=("mmap", "copy", "pread"), default=["mmap", "pread"])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--dp", type=int, default=8)
    parser.add_argument("--seed", type=int, default=39)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ten39-benchmark.json"))
    args = parser.parse_args()
    if not args.path.is_file():
        parser.error(f"File not found: {args.path}")
    if args.repeats < 1 or args.dp < 1 or args.offset < 0:
        parser.error("repeats/dp must be positive and offset nonnegative")

    cfg = NGramConfig(
        vocab_size=151936,
        ngram_vocab_size_base=1009,
        seed=17,
        eos_token_id=2,
        ngram_size=3,
        heads_per_ngram=8,
        embed_dim=2560,
        ple_layer_index=0,
    )
    row_bytes = cfg.row_width * 2
    payload_bytes = args.path.stat().st_size - args.offset
    if payload_bytes <= 0 or payload_bytes % row_bytes:
        parser.error(f"Payload size must be a positive multiple of {row_bytes} bytes")
    rows = args.rows or payload_bytes // row_bytes
    if rows < 1 or rows * row_bytes > payload_bytes:
        parser.error("Invalid row count for supplied file/offset")

    print(f"Input: {args.path}, rows={rows:,}, width={cfg.row_width}, payload={rows * row_bytes / 2**30:.2f} GiB")
    print("WARNING: first_touch_ms is not a guaranteed cold-cache measurement.")
    if "copy" in args.modes:
        print("WARNING: copy mode allocates a separate full-size BF16 tensor; verify RAM/swap capacity.")

    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    # Fixed workloads across modes. Index-level benchmarking isolates table I/O
    # from hash computation and device upload.
    workloads = {
        "decode_1": torch.randint(rows, (args.dp, 1, cfg.heads), generator=generator),
        "prefill_128": torch.randint(rows, (args.dp, 128, cfg.heads), generator=generator),
    }
    checkpoint = RawBF16Checkpoint(args.path, args.offset, rows, cfg.row_width)
    results = {
        "path": str(args.path),
        "offset_bytes": args.offset,
        "rows": rows,
        "row_width": cfg.row_width,
        "table_bytes": rows * row_bytes,
        "dp": args.dp,
        "repeats": args.repeats,
        "seed": args.seed,
        "note": "first_touch_ms is NOT a controlled cold-page-cache latency; index-only CPU lookup",
        "results": {},
    }
    baseline = None
    for mode in args.modes:
        rss_before = rss_bytes()
        kwargs = {"residency": "copy" if mode == "copy" else "mmap"}
        if mode == "pread":
            kwargs.update(lookup_backend="pread", pread_path=str(args.path), pread_offset=args.offset)
        embedding = Qwen38NGramEmbedding(None, cfg, checkpoint, **kwargs)
        try:
            init_start = time.perf_counter()
            if mode != "pread":
                embedding.initialize()
            startup_s = time.perf_counter() - init_start
            rss_after = rss_bytes()
            mode_results = {
                "startup_s": startup_s,
                "rss_before_bytes": rss_before,
                "rss_after_initialize_bytes": rss_after,
                "resident_table_bytes": getattr(embedding, "resident_table_bytes", 0),
                "workloads": {},
            }
            for label, indices in workloads.items():
                output, first_ms = timed_lookup(embedding, indices)
                if mode == "mmap":
                    # Compare the other modes against exact BF16 bit patterns.
                    if baseline is None:
                        baseline = {}
                    baseline[label] = output.view(torch.int16).clone()
                elif baseline is not None and label in baseline:
                    if not torch.equal(output.view(torch.int16), baseline[label]):
                        raise AssertionError(f"{mode}/{label}: BF16 bit mismatch vs mmap")
                samples = []
                for _ in range(args.repeats):
                    _, ms = timed_lookup(embedding, indices)
                    samples.append(ms)
                mode_results["workloads"][label] = {
                    "first_touch_ms": first_ms,
                    "median_ms": statistics.median(samples),
                    "p95_ms": quantile_ms(samples, 0.95),
                    "max_ms": max(samples),
                }
                print(
                    f"{mode:5s} {label:11s} first={first_ms:9.3f}ms "
                    f"median={statistics.median(samples):9.3f}ms "
                    f"p95={quantile_ms(samples, 0.95):9.3f}ms"
                )
            results["results"][mode] = mode_results
        finally:
            embedding.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
