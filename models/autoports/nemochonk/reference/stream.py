# SPDX-License-Identifier: Apache-2.0
"""Bounded-memory fp32 reference and cost probes for near-limit positions."""

import argparse
import time
from pathlib import Path

import torch
from corpus import examples, tekken
from fp32 import LOCAL, NATIVE, Carry, Checkpoint, block, save_logits, select_indices, snapshot_path, sparse_rows


def wait_for_ram(gib):
    while True:
        available = next(
            int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        if available >= gib * 1024**2:
            return
        print(f"Waiting for {gib} GiB headroom, {available/1024**2:.1f} GiB available", flush=True)
        time.sleep(30)


@torch.inference_mode()
def bench():
    # The total number of causal key/query pairs is approximated by L queries at L/2.
    torch.manual_seed(123)
    tokens = 1048576
    n = 512
    k = torch.randn(tokens // 2, 128)
    q = torch.randn(n, 4, 128)
    mix = torch.randn(n, 4)
    for group in (64, 128, 256):
        start = time.perf_counter()
        idx = select_indices(q, k, mix, group=group)
        elapsed = time.perf_counter() - start
        print(f"indexer group={group} {elapsed:.3f}s projected {8 * tokens / n * elapsed / 3600:.2f}h", flush=True)
    key = torch.randn(tokens // 2, 256)
    val = torch.randn_like(key)
    query = torch.randn(n, 16, 256)
    y = torch.empty_like(query)
    start = time.perf_counter()
    sparse_rows(query, key, val, idx, y)
    elapsed = time.perf_counter() - start
    print(f"sparse rows {elapsed:.3f}s projected {8 * tokens / n * elapsed / 3600:.2f}h", flush=True)


@torch.inference_mode()
def stream(ckpt, data, prefix, outdir, chunksize, resume=False):
    n = len(data["input_ids"])
    assert n <= ckpt.config["max_position_embeddings"]
    assert n > prefix and 1 <= chunksize <= n
    outdir.mkdir(parents=True, exist_ok=resume)
    final = outdir / "saved.pt"
    pattern = ckpt.config["hybrid_layer_pattern"]
    started = time.perf_counter()
    if resume:
        ids = torch.load(outdir / "tokens.pt", weights_only=True)
        assert all(torch.equal(ids[key], value) for key, value in data.items())
        saved = torch.load(final, weights_only=True)
        begin = saved["index"] + 1
        x = saved["residual"]
        print(f"Resuming from mixer {begin-1}", flush=True)
    else:
        torch.save(data, outdir / "tokens.pt")
        begin = 0
        x = torch.empty(n, 3, 3072)
        embedding = ckpt.raw("tok_embeddings.weight")
        for start in range(0, n, chunksize):
            region = slice(start, start + chunksize)
            x[region] = embedding[data["input_ids"][region]][:, None]
    for i, kind in enumerate(pattern):
        if i < begin or kind not in "M*":
            continue
        layer_start = time.perf_counter()
        carry = Carry(n)
        for start in range(0, n, chunksize):
            wait_for_ram(48)
            current = x[start : start + chunksize]
            out = block(ckpt, i, current, carry)["output"]
            if not torch.isfinite(out).all():
                raise FloatingPointError(f"nonfinite output at {i}, position {start}")
            current.copy_(out)
            del out
            if start % (chunksize * 4) == 0 or carry.offset == n:
                print(
                    f"{i:02d} {kind} through {carry.offset}/{n} rms={current.square().mean().sqrt():.5g} layer={time.perf_counter()-layer_start:.2f}s total={time.perf_counter()-started:.2f}s",
                    flush=True,
                )
        del carry
        if kind == "*":
            # Keep one restart point. Each sparse block is expensive at 1M.
            tmp = outdir / "saving.pt"
            torch.save(dict(index=i, residual=x), tmp)
            tmp.replace(final)
    save_logits(ckpt, x, outdir, prefix)
    print(f"finished {n} tokens in {time.perf_counter()-started:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--chunk-size", type=int, default=16384)
    parser.add_argument("--prefix-length", type=int, default=1048576 - 512)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.bench:
        bench()
    else:
        if not NATIVE:
            raise RuntimeError("Build native.so as documented in notes.md before running the long reference")
        wait_for_ram(96)
        snapshot = snapshot_path()
        data = examples(tekken(snapshot), args.prefix_length)
        outdir = args.output or LOCAL / f"long_{args.prefix_length}"
        stream(Checkpoint(snapshot), data, args.prefix_length, outdir, args.chunk_size, args.resume)
