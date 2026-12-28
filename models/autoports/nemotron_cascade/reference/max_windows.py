# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare fixed intermediate windows of the exact maximum-length teacher trajectory."""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .bounds import check
from .compare import compare
from .goldens import Checkpoint
from .max_later import observe_recurrent
from .max_reconstruct import load
from .streaming import streamed_block
from .trajectory import trajectory

LENGTH = 1048576
DECODE = 384
STARTS = (32768, 65536, *range(131072, LENGTH, 131072), LENGTH - DECODE)


def window(ids, allowed, x, model, start):
    n = start + DECODE
    positions = torch.arange(start - 1, n)
    logits = model.logits(x[positions])
    assert torch.isfinite(logits).all()
    return dict(tokens=ids[:n].clone(), positions=positions, score_mask=allowed[positions], logits=logits)


@torch.inference_mode()
def recover(args):
    begin = time.monotonic()
    endpoint = load(args.directory / "resume.pt")
    original = load(args.directory / "max.pt")
    assert endpoint["resume"] == 43 and endpoint["snapshot"] == str(args.weights.resolve())
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    ids, allowed = trajectory(tok, LENGTH)
    assert torch.equal(ids, original["tokens"]) and torch.equal(ids, endpoint["tokens"])
    assert torch.equal(allowed[original["positions"]], original["score_mask"])
    short = load(args.directory / "long.pt")
    assert torch.equal(ids[: len(short["tokens"])], short["tokens"])
    assert torch.equal(allowed[short["positions"]], short["score_mask"])
    x = endpoint["x"].clone()
    assert x.dtype == torch.float32 and x.shape == (LENGTH, 2688)
    model = Checkpoint(args.weights)
    assert len(model.config.layers_block_type) == 52
    for i in range(43, 52):
        layer = model.block(i)
        if args.boundaries and layer.block_type == "linear_attention":
            observe_recurrent(layer, x, i, args.boundaries)
        else:
            streamed_block(layer, x)
        del layer
        assert all(torch.isfinite(p).all() for p in x.split(8192))
        print("completed", i, time.monotonic() - begin, flush=True)
    last = window(ids, allowed, x, model, STARTS[-1])
    for k in ("tokens", "positions", "score_mask", "logits"):
        torch.testing.assert_close(last[k], original[k], atol=0, rtol=0)
    print("Endpoint exact", last["logits"].numel(), flush=True)
    args.output.mkdir(exist_ok=False)
    for start in STARTS[:-1]:
        w = window(ids, allowed, x, model, start)
        if start == STARTS[0]:
            assert torch.equal(w["positions"], short["positions"])
            print("32K full teacher vs independent shorter reference", compare(w["logits"], short, aggregate=True))
        torch.save(w, args.output / f"p{start}.pt")
        print("wrote", start, int(w["score_mask"].sum()), time.monotonic() - begin, flush=True)


def report(args):
    print("| Prior tokens | Matches | Top-1 | Mean KL | p95 KL | Worst bucket p95 | 32K bounds | 1M bounds |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows = []
    for start in STARTS:
        final = start == STARTS[-1]
        root = args.maximum if final else args.saved
        stem = "max" if final else f"p{start}"
        ref = load((args.directory if final else args.output) / f"{stem}.pt")
        assert torch.equal(ref["positions"], torch.arange(start - 1, start + DECODE))
        actual = load(root / f"{stem}-cold.pt")
        torch.testing.assert_close(actual, load(root / f"{stem}-cached.pt"), rtol=0, atol=0)
        result = compare(actual, ref, aggregate=True)
        m = result["overall"]
        high = max(b["kl_p95"] for b in result["buckets"])
        status = ["Met" if check(k, result) else "Missed" for k in ("long", "max")]
        print(
            f'| {start} | {m["matches"]}/{m["count"]} | {m["top1"]:.3%} | {m["kl_mean"]:.7f} | '
            f'{m["kl_p95"]:.7f} | {high:.7f} | {status[0]} | {status[1]} |'
        )
        rows.append((start, result))
    print("\n| Prior tokens | Scored interval | Count | Top-1 | Mean KL | p95 KL |")
    print("|---:|---|---:|---:|---:|---:|")
    for start, result in rows:
        for b in result["buckets"]:
            print(
                f'| {start} | {b["first"]}–{b["last"]} | {b["count"]} | {b["top1"]:.3%} | '
                f'{b["kl_mean"]:.7f} | {b["kl_p95"]:.7f} |'
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Original maximum teacher and checkpoint directory")
    p.add_argument("output", type=Path, help="New teacher windows")
    p.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    p.add_argument("--boundaries", type=Path, help="Also record the four final convolution and recurrence states")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path)
    mode.add_argument("--saved", type=Path, help="Directory with cold and restored adapter logits")
    p.add_argument("--maximum", type=Path, help="Original 1M adapter logits")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.weights:
        recover(args)
    else:
        if args.maximum is None:
            p.error("--saved requires --maximum")
        report(args)
