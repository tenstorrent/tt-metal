# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure inherited Mamba history effects on otherwise exact suffix inputs."""

import argparse
import json
import time
from pathlib import Path

import torch

from .compare import compare
from .goldens import Checkpoint
from .max_mamba import calculate, rel, stats
from .streaming import streamed_block


def read(path):
    return torch.load(path, weights_only=True, mmap=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    t = time.monotonic()
    model = Checkpoint(args.weights)
    if args.tail:
        gold = read(args.tail)
        assert len(gold["tokens"]) == 1048576
        for root in args.capture:
            x = read(args.exact / "42.pt").clone()
            assert x.shape == (16384, 2688)
            for i in range(43, 52):
                block = model.block(i)
                if i % 2:
                    assert block.block_type == "moe"
                    streamed_block(block, x)
                else:
                    assert block.block_type == "linear_attention"
                    x, _, _, _ = calculate(block, x, read(root / f"state-{i}.pt"))
                ref = read(args.exact / f"{i}.pt")[-385:]
                print(
                    json.dumps(
                        dict(
                            layer=i,
                            source=root.name,
                            elapsed=time.monotonic() - t,
                            last_residual=rel(x[-385:] - ref, ref),
                        )
                    ),
                    flush=True,
                )
            logits = model.logits(x[-385:])
            print(
                json.dumps(
                    dict(source=root.name, elapsed=time.monotonic() - t, **compare(logits, gold, aggregate=True))
                ),
                flush=True,
            )
        return
    for idx in args.layers:
        block = model.block(idx)
        x = read(args.exact / f"{idx-1}.pt")
        ref = read(args.exact / f"{idx}.pt")
        assert x.shape == ref.shape == (16384, 2688)
        branch = ref - x
        for root in args.capture:
            pair = read(root / f"state-{idx}.pt")
            assert all(v.isfinite().all() for v in pair)
            y, _, _, da = calculate(block, x, pair)
            assert torch.isfinite(y).all()
            diff = y - ref
            keep = da.double().sum(0).exp()
            row = dict(
                layer=idx,
                source=root.name,
                elapsed=time.monotonic() - t,
                retained_heads=int((keep > 0.35).sum()),
                peak_keep=float(keep.max()),
                full=stats(diff, branch),
                first_4k=stats(diff[:4096], branch[:4096]),
                last_385=stats(diff[-385:], branch[-385:]),
                last_residual=stats(diff[-385:], ref[-385:]),
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("exact", type=Path)
    p.add_argument("capture", type=Path, nargs="+")
    p.add_argument("--tail", type=Path, help="Run all 9 layers from post42 and compare to this full teacher")
    p.add_argument("--layers", type=int, nargs="+", default=[0, 2, 4, 44, 46, 48, 50])
    run(p.parse_args())
