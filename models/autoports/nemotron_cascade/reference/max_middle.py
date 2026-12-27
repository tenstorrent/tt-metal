# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Restore intermediate FP32 million-token checkpoints lost to rolling replacement."""

import argparse
import time
from pathlib import Path

import torch

from .goldens import Checkpoint
from .max_layers import save
from .streaming import streamed_block


@torch.inference_mode()
def recover(a):
    start = time.monotonic()
    torch.set_num_threads(a.threads)
    model = Checkpoint(a.weights)
    raw = torch.load(a.early / "full4.pt", mmap=True, weights_only=True)
    assert raw.shape == (1048576, 2688) and raw.dtype == torch.float32
    x = raw.clone()
    assert torch.equal(x[-16384:], torch.load(a.early / "4.pt", mmap=True, weights_only=True))
    del raw
    a.output.mkdir(parents=True, exist_ok=False)
    save(x[-16384:].clone(), a.output, "4")
    for i in range(5, a.last + 1):
        print("Begin", i, time.monotonic() - start, flush=True)
        layer = model.block(i)
        streamed_block(layer, x)
        del layer
        if not all(torch.isfinite(z).all() for z in x.split(8192)):
            raise ValueError(f"Nonfinite output at {i}")
        if i == 5:
            # A full triangular computation can have a different
            # reduction order from right-aligned query batches.
            ref = torch.load(a.early / "5.pt", mmap=True, weights_only=True)
            delta = (x[-len(ref) :] - ref).norm() / ref.norm()
            print("Full versus masked last 4096", float(delta), flush=True)
            assert delta < 1e-4
        save(x[-16384:].clone(), a.output, str(i))
        if i in a.full:
            save(x, a.output, f"full{i}")
        print("End", i, model.config.layers_block_type[i], time.monotonic() - start, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("early", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--last", type=int, default=18, choices=range(5, 42))
    p.add_argument("--full", type=int, nargs="+", default=[5, 11, 12, 18])
    p.add_argument("--threads", type=int, default=8)
    recover(p.parse_args())
