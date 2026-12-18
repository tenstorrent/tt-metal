# SPDX-License-Identifier: Apache-2.0
"""Save layer references only for the scored suffix of a long trajectory."""

import argparse
import time
from pathlib import Path

import torch

from .fp32 import Checkpoint, block, save_logits, snapshot_path


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    ckpt = Checkpoint(snapshot_path())
    tokens = torch.load(args.source / "tokens.pt", weights_only=True)
    ref = torch.load(args.source / "logits.pt", weights_only=True, mmap=True)
    ids = tokens["input_ids"]
    start = int(ref["positions"][0])
    assert torch.equal(ref["positions"], torch.arange(start, len(ids)))
    args.dest.mkdir(parents=True, exist_ok=False)
    torch.save(tokens, args.dest / "tokens.pt")
    t0 = time.monotonic()
    x = ckpt.raw("tok_embeddings.weight")[ids].float()[:, None].repeat(1, 3, 1)
    for i, kind in enumerate(ckpt.config["hybrid_layer_pattern"]):
        if kind not in "M*":
            continue
        trace = block(ckpt, i, x)
        x = trace["output"]
        if not x.isfinite().all():
            raise FloatingPointError(f"Nonfinite residual at {i}")
        suffix = {k: v[start:].clone() for k, v in trace.items() if v.size(0) == len(ids)}
        assert "output" in suffix and "post_attention" in suffix
        torch.save(suffix, args.dest / f"layer_{i:02d}.pt")
        print(i, kind, len(suffix), round(time.monotonic() - t0, 2), flush=True)
        del trace, suffix
    save_logits(ckpt, x, args.dest, start)
    reproduced = torch.load(args.dest / "logits.pt", mmap=True, weights_only=True)
    delta = (ref["logits"] - reproduced["logits"]).abs()
    print("logits nonzero", int(delta.count_nonzero()), "maximum", float(delta.max()), flush=True)
    assert torch.equal(ref["logits"], reproduced["logits"])


if __name__ == "__main__":
    main()
