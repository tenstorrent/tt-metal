# SPDX-License-Identifier: Apache-2.0
"""Inject one residual rounding at a selected CPU block boundary and replay in FP32."""

import argparse
import json
from pathlib import Path

import torch
from fp32 import Checkpoint, block, save_logits, snapshot_path
from score import score


def rounded(x, mode):
    if mode == "bf16":
        return x.bfloat16().float()
    if mode == "fp19":
        # fp32 exponent and ten explicit fraction bits, ties to even.
        bits = x.contiguous().view(torch.int32)
        return ((bits + 4095 + ((bits >> 13) & 1)) & -8192).view(torch.float32)
    if mode == "control":
        return x
    raise ValueError(mode)


@torch.inference_mode()
def replay(ckpt, root, layer, mode, out):
    def load(key):
        return torch.load(root / (key + ".pt"), mmap=True, weights_only=True, map_location="cpu")

    ref = load("logits")
    first = int(ref["positions"][0])
    pattern = ckpt.config["hybrid_layer_pattern"]
    if not 0 <= layer < len(pattern) or pattern[layer] not in "M*":
        raise ValueError("Expected a GDP or attention block index")
    out.mkdir()
    rows = []
    x = None
    for i, kind in enumerate(pattern):
        if i < layer or kind not in "M*":
            continue
        gold = load(f"layer_{i:02d}")
        expected = gold["output"]
        if i == layer:
            x = rounded(expected, mode)
            routes = None
        else:
            state = block(ckpt, i, x)
            x = state["output"]
            routes = state.get("expert_ids")
        if not x.isfinite().all():
            raise FloatingPointError(i)
        rel = (x - expected).flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)
        row = dict(
            index=i,
            mean=float(rel.mean()),
            peak=float(rel.max()),
            position=int(rel.argmax()),
            continuation=float(rel[first:].mean()),
        )
        if routes is not None:
            changed = (routes.sort(-1).values != gold["expert_ids"].sort(-1).values).any(dim=1)
            row["changed_sets"] = int(changed.sum())
        rows.append(row)
        print(json.dumps(row), flush=True)
    save_logits(ckpt, x, out, first)
    test = torch.load(out / "logits.pt", mmap=True, weights_only=True, map_location="cpu")
    result = score(ref, test, load("tokens")["score_mask"])
    print(json.dumps(result), flush=True)
    (out / "metrics.json").write_text(json.dumps(dict(mode=mode, layer=layer, blocks=rows, scores=result), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--mode", choices=("control", "fp19", "bf16"), required=True)
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    replay(Checkpoint(snapshot_path()), args.goldens, args.layer, args.mode, args.out)
