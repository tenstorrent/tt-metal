# SPDX-License-Identifier: Apache-2.0
"""Measure the effect of residual storage alone on a full FP32 continuation."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import fp32
import torch
from fp32 import Checkpoint, block, save_logits, snapshot_path
from score import compare


def round_residual(x, bits):
    """Round normal FP32 values to nearest, ties to even, preserving the exponent."""
    if not 1 <= bits <= 23 or x.dtype != torch.float32:
        raise ValueError("Expected FP32 and 1 to 23 fraction bits")
    if bits == 23:
        return x
    shift = 23 - bits
    raw = x.contiguous().view(torch.int32)
    bias = (1 << (shift - 1)) - 1
    return ((raw + bias + ((raw >> shift) & 1)) & -(1 << shift)).view(torch.float32)


def stable_groups(ckpt, i, x, gold, prompt):
    """Separate the two routed MLP calls so prefix GEMM dimensions remain fixed.

    CPU results may depend on the number of rows assigned to each expert.
    Recompute the prefix at its original group sizes. Use the clean suffix
    only for padding that call, never as part of the perturbed continuation.
    """
    original = fp32.routed

    def routed(inputs, weight, trace):
        assert torch.equal(inputs[:prompt], gold["shortcut"][:prompt]), i
        live = original(inputs, weight, trace)
        padded = torch.cat((inputs[:prompt], gold["shortcut"][prompt:]))
        control = {}
        reference = original(padded, weight, control)
        for name in ("expert_ids", "expert_weights"):
            assert torch.equal(trace[name][:prompt], control[name][:prompt]), (i, name)
            assert torch.equal(control[name], gold[name]), (i, name)
        assert torch.equal(reference, gold["routed_output"]), i
        delta = (live[:prompt] - reference[:prompt]).abs()
        trace["prefix_roundoff"] = float(delta.max())
        return torch.cat((reference[:prompt], live[prompt:]))

    with patch.object(fp32, "routed", routed):
        return block(ckpt, i, x)


@torch.inference_mode()
def probe(ckpt, root, out, bits, region):
    def load(name):
        return torch.load(root / f"{name}.pt", weights_only=True, mmap=True, map_location="cpu")

    t = time.monotonic()
    ids = load("tokens")["input_ids"]
    first = int(load("logits")["positions"][0])
    prompt = first + 1
    selected = {"prompt": slice(None, prompt), "continuation": slice(prompt, None), "both": slice(None)}[region]
    if not 1 < prompt < len(ids):
        raise ValueError("Expected a nonempty prompt and continuation")
    out.mkdir()
    x = ckpt.raw("tok_embeddings.weight")[ids].float()[:, None].repeat(1, 3, 1)
    rows = []
    for i, kind in enumerate(ckpt.config["hybrid_layer_pattern"]):
        if kind not in "M*":
            continue
        gold = load(f"layer_{i:02d}")
        if region == "continuation" and "expert_ids" in gold:
            state = stable_groups(ckpt, i, x, gold, prompt)
        else:
            state = block(ckpt, i, x)
        x = state["output"]
        target = gold["output"]
        if bits == 23:
            assert torch.equal(x, target), i
        if bits == 7:
            state_copy = x.clone()
        x[selected] = round_residual(x[selected], bits)
        if bits == 7:
            assert torch.equal(x[selected], state_copy[selected].bfloat16().float()), i
        assert torch.isfinite(x).all()
        if region == "continuation":
            assert torch.equal(x[:prompt], target[:prompt]), i
        error = (x - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)
        row = dict(layer=i, rel=float(error.mean()), prefix=float(error[:prompt].mean()), peak=float(error.max()))
        if "prefix_roundoff" in state:
            row.update(prefix_roundoff=state["prefix_roundoff"])
        if "expert_ids" in gold:
            changed = (state["expert_ids"].sort(-1).values != gold["expert_ids"].sort(-1).values).any(-1)
            row.update(prompt_changes=int(changed[:prompt].sum()), continuation_changes=int(changed[prompt:].sum()))
        rows.append(row)
        print(json.dumps(row), flush=True)
        del gold, state
    save_logits(ckpt, x, out, first)
    metrics = compare(root, out / "logits.pt")
    if bits == 23:
        assert metrics["all"]["kl_mean"] == 0 and metrics["all"]["top1"] == 1
    result = dict(bits=bits, region=region, seconds=time.monotonic() - t, scores=metrics, layers=rows)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bits", type=int, required=True)
    p.add_argument("--region", choices=("prompt", "continuation", "both"), default="both")
    args = p.parse_args()
    torch.set_num_interop_threads(1)
    probe(Checkpoint(snapshot_path()), args.root, args.out, args.bits, args.region)
