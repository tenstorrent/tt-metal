# SPDX-License-Identifier: Apache-2.0
"""Sensitivity of an FP32 teacher to one or more storage formats.

These are diagnostic counterfactuals. The TT ISA has additional rounding
within a tile, and the prompt and decode graphs can have different operand
formats. Never substitute a diagnostic run for the teacher or a device test.
"""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import fp32
import torch
from bfp import rounded
from precision import Approximate
from score import score


def bf(x):
    return x.bfloat16().float()


def load(root, key):
    return torch.load(root / f"{key}.pt", mmap=True, weights_only=True, map_location="cpu")


@torch.inference_mode()
def measure(args):
    start = time.monotonic()
    data = load(args.goldens, "tokens")
    ref = load(args.goldens, "logits")
    ids = data["input_ids"]
    ckpt = (
        Approximate(fp32.snapshot_path(), 1, False, protect_v=True)
        if args.gdp
        else fp32.Checkpoint(fp32.snapshot_path())
    )
    exact = not any((args.gdp, args.residual, args.operands, args.activation))
    linear, write = fp32.F.linear, fp32.write

    def multiply(x, weight, bias=None):
        # Only model a cast of the activation, never quantize a matrix twice.
        # The 512 by 3072 router uses a high and a low shortcut on device.
        if args.operands and weight.shape != (512, 3072):
            x = bf(x)
        result = linear(x, weight, bias)
        if args.activation and weight.shape != (512, 3072):
            result = bf(result)
        return result

    def store(x, update, w, branch):
        y = write(x, update, w, branch)
        return bf(y) if args.residual else y

    x = ckpt.raw("tok_embeddings.weight")[ids].float()[:, None].repeat(1, 3, 1)
    trace = []
    with patch.object(fp32.F, "linear", multiply), patch.object(fp32, "write", store):
        for i, kind in enumerate(ckpt.config["hybrid_layer_pattern"]):
            if kind not in "M*":
                continue
            gold = load(args.goldens, f"layer_{i:02d}")
            part = fp32.block(ckpt, i, x)
            x = part["output"]
            if not torch.isfinite(x).all():
                raise FloatingPointError(i)
            if exact and not torch.equal(x, gold["output"]):
                raise AssertionError(f"Control drift at layer {i}")
            metrics = dict(layer=i)
            for name in ("attention_output", "post_attention", "output"):
                expected = gold[name]
                metrics[name] = float((part[name] - expected).norm() / expected.norm())
            if "expert_ids" in part:
                a, b = (t["expert_ids"].sort(-1).values for t in (gold, part))
                mismatch = (a != b).any(-1)
                metrics["changed"] = int(mismatch.sum())
                metrics["changed_scored"] = int(mismatch[ref["positions"]].sum())
            trace.append(metrics)
            print(json.dumps(metrics), flush=True)
            del part, gold
    positions = ref["positions"]
    hidden = fp32.read(x[positions], ckpt("wide_residual_readout.read_logit"), ckpt("norm.weight"))
    weight = ckpt.raw("output.weight")
    head = {}
    for mode in ("fp32", "bf16-input", "bf16-input-bfp8-weight"):
        h = hidden if mode == "fp32" else bf(hidden)
        if mode.endswith("weight"):
            # Round across 16 consecutive vocabulary entries, a TP-local face row.
            logits = torch.cat([linear(h, rounded(w.float())) for w in weight.split(4096)], -1)
        else:
            logits = linear(h, weight.float())
        if exact and mode == "fp32" and not torch.equal(logits, ref["logits"]):
            raise AssertionError("Control logits changed")
        head[mode] = score(ref, dict(positions=positions, logits=logits), data["score_mask"])
        print(mode, json.dumps(head[mode]["all"]), flush=True)
    result = dict(
        options={k: v for k, v in vars(args).items() if isinstance(v, bool)},
        seconds=time.monotonic() - start,
        head=head,
        trace=trace,
    )
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--residual", action="store_true", help="BF16 immediately after every residual write")
    p.add_argument("--operands", action="store_true", help="BF16 into non-router GEMMs")
    p.add_argument("--activation", action="store_true", help="BF16 on non-router GEMM outputs")
    p.add_argument("--gdp", action="store_true", help="BFP8_B on GDP W1 except the protected V stripes")
    torch.set_num_interop_threads(1)
    measure(p.parse_args())
