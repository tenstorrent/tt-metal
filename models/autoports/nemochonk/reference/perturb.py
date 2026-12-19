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


def switches(ckpt, index, expected, trial):
    """Measure FP32 top-k discontinuities on the exact inputs to this router."""
    prefix = f"layers.{index}."
    gate = ckpt(prefix + "gate.weight")
    bias = ckpt(prefix + "router_biases")

    def rank(state):
        raw = torch.nn.functional.linear(state["shortcut"], gate).sigmoid()
        values, ids = (raw + bias).topk(11)
        if not torch.equal(ids[:, :10].sort(-1).values, state["expert_ids"].sort(-1).values):
            raise AssertionError(f"Inconsistent selection at {index}")
        return raw, values[:, 9] - values[:, 10]

    ideal, margin = rank(expected)
    actual, _ = rank(trial)
    selected = expected["expert_ids"]
    changed = (selected.sort(-1).values != trial["expert_ids"].sort(-1).values).any(-1)
    delta = (ideal - actual).abs().amax(-1)
    # A different member requires crossing the reference rank 10/11 gap.
    if (margin[changed] > 2 * delta[changed] + 2e-7).any():
        raise AssertionError("Selection inconsistent with measured scores")
    result = dict(reference_gap_median=margin.median().item(), max_error=delta.max().item())
    if changed.any():
        value, position = margin.masked_fill(~changed, -1).max(0)
        result.update(
            changed_gap_max=value.item(),
            position=int(position),
            first_positions=changed.nonzero().flatten()[:8].tolist(),
            original=selected[position].tolist(),
            trial=trial["expert_ids"][position].tolist(),
            changed_gap_median=margin[changed].median().item(),
        )
    return result


class FixedRoutes:
    """Diagnostic intervention on top-k membership only. Never used to generate a golden."""

    def __init__(self, checkpoint, index, routes):
        self.original = checkpoint
        self.config = checkpoint.config
        self.key = f"layers.{index}.router_biases"
        # The score is a sigmoid. Gaps of two force both the same membership
        # and the same reduction order without touching the unbiased weights.
        self.bias = torch.zeros((len(routes), 512))
        priority = 2 * torch.arange(10, 0, -1, dtype=self.bias.dtype)
        self.bias.scatter_(1, routes, priority.expand_as(routes))

    def __call__(self, name):
        return self.bias if name == self.key else self.original(name)


@torch.inference_mode()
def boundary_cast(x, mode, region, first):
    """The first scored row is the last input of the initial prompt."""
    if region == "all":
        return rounded(x, mode)
    if not 0 <= first < len(x) - 1:
        raise ValueError("A split experiment requires prompt and continuation rows")
    if region == "prompt":
        rows = slice(None, first + 1)
    elif region == "continuation":
        rows = slice(first + 1, None)
    else:
        raise ValueError(region)
    y = x.clone()
    y[rows] = rounded(x[rows], mode)
    return y


@torch.inference_mode()
def replay(ckpt, root, layer, mode, out, *, fix_routes=False, region="all"):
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
            x = boundary_cast(expected, mode, region, first)
            routes = None
        else:
            frozen = fix_routes and "expert_ids" in gold
            source = FixedRoutes(ckpt, i, gold["expert_ids"]) if frozen else ckpt
            state = block(source, i, x)
            if frozen and not torch.equal(gold["expert_ids"], state["expert_ids"]):
                raise AssertionError(f"Expert intervention failed at {i}")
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
        if fix_routes and mode == "control" and not torch.equal(x, expected):
            raise AssertionError(f"Control replay diverged at {i}")
        if routes is not None:
            changed = (routes.sort(-1).values != gold["expert_ids"].sort(-1).values).any(dim=1)
            row["changed_sets"] = int(changed.sum())
            row["prompt_switches"] = int(changed[: first + 1].sum())
            row["continuation_switches"] = int(changed[first + 1 :].sum())
            if not fix_routes and mode != "control":
                row["cutoff"] = switches(ckpt, i, gold, state)
        rows.append(row)
        print(json.dumps(row), flush=True)
    save_logits(ckpt, x, out, first)
    test = torch.load(out / "logits.pt", mmap=True, weights_only=True, map_location="cpu")
    result = score(ref, test, load("tokens")["score_mask"])
    print(json.dumps(result), flush=True)
    (out / "metrics.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                layer=layer,
                fix_routes=fix_routes,
                region=region,
                prompt_rows=first + 1,
                blocks=rows,
                scores=result,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--mode", choices=("control", "fp19", "bf16"), required=True)
    parser.add_argument("--fix-routes", action="store_true", help="Fix top-k membership and order from the FP32 trace")
    parser.add_argument("--region", choices=("all", "prompt", "continuation"), default="all")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    replay(
        Checkpoint(snapshot_path()),
        args.goldens,
        args.layer,
        args.mode,
        args.out,
        fix_routes=args.fix_routes,
        region=args.region,
    )
