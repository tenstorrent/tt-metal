# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check record hashes and compare terminal hidden states, caches and logits across chunk schedules."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import checked_record
from tt_py_test_utils_common.measure.accuracy import nrmse, pcc


def metrics(actual, expected):
    """Use the same FP64 reductions as the block gates, including for large packed residuals."""
    if actual.shape != expected.shape:
        raise ValueError("Invalid comparison")
    try:
        return dict(pcc=float(pcc(expected, actual)), nrmse=float(nrmse(expected, actual, floor=1e-12)))
    except ValueError as error:
        raise ValueError("Invalid comparison") from error


def within_tolerance(pcc, nrmse):
    return pcc >= 0.99 and nrmse <= 0.10


def reference_top1(expected):
    """The original FP32 head alone determines the target and the margin."""
    if expected.ndim != 2 or expected.shape[-1] < 2:
        raise ValueError("Invalid logit window")
    if not torch.isfinite(expected).all():
        raise ValueError("Nonfinite logit window")
    best = expected.float().topk(2, dim=-1).values
    # argmax resolves a tie at the first index. topk's index order on tied rows is unspecified.
    return expected.argmax(dim=-1), best[:, 0] - best[:, 1]


def compare_top1(actual, ids, gap, vocab):
    if actual.shape != (len(ids), vocab) or gap.shape != ids.shape:
        raise ValueError("Invalid logit window")
    if not torch.isfinite(actual).all():
        raise ValueError("Nonfinite logit window")
    return actual.argmax(dim=-1) == ids, gap, gap >= 1.0


def prediction_rows(actual, expected):
    """Compare greedy predictions and select high-margin rows from the original reference alone."""
    return compare_top1(actual, *reference_top1(expected), expected.shape[-1])


def margin_hits(actual, expected):
    """Select high-margin rows using the CPU reference alone."""
    same, _, eligible = prediction_rows(actual, expected)
    return int((same & eligible).sum()), int(eligible.sum())


def terminal(path: Path, *, layer_tail_chunks=None):
    manifest = json.loads((path / "manifest.json").read_text())
    count = len(manifest["tokens"])
    size = manifest["chunk_size"]
    if not count or type(size) is not int or size < 1:
        raise ValueError("Empty prompt or invalid chunk size")
    starts = range(0, count, size)
    if layer_tail_chunks is not None and (
        type(layer_tail_chunks) is not int or not 1 <= layer_tail_chunks <= len(starts)
    ):
        raise ValueError("Invalid requested layer tail")
    expected = 0 if layer_tail_chunks is None else starts[-layer_tail_chunks]
    offset = manifest.get("layer_record_start", 0)
    if type(offset) is not int or offset != expected:
        raise ValueError("Layer coverage does not match the requested replay")
    required = {f"{i}-{name}" for i in starts for name in ("embed", "final_norm", "logits")}
    required.update(f"{i}-L{j}" for i in starts if i >= offset for j in range(52))
    if set(manifest["records"]) != required:
        raise ValueError("Incomplete block record set")
    for key in manifest["records"]:
        checked_record(path, manifest, key)
    return manifest, lambda name: load_file(path / f"{starts[-1]}-{name}.safetensors")


def compare(left: Path, right: Path):
    a, first = terminal(left)
    b, second = terminal(right)
    for key in ("tokens", "inputs", "sources"):
        if a[key] != b[key]:
            raise ValueError(f"Replay {key} mismatch")
    results = {}

    def compare_tensor(key, x, y):
        if x.shape != y.shape:
            raise ValueError(f"Shape mismatch at {key}")
        x, y = x.float(), y.float()
        error = (x - y).norm() / x.norm().clamp_min(1e-12)
        if not torch.isfinite(error):
            raise ValueError(f"Nonfinite error at {key}")
        results[key] = dict(relative_l2=error.item(), max_abs=(x - y).abs().max().item())

    for i in range(52):
        name = f"L{i}"
        x, y = first(name), second(name)
        compare_tensor(name + ".out", x["out"][-3:], y["out"][-3:])
        expected = (
            {"post.conv_state", "post.gdp_state"}
            if "post.gdp_state" in x
            else {"post.key", "post.value", "post.index_key"}
        )
        for key in sorted(expected):
            compare_tensor(name + "." + key, x[key], y[key])
    logits = [f("logits")["logits"].flatten() for f in (first, second)]
    compare_tensor("logits", *logits)
    return dict(
        profiles=[a["profile"], b["profile"]],
        tokens=len(a["tokens"]),
        top1=[x.argmax().item() for x in logits],
        metrics=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2))
