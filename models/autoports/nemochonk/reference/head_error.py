# SPDX-License-Identifier: Apache-2.0
"""Estimate the vocabulary projection contribution to teacher-forced error on CPU.

Fit fixed hidden inputs on evenly spaced columns and estimate the change
to logits from restoring the projection weights. Use only for diagnosis.
The approximation omits device accumulation effects and kernel scheduling.
"""

import argparse
from pathlib import Path

import torch
from bfp import rounded
from fp32 import Checkpoint, snapshot_path
from score import score


def load(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def recover(w, logits, name):
    # One column in 32. Estimate the 3072 inputs per token from 8192 logits.
    sampled = w[::32].double()
    gram = torch.linalg.cholesky(sampled.T @ sampled)
    fitted = torch.cholesky_solve(sampled.T @ logits[:, ::32].double().T, gram).T.float()
    hold = logits[:, 16::32].float()
    diff = fitted @ w[16::32].T - hold
    rms = (diff.square().mean().sqrt()).item()
    relative = (diff.norm() / hold.norm()).item()
    assert torch.isfinite(diff).all()
    print(name, "held-out RMS", rms, "relative", relative, "max abs", diff.abs().max().item())
    return fitted


@torch.inference_mode()
def main(folder, job, *, session=False):
    weights = Checkpoint(snapshot_path())("output.weight")
    assert weights.shape == (262144, 3072)
    ref = load(folder / "logits.pt")
    mask = load(folder / "tokens.pt")["score_mask"]
    start = int(ref["positions"][0])
    filename = f"session_{folder.name}.pt" if session else f"teacher_{folder.name}_{start}.pt"
    actual = load(job / filename)
    if session:
        tokens = load(folder / "tokens.pt")["input_ids"]
        ids = actual["input_ids"]
        assert torch.equal(ids, tokens[: len(ids)])
        assert len(ids) == 1 + int(actual["positions"][-1])
        assert torch.equal(actual["positions"], ref["positions"])

    assert torch.equal(ref["positions"], actual["positions"])
    inputs = recover(weights, ref["logits"], "fp32")
    approx = torch.cat([rounded(w) for w in weights.split(8192)])
    observed = recover(approx, actual["logits"], "device")
    delta = weights.sub_(approx)
    del approx

    def report(label, logits):
        candidate = dict(positions=ref["positions"], logits=logits)
        print(label, score(ref, candidate, mask)["all"])

    report("measured", actual["logits"])
    projected = inputs @ delta.T
    report("head alone at fp32 inputs", ref["logits"] - projected)
    report("BF16 estimate at fp32 inputs", actual["logits"] + projected)
    projected = observed @ delta.T
    report("BF16 estimate at fitted inputs", actual["logits"] + projected)
    projected.view(len(projected), 32, 8192)[:, :, 1280:] = 0
    report("mixed estimate at fitted inputs", actual["logits"] + projected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--session", action="store_true", help="Analyze a complete fixed session replay")
    args = parser.parse_args()
    main(args.folder, args.job, session=args.session)
