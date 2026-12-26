# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prepare and score single-position tau fixtures for the frozen adapter replay."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .tau_prefill import cases, summarize


def load(path):
    return torch.load(path, mmap=True, weights_only=True, map_location="cpu")


def fixtures(path, directory, sides):
    probes = {side: load(directory / f"tau-{side}.pt") for side in sides}
    for _, form, ids, sample in cases(path, None, False):
        if sample["side"] not in probes:
            continue
        cpu = probes[sample["side"]]
        if cpu["eos"] != sample["eos"]:
            raise ValueError("EOS IDs do not match the CPU checkpoint")
        tokens = torch.tensor(ids, dtype=torch.int64)
        digest = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
        if not any(label["index"] == sample["index"] and label["form"] == form for label in cpu["labels"][digest]):
            raise ValueError("The CPU reference belongs to a different prompt")
        z = cpu["logits"][digest]
        if z.shape != (1, 131072) or z.dtype != torch.float32 or not torch.isfinite(z).all():
            raise ValueError("Expected one complete FP32 next-token distribution")
        name = f"tau-{sample['index']:04d}-{form}"
        yield name, tokens, z, cpu["eos"]


def prepare(args):
    folder = args.directory / "tau-input"
    folder.mkdir(exist_ok=True, mode=0o700)
    for name, tokens, z, _ in fixtures(args.cases, args.directory, args.side):
        # Only the final prompt logit. The diagnostic has no reference answer.
        torch.save(
            dict(
                tokens=tokens,
                logits=z.clone(),
                positions=torch.tensor([tokens.numel() - 1]),
                score_mask=torch.ones(1, dtype=torch.bool),
            ),
            folder / f"{name}.pt",
        )
        print(name, len(tokens), flush=True)


def score(args):
    for name, tokens, ref, eos in fixtures(args.cases, args.directory, args.side):
        record = dict(name=name, prompt_tokens=tokens.numel(), fp32=summarize(ref, tokens, False, eos))
        p = ref.double().log_softmax(-1)
        heads = []
        for mode in ("mixed", "0"):
            stem = args.directory / f"tau-head-{mode}"
            cold = load(stem / f"{name}-cold.pt")
            restored = load(stem / f"{name}-cached.pt")
            if cold.shape != ref.shape or not torch.isfinite(cold).all():
                raise ValueError("Missing or malformed TT logits")
            torch.testing.assert_close(cold, restored, rtol=0, atol=0)
            q = cold.double().log_softmax(-1)
            kl = (p.exp() * (p - q)).sum()
            best, stop = int(ref.argmax()), int(eos[-1])
            details = summarize(cold, tokens, False, eos)
            details.update(
                kl=float(kl),
                fp32_top_logit=float(cold[0, best]),
                stop_logit=float(cold[0, stop]),
                fp32_top_minus_stop=float(cold[0, best] - cold[0, stop]),
            )
            record["mixed" if mode == "mixed" else "bf16"] = details
            heads.append(cold.reshape(4, 32768))
        # The mixed head intentionally uses original BF16 weights for
        # control tokens in the first 2048 entries of every TP rank.
        torch.testing.assert_close(heads[0][:, :2048], heads[1][:, :2048], rtol=0, atol=0)
        print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score"))
    p.add_argument("cases", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--side", nargs="+", choices=("agent", "user"), default=["agent", "user"])
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.action == "prepare":
        prepare(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
