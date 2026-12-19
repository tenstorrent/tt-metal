# SPDX-License-Identifier: Apache-2.0
"""Score greedy stagger continuations, including repeated spans, against FP32 on their exact histories."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from fp32 import LOCAL, Carry, Checkpoint, block, generate, read, snapshot_path


def repeated(tokens, width=32):
    # Include the next-token decision only if the preceding history ends in
    # a previously observed n-gram. Its next token is never used for selection.
    seen = set()
    flags = []
    for i in range(len(tokens)):
        suffix = tuple(tokens[max(0, i - width) : i])
        flags.append(i >= width and suffix in seen)
        seen.add(suffix)
    return torch.tensor(flags)


@torch.inference_mode()
def greedy(checkpoint, prompt, count):
    """Continue from the request itself. Do not use a served ID as the next input."""
    from corpus import tekken

    enc = tekken(snapshot_path())
    cache = {
        i: Carry(len(prompt) + count)
        for i, kind in enumerate(checkpoint.config["hybrid_layer_pattern"])
        if kind in "M*"
    }
    x = checkpoint.raw("tok_embeddings.weight")
    head = checkpoint("output.weight")
    tokens = []
    ids = prompt
    for _ in range(count):
        t = time.monotonic()
        h = x[ids].float()[:, None].repeat(1, 3, 1)
        for i, state in cache.items():
            h = block(checkpoint, i, h, state)["output"]
        h = read(h[-1:], checkpoint("wide_residual_readout.read_logit"), checkpoint("norm.weight"))
        scores = F.linear(h, head)[0]
        if not scores.isfinite().all():
            raise FloatingPointError(len(tokens))
        ids = [int(scores.argmax())]
        tokens.extend(ids)
        print(
            json.dumps(
                dict(
                    index=len(tokens) - 1,
                    token=ids[0],
                    probability=float(scores.softmax(0)[ids[0]]),
                    text=enc.decode(tokens),
                    seconds=time.monotonic() - t,
                )
            ),
            flush=True,
        )
        if ids[0] == enc._special_tokens["</s>"]:
            break
    return tokens


@torch.inference_mode()
def diagnose(checkpoint, prompt, tokens):
    ids = torch.tensor(prompt + tokens[:-1])
    x = checkpoint.raw("tok_embeddings.weight")[ids].float()[:, None].repeat(1, 3, 1)
    for i, kind in enumerate(checkpoint.config["hybrid_layer_pattern"]):
        if kind in "M*":
            x = block(checkpoint, i, x)["output"]
            if not x.isfinite().all():
                raise FloatingPointError(i)
    h = read(x[len(prompt) - 1 :], checkpoint("wide_residual_readout.read_logit"), checkpoint("norm.weight"))
    weight = checkpoint("output.weight")
    scores = []
    for chunk, targets in zip(h.split(128), torch.tensor(tokens).split(128), strict=True):
        logits = F.linear(chunk, weight)
        if not logits.isfinite().all():
            raise FloatingPointError("nonfinite logits")
        best, picked = logits.max(dim=-1)
        gap = best - logits.gather(1, targets[:, None]).flatten()
        scores.append(torch.stack([(picked == targets).float(), gap, picked.float()]))
    same, gaps, choices = torch.cat(scores, dim=1)
    repeat = repeated(tokens)
    stop = tokens.index(2) + 1 if 2 in tokens else len(tokens)
    response = torch.arange(len(tokens)) < stop
    rows = {}
    for key, mask in (
        ("response", response),
        ("repeated", response & repeat),
        ("after_stop", ~response),
        ("repeated_after_stop", ~response & repeat),
    ):
        if mask.any():
            rows[key] = dict(
                n=int(mask.sum()),
                top1=int(same[mask].sum()),
                mean_gap=gaps[mask].mean().item(),
                max_gap=gaps[mask].max().item(),
                first_differences=[
                    dict(index=j, served=tokens[j], fp32=int(choices[j]), gap=gaps[j].item())
                    for j in torch.where(mask & (same == 0))[0][:12].tolist()
                ],
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--limit", type=int, help="Score only this many continuation tokens")
    parser.add_argument("--greedy", type=int, help="Generate this many CPU greedy tokens, stopping at EOS")
    parser.add_argument("--golden", type=Path, help="New FP32 reference folder for one row, including all residuals")
    args = parser.parse_args()
    if args.golden and (args.greedy or len(args.rows) != 1):
        parser.error("Generate a golden for one teacher row")
    if args.greedy is not None and (args.greedy <= 0 or args.limit is not None):
        parser.error("Use a positive --greedy without --limit")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    torch.set_num_interop_threads(1)
    model = Checkpoint(snapshot_path())
    data = json.loads((args.job / "long.json").read_text())
    source = torch.load(LOCAL / "long_32768" / "tokens.pt", weights_only=True, map_location="cpu")["input_ids"].tolist()
    for i in args.rows:
        row = data["rows"][f"batch_{i}"]
        start = i * 31 % len(source)
        prompt = (source[start:] + source[:start])[: row["prompt_length"]]
        assert hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest() == row["prompt_sha256"]
        t = time.monotonic()
        if args.greedy:
            print("greedy", i, len(prompt), flush=True)
            greedy(model, prompt, args.greedy)
            continue
        if args.golden:
            ids = torch.tensor(prompt + row["tokens"][: args.limit][:-1])
            generate(
                model,
                dict(input_ids=ids, score_mask=torch.ones(len(ids), dtype=torch.bool)),
                args.golden,
                len(prompt) - 1,
                layers=True,
            )
            continue
        print("scoring", i, len(prompt), len(row["tokens"]), flush=True)
        result = diagnose(model, prompt, row["tokens"][: args.limit])
        print(json.dumps(dict(row=i, seconds=time.monotonic() - t, **result)), flush=True)
