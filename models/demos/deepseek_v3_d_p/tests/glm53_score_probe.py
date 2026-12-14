# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only GLM-5.3 PoC. Score a 55k golden or a matched prefill capture with the same FP32 head.

Run once without --capture to produce golden.pt, then with --capture ARM --compare golden.pt.
Add --compare baseline.pt for a direct paired comparison. Input row i predicts prompt token i+1.
The last prediction (the first continuation) is reported separately from all prompt metrics.
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

CHUNK = 5120
COUNT = 11 * CHUNK
BATCH = 512


def log(message: str) -> None:
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), message, flush=True)


def load_head(model: Path) -> tuple[torch.Tensor, torch.Tensor, float]:
    config = json.loads((model / "config.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def weight(name: str, shape: tuple[int, ...]) -> torch.Tensor:
        with safe_open(model / index[name], framework="pt") as f:
            w = f.get_tensor(name)
            if tuple(w.shape) != shape or w.dtype != torch.bfloat16:
                raise ValueError(f"Expected unquantized BF16 {name} {shape}, got {w.dtype} {w.shape}")
            return w.float()

    width = config["hidden_size"]
    return (
        weight("model.norm.weight", (width,)),
        weight("lm_head.weight", (config["vocab_size"], width)),
        config["rms_norm_eps"],
    )


def hidden(trace: Path, capture: Path | None, start: int) -> torch.Tensor:
    if capture is not None:
        return torch.load(capture / f"hidden_{start // CHUNK}.pt", map_location="cpu", weights_only=True)
    key = "decoder_output_layer_77"
    with safe_open(trace / "decoder_io" / key / "rows_00000000_00056320.safetensors", framework="pt") as f:
        return f.get_slice(key)[start : start + CHUNK].float()


def project_chunk(
    x: torch.Tensor, labels: torch.Tensor, norm: torch.Tensor, head: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a single prompt chunk. The last row has a label only when a subsequent token is in scope."""
    if x.shape != (CHUNK, norm.numel()) or x.dtype != torch.float32 or labels.shape not in ((CHUNK - 1,), (CHUNK,)):
        raise ValueError(f"Invalid chunk or labels: {x.shape}, {x.dtype}, {labels.shape}")
    top1 = torch.empty(CHUNK, dtype=torch.long)
    nll = torch.empty(len(labels))
    # Limit logits to ~300 MiB at a time.
    for offset, batch in enumerate(F.rms_norm(x, norm.shape, norm, eps).split(BATCH)):
        start = offset * BATCH
        logits = F.linear(batch, head)
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits at batch starting {start}")
        top1[start : start + len(batch)] = logits.argmax(dim=1)
        targets = labels[start : start + len(batch)]
        nll[start : start + len(targets)] = F.cross_entropy(logits[: len(targets)], targets, reduction="none")
        del logits
    return top1, nll


def summarize(nll: torch.Tensor, top1: torch.Tensor, tokens: torch.Tensor, compare: list[Path]) -> None:
    mean = nll.double().mean().item()
    accuracy = (top1[:-1] == tokens[1:]).double().mean().item()
    log(
        f"n={nll.numel()} nll={mean:.9f} ppl={math.exp(mean):.9f} accuracy={accuracy:.9f} continuation={top1[-1].item()}"
    )
    for path in compare:
        ref = torch.load(path, map_location="cpu", weights_only=True)
        if not torch.equal(tokens, ref["tokens"]) or ref["nll"].shape != nll.shape or ref["top1"].shape != top1.shape:
            raise ValueError(f"Unmatched reference {path}")
        delta = nll.double() - ref["nll"].double()
        agree = top1[:-1] == ref["top1"][:-1]
        log(
            f"vs {path} delta_nll={delta.mean().item():.9f} ppl_change_pct={100*math.expm1(delta.mean().item()):.6f} top1_agreement={agree.double().mean().item():.9f}"
        )
        for start in range(0, delta.numel(), CHUNK):
            window = slice(start, start + CHUNK)
            log(
                f"chunk {start//CHUNK} n={len(delta[window])} delta_nll={delta[window].mean().item():.9f} top1_agreement={agree[window].double().mean().item():.9f}"
            )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--compare", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.trace / "metadata.json").read_text())
    tokens = torch.tensor(metadata["token_ids"], dtype=torch.long)
    if tokens.shape != (COUNT,):
        raise ValueError(f"Expected {COUNT} prompt tokens")
    if args.capture:
        captured = torch.load(args.capture / "tokens.pt", map_location="cpu", weights_only=True)
        if not torch.equal(tokens, captured):
            raise ValueError("Captured token IDs differ from the trace")
    log(
        f"source={args.capture or args.trace} model={args.model} torch={torch.__version__} threads={torch.get_num_threads()}"
    )
    norm, head, eps = load_head(args.model)
    top1 = torch.empty(COUNT, dtype=torch.long)
    nll = torch.empty(COUNT - 1)
    for start in range(0, COUNT, CHUNK):
        x = hidden(args.trace, args.capture, start)
        labels = tokens[start + 1 : start + CHUNK + 1]
        preds, loss = project_chunk(x, labels, norm, head, eps)
        top1[start : start + CHUNK] = preds
        nll[start : start + len(labels)] = loss
        log(f"scored through position {start + CHUNK - 1}")
    if not args.capture and (
        metadata["sampling"]["mode"] != "greedy" or top1[-1].item() != metadata["completion_token_ids"][0]
    ):
        raise ValueError("Golden head disagrees with trace's first greedy completion")
    summarize(nll, top1, tokens, args.compare)
    with args.output.open("xb") as f:
        torch.save({"tokens": tokens, "nll": nll, "top1": top1}, f)


if __name__ == "__main__":
    main()
