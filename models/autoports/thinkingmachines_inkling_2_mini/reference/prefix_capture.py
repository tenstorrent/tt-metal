# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Keep full-prefix FP32 states and selection margins for comparison with the continuation."""

import argparse
import json
import resource
from pathlib import Path
from time import monotonic

import torch

from ..serving.launch import CHECKPOINT
from .model import Reference
from .weights import Checkpoint


def read(p):
    return torch.load(p, weights_only=True, map_location="cpu", mmap=True)


def record(args):
    info = json.loads((args.corpus / "manifest.json").read_text())
    assert Path(CHECKPOINT).name == info["snapshot"]
    torch.set_num_threads(info["threads"])
    ckpt = Checkpoint(CHECKPOINT)
    model = Reference(ckpt)
    ids, pos = [read(args.corpus / f"{k}.pt") for k in ("ids", "positions")]
    start = int(pos[0]) + 1
    assert torch.equal(pos, torch.arange(start - 1, len(ids)))
    args.output.mkdir(exist_ok=False)
    begin = monotonic()

    def save(v, layer, passno, g):
        suffix = read(args.suffix / f"layer_{v:02d}.pt")
        assert (suffix["visit"], suffix["layer"], suffix["pass_index"], suffix["start"]) == (v, layer, passno, start)
        fields = {k: g[k] for k in ("residual", "output", "mlp_input", "router_ids", "scores")}
        for key, tensor in fields.items():
            torch.testing.assert_close(tensor[start:], suffix[key], rtol=0, atol=0)
        for key in ("k", "v"):
            torch.testing.assert_close(
                g[key][suffix["history_start"] : start], suffix["history_" + key], rtol=0, atol=0
            )
        bias = ckpt.tensor(f"layers.{layer}.mlp.gate.bias")
        scores = fields["scores"] + bias
        high = scores.topk(model.cfg.num_experts_per_tok + 1)
        torch.testing.assert_close(
            scores.topk(model.cfg.num_experts_per_tok, sorted=False).indices.sort().values,
            fields["router_ids"].sort().values,
            rtol=0,
            atol=0,
        )
        margin = high.values[:, -2] - high.values[:, -1]
        torch.save(
            dict(fields, margin=margin, visit=v, layer=layer, pass_index=passno), args.output / f"layer_{v:02d}.pt"
        )
        print(
            "visit",
            v,
            "close",
            (margin < 2e-6).sum().item(),
            "min",
            float(margin.min()),
            "elapsed",
            round(monotonic() - begin, 2),
            "peak",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            flush=True,
        )

    hidden, logits = model.forward(ids, pos, save_layer=save)
    torch.testing.assert_close(hidden, read(args.corpus / "hidden.pt"), atol=0, rtol=0)
    torch.testing.assert_close(logits, read(args.corpus / "logits.pt"), atol=0, rtol=0)
    print("reference reproduced", monotonic() - begin, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "suffix", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    record(parser.parse_args())
