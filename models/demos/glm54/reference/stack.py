# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The full GLM-5.4 on the CPU, one layer in memory at a time (the BF16 weights are 1.5 TB).

    python -m models.demos.glm54.reference.stack <GLM-5.4-BF16 folder> <output .pt file> [--tokens 160]

One prefill of book text. The file gets ``ids``, ``logits`` [S, vocab] and ``passes``: the hidden states after every layer
pass (after the damp gate where one follows), which locate an error of the device model.
"""

from __future__ import annotations

import argparse
import bz2
from collections.abc import Collection
from pathlib import Path

import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import damp_gate_reference
from models.demos.glm54.reference.checkpoint_layout import PREFIX
from models.demos.glm54.reference.layer import ReferenceLayer
from models.demos.glm54.reference.weights import Checkpoint

BOOK = Path(__file__).parents[3] / "ttt_compat/tests/tale-of-two-cities.txt.bz2"


def book_ids(model: Path, count: int) -> torch.Tensor:
    """``count`` tokens from the middle of the book"""
    from tokenizers import Tokenizer

    text = bz2.decompress(BOOK.read_bytes()).decode("utf-8")[20_000 : 20_000 + 12 * count]
    ids = Tokenizer.from_file(str(Path(model) / "tokenizer.json")).encode(text).ids[:count]
    assert len(ids) == count
    return torch.tensor(ids)


@torch.no_grad()
def run(checkpoint: Checkpoint, ids: torch.Tensor, layers: Collection[int] | None = None) -> dict[str, torch.Tensor]:
    """One prefill of ``ids`` (at most ``index_topk``), all 106 passes or those of ``layers``."""
    cfg, count = checkpoint.cfg, ids.numel()
    if count > cfg.index_topk:
        raise ValueError(f"one prefill chunk of at most {cfg.index_topk} tokens")
    read = lambda name: checkpoint.read([name])[name]
    x = cycle_input = read(PREFIX + "embed_tokens.weight")[ids][None]
    eps = torch.finfo(torch.float32).eps
    cycle0, outputs = {}, []
    cycle, passes = None, cfg.layer_passes(layers)
    for p in passes:
        if p.cycle is not None and p.cycle != cycle:
            cycle, cycle_input = p.cycle, x
        layer = ReferenceLayer(cfg, p.layer, checkpoint.layer(p.layer), count)
        if p.cycle:
            layer.kvpe, layer.topk = cycle0[p.layer]
        x = layer.forward(x, 0, p.cycle or 0)
        if p.cycle == 0:
            cycle0[p.layer] = layer.kvpe, layer.topk
        if p.gate_after is not None:
            weight, bias = checkpoint.gate(p.gate_after)
            gated, _ = damp_gate_reference(
                cycle_input, x, norm_weight=torch.ones(cfg.hidden_size), proj_weight=weight, proj_bias=bias, eps=eps
            )
            x = gated.to(x.dtype)
        outputs.append(x[0])
        logger.info(f"GLM54_REFERENCE pass {p.index} of {len(passes)}: layer {p.layer}, cycle {p.cycle}")
    x = rms_norm(x, read(PREFIX + "norm.weight"), cfg.rms_norm_eps)[0].float()
    return {"ids": ids, "logits": x @ read("lm_head.weight").float().t(), "passes": torch.stack(outputs)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=160)
    args = parser.parse_args()
    golden = run(Checkpoint(args.model), book_ids(args.model, args.tokens))
    right = (golden["logits"][:-1].argmax(-1) == golden["ids"][1:]).float().mean()
    logger.info(f"GLM54_REFERENCE the most probable token is the next one of the book for {right:.1%} of the positions")
    torch.save(golden, args.output)


if __name__ == "__main__":
    main()
