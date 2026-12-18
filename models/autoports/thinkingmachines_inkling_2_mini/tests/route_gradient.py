# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Backpropagate the FP32 router score gap along the first pass using saved states."""

import argparse
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from ..reference.model import Reference, rms
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from .agent_drift import load


def gradient(model, args, v, state, grad):
    """Accumulate the derivative through both direct and saved block connections."""
    gold = load(args.layers / f"layer_{v:02d}.pt")
    assert gold["visit"] == gold["layer"] == v
    x = state[v].detach().requires_grad_()
    indices = list(range(0, v, model.cfg.n_layers_per_attn_res_block))
    blocks = tuple(state[i].detach().requires_grad_() for i in indices)
    save = {}
    last = v == args.visit
    w = model.ckpt.layer(v, experts=None if last else slice(None))
    if last:
        hidden, _, _ = model.prepare_layer(v, w, x, blocks, save=save)
        scores = F.linear(hidden, w["mlp.gate.weight"]).sigmoid()
        torch.testing.assert_close(scores, gold["scores"], rtol=0, atol=0)
        biased = scores[args.position] + w["mlp.gate.bias"]
        pair = biased.detach().topk(model.cfg.num_experts_per_tok + 1).indices[-2:]
        assert (
            int(pair[0]) in gold["router_ids"][args.position] and int(pair[1]) not in gold["router_ids"][args.position]
        )
        objective = biased[pair[0]] - biased[pair[1]]
        assert objective > 0
        print("score gap", v, args.position, pair.tolist(), float(objective.detach()), flush=True)
        seed = None
    else:
        objective, _ = model.layer(v, w, x, blocks, save=save)
        hidden = save["mlp_input"]
        torch.testing.assert_close(objective, gold["output"], rtol=0, atol=0)
        seed = grad[v + 1]
    torch.testing.assert_close(hidden, gold["mlp_input"], rtol=0, atol=0)
    torch.testing.assert_close(save["residual"], gold["residual"], rtol=0, atol=0)
    da, dh, dx, *db = torch.autograd.grad(objective, (save["residual"], hidden, x, *blocks), grad_outputs=seed)
    grad[v].add_(dx)
    for i, dt in zip(indices, db, strict=True):
        grad[i].add_(dt)
    result = dict(residual=da, mlp_input=dh)
    if last:
        result.update(pair=pair, gap=objective.detach())
    else:
        result.update(output=seed)
    for g in [da, dh, dx, *db]:
        assert torch.isfinite(g).all() and g[args.position + 1 :].count_nonzero() == 0
    return result


def run(args):
    model = Reference(Checkpoint(CHECKPOINT))
    assert 0 <= args.visit < model.loop.core_end
    ids = load(args.root / "ids.pt")
    assert 0 <= args.position < len(ids)
    state = [
        rms(model.ckpt.raw("embed.weight")[ids].float(), model.cfg.rms_norm_eps, model.ckpt.tensor("embed_norm.weight"))
    ]
    state.extend(load(args.layers / f"layer_{v:02d}.pt")["output"] for v in range(args.visit))
    grad = [torch.zeros_like(t) for t in state]
    start = monotonic()
    result = {}
    for v in reversed(range(args.visit + 1)):
        result[v] = gradient(model, args, v, state, grad)
        print("gradient", v, "input norm", float(grad[v].norm()), "elapsed", round(monotonic() - start, 2), flush=True)
    torch.save(dict(visit=args.visit, position=args.position, embedding=grad[0], grad=result), args.dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "layers", "dest"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--visit", type=int, required=True)
    p.add_argument("--position", type=int, required=True)
    opts = p.parse_args()
    if opts.dest.exists():
        raise FileExistsError(opts.dest)
    torch.set_num_threads(5)
    run(opts)
