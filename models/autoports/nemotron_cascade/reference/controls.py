# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate precision losses on the fixed, short agent trajectory. CPU only."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

if __package__:
    from .compare import compare
    from .goldens import Checkpoint
    from .trajectory import streamed_block, trajectory
else:
    from compare import compare
    from goldens import Checkpoint
    from trajectory import streamed_block, trajectory


def round_output(module, args, output):
    return output.bfloat16().float()


def observe(layer, kind, name, x):
    if name == "stock":
        return layer(x[None], is_causal=True)[0]
    hooks = []
    family = (
        name == "router_fp32"
        or (name == "moe_fp32" and kind != "moe")
        or (name == "ssm_only" and kind == "linear_attention")
        or (name == "attn_only" and kind == "full_attention")
    )
    if name == "router_fp32" and kind == "moe":
        unrounded = layer.norm(x[None])
        hooks.append(layer.mixer.gate.register_forward_pre_hook(lambda module, args: (unrounded,)))
    if family or name in ("norm", "both", "both_res"):
        hooks.append(layer.norm.register_forward_hook(round_output))
    if family or name in ("projection", "both", "both_res"):
        if kind == "linear_attention":
            hooks.append(layer.mixer.in_proj.register_forward_hook(round_output))
        elif kind == "full_attention":
            for proj in (layer.mixer.q_proj, layer.mixer.k_proj, layer.mixer.v_proj):
                hooks.append(proj.register_forward_hook(round_output))
    try:
        streamed_block(layer, x)
    finally:
        for handle in hooks:
            handle.remove()
    return x.bfloat16().float() if name in ("residual", "both_res") else x


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("golden", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--families", action="store_true", help="Isolate router and mixer families")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = Checkpoint(args.weights)
    golden = torch.load(args.golden, weights_only=True)
    ids, mask = trajectory(AutoTokenizer.from_pretrained(args.weights, local_files_only=True), 1024)
    if not torch.equal(ids, golden["tokens"]) or not torch.equal(mask[golden["positions"]], golden["score_mask"]):
        raise ValueError("Expected the fixed agent trajectory with 512 prompt and 512 decode tokens")
    x = torch.nn.functional.embedding(ids, model.weight("backbone.embeddings.weight"))
    branches = ("stock", "streamed", "residual", "norm", "projection", "both", "both_res")
    if args.families:
        branches = ("router_fp32", "moe_fp32", "ssm_only", "attn_only")
    states = {key: x.clone() for key in branches}
    for i, kind in enumerate(model.config.layers_block_type):
        layer = model.block(i)
        for key in branches:
            states[key] = observe(layer, kind, key, states[key])
        del layer
        if args.families:
            print(i, kind, flush=True)
            continue
        delta = (states["stock"] - states["streamed"]).norm() / states["stock"].norm()
        print(f"{i} {kind} stock/streamed rel={delta.item():.8g}", flush=True)
    for key in branches:
        logits = model.logits(states[key][golden["positions"]])
        print(key, json.dumps(compare(logits, golden, aggregate=True)), flush=True)


if __name__ == "__main__":
    main()
