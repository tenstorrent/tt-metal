# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run FP32 suffixes of measured Cascade residuals on the private tau controls."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from .goldens import Checkpoint
from .streaming import streamed_block


def last_route_only(layer, x, ids):
    """Replace just the last row expert set at this layer, recomputing its scores."""

    def replace(module, args, result):
        raw, weights, routes = result
        score = raw[-1].sigmoid()[ids]
        weights[-1] = (score / (score.sum() + 1e-20)) * module.routed_scaling_factor
        routes[-1] = ids
        return raw, weights, routes

    with layer.mixer.gate.register_forward_hook(replace):
        return streamed_block(layer, x.clone())


def qkv_only(layer, x, packed):
    """On the device input isolate rounding of QKV from all subsequent attention operations."""
    q, k, v = packed.float().split((1024, 128, 128), 2)
    with ExitStack() as ctx:
        modules = (layer.mixer.q_proj, layer.mixer.k_proj, layer.mixer.v_proj)
        for proj, values in zip(modules, (q, k[:, ::2], v[:, ::2]), strict=True):
            ctx.enter_context(proj.register_forward_hook(lambda m, a, out, v=values: v.reshape_as(out)))
        return streamed_block(layer, x.clone())


def compare(index, states, logits, ref, tt):
    p = ref.double().log_softmax(-1)
    t = tt.double().log_softmax(-1)
    desired = int(ref.argmax())
    rival = int(tt.argmax())
    for key, z in zip(states, logits, strict=True):
        q = z.double().log_softmax(-1)
        metrics = dict(
            top=int(z.argmax()),
            p_eos=float(q[[2, 11]].exp().sum()),
            gap=float(z[desired] - z[rival]),
            kl=float((p.exp() * (p - q)).sum()),
            target_kl=float((q.exp() * (q - t)).sum()),
        )
        print(json.dumps(dict(index=index, variant=key, **metrics)), flush=True)


@torch.inference_mode()
def run(args):
    def load(name):
        return torch.load(args.directory / name, map_location="cpu", weights_only=True, mmap=True)

    start = time.monotonic()
    model = Checkpoint(args.weights)
    inputs = {}
    embed = model.weight("backbone.embeddings.weight")
    for index in args.index:
        name = f"tau-{index:04d}-native"
        cpu = load(f"tau-input/{name}.pt")
        x = torch.nn.functional.embedding(cpu["tokens"], embed)
        data = load(f"{name}-layers.pt")
        tt = load(f"tau-head-mixed/{name}-cold.pt")[0]
        inputs[index] = (dict(fp32=x), data, cpu["logits"][0], tt)
    del embed
    layers = model.config.layers_block_type
    for i, kind in enumerate(layers):
        layer = model.block(i)
        for ix, (states, data, _, _) in inputs.items():
            actual = data[i]
            extra = {}
            if kind == "moe":
                ids = actual["route"][-1].long()
                expected = layer.mixer.gate(layer.norm(states["fp32"])[None])[2][-1]
                if not torch.equal(ids.sort().values, expected.sort().values):
                    # At this single layer force the TT set on the FP32 branch,
                    # or force the FP32 set on the device input and run FP32.
                    extra[f"route_{i}"] = last_route_only(layer, states["fp32"], ids)
                    extra[f"repair_{i}"] = last_route_only(layer, data[i - 1]["residual"], expected)
                    print(f"changed {ix} {i}", flush=True)
            if kind == "full_attention":
                extra[f"qkv_{i}"] = qkv_only(layer, data[i - 1]["residual"], actual["projected"])
            for key in states:
                states[key] = streamed_block(layer, states[key])
            states.update(extra)
            if (
                args.all_cuts
                or i in args.cut
                or kind == "full_attention"
                or (i + 1 < len(layers) and layers[i + 1] == "full_attention")
            ):
                states[f"cut_{i}"] = actual["residual"].clone()
        print(i, kind, f"elapsed={time.monotonic()-start:.2f}s", flush=True)
        del layer
    for ix, (states, _, ref, tt) in inputs.items():
        logits = model.logits(torch.stack([x[-1] for x in states.values()]))
        compare(ix, states, logits, ref, tt)
    print(f"Elapsed {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--index", type=int, nargs="+", default=[10, 5])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--all-cuts", action="store_true")
    parser.add_argument(
        "--cut", type=int, nargs="+", default=[10, 15, 22, 28, 30, 35, 36, 37, 39, 40, 43, 45, 46, 48, 50, 51]
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)
