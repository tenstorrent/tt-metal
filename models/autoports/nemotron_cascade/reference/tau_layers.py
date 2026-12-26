# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnose shifts along two native tau prompts without logging private text."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.nemotron_h import modeling_nemotron_h as hf

from .controls import observe
from .goldens import Checkpoint
from .streaming import streamed_block


def bf(x):
    return x.bfloat16().float()


def rounded_scan(
    hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, return_final_states, z
):
    """Round at SSD operand boundaries only, retaining FP32 arithmetic on CPU."""
    assert initial_states is None and z is None and return_final_states and dt_softplus
    _, length, heads, width = hidden_states.shape
    dt = F.softplus(dt + dt_bias).clamp(*dt_limit)
    state = hidden_states.new_zeros(heads, width, B.shape[-1])
    parts = []
    for start in range(0, length, 32):
        sl = slice(start, start + 32)
        x = bf(hidden_states[0, sl].transpose(0, 1))
        a = (dt[0, sl] * A).T
        prefix = a.cumsum(-1)
        b, c = (bf(v[0, sl].transpose(0, 1)).repeat_interleave(heads // v.shape[2], dim=0) for v in (B, C))
        dx = bf(dt[0, sl].T[..., None] * x)
        weights = bf(torch.bmm(c, b.transpose(1, 2)) * hf.segment_sum(a).exp())
        y = torch.bmm(weights, dx) + torch.bmm(c, bf(state).transpose(1, 2)) * prefix.exp()[..., None]
        parts.append((y + x * D[:, None, None]).transpose(0, 1))
        scaled = bf(b * (prefix[:, -1:] - prefix).exp()[..., None])
        state = state * prefix[:, -1, None, None].exp() + torch.bmm(dx.transpose(1, 2), scaled)
    return torch.cat(parts)[None], state[None]


def ssd_round(layer, x):
    """Control for BF16 SSD intermediates and group RMS operands."""
    if layer.block_type != "linear_attention":
        return streamed_block(layer, x)

    def gated(module, args, output):
        y, gate = args
        v = bf(y * F.silu(gate)).reshape(len(x), 8, 512)
        norm = v * (v.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        return bf(norm.reshape_as(output) * module.weight)

    with patch.object(hf, "mamba2_chunk_scan", rounded_scan), layer.mixer.norm.register_forward_hook(gated):
        return layer(x[None], past_key_values=DynamicCache(config=layer.config))[0]


def force_routes(layer, x, ids):
    """Use device choices but recompute routing weights on this CPU input."""
    if ids is None:
        return streamed_block(layer, x)

    def replace(module, args, results):
        raw, _, _ = results
        weights = raw.sigmoid().gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * module.routed_scaling_factor
        return raw, weights, ids

    with layer.mixer.gate.register_forward_hook(replace):
        return streamed_block(layer, x)


def error(actual, ref):
    e = (actual - ref).norm(dim=-1)
    r = ref.norm(dim=-1).clamp_min(1e-20)
    return dict(
        rel=float(e.norm() / r.norm()),
        tail=float(e[-1] / r[-1]),
        peak=float((e / r).max()),
        where=int((e / r).argmax()),
    )


def routing(layer, x, ids, rounded=False):
    gate = layer.mixer.gate
    assert gate.num_group == gate.topk_group == 1 and gate.top_k == 6
    u = layer.norm(x)
    score = F.linear(bf(u) if rounded else u, gate.weight).sigmoid() + gate.e_score_correction_bias
    top = score.topk(7)
    margin = top.values[:, 5] - top.values[:, 6]
    changed = (top.indices[:, :6].sort(1).values != ids).any(1)
    return dict(
        changes=int(changed.sum()),
        last=bool(changed[-1]),
        margin_last=float(margin[-1]),
        largest_missed=float(margin[changed].max()) if changed.any() else 0.0,
        desired=top.indices[-1, :6].sort().values.tolist() if changed[-1] else None,
    )


def projections(layer, x, row):
    # Compare the mixer itself on the actual rounded projection, then
    # isolate the down projection on the actual mixer result.
    mixer = layer.mixer
    actual = row["projected"].float()
    combined = row["mixed"].float().flatten(1)
    if layer.block_type == "linear_attention":
        z, u, b, c, dt = actual.split((1024, 1024, 256, 256, 32), 2)
        packed = torch.cat([v.flatten(1) for v in (z, u, b, c, dt[:, :, :16])], 1)
        pairs = [(mixer.in_proj, packed)]
        down = mixer.out_proj
    else:
        q, k, v = actual.split((1024, 128, 128), 2)
        for repeated in (k, v):
            torch.testing.assert_close(repeated[:, ::2], repeated[:, 1::2], rtol=0, atol=0)
        pairs = [
            (mixer.q_proj, q.flatten(1)),
            (mixer.k_proj, k[:, ::2].flatten(1)),
            (mixer.v_proj, v[:, ::2].flatten(1)),
        ]
        down = mixer.o_proj
    ideal = layer.norm(x)
    projection = error(torch.cat([v for _, v in pairs], 1), torch.cat([module(ideal) for module, _ in pairs], 1))
    projected_bf = error(
        torch.cat([v for _, v in pairs], 1), torch.cat([bf(module(bf(ideal))) for module, _ in pairs], 1)
    )
    outputs = []

    def capture(module, args):
        outputs.append(args[0][0])

    with ExitStack() as ctx:
        for module, values in pairs:
            ctx.enter_context(module.register_forward_hook(lambda m, a, out, v=values: v.reshape_as(out)))
        ctx.enter_context(down.register_forward_pre_hook(capture))
        post = streamed_block(layer, x.clone())
        extra = {}
        if layer.block_type == "linear_attention":
            ssd_round(layer, x.clone())
            extra["rounded_mixed"] = error(combined, outputs[1])
    return dict(
        proj=projection,
        projected_bf=projected_bf,
        mixed=error(combined, outputs[0]),
        post=error(row["residual"], post),
        down=error(row["residual"] - x, down(combined)),
        **extra,
    )


@torch.inference_mode()
def diagnose(weights, directory):
    def load(name):
        return torch.load(directory / name, map_location="cpu", weights_only=True, mmap=True)

    start = time.monotonic()
    model = Checkpoint(weights)
    inputs = {}
    embedding = model.weight("backbone.embeddings.weight")
    for index in (10, 5):
        name = f"tau-{index:04d}-native"
        cpu = load(f"tau-input/{name}.pt")
        n = cpu["tokens"].numel()
        x = F.embedding(cpu["tokens"], embedding)
        data = load(f"{name}-layers.pt")
        assert len(data) == 52 and all(row["residual"].shape == x.shape for row in data.values())
        states = {k: x.clone() for k in ("fp32", "norm", "projection", "ssd", "tt_routes")}
        inputs[index] = (states, x, data, cpu["logits"], load(f"tau-head-mixed/{name}-cold.pt"))
    del embedding
    for i, kind in enumerate(model.config.layers_block_type):
        layer = model.block(i)
        for index, (states, first, data, _, _) in inputs.items():
            row = data[i]
            actual = row["residual"]
            x = data[i - 1]["residual"] if i else first
            ids = row.get("route")
            local = streamed_block(layer, x.clone())
            stats = dict(local=error(actual, local), branch=error(actual - x, local - x))
            if kind == "moe":
                ids = ids.long().sort(1).values
                assert (ids[:, :-1] < ids[:, 1:]).all() and ids.min() >= 0 and ids.max() < 128
                stats.update(
                    route_fp=routing(layer, states["fp32"], ids),
                    route_local=routing(layer, x, ids),
                    route_bf=routing(layer, x, ids, True),
                    chosen=ids[-1].tolist(),
                    local_forced=error(actual, force_routes(layer, x.clone(), ids)),
                )
            else:
                assert ids is None
                stats.update(projections(layer, x, row))
            states["fp32"] = streamed_block(layer, states["fp32"])
            for key in ("norm", "projection"):
                states[key] = observe(layer, kind, key, states[key])
            states["ssd"] = ssd_round(layer, states["ssd"])
            states["tt_routes"] = force_routes(layer, states["tt_routes"], ids)
            stats["cumulative"] = error(actual, states["fp32"])
            print(
                json.dumps(dict(index=index, layer=i, kind=kind, elapsed=time.monotonic() - start, **stats)), flush=True
            )
        del layer
    for index, (states, _, data, ref, tt) in inputs.items():
        states["actual_residual"] = data[51]["residual"]
        logits = model.logits(torch.stack([x[-1] for x in states.values()]))
        p = ref[0].double().log_softmax(-1)
        reference = int(ref.argmax())
        for key, z in [*zip(states, logits, strict=True), ("device", tt[0])]:
            q = z.double().log_softmax(-1)
            metrics = dict(
                top=int(z.argmax()),
                p_eos=float(q[[2, 11]].exp().sum()),
                gap=float(z[reference] - z[11]),
                kl=float((p.exp() * (p - q)).sum()),
                target_kl=float((q.exp() * (q - tt[0].double().log_softmax(-1))).sum()),
            )
            print(json.dumps(dict(index=index, variant=key, **metrics)), flush=True)
    print(f"Elapsed {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    diagnose(args.weights, args.directory)
