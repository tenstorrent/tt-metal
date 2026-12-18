# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-FileCopyrightText: © 2026 The HuggingFace Team
# SPDX-License-Identifier: Apache-2.0
"""CPU-only attribution of activation rounding. The official FP32 reference is never modified."""

import argparse
import json
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import FunctionType

import torch
import torch.nn.functional as F

from ...reference import model
from ...reference.metrics import compare
from ...reference.weights import Checkpoint


def rounded(x):
    return x.bfloat16().float()


def two_terms(x):
    hi = rounded(x)
    return hi + rounded(x - hi)


def quantized(x, fraction, emin):
    """RNE on normal values with an explicit lower bound for hardware flushes."""
    bits = x.contiguous().view(torch.int32)
    shift = 23 - fraction
    nearest = (bits + ((1 << (shift - 1)) - 1) + ((bits >> shift) & 1)) & (-1 << shift)
    return nearest.view(torch.float32).masked_fill(x.abs() < 2.0**emin, 0)


def cache_conv(x, weight, precise=False):
    # Compute the current projection in FP32 with BF16 lagged history.
    taps = weight[:, 0].flip(-1)
    taps[:, 0] = taps[:, 0] + 1 if precise else rounded(taps[:, 0] + 1)
    past = quantized(x, 9, -30) if precise else rounded(x)
    hist = F.pad(past, (0, 0, 3, 0)).unfold(0, 4, 1).flip(-1)
    hist[..., 0] = x
    return (hist * taps).sum(-1) * (5**-0.5)


def cache_dynamic(x, source, static, projection_weight, precise=False):
    taps = static.T.contiguous()
    taps[:, 0] = taps[:, 0] + 1 if precise else rounded(taps[:, 0] + 1)
    dynamic = F.linear(source, projection_weight).view(len(x), -1, 4)
    combined = taps.view(dynamic.shape[1], -1, 4) + dynamic.unsqueeze(-2)
    past = quantized(x, 9, -30) if precise else rounded(x)
    hist = F.pad(past, (0, 0, 3, 0)).unfold(0, 4, 1).flip(-1)
    hist[..., 0] = x
    return ((hist.reshape_as(combined) * combined).sum(-1) / 3).reshape_as(x)


def experts(ref, index, inputs, w, modes, data):
    # The scaled expert cache reconstructs FP32 weights exactly. For each
    # activation cast use the down matrix's outer factor before rounding,
    # then cancel it because this CPU matrix already contains that factor.
    x = torch.cat(inputs)
    if not any({"S", "XA"} & m for m in modes):
        return model.moe(x, w, ref.cfg, data)
    cfg = ref.cfg
    key = f"layers.{index}.mlp.experts.w2_weight"
    factor = torch.ones(cfg.n_routed_experts)
    if key + "_amax" in ref.ckpt.files:
        factor = ref.ckpt.raw(key + "_amax").float() / ref.ckpt.raw(key + "_outer_scale_denominator").float()
    assert factor.numel() == cfg.n_routed_experts and (factor > 0).all()
    factor = factor.flatten()
    mode = torch.tensor([2 if "XA" in m else 1 if "S" in m else 0 for m in modes]).repeat_interleave(len(inputs[0]))
    scores = F.linear(x, w["mlp.gate.weight"]).sigmoid()
    ids = torch.topk(scores + w["mlp.gate.bias"], cfg.num_experts_per_tok, sorted=False).indices
    routes = scores.gather(1, ids)
    routes = routes / (routes.sum(1, keepdim=True) + 1e-20) * cfg.route_scale
    data["router_ids"] = ids
    output = torch.zeros_like(x)
    for e in range(cfg.n_routed_experts):
        slot, token = torch.where(ids.T == e)
        if token.numel() == 0:
            continue
        row = mode[token, None]
        pair = F.linear(x[token], w["mlp.experts.w13_weight"][e])
        gate, up = pair[:, ::2].contiguous(), pair[:, 1::2].contiguous()
        activation = model.softcap(gate, cfg.mlp_gate_softcap) * gate.sigmoid() * model.softcap(up, cfg.mlp_up_softcap)
        route = routes[token, slot, None]
        scaled = activation * route * factor[e]
        cast = torch.where(row == 1, rounded(scaled), two_terms(scaled))
        inputs2 = torch.where(row == 0, activation, cast / factor[e])
        y = F.linear(inputs2, w["mlp.experts.w2_weight"][e])
        output.index_add_(0, token, torch.where(row == 0, y * route, y))
    return output


def control(x, message, weights, name, eps, modes):
    if not {"ctrl", "ctrl2"} & modes:
        return model.controller(x, message, weights, name, eps)
    prefix = f"controllers.{name}."
    pair = torch.cat((model.rms(x, eps), model.rms(message, eps)), dim=-1)
    cast = two_terms if "ctrl2" in modes else rounded
    down = cast(F.linear(cast(pair), weights[prefix + "down_weight"]))
    forget = F.linear(down, weights[prefix + "forget_weight"]).tanh()
    gain = F.linear(down, weights[prefix + "gain_weight"]).tanh()
    return (1 - forget) * x + gain * message


def page_probability(q, k, v, rel, proj, sink, window, half=False):
    # The short fixture has at most eight pages, each with its own max.
    # Only the numerator is rounded. Denominators and stripe weighting remain FP32.
    length, heads, d = q.shape
    assert length <= 1024 and (window is None or window >= length)
    groups = heads // k.shape[1]
    distances = torch.arange(length)[:, None] - torch.arange(length)
    expanded = distances.clamp_min(0).expand(heads, -1, -1)
    bias = (rel @ proj).transpose(0, 1).gather(-1, expanded)
    logits = q.transpose(0, 1) @ k.transpose(0, 1).repeat_interleave(groups, 0).transpose(-1, -2)
    logits.mul_(d**-0.5).add_(bias)
    logits.masked_fill_(distances < 0, -torch.inf)
    top = torch.maximum(sink.T, logits.amax(-1))
    mass = (logits - top[:, :, None]).exp().sum(-1) + (sink.T - top).exp()
    weighted = torch.zeros_like(q.transpose(0, 1))
    for first in range(0, length, 128):
        block = logits[:, :, first : first + 128]
        maximum = block.amax(-1)
        safe = maximum.masked_fill(maximum == -torch.inf, 0)
        p = (block - safe[:, :, None]).exp()
        p = quantized(p, 10, -28) if half else rounded(p)
        values = v[first : first + 128].transpose(0, 1).repeat_interleave(groups, dim=0)
        weighted += (p @ values) * (maximum - top).exp()[:, :, None]
    return (weighted / mass[:, :, None]).transpose(0, 1)


def attention(q, k, v, rel, proj, sink, window, *, modes):
    if "kv" in modes or "kcache" in modes:
        k = rounded(k)
    if "kv" in modes or "vcache" in modes:
        v = rounded(v)
    if "k2" in modes:
        k = two_terms(k)
    if "v2" in modes:
        v = two_terms(v)
    if "qrel" in modes:
        q, rel = rounded(q), rounded(rel)
    if "rel" in modes:
        rel = rounded(rel)
    if "rel2" in modes:
        rel = two_terms(rel)
    if "halfq" in modes:
        q = quantized(q, 10, -23)
    if "halfk" in modes:
        k = quantized(k, 9, -23)
    if "halfv" in modes:
        v = quantized(v, 9, -23)
    fun = page_probability if "prob" in modes else model.attention
    if "halfp" in modes:
        fun = partial(page_probability, half=True)
    return fun(q, k, v, rel, proj, sink, window)


def projection(modes):
    # Bind a private copy of self_attention's globals, leaving model.* intact.
    fn = model.self_attention
    env = dict(fn.__globals__, attention=partial(attention, modes=modes))
    if "raw" in modes:
        env.update(short_conv=cache_conv, dynamic_conv=cache_dynamic)
    if "hist" in modes:
        env.update(short_conv=partial(cache_conv, precise=True), dynamic_conv=partial(cache_dynamic, precise=True))
    return FunctionType(fn.__code__, env, argdefs=fn.__defaults__)


@dataclass
class State:
    x: torch.Tensor
    blocks: tuple = ()
    previous: tuple = ()
    pre_loop: tuple = ()


def prepare(ref, state, w, index, p, modes, project):
    cfg = ref.cfg
    eps = cfg.rms_norm_eps
    if index == ref.loop.core_start:
        if p == 0:
            state.pre_loop = state.x, state.blocks
        else:
            state.previous = (*state.blocks[len(state.pre_loop[1]) + 1 :], state.x)
            state.x, state.blocks = state.pre_loop
    x = state.x
    messages = None
    if p:
        messages = model.read_blocks(state.previous, ref.message_queries[index - ref.loop.core_start])
    local = index in cfg.local_layer_ids
    if index:
        queries = ref.ckpt.tensor(f"attn_res.attn_queries.{index-1}")
        inputs = model.read_blocks((*state.blocks, x), queries).unbind(1)
    else:
        inputs = (x,)
    if local:
        inputs = inputs * 3
    if p:
        inputs = tuple(
            control(y, messages[:, i], w, kind, eps, modes)
            for i, (y, kind) in enumerate(zip(inputs, ("attn", "k", "v")))
        )
    normalized = []
    for y, kind in zip(inputs, "qkv"):
        y = model.rms(y, eps, w["attn_norm.weight" if local else f"{kind}_input_norm.weight"])
        if "qo" in modes:
            y = two_terms(y)
        normalized.append(rounded(y) if "qkv" in modes or kind in modes else y)
    save = {}
    out = project(normalized, w, cfg, local, save)
    if {"out", "gate", "qo", "gate2"} & modes:
        gate = save["gate"]
        if "gate2" in modes:
            gate = two_terms(gate)
        gated = save["context"].flatten(1) * (rounded(gate) if "gate" in modes else gate)
        if "qo" in modes:
            gated = two_terms(gated)
        out = F.linear(rounded(gated) if "out" in modes else gated, w["attn.wo_ud.weight"])
    residual = model.short_conv(out, w["attn_sconv.weight"])
    if index % cfg.n_layers_per_attn_res_block == 0:
        state.blocks = (*state.blocks, x)
    else:
        residual = residual + x
    read = model.read_blocks((*state.blocks, residual), ref.ckpt.tensor(f"attn_res.mlp_queries.{index}"))[:, 0]
    if p:
        read = control(read, messages[:, 3], w, "mlp", eps, modes)
    activation = model.rms(read, eps, w["mlp_norm.weight"])
    if "XA" in modes:
        activation = two_terms(activation)
    if "mlp" in modes or "S" in modes:
        activation = rounded(activation)
    return activation, residual


def load(path):
    return torch.load(path, weights_only=True, mmap=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    src = args.source
    ids = load(src / "ids.pt")[: args.rows]
    assert len(ids) == args.rows and torch.equal(load(src / "positions.pt")[: args.rows], torch.arange(args.rows))
    if not 128 < args.rows <= 1024:
        raise ValueError("This experiment expects a short fixture spanning more than one bucket")
    ref = model.Reference(Checkpoint(args.snapshot))
    cfg = ref.cfg
    initial = model.rms(
        ref.ckpt.raw("embed.weight")[ids].float(), cfg.rms_norm_eps, ref.ckpt.tensor("embed_norm.weight")
    )
    names = args.variants.split(",")
    modes = [set(n.split("+")) for n in names]
    supported = {
        "fp32",
        "qkv",
        "q",
        "k",
        "v",
        "qrel",
        "kv",
        "ctrl",
        "out",
        "gate",
        "prob",
        "mlp",
        "qo",
        "kcache",
        "vcache",
        "k2",
        "v2",
        "gate2",
        "raw",
        "S",
        "XA",
        "hist",
        "ctrl2",
        "rel",
        "rel2",
        "halfq",
        "halfk",
        "halfv",
        "halfp",
    }
    if any(not mode <= supported for mode in modes):
        raise ValueError(f"Unknown rounding term. Expected a subset of {sorted(supported)}")
    functions = [projection(m) for m in modes]
    states = [State(initial) for _ in names]
    mask = load(src / "mask.pt")[: args.rows]
    head = mask & (torch.arange(args.rows) < 128)
    tail = mask & ~head
    print("visit fields: mean relative hidden error early/late, changed expert sets early/late", flush=True)
    print("variants", names, "threads", args.threads, "rows", len(ids), flush=True)
    for visit, (index, p) in enumerate(ref.visits()):
        w = ref.ckpt.layer(index)
        inputs, skips = zip(*(prepare(ref, s, w, index, p, m, f) for s, m, f in zip(states, modes, functions)))
        # Run the expert matrices once over independent rows from each branch.
        data = {}
        output = experts(ref, index, inputs, w, modes, data)
        original = load(src / f"layer_{visit:02d}.pt")
        targets = original["router_ids"][: args.rows].sort(-1).values
        expected = original["output"][: args.rows]
        observed = {}
        for name, state, skip, y, router in zip(
            names, states, skips, output.split(args.rows), data["router_ids"].split(args.rows)
        ):
            state.x = skip + model.short_conv(y, w["mlp_sconv.weight"])
            drift = (state.x - expected).norm(dim=-1) / expected.norm(dim=-1)
            changed = (router.sort(-1).values != targets).any(-1)
            observed[name] = [
                round(float(drift[head].mean()), 6),
                round(float(drift[tail].mean()), 6),
                int(changed[head].sum()),
                int(changed[tail].sum()),
            ]
        print("visit", visit, "seconds", round(time.monotonic() - start, 2), json.dumps(observed), flush=True)
        del w, data, output, inputs, skips, original
    unembed = ref.ckpt.raw("unembed.weight")[: cfg.unpadded_vocab_size].float()
    targets = load(src / "logits.pt")[: args.rows]
    for name, state in zip(names, states):
        final = model.read_blocks((*state.blocks, state.x), ref.ckpt.tensor("attn_res.output_query"))[:, 0]
        hidden = model.rms(final, cfg.rms_norm_eps, ref.ckpt.tensor("norm.weight"))
        logits = model.softcap(F.linear(hidden, unembed), cfg.final_logit_softcapping)
        result = compare(targets, logits, torch.arange(args.rows), mask)
        print("result", name, json.dumps(result), flush=True)
    print("done", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rows", type=int, default=579)
    parser.add_argument("--variants", default="fp32,qkv,out,ctrl,kv,prob,qrel,gate,qkv+out+ctrl+kv+prob+qrel+gate")
    run(parser.parse_args())
