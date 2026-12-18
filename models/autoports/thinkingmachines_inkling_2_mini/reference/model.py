# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-FileCopyrightText: © 2026 The HuggingFace Team
# SPDX-License-Identifier: Apache-2.0

"""FP32 CPU adaptation of Transformers' modeling_inkling2_loop.py.

Single unpadded text sequence with original checkpoint names and optional CPU chunking.
Attention tiles the query dimension so the long-text run fits host memory.
Positions are zero-based and the row at position p predicts token p + 1.
"""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .weights import Checkpoint


def rms(x, eps, weight=None):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if weight is None else weight * y


def clip(x, threshold):
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def softcap(x, beta):
    return torch.tanh(x / beta) * beta


def read_blocks(blocks, queries):
    """Attention residual over completed blocks and the partial block, per position."""
    values = rms(torch.stack(blocks, dim=1), 1e-6)
    width = values.shape[-1]
    scores = queries.reshape(-1, width) @ values.transpose(-1, -2)
    return torch.softmax(scores * width**-0.5, dim=-1) @ values


def controller(x, message, weights, name, eps):
    prefix = f"controllers.{name}."
    z = torch.cat((rms(x, eps), rms(message, eps)), dim=-1)
    z = F.linear(z, weights[prefix + "down_weight"])
    forget = F.linear(z, weights[prefix + "forget_weight"]).tanh()
    gain = F.linear(z, weights[prefix + "gain_weight"]).tanh()
    return (1 - forget) * x + gain * message


def short_conv(x, weight):
    taps = weight.shape[-1]
    y = F.conv1d(x.T.unsqueeze(0), weight, padding=taps - 1, groups=x.shape[-1])
    return (y[0, :, : len(x)].T + x) / math.sqrt(taps + 1)


def dynamic_conv(x, source, static, proj):
    # Dynamic weights use lag order (current token first), unlike Conv1d.
    taps = static.shape[0]
    dynamic = F.linear(source, proj).view(len(x), -1, taps)
    weights = static.T.view(dynamic.shape[1], -1, taps) + dynamic.unsqueeze(-2)
    windows = F.pad(x, (0, 0, taps - 1, 0)).unfold(0, taps, 1).flip(-1)
    conv = (windows.reshape_as(weights) * weights).sum(-1).reshape_as(x)
    return (conv + x) / math.sqrt(2 * taps + 1)


def attention(q, k, v, rel, proj, sink, window, tile=256):
    """Eager causal GQA with learned relative logits and a per-query zero-value sink."""
    length, heads, dim = q.shape
    groups = heads // k.shape[1]
    extent = proj.shape[1]
    output = torch.empty_like(q)
    for start in range(0, length, tile):
        end = min(start + tile, length)
        first = max(0, start + 1 - window) if window else 0
        query = q[start:end].transpose(0, 1)
        keys = k[first:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        values = v[first:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        scores = (query @ keys.transpose(-1, -2)).mul_(dim**-0.5)
        # Relative bias is zero outside the extent, so only gather recent columns.
        recent = max(first, start + 1 - extent)
        dist = torch.arange(start, end)[:, None] - torch.arange(recent, end)[None, :]
        profiles = (rel[start:end] @ proj).transpose(0, 1)
        bias = profiles.gather(-1, dist.clamp(0, extent - 1).expand(heads, -1, -1))
        bias.masked_fill_(dist >= extent, 0.0)
        bias.masked_fill_(dist < 0, -torch.inf)
        scores[:, :, recent - first :].add_(bias)
        if window:
            if window != extent:
                raise ValueError("Local attention requires matching window and relative extent")
            scores.masked_fill_(dist >= window, -torch.inf)
        logits = torch.cat((scores, sink[start:end].T.unsqueeze(-1)), dim=-1)
        prob = torch.softmax(logits, dim=-1)[..., :-1]
        output[start:end] = (prob @ values).transpose(0, 1)
    return output


def self_attention(inputs, w, cfg, local, save, cache=None):
    query, key, value = inputs
    heads = cfg.swa_num_attention_heads if local else cfg.num_attention_heads
    dim = cfg.swa_head_dim if local else cfg.head_dim
    q = F.linear(query, w["attn.wq_du.weight"]).view(-1, heads, dim)
    if save is not None:
        save.update(q_raw=q)
    q = clip(q * w["attn.q_l2_clip.scale"], cfg.qk_l2_clip_threshold)
    rel = F.linear(query, w["attn.wr_du.weight"]).view(-1, heads, cfg.d_rel)
    rel = clip(rel * w["attn.rel_l2_clip.scale"], cfg.rel_l2_clip_threshold)
    if not local:
        first = 1 if cache is None else cache.start + 1
        position = torch.arange(first, first + len(q), dtype=torch.float32)
        tau = 1 + cfg.log_scaling_alpha * (position / cfg.log_scaling_n_floor).clamp_min(1).log()
        q, rel = q * tau[:, None, None], rel * tau[:, None, None]

    def project(x, kind):
        states = F.linear(x, w[f"attn.w{kind}_dv.weight"])
        prefix = f"attn.{kind}_sconv."
        if cache is not None:
            y = cache.project(states, x, w, prefix, local)
        elif local:
            y = short_conv(states, w[prefix + "weight"])
        else:
            y = dynamic_conv(states, x, w[prefix + "static_w"], w[prefix + "weight_proj"])
        if save is not None:
            save[kind + "_raw"] = states
            save[kind + "_conv"] = y
        return y.reshape(len(x), -1, dim)

    k = clip(project(key, "k"), cfg.qk_l2_clip_threshold)
    v = rms(project(value, "v"), cfg.rms_norm_eps)
    sink = F.linear(query, w["attn.attn_sink_proj.weight"])
    gate = F.linear(query, w["attn.gate_attn.weight"]).sigmoid()
    attend = attention if cache is None else cache.attention
    context = attend(q, k, v, rel, w["attn.rel_logits_proj.proj"], sink, cfg.sliding_window_size if local else None)
    if save is not None:
        save.update(
            q_input=query, k_input=key, v_input=value, q=q, k=k, v=v, rel=rel, sink=sink, gate=gate, context=context
        )
    return F.linear(context.flatten(1) * gate, w["attn.wo_ud.weight"])


def moe(x, w, cfg, save):
    scores = F.linear(x, w["mlp.gate.weight"]).sigmoid()
    selected = torch.topk(scores + w["mlp.gate.bias"], cfg.num_experts_per_tok, dim=-1, sorted=False).indices
    route = scores.gather(1, selected)
    route = route / (route.sum(-1, keepdim=True) + 1e-20) * cfg.route_scale
    output = torch.zeros_like(x)
    if save is not None:
        sample = min(len(x), 8)
        shape = (sample, cfg.num_experts_per_tok)
        save.update(
            w13=x.new_empty(*shape, cfg.intermediate_size * 2),
            activation=x.new_empty(*shape, cfg.intermediate_size),
            w2=x.new_empty(*shape, cfg.hidden_size),
        )
    for expert in range(cfg.n_routed_experts):
        slot, token = torch.where(selected.T == expert)
        if token.numel() == 0:
            continue
        pair = F.linear(x[token], w["mlp.experts.w13_weight"][expert])
        gate, up = pair[..., 0::2].contiguous(), pair[..., 1::2].contiguous()
        activation = softcap(gate, cfg.mlp_gate_softcap) * gate.sigmoid() * softcap(up, cfg.mlp_up_softcap)
        y = F.linear(activation, w["mlp.experts.w2_weight"][expert])
        if save is not None:
            mask = token < sample
            coords = token[mask], slot[mask]
            save["w13"][coords] = pair[mask]
            save["activation"][coords] = activation[mask]
            save["w2"][coords] = y[mask]
        output.index_add_(0, token, y * route[token, slot, None])
    if save is not None:
        save.update(mlp_input=x, scores=scores, router_ids=selected, router_weights=route, moe=output)
    return output


class Reference:
    def __init__(self, checkpoint: Checkpoint):
        self.ckpt = checkpoint
        self.cfg = SimpleNamespace(**checkpoint.config)
        self.loop = SimpleNamespace(**self.cfg.loop_config)
        qm = checkpoint.tensor("middle_cycle_cross_pass_queries").unflatten(0, (-1, 2))
        kv = checkpoint.tensor("middle_cycle_cross_pass_kv_queries").unflatten(0, (-1, 2))
        self.message_queries = torch.cat((qm[:, :1], kv, qm[:, 1:]), dim=1)

    def prepare_layer(self, index, w, x, blocks, messages=None, save=None, cache=None):
        cfg = self.cfg
        local = index in cfg.local_layer_ids
        eps = cfg.rms_norm_eps
        if save is not None:
            save.update(
                input=x, blocks=torch.stack(blocks, dim=1) if blocks else x[:, None, :][:, :0], messages=messages
            )
        if index:
            q = self.ckpt.tensor(f"attn_res.attn_queries.{index - 1}")
            inputs = read_blocks((*blocks, x), q).unbind(1)
        else:
            inputs = (x,)
        if local:
            inputs = inputs * 3
        if messages is not None:
            inputs = tuple(
                controller(y, messages[:, j], w, kind, eps)
                for j, (y, kind) in enumerate(zip(inputs, ("attn", "k", "v")))
            )
        normalized = [
            rms(y, eps, w["attn_norm.weight" if local else f"{kind}_input_norm.weight"])
            for y, kind in zip(inputs, "qkv")
        ]
        attn = self_attention(normalized, w, cfg, local, save, cache)
        convolve = short_conv if cache is None else cache.short_conv
        residual = convolve(attn, w["attn_sconv.weight"])
        if save is not None:
            save.update(attn_conv=residual)
        if index % cfg.n_layers_per_attn_res_block == 0:
            blocks = (*blocks, x)
        else:
            residual = residual + x
        read = read_blocks((*blocks, residual), self.ckpt.tensor(f"attn_res.mlp_queries.{index}"))[:, 0]
        if messages is not None:
            read = controller(read, messages[:, 3], w, "mlp", eps)
        if save is not None:
            save.update(attn=attn, residual=residual)
        return rms(read, eps, w["mlp_norm.weight"]), residual, blocks

    def layer(self, index, w, x, blocks, messages=None, save=None):
        hidden, residual, blocks = self.prepare_layer(index, w, x, blocks, messages, save)
        experts = moe(hidden, w, self.cfg, save)
        post = short_conv(experts, w["mlp_sconv.weight"])
        output = residual + post
        if save is not None:
            save.update(mlp_conv=post, output=output)
        return output, blocks

    def visits(self):
        yield from ((i, 0) for i in range(self.loop.core_start))
        for p in range(self.loop.num_passes):
            yield from ((i, p) for i in range(self.loop.core_start, self.loop.core_end))
        yield from ((i, 0) for i in range(self.loop.core_end, self.cfg.num_hidden_layers))

    @torch.inference_mode()
    def forward(self, ids, positions, *, save_layer=None, progress=None, chunk=None, chunk_progress=None):
        cfg = self.cfg
        embedding = self.ckpt.raw("embed.weight")[ids].float()
        x = rms(embedding, cfg.rms_norm_eps, self.ckpt.tensor("embed_norm.weight"))
        del embedding
        if chunk is not None:
            from .sequence import chunked_layer

            if chunk <= 0 or chunk % 256 or save_layer is not None:
                raise ValueError("Chunked mode expects a positive multiple of 256 and no layer dumps")
        blocks = ()
        previous = None
        for visit, (index, p) in enumerate(self.visits()):
            if index == self.loop.core_start:
                if p == 0:
                    pre_loop = x, blocks
                else:
                    previous = (*blocks[len(pre_loop[1]) + 1 :], x)
                    x, blocks = pre_loop
            if chunk is not None:
                x, blocks = chunked_layer(self, index, x, blocks, previous if p else None, chunk, chunk_progress)
            else:
                messages = None
                if p:
                    messages = read_blocks(previous, self.message_queries[index - self.loop.core_start])
                save = {} if save_layer else None
                x, blocks = self.layer(index, self.ckpt.layer(index), x, blocks, messages, save)
                if save_layer:
                    save_layer(visit, index, p, save)
            if progress:
                progress(visit, index, p)
        states = tuple(t[positions] for t in (*blocks, x))
        final = read_blocks(states, self.ckpt.tensor("attn_res.output_query"))[:, 0]
        hidden = rms(final, cfg.rms_norm_eps, self.ckpt.tensor("norm.weight"))
        weight = self.ckpt.raw("unembed.weight")[: cfg.unpadded_vocab_size].float()
        return hidden, softcap(F.linear(hidden, weight), cfg.final_logit_softcapping)
