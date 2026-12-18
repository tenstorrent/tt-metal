# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-FileCopyrightText: © 2026 The HuggingFace Team
# SPDX-License-Identifier: Apache-2.0

"""FP32 reference with bounded workspaces for very long sequences."""

import torch
import torch.nn.functional as F

from .model import dynamic_conv, moe, read_blocks, short_conv


class LayerCache:
    """Reuse projections and convolution tails for one physical-layer visit."""

    def __init__(self, length):
        self.length = length
        self.start = 0
        self.history = {}
        self.keys = self.values = self.work = None

    def append(self, key, x, taps):
        if self.start:
            x = torch.cat((self.history[key], x))
        self.history[key] = x[max(0, len(x) + 1 - taps) :].clone()
        return x

    def short_conv(self, x, weight):
        rows = self.append(weight, x, weight.shape[-1])
        return short_conv(rows, weight)[-len(x) :]

    def project(self, x, source, weights, prefix, local):
        if local:
            return self.short_conv(x, weights[prefix + "weight"])
        static = weights[prefix + "static_w"]
        rows = self.append(static, x, len(static))
        # Dynamic taps are position-specific. Discard outputs for the old
        # rows, so their tap values are immaterial.
        source = F.pad(source, (0, 0, len(rows) - len(x), 0))
        return dynamic_conv(rows, source, static, weights[prefix + "weight_proj"])[-len(x) :]

    def attention(self, q, k, v, rel, proj, sink, window, tile=256):
        length, heads, dim = q.shape
        groups = heads // k.shape[1]
        extent = proj.shape[1]
        if window is not None and window != extent:
            raise ValueError("Local attention requires matching window and relative extent")
        if self.keys is None:
            self.keys = k.new_empty(k.shape[1], self.length, dim)
            self.values = torch.empty_like(self.keys)
            span = self.length if window is None else min(self.length, window + tile)
            self.work = q.new_empty(groups * tile * (span + 1))
        part = slice(self.start, self.start + length)
        self.keys[:, part] = k.transpose(0, 1)
        self.values[:, part] = v.transpose(0, 1)
        output = torch.empty_like(q)
        for start in range(0, length, tile):
            end = min(start + tile, length)
            lo, hi = self.start + start, self.start + end
            first = max(0, lo + 1 - window) if window else 0
            recent = max(first, lo + 1 - extent)
            dist = torch.arange(lo, hi)[:, None] - torch.arange(recent, hi)[None, :]
            profiles = (rel[start:end] @ proj).transpose(0, 1)
            bias = profiles.gather(-1, dist.clamp(0, extent - 1).expand(heads, -1, -1))
            bias.masked_fill_(dist >= extent, -torch.inf if window else 0.0)
            bias.masked_fill_(dist < 0, -torch.inf)
            # Only one group of Q heads uses the scratch array at a time.
            # Include the sink as the final column in a single FP32 softmax.
            width = hi - first
            logits = self.work[: groups * (hi - lo) * (width + 1)].view(groups, hi - lo, width + 1)
            scores = logits[:, :, :-1]
            for h in range(k.shape[1]):
                group = slice(h * groups, (h + 1) * groups)
                keys = self.keys[h, first:hi].expand(groups, -1, -1)
                values = self.values[h, first:hi].expand(groups, -1, -1)
                query = q[start:end, group].transpose(0, 1)
                torch.bmm(query, keys.transpose(-1, -2), out=scores)
                scores.mul_(dim**-0.5)
                scores[:, :, recent - first :].add_(bias[group])
                logits[:, :, -1] = sink[start:end, group].T
                torch.softmax(logits, dim=-1, out=logits)
                output[start:end, group] = (scores @ values).transpose(0, 1)
        return output


def chunked_layer(ref, index, x, blocks, previous, chunk, report):
    cache = LayerCache(len(x))
    w = ref.ckpt.layer(index)
    output = torch.empty_like(x)
    hidden = torch.empty_like(x)
    for start in range(0, len(x), chunk):
        cache.start = start
        part = slice(start, start + chunk)
        messages = None
        if previous:
            query = ref.message_queries[index - ref.loop.core_start]
            messages = read_blocks(tuple(b[part] for b in previous), query)
        rows = tuple(b[part] for b in blocks)
        h, y, _ = ref.prepare_layer(index, w, x[part], rows, messages, cache=cache)
        output[part] = y
        hidden[part] = h
        if report is not None:
            report(index, start + len(y), len(x))
    # Keep the original expert batch sizes. Very short tails can otherwise
    # route differently when F.linear dispatches to a single-row kernel.
    del cache
    experts = moe(hidden, w, ref.cfg, None)
    del hidden
    cache = LayerCache(len(x))
    for start in range(0, len(x), chunk):
        cache.start = start
        part = slice(start, start + chunk)
        output[part].add_(cache.short_conv(experts[part], w["mlp_sconv.weight"]))
    if index % ref.cfg.n_layers_per_attn_res_block == 0:
        blocks = (*blocks, x)
    return output, blocks
