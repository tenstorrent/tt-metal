# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Torch reference of one decode block boundary (Task 113, tt/fused/boundary.py) at the device's rounding points.

A boundary sits between two blocks of a decoder layer (mixer -> MoE) and between two layers (MoE -> next mixer, or the
final mixer). On one mesh row (TP over the 4 columns) it is:

  y   = sum over the row's chips of their block partials        (GDN / MoE: all-reduce; attention: each chip's own
                                                                 row, so a sum of row-placed partials = the gather)
  h'  = h + y * 2 g_s                  per stream s             (the hyper-connection write, g from the previous read)
  xn_s = h'_s * rsqrt(mean(h'_s ^ 2) + eps) * (1 + w_s) / S      (the next hyper-connection's stream norms)
  di  = xn @ W_di                      W_di = [W_down^T | W_inj^T | 0]
  act = silu(di[:, :R]);  g' = sigmoid(di[:, R:R + S])
  x   = sum_s sigmoid(act @ W_up)_s * xn_s                      (the next block's input)

The rounding points are the fused decode path's (tt/fused/hc_write.py, hc_read.py): h' bf16 once, xn bf16 once (fp32
statistics), di fp32, act / g' / gate / gated bf16, the stream sum fp32 then bf16 once. The summation order inside
the device programs differs from torch's, so a device result is close to this, not bitwise.

The only rounding choice the boundary adds is how y is accumulated: the chain's bf16 reduce-scatter rounds each
running sum to bf16 (MoE partials) or sums fp32 partials (GDN) and rounds once; the fused boundary sums the received
slots in slot order in an fp32 dest and rounds once for both (accumulate="fp32").
"""

import torch


def bf16(t):
    """t rounded to bf16, kept as fp32 values."""
    return t.to(torch.bfloat16).float()


def reduce_partials(partials, accumulate="fp32"):
    """partials [tp, N, H] (slot order = the chips' ring index) -> y [N, H] (bf16 values).
    accumulate "fp32": summed in slot order in fp32, rounded once (the fused boundary; the GDN chain's fp32 partials);
    "bf16": every running sum rounded to bf16 (a bf16 reduce of the MoE chain's bf16 partials)."""
    if accumulate not in ("fp32", "bf16"):
        raise ValueError(f"accumulate {accumulate!r}: fp32 or bf16")
    total = partials[0].float()
    for p in partials[1:]:
        total = total + p.float()
        if accumulate == "bf16":
            total = bf16(total)
    return bf16(total)


def row_placed(per_chip):
    """The attention boundary as a reduction: per_chip [tp, H] (chip c's own user's block output) -> partials
    [tp, tp, H], chip c's row c holding its output and the other rows zero; their sum is the gather (adding zeros is
    exact, in any order and either accumulation)."""
    tp = per_chip.shape[0]
    out = torch.zeros(tp, tp, per_chip.shape[-1], dtype=per_chip.dtype)
    for c in range(tp):
        out[c, c] = per_chip[c]
    return out


def hc_write(h, y, gains, streams):
    """h [N, S*H], y [N, H], gains [N, >= S] (sigmoid values, bf16) -> h' = h + y * 2 g_s per stream, rounded once."""
    g = gains[:, :streams].float().repeat_interleave(h.shape[-1] // streams, dim=-1)
    return bf16(h.float() + y.float().repeat(1, streams) * 2 * g)


def hc_read(h, scale, w_di, w_up, streams, eps, lowrank, inject=True):
    """h [N, S*H] bf16 -> (x [N, H], gains [N, S] or None, xn [N, S*H]).
    scale [S*H] fp32 ((1 + w_s) / S per stream), w_di [S*H, R (+ 32)] and w_up [R, S*H] with bf16 values."""
    n, width = h.shape
    hidden = width // streams
    xs = h.float().view(n, streams, hidden)
    rstd = torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)
    xn = bf16((xs * rstd * scale.float().view(streams, hidden)).reshape(n, width))
    di = xn @ w_di.float()
    act = bf16(torch.nn.functional.silu(di[:, :lowrank]))
    gains = bf16(torch.sigmoid(di[:, lowrank : lowrank + streams])) if inject else None
    gate = bf16(torch.sigmoid(act @ w_up.float()))
    gated = bf16(gate * xn)
    x = bf16(gated.view(n, streams, hidden).sum(1))
    return x, gains, xn


def boundary(partials, h, gains, read_weights, streams, eps, accumulate="fp32"):
    """One boundary: partials [tp, N, H], the residual h [N, S*H] and the write's gains [N, >= S] -> (h' [N, S*H],
    x [N, H], g' [N, S] or None). read_weights: device_weights() of the next hyper-connection."""
    scale, w_di, w_up, lowrank, inject = read_weights
    y = reduce_partials(partials, accumulate)
    h_new = hc_write(h, y, gains, streams)
    x, g, _ = hc_read(h_new, scale, w_di, w_up, streams, eps, lowrank, inject)
    return h_new, x, g


def device_weights(module, inject=None):
    """HF Qwen4ExpTextGatedResidual -> (scale, w_di, w_up, lowrank, inject) in the device form of
    tt/hyper_connection.py (bf16 weights; the scale (1 + w) / S in fp32)."""
    streams, hidden = module.hc_count, module.hidden_size
    inject = module.block_inject_weight is not None if inject is None else inject
    scale = (1.0 + module.hc_norm.weight.float()) / streams
    w_down = bf16(module.input_mix_weight_down.weight.float()).T
    lowrank = w_down.shape[-1]
    w_di = w_down
    if inject:
        w_inj = bf16(module.block_inject_weight.weight.float()).T
        w_di = torch.cat([w_down, w_inj], dim=-1)
    w_up = bf16(module.input_mix_weight_up.weight.float()).T
    assert scale.numel() == streams * hidden
    return scale, w_di, w_up, lowrank, inject


@torch.no_grad()
def hf_boundary(write_module, read_module, h, y):
    """The HF reference (fp32 activations, bf16 weights): write_module's update of h with the block output y, then
    read_module's read -> (h', x, g' = injection / 2 or None)."""
    _, hyper_input, inj = write_module(h.float())
    h_new = hyper_input + (y.float().unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    out = read_module(h_new)
    if read_module.block_inject_weight is None:
        return h_new, out, None
    x, _, inj_next = out
    return h_new, x, inj_next / 2
