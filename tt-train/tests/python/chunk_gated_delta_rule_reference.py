# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""float64 reference for the ttml chunked gated delta rule tests.

The oracle is ttnn's recurrent_gated_delta_rule golden (FLA's naive rule, token by token). The intermediates the
backward consumes follow from their definitions on the golden's states, not from the chunked algorithm the op runs.
The gradients are torch autograd through the golden. At long sequences autograd through the golden needs too much
memory, so `chunked_forward` computes the same outputs with the chunked algorithm, and autograd goes through it
instead.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ttnn.operations.transformer_golden import recurrent_gated_delta_rule

# Scale of g = logsigmoid(randn) * scale, about -0.82 * scale per token.
#   WEAK_GATE: a chunk keeps most of the state, so initial_state and the carry along the scan matter.
#   DECAY_GATE: a chunk keeps e^-13 .. e^-26 of the state; the within-chunk decay terms dominate.
#   STRONG_GATE: |cumsum(g)| in the hundreds inside a chunk.
WEAK_GATE = 0.02
DECAY_GATE = 0.5
STRONG_GATE = 4.0

# (B, T, HK, HV, K, V), chunk_size: Qwen3.8 GatedDeltaNet on one chip of 4-way tensor parallelism, as the LoRA run
# trains it.
QWEN_TP4_SHAPE = ((1, 1024, 4, 12, 128, 128), 64)


def build_inputs(shape, gen, *, with_h0, gate_scale=WEAK_GATE, aligned_keys=False, key_corr=0.0):
    """float64 inputs for shape (B, T, HK, HV, K, V), drawn from `gen` in a fixed order; callers draw their extras
    after them.  q, k [B, T, HK, K] are L2-normalized along K (the caller's contract) and q, k, v rounded to bf16 (the
    forward takes only bf16 q / k / v); g = logsigmoid(randn) * gate_scale and beta, uniform in [0, 1), are [B, T, HV];
    h0 [B, HV, K, V] is randn * 0.1, or None.

    `aligned_keys` draws q and k close to one direction per head, so every k_i . k_j ~ 1 and N is dense.  `key_corr`
    in [0, 1) mixes one direction into k only, which keeps the keys of a chunk distinct but makes N's norm large."""
    B, T, HK, HV, K, V = shape
    rn = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)
    l2 = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    bf16 = lambda x: x.to(torch.bfloat16).double()
    q, k = rn(B, T, HK, K), rn(B, T, HK, K)
    if aligned_keys:
        base = l2(rn(B, 1, HK, K))
        q, k = base + 0.05 * rn(B, T, HK, K), base + 0.05 * rn(B, T, HK, K)
    if key_corr:
        k = key_corr * rn(B, 1, HK, K) + (1.0 - key_corr) * k
    return {
        "q": bf16(l2(q)),
        "k": bf16(l2(k)),
        "v": bf16(rn(B, T, HV, V)),
        "g": F.logsigmoid(rn(B, T, HV)) * gate_scale,
        "beta": torch.rand(B, T, HV, generator=gen, dtype=torch.float64),
        "h0": rn(B, HV, K, V) * 0.1 if with_h0 else None,
    }


def _per_chunk(x, chunk_size):
    """[B, T, H, D] -> [B, H, NC, C, D]."""
    B, T, H, D = x.shape
    return x.transpose(1, 2).reshape(B, H, T // chunk_size, chunk_size, D)


def _chunk_prep(k, v, g, beta, chunk_size):
    """What both forwards build from k, v, g and beta (float64, [B, T, H, D]) before the scan: k_c (repeated to the
    value heads), v_c and beta_c [B, HV, NC, C, D]; gc [B, HV, NC, C], the cumsum of g within each chunk;
    decay [B, HV, NC, C, C], L[i, j] = exp(gc_i - gc_j) for j <= i and 0 above; and A = (I + N)^-1 with
    N = strict_lower((k * beta) k^T * L)."""
    HV = v.shape[2]
    C = chunk_size
    k_c = _per_chunk(k.repeat_interleave(HV // k.shape[2], dim=2), C)
    v_c = _per_chunk(v, C)
    beta_c = _per_chunk(beta[..., None], C)
    gc = _per_chunk(g[..., None], C).squeeze(-1).cumsum(-1)
    lower = torch.ones(C, C, dtype=torch.bool).tril()
    decay = torch.where(lower, gc[..., :, None] - gc[..., None, :], -torch.inf).exp()
    n = ((k_c * beta_c) @ k_c.transpose(-1, -2) * decay).tril(-1)
    eye = torch.eye(C, dtype=k.dtype)
    a = torch.linalg.solve_triangular(eye + n, eye, upper=False)
    return k_c, v_c, beta_c, gc, decay, a


def reference_forward(q, k, v, g, beta, *, chunk_size, initial_state=None, scale=None):
    """The op's outputs in float64, head-major (row b * HV + h).

    q, k [B, T, HK, K]; v [B, T, HV, V]; g, beta [B, T, HV]; initial_state [B, HV, K, V]. Value head h reads key head
    h // (HV / HK). Returns o [B*HV, T, V], final_state [B, HV, K, V], h [B*HV, NC, K, V] (the state entering each
    chunk), v_new [B*HV, T, V] and A [B*HV, T, C] (row r of its chunk's (I + N)^-1).
    """
    f64 = torch.float64
    q, k, v, g, beta = (x.to(f64) for x in (q, k, v, g, beta))
    B, T, HK, K = q.shape
    HV, V = v.shape[2:]
    C = chunk_size
    NC = T // C

    state = torch.zeros(B, HV, K, V, dtype=f64) if initial_state is None else initial_state.to(f64)
    outs, states = [], []
    for i in range(NC):
        states.append(state)
        t = slice(i * C, (i + 1) * C)
        o_i, state = recurrent_gated_delta_rule(
            q[:, t],
            k[:, t],
            v[:, t],
            beta[:, t],
            g[:, t],
            scale=scale,
            initial_state=state,
            output_final_state=True,
            dtype=f64,
        )
        outs.append(o_i)

    k_c, v_c, beta_c, gc, _, a = _chunk_prep(k, v, g, beta, C)
    h = torch.stack(states, dim=2)  # [B, HV, NC, K, V]
    v_new = a @ (v_c * beta_c - (k_c * beta_c * gc[..., None].exp()) @ h)

    BH = B * HV
    return (
        torch.cat(outs, dim=1).transpose(1, 2).reshape(BH, T, V),
        state,
        h.reshape(BH, NC, K, V),
        v_new.reshape(BH, T, V),
        a.reshape(BH, T, C),
    )


def chunked_forward(q, k, v, g, beta, *, chunk_size, initial_state=None, scale=None):
    """`reference_forward`'s outputs from the chunked algorithm instead of the golden; differentiable.

    Same arguments and returns, and the same values to 1e-15 relative. Autograd through it takes 0.2 s at
    QWEN_TP4_SHAPE, against 3.6 s and 11 GB through the golden, which runs out of memory at T = 8192 (measured on
    CPU). The backward tests use it for the saved forward and for the gradient oracle at long sequences.
    """
    f64 = torch.float64
    q, k, v, g, beta = (x.to(f64) for x in (q, k, v, g, beta))
    B, T, HK, K = q.shape
    HV, V = v.shape[2:]
    C = chunk_size
    NC = T // C
    scale = K**-0.5 if scale is None else scale

    q_c = _per_chunk(q.repeat_interleave(HV // HK, dim=2), C) * scale
    k_c, v_c, beta_c, gc, decay, a = _chunk_prep(k, v, g, beta, C)
    # v_new = u - w h, with the state-independent parts u = A (v * beta) and w = A (k * beta * exp(gc)).
    u = a @ (v_c * beta_c)
    w = a @ (k_c * beta_c * gc[..., None].exp())

    state = torch.zeros(B, HV, K, V, dtype=f64) if initial_state is None else initial_state.to(f64)
    states, outs, v_news = [], [], []
    for i in range(NC):
        states.append(state)
        q_i, k_i, gc_i = q_c[:, :, i], k_c[:, :, i], gc[:, :, i]
        v_new = u[:, :, i] - w[:, :, i] @ state
        outs.append((q_i * gc_i[..., None].exp()) @ state + (q_i @ k_i.transpose(-1, -2) * decay[:, :, i]) @ v_new)
        v_news.append(v_new)
        g_last = gc_i[..., -1:]
        state = state * g_last[..., None].exp() + (k_i * (g_last - gc_i)[..., None].exp()).transpose(-1, -2) @ v_new

    BH = B * HV
    per_head = lambda xs: torch.stack(xs, dim=2).reshape(BH, -1, xs[0].shape[-1])  # [B, HV, NC, X, D] -> [BH, NC*X, D]
    return (
        per_head(outs),
        state,
        torch.stack(states, dim=2).reshape(BH, NC, K, V),
        per_head(v_news),
        a.reshape(BH, T, C),
    )


def reference_vjp(q, k, v, g, beta, d_out, *, d_final_state=None, initial_state=None, scale=None, chunk_size=None):
    """Gradients of <o, d_out> + <final_state, d_final_state> by torch autograd, in float64.

    The arguments are `reference_forward`'s; d_out [B, T, HV, V], d_final_state [B, HV, K, V]. Autograd goes through
    the golden, or through `chunked_forward` when chunk_size is given (long sequences). Returns (dq, dk, dv, dg, dbeta,
    dh0) in the input layouts, dq and dk per key head; dh0 is None without initial_state.
    """
    f64 = torch.float64
    leaves = [x.detach().to(f64).requires_grad_(True) for x in (q, k, v, g, beta)]
    h0 = None if initial_state is None else initial_state.detach().to(f64).requires_grad_(True)
    lq, lk, lv, lg, lbeta = leaves
    if chunk_size is None:
        o, final_state = recurrent_gated_delta_rule(
            lq, lk, lv, lbeta, lg, scale=scale, initial_state=h0, output_final_state=True, dtype=f64
        )
    else:
        o, final_state, *_ = chunked_forward(
            lq, lk, lv, lg, lbeta, chunk_size=chunk_size, initial_state=h0, scale=scale
        )
        B, T, HV, V = lv.shape
        o = o.reshape(B, HV, T, V).transpose(1, 2)
    loss = (o * d_out.to(f64)).sum()
    if d_final_state is not None:
        loss = loss + (final_state * d_final_state.to(f64)).sum()
    grads = torch.autograd.grad(loss, leaves + ([h0] if h0 is not None else []))
    return tuple(grads[:5]) + (grads[5] if h0 is not None else None,)
