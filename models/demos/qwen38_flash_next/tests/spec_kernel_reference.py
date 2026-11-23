# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Torch references of the two per-user-state blocks of a speculative verify step with k + 1 inputs per user (plan
phases S3 and S4), the semantics a fused device program must reproduce. CPU only, fp32.

S3, GDN prefix-state scan (gdn_prefix_scan): the gated delta rule over a user's k + 1 tokens in one call, keeping the
recurrent state after every token (fp32), and the conv window after every token (conv_prefix_windows). The next pass
starts from the state at the user's accepted count (select_prefix): no snapshot copies and no commit step. Each
token's update is the per-token recurrence of HF's torch_recurrent_gated_delta_rule, op for op, so the prefix states
equal a chain of one-token calls bitwise.

S4, multi-query causal verify attention (verify_attention): k + 1 queries per user at positions p..p+k; the new keys
and values are written to the KV cache rows p..p+k first, then query t attends rows 0..p+t (causal among the new
tokens; an optional per-query selection mask stands for the QSA indexer's). Rows past a user's accepted inputs stay
stale: the next pass starts at p + a + 1 and writes them again before any query reads them.

S4, QSA running block sum (qsa_block_scan): the indexer's per-user fp32 sum of the keys of the block in progress
(tt/slot_attention.py decode_static: a token at a block start restarts it, the token closing a block stores sum / ratio
to block row (pos + 1) // ratio - 1). Over k + 1 tokens it is a second prefix-state scan: the sum after every token
(the next pass starts from the one at `accepted`), and the blocks closed inside the pass, which later queries of the
same pass see (qsa_visible_blocks). A block closed by a rejected token is stale; it is closed again, by the same
position, before any query at or past that position runs.
"""

import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import l2norm


def _prepare(query, key, value, g, beta, use_qk_l2norm):
    """HF torch_recurrent_gated_delta_rule's preparation: fp32, [B, heads, T, d], l2norm, query scaled by sqrt(dk)."""
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format) for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm:
        query, key = l2norm(query, dim=-1, eps=1e-6), l2norm(key, dim=-1, eps=1e-6)
    return query / (query.shape[-1] ** 0.5), key, value, beta, decay


def gdn_prefix_scan(query, key, value, g, beta, state, use_qk_l2norm=True):
    """The gated delta rule over T = k + 1 tokens per user, keeping every prefix state.

    query, key [B, T, H, dk]; value [B, T, H, dv]; g, beta [B, T, H] (HF's layout); state fp32 [B, H, dk, dv], the
    state before the first token. -> (out [B, T, H, dv] in query's dtype, prefix states fp32 [B, T, H, dk, dv]: entry t
    is the state after token t, so entry T - 1 is the plain chain's final state)."""
    dtype = query.dtype
    q, k, v, b, decay = _prepare(query, key, value, g, beta, use_qk_l2norm)
    T = q.shape[2]
    s = state.to(torch.float32)
    out, prefixes = torch.zeros_like(v), []
    for i in range(T):  # the per-token update of torch_recurrent_gated_delta_rule, op for op
        s = s * decay[:, :, i].exp()[..., None, None]
        kv_mem = (s * k[:, :, i].unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, :, i] - kv_mem) * b[:, :, i].unsqueeze(-1)
        s = s + k[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (s * q[:, :, i].unsqueeze(-1)).sum(dim=-2)
        prefixes.append(s)
    return out.transpose(1, 2).contiguous().to(dtype), torch.stack(prefixes, dim=1)


def select_prefix(prefixes, accepted):
    """Each user's entry after its kept inputs: prefixes [B, T, ...] (entry t: after input t), accepted int [B] (drafts
    accepted, 0..T-1; kept = accepted + 1 inputs) -> [B, ...]: the next pass's starting state."""
    index = torch.as_tensor(accepted, dtype=torch.long).view(-1, *([1] * (prefixes.dim() - 1)))
    return prefixes.gather(1, index.expand(-1, 1, *prefixes.shape[2:])).squeeze(1)


def conv_prefix_windows(window, x):
    """The causal conv's input window after every token: window [B, C, W] (the last W inputs before the pass), x
    [B, C, T] (the pass's inputs) -> [B, T, C, W]: entry t holds inputs t - W + 1 .. t (causal_conv1d_update's state).
    """
    seq = torch.cat([window, x], dim=-1)
    W = window.shape[-1]
    return torch.stack([seq[..., t + 1 : t + 1 + W] for t in range(x.shape[-1])], dim=1)


def verify_attention(q, k_new, v_new, k_cache, v_cache, start, scaling, selection=None):
    """Multi-query causal attention of a verify pass, in place on the cache.

    q [B, Hq, T, D]; k_new, v_new [B, Hkv, T, D] (the pass's rows, RoPE applied); k_cache, v_cache [B, Hkv, L, D]:
    rows p..p+T-1 are written first (start int [B]: each user's p); selection: optional bool [B, T, L], the rows query t
    may see (the QSA indexer's pick), within causal. -> [B, Hq, T, D] (fp32): query t over rows 0..p+t."""
    B, Hq, T, D = q.shape
    L, groups = k_cache.shape[2], Hq // k_cache.shape[1]
    start = torch.as_tensor(start, dtype=torch.long)
    for b in range(B):
        p = int(start[b])
        assert p + T <= L, "the pass's rows run past the cache"
        k_cache[b, :, p : p + T] = k_new[b]
        v_cache[b, :, p : p + T] = v_new[b]
    visible = torch.arange(L)[None, None, :] <= (start[:, None, None] + torch.arange(T)[None, :, None])  # [B, T, L]
    if selection is not None:
        visible = visible & selection
    keys = k_cache.repeat_interleave(groups, dim=1).float()
    values = v_cache.repeat_interleave(groups, dim=1).float()
    scores = (q.float() @ keys.transpose(-1, -2)) * scaling  # [B, Hq, T, L]
    scores = scores.masked_fill(~visible[:, None], float("-inf"))
    return scores.softmax(dim=-1) @ values


def qsa_block_scan(acc, keys, start, ratio):
    """The QSA indexer's running block sum over T = k + 1 tokens of each user.

    acc fp32 [B, D]: the sum before the pass (the partial block ending at p - 1; ignored when p is a block start);
    keys [B, T, D]: the pass's indexer keys; start int [B]: each user's p; ratio: tokens per block.
    -> (prefix sums fp32 [B, T, D]: entry t is the sum after token t, so select_prefix(sums, accepted) is the next
    pass's acc; closed: {(b, block row): pooled key fp32 [D] = sum / ratio}, the blocks a token of the pass closes)."""
    start = torch.as_tensor(start, dtype=torch.long)
    s = acc.to(torch.float32)
    sums, closed = [], {}
    for t in range(keys.shape[1]):  # decode_static's update, op for op: acc * keep + k
        pos = start + t
        keep = (pos % ratio != 0).to(torch.float32)[:, None]
        s = s * keep + keys[:, t].to(torch.float32)
        sums.append(s)
        for b in torch.nonzero((pos + 1) % ratio == 0).flatten().tolist():
            closed[(b, int(pos[b] + 1) // ratio - 1)] = s[b] * (1.0 / ratio)
    return torch.stack(sums, dim=1), closed


def qsa_visible_blocks(start, T, n_rows, ratio):
    """bool [B, T, n_rows]: block row j is visible to query t of the pass (position p + t) when the block's last token
    (j + 1) * ratio - 1 is at or before p + t (decode_static's `last_tokens > query` mask), so a block closed inside
    the pass is seen by its closing token's query and the later ones, never by earlier ones."""
    start = torch.as_tensor(start, dtype=torch.long)
    last = (torch.arange(n_rows) + 1) * ratio - 1
    return last[None, None, :] <= (start[:, None, None] + torch.arange(T)[None, :, None])


def gdn_op_step(q, k, v, beta, g, h, scale, eps):
    """One T=1 step of ttnn.transformer.gdn_decode in its own scalar-norm form (the kernel's formula, its comment in
    gdn_decode.cpp): q, k raw [B, H, K], v [B, H, V], beta, g [B, H], h fp32 [B, H, K, V] -> (o [B, H, V], new h).
    The norms ride on scalars: rq = scale / sqrt(q . q + eps), rk = 1 / sqrt(k . k + eps)."""
    rq = scale * torch.rsqrt((q * q).sum(-1) + eps)
    rk = torch.rsqrt((k * k).sum(-1) + eps)
    kh = torch.einsum("bhk,bhkv->bhv", k, h)
    qh = torch.einsum("bhk,bhkv->bhv", q, h)
    qk = (q * k).sum(-1)
    decay = g.exp()
    delta = v - (decay * rk)[..., None] * kh
    o = (decay * rq)[..., None] * qh + (beta * qk * rq * rk)[..., None] * delta
    h = decay[..., None, None] * h + torch.einsum("bhk,bhv->bhkv", k, (beta * rk)[..., None] * delta)
    return o, h


def gdn_verify_reference(q, k, v, beta, g, live, ahead, sel, tokens, scale, eps):
    """tt/fused/gdn_verify.py's program on the host: q, k [tokens * B, H, K], v [tokens * B, H, V], beta, g
    [tokens * B, H] token-major (row t * B + b: input t of user b); live [B, H, K, V] (slot 0) and ahead
    [(S - 1) * B, H, K, V] (slots 1..S-1), both updated in place; sel int [B]: the slot each user starts from.
    -> o [tokens * B, H, V]. Input t's state goes to slot t; every unit reads its column before writing any slot."""
    users = live.shape[0]
    ahead_slots = 0 if ahead is None else ahead.shape[0] // users  # None: one slot, as gdn_verify takes it
    slots = [live] + [ahead[s * users : (s + 1) * users] for s in range(ahead_slots)]
    assert tokens <= len(slots), f"{tokens} tokens, {len(slots)} slots"
    h = torch.stack([slots[int(s)][b] for b, s in enumerate(sel)])  # read once, before any write
    out = []
    for t in range(tokens):
        rows = slice(t * users, (t + 1) * users)
        o, h = gdn_op_step(q[rows], k[rows], v[rows], beta[rows], g[rows], h, scale, eps)
        slots[t].copy_(h)
        out.append(o)
    return torch.cat(out)
