# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verification rules of speculative sampling, as batched torch reference code (host / CPU).

Notation of one round with gamma drafts X_1..X_gamma:
  P[:, j]  target law of the token after the prefix X^j (j = 0..gamma), the law the sampler draws from at verify row j;
  Q[:, j]  drafter law X_{j+1} was drawn from, given X^j (j = 0..gamma-1); a one-hot row is a point-mass (argmax) draft.
All laws are dense over a (small) support of size V: a toy vocabulary in tests, or a candidate set of the real vocabulary (the served target law
is the top-32 truncation, so its support is at most 32 tokens per row).

Rules (each returns tau = accepted drafts and Y = the token emitted after them; the round emits X_1..X_tau, Y):
  ``verify_match``  the device rule today (spec_decoder.SpecDecoder): s_j ~ P[:, j] with uniform u_j, tau = leading run of s_j == X_{j+1}, Y = s_tau.
                    Valid for any draft law; accepts X_{j+1} with probability P_j(X_{j+1}).
  ``verify_token``  token-wise speculative sampling (Leviathan et al. 2023, Chen et al. 2023): accept X_{j+1} iff u_j * Q_j(X) <= P_j(X); at the first
                    rejection Y ~ norm(max(P_j - Q_j, 0)); all accepted: Y ~ P_gamma.
  ``verify_block``  block verification (Sun et al. 2024, "Block Verification Accelerates Speculative Decoding", Algorithm 2): weights
                    w_0 = 1, w_i = min(w_{i-1} P_{i-1}(X_i) / Q_{i-1}(X_i), 1); residual r_i = max(w_i P_i - Q_i, 0); h_i = |r_i| / (|r_i| + 1 - w_i) (i < gamma),
                    h_gamma = w_gamma; tau = max{i : eta_i <= h_i} (h_0 = 1); Y ~ r_tau / |r_tau| (tau < gamma) or P_gamma (tau = gamma).
For point-mass drafts all three rules give the same law of tau, P(tau >= i) = prod_{j<i} P_j(X_{j+1}), which is the largest any law-preserving
verifier can reach (the emitted prefix must be distributed as the target, and tau >= i means it equals X^i).
"""

import torch

_EPS = 1e-30


def sample_cat(probs, u):
    """Inverse-CDF draw: probs [..., V] (rows sum to 1, or to their own total), u [...] in [0, 1) -> index [...] (long)."""
    c = torch.cumsum(probs, dim=-1)
    tot = c[..., -1:]
    idx = torch.searchsorted(c, (u.unsqueeze(-1) * tot).contiguous(), right=True).squeeze(-1)
    return idx.clamp(max=probs.shape[-1] - 1)


def _take(t, idx):
    """t [B, J, V], idx [B, J] -> t[b, j, idx[b, j]] [B, J]."""
    return torch.gather(t, -1, idx.unsqueeze(-1)).squeeze(-1)


def _lead(ok):
    """ok [B, J] bool -> leading run length of True [B]."""
    return torch.cumprod(ok.to(torch.long), dim=1).sum(dim=1)


def verify_match(P, X, u):
    """P [B, g+1, V], X [B, g] drafts, u [B, g+1] -> (tau [B], Y [B], s [B, g+1] the per-row target draws)."""
    s = sample_cat(P, u)
    g = X.shape[1]
    tau = _lead(s[:, :g] == X) if g else torch.zeros(P.shape[0], dtype=torch.long)
    Y = torch.gather(s, 1, tau.unsqueeze(1)).squeeze(1)
    return tau, Y, s


def residual_token(P, Q):
    """Token-rule residual laws of rows 0..g-1 (unnormalized): max(P_j - Q_j, 0)."""
    g = Q.shape[1]
    return (P[:, :g] - Q).clamp(min=0.0)


def verify_token(P, Q, X, u_acc, u_res):
    """P [B, g+1, V], Q [B, g, V], X [B, g], u_acc [B, g], u_res [B] -> (tau, Y)."""
    B, g1, V = P.shape
    g = g1 - 1
    pX, qX = _take(P[:, :g], X), _take(Q, X)
    tau = _lead(u_acc * qX <= pX)
    res = torch.cat([residual_token(P, Q), P[:, g:]], dim=1)  # row g = bonus law
    law = torch.gather(res, 1, tau.view(B, 1, 1).expand(B, 1, V)).squeeze(1)
    # degenerate residual (P_j == Q_j on the support): rejection has probability 0 there; fall back to P_j so the draw stays defined
    plaw = torch.gather(P, 1, tau.view(B, 1, 1).expand(B, 1, V)).squeeze(1)
    law = torch.where(law.sum(-1, keepdim=True) > _EPS, law, plaw)
    return tau, sample_cat(law, u_res)


def block_weights(P, Q, X):
    """-> w [B, g+1] (w_0 = 1), h [B, g+1] (h_0 = 1, h_g = w_g), residuals r [B, g, V] (unnormalized, rows 0..g-1)."""
    B, g1, V = P.shape
    g = g1 - 1
    pX, qX = _take(P[:, :g], X), _take(Q, X)
    ratio = pX / qX.clamp(min=_EPS)
    w = [torch.ones(B, dtype=P.dtype)]
    for i in range(g):
        w.append(torch.minimum(w[-1] * ratio[:, i], torch.ones_like(ratio[:, i])))
    w = torch.stack(w, dim=1)
    r = (w[:, :g].unsqueeze(-1) * P[:, :g] - Q).clamp(min=0.0)
    rs = r.sum(-1)
    den = rs + 1.0 - w[:, :g]
    h = torch.where(den > _EPS, rs / den.clamp(min=_EPS), torch.zeros_like(rs))
    h = torch.cat([h, w[:, g:]], dim=1)
    h[:, 0] = 1.0
    return w, h, r


def verify_block(P, Q, X, eta, u_res):
    """P [B, g+1, V], Q [B, g, V], X [B, g], eta [B, g+1] (column 0 unused), u_res [B] -> (tau, Y)."""
    B, g1, V = P.shape
    g = g1 - 1
    _, h, r = block_weights(P, Q, X)
    ok = eta <= h
    ok[:, 0] = True
    idx = torch.arange(g1).expand(B, g1)
    tau = torch.where(ok, idx, torch.zeros_like(idx)).max(dim=1).values
    res = torch.cat([r, P[:, g:]], dim=1)
    law = torch.gather(res, 1, tau.view(B, 1, 1).expand(B, 1, V)).squeeze(1)
    plaw = torch.gather(P, 1, tau.view(B, 1, 1).expand(B, 1, V)).squeeze(1)
    law = torch.where(law.sum(-1, keepdim=True) > _EPS, law, plaw)
    return tau, sample_cat(law, u_res)


# ---- exact laws of tau (no sampling), for the length study and the tests -------------------------------------------------------------------------


def tau_law_match(P, X):
    """P(tau = i | X), i = 0..g, for the match rule (any draft law): accept prob of row j = P_j(X_{j+1})."""
    g = X.shape[1]
    a = _take(P[:, :g], X)
    return _tau_from_accept(a)


def tau_law_token(P, Q, X):
    g = X.shape[1]
    a = torch.minimum(_take(P[:, :g], X) / _take(Q, X).clamp(min=_EPS), torch.ones(1, dtype=P.dtype))
    return _tau_from_accept(a)


def tau_law_block(P, Q, X):
    """P(tau = i | X) = h_i prod_{j > i} (1 - h_j)."""
    _, h, _ = block_weights(P, Q, X)
    g1 = h.shape[1]
    out = []
    for i in range(g1):
        t = h[:, i].clone()
        for j in range(i + 1, g1):
            t = t * (1.0 - h[:, j])
        out.append(t)
    return torch.stack(out, dim=1)


def _tau_from_accept(a):
    """a [B, g] conditional accept probabilities -> P(tau = i), i = 0..g."""
    B, g = a.shape
    surv = torch.cat([torch.ones(B, 1, dtype=a.dtype), torch.cumprod(a, dim=1)], dim=1)  # P(tau >= i)
    nxt = torch.cat([surv[:, 1:], torch.zeros(B, 1, dtype=a.dtype)], dim=1)
    return surv - nxt


# ---- served target law (shared sampler) -----------------------------------------------------------------------------------------------------------


def shared_sampler_law(logits_top, temperature, top_p, top_k=32):
    """Host reconstruction of the served law over the candidates: bf16 logits, top-``top_k`` (<= 32), softmax at 1/T, nucleus ``top_p`` inside the
    candidates (smallest prefix of the sorted candidates whose mass reaches top_p). logits_top [..., K] -> probs [..., K] (same order as the input).
    Approximate: the device's own top-p tie handling and RNG are not modelled."""
    lt = logits_top.to(torch.bfloat16).to(torch.float64)
    K = lt.shape[-1]
    kk = min(int(top_k) if top_k and top_k > 0 else 32, 32, K)
    vals, order = torch.sort(lt, dim=-1, descending=True)
    keep = torch.zeros_like(vals, dtype=torch.bool)
    keep[..., :kk] = True
    z = torch.where(keep, vals / max(float(temperature), 1e-6), torch.full_like(vals, -float("inf")))
    pr = torch.softmax(z, dim=-1)
    if top_p < 1.0:
        csum = torch.cumsum(pr, dim=-1)
        nuc = (csum - pr) < top_p
        pr = torch.where(nuc, pr, torch.zeros_like(pr))
        pr = pr / pr.sum(-1, keepdim=True)
    out = torch.empty_like(pr)
    out.scatter_(-1, order, pr)
    return out
