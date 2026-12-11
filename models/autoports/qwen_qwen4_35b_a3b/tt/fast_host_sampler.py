# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Opt-in fast host sampler (QWEN4_FAST_HOST_SAMPLER=1): a model-side override of the plugin's base top-k / top-p
sampler for host-sampled decode steps (a request with penalties, min_p, logit_bias, json_schema or logprobs moves
the whole batch to host sampling). Also the penalties (sparse_penalties: bitwise equal to the plugin's).

The plugin's TopKTopPSampler.forward_native masks the full [B, V] logits (vLLM sorts the whole vocab when top_p < 1,
~17 ms at B 4, V 248320) and then draws exponential noise for every vocab entry (~12 ms) to sample from at most k
survivors. Here: top-k first (exact), top-p over the k survivors (the same rule as vLLM's ascending-cumsum mask: keep
the smallest prefix with mass >= p, the top token always kept), and the draw over the k candidates only. Same mask,
same distribution; the random draws differ from the plugin's (different noise shapes), so it is not bitwise vs the
plugin's host sampler. Used only when every row has 0 < k <= KMAX and logprobs_mode is raw (no processed full-vocab
tensor to return); anything else falls back to the plugin's code. The plugin's all-seeded fast path
(TTTopKTopPSampler._sample_seeded, prefetched noise) is not touched: it does not call the base method.
"""

from __future__ import annotations

import os

import torch

KMAX = 1024
_installed = False


def candidate_sample(logits: torch.Tensor, generators: dict, k: torch.Tensor, p: torch.Tensor | None) -> torch.Tensor:
    """token ids [B]: top-k (k [B] in 1..KMAX) then top-p (p [B] or None) on the candidates, one draw per row"""
    B = logits.shape[0]
    kmax = int(k.max())
    vals, idx = logits.topk(kmax, dim=-1)  # descending
    keep = torch.arange(kmax)[None, :] < k.to(torch.long)[:, None]
    probs = vals.float().masked_fill(~keep, float("-inf")).softmax(-1)
    if p is not None:
        cs = probs.flip(-1).cumsum(-1)  # ascending order, as vLLM's sort-based mask
        drop = cs <= (1 - p.float())[:, None]
        drop[:, -1] = False  # the top token is always kept
        probs = probs.masked_fill(drop.flip(-1), 0.0)
    q = torch.empty_like(probs)
    if len(generators) != B:
        q.exponential_()
    for i, g in generators.items():
        q[i].exponential_(generator=g)
    return idx.gather(1, (probs / q).argmax(-1, keepdim=True)).view(-1)


def sparse_penalties(logits, prompt_token_ids, presence, frequency, repetition, output_token_ids):
    """vLLM's apply_all_penalties (repetition, then frequency, then presence, in place) touching only the token ids a
    row has seen instead of [B, V] bin counts and masks. Bitwise equal: vLLM's CPU path scales every other logit by
    exactly 1.0 and subtracts exactly 0.0 from it. prompt_token_ids: [B, P] padded with V; output_token_ids: lists
    (-1 / V entries ignored)."""
    B, V = logits.shape
    for r in range(B):
        rp, fp, pp = repetition[r], frequency[r], presence[r]
        if float(rp) == 1.0 and float(fp) == 0.0 and float(pp) == 0.0:
            continue
        out = torch.as_tensor(output_token_ids[r], dtype=torch.long)
        out = out[(out >= 0) & (out < V)]
        oid, cnt = torch.unique(out, return_counts=True)
        if float(rp) != 1.0:
            pr = prompt_token_ids[r]
            pr = pr[(pr >= 0) & (pr < V)]
            seen = torch.unique(torch.cat([pr, oid]))
            x = logits[r, seen]
            pen = rp.reshape(1).to(logits.dtype)
            logits[r, seen] = x * torch.where(x > 0, 1.0 / pen, pen)
        if oid.numel():
            if float(fp) != 0.0:
                logits[r, oid] -= fp.to(logits.dtype) * cnt.to(logits.dtype)
            if float(pp) != 0.0:
                logits[r, oid] -= pp.to(logits.dtype)
    return logits


def install():
    """patch the plugin's TopKTopPSampler.forward_native and its penalties (once)"""
    global _installed
    if _installed:
        return
    from vllm_tt_plugin.sample import sampler as SA
    from vllm_tt_plugin.sample import topk_topp_sampler as TS

    SA.apply_all_penalties = sparse_penalties

    orig = TS.TopKTopPSampler.forward_native

    def forward_native(self, logits, generators, k, p):
        if (
            k is None
            or logits.device.type != "cpu"
            or self.logprobs_mode not in ("raw_logprobs", "raw_logits")
            or logits.shape[0] == 0
            or int(k.min()) < 1
            or int(k.max()) > KMAX
        ):
            return orig(self, logits, generators, k, p)
        return candidate_sample(logits, generators, k, p), None

    TS.TopKTopPSampler.forward_native = forward_native
    _installed = True


def maybe_install():
    if os.environ.get("QWEN4_FAST_HOST_SAMPLER", "0") == "1":
        install()
        return True
    return False
