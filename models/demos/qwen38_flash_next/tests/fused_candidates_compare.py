# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The per-user comparison of a decode step's sampling with the fused candidates (QWEN38_FUSED_CANDIDATES) on and
off, on the same step outputs: used by tests/test_galaxy_lm_candidates.py on the Galaxy, checked on the host with fake
outputs by tests/test_fused_candidates.py (this module opens no device)."""

from collections import Counter
from dataclasses import dataclass, field, replace

import torch

from models.demos.qwen38_flash_next.tt.sampling import (
    FULL_LOGITS_PATHS,
    MAX_CANDIDATE_TOP_K,
    PATH_CANDIDATES,
    PATH_GREEDY,
    SlotRequest,
    TokenSampler,
    candidates_cover,
    merge_candidates,
    sample_step,
    top_k_top_p,
)

# Seeds of the sampled requests: one per (step, slot), so every user's draw starts from a fresh generator in both modes
# and in the full-logits reference (no generator state carried from a step whose paths differed).
SEED_BASE = 1_000


def step_requests(params, step, n_slots):
    """{(row, col): (slot, UserParams)} -> one step's {(row, col): SlotRequest}, every sampled request with its own seed
    for this step."""
    return {
        chip: SlotRequest(slot=slot, params=p if p.greedy else replace(p, seed=SEED_BASE + step * n_slots + slot))
        for chip, (slot, p) in params.items()
    }


@dataclass
class ModeComparison:
    """What compare_modes counted over the user-steps it checked."""

    user_steps: int = 0
    paths: dict = field(default_factory=lambda: {False: Counter(), True: Counter()})
    same_path: int = 0
    covered: int = 0  # the old chain's candidates cover the user's top-32: the merged top-32 must be identical
    equal_tokens: int = 0
    fallback_checked: int = 0  # full-logits draws checked against the reference

    def report(self, what):
        print(
            f"{what}: {self.user_steps} user-steps, same path {self.same_path}, paths off {dict(self.paths[False])} "
            f"on {dict(self.paths[True])}, same merged top-{MAX_CANDIDATE_TOP_K} on all {self.covered} covered, "
            f"equal tokens {self.equal_tokens}, full-logits draws equal to the reference {self.fallback_checked}"
        )


def reference_token(logits, req, vocab):
    """The token vLLM's sampler draws for this request from the user's full fp32 logits [vocab], with the request's own
    seeded generator, fresh: what any path must give when it reads the full logits."""
    token, _ = TokenSampler(vocab).from_logits(req.slot, req.params, logits)
    return token


def compare_modes(model, outputs, requests, what, stats):
    """One decode step's outputs read with the switch off (the old chain) and on (the programs), each sampled by a
    fresh sampler -> the tokens of the "on" run {(row, col): id}. Per user:
    - candidates: the programs' merged top-32 is the stable top-32 of the full fp32 logits; where the old chain covers
      the user (candidates_cover), its merged top-32 ids and values are the same;
    - paths (sampler.step_paths): greedy users take the greedy path in both runs and get the full logits' argmax;
      sampled users that take the candidates path in both runs have the same candidates and must draw the same token;
    - every token drawn from the full logits (a fallback, in either run) equals the reference draw on the full fp32
      logits with the same seed (reference_token), not the other run's token;
    - every sampled token is in the set vLLM keeps (top-k, top-p) of the full logits.
    A user whose paths differ is still checked: its candidate draw by the kept set, its fallback by the reference."""
    k = MAX_CANDIDATE_TOP_K
    cands, picked, paths = {}, {}, {}
    try:
        for on in (False, True):
            model.fused_candidates = on
            cands[on] = outputs.candidates()
            sampler = TokenSampler(model.vocab)  # every sampled request is seeded: no shared draws
            picked[on], _ = sample_step(outputs, requests, sampler)
            paths[on] = dict(sampler.step_paths)
    finally:
        model.fused_candidates = True
    logits = outputs.logits()  # [rows, cols, vocab] fp32
    for chip, req in requests.items():
        p, user = req.params, f"{what}: user {chip}"
        full = logits[chip]
        stats.user_steps += 1
        for on in (False, True):
            stats.paths[on][paths[on][chip]] += 1
        o_ids, o_vals = merge_candidates(cands[False][0][chip].reshape(-1), cands[False][1][chip].reshape(-1))
        n_ids, n_vals = merge_candidates(cands[True][0][chip].reshape(-1), cands[True][1][chip].reshape(-1))
        top = torch.argsort(full, descending=True, stable=True)[:k]
        assert torch.equal(n_ids[:k], top), f"{user}: the programs' top-{k} is not the full logits' top-{k}"
        assert torch.equal(n_vals[:k].view(torch.int32), full[top].view(torch.int32)), f"{user}: candidate values"
        same_candidates = torch.equal(o_ids[:k], n_ids[:k]) and torch.equal(o_vals[:k], n_vals[:k])
        if candidates_cover(cands[False][1][chip], o_vals[k - 1]):
            stats.covered += 1
            assert same_candidates, f"{user}: merged top-{k} differs between the paths"
        same_path = paths[False][chip] == paths[True][chip]
        stats.same_path += same_path
        stats.equal_tokens += picked[False][chip] == picked[True][chip]
        if p.greedy:
            assert paths[False][chip] == paths[True][chip] == PATH_GREEDY, f"{user}: greedy paths {paths}"
            assert picked[False][chip] == picked[True][chip] == int(top[0]), f"{user}: greedy token"
            continue
        if same_path and paths[True][chip] == PATH_CANDIDATES:
            assert same_candidates, f"{user}: both runs sampled from candidates, but different ones"
            assert picked[False][chip] == picked[True][chip], f"{user}: same path and candidates, different tokens"
        kept = top_k_top_p(full / p.temperature, p.top_k, p.top_p) > float("-inf")
        for on in (False, True):
            token = picked[on][chip]
            assert kept[token], f"{user} ({'on' if on else 'off'}): token {token} outside the kept set"
            if paths[on][chip] in FULL_LOGITS_PATHS:
                want = reference_token(full, req, model.vocab)
                assert token == want, f"{user} ({'on' if on else 'off'}): full-logits draw {token}, reference {want}"
                stats.fallback_checked += 1
    return picked[True]
