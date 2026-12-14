# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the speculative verification rules (tt/spec2_verify.py) on toy autoregressive targets / drafters.

* exact: the law of the emitted tokens (one round, extended by target sampling to gamma + 1 tokens) equals the target joint, for the match rule
  (device rule today), the token rule and the block rule, with point-mass and with sampled drafts;
* exact: with point-mass drafts the three rules give the same law of tau (so block verification cannot raise acceptance over today's rule);
* Monte Carlo: multi-round generation with the batched samplers, chi-square of the first L tokens against the target joint (and a broken rule
  as a negative control that the test must reject);
* expected accepted drafts: block >= token >= match for sampled drafts (in expectation over the drafts).
"""

import itertools

import pytest
import torch
from scipy.stats import chisquare

from models.demos.blackhole.deepseek_v41_flash.tt import spec2_verify as sv

torch.set_default_dtype(torch.float64)


class Toy:
    """Target / drafter laws indexed by the prefix code sum_i (x_i + 1) (V + 1)^i (prefix lengths < maxlen)."""

    def __init__(self, V, maxlen, seed, conc=0.7, drafter_mix=0.6, temp=1.0):
        self.V, self.maxlen = V, maxlen
        n = (V + 1) ** maxlen
        dir_ = torch.distributions.Dirichlet(torch.full((V,), conc))
        torch.manual_seed(seed)
        self.P = dir_.sample((n,))
        other = dir_.sample((n,))
        # drafter = a blurred, partly wrong copy of the target (raised to 1/temp to vary its sharpness)
        q = drafter_mix * self.P + (1 - drafter_mix) * other
        q = q ** (1.0 / temp)
        self.Q = q / q.sum(-1, keepdim=True)

    def code_add(self, code, length, x):
        return code + (x + 1) * (self.V + 1) ** length


def target_joint(toy, L):
    out = {}
    for seq in itertools.product(range(toy.V), repeat=L):
        code, pr = 0, 1.0
        for i, x in enumerate(seq):
            pr *= float(toy.P[code, x])
            code = toy.code_add(code, i, x)
        out[seq] = pr
    return out


def _cont(toy, seq, L):
    """Extend ``seq`` with target sampling to length L: {full seq: prob}."""
    code = 0
    for i, x in enumerate(seq):
        code = toy.code_add(code, i, x)
    res = {}
    for tail in itertools.product(range(toy.V), repeat=L - len(seq)):
        pr, c = 1.0, code
        for i, x in enumerate(tail):
            pr *= float(toy.P[c, x])
            c = toy.code_add(c, len(seq) + i, x)
        res[tuple(seq) + tail] = pr
    return res


def exact_round_law(toy, gamma, rule, drafts):
    """Law of the first gamma + 1 tokens: one round from the empty prefix, then target sampling. drafts: 'sampled' | 'argmax'."""
    V, L = toy.V, gamma + 1
    out = {}
    for X in itertools.product(range(V), repeat=gamma):
        codes, qx = [0], 1.0
        Qrows = []
        for j, x in enumerate(X):
            qrow = toy.Q[codes[-1]]
            if drafts == "argmax":
                a = int(torch.argmax(qrow))
                qrow = torch.zeros(V)
                qrow[a] = 1.0
            qx *= float(qrow[x])
            Qrows.append(qrow)
            codes.append(toy.code_add(codes[-1], j, x))
        if qx == 0.0:
            continue
        P = torch.stack([toy.P[c] for c in codes]).unsqueeze(0)
        Q = torch.stack(Qrows).unsqueeze(0)
        Xt = torch.tensor([X])
        if rule == "match":
            tl = sv.tau_law_match(P, Xt)[0]
        elif rule == "token":
            tl = sv.tau_law_token(P, Q, Xt)[0]
        else:
            tl = sv.tau_law_block(P, Q, Xt)[0]
        _, _, r = sv.block_weights(P, Q, Xt)
        for tau in range(gamma + 1):
            if float(tl[tau]) == 0.0:
                continue
            if tau == gamma:
                ylaw = P[0, gamma]
            elif rule == "match":
                ylaw = P[0, tau].clone()
                ylaw[X[tau]] = 0.0
            elif rule == "token":
                ylaw = (P[0, tau] - Q[0, tau]).clamp(min=0)
            else:
                ylaw = r[0, tau]
            ylaw = ylaw / ylaw.sum()
            for y in range(V):
                m = qx * float(tl[tau]) * float(ylaw[y])
                if m == 0.0:
                    continue
                for s, pr in _cont(toy, list(X[:tau]) + [y], L).items():
                    out[s] = out.get(s, 0.0) + m * pr
    return out


@pytest.mark.parametrize("rule", ["match", "token", "block"])
@pytest.mark.parametrize("drafts", ["sampled", "argmax"])
@pytest.mark.parametrize("seed,gamma", [(1, 2), (2, 3), (3, 3)])
def test_exact_law_preserved(rule, drafts, seed, gamma):
    toy = Toy(V=3, maxlen=gamma + 2, seed=seed)
    got = exact_round_law(toy, gamma, rule, drafts)
    ref = target_joint(toy, gamma + 1)
    err = max(abs(got.get(s, 0.0) - p) for s, p in ref.items())
    assert abs(sum(got.values()) - 1.0) < 1e-12
    assert err < 1e-12, f"{rule}/{drafts}: max |law - target| = {err:.3e}"


@pytest.mark.parametrize("gamma", [1, 3, 5])
def test_pointmass_tau_law_identical(gamma):
    """Point-mass drafts: P(tau = i) is the same for the match, token and block rules (block verification has nothing to gain)."""
    torch.manual_seed(gamma)
    B, V = 4096, 16
    P = torch.softmax(torch.randn(B, gamma + 1, V) * 2.5, dim=-1)
    X = torch.randint(0, V, (B, gamma))
    Q = torch.nn.functional.one_hot(X, V).to(P.dtype)
    lm, lt, lb = sv.tau_law_match(P, X), sv.tau_law_token(P, Q, X), sv.tau_law_block(P, Q, X)
    assert torch.allclose(lm, lt, atol=1e-12, rtol=0)
    assert torch.allclose(lm, lb, atol=1e-12, rtol=0)


def _mc_generate(toy, gamma, rule, drafts, S, L, seed):
    """Batched multi-round generation of L tokens per sample. Returns tokens [S, L] and the per-round tau of the first round."""
    g = torch.Generator().manual_seed(seed)
    V = toy.V
    code = torch.zeros(S, dtype=torch.long)
    length = torch.zeros(S, dtype=torch.long)
    out = torch.full((S, L), -1, dtype=torch.long)
    tau0 = None
    for _ in range(L):
        act = length < L
        if not bool(act.any()):
            break
        codes, Xs, Qrows = [code], [], []
        for j in range(gamma):
            qrow = toy.Q[codes[-1]]
            if drafts == "argmax":
                qrow = torch.nn.functional.one_hot(qrow.argmax(-1), V).to(qrow.dtype)
            x = sv.sample_cat(qrow, torch.rand(S, generator=g))
            Xs.append(x)
            Qrows.append(qrow)
            codes.append(toy.code_add(codes[-1], length + j, x))
        P = torch.stack([toy.P[c] for c in codes], dim=1)
        X = torch.stack(Xs, dim=1) if gamma else torch.zeros(S, 0, dtype=torch.long)
        Q = torch.stack(Qrows, dim=1)
        if rule == "match":
            tau, Y, _ = sv.verify_match(P, X, torch.rand(S, gamma + 1, generator=g))
        elif rule == "token":
            tau, Y = sv.verify_token(P, Q, X, torch.rand(S, gamma, generator=g), torch.rand(S, generator=g))
        elif rule == "block":
            tau, Y = sv.verify_block(P, Q, X, torch.rand(S, gamma + 1, generator=g), torch.rand(S, generator=g))
        elif (
            rule == "broken"
        ):  # token acceptance, but the rejection draw comes from P_j instead of the residual: biased
            u = torch.rand(S, gamma, generator=g)
            pX, qX = sv._take(P[:, :gamma], X), sv._take(Q, X)
            tau = sv._lead(u * qX <= pX)
            law = torch.gather(P, 1, tau.view(S, 1, 1).expand(S, 1, V)).squeeze(1)
            Y = sv.sample_cat(law, torch.rand(S, generator=g))
        if tau0 is None:
            tau0 = tau.clone()
        emit = torch.cat([X, torch.zeros(S, 1, dtype=torch.long)], dim=1)
        emit.scatter_(1, tau.unsqueeze(1), Y.unsqueeze(1))
        for i in range(gamma + 1):
            w = act & (i <= tau) & (length < L)
            out[w, length[w]] = emit[w, i]
            # prefix code follows the emitted tokens only (frozen once the sample has L tokens)
            code = torch.where(w & (length < toy.maxlen - gamma), toy.code_add(code, length, emit[:, i]), code)
            length = torch.where(w, length + 1, length)
    return out, tau0


def _chi2(toy, out, L):
    ref = target_joint(toy, L)
    keys = list(ref)
    V = toy.V
    idx = torch.zeros(out.shape[0], dtype=torch.long)
    for i in range(L):
        idx = idx * V + out[:, i]
    cnt = torch.bincount(idx, minlength=V**L).double()
    # keys are in lexicographic order = the same base-V index
    exp = torch.tensor([ref[k] for k in keys]) * out.shape[0]
    return chisquare(cnt.numpy(), exp.numpy())


@pytest.mark.parametrize("rule", ["match", "token", "block"])
@pytest.mark.parametrize("drafts", ["sampled", "argmax"])
@pytest.mark.parametrize("gamma", [3, 5])
def test_mc_chi2(rule, drafts, gamma):
    L = 3
    toy = Toy(V=3, maxlen=L - 1 + gamma + 1, seed=11 + gamma)
    out, _ = _mc_generate(toy, gamma, rule, drafts, S=200_000, L=L, seed=7)
    assert bool((out >= 0).all())
    stat, p = _chi2(toy, out, L)
    assert p > 1e-4, f"{rule}/{drafts}/g{gamma}: chi2 {stat:.1f} p {p:.2e}"


def test_mc_chi2_negative_control():
    L, gamma = 3, 3
    toy = Toy(V=3, maxlen=L - 1 + gamma + 1, seed=14)
    out, _ = _mc_generate(toy, gamma, "broken", "sampled", S=200_000, L=L, seed=7)
    stat, p = _chi2(toy, out, L)
    assert p < 1e-6, f"broken rule not detected: chi2 {stat:.1f} p {p:.2e}"


@pytest.mark.parametrize("gamma", [3, 5])
def test_expected_accept_order(gamma):
    """Sampled drafts, exact over the drafts: E[tau] block >= token >= match; MC mean of tau matches the exact value."""
    toy = Toy(V=3, maxlen=gamma + 2, seed=21 + gamma)
    e = {}
    for rule in ("match", "token", "block"):
        tot = 0.0
        for X in itertools.product(range(3), repeat=gamma):
            codes, qx, Qrows = [0], 1.0, []
            for j, x in enumerate(X):
                qrow = toy.Q[codes[-1]]
                qx *= float(qrow[x])
                Qrows.append(qrow)
                codes.append(toy.code_add(codes[-1], j, x))
            P = torch.stack([toy.P[c] for c in codes]).unsqueeze(0)
            Q = torch.stack(Qrows).unsqueeze(0)
            Xt = torch.tensor([X])
            tl = {
                "match": lambda: sv.tau_law_match(P, Xt),
                "token": lambda: sv.tau_law_token(P, Q, Xt),
                "block": lambda: sv.tau_law_block(P, Q, Xt),
            }[rule]()[0]
            tot += qx * float((tl * torch.arange(gamma + 1)).sum())
        e[rule] = tot
        _, tau0 = _mc_generate(toy, gamma, rule, "sampled", S=100_000, L=1, seed=5)
        mc = float(tau0.double().mean())
        se = float(tau0.double().std()) / (tau0.numel() ** 0.5)
        assert abs(mc - tot) < 5 * se + 1e-9, f"{rule}: MC {mc:.4f} vs exact {tot:.4f} (se {se:.4f})"
    assert e["block"] >= e["token"] - 1e-12 >= e["match"] - 2e-12, e


def test_shared_sampler_law():
    lt = torch.tensor([[3.0, 1.0, 2.0, -1.0]])
    p = sv.shared_sampler_law(lt, temperature=1.0, top_p=1.0)
    assert torch.allclose(p, torch.softmax(lt.to(torch.bfloat16).double(), -1))
    p = sv.shared_sampler_law(lt, temperature=1.0, top_p=0.6)
    assert p[0, 0] == 1.0 and float(p.sum()) == 1.0  # softmax max ~0.66 >= 0.6: nucleus = top-1
