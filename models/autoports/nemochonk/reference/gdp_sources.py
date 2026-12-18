# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Estimate sensitivity to 19-bit FPU sources in 8-token GDP on the CPU.

Fix projected inputs at BF16, using PyTorch for SFPU approximations.
Exclude final BF16 packing to isolate the recurrence.
"""

from functools import cache

import torch
import torch.nn.functional as F
from fp32 import LOCAL, Checkpoint, recurrence, rms, snapshot_path
from gdp_rounding import bf, relative


def narrow(x, nearest=False):
    bits = x.contiguous().view(torch.int32)
    if nearest:
        bits = bits + 4095 + ((bits >> 13) & 1)
    return (bits & -8192).view(torch.float32)


def normalize(x, quant=lambda x: x):
    r = quant(x)
    return r * quant(torch.rsqrt(r.square().sum(-1, keepdim=True) + 1e-6))


def scan(source, gate, gamma, sites, rounded):
    """Round every source except those listed in sites."""

    def at(site, x):
        return x if site in sites else narrow(x, site in rounded)

    q, k, v, logs, beta = source
    n = len(q)
    a = torch.cat((k.flatten(2), q), -1).reshape(n // 8, 8, 24, 4, 128).transpose(1, 2).reshape(-1, 32, 128)
    a = normalize(a, lambda x: at("norm", x))
    if "unit" in rounded:
        a = narrow(a, True)
    if "activation" in rounded:
        gate = narrow(gate, True)
    values = F.pad(v.flatten(2), (0, 64)).reshape(n // 8, 8, 24, 4, 64).transpose(1, 2).reshape(-1, 32, 64)
    scales = F.pad(beta, (0, 1), value=1.0).reshape(n // 8, 8, 24, 4).transpose(1, 2).reshape(-1, 32)
    rates = F.pad(logs[:, :, None], (0, 3)).reshape(n // 8, 8, 24, 4).transpose(1, 2).reshape(-1, 32)
    prefix = at("decay", rates).cumsum(-1)
    lag = (prefix[:, :, None] - prefix[:, None, :]).clamp_max(0).exp()
    decay = prefix[:, -1].exp().reshape(-1, 24, 1, 1)
    lower = torch.arange(32)
    i, j = lower[:, None], lower[None, :]
    g = at("gram", a)
    gram = g @ g.mT
    m = torch.diag_embed(at("gram", scales))
    for width in (1, 2, 4, 8, 16):
        mask = (i // width == j // width + 1) & (i // width % 2 == 1) & (j % 4 != 3)
        masked = at("gram", -gram * mask)
        t = at("gram", m)
        m = t + t @ at("gram", masked @ t)
    if "gram" in rounded:
        m = narrow(m, True)
    p = at("P", m * lag) @ at("V", values)
    w = -(at("W", m) @ at("W", a)) * prefix.exp()[:, :, None]
    key = at("key", a.mT) * lag[:, -1:] * (j % 4 != 3)
    state = torch.zeros(24, 128, 64)
    out = []

    def blocks(x):
        return x.reshape(-1, 24, *x.shape[1:])

    for b, r, k, d in zip(blocks(p), blocks(w), blocks(key), decay):
        corr = b + at("read", r) @ at("read", state)
        state = d * state + at("write", k) @ at("write", corr)
        out.append(-corr[:, 3::4].transpose(0, 1))
    z = at("gate", torch.cat(out)) * at("gate", gate) * (128**-0.5)
    return rms(z, None) * gamma, state


@torch.inference_mode()
def inputs(ckpt, index):
    gold = torch.load(LOCAL / "short" / f"layer_{index:02d}.pt", mmap=True, weights_only=True)
    x = bf(gold["attention_input"])

    @cache
    def weight(name):
        return ckpt(f"layers.{index}.attention." + name)

    def projection(name):
        return bf(F.linear(x, weight("w" + name + ".weight")))

    def conv(name):
        p = projection(name)
        taps = weight(name + "_conv1d.weight")
        y = p * taps[:, 3]
        for lag in (1, 2, 3):
            y[lag:].addcmul_(p[:-lag], taps[:, 3 - lag])
        return F.silu(y)

    q, k, v = conv("q").view(-1, 24, 128), conv("k").view(-1, 24, 3, 128), conv("v").view(-1, 24, 3, 64)
    gate = F.silu(projection("o_gate")).view(-1, 24, 64)
    logs = -weight("decay.A_log").exp() * F.softplus(projection("_decay") + weight("decay.dt_bias"))
    beta = projection("_beta").view(-1, 24, 3).sigmoid()
    gamma = weight("o_norm.weight").view(1, 24, 64)
    return (q, k, v, logs, beta), gate, gamma, gold


@torch.inference_mode()
def audit(ckpt, index):
    source, gate, gamma, _ = inputs(ckpt, index)
    q, k, v, logs, beta = source
    direct, state = recurrence(normalize(q), normalize(k), v, logs.exp(), beta)
    ref = rms(direct * gate * (128**-0.5), None) * gamma
    sites = "norm decay gram P V W key read write gate".split()
    trials = {
        "nearest": sites,
        "unit": ["unit", "gram"],
        "active": ["norm", "unit", "activation", "V"],
        "sources": ["norm", "unit", "gram", "activation", "V", "P"],
    }
    for site in ["all", "none", *trials, *sites, "prepare", "scan"]:
        exact = sites if site == "all" else sites[:7] if site == "prepare" else sites[7:] if site == "scan" else [site]
        z, s = scan(source, gate, gamma, exact, trials.get(site, ()))
        err = relative(z, ref)
        state_err = relative(s, state.mT)
        if site == "all":
            assert max(err, state_err) < 1e-5
        print(f"{index:02d} {site:8} {err:.7f} {state_err:.7f}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    for layer in [0, 32, 34, 70]:
        audit(ckpt, layer)
