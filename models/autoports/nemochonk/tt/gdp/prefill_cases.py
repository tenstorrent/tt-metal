# SPDX-License-Identifier: Apache-2.0
"""Eight-token GDP math for independent checks of the parallel transformation."""

import torch
import torch.nn.functional as F

from .cases import parameters


def masks():
    i = torch.arange(32)[:, None]
    j = torch.arange(32)[None]
    return torch.stack(
        [
            -((j < i) & (j % 4 != 3)).float(),
            torch.eye(32),
            (i > j).float(),
            torch.ones(32, 32),
            (j % 4 != 3).float().expand(32, 32),
        ]
    )


def solve_masks():
    i = torch.arange(32)[:, None]
    j = torch.arange(32)[None]
    lower = masks()[0]
    return torch.stack(
        [lower * ((i // width) == (j // width + 1)) * ((i // width % 2) == 1) for width in (1, 2, 4, 8, 16)]
    )


def prepare(w, projected, history):
    """Derive the affine read and state update without using the incoming state."""
    valid = len(projected)
    assert 1 <= valid <= 8
    projected = F.pad(projected, (0, 0, 0, 0, 0, 8 - valid))
    weights = parameters(w)
    window = torch.cat([history.transpose(0, 1), projected[:, :, :704]])
    taps = weights[:, :2816].reshape(24, 4, 704)
    conv = F.silu(sum(window[t : t + 8] * taps[:, t] for t in range(4))).transpose(0, 1)
    conv[:, valid:] = 0
    q, k, v = conv.split([128, 384, 192], -1)
    a = torch.cat([k, q], -1).reshape(24, 32, 128)
    a = a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1.0e-6)
    values = F.pad(v, (0, 64)).reshape(24, 32, 64)
    p = projected.transpose(0, 1)
    beta = F.pad(p[:, :, 704:707].sigmoid(), (0, 1), value=1).reshape(24, 32)
    dt = p[:, :, 707] + w("decay.dt_bias")[:, None]
    logs = -w("decay.A_log").exp()[:, None] * F.softplus(dt)
    logs[:, valid:] = 0
    rates = F.pad(logs[:, :, None], (0, 3)).reshape(24, 32)
    lower, eye, after, ones, mask = masks()
    gram = a @ a.mT
    t = beta[:, :, None] * eye
    for block in solve_masks():
        t += t @ ((gram * block) @ t)
    increment = rates[:, None, :] * ones
    through = increment.tril()
    coeff = ((through @ after).exp() * t) @ values
    memory = -(through @ ones).exp()[:, :, :1] * (t @ a)
    keys = a.mT * (increment @ after).exp()[:, :1] * mask[:1]
    decay = (increment @ ones).exp()[:, :1, :1]
    return coeff, memory, keys, decay


def scan(w, projected, history, state):
    out = []
    for p in projected.split(8):
        b, m, k, d = prepare(w, p, history)
        u = b + m @ state
        state = state * d + k @ u
        z = -u[:, 3::4].transpose(0, 1)[: len(p)] * (128**-0.5) * F.silu(p[:, :, 708:772])
        out.append(F.rms_norm(z, (64,), None, eps=1e-5) * w("o_norm.weight").view(24, 64))
        history = p[-3:, :, :704].transpose(0, 1)
    return torch.cat(out), state
