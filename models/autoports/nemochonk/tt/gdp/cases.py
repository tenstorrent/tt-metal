# SPDX-License-Identifier: Apache-2.0
"""CPU fp32 state snapshots and one-step targets for GDP kernel validation."""

import torch
import torch.nn.functional as F


def parameters(w):
    """w reads attention-relative CPU weights. Return 24 DRAM pages, six per rank."""
    taps = [w(c + "_conv1d.weight").reshape(24, -1, 4) for c in "qkv"]
    taps = torch.cat(taps, dim=1).transpose(1, 2).flatten(1)
    gamma = w("o_norm.weight").reshape(24, 64)
    return torch.cat([taps, gamma, w("decay.A_log")[:, None], w("decay.dt_bias")[:, None], torch.zeros(24, 110)], 1)


def state_tiles(state):
    """[rows,heads,128,64] tensor to flat 32x32 pages in Blackhole face order."""
    return state.reshape(-1, 4, 2, 16, 2, 2, 16).permute(0, 1, 4, 2, 5, 3, 6).reshape(-1, 1024)


@torch.inference_mode()
def fixtures(w, inputs, positions, *, endpoints=False):
    """Use true fp32 carry-in, isolating error introduced in a single step."""
    count = max(positions) + 1
    if count > len(inputs):
        raise ValueError("Not enough input rows for selected positions")
    if endpoints and (not isinstance(positions, range) or positions.step != 1):
        raise ValueError("Use a contiguous range for a prefill")
    x = inputs[:count]
    proj = [F.linear(x, w(name + ".weight")) for name in ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")]
    projected = torch.cat([t.view(count, 24, -1) for t in proj], dim=-1)
    projected = F.pad(projected, (0, 12))
    taps = parameters(w)[:, :2816].view(24, 4, 704)
    rate = w("decay.A_log").exp()
    bias = w("decay.dt_bias")
    gamma = w("o_norm.weight").view(24, 64)
    history = torch.zeros(24, 3, 704)
    state = torch.zeros(24, 128, 64)
    result = {}
    for i, p in enumerate(projected):
        window = torch.cat((history, p[:, None, :704]), dim=1)
        q, k, v = F.silu((window * taps).sum(1)).split([128, 384, 192], dim=-1)
        k = k.view(24, 3, 128)
        v = v.view(24, 3, 64)
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        beta = p[:, 704:707].sigmoid()
        a = torch.exp(-rate * F.softplus(p[:, 707] + bias))
        prev = state
        state = state * a[:, None, None]
        for r in range(3):
            delta = v[:, r] - torch.einsum("hk,hkv->hv", k[:, r], state)
            state += torch.einsum("hk,hv,h->hkv", k[:, r], delta, beta[:, r])
        if i in positions:
            z = torch.einsum("hk,hkv->hv", q, state) * (128**-0.5)
            z *= F.silu(p[:, 708:772])
            out = F.rms_norm(z, (64,), None, eps=1e-5) * gamma
            if endpoints:
                if i == positions.start:
                    initial_h, initial_s = history, prev
                result[i] = out
            else:
                result[i] = (p, history, prev, out, window[:, 1:], state)
        history = window[:, 1:]
    if endpoints:
        return projected[positions.start :], initial_h, initial_s, torch.stack(list(result.values())), history, state
    return tuple(torch.stack(items) for items in zip(*(result[pos] for pos in positions)))
