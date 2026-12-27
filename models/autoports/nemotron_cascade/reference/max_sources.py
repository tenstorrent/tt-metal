# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Attribute a conditional attention-head discrepancy to earlier K and V rows."""

import argparse
from pathlib import Path

import torch

from .max_context import ATTENTION, Inputs
from .max_key_drift import average, distribution
from .max_later import ROWS, TOTAL, emit
from .max_mamba import rel


def weights(q, k, pos, scale):
    scores = (q @ k.T).mul_(scale)
    scores[:, -ROWS:].masked_fill_(torch.arange(TOTAL - ROWS, TOTAL)[None] > pos[:, None], -torch.inf)
    return distribution(scores)


def replace(indices, p, d, ratio, v, dv, z):
    # Starting from the device distribution d, replace the indicated
    # earlier scores and values with the teacher entries. Multiply new
    # unnormalized terms by Z_teacher / Z_device to share the scale.
    old = d[:, indices].double()
    new = p[:, indices].double() * ratio.double()
    total = 1 + (new - old).sum(1, keepdim=True)
    assert torch.isfinite(total).all() and (total > 0).all()
    return ((z.double() + new @ v[indices].double() - old @ dv[indices].double()) / total).float()


def head(data, i, h):
    layer = data.model.block(i)
    x = data.hidden(i - 1)
    a = layer.mixer
    q = a.q_proj(layer.norm(x)).view(ROWS, 32, 128)[data.rows, h].contiguous()
    k, v = data.teacher_kv(i)
    dk, dv = data.device_kv(i, k, v)
    k, v, dk, dv = (z[:, h // 16].contiguous() for z in (k, v, dk, dv))
    scores = torch.zeros(2, TOTAL, dtype=torch.float64)
    outs, history = [], []
    for start in range(0, len(q), 32):
        sl = slice(start, start + 32)
        p, ref_norm = weights(q[sl], k, data.positions[sl], a.scaling)
        d, obs_norm = weights(q[sl], dk, data.positions[sl], a.scaling)
        target = average(p, v)
        observed = average(d, dv)
        delta = observed - target
        # z_device - z_teacher = sum((d-p) (v-z_teacher)) + sum(d (dv-v)).
        # Project each source term onto the actual difference. The two
        # contributions sum to the squared Euclidean head error.
        center = (delta * target).sum(1, keepdim=True)
        common = delta @ v.T
        scores[0] += ((d - p) * (common - center)).sum(0)
        scores[1] += (d * ((delta @ dv.T) - common)).sum(0)
        outs.append(torch.stack((target, observed, average(d, v), average(p, dv))))
        history.append((ref_norm - obs_norm).exp())
    target, observed, just_k, just_v = torch.cat(outs, 1)
    delta = observed - target
    denom = delta.double().square().sum()
    scores /= denom
    assert abs(scores.sum().item() - 1) < 1e-3
    # A probability shift on unchanged suffix entries is normalization,
    # so identify candidate sources from the actual earlier rows only.
    total = scores.sum(0)
    ranked = total[:-ROWS].topk(128).indices
    bins = total.view(-1, 32768).sum(1)
    repaired = {n: [] for n in (1, 8, 128)}
    for b, start in enumerate(range(0, len(q), 32)):
        sl = slice(start, start + 32)
        p, _ = weights(q[sl], k, data.positions[sl], a.scaling)
        d, _ = weights(q[sl], dk, data.positions[sl], a.scaling)
        for n, parts in repaired.items():
            parts.append(replace(ranked[:n], p, d, history[b], v, dv, observed[sl]))
    # Independently re-evaluate the repaired scores and softmax at the
    # first 32 queries to check the closed-form normalization above.
    k_check, v_check = dk.clone(), dv.clone()
    k_check[ranked], v_check[ranked] = k[ranked], v[ranked]
    checked, _ = weights(q[:32], k_check, data.positions[:32], a.scaling)
    direct = average(checked, v_check)
    check = rel(repaired[128][0] - direct, direct)
    assert check < 1e-5
    picks = ranked[:8]
    emit(
        "sources",
        layer=i,
        head=h,
        rel=rel(delta, target),
        direct_check=check,
        k_only=rel(just_k - target, target),
        v_only=rel(just_v - target, target),
        k_share=float(scores[0].sum()),
        v_share=float(scores[1].sum()),
        suffix=float(total[-ROWS:].sum()),
        by_32k=bins.tolist(),
        top=picks.tolist(),
        contribution=total[picks].tolist(),
        top_k_delta=((dk[picks] - k[picks]).norm(dim=1) / k[picks].norm(dim=1)).tolist(),
        top_v_delta=((dv[picks] - v[picks]).norm(dim=1) / v[picks].norm(dim=1)).tolist(),
        remaining={n: rel(torch.cat(parts) - target, delta) for n, parts in repaired.items()},
    )


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    data = Inputs(a)
    for i, h in a.target:
        assert i in ATTENTION and h in range(32)
        head(data, i, h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("--target", type=int, nargs=2, action="append", required=True, metavar=("LAYER", "HEAD"))
    p.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    run(p.parse_args())
