# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teacher and counterfactual keys for the start of a long trajectory."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .goldens import Checkpoint
from .max_key_drift import SPLIT, TOTAL, WINDOW, emit, load, relative, row_errors
from .streaming import streamed_block

LENGTH = 32768


def early(a, i):
    if i < 5:
        path = a.teacher / "exact" / f"full{i}.pt"
    elif i in (5, 11):
        path = a.teacher / "middle" / f"full{i}.pt"
    else:
        path = a.cache / f"prefix-{i}.pt"
    z = load(path)[:LENGTH]
    assert z.shape == (LENGTH, 2688)
    return z


def prepare(a, model):
    x = early(a, 5).clone()
    for i in range(6, 12):
        layer = model.block(i)
        streamed_block(layer, x)
        assert torch.isfinite(x).all()
        if i == 11:
            y = early(a, i)
            emit("restored", layer=i, mode=layer.block_type, rel=relative(x, y), mismatch=int((x != y).sum()))
            assert relative(x, y) < 1e-5
        else:
            with (a.cache / f"prefix-{i}.pt").open("xb") as f:
                torch.save(x, f)
            emit("saved", layer=i, mode=layer.block_type)
        del layer


# Isolate the heads with extreme FP32 scores and two competing
# teacher maxima in this diagnostic. Neither enters model execution.
HEADS = [17, 22, 23, 24]
PAIR = [20972, 26182]


def observed(a, i):
    x = load(a.observed / f"early-{i}.pt")
    assert x.shape == (LENGTH, 2688)
    return x.float()


def cache_group(data, name):
    table = data["table"].flatten().long()[: TOTAL // 128]
    assert table.shape == (TOTAL // 128,) and len(table.unique()) == len(table)

    def read(key):
        pages = data[key].view(2, -1, 128, 128)[1]
        return pages.index_select(0, table).flatten(0, 1).float()

    z = read(name)
    if name + "_low" in data:
        z.add_(read(name + "_low"))
    assert torch.isfinite(z).all()
    return z


def rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()


def contributions(x, y, w):
    # For s=sqrt(mean(x^2)+eps) and t=sqrt(mean(y^2)+eps),
    # t-s = mean((x+y)*(y-x))/(s+t). Distribute this difference
    # exactly across residual increments through y/t - x/s.
    s, t = rms(x), rms(y)
    a = (x + y) / (s * (s + t) * x.shape[-1])
    z = x @ w.T

    def apply(delta, rows=slice(None)):
        ratio = (a[rows] * delta).sum(-1, keepdim=True)
        return ((delta @ w.T - ratio * z[rows]) / t[rows]).T

    return apply


def local_attention(layer, x, rows):
    a = layer.mixer
    norm = layer.norm(x)
    q = a.q_proj(norm[rows]).reshape(len(rows), 32, 128)
    k = a.k_proj(norm).reshape(LENGTH, 2, 128)
    v = a.v_proj(norm).reshape(LENGTH, 2, 128)
    out = torch.empty_like(q)
    mask = torch.zeros(len(q), LENGTH)
    mask.masked_fill_(torch.arange(LENGTH)[None] > rows[:, None], -torch.inf)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        for h in range(0, 32, 8):
            query = q[:, h : h + 8].transpose(0, 1).unsqueeze(0).contiguous()
            keys, values = (z[:, h // 16].contiguous().expand(1, 8, -1, -1) for z in (k, v))
            z = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask, scale=a.scaling)
            out[:, h : h + 8] = z[0].transpose(0, 1)
    return x[rows] + a.o_proj(out.flatten(1))


def direct(a, i, source):
    truth = early(a, i)[source]
    got = observed(a, i)[source]
    if not i:
        return got.double() - truth.double()
    layer = Checkpoint(a.weights).block(i)
    x = observed(a, i - 1)
    routes = []
    if layer.block_type == "linear_attention":
        pred = streamed_block(layer, x.clone())[source]
    elif layer.block_type == "full_attention":
        pred = local_attention(layer, x, source)
    else:
        assert layer.block_type == "moe"
        observed_input = x[source]
        ref_input = early(a, i - 1)[source]
        pred = layer(observed_input[None])[0]
        ref = layer(ref_input[None])[0]

        def gate(t):
            return layer.mixer.gate(layer.norm(t))[2].sort(-1).values

        routes = source[(gate(observed_input) != gate(ref_input)).any(-1)].tolist()
        emit("expert_replay", layer=i, sparse_error=relative(ref, truth), changed=routes)
    emit(
        "direct",
        layer=i,
        mode=layer.block_type,
        local=relative(got, pred),
        inherited=relative(pred, truth),
        direct_pair=row_errors(got[:2], pred[:2]).tolist(),
        total_pair=row_errors(got[:2], truth[:2]).tolist(),
    )
    return got.double() - pred.double()


def audit(a, model):
    layer = model.block(12)
    attn = layer.mixer
    teacher = load(a.cache / "teacher-12.pt")
    assert teacher["weights"] == str(a.weights.resolve())
    pos = teacher["pos"]
    target = teacher["target"]
    orig = early(a, 11)
    got = observed(a, 11)
    key = attn.k_proj(layer.norm(got)).view(-1, 2, 128)[:, 1]
    if a.early_only:
        # No query or unobserved KV term comes from the device here.
        k = teacher["k"][:, 1].contiguous()
        v = teacher["v"][:, 1]
        k[:LENGTH].copy_(key)
        q = teacher["q"][:, HEADS].flatten(0, 1).double()
    else:
        x1 = load(a.observed / "residual-11.pt")[-WINDOW:][pos - SPLIT].float()
        x2 = load(a.observed / "residual-12.pt")[-WINDOW:][pos - SPLIT].float()
        branch = x2 - x1
        meta = load(a.observed / "attn-12.pt")
        k = cache_group(meta, "k")
        v = cache_group(meta, "v")
        q = attn.q_proj(layer.norm(x1)).view(len(x1), 32, 128)[:, HEADS].flatten(0, 1).double()
    q.mul_(attn.scaling)
    # Keep the tail and all its attention probabilities. Only the
    # first 32768 keys will vary among the counterfactuals below.
    past = q @ k[LENGTH:].double().T
    past[:, -WINDOW:].masked_fill_(
        torch.arange(SPLIT, TOTAL)[None] > pos.repeat_interleave(len(HEADS))[:, None], -torch.inf
    )
    log_mass = past.logsumexp(-1, keepdim=True)
    tail = past.softmax(-1) @ v[LENGTH:].double()
    del past
    val = v[:LENGTH].double()
    proj = attn.o_proj.weight.view(2688, 32, 128)[:, HEADS].double()

    def readout(z):
        part = z.softmax(-1) @ val
        share = (z.logsumexp(-1, keepdim=True) - log_mass).sigmoid()
        combined = torch.lerp(tail, part, share)
        return torch.einsum("phd,ohd->po", combined.view(-1, len(HEADS), 128), proj)

    measured = q @ k[:LENGTH].double().T
    ideal = q @ teacher["k"][:LENGTH, 1].double().T
    base = readout(measured)
    truth = readout(ideal)
    corrected = truth - base
    if a.early_only:
        branch = target.double() - corrected
    corr_energy = corrected.square().sum().clamp_min(1e-24)
    rank = torch.maximum(ideal.softmax(-1), measured.softmax(-1)).amax(0)
    candidates = rank.topk(64).indices.tolist()
    source = torch.tensor(list(dict.fromkeys(PAIR + candidates)))
    emit(
        "focus",
        heads=HEADS,
        positions=pos.tolist(),
        sources=source.tolist(),
        prior_share=float((measured.logsumexp(-1, keepdim=True) - log_mass).sigmoid().min()),
        subset_share=float(measured.softmax(-1)[:, source].sum(-1).min()),
        ideal_subset_share=float(ideal.softmax(-1)[:, source].sum(-1).min()),
        early_only=a.early_only,
        baseline=relative(branch, target),
        fixed=relative(branch.double() + corrected, target),
    )

    def report(label, delta, **kw):
        change = readout(measured - delta) - base
        margins = (delta[:, PAIR[0]] - delta[:, PAIR[1]]).view(-1, len(HEADS))
        emit(
            "component",
            label=label,
            shift=relative(base + change, base),
            branch=relative(branch.double() + change, target),
            along=float((change * corrected).sum() / corr_energy),
            peak=float(delta.abs().max()),
            margin_rms=margins.square().mean(0).sqrt().tolist(),
            margin=margins.tolist(),
            **kw,
        )

    key_label = "projected_k" if a.early_only else "device_k"
    for label, scores in ((key_label, measured), ("teacher_k", ideal)):
        emit(
            "scores",
            label=label,
            margin=(scores[:, PAIR[0]] - scores[:, PAIR[1]]).view(-1, len(HEADS)).tolist(),
            peak=scores.amax(-1).view(-1, len(HEADS)).tolist(),
            winner=scores.argmax(-1).view(-1, len(HEADS)).tolist(),
        )
    report("all", measured - ideal)
    projected = q @ key.double().T
    if not a.early_only:
        report("key_projection", measured - projected, rel=relative(k[:LENGTH], key))
    report("inherited", projected - ideal, rel=relative(key, teacher["k"][:LENGTH, 1]))
    x, y = orig.double(), got.double()
    w = (q @ attn.k_proj.weight[128:].double()) * layer.norm.weight.double()
    conversion = contributions(x, y, w)
    exact_delta = (y @ w.T / rms(y) - x @ w.T / rms(x)).T
    report("fp32_order", projected - ideal - exact_delta)
    previous = torch.zeros_like(x)
    total = torch.zeros_like(measured)
    for i in range(12):
        first = early(a, i)
        second = observed(a, i)
        cumulative = second.double() - first.double()
        part = conversion(cumulative - previous)
        total.add_(part)
        report(f"layer_{i}", part, rel=relative(second, first), pair=row_errors(second[PAIR], first[PAIR]).tolist())
        previous = cumulative
    closure = float((total - exact_delta).abs().max())
    emit("closure", abs_max=closure)
    assert closure < 1.0e-7
    # Direct replays correct one operation on the observed inputs at
    # high-mass sources only. The remaining branch errors stay fixed.
    for i in a.local:
        update = direct(a, i, source)
        part = torch.zeros_like(measured)
        part[:, source] = conversion(update, source)
        report(f"local_{i}", part)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--observed", type=Path)
    p.add_argument(
        "--early-only",
        action="store_true",
        help="Project observed first 32K inputs with FP32 and fix all other quantities at teacher",
    )
    p.add_argument("--local", nargs="*", type=int, choices=range(12), default=[])
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    model = Checkpoint(a.weights)
    if a.observed is None:
        prepare(a, model)
    else:
        audit(a, model)


if __name__ == "__main__":
    main()
