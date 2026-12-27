# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU attribution of million-token attention errors on a fixed KL-ranked cohort."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..tt.max_attention import load, logical
from .goldens import Checkpoint

TOTAL = 1048576
WINDOW = 1024
SPLIT = TOTAL - WINDOW
START = time.monotonic()


def emit(kind, **fields):
    print(
        json.dumps(
            dict(
                kind=kind,
                **fields,
                sec=round(time.monotonic() - START, 2),
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def relative(x, ref):
    return float((x - ref).norm() / ref.norm().clamp_min(1e-20))


def select(gold, sample, count):
    ref = load(gold)
    out = load(sample)
    assert ref["logits"].shape == out.shape == (385, 131072)
    assert torch.equal(ref["positions"], torch.arange(TOTAL - 385, TOTAL))
    chunks = []
    for f, t in zip(ref["logits"].split(16), out.split(16), strict=True):
        p, q = f.double().log_softmax(-1), t.double().log_softmax(-1)
        chunks.append((p.exp() * (p - q)).sum(-1))
    kl = torch.cat(chunks)
    assert torch.isfinite(kl).all() and ref["score_mask"].sum() >= count
    indices = kl.masked_fill(~ref["score_mask"], -torch.inf).topk(count).indices
    positions = ref["positions"][indices]
    emit("sample", positions=positions.tolist(), kl=kl[indices].tolist(), source=str(sample))
    return positions


def project(layer, x):
    a = layer.mixer
    y = layer.norm(x)
    return tuple(op(y).view(len(x), -1, 128) for op in (a.q_proj, a.k_proj, a.v_proj))


def flash(q, k, v, pos, scale):
    out = torch.empty_like(q)
    mask = torch.zeros(len(q), TOTAL)
    mask[:, SPLIT:].masked_fill_(torch.arange(SPLIT, TOTAL)[None] > pos[:, None], -torch.inf)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        for head in range(0, 32, 8):
            g = head // 16
            keys, values = (z[:, g].contiguous().expand(1, 8, -1, -1) for z in (k, v))
            query = q[:, head : head + 8].transpose(0, 1).unsqueeze(0).contiguous()
            result = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask, scale=scale)
            out[:, head : head + 8].copy_(result[0].transpose(0, 1))
    return out


def prepare(a, layer, i, pos):
    source = a.teacher / ("exact" if i == 5 else "middle")
    exact = load(source / f"full{i-1}.pt")
    assert exact.shape == (TOTAL, 2688) and exact.dtype == torch.float32
    assert torch.equal(exact[-16384:], load(source / f"{i-1}.pt"))
    if i == 5:
        k, v = (load(source / f"{what}5.pt") for what in "kv")
    else:
        k = torch.empty(TOTAL, 2, 128)
        v = torch.empty_like(k)
        for start in range(0, TOTAL, 8192):
            sl = slice(start, start + 8192)
            y = layer.norm(exact[sl])
            k[sl].copy_(layer.mixer.k_proj(y).reshape_as(k[sl]))
            v[sl].copy_(layer.mixer.v_proj(y).reshape_as(v[sl]))
    q, check_k, check_v = project(layer, exact[-8192:])
    q = q[pos - TOTAL]
    assert torch.equal(k[-8192:], check_k) and torch.equal(v[-8192:], check_v)
    x = exact[-WINDOW:].clone()
    del exact
    emit("teacher_kv", layer=i, rows=len(k))
    mix = flash(q, k, v, pos, layer.mixer.scaling)
    target = layer.mixer.o_proj(mix.flatten(1))
    if (source / f"{i}.pt").exists():
        saved = load(source / f"{i}.pt")[pos - TOTAL]
        err = relative(target, saved - x[pos - SPLIT])
        assert err < 1e-4
        emit("saved_check", layer=i, branch_error=err)
    data = dict(x=x, q=q, mix=mix, target=target, pos=pos, weights=str(a.weights.resolve()))
    if i != 5:
        data.update(k=k, v=v)
    path = a.cache / f"teacher-{i}.pt"
    with path.open("xb") as stream:
        torch.save(data, stream)
    emit("teacher_saved", layer=i, bytes=path.stat().st_size)


def distribution(scores):
    # Every query has a nonempty prefix and at least one live suffix row.
    # Block the denominator and PV reductions to avoid a length-1M left fold.
    peak = scores.amax(1, keepdim=True)
    weights = (scores - peak).exp_()
    den = weights.unflatten(1, (-1, WINDOW)).sum(-1).sum(-1, keepdim=True)
    return weights.div_(den), den.log() + peak


def average(p, v):
    w = p.unflatten(1, (-1, WINDOW)).transpose(0, 1)
    return torch.bmm(w, v.view(-1, WINDOW, 128)).sum(0)


def combine(prefix, suffix):
    # Normalize prefix and suffix separately, then recover the full softmax.
    first, last = prefix[1], suffix[1]
    return torch.lerp(first, last, (suffix[0] - prefix[0]).sigmoid())


def score(q, k, pos, scale):
    s = (q @ k.T).mul_(scale)
    if len(k) == WINDOW:
        s.masked_fill_(torch.arange(SPLIT, TOTAL)[None] > pos[:, None], -torch.inf)
    else:
        assert len(k) == SPLIT
    return s


def segment(q, k, v, pos, scale):
    p, d = distribution(score(q, k, pos, scale))
    return d, average(p, v)


def localize(i, g, s0, s1, p0, p1, k0, v0, k1, v1, pos):
    # Locate high-leverage prefix sources without examining prompts.
    # Weight the K perturbation by the logit change, and the V
    # perturbation by the value difference. Check their importance
    # with a new softmax after restoring only the selected sources.
    dv = (v1 - v0).norm(dim=1)
    intensity = torch.zeros(SPLIT)
    for b in range(0, len(p1), 8):
        part = slice(b, b + 8)
        a = torch.maximum(p0[part], p1[part])
        delta = (s1[part] - s0[part]).abs()
        intensity = torch.maximum(intensity, (a * delta).amax(0))
    vv = torch.maximum(p1.amax(0), p0.amax(0)) * dv / v0.norm(dim=1).mean().clamp_min(1e-20)
    ranked = torch.maximum(intensity, vv).topk(32).indices
    tv = (p1 - p0).abs().sum(-1) * 0.5
    bad = int(tv.argmax())
    largest = int((p1[bad] - p0[bad]).abs().argmax())
    picked = ranked[:8]
    emit(
        "prior_sources",
        layer=i,
        group=g,
        tv=float(tv[bad]),
        head=16 * g + bad % 16,
        position=int(pos[bad]),
        source=largest,
        p_teacher_k=float(p0[bad, largest]),
        p_device_k=float(p1[bad, largest]),
        ranked=picked.tolist(),
        leverage_k=intensity[picked].tolist(),
        leverage_v=vv[picked].tolist(),
        k_rel=row_errors(k1[picked], k0[picked]).tolist(),
        v_rel=row_errors(v1[picked], v0[picked]).tolist(),
    )
    fixed = {}
    original = v1[ranked].clone()
    try:
        for n in (1, 32):
            take = ranked[:n]
            s1[:, take] = s0[:, take]
            v1[take] = v0[take]
            p, d = distribution(s1)
            fixed[f"repair_{n}"] = (d, average(p, v1))
            del p
    finally:
        v1[ranked] = original
    return fixed


def group(i, g, pos, q0, q1, k0, v0, k1, v1, kr, vr, scale):
    # Each group has sixteen query heads and one shared key/value stream.
    rows = pos.repeat_interleave(16)
    k0, ks = k0[:SPLIT], k0[SPLIT:]
    v0, vs = v0[:SPLIT], v0[SPLIT:]
    k1, kt = k1[:SPLIT], k1[SPLIT:]
    v1, vt = v1[:SPLIT], v1[SPLIT:]
    emit(
        "projection",
        layer=i,
        group=g,
        prefix_k=relative(k1, k0),
        prefix_v=relative(v1, v0),
        suffix_k=relative(kt, ks),
        suffix_v=relative(vt, vs),
        local_k=relative(kt, kr),
        local_v=relative(vt, vr),
        inherited_k=relative(kr, ks),
        inherited_v=relative(vr, vs),
        inherited_q=relative(q1, q0),
    )
    # 'observed' means recompute Q in FP32 on the captured input.
    # 'K' means replace K with the device stream and keep teacher V.
    # The 'repair' arms instead begin with both device streams.
    out = {}
    for name, query in (("exact", q0), ("observed", q1)):
        s0 = score(query, k0, rows, scale)
        p0, d0 = distribution(s0)
        pref0 = d0, average(p0, v0)
        pref_v = d0, average(p0, v1)
        s1 = score(query, k1, rows, scale)
        p1, d1 = distribution(s1)
        pref1 = d1, average(p1, v1)
        pref_k = d1, average(p1, v0)
        suffix0 = segment(query, ks, vs, rows, scale)
        suffix1 = segment(query, kt, vt, rows, scale)
        for label, prefix, suffix in (
            ("none", pref0, suffix0),
            ("K", pref_k, segment(query, kt, vs, rows, scale)),
            ("V", pref_v, segment(query, ks, vt, rows, scale)),
            ("KV", pref1, suffix1),
        ):
            out[f"{name}_q_{label}"] = combine(prefix, suffix)
        if name == "observed":
            out["repair_prior_KV"] = combine(pref0, suffix1)
            out["repair_prior_K"] = combine(pref_v, suffix1)
            out["repair_prior_V"] = combine(pref_k, suffix1)
            out["repair_suffix_KV"] = combine(pref1, suffix0)
            out["repair_local_projection"] = combine(pref1, segment(query, kr, vr, rows, scale))
            for label, part in localize(i, g, s0, s1, p0, p1, k0, v0, k1, v1, rows).items():
                out[label] = combine(part, suffix1)
            emit("prior_mass", layer=i, group=g, observed=(d1 - suffix1[0]).sigmoid().view(-1, 16).mean(0).tolist())
        del s0, p0, s1, p1
    return out


def row_errors(x, ref):
    return (x - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-20)


def diagnostics(layer, i, mixes, target, branch, actual, exact, observed, pos):
    o = layer.mixer.o_proj
    ref = mixes["exact_q_none"]
    full = mixes["observed_q_KV"]
    residual = branch - target
    replay = o(full.flatten(1))
    err2 = residual.square().sum().clamp_min(1e-20)
    pred = {"device": branch}
    pred.update({key: o(m.flatten(1)) for key, m in mixes.items()})
    # Keep non-cache error unchanged by adding the CPU intervention
    # delta to the actual device branch. These are conditional effects,
    # not new device measurements or end-to-end accuracy estimates.
    pred["repair_Q"] = branch - replay + pred["exact_q_KV"]
    for key in list(mixes):
        if key.startswith("repair_"):
            pred[f"device_{key}"] = branch - replay + pred[key]
    pred["repair_KV"] = branch - replay + pred["observed_q_none"]
    pred["repair_K"] = branch - replay + pred["observed_q_V"]
    pred["repair_V"] = branch - replay + pred["observed_q_K"]
    pred["local_math_only"] = branch - replay + target
    assert relative(pred["exact_q_none"], target) < 5e-5
    emit(
        "branch",
        layer=i,
        input=relative(observed, exact),
        residual=relative(actual, exact + target),
        metrics={
            name: dict(
                error=relative(x, target),
                along=float(((x - target) * residual).sum() / err2),
                per_row=row_errors(x, target).tolist(),
            )
            for name, x in pred.items()
        },
    )
    basis = o.weight.view(2688, 32, 128)
    for label, delta in {
        "query": full - mixes["exact_q_KV"],
        "keys": full - mixes["observed_q_V"],
        "values": full - mixes["observed_q_K"],
        "prior": full - mixes["repair_prior_KV"],
        "projection": full - mixes["repair_local_projection"],
        "total": full - ref,
    }.items():
        projected = torch.einsum("phd,ohd->pho", delta, basis)
        per_head = projected.square().sum((0, 2)).sqrt() / target.norm()
        energy = (projected * residual[:, None]).sum((0, 2)) / err2
        per_group = projected.unflatten(1, (2, 16)).sum(2)
        first = int(per_head.argmax())
        query = int(projected[:, first].norm(dim=-1).argmax())
        emit(
            "heads",
            layer=i,
            label=label,
            norm=per_head.tolist(),
            along=energy.tolist(),
            group_norm=(per_group.square().sum((0, 2)).sqrt() / target.norm()).tolist(),
            group_along=((per_group * residual[:, None]).sum((0, 2)) / err2).tolist(),
            worst=first,
            position=int(pos[query]),
        )


def audit(a, layer, i, pos):
    gold = load(a.cache / f"teacher-{i}.pt")
    assert torch.equal(gold["pos"], pos) and gold["weights"] == str(a.weights.resolve())
    x = gold["x"]
    if i == 5:
        k, v = (load(a.teacher / "exact" / f"{name}5.pt") for name in "kv")
    else:
        k, v = gold["k"], gold["v"]
    data = load(a.observed / f"attn-{i}.pt")
    assert data["start"] <= SPLIT
    before = load(a.observed / f"residual-{i-1}.pt")[-WINDOW:].float()
    actual = load(a.observed / f"residual-{i}.pt")[-WINDOW:].float()
    assert x.shape == before.shape == actual.shape == (WINDOW, 2688)
    idx = pos - SPLIT
    local_q, kr, vr = project(layer, before)
    table = data["table"].long().flatten()[: TOTAL // 128]
    assert len(table) == TOTAL // 128

    def read(what):
        z = logical(data[what], table).float()
        if what + "_low" in data:
            z.add_(logical(data[what + "_low"], table).float())
        return z

    kd, vd = read("k"), read("v")
    q0, q1 = gold["q"], local_q[idx]
    assert torch.isfinite(q1).all()
    by_group = []
    for g in range(2):
        sel = slice(g * 16, (g + 1) * 16)
        qs = [query[:, sel].reshape(-1, 128) for query in (q0, q1)]
        by_group.append(
            group(
                i,
                g,
                pos,
                *qs,
                k[:, g].contiguous(),
                v[:, g].contiguous(),
                kd[g],
                vd[g],
                kr[:, g],
                vr[:, g],
                layer.mixer.scaling,
            )
        )
    mixes = {label: torch.cat([r[label].view(len(idx), 16, 128) for r in by_group], dim=1) for label in by_group[0]}
    branch = actual[idx] - before[idx]
    diagnostics(layer, i, mixes, gold["target"], branch, actual[idx], x[idx], before[idx], pos)
    # Prefill retained projected Q and mixed activations. Decode exposed
    # neither, so the other rows use a query reprojected from the observed input.
    boundary = pos - data["start"]
    which = boundary < data["qkv"].shape[1]
    if which.any():
        take = boundary[which]

        def join(name):
            return data[name][:, take, :1024].transpose(0, 1).reshape(-1, 32, 128).float()

        qq, mm = join("qkv"), join("mixed")
        calc = flash(qq, kd.transpose(0, 1), vd.transpose(0, 1), pos[which], layer.mixer.scaling)

        def out(m):
            return layer.mixer.o_proj(m.flatten(1))

        proxy = out(mixes["observed_q_KV"][which])
        target = gold["target"][which]
        basis = layer.mixer.o_proj.weight.view(2688, 32, 128)

        def head_effect(delta):
            grouped = torch.einsum("phd,ohd->pho", delta, basis)
            return (grouped.square().sum((0, 2)).sqrt() / target.norm()).tolist()

        emit(
            "boundary_heads",
            layer=i,
            positions=pos[which].tolist(),
            q=head_effect(calc - mixes["observed_q_KV"][which]),
            sdpa=head_effect(mm - calc),
        )
        emit(
            "boundary",
            layer=i,
            positions=pos[which].tolist(),
            query=relative(qq, q1[which]),
            sdpa=relative(mm, calc),
            total=relative(branch[which], target),
            prior=relative(proxy, target),
            query_effect=relative(out(calc), proxy),
            sdpa_effect=relative(out(mm), out(calc)),
            post=relative(branch[which], out(mm)),
        )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("teacher", type=Path, help="Directory containing exact/full4.pt and middle/full11.pt")
    p.add_argument("sample", type=Path, help="Original teacher-forced logits for ranking rows")
    p.add_argument("cache", type=Path)
    p.add_argument("--observed", type=Path, help="Read device capture. Omit to prepare teacher tensors first.")
    p.add_argument("--layers", nargs="+", type=int, choices=[5, 12], default=[5, 12])
    p.add_argument("--count", type=int, default=12)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    a.cache.mkdir(exist_ok=True)
    pos = select(a.teacher.parent / "max.pt", a.sample, a.count)
    model = Checkpoint(a.weights)
    for i in a.layers:
        if a.observed is None:
            prepare(a, model.block(i), i, pos)
        else:
            audit(a, model.block(i), i, pos)


if __name__ == "__main__":
    main()
