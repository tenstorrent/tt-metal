# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cross-check large residual changes at the sources of the first two attention blocks."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .face_alignment import errors, exponent, truncate
from .goldens import Checkpoint
from .max_key_drift import emit, load, relative, row_errors
from .max_key_prefix import HEADS, LENGTH, PAIR, early, observed
from .scan_control import split
from .streaming import streamed_block


def gate(a, model, i):
    """Contrast exact router choices on teacher and observed inputs across all rows."""
    prefix = f"backbone.layers.{i}."
    gain = model.weight(prefix + "norm.weight")
    w = model.weight(prefix + "mixer.gate.weight")
    bias = model.weight(prefix + "mixer.gate.e_score_correction_bias")

    def scores(x):
        return (F.rms_norm(x, (2688,), gain, 1e-5) @ w.T).sigmoid() + bias

    def choose(s):
        return s.topk(6).indices.sort(1).values

    changed = (choose(scores(early(a, i - 1))) != choose(scores(observed(a, i - 1)))).any(1)
    high = row_errors(observed(a, i), early(a, i)) > 0.005
    prior = row_errors(observed(a, i - 1), early(a, i - 1)) > 0.005
    fresh = high & ~prior
    emit("routes", layer=i, changed=int(changed.sum()), fresh=int(fresh.sum()), common=int((fresh & changed).sum()))
    return changed, fresh


def paired(x, w, clip):
    """Estimated high and low phase alignment. Lower phase shifts are inferred."""
    parts = split(x, 6, True)
    weights = split(w, 4, clip)
    y = sum(parts) @ sum(weights).T
    for v in weights:
        operand = v.unflatten(1, (-1, 8))
        e = exponent(operand)
        high = truncate(operand, e, 4)
        for x1 in parts:
            y += errors(x1.unflatten(1, (-1, 8)), (e, high, operand - high)).sum(0)
    return y


def screen(a, model, i, *, fraction=1.0, plans=None):
    """Screen all near ties at a fixed tolerance in the observed hidden inputs."""
    prefix = f"backbone.layers.{i}."
    gain = model.weight(prefix + "norm.weight")
    w = model.weight(prefix + "mixer.gate.weight")
    bias = model.weight(prefix + "mixer.gate.e_score_correction_bias")

    def norm(z):
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1.0e-5) * gain

    hidden = observed(a, i - 1)
    if fraction != 1.0:
        hidden = torch.lerp(early(a, i - 1), hidden, fraction)
    x = norm(hidden)
    ref = norm(early(a, i - 1))
    exact = ((ref @ w.T).sigmoid() + bias).topk(6).indices.sort(1).values
    logits = x @ w.T
    scores = logits.sigmoid() + bias
    fixed = scores.topk(6).indices.sort(1).values
    values = scores.topk(7).values
    # Hold far-away scores at FP32. Vary every expert within 1e-4
    # of sixth place, a gap several times the observed swap margins.
    rows = ((values[:, 5] - values[:, 6]) <= 1e-4).nonzero().flatten()
    expected = exact[rows]
    inherited = fixed[rows]
    z = x[rows]
    qi, wi = ((scores[rows] - values[rows, 5:6]).abs() <= 1e-4).nonzero(as_tuple=True)
    emit(
        "population",
        layer=i,
        rows=len(rows),
        candidates=len(qi),
        total_changed=int((exact != fixed).any(1).sum()),
        inherited_changed=int((expected != inherited).any(1).sum()),
        bias_range=[float(bias.min()), float(bias.max())],
    )

    def evaluate(tag, raw):
        s = raw.sigmoid()
        b = (bias.double() * 2**24).trunc()
        truncated = (s.double() * 2**24).trunc() + b
        for label, u in (
            ("Q24", truncated),
            ("Q24_nearest", (s.double() * 2**24).round() + b),
            ("Q24_then_FP32", truncated.float()),
            ("FP32", s + bias),
            ("torch_topk", s + bias),
        ):
            # The packed rank key resolves ties toward lower expert IDs.
            ids = u.argsort(dim=1, descending=True, stable=True)[:, :6].sort(1).values
            if label == "torch_topk":
                ids = u.topk(6).indices.sort(1).values
            mismatch = (ids != expected).any(-1)
            if (
                plans is not None
                and tag in ("fp32", "b6_clip1", "extra_residual", "grid3")
                and label in ("Q24", "FP32", "torch_topk")
            ):
                plans.append(
                    (
                        dict(fraction=fraction, variant=tag, order=label),
                        [(r, tuple(p)) for r, p in zip(rows[mismatch].tolist(), ids[mismatch].tolist(), strict=True)],
                    )
                )
            local = (ids != inherited).any(-1)
            emit(
                "screen",
                layer=i,
                variant=tag,
                order=label,
                misses=int(mismatch.sum()),
                local=int(local.sum()),
                positions=rows[mismatch].tolist(),
            )

    evaluate("fp32", logits[rows])
    settings = [(6, False, ""), (6, True, ""), (5, True, "")]
    if plans is not None:
        settings.extend([(6, True, "extra_residual"), (6, True, "grid3")])
    for bits, clip, extra in settings:
        parts = split(z, bits, True)
        weights = split(w, 4, clip)
        if extra == "extra_residual":
            parts = (*parts, (z - sum(parts)).bfloat16().float())
        elif extra == "grid3":
            parts = (parts[0], *split(z - parts[0], 6, True))
            weights = (weights[0], *split(w - weights[0], 4, True))
        y = sum(parts) @ sum(weights).T
        for r, col in zip(qi.split(128), wi.split(128), strict=True):
            for v in weights:
                operand = v[col].unflatten(-1, (-1, 8))
                e = exponent(operand)
                high = truncate(operand, e, 4)
                for x1 in parts:
                    # One gate logit for each paired activation/weight row.
                    change = errors(x1[r].unflatten(-1, (-1, 8))[None], (e, high, operand - high))
                    y[r, col] += change.sum(0).flatten()
        out = logits[rows].clone()
        out[qi, wi] = y[qi, wi]
        emit(
            "peak",
            layer=i,
            bits=bits,
            clip=clip,
            score_change=float((out.sigmoid() - logits[rows].sigmoid()).abs().max()),
        )
        evaluate(extra or f"b{bits}_clip{int(clip)}", out)


def sensitivity(a, model):
    """Estimate route-only error under hypothetical layer-0 residual corrections."""
    plans = []
    for fraction in (1.0, 0.5, 0.25, 0.0):
        screen(a, model, 1, fraction=fraction, plans=plans)
    # Force each distinct changed expert set on the original inputs.
    # Keep activations, sigmoid, weights and the shared FFN at FP32.
    sets = list(dict.fromkeys(item for _, items in plans for item in items))
    layer = model.block(1)
    x = early(a, 0)
    ref = early(a, 1)
    rows = torch.tensor([r for r, _ in sets], dtype=torch.long)
    picks = torch.tensor([p for _, p in sets], dtype=torch.long)
    errors = {}
    if len(sets):

        def hook(module, args, result):
            logits, _, _ = result
            values = logits.sigmoid().gather(1, picks)
            weights = values / values.sum(1, keepdim=True) * module.routed_scaling_factor
            return logits, weights, picks

        with layer.mixer.gate.register_forward_hook(hook):
            pred = layer(x[rows][None])[0]
        energy = (pred - ref[rows]).square().sum(-1) / ref.square().sum()
        errors = dict(zip(sets, energy.tolist(), strict=True))
    for config, items in plans:
        loss = sum(errors[s] for s in items) ** 0.5
        emit("route_energy", **config, swaps=len(items), rel=loss, affected=[s[0] for s in items])


def swaps(a, model, rows):
    """Infer whether a single swap matches each observed residual. TT did not log the route."""
    layer = model.block(1)
    g = layer.mixer.gate
    x = early(a, 0)
    inp = observed(a, 0)
    tt = observed(a, 1)[rows]

    def scores(x):
        logits, _, _ = g(layer.norm(x))
        return (logits.sigmoid() + g.e_score_correction_bias).topk(7)

    t, ri = scores(x)
    v, xi = scores(inp)
    out = layer(inp[rows][None])[0]

    def hook(m, args, res):
        logits, _, _ = res
        picks = xi[rows][:, [0, 1, 2, 3, 4, 6]]
        val = logits.sigmoid().gather(-1, picks)
        return logits, (val / (val.sum(-1, keepdim=True) + 1.0e-20)) * g.routed_scaling_factor, picks

    with g.register_forward_hook(hook):
        other = layer(inp[rows][None])[0]

    def margin(y):
        scores = (y.sigmoid().double() + g.e_score_correction_bias).gather(1, xi[rows, -2:])
        return (scores[:, 0] - scores[:, 1]).tolist()

    z = layer.norm(inp)[rows]
    emit(
        "single_swap",
        positions=rows.tolist(),
        teacher=ri[rows, -2:].tolist(),
        prior=xi[rows, -2:].tolist(),
        original=row_errors(tt, out).tolist(),
        swapped=row_errors(tt, other).tolist(),
        teacher_gap=(t[rows, -2] - t[rows, -1]).tolist(),
        prior_gap=(v[rows, -2] - v[rows, -1]).tolist(),
        prior_wide=margin(z @ g.weight.T),
        paired=margin(paired(z, g.weight, False)),
        clipped=margin(paired(z, g.weight, True)),
    )


def mix(layer, x, src):
    y = layer.norm(x)
    return tuple(
        op(z).reshape(len(z), -1, 128)
        for op, z in [(layer.mixer.q_proj, y[src]), (layer.mixer.k_proj, y), (layer.mixer.v_proj, y)]
    )


def contexts(a, model, g1, g3):
    layer = model.block(5)
    src = torch.tensor(PAIR)
    p = early(a, 4)
    r = observed(a, 4)
    target = (early(a, 5) - p)[src]
    actual = (observed(a, 5) - r)[src]
    delta = actual - target
    basis = layer.mixer.o_proj.weight.view(2688, 32, 128)
    w = (delta @ layer.mixer.o_proj.weight).view(-1, 32, 128) / delta.square().sum(-1)[:, None, None]
    q0, k0, v0 = mix(layer, p, src)
    q1, k1, v1 = mix(layer, r, src)

    def att(q, k):
        z = torch.einsum("pghd,tgd->pght", q.view(-1, 2, 16, 128).double(), k.double()) * layer.mixer.scaling
        z.masked_fill_(torch.arange(LENGTH)[None, None, None] > src[:, None, None, None], -torch.inf)
        return z.softmax(-1)

    def val(prob, v):
        return torch.einsum("pght,tgd->pghd", prob, v.double()).flatten(1, 2)

    def out(y):
        return torch.einsum("phd,ohd->po", y, basis.double())

    def stat(key, got):
        emit(
            key,
            rel=row_errors(got, target).tolist(),
            left=row_errors(got, actual).tolist(),
            along=((got - target) * delta).sum(-1).div(delta.square().sum(-1)).tolist(),
        )

    p0 = att(q0, k0)
    pq = att(q1, k0)
    pk = att(q0, k1)
    pall = att(q1, k1)
    stat("device", actual)
    for name, prob, v in [
        ("teacher", p0, v0),
        ("Q", pq, v0),
        ("K", pk, v0),
        ("V", p0, v1),
        ("KV", pk, v1),
        ("QKV", pall, v1),
    ]:
        stat(name, out(val(prob, v)))
    m = val(pall, v1)
    b = val(pq, v0)
    y = out(m)

    # Center K contributions at the original head output so a changed
    # normalizer does not attribute every other row to a single perturbation.
    def dot(x):
        return torch.einsum("pghd,tgd->pght", w.view(-1, 2, 16, 128).double(), x.double())

    vk = dot(v0) - (b * w).sum(-1).view(-1, 2, 16, 1)
    key = ((pall - pq) * vk).sum((1, 2))
    value = (pall * dot(v1 - v0)).sum((1, 2))
    torch.testing.assert_close(
        (key + value).sum(1), ((y - out(b)) * delta).sum(1) / delta.square().sum(1), rtol=1e-4, atol=1e-6
    )
    for label, z in [("K", key), ("V", value), ("KV", key + value)]:
        for j in range(2):
            top = z[j].abs().topk(6).indices
            emit(
                "source_" + label,
                pos=PAIR[j],
                total=float(z[j].sum()),
                row=top.tolist(),
                along=z[j, top].tolist(),
                route1=g1[0][top].tolist(),
                route3=g3[0][top].tolist(),
                residuals=[row_errors(observed(a, l)[top], early(a, l)[top]).tolist() for l in range(5)],
            )
    for label, which in [
        ("gate1", g1[0]),
        ("gate3", g3[0]),
        ("fresh1", g1[1]),
        ("fresh3", g3[1]),
        ("both", g1[1] | g3[1]),
        ("all", torch.ones(LENGTH, dtype=torch.bool)),
    ]:
        k = k1.clone()
        v = v1.clone()
        k[which] = k0[which]
        v[which] = v0[which]
        stat("fix_" + label, actual.double() + out(val(att(q1, k), v)) - y)


def continue_from(a, model):
    layer = model.block(12)
    saved = load(a.cache / "teacher-12.pt")
    q = saved["q"][:, HEADS].flatten(0, 1).double() * layer.mixer.scaling
    v = saved["v"][:LENGTH, 1].double()
    w = layer.mixer.o_proj.weight.view(2688, 32, 128)[:, HEADS].double()

    def apply(k):
        s = q @ k.double().T
        return torch.einsum("phd,ohd->po", (s.softmax(-1) @ v).view(-1, 4, 128), w), s

    # Conditional readout on the first 32768 keys. max_key_prefix reports
    # the fraction of all causal probability contained in this segment.
    y0, s0 = apply(saved["k"][:LENGTH, 1])

    def stats(name, x):
        k = layer.mixer.k_proj(layer.norm(x)).view(LENGTH, 2, 128)[:, 1]
        y, s = apply(k)
        margins = (s - s0)[:, PAIR[0]] - (s - s0)[:, PAIR[1]]
        emit(
            name,
            branch=float((y - y0).norm() / saved["target"].norm()),
            margin_rms=margins.view(-1, 4).square().mean(0).sqrt().tolist(),
        )

    stats("device", observed(a, 11))
    for start in a.resume:
        x = observed(a, start).clone()
        for j in range(start + 1, 12):
            block = Checkpoint(a.weights).block(j)
            streamed_block(block, x)
            emit(
                "layer",
                source=start,
                layer=j,
                rel=relative(x, early(a, j)),
                pair=row_errors(x[PAIR], early(a, j)[PAIR]).tolist(),
            )
            del block
        stats(f"from_{start}", x)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("observed", type=Path)
    p.add_argument("--resume", nargs="*", type=int, choices=range(5, 11))
    p.add_argument("--sensitivity", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    model = Checkpoint(a.weights)
    assert model.config.n_group == 1 and model.config.num_experts_per_tok == 6
    if a.sensitivity:
        sensitivity(a, model)
    elif a.resume:
        continue_from(a, model)
    else:
        g1 = gate(a, model, 1)
        g3 = gate(a, model, 3)
        contexts(a, model, g1, g3)
        swaps(a, model, g1[1].nonzero().flatten())
        for i in (1, 3, 6):
            screen(a, model, i)


if __name__ == "__main__":
    main()
