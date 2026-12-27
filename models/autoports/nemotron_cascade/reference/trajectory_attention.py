# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Factor the earliest high-error attention layers using exact teacher histories and observed device suffixes."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import linear, rms_norm

from ..tt.max_attention import load, logical, weights


def rel(x, y):
    return ((x - y).norm(dim=-1) / y.norm(dim=-1)).tolist()


@torch.inference_mode()
def run(a, i, idx):
    exact = load(a.teacher / f"{i-1}.pt")
    post = load(a.teacher / f"{i}.pt")
    before = load(a.observed / f"residual-{i-1}.pt")
    actual = load(a.observed / f"residual-{i}.pt")
    orig = load(a.observed / f"attn-{i}.pt")
    start = orig["start"]
    local = idx - start
    assert start >= 0 and local.min() >= 0 and len(exact) == a.length
    assert exact.shape == post.shape == (a.length, 2688)
    assert actual.shape == before.shape == (a.length - start, 2688)
    table = orig["table"].long()
    k, v = [logical(orig[n], table).float() for n in ("k", "v")]
    if "k_low" in orig:
        k += logical(orig["k_low"], table).float()
    if "v_low" in orig:
        assert "k_low" in orig
        v += logical(orig["v_low"], table).float()
    assert k.shape == v.shape == (2, a.length, 128)
    gain, qw, kw, vw, ow = weights(a.weights, i)

    def bf(x):
        return x.bfloat16().float()

    def project(x, rows, rounded=False):
        y = rms_norm(x, (2688,), gain, 1e-5)
        if rounded:
            y = bf(y)
        q = linear(y[rows], qw).view(-1, 32, 128)
        k, v = [linear(y, w).view(-1, 2, 128).transpose(0, 1) for w in (kw, vw)]
        if rounded:
            return bf(q), bf(k), bf(v)
        return q, k, v

    def mix(q, k, v):
        q = q.reshape(len(idx), 2, 16, 128)
        scores = torch.einsum("pghd,gtd->pght", q, k) * (128**-0.5)
        mask = torch.arange(len(exact))[None, :] > idx[:, None]
        prob = scores.masked_fill(mask[:, None, None, :], -torch.inf).softmax(-1)
        m = torch.einsum("pght,gtd->pghd", prob, v)
        return linear(m.flatten(1), ow), prob

    q0, k0, v0 = project(exact, idx)
    q1, k1, v1 = project(before, local)
    qr, kr, vr = project(before, local, True)
    update, ideal = mix(q0, k0, v0)
    target = post[idx] - exact[idx]
    assert max(rel(update, target)) < 0.001
    print(
        json.dumps(
            dict(
                layer=i,
                variant="device",
                error=rel(actual[local] - before[local], target),
                teacher_replay=rel(update, target),
                residual=rel(actual[local], post[idx]),
            )
        ),
        flush=True,
    )
    # With a partial capture we know the input to every suffix query,
    # and the actual cache everywhere. The exact projection of device
    # residuals is known only on the observed suffix.
    parts = [
        ("prior-Q", q1, k0, v0),
        ("prior-Q-and-actual-K", q1, k, v0),
        ("prior-Q-and-actual-V", q1, k0, v),
        ("bf16-prior-Q", bf(q1), k, v),
        ("rounded-exact-KV", q0, bf(k0), bf(v0)),
        ("actual-K", q0, k, v0),
        ("actual-V", q0, k0, v),
        ("actual-KV", q1, k, v),
        ("device-KV-rounded-Q", qr, k, v),
    ]
    if not start:
        parts += [
            ("inherited", q1, k1, v1),
            ("prior-KV", q0, k1, v1),
            ("rounded-prior-KV", q1, bf(k1), bf(v1)),
            ("rounded-Q", qr, k1, v1),
            ("rounded-all", qr, kr, vr),
        ]
    else:

        def restore(cache, corrected):
            return torch.cat((cache[:, :start], corrected), dim=1)

        parts += [
            ("prior-Q-suffix-corrected", q1, restore(k, k1), restore(v, v1)),
            ("prior-Q-prefix-corrected", q1, restore(k0, k[:, start:]), restore(v0, v[:, start:])),
        ]
    for label, qq, kk, vv in parts:
        y, p = mix(qq, kk, vv)
        l1 = (p - ideal).abs()
        head = l1.sum(-1).flatten(1).argmax(-1)
        largest = l1.flatten(1, 2)[torch.arange(len(idx)), head].argmax(-1)
        print(
            json.dumps(
                dict(
                    layer=i,
                    variant=label,
                    error=rel(y, target),
                    tv=l1.sum(-1).flatten(1).max(1).values.div(2).tolist(),
                    head=head.tolist(),
                    source=largest.tolist(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("observed", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[5, 12, 19])
    p.add_argument("--fixture", choices=["agent", "long"], default="agent")
    args = p.parse_args()
    torch.set_num_threads(2)
    z = load(args.teacher / "verified.pt")
    t = load(args.observed / "observed.pt")
    g = load(args.teacher.parent / f"{args.fixture}.pt")
    args.length = len(g["tokens"])
    torch.testing.assert_close(z, g["logits"], rtol=0, atol=0)
    kl = (z.softmax(-1) * (z.log_softmax(-1) - t.log_softmax(-1))).sum(-1)
    kl.masked_fill_(~g["score_mask"], 0)
    top = g["positions"][kl.topk(12).indices]
    print(json.dumps(dict(positions=top.tolist())), flush=True)
    for layer in args.layers:
        run(args, layer, top)
