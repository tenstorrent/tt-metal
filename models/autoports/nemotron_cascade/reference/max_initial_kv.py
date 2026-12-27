# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Restore the same first 32768 KV rows in all six attention layers."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..tt.max_attention import logical
from .compare import compare
from .goldens import Checkpoint
from .max_mamba import propagate, rel
from .max_reconstruct import attention, load
from .streaming import streamed_block

N = 32768
ATTENTION = (5, 12, 19, 26, 33, 42)
TOTAL = 1048576
ROWS = 1024
BEGIN = time.monotonic()


def emit(event, **info):
    print(
        json.dumps(
            dict(
                event=event,
                **info,
                seconds=time.monotonic() - BEGIN,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            )
        ),
        flush=True,
    )


def store(root, stem, payload):
    path = root / f"{stem}.pt"
    with path.open("xb") as f:
        torch.save(payload, f)


def prior(a, i):
    if i == 5:
        z = {name: load(a.teacher / "exact" / f"{name}5.pt") for name in ("k", "v")}
    elif i == 12:
        z = load(a.teacher / "suf52" / "teacher-12.pt")
        assert z["weights"] == str(a.weights.resolve())
        assert torch.equal(z["x"], load(a.teacher / "middle" / "11.pt")[-ROWS:])
    else:
        z = load(a.output / f"initial-{i}.pt")
        assert z["weights"] == str(a.weights.resolve()) and z["layer"] == i
    pair = {name: z[name][:N] for name in ("k", "v")}
    for t in pair.values():
        assert t.dtype == torch.float32 and t.shape == (N, 2, 128) and torch.isfinite(t).all()
    return pair


@torch.inference_mode()
def prepare(a):
    model = Checkpoint(a.weights)
    assert tuple(i for i, kind in enumerate(model.config.layers_block_type) if kind == "full_attention") == ATTENTION
    x = load(a.teacher / "middle" / "full11.pt")[:N].clone()
    assert x.shape == (N, 2688) and x.dtype == torch.float32 and torch.isfinite(x).all()
    for i in range(12, 43):
        kind = model.config.layers_block_type[i]
        layer = Checkpoint(a.weights).block(i)
        if i in ATTENTION:
            y = layer.norm(x)
            pair = {name: getattr(layer.mixer, f"{name}_proj")(y).view(N, 2, 128).contiguous() for name in ("k", "v")}
            del y
            if i == 12:
                ref = prior(a, 12)
                for name, t in pair.items():
                    delta = (t - ref[name]).norm() / ref[name].norm()
                    assert delta < 1e-5
                    emit("initial-check", layer=i, component=name, error=float(delta))
            else:
                assert all(torch.isfinite(t).all() for t in pair.values())
                store(a.output, f"initial-{i}", dict(weights=str(a.weights.resolve()), layer=i, **pair))
                emit("initial-saved", layer=i, count=N)
            del pair
            if i == 42:
                break
        # The network is causal. Only the first N rows are needed
        # to regenerate the keys and values at the next layer.
        streamed_block(layer, x)
        assert torch.isfinite(x).all()
        emit("trajectory", layer=i, kind=kind)
        del layer


def initial_attention(a, layer, x, i):
    captured = load(a.captures / f"attn-{i}.pt")
    assert captured["start"] == TOTAL - ROWS
    table = captured["table"].long().flatten()
    assert table.shape == (TOTAL // 128,)
    source = prior(a, i)
    replacement = {}
    # Use max_reconstruct.attention unmodified. Its replacement argument
    # describes the full logical timeline. Only the initial slice changes
    # here. It reprojects all the suffix K and V from x as usual.
    for name in ("k", "v"):
        data = logical(captured[name], table).float()
        if name + "_low" in captured:
            data.add_(logical(captured[name + "_low"], table))
        original = data.transpose(0, 1)
        first = source[name]
        assert original.shape == (TOTAL, 2, 128)
        prefix_error = float((original[:N] - first).norm() / first.norm())
        tail = original[N : TOTAL - ROWS].clone()
        original[:N].copy_(first)
        assert torch.equal(original[:N], first)
        assert torch.equal(original[N : TOTAL - ROWS], tail)
        del tail
        emit("splice", layer=i, component=name, corrected=N, preserved=TOTAL - ROWS - N, relative=prefix_error)
        replacement[name] = original
    return attention(layer, x, captured, TOTAL, replacement=replacement)


def scores(z, gold):
    kl = []
    for y, t in zip(gold["logits"].split(16), z.split(16), strict=True):
        p, q = y.double().log_softmax(-1), t.double().log_softmax(-1)
        kl.append((p.exp() * (p - q)).sum(-1))
    mask = gold["score_mask"]
    high = (torch.cat(kl) > 0.020) & mask
    return compare(z, gold, aggregate=True), high


def report(a, model, x, gold):
    z = model.logits(x[-385:])
    store(a.output, "reconstructed", z)
    result, high = scores(z, gold)
    emit("initial-only", high=int(high.sum()), **result)
    controls = {
        "device": a.captures / "observed.pt",
        "unchanged": a.boundaries / "reconstructed.pt",
    }
    if a.oracle:
        controls["two-entire-histories"] = a.oracle / "reconstructed.pt"
    for name, path in controls.items():
        control = load(path)
        ref, large = scores(control, gold)
        changed = ((z.argmax(-1) != control.argmax(-1)) & gold["score_mask"]).sum()
        emit(name, high=int(large.sum()), common_high=int((large & high).sum()), changed=int(changed), **ref)


@torch.inference_mode()
def reconstruct(a):
    model = Checkpoint(a.weights)
    gold = load(a.teacher.parent / "max.pt")
    exact = load(a.teacher.parent / "resume.pt")
    assert exact["resume"] == 43 and torch.equal(exact["tokens"], gold["tokens"])
    assert exact["snapshot"] == str(a.weights.resolve())
    assert len(gold["tokens"]) == TOTAL and torch.equal(gold["positions"], torch.arange(TOTAL - 385, TOTAL))
    assert int(gold["score_mask"].sum()) == 351
    x = F.embedding(gold["tokens"][-ROWS:], model.weight("backbone.embeddings.weight"))
    changed = []
    for i, kind in enumerate(model.config.layers_block_type):
        layer = Checkpoint(a.weights).block(i)
        if kind == "linear_attention":
            pair = load(a.boundaries / f"boundary-{i}.pt")
            assert (
                pair["count"] == ROWS
                and pair["history"].shape == (1, 6144, 3)
                and pair["state"].shape == (1, 64, 64, 128)
            )
            x = propagate(layer, x, pair["history"], pair["state"])[0]
        elif kind == "full_attention":
            assert i in ATTENTION
            x = initial_attention(a, layer, x, i)
            changed.append(i)
        else:
            assert kind == "moe"
            streamed_block(layer, x)
        del layer
        assert x.shape == (ROWS, 2688) and torch.isfinite(x).all()
        tt = load(a.captures / f"residual-{i}.pt")[-ROWS:]
        info = dict(layer=i, kind=kind, rel_tt=rel(tt - x, x))
        if i == 42:
            store(a.output, "reconstructed-42", x.clone())
            truth = exact["x"][-ROWS:]
            for name, y in [
                ("initial", x),
                ("observed", tt),
                ("unchanged", load(a.boundaries / "reconstructed-42.pt")),
            ]:
                emit("post42", label=name, rel=rel(y - truth, truth), suffix=rel((y - truth)[-385:], truth[-385:]))
            if a.oracle:
                y = load(a.oracle / "reconstructed-42.pt")
                emit(
                    "post42",
                    label="two-entire-histories",
                    rel=rel(y - truth, truth),
                    suffix=rel((y - truth)[-385:], truth[-385:]),
                )
        emit("suffix", **info)
    assert tuple(changed) == ATTENTION
    report(a, model, x, gold)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--captures", type=Path, help="Optional device evidence for the reconstruction phase")
    p.add_argument("--boundaries", type=Path, help="Captured Mamba boundaries and unchanged reconstruction")
    p.add_argument("--oracle", type=Path, help="L5/12 full earlier K,V comparison directory")
    a = p.parse_args()
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    a.output.mkdir(exist_ok=True)
    if a.captures is None:
        prepare(a)
    else:
        if a.boundaries is None:
            p.error("--captures requires --boundaries")
        if any((a.output / f"{name}.pt").exists() for name in ("reconstructed", "reconstructed-42")):
            raise FileExistsError("Existing suffix evidence in output directory")
        reconstruct(a)


if __name__ == "__main__":
    main()
