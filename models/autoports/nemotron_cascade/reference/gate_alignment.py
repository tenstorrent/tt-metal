# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check the first HiFi4 alignment against measured pre-bias sigmoid values.

To recreate the gate experiments in REPORT.md, supply the weights, the
tt.max_suffix capture at 32768, and tt.test_gate_scores output for that
capture. This is a CPU estimate. Only the observed columns come from TT.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def bf(x):
    return x.bfloat16().float()


def coarse(x, bits, lanes):
    faces = x.unflatten(-1, (-1, lanes))
    step = torch.exp2(torch.frexp(faces.abs().amax(-1, keepdim=True))[1].float() - 1 - bits)
    return ((faces / step).round() * step).flatten(-2)


def aligned(x, w, lanes=8):
    """Isolate first-phase rounding, with all subsequent phases idealized."""

    def high(v, bits):
        return (v.contiguous().view(torch.int32) & (-1 << (23 - bits))).view(torch.float32)

    a = high(x, 6)[:, None, :]
    b = high(w, 4)[None, :, :]
    p = (a * b).unflatten(-1, (-1, lanes))
    e = (torch.frexp(a)[1] + torch.frexp(b)[1]).unflatten(-1, (-1, lanes))
    e = e.masked_fill(p == 0, -128)
    q = torch.exp2(e.amax(-1, keepdim=True).clamp_min(-60).float() - 12)
    delta = p.sign() * (p.abs() / q + 0.5).floor() * q - p
    return x @ w.T + delta.flatten(-2).sum(-1)


def load(p):
    return torch.load(p, weights_only=True, mmap=True)


@torch.inference_mode()
def measure(weights, paths, capture, scores, layer):
    def get(name):
        k = f"backbone.layers.{layer}." + name
        with safe_open(weights / paths[k], framework="pt") as f:
            return f.get_tensor(k).float()

    gamma = get("norm.weight")
    w = get("mixer.gate.weight")
    x = load(capture / f"residual-{layer-1}.pt")[-1024:]
    norm = torch.nn.functional.rms_norm(x, (2688,), gamma, 1e-5)
    ref = (norm @ w.T).sigmoid()
    device = load(scores / f"gate-{layer}-1.pt")["score"]

    def report(label, prediction):
        n = len(prediction)
        obs = device[:n] - ref[:n]
        err = prediction.sigmoid() - ref[:n]

        def rms(a):
            return float(a.square().mean().sqrt())

        print(
            json.dumps(
                dict(
                    layer=layer,
                    mode=label,
                    rows=n,
                    device_rms=rms(obs),
                    estimate_rms=rms(err),
                    residual_rms=rms(obs - err),
                    correlation=float(torch.corrcoef(torch.stack([err.flatten(), obs.flatten()]))[0, 1]),
                )
            ),
            flush=True,
        )

    if layer != 47:
        v = norm[:24]
        h = bf(v)
        r = bf(v - h)
        for lanes in (2, 4, 8, 16):
            report(f"K{lanes}", aligned(h, w, lanes) + r @ w.T)
    v = norm[:16]
    wh = coarse(w, 4, 8)
    wl = w - wh
    assert torch.equal(bf(wl), wl)
    for bits in (0, 3, 4, 5):
        h = bf(v) if bits == 0 else coarse(v, bits, 8)
        tail = aligned(bf(v - h), w)
        report(f"A{bits}", aligned(h, w) + tail)
        if bits:
            # Idealize the tail with one multiplication against unsplit
            # weights. Hardware uses both stored weight planes for it.
            report(f"A{bits}W4", aligned(h, wh) + aligned(h, wl) + tail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[1, 22, 38, 47])
    args = p.parse_args()
    torch.set_num_threads(2)
    index = json.loads((args.weights / "model.safetensors.index.json").read_text())["weight_map"]
    for layer in args.layers:
        measure(args.weights, index, args.capture, args.scores, layer)
