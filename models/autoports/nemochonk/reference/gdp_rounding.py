# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Measure local GDP sensitivity to one BF16 rounding site at a time on the CPU."""

import math
from functools import cache

import torch
import torch.nn.functional as F
from fp32 import LOCAL, Checkpoint, recurrence, rms, snapshot_path, write


def bf(x):
    return x.bfloat16().float()


def relative(x, ref):
    return float((x - ref).norm() / ref.norm())


def layer(checkpoint, index):
    gold = torch.load(LOCAL / "short" / f"layer_{index:02d}.pt", mmap=True, weights_only=True)
    x = gold["attention_input"]

    @cache
    def weight(name):
        return checkpoint(f"layers.{index}." + name)

    def attention(name):
        return weight("attention." + name)

    wo = attention("wo.weight")

    def projections(src):
        return {n: F.linear(src, attention("w" + n + ".weight")) for n in ("q", "k", "v", "_beta", "_decay", "o_gate")}

    def conv(y, key):
        coeff = attention(key + "_conv1d.weight")
        z = y * coeff[:, 3]
        for lag in range(1, 4):
            z[lag:].addcmul_(y[:-lag], coeff[:, 3 - lag])
        return F.silu(z)

    def normalize(y):
        return y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)

    def mixed(source):
        q = normalize(conv(source["q"], "q").view(-1, 24, 128)) * (128**-0.5)
        k = normalize(conv(source["k"], "k").view(-1, 24, 3, 128))
        v = conv(source["v"], "v").view(-1, 24, 3, 64)
        beta = source["_beta"].view(-1, 24, 3).sigmoid()
        decay = torch.exp(-attention("decay.A_log").exp() * F.softplus(source["_decay"] + attention("decay.dt_bias")))
        y, _ = recurrence(q, k, v, decay, beta)
        return rms(y * F.silu(source["o_gate"]).view_as(y), None).flatten(1) * attention("o_norm.weight")

    def reduce_tp4(z):
        return sum(bf(F.linear(u, v)) for u, v in zip(z.chunk(4, 1), wo.chunk(4, 1)))

    projected = projections(x)
    exact = mixed(projected)
    reference = F.linear(exact, wo)
    assert relative(reference, gold["attention_output"]) < 2e-6
    approx = projections(bf(x))
    values = {"input": F.linear(mixed(approx), wo)}
    for label, rounded in [
        ("qk", ("q", "k")),
        ("v", ("v",)),
        ("control", ("_beta", "_decay")),
        ("gate", ("o_gate",)),
        ("projected", tuple(projected)),
    ]:
        local = mixed({n: bf(t) if n in rounded else t for n, t in projected.items()})
        values[label] = F.linear(local, wo)
    values["mixed"] = F.linear(bf(exact), wo)
    values["partial"] = reduce_tp4(exact)
    values["all"] = reduce_tp4(bf(mixed({n: bf(t) for n, t in approx.items()})))
    post = gold["post_attention"]
    out = write(gold["input"], values["all"], weight, "attention")
    errors = {n: relative(y, reference) for n, y in values.items()}
    errors.update(contrib=relative(out, post), cast_out=relative(bf(post), post))
    weight.cache_clear()
    return errors


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    checkpoint = Checkpoint(snapshot_path())
    errors = []
    for i, kind in enumerate(checkpoint.config["hybrid_layer_pattern"]):
        if kind == "M":
            errors.append(layer(checkpoint, i))
            print(i, *[f"{n}={v:.6g}" for n, v in errors[-1].items()], flush=True)
    for key in errors[0]:
        rms_error = math.sqrt(sum(item[key] ** 2 for item in errors) / len(errors))
        print(f"{key} RMS {rms_error:.6g}")


if __name__ == "__main__":
    main()
