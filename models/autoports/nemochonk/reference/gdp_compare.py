# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Estimate full-layer rounding error on the CPU over 512 short reference positions.

Simulate compact decode and the eight-token prefill solve at identical BF16
projected inputs. This excludes additional input boundary and SFPU errors.
"""

import math

import torch
import torch.nn.functional as F
from fp32 import Checkpoint, snapshot_path, write
from gdp_rounding import bf, relative
from gdp_sources import inputs, narrow, normalize, scan


def compact(source, gate, gamma, nearest):
    q, k, v, logs, beta = source

    def src(x):
        return narrow(x, nearest)

    a = torch.cat((k, q[:, :, None]), dim=2)
    t = src(normalize(a, src))
    val = F.pad(v, (0, 0, 0, 1))
    b = F.pad(beta, (0, 1), value=1.0)[:, :, :, None]
    if nearest:
        b = src(b)
    c = src(-b * (t @ t.mT).tril(-1))
    state = torch.zeros(24, 128, 64)
    out = []
    for i in range(len(q)):
        x = state * logs[i].exp()[:, None, None]
        r = src(b[i] * (val[i] - t[i] @ narrow(x)))
        u = r
        for _ in range(3):
            u = src(r + c[i] @ u)
        state = x + t[i, :, :3].mT @ u[:, :3]
        out.append(-u[:, 3])
    z = src(torch.stack(out) * narrow(gate) * (128**-0.5))
    return z * src(torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)) * gamma, state


def layer(ckpt, index):
    source, gate, gamma, gold = inputs(ckpt, index)

    def weight(name):
        return ckpt(f"layers.{index}." + name)

    wo = weight("attention.wo.weight")
    errors = []
    for prefill in (False, True):
        for nearest in (False, True):
            if prefill:
                sites = ["norm", "unit", "gram", "activation", "V", "P"] if nearest else []
                z, s = scan(source, gate, gamma, (), sites)
            else:
                z, s = compact(source, gate, gamma, nearest)
            parts = [bf(F.linear(x, w)) for x, w in zip(bf(z.flatten(1)).chunk(4, 1), wo.chunk(4, 1))]
            update = bf(sum(parts))
            res = bf(write(bf(gold["input"]), update, weight, "attention"))
            errors.extend(
                (
                    relative(s, gold["state"].mT),
                    relative(update, gold["attention_output"]),
                    relative(res, gold["post_attention"]),
                )
            )
    return errors


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    print(
        "Layer then relative state, update and residual errors by compact trunc, compact nearest, prompt trunc, prompt nearest"
    )
    results = []
    for i, c in enumerate(ckpt.config["hybrid_layer_pattern"]):
        if c == "M":
            errors = layer(ckpt, i)
            results.append(errors)
            print(i, *[f"{e:.7f}" for e in errors], flush=True)
    print("RMS", *[f"{math.sqrt(sum(t*t for t in series)/len(series)):.7f}" for series in zip(*results)])


if __name__ == "__main__":
    main()
