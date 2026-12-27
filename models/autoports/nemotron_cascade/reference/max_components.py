# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Conditional rounding controls on an identical device prefix and hidden input.

Every experiment runs the CPU recurrence in 32-row blocks. A flag selects
where to round. All other operations retain the original FP32 computation.
This isolates precision sensitivity without simulating the Blackhole SFPU.
"""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from . import max_mamba as mm
from .goldens import Checkpoint


def ld(f):
    return torch.load(f, mmap=True, weights_only=True)


bf = mm.bf


def split2(x):
    return bf(x) + bf(x - bf(x))


def relative(a, b):
    return float((a - b).norm() / b.norm())


def run(model, z, exact, i, variants):
    layer = model.block(i)
    pair = ld(z / f"state-{i}.pt")
    x = ld(z / f"residual-{i-1}.pt") if i else ld(exact / "-1.pt")
    target = ld(z / f"residual-{i}.pt")
    true = ld(exact / f"{i}.pt") if (exact / f"{i}.pt").is_file() else None
    start = time.time()
    x0 = layer.norm(x)
    p = [layer.mixer.in_proj(v).contiguous() for v in (x0, bf(x0), split2(x0))]
    active = 0

    def approach(flags):
        nonlocal active
        active = 0

        def projection(m, args):
            nonlocal active
            n = args[0].shape[1]
            out = p[2 if "w" in flags else int("n" in flags)][active : active + n][None]
            active += n
            if "p" in flags:
                out = bf(out)
            if "d" in flags:
                out = split2(out)
            return out

        def replace_norm(m, args):
            y, gate = args
            v = y * F.silu(gate)
            if "g" in flags:
                v = bf(v)
            v = v.reshape(-1, 8, 512)
            r = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-5)
            r = r.reshape_as(y) * m.weight
            if "m" in flags:
                r = bf(r)
            if "d" in flags or "w" in flags:
                r = split2(r)
            return r

        def post(m, args):
            v = args[0]
            return (
                sum(bf(F.linear(t, k)) for t, k in zip(v.chunk(4, -1), m.weight.chunk(4, -1)))
                if "t" in flags
                else F.linear(v, m.weight)
            )

        def approximate(
            h, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, return_final_states, z
        ):
            assert initial_states is not None and z is None
            if "c" in flags:
                h, B, C = map(bf, (h, B, C))
            if "d" in flags:
                h, B, C = map(split2, (h, B, C))
            dt = F.softplus(dt + dt_bias).clamp(*dt_limit)
            state = initial_states[0]
            rows = []
            for start in range(0, h.shape[1], 32):
                sl = slice(start, start + 32)
                a = (dt[0, sl] * A).T
                cum = a.cumsum(-1)
                x = h[0, sl].transpose(0, 1)
                b, c = (v[0, sl].transpose(0, 1).repeat_interleave(8, 0) for v in (B, C))
                dx = x * dt[0, sl].T[..., None]
                if "w" in flags:
                    c = split2(c)
                    cb = torch.bmm(c, split2(b).transpose(1, 2))
                else:
                    cb = torch.bmm(c, b.transpose(1, 2))
                weights = cb * mm.hf.segment_sum(a).exp()
                scaled = b * (cum[:, -1:] - cum).exp()[..., None]
                operands = bf if "s" in flags else split2 if ("d" in flags or "w" in flags) else lambda x: x
                dx, weights, scaled = map(operands, (dx, weights, scaled))
                y = torch.bmm(weights, dx) + torch.bmm(c, operands(state).transpose(1, 2)) * cum.exp()[..., None]
                rows.append((y + x * D[:, None, None]).transpose(0, 1))
                state = state * cum[:, -1, None, None].exp() + torch.bmm(dx.transpose(1, 2), scaled)
            return torch.cat(rows)[None], state[None]

        with ExitStack() as ctx:
            for mod, fn in (
                (layer.mixer.in_proj, projection),
                (layer.mixer.norm, replace_norm),
                (layer.mixer.out_proj, post),
            ):
                ctx.enter_context(patch.object(mod, "forward", lambda *a, m=mod, fn=fn: fn(m, a)))
            ctx.enter_context(patch.object(mm, "chunk_scan", approximate))
            return mm.calculate(layer, x, pair)[0]

    ref = mm.calculate(layer, x, pair)[0]

    def emit(flags, v):
        out = dict(
            layer=i,
            flags=flags,
            local=relative(v - x, ref - x),
            actual=relative(v - x, target - x),
            elapsed=time.time() - start,
        )
        if true is not None:
            out.update(full=relative(v, true))
        print(json.dumps(out), flush=True)

    emit("actual", target)
    emit("fp32", ref)
    for flags in variants:
        emit(flags, approach(flags))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("exact", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["npcsgmt", "n", "p", "c", "s", "g", "m", "t", "d", "csg", "np", "npcsgm", "sg", "csgm", "w"],
    )
    args = parser.parse_args()
    if any(set(v) - set("npcsgmtdw") for v in args.variants):
        raise ValueError("Unknown precision control")
    torch.set_num_threads(args.threads)
    model = Checkpoint(args.weights)
    with torch.inference_mode():
        for i in args.layers:
            run(model, args.capture, args.exact, i, args.variants)
