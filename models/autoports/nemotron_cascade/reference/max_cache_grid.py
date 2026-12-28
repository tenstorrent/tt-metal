# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Locate the position dependence of the earlier attention cache error on the frozen rows."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .max_context import ATTENTION, Inputs
from .max_later import ROWS, TOTAL, emit
from .max_mamba import rel
from .max_reconstruct import load
from .max_windows import STARTS


def attention(m, q, k, v, pos):
    start = int(pos[0])
    end = int(pos[-1]) + 1
    mask = torch.zeros(len(pos), end)
    mask[:, start:].masked_fill_(torch.arange(start, end)[None, :] > pos[:, None], -torch.inf)
    out = torch.empty_like(q)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        for h in range(0, 32, 8):
            kh = h // 16
            a, b = (z[:end, kh].contiguous().expand(1, 8, -1, -1) for z in (k, v))
            query = q[:, h : h + 8].transpose(0, 1).unsqueeze(0).contiguous()
            z = F.scaled_dot_product_attention(query, a, b, attn_mask=mask, scale=m.scaling)
            out[:, h : h + 8].copy_(z[0].transpose(0, 1))
    return out


def view(x, y, anchor):
    # Leave all keys at and after this window's replay boundary unchanged.
    return torch.cat((x[:anchor], y[anchor:]))


def windows(d, i, k, v, dk, dv):
    block = d.model.block(i)
    m = block.mixer
    root = d.tree / ("exact" if i == 5 else "middle")
    x = load(root / f"full{i-1}.pt")
    assert torch.equal(x[-ROWS:], d.hidden(i - 1))
    check = load(d.tree / "middle" / f"full{i}.pt") if i != 19 else None
    for p in STARTS:
        anchor = (p - 1) // ROWS * ROWS
        gold = d.gold if p == STARTS[-1] else load(d.a.windows / f"p{p}.pt")
        pos = gold["positions"][gold["score_mask"]]
        assert (pos[1:] > pos[:-1]).all() and pos.min() >= anchor
        inp = x[pos]
        norm = block.norm(inp)
        q = m.q_proj(norm).view(-1, 32, 128)
        for op, val in [(m.k_proj, k), (m.v_proj, v)]:
            y = op(norm).view(-1, 2, 128)
            assert rel(y - val[pos], val[pos]) < 1e-5
        teacher = attention(m, q, k, v, pos)
        y = inp + m.o_proj(teacher.flatten(1))
        if check is not None or p == STARTS[-1]:
            expected = check[pos] if check is not None else d.hidden(i)[pos - TOTAL]
            assert rel(y - expected, expected) < 1e-5
        end = int(pos.max()) + 1
        a = view(dk[:end], k[:end], anchor)
        b = view(dv[:end], v[:end], anchor)
        for label, keys, values in (("k", a, v), ("v", k, b), ("both", a, b), ("after32", a, b)):
            if label == "after32":
                # Correct all of the earliest full blocks through 32K.
                if anchor <= 32768:
                    continue
                a[:32768].copy_(k[:32768])
                b[:32768].copy_(v[:32768])
            mixed = attention(m, q, keys, values, pos)
            change = inp + m.o_proj(mixed.flatten(1)) - y
            heads = (mixed - teacher).norm(dim=(0, 2)) / teacher.norm(dim=(0, 2)).clamp_min(1e-10)
            emit(
                "effect",
                layer=i,
                prompt=p,
                mode=label,
                n=len(pos),
                residual=rel(change, y),
                p95=float((change.norm(dim=1) / y.norm(dim=1)).quantile(0.95)),
                head=int(heads.argmax()),
                peak=float(heads.max()),
            )


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    d = Inputs(a)
    for i in a.layers:
        k, v = d.teacher_kv(i)
        dk, dv = d.device_kv(i, k, v)
        for name, true, seen in (("k", k, dk), ("v", v, dv)):
            for lo in range(0, TOTAL, 131072):
                hi = min(TOTAL - ROWS, lo + 131072)
                target = true[lo:hi].flatten(1)
                delta = seen[lo:hi].flatten(1) - target
                ratio = delta.norm(dim=1) / target.norm(dim=1)
                assert torch.isfinite(ratio).all()
                emit(
                    "interval",
                    layer=i,
                    part=name,
                    lo=lo,
                    hi=hi,
                    rel=rel(delta, target),
                    median=float(ratio.median()),
                    p95=float(ratio.quantile(0.95)),
                    peak=float(ratio.max()),
                    worst=int(ratio.argmax()) + lo,
                )
        if i in (5, 12, 19):
            windows(d, i, k, v, dk, dv)
        del k, v, dk, dv, seen, true
        emit("complete", layer=i)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "directory", "later", "captures", "windows"):
        p.add_argument(k, type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    p.add_argument("--layers", type=int, choices=ATTENTION, nargs="+", default=(12, 19, 5, 26, 33, 42))
    run(p.parse_args())
