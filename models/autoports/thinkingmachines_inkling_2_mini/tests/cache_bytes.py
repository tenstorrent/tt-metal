# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure 8-bit corrections to the E5M9 cache using only the stored high word."""

import argparse
from pathlib import Path

import torch

from ..tt.attention.packing import half_rhs


def signed_unit(high):
    # The high word stores x * 512 as E5M9, with zero in bit zero.
    # Its normalized spacing is 2^(encoded_exponent - 15 - 9 - 9).
    # One signed byte covers the symmetric rounding interval.
    exp = (high.contiguous().view(torch.int16).int() >> 10) & 31
    return ((exp + 127 - 15 - 9 - 9 - 8) << 23).view(torch.float)


def unpack(high, code):
    return half_rhs(code.float() * signed_unit(high)).float() / 512


def run(root):
    norms, peaks = [], []
    clipped = words = 0
    for visit in range(48):
        data = torch.load(root / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
        x = torch.stack((data["k"], data["v"]))
        high = half_rhs(x)
        assert torch.isfinite(high).all() and not (high.view(torch.int16) & 1).any()
        base = high.float() / 512
        err = x - base
        full = half_rhs(err).float() / 512
        unit = signed_unit(high)
        exact = torch.round(err / unit).masked_fill_(base == 0, 0)
        assert exact.abs().max() <= 128
        clipped += int((exact == 128).sum())
        code = exact.clamp(-128, 127).to(torch.int8)
        low = unpack(high, code)
        assert torch.isfinite(low).all()
        stack = torch.stack([x, err, err - full, err - low])
        norms.append(stack.square().sum((2, 3, 4), dtype=torch.float64))
        peaks.append((err - low).abs().amax((1, 2, 3)))
        words += x.numel()
    ns = torch.stack(norms)
    ratios = (ns[:, 1:] / ns[:, :1]).sqrt()
    total = ns.sum(0)
    print("words", words, "clipped", clipped, "peak_abs", torch.stack(peaks).amax(0).tolist())
    for k, method in enumerate(("base", "paired", "byte")):
        print(
            method, "relative_KV", (total[k + 1] / total[0]).sqrt().tolist(), "max_layer", ratios[:, k].amax(0).tolist()
        )
    assert (ratios[:, 2] < 3e-6).all()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    for directory in args.root:
        print(directory.name, flush=True)
        run(directory)
