#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Cross-compiler check of the data-movement group: 2.0 built with one compiler against 1.0 built with another.

usage: datamove_cross.py <ref save dir> <test save dir> [case ...] [--ref-side a] [--test-side b]

Each save dir holds compare.py kernel --save files <case>.pt = {"a": {out: tensor}, "b": {out: tensor}} from runs with
the same seed (datamove_kernel_run.sh writes them to <out>/save). Prints one line per output: bit-exact or the number
of differing elements, and exits 1 on any difference. Used to judge the transposes on Ivan, whose 1.0 transpose_tile
is miscompiled (Haloize): 2.0 Ivan (test dir, side b) against 1.0 stock (ref dir, side a).
"""
import argparse
import sys
from pathlib import Path

import torch


def bits(t):
    if t.dtype in (torch.float32, torch.int32, torch.uint32):
        return t.contiguous().view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16, torch.int16, torch.uint16):
        return t.contiguous().view(torch.int16)
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref")
    p.add_argument("test")
    p.add_argument("cases", nargs="*")
    p.add_argument("--ref-side", default="a")
    p.add_argument("--test-side", default="b")
    a = p.parse_args()
    cases = a.cases or sorted(f.stem for f in Path(a.test).glob("*.pt"))
    bad = 0
    for c in cases:
        r = dict(torch.load(Path(a.ref) / f"{c}.pt")[a.ref_side])  # compare.py saves [(name, tensor), ...]
        t = dict(torch.load(Path(a.test) / f"{c}.pt")[a.test_side])
        for k in sorted(t):
            x, y = bits(r[k]), bits(t[k])
            if x.shape != y.shape or x.dtype != y.dtype:
                print(f"DIFF {c}:{k} shape/dtype {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}")
                bad += 1
                continue
            n = int((x != y).sum())
            print(f"{'OK  ' if n == 0 else 'DIFF'} {c}:{k} {tuple(y.shape)} differing={n}/{y.numel()}")
            bad += n != 0
    print(f"{'PASS' if bad == 0 else 'FAIL'}: {bad} output(s) differ ({a.ref}:{a.ref_side} vs {a.test}:{a.test_side})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
