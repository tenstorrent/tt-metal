#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""cmp_decode.py <a.pt> <b.pt>: two runs of the decode cell's fixed passes (a cold job's file, the server's reference
or a variant's ``save=`` file) output by output: integers as they are, tensors in every bit. Prints one line per
difference and a verdict line; exit 0 when equal. (torch only.)"""
import hashlib
import sys

import torch


def load(path):
    data = torch.load(path)
    return data["out"] if isinstance(data, dict) else data


def plain(v):
    if isinstance(v, torch.Tensor):
        t = v.contiguous()
        bits = t.view(torch.int16) if t.dtype == torch.bfloat16 else t.float().contiguous().view(torch.int32)
        return "tensor " + str(list(t.shape)) + " " + hashlib.sha256(bits.numpy().tobytes()).hexdigest()[:16]
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    return v


a, b = load(sys.argv[1]), load(sys.argv[2])
names = [n for n, _ in a] == [n for n, _ in b]
differing = 0
for (name, x), (_, y) in zip(a, b):
    if plain(x) != plain(y):
        differing += 1
        if differing <= 12:
            print(f"  DIFFERS {name}: {str(plain(x))[:200]} | {str(plain(y))[:200]}")
whole = [hashlib.sha256(repr([(n, plain(v)) for n, v in run]).encode()).hexdigest()[:16] for run in (a, b)]
print(
    f"{'EQUAL' if names and not differing else 'DIFFERENT'}: {len(a)} / {len(b)} outputs, the same list of names: {names}, "
    f"{differing} differ; digests {whole[0]} {whole[1]}"
)
sys.exit(0 if names and not differing else 1)
