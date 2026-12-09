#!/usr/bin/env python3
"""Task 1577: quick partial run of cmp1577.py on a few blocks (checks the row mapping on real data before the full table).
Usage: smoke1577.py <cpu dir> <dev dir> <out.md> <out.json> <dev blocks, e.g. 0,1,5> [<kinds for blocks beyond the first, default out>]"""
import sys

import torch

import cmp1577

cpu, dev, out, js, blocks = sys.argv[1:6]
kinds = set((sys.argv[6] if len(sys.argv) > 6 else "out").split(","))
want = [int(b) for b in blocks.split(",")]
torch.set_num_threads(2)
torch.set_num_threads = lambda n: None
_scan = cmp1577.scan
_bj = {}


def scan(folder):
    f = _scan(folder)
    import json, os

    is_cpu = os.path.exists(os.path.join(folder, "blocks.json"))
    if is_cpu:
        kept = json.load(open(os.path.join(folder, "blocks.json")))["kept"]
        keep = {kept[i] for i in want}
    else:
        keep = set(want)
    first = min(keep)
    return {(i, k): p for (i, k), p in f.items() if i in keep and (i == first or k in kinds)}


cmp1577.scan = scan
cmp1577.run(cpu, dev, out, js)
