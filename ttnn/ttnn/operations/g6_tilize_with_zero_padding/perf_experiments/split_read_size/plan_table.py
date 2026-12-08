# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the k each rule picks per case (no device). python3 plan_table.py [READ_REQUEST_BYTES ...]"""

import sys

import ttnn

from ttnn.operations.g6_tilize_with_zero_padding.perf_experiments.split_read_size import test_split_read_size as t

pd = t.pd
NUM_CORES = 110


def table(rrb):
    pd.READ_REQUEST_BYTES = rrb
    out = {}
    for cid, (shape, dtype, out_dtype, in_mc, out_mc) in t.CASES.items():
        eb = 4 if dtype in (ttnn.float32, ttnn.uint32) else 2
        ob = 4 if (out_dtype or dtype) in (ttnn.float32, ttnn.uint32) else 2
        in_tile, out_tile = 1024 * eb, 1024 * ob
        colb = 2 * in_tile + 2 * out_tile
        n = 1
        for d in shape[:-2]:
            n *= d
        h, w = (1, shape[0]) if len(shape) == 1 else shape[-2:]
        page = w * eb
        if in_mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
            page = in_mc.shard_spec.shape[1] * eb
        geom = (n, h, w, h)
        res = {}
        for rule in ("base", "cost"):
            pd.SPLIT_RULE = rule
            res[rule] = pd.plan(geom, NUM_CORES, colb, eb, out_tile, page, in_mc.buffer_type == ttnn.BufferType.DRAM)[
                "num_col_blocks"
            ]
        out[cid] = res
    return out


if __name__ == "__main__":
    for rrb in [int(a) for a in sys.argv[1:]] or [pd.READ_REQUEST_BYTES]:
        print(f"READ_REQUEST_BYTES={rrb}")
        for cid, r in table(rrb).items():
            print(f"  {cid:8s} base k={r['base']:4d}  cost k={r['cost']:4d}")
