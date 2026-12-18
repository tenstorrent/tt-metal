# SPDX-License-Identifier: Apache-2.0
"""Batch invariance of decode across rows and page tables: R rows decode the same token sequence (teacher-forced,
every position decoded) with disjoint contiguous page tables; every row's logits must equal row 0's bitwise at every
step, and row 0 must equal a solo run (R=1, its own page table). Prints the first differing position per row.

  python -m models.autoports.google_gemma_4_12b_it.tests.test_decode_rows --rows 2 --steps 300
"""
import argparse
import time

import torch

import ttnn

from ..tt.core import Gemma4Core
from ..tt.kv_layout import standalone_layout
from ..tt.prefill import contiguous_page_tables

G = "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/short"


def run(core, dev, ids, R, steps, max_len, first_block_rows=0):
    """Decode ids on rows first_block_rows.. first_block_rows+R-1 of a table set made for first_block_rows+R rows
    (rows below first_block_rows inactive, so the active rows use later blocks). Returns logits [steps, R, V] bf16."""
    RT = first_block_rows + R
    tables, nb = contiguous_page_tables(RT, max_len, standalone_layout(num_blocks=1, max_seq_len=max_len))
    layout = standalone_layout(num_blocks=nb, max_seq_len=max_len)
    kv = core.allocate_kv_cache(layout)
    inp = core.decode_inputs(16)
    for g, grp in enumerate(layout.groups):
        t = torch.zeros(32, grp.table_width, dtype=torch.int32)
        t[:RT, : tables[g].shape[1]] = tables[g][:, : grp.table_width]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["page_tables"][g]
        )
    out = ttnn.from_torch(
        torch.zeros(1, 1, 32, 262144),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    res = []
    t0 = time.time()
    for p in range(steps):
        tok = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        pos = torch.full((32,), -1, dtype=torch.int32)
        for r in range(first_block_rows, RT):
            tok[0, 0, 0, r] = int(ids[p])
            pos[r] = p
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["tokens"]
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["positions"]
        )
        core.decode_step(kv, RT, out)
        res.append(ttnn.to_torch(out)[0, 0, first_block_rows:RT, : core.vocab if hasattr(core, "vocab") else 262144])
        if p % 100 == 0:
            print(f"  step {p} {(time.time() - t0) / (p + 1) * 1e3:.1f} ms/step", flush=True)
    del kv
    return torch.stack(res)


def first_diff(a, b):
    d = (a != b).flatten(1).any(-1)
    return int(d.nonzero()[0]) if d.any() else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="code")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--offset-rows", type=int, default=0, help="inactive rows before the active ones")
    args = ap.parse_args()
    ids = torch.load(f"{G}/{args.text}/ids.pt").long()
    steps = min(args.steps, len(ids))
    max_len = 2048
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    ok = True
    try:
        core = Gemma4Core(dev, max_seq_len=max_len, load_prefill=False)
        print(f"batched: {args.rows} rows, {steps} steps", flush=True)
        bat = run(core, dev, ids, args.rows, steps, max_len, args.offset_rows)
        print("solo", flush=True)
        solo = run(core, dev, ids, 1, steps, max_len)
        for r in range(args.rows):
            fd = first_diff(bat[:, r], solo[:, 0])
            ok &= fd < 0
            nd = int((bat[:, r] != solo[:, 0]).flatten(1).any(-1).sum())
            print(f"row {r} vs solo: first differing position {fd}, {nd} of {steps} positions differ", flush=True)
            if fd >= 0:
                d = (bat[fd, r].float() - solo[fd, 0].float()).abs()
                print(f"   at {fd}: max |diff| {float(d.max()):.4g}", flush=True)
    finally:
        ttnn.close_device(dev)
    print("PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
