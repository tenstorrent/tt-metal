# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-761) SINGLE-CHIP silicon cell: the multi-row index scorer (``score_rows.index_score_rows_paged``) vs the S1.v2 per-lane scorer (``qsa_q4.index_score_paged(lane_bound=True)``) on the SAME inputs, one 1x1 mesh.
Per (B users, W rows, context): numerics (finite columns within bf16 tolerance of S1.v2; columns past a lane's valid and inside the user's written span = the finite NEG 0xFF7F) and time per call (N enqueues, one sync;
no trace: dispatch overhead is shared by both).  JSON line per cell; exit 1 on a numerics failure.  NOT run by the builder (D-755 hold): the window script ``kh_rows_window_v1.sh`` claims one chip."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.qsa_q4 import score_rows as sr  # noqa: E402

TILE, BF, U32, RM, DRAM = ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
HEADS, DIM, PATTERN, NEG_BITS, CHUNK = 4, 128, 0x5A5A, 0xFF7F, qsa_q4.IDX_SCORE_KC * 32
SHAPES = {"b4w8": (4, 8), "b8w4": (8, 4), "b16w2": (16, 2), "b4w2": (4, 2)}


def valids(users, rows, ctx):
    """user u at ctx * (u + 1) / users (a mix of depths), row r one token deeper than row r - 1."""
    return [max(600, ctx * (u + 1) // users) - rows + 1 + r for u in range(users) for r in range(rows)]


def run(mesh, name, ctx, iters, seed=7):
    users, rows = SHAPES[name]
    lanes, width = users * rows, -(-ctx // CHUNK) * CHUNK
    valid, tt = valids(users, rows, ctx), width // 32
    g = torch.Generator().manual_seed(seed)
    pool_pages = min(users * tt + 1, 60000)
    pool0 = torch.randn(pool_pages, 1, 32, DIM, generator=g).bfloat16()
    pool0[0] = float("nan")  # page 0 = the NaN page an out-of-range entry reads
    iqr0 = torch.randn(1, HEADS, 32, DIM, generator=g).bfloat16()
    gate0 = (torch.rand(1, 1, 32, HEADS, generator=g) + 0.5).bfloat16()
    n = -(-tt // 16) * 16
    tab = torch.zeros(32, n, dtype=torch.int64)
    for u in range(users):  # every row of a user maps the user's pages (PagedIdx.table_rows)
        live = min(-(-max(valid[u * rows : (u + 1) * rows]) // 32), tt)
        pages = torch.randint(1, pool_pages, (live,), generator=g)
        for r in range(rows):
            tab[u * rows + r, :live] = pages
    dev = lambda x, dt, lay: ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh, memory_config=DRAM)  # noqa: E731
    pre = torch.full((lanes, 1, 1, width), PATTERN, dtype=torch.int16).view(torch.bfloat16)
    common = dict(
        iqr=dev(iqr0, BF, TILE),
        gate=dev(gate0, BF, TILE),
        pool=dev(pool0, BF, TILE),
        table=dev(tab.to(torch.uint32).reshape(1, 1, 32, -1), U32, RM),
        valid_rows=dev(torch.tensor(valid, dtype=torch.int64).reshape(lanes, 1).to(torch.uint32), U32, RM),
    )
    out_a, out_b = dev(pre, BF, RM), dev(pre, BF, RM)
    f_v2 = lambda: qsa_q4.index_score_paged(**common, out=out_a, lanes=lanes, lane_bound=True)  # noqa: E731
    f_rows = lambda: sr.index_score_rows_paged(**common, out=out_b, users=users, rows=rows)  # noqa: E731
    t = {}
    for tag, f in (("v2", f_v2), ("rows", f_rows)):
        f()
        ttnn.synchronize_device(mesh)  # compile + first run
        t0 = time.perf_counter()
        for _ in range(iters):
            f()
        ttnn.synchronize_device(mesh)
        t[tag] = (time.perf_counter() - t0) / iters * 1e6
    a = ttnn.to_torch(out_a).reshape(lanes, width)
    b = ttnn.to_torch(out_b).reshape(lanes, width)
    bits = b.view(torch.int16).numpy().astype(np.int64) & 0xFFFF
    bad_fin = bad_neg = 0
    for u in range(users):
        ulive = max(min(max(1, -(-valid[u * rows + r] // CHUNK)), width // CHUNK) for r in range(rows)) * CHUNK
        for r in range(rows):
            lane, v = u * rows + r, min(valid[u * rows + r], width)
            want, got = a[lane, :v].float().numpy(), b[lane, :v].float().numpy()
            scale = max(float(np.abs(want).max()), 1e-6)
            bad_fin += int((np.abs(got - want) > 0.02 * np.abs(want) + 1e-2 * scale).sum())
            bad_neg += int((bits[lane, v:ulive] != NEG_BITS).sum())
    rec = dict(
        cell=f"{name}_c{ctx // 1024}k",
        users=users,
        rows=rows,
        ctx=ctx,
        lanes=lanes,
        v2_us=round(t["v2"], 1),
        rows_us=round(t["rows"], 1),
        ratio=round(t["rows"] / t["v2"], 3),
        bad_finite=bad_fin,
        bad_neg=bad_neg,
        plan=sr.rows_plan(users, rows, width // CHUNK, 110, valid=valid) if hasattr(sr, "rows_plan") else None,
    )
    print(json.dumps(rec, default=str), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="b4w8,b8w4,b16w2")
    ap.add_argument("--ctx", default="8192,32768,131072")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    ok = True
    try:
        recs = [run(mesh, s, int(c), a.iters) for s in a.shapes.split(",") for c in a.ctx.split(",")]
    finally:
        ttnn.close_mesh_device(mesh)
    ok = all(r["bad_finite"] == 0 and r["bad_neg"] == 0 for r in recs)
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r, default=str) for r in recs) + "\n")
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
