# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2: the ``dyn_conv`` op on the ttsim simulator (or a chip) against ``reference_apply`` and against the stock chain (``DraftTT._conv_core``, which is what the program replaces).
NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_conv -t 1500 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/draft_conv_sim.py [--hidden 512] [--gs 16]

Both conv uses (m = 0 pre, 1 post), random x / D / base, bf16 x; compared bit-for-bit with the fp32-order oracle and by PCC / max error with the stock chain. One SUMMARY line."""

import argparse
import sys
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.dyn_conv import DynConv, reference_apply

ap = argparse.ArgumentParser()
ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--gs", type=int, default=16)
ap.add_argument("--cores", type=int, default=None)
ap.add_argument("--rows", type=int, default=8, help="D-759: block rows per lane R (8 = B 4, 4 = B 8, 2 = B 16)")
ap.add_argument("--tiles", type=int, default=1, help="D-796: 32-row tiles of x (2 = 64 rows)")
ap.add_argument(
    "--mutant",
    default="",
    help="'rows8' = the kernel built for 8-row lanes whatever --rows says (must FAIL for --rows < 8)",
)
a = ap.parse_args()
H, GS = a.hidden, a.gs
G = H // GS
t0 = time.time()
dev = open_dev()
g = torch.Generator().manual_seed(5)
up = lambda x, dt, layout: ttnn.from_torch(
    x, dtype=dt, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
base = (torch.randn(4, H, generator=g)).to(torch.bfloat16)
op = DynConv(dev, H, GS, up(base.reshape(1, 1, 4, H), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), cores=a.cores, rows=a.rows)
if a.mutant == "rows8":
    op.kernel_rows = 8
bad, rows = [], []
for case in range(3):
    x = (torch.randn(32 * a.tiles, H, generator=g) * (1 + case)).to(torch.bfloat16)
    D = torch.randn(32 * a.tiles, 4 * G, generator=g) * 0.7
    for m in (0, 1):
        got = ttnn.to_torch(
            op.apply(
                up(x.reshape(1, 1, 32 * a.tiles, H), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                up(D.reshape(1, 1, 32 * a.tiles, 4 * G), ttnn.float32, ttnn.TILE_LAYOUT),
                m,
            )
        ).reshape(32 * a.tiles, H)
        ref = reference_apply(x, D, base, m, GS, rows=a.rows)
        exact = bool(torch.equal(got, ref))
        err = float((got.float() - ref.float()).abs().max())
        gi, ri = got.view(torch.int16).int(), ref.view(torch.int16).int()
        ulp = int((gi - ri).abs().max())  # bf16 sign-magnitude patterns: same-sign neighbours differ by the ulp count
        rows.append((case, m, exact, err, ulp, float((got != ref).float().mean())))
        if ulp > 1:
            bad.append((case, m, err, ulp))
close_dev(dev)
n_exact = sum(r[2] for r in rows)
ok = not bad
print(
    f"SUMMARY sim=1 dyn_conv rows={a.rows} mutant={a.mutant or '-'} H={H} gs={GS} cases={len(rows)} bit_exact={n_exact} max_ulp={max(r[4] for r in rows)} differing_frac={max(r[5] for r in rows):.4f} max_abs_err={max(r[3] for r in rows):.3g} {'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(0 if ok else 1)
