# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA WP3 API check (ONE chip via chips.sh): ``QsaShard(rows_per_user=2, users=8, live_total=B)`` + ``set_lane_pos`` + ``mixer`` for both DP pairs (chips 0 and 2
weights, one after the other) at B = 12 users: pair 0 serves users 0..7 (rows 0..15), pair 1 users 8..11 (rows 16..23), per-lane positions of the FULL 32-row tile,
dead lanes exactly 0. Both rows of every user vs the oracle (rows 0 / 1 = tokens n / n + 1, one accept (+2) then one reject (+1) round)."""
import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--hist", type=int, default=4096)
ap.add_argument("--B", type=int, default=12)
ap.add_argument(
    "--balanced", type=int, default=0
)  # 1: B / 2 live users on EACH pair (live_users=) instead of pair 0 first (live_total=)
a = ap.parse_args()
torch.set_num_threads(8)
w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
H = w.dims.hidden_size
dev = open_dev(300)
fo = open(a.out, "a")
g = torch.Generator().manual_seed(5)
cos, sin = qd.rope_table_cfg(w.dims, a.hist + 64)
for chip in (0, 2):  # pair 0 head 0, pair 1 head 0
    pair = chip // 2
    hist = (
        a.hist + 4 * pair
    )  # pair 1's users are 4 positions ahead: per-lane positions of the FULL tile, sliced per pair
    case = qd.make_case(w, users=a.B, hist=hist, steps=6, seed=2 + pair)
    ws = w.chip_shard(geom, chip)
    kw = dict(live_users=a.B // 2) if a.balanced else dict(live_total=a.B)
    sh = L.QsaShard(dev, ws, None, chip, users=8, rows_per_user=2, **kw)
    per = a.B // 2 if a.balanced else 8
    mine = slice(per * pair, min(a.B, per * pair + per))  # this pair's users
    nu = mine.stop - mine.start
    assert sh.live == nu and sh.row0 == 16 * pair
    pad = lambda t: torch.cat([t, torch.zeros(8 - nu, *t.shape[1:], dtype=t.dtype)]) if nu < 8 else t  # noqa: E731
    keys, values, raw = (pad(case[k][mine][:, :1] if k != "raw" else case[k][mine]) for k in ("keys", "values", "raw"))
    sh.load_history(keys[:, :1], values[:, :1], qd.pool_blocks(raw, cos, sin, ws.index_k_norm, ws.eps))
    orc = qd.Oracle(ws, qd.shard_case(case, w, mine, 0), nu, hist, 6)
    n = hist
    for rnd, adv in enumerate((2, 1)):
        h = [case["hidden"][2 * rnd][mine], case["hidden"][2 * rnd + 1][mine]]
        x = torch.randn(32, H, generator=g).bfloat16()
        for r in range(2):
            x[sh.row0 + r : sh.row0 + 2 * nu : 2] = h[r]
        lane_pos = [0] * 32  # the full tile's position list; every chip gets the same list
        for p in range(2):
            for u in range(8):
                for r in range(2):
                    lane_pos[16 * p + 2 * u + r] = n + r - 4 * (pair == 1 and p == 0) + 4 * (pair == 0 and p == 1)
        sh.set_lane_pos(lane_pos, cos, sin)
        blk = ttnn.from_torch(x.reshape(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        out = ttnn.to_torch(sh.mixer(blk))[0, 0].float()
        ttnn.synchronize_device(dev)
        rec = dict(chip=chip, pair=pair, round=rnd, n=n, live=sh.live, row0=sh.row0)
        dead = [r for r in range(32) if not sh.row0 <= r < sh.row0 + 2 * nu]
        rec["dead_absmax"] = float(out[dead].abs().max())
        rec["nan"] = bool(torch.isnan(out).any())
        o0 = orc.step(h[0])
        snap = (orc.state, orc.length)
        o1 = orc.step(h[1])
        for r, o in enumerate((o0, o1)):
            rec[f"pcc_out_r{r}"] = round(qd.pcc(out[sh.row0 + r : sh.row0 + 2 * nu : 2], o[0].float()), 6)
        if adv == 1:
            orc.state, orc.length = snap
        n += adv
        print(json.dumps(rec), flush=True)
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
    sh.chain.close()
ttnn.synchronize_device(dev)
ttnn.close_mesh_device(dev)
