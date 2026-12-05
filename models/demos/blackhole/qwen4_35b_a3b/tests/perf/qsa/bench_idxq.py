# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA: is the indexer slower after the fused index_tail (33.5 -> 37.6 us in the chain) because of the query DATA or because of the buffer?
One process: index query iqr from the stock chain (A) and from qsa_q4.index_tail4 (B) on the same inputs; compare values; time indexer_score_dsa on
A (fresh device copy), B (fresh copy) and B in place (the tensor index_tail4 allocated)."""
import argparse
import json

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import TILE, QsaChipStock, QsaShape, StepInputs

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
U, pos = 16, 8191
hist = pos - 3
case = qd.make_case(w, users=U, hist=hist, steps=4, seed=3)
ws = w.chip_shard(geom, 0)
shape = QsaShape.from_dims(ws.dims, users=U, ctx=8320, pad_to=2112)
dev = open_dev(300)
chain = QsaChipStock(dev, ws, shape, 0, sdpa_chunk=96, fused=True, mask_out=False, idx_tail=False)
cos, sin = qd.rope_table_cfg(ws.dims, hist + 16)
chain.load_history(
    case["keys"][:, :1], case["values"][:, :1], qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)
)
chain.set_inputs(StepInputs(shape, 0, cos, sin).host(pos))
chain.set_hidden(case["hidden"][0].reshape(U, -1).repeat(2, 1)[:TILE])
steps = dict(chain.steps())
for n in ("proj", "split", "index_q"):
    steps[n]()
A = ttnn.to_torch(chain.t["iqr"]).float()
chain._free("iqr")
chain.idx_tail = True
B_steps = dict(chain.steps())
B_steps["index_tail"]()
Bt = chain.t["iqr"]
B = ttnn.to_torch(Bt).float()
rec = dict(
    max_abs_diff=float((A - B).abs().max()),
    a_absmean=float(A.abs().mean()),
    b_absmean=float(B.abs().mean()),
    a_zero_frac=float((A == 0).float().mean()),
    b_zero_frac=float((B == 0).float().mean()),
)
print(json.dumps(rec), flush=True)
open(a.out, "a").write(json.dumps(rec) + "\n")
tile = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
A_dev = ttnn.from_torch(A.bfloat16(), **tile)
B_dev = ttnn.from_torch(B.bfloat16(), **tile)


def run_with(q):
    def fn():
        return ttnn.experimental.indexer_score_dsa(
            q,
            chain.idx_flat,
            chain.index_gate,
            chunk_start_idx=shape.users * shape.block_rows - TILE,
            compute_kernel_config=chain.ckc_idx,
            seq_shard_axes=[0],
            **chain.idx_kw,
        )

    return fn


for name, q in (("A_copy", A_dev), ("B_copy", B_dev), ("B_inplace", Bt), ("A_copy2", A_dev)):
    r = trace_time(dev, run_with(q), reps=5, secs=0.8, min_windows=8, replays=3)
    r["q"] = name
    print(json.dumps(r), flush=True)
    open(a.out, "a").write(json.dumps(r) + "\n")
ttnn.close_mesh_device(dev)
