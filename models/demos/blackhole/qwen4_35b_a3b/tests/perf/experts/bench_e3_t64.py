# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-64 / E3: the stock ``moe_compute`` chain (StockExperts, EP4 geometry of chip 1) at T tokens (T=64 = B=32 users x MTP k=1 rows), PCC vs the oracle.
Functional only (simulator or ONE chip); timing needs a chip:  bench_e3_t64.py --tokens 64 --tail legacy|lean --sharded 0|1 --ohsd N --cases 3 --out f.jsonl
Every exception is a finding: it is recorded verbatim and the script exits 1."""

import argparse
import dataclasses
import json
import traceback

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=64)
ap.add_argument("--tail", default="legacy", choices=["legacy", "lean"])
ap.add_argument("--sharded", type=int, default=0)
ap.add_argument("--ohsd", type=int, default=1)
ap.add_argument("--cases", type=int, default=3)
ap.add_argument("--fidelity", default="LoFi")
ap.add_argument("--out", required=True)
ap.add_argument("--save", default="", help="save every case's output bits (a simulator run)")
ap.add_argument("--ref", default="", help="a .pt saved by --save: bit-compare every case with it (mismatch = finding)")
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


geo = dataclasses.replace(es.ep4(), tokens=a.tokens)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
rc = 0
rec(ev="open", tokens=a.tokens, tail=a.tail, sharded=a.sharded, ohsd=a.ohsd, expected_rows=geo.expected_rows)
try:
    se = es.StockExperts(
        mesh,
        geo,
        math_fidelity=getattr(ttnn.MathFidelity, a.fidelity),
        fp32_dest_acc_en=True,
        tail=a.tail,
        sharded_out=bool(a.sharded),
        ohsd=a.ohsd,
    )
    cases = es.routing_cases(geo)[: a.cases]
    got, ref = [], (torch.load(a.ref) if a.ref else None)

    def grab(out):  # eager, post-op hook: the block's output rows as they are (bf16 bits)
        got.append(se.read(out).to(torch.bfloat16).contiguous().view(torch.int16).clone())
        return out

    mismatch = []
    for i, row in enumerate(es.run_pcc(se, cases, repeats=1, post=grab)):
        if ref is not None:
            row["sim_equal"] = bool(torch.equal(got[i], ref[i]))
            if not row["sim_equal"]:
                mismatch.append(row["case"])
        rec(ev="pcc", **row)
        assert row["finite"] and row["pcc_dev_weights"] > 0.99, f"anomaly: {row}"
    if a.save:
        torch.save(got, a.save)
    rec(ev="sim_ref", mismatch=mismatch)
    combine = se._moe_compute(*(se.pin_l1_routing() or (se._idx_l1, se._scores_l1))) if a.sharded else None
    rec(ev="combine", shape=None if combine is None else list(combine.shape))
except Exception as e:  # noqa: BLE001  a finding, verbatim
    rec(ev="exception", type=type(e).__name__, text=str(e)[:3000], tb=traceback.format_exc()[-1500:])
    rc = 1
finally:
    rec(ev="closing")
    ttnn.close_mesh_device(mesh)
raise SystemExit(rc)
