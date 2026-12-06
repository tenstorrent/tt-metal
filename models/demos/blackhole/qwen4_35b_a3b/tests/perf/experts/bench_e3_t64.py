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
ap.add_argument(
    "--real", default="", help="a b5 acc .pt (route_idx/route_scores per layer): real-text routing cases (PCC + timing)"
)
ap.add_argument(
    "--mtp_users",
    type=int,
    default=0,
    help="real-text rows of N users x 2 MTP rows (steps t, t+1, user-major, tokens = 2N); default: tokens = 64 uses all 32 users, tokens <= 32 the first rows of step t",
)
ap.add_argument("--layers", default="28,33,39")
ap.add_argument(
    "--steps", default="8,40", help="decode steps t: T=64 rows = steps t,t+1 (user-major), T=32 rows = step t"
)
ap.add_argument(
    "--time", type=int, default=0, help="1: trace-time moe_compute (op_only) + the lean block per case (needs a chip)"
)
ap.add_argument("--cores", type=int, default=1, help="record the core set the placement picks")
ap.add_argument(
    "--active_sweep",
    default="",
    help="profile run: exactly A active local experts per call for each A in this list (A <= 8 x tokens)",
)
ap.add_argument(
    "--op_only",
    type=int,
    default=0,
    help="1: moe_compute alone (time + finite check), no tail / PCC (needed for tokens < 32)",
)
ap.add_argument(
    "--pcc", type=int, default=1, help="0: skip the PCC cases of the first phase (tokens < 32 have no lean tail)"
)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


geo = dataclasses.replace(es.ep4(), tokens=a.tokens)
G, PER = geo.global_experts, geo.local_experts  # 256 experts, 64 per chip (EP4)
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
    cases = es.routing_cases(geo)[: a.cases] if a.pcc else []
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
    if a.pcc:
        combine = se._moe_compute(*(se.pin_l1_routing() or (se._idx_l1, se._scores_l1))) if a.sharded else None
        rec(ev="combine", shape=None if combine is None else list(combine.shape))

    # ---------------------------------------------------------------- core set the placement picks (this chip)
    if a.cores:
        h = geo.hidden
        info = dict(ev="cores", tokens=a.tokens, ohsd=a.ohsd, compute_grid=str(mesh.compute_with_storage_grid_size()))
        for key, fn in (
            (
                "drain_core",
                lambda: ttnn.experimental.get_moe_tilize_drain_core(mesh, a.ohsd, es.auto_output_width_shard_dim(h), h),
            ),
            (
                "combine_cores",
                lambda: ttnn.experimental.get_moe_combine_cores(mesh, a.ohsd, es.auto_output_width_shard_dim(h), h),
            ),
            (
                "worker_bbox",
                lambda: ttnn.experimental.get_moe_worker_mcast_bounding_box(
                    mesh, a.ohsd, es.auto_output_width_shard_dim(h), h
                ),
            ),
        ):
            try:
                v = fn()
                info[key] = [str(c) for c in v] if isinstance(v, (list, tuple)) else str(v)
                info[key + "_n"] = len(v) if isinstance(v, (list, tuple)) else 1
            except Exception as e:  # noqa: BLE001
                info[key] = f"ERR {type(e).__name__}: {str(e)[:300]}"
        sg = se.out_mem.shard_spec.grid if a.sharded else None
        info["combine_buffer_shard_grid"] = None if sg is None else str(sg)
        info["combine_buffer_shards"] = None if sg is None else sg.num_cores()
        try:
            if sg is not None:
                shard_cores = {(c.x, c.y) for c in ttnn.corerange_to_cores(sg)}
                comb = {
                    (c.x, c.y)
                    for c in ttnn.experimental.get_moe_combine_cores(mesh, a.ohsd, es.auto_output_width_shard_dim(h), h)
                }
                info["combine_buffer_shard_cores"] = sorted(shard_cores)
                info["combine_buffer_vs_combine_cores_overlap"] = sorted(shard_cores & comb)
        except Exception as e:  # noqa: BLE001
            info["overlap_err"] = f"{type(e).__name__}: {str(e)[:200]}"
        rec(**info)

    # ---------------------------------------------------------------- real-text routing (+ timing)
    if a.real or a.time or a.active_sweep:
        se.route, se.fill = (
            "pinned",
            False,
        )  # production-like: routing pre-placed in L1, no fill; op cost only depends on the routing
        cases2 = []  # (label, idx, scores, per-chip active/rows, chip*)
        if a.real:
            acc = torch.load(a.real, weights_only=False)
            for layer in [int(v) for v in a.layers.split(",")]:
                for t in [int(v) for v in a.steps.split(",")]:
                    ri, rs = acc["route_idx"][layer], acc["route_scores"][layer]
                    n_u = a.mtp_users or (32 if a.tokens == 64 else 0)
                    if n_u:  # users x 2 MTP rows, user-major (the first n_u users)
                        assert a.tokens == 2 * n_u, f"--tokens {a.tokens} must be 2 x users {n_u}"
                        idx = ri[t : t + 2, :n_u].transpose(0, 1).reshape(2 * n_u, -1).to(torch.int64)
                        sc = rs[t : t + 2, :n_u].transpose(0, 1).reshape(2 * n_u, -1).float()
                    else:  # plain: the first `tokens` rows (users) of step t
                        idx, sc = ri[t][: a.tokens].to(torch.int64), rs[t][: a.tokens].float()
                    cases2.append((f"real_L{layer}_t{t}", idx, sc))
        gr = torch.Generator().manual_seed(11)
        for i in range(0 if a.active_sweep else 3):  # pessimistic bound: uniform random routing
            idx, sc = es.route_random(gr, geo)
            cases2.append((f"uniform{i}", idx.to(torch.int64), sc))
        gs = torch.Generator().manual_seed(13)
        for n in [int(v) for v in a.active_sweep.split(",") if v]:
            if n > min(PER, a.tokens * geo.top_k):
                rec(ev="skip", case=f"active{n}", reason=f"A={n} > min({PER}, tokens*top_k={a.tokens * geo.top_k})")
                continue
            idx, sc = es.route_active(gs, geo, n)
            cases2.append((f"active{n}", idx.to(torch.int64), sc))
        for name, idx, sc in cases2:
            per_chip = []
            for c in range(G // PER):
                m = (idx >= c * PER) & (idx < (c + 1) * PER)
                per_chip.append((int(torch.unique(idx[m]).numel()), int(m.sum())))
            cstar = (
                geo.local_lo // PER
                if name.startswith("active")
                else max(range(len(per_chip)), key=lambda c: per_chip[c][0])
            )  # sweep cases: exactly A on THIS geo's chip
            # place the busiest chip's experts onto this device's weights (ring shift keeps the others off-chip)
            idx_r = (idx - cstar * PER + geo.local_lo) % G
            x = torch.randn(geo.tokens, geo.hidden, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
            se.set_inputs(x, idx_r, sc)
            row = dict(
                ev="real" if name.startswith("real") else ("active" if name.startswith("active") else "uniform"),
                case=name,
                tokens=a.tokens,
                A_chip=[p[0] for p in per_chip],
                rows_chip=[p[1] for p in per_chip],
                busiest_chip=cstar,
                A=per_chip[cstar][0],
                rows=per_chip[cstar][1],
            )
            if a.time:
                for label, fn in (("moe_compute", se.op_only),) + (
                    () if a.op_only else (("lean_block", lambda: se.block(True)),)
                ):
                    _first, med, mn, mx = es.time_trace(mesh, fn, reps=10, windows=12)
                    row[label] = dict(us=round(med, 1), min_us=round(mn, 1), max_us=round(mx, 1))
            if a.op_only:  # moe_compute alone: finite combine buffer, no tail / oracle (tokens < 32 have no lean tail)
                comb = se.op_only()
                ttnn.synchronize_device(mesh)
                row["finite"] = bool(torch.isfinite(ttnn.to_torch(ttnn.get_device_tensors(comb)[0]).float()).all())
                rec(**row)
                assert row["finite"], f"anomaly: {row}"
                continue
            ref_q = es.reference_partial(
                x, idx_r, sc, *[es.quantize_like_device(w, se.wdtype) for w in (se.w0, se.w1, se.w2)], geo
            )
            se.fill = True  # the eager PCC call keeps the production-safe fill; timing above ran without it
            out = se.block(True)
            se.fill = False
            ttnn.synchronize_device(mesh)
            got = se.read(out)
            ttnn.deallocate(out)
            row["pcc_dev_weights"] = es.pcc(got, ref_q)
            row["finite"] = bool(torch.isfinite(got).all())
            rec(**row)
            assert row["finite"] and row["pcc_dev_weights"] > 0.99, f"anomaly: {row}"
except Exception as e:  # noqa: BLE001  a finding, verbatim
    rec(ev="exception", type=type(e).__name__, text=str(e)[:3000], tb=traceback.format_exc()[-1500:])
    rc = 1
finally:
    rec(ev="closing")
    ttnn.close_mesh_device(mesh)
raise SystemExit(rc)
