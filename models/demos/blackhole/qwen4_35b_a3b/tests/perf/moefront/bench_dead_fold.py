# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_MF_DEAD_FOLD`` check, ONE chip (sim or silicon): the dead rows (>= 2B) routed by token 0's logits INSIDE moe_front (``FrontOpts.live_tokens`` = 2B)
against the current WP5 fill (the 0/1 [32,32] matmul on the MoE input, ``V2Ctx.fill_dead``, ``live_tokens`` = 32).  Run on the simulator first:
  bin/sim.sh run <task> -- python bench_dead_fold.py --mode front|block --live 4 --out <jsonl> [--save x.pt | --ref x.pt]
  silicon (alone in its process, canary after): chips.sh run ... timeout -s TERM 300 python bench_dead_fold.py --mode front --noc-json <probe json> ...
front: the front alone.  Arms on the same x (live rows random, dead rows zero as in the model after the PLE injection): nofill (no lever), fill (matmul), fold (live_tokens 2B),
  fold_junk (junk in the dead rows of x: routing must not look at them), and the BROKEN variants m_plus1 / m_minus1 (live_tokens off by one) and m_rowc (live_tokens 32 = the
  dead row reads its own row), each of which the idx / scores compare must catch.  Compared against the fill arm: idx / scores (DRAM and the drain-core L1 shards) bit-equal on all
  32 rows, x_rows / shared bit-equal on the live rows; fold: the dead rows of x_rows / shared are exact zeros.
block: the model's MoeBlock (fused front + moe_compute + R1 tail, LoFi experts), the same arms: the tail output (the block partial) must be bit-equal on the live rows;
  the busiest chip's active-expert count A (from the routing) is reported for nofill / fill / fold and must be equal for fill / fold.
One JSON line per record; ``--save`` / ``--ref``: the arms' output bits of a simulator run / compared with it on silicon (first-call bit compare)."""

import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as F
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["front", "block"])
ap.add_argument("--live", type=int, default=4, help="live users B: the live rows are 0..2B-1 (MTP k = 1)")
ap.add_argument("--rows", type=int, default=0, help="live ROWS instead of 2 x --live (k = 2 | 3: 12 / 16 / 24)")
ap.add_argument("--batches", type=int, default=2)
ap.add_argument("--chip", type=int, default=1)  # the chip role of the EP4 layout (the shared slice / expert range)
ap.add_argument("--router-scale", type=float, default=1.0)
ap.add_argument(
    "--noc-json", default="", help="the probe rung's NoC map (silicon); empty: the host API map (simulator)"
)
ap.add_argument("--save", default="")
ap.add_argument("--ref", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
fo = open(a.out, "a")
ROWS = 32
N = a.rows or 2 * a.live  # live rows
assert 1 <= N < ROWS, "no dead rows"


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def bits(t):
    return t.to(torch.bfloat16).contiguous().view(torch.int16)


def upload_x(mesh, x):
    return ttnn.from_torch(
        x.reshape(1, 1, *x.shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def draw(seed, dead):
    """live rows random, dead rows zero (``dead="zero"``, the model) or junk."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(ROWS, 2048, generator=g).bfloat16()
    junk = (torch.randn(ROWS, 2048, generator=g) * 7).bfloat16()
    x[N:] = 0 if dead == "zero" else junk[N:]
    return x


def active(idx, local):
    """active experts of each chip (ids // local) for the 32 rows, and the busiest chip's."""
    per = [len({int(e) for e in idx.flatten().tolist() if int(e) // local == c}) for c in range(256 // local)]
    return per, max(per)


SAVED, REF, MISMATCH = {}, (torch.load(a.ref) if a.ref else {}), []
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rec(
    ev="open",
    mode=a.mode,
    live_rows=N,
    cluster=str(ttnn.cluster.get_cluster_type()),
    grid=str(mesh.compute_with_storage_grid_size()),
)
try:
    geo = es.Geo.from_config(es.load_config(), ep=4, chip=a.chip)
    local = geo.local_experts
    w = mb.BlockWeights.random(geo.cfg, seed=3, router_scale=a.router_scale)
    rs_mm = mtp_v2.RowShift(mesh, a.live)  # the op V2Ctx.fill_dead uses (HiFi4 fp32-acc matmul of a 0/1 matrix)
    fill_m = torch.zeros(ROWS, ROWS)
    fill_m[:N, :N] = torch.eye(N)
    fill_m[N:, 0] = 1  # == mtp_v2.dead_fill_matrices / mtp_vk.dead_fill_matrix
    p_fill = mtp_v2._dev(mesh, fill_m.reshape(1, 1, ROWS, ROWS))
    api = mf.api_noc_map(mesh)
    if a.noc_json:
        probed = {tuple(int(v) for v in k.split(",")): tuple(v) for k, v in json.load(open(a.noc_json)).items()}
        assert probed == api, "probed NoC map != host API map: do NOT run moe_front"
    sh = (a.chip * 128, (a.chip + 1) * 128)
    arms = {  # name: (x kind, live_tokens)
        "nofill": ("zero", ROWS),
        "fill": ("fill", ROWS),
        "fold": ("zero", N),
        "fold_junk": ("junk", N),
        "m_plus1": ("zero", min(N + 1, ROWS)),
        "m_minus1": ("zero", N - 1),
        "m_rowc": ("zero", ROWS),  # a dead row reads its own row (= nofill's routing): broken by construction
    }
    BROKEN = ("m_plus1", "m_minus1", "m_rowc")

    def x_for(kind, xt_zero, xt_junk):
        if kind == "fill":
            return rs_mm._mm(p_fill, xt_zero)
        return xt_junk if kind == "junk" else xt_zero

    if a.mode == "front":
        fopts = mf.FrontOpts(
            router_dtype="bf16", shared_dtype="bf8", partial_dtype="fp32", shared_fidelity="HiFi4", do_dbg=False
        )  # the model's front (moe_front_flag.block_opts): fp32 partials
        weights = mf.upload_weights(
            mesh,
            w.router,
            w.sh_gate[sh[0] : sh[1]],
            w.sh_up[sh[0] : sh[1]],
            w.sh_sg,
            w.sh_down[:, sh[0] : sh[1]],
            fopts,
        )
        routing_l1 = mf.routing_l1_config(mesh)
        g0 = routing_l1.shard_spec.grid.ranges()[0].start
        grid = mesh.compute_with_storage_grid_size()
        layout = mf.Layout(api, (g0.x, g0.y), (grid.x, grid.y))
        front = mf.MoeFront(mesh, weights, routing_l1, fopts, layout=layout)
        bad = 0
        for d in range(a.batches):
            x0, xj = draw(40 + d, "zero"), draw(40 + d, "junk")
            xt0, xtj = upload_x(mesh, x0), upload_x(mesh, xj)
            outs = {}
            for name, (kind, lt) in arms.items():
                front.set_live_tokens(lt)
                front.reset_status()
                xin = x_for(kind, xt0, xtj)
                res = front(xin)
                ttnn.synchronize_device(mesh)
                st = front.read_status()
                if not st["ok"]:
                    raise SystemExit(f"ANOMALY: status of {name} draw {d}: {st}")
                outs[name] = {
                    k: host(res[k]).clone() for k in ("idx", "scores", "idx_l1", "scores_l1", "x_rows", "shared")
                }
                outs[name]["idx"] = outs[name]["idx"].reshape(32, 8).to(torch.int64)
                outs[name]["idx_l1"] = outs[name]["idx_l1"].reshape(32, 8).to(torch.int64)
                outs[name]["scores"] = outs[name]["scores"].reshape(32, 8)
                outs[name]["scores_l1"] = outs[name]["scores_l1"].reshape(32, 8)
                outs[name]["x_rows"] = outs[name]["x_rows"].reshape(32, 2048)
                outs[name]["shared"] = outs[name]["shared"].reshape(-1, 2048)[:32]
                if kind == "fill":
                    ttnn.deallocate(xin)
            ref_o = outs["fill"]
            for name in arms:
                o = outs[name]
                r = dict(
                    ev="front_cmp", draw=d, arm=name, live_tokens=arms[name][1],
                    idx_equal_all=bool(torch.equal(o["idx"], ref_o["idx"])),
                    scores_equal_all=bool(torch.equal(bits(o["scores"]), bits(ref_o["scores"]))),
                    idx_l1_equal_all=bool(torch.equal(o["idx_l1"], ref_o["idx_l1"])),
                    scores_l1_equal_all=bool(torch.equal(bits(o["scores_l1"]), bits(ref_o["scores_l1"]))),
                    idx_dead_rows_differ=int((o["idx"][N:] != ref_o["idx"][N:]).any(-1).sum()),
                    idx_live_rows_differ=int((o["idx"][:N] != ref_o["idx"][:N]).any(-1).sum()),
                    x_rows_live_equal=bool(torch.equal(bits(o["x_rows"][:N]), bits(ref_o["x_rows"][:N]))),
                    shared_live_equal=bool(torch.equal(bits(o["shared"][:N]), bits(ref_o["shared"][:N]))),
                    x_rows_dead_zero=bool((o["x_rows"][N:] == 0).all()),
                    shared_dead_zero=bool((o["shared"][N:] == 0).all()),
                    A_per_chip=active(o["idx"], local)[0], A_busiest=active(o["idx"], local)[1],
                )  # fmt: skip
                full_eq = (
                    r["idx_equal_all"] and r["scores_equal_all"] and r["idx_l1_equal_all"] and r["scores_l1_equal_all"]
                )
                live_eq = r["x_rows_live_equal"] and r["shared_live_equal"]
                r["routing_matches_fill"] = full_eq
                if name in ("fold", "fold_junk"):
                    r["verdict"] = (
                        "PASS" if full_eq and live_eq and r["A_busiest"] == active(ref_o["idx"], local)[1] else "FAIL"
                    )
                elif name in BROKEN:
                    r["verdict"] = "CAUGHT" if not full_eq else "NOT_CAUGHT"
                else:
                    r["verdict"] = "baseline"
                if name == "fold":
                    r["verdict_dead_zero"] = r["x_rows_dead_zero"] and r["shared_dead_zero"]
                bad += r["verdict"] in ("FAIL", "NOT_CAUGHT")
                rec(**r)
                SAVED[f"front_d{d}_{name}"] = {
                    k: bits(v).clone() if v.dtype.is_floating_point else v.clone() for k, v in o.items()
                }
            # the silicon / simulator bit compare (first-call): every arm's outputs against the saved run
            for name in arms:
                key = f"front_d{d}_{name}"
                if key in REF:
                    eq = {k: bool(torch.equal(SAVED[key][k], REF[key][k])) for k in SAVED[key]}
                    rec(ev="ref_cmp", key=key, all_equal=all(eq.values()), per_output=eq)
                    if not all(eq.values()):
                        MISMATCH.append(key)
        rec(ev="front_total", failures=bad)
        if bad:
            raise SystemExit(f"{bad} arms failed or a broken variant was NOT caught")
    else:
        B = a.live
        se = es.StockExperts(
            mesh, geo, tail="lean", route="pinned", sharded_out=True, ohsd=8, fp32_dest_acc_en=True,
            math_fidelity=getattr(ttnn.MathFidelity, F.experts_fidelity("HiFi4")),
        )  # fmt: skip
        blk = mb.MoeBlock(mesh, se, w, a.chip, F.block_opts(B))
        assert blk.front is not None and blk.tail is not None, "the model's block: front + R1 tail"
        bad = 0
        for d in range(a.batches):
            x0, xj = draw(60 + d, "zero"), draw(60 + d, "junk")
            xt0, xtj = upload_x(mesh, x0), upload_x(mesh, xj)
            outs = {}
            for name, (kind, lt) in arms.items():
                assert blk.set_dead_live(lt)
                blk.front.reset_status()
                xin = x_for(kind, xt0, xtj)
                out = blk.block(xin, keep_routing=True)
                ttnn.synchronize_device(mesh)
                st = blk.front.read_status()
                if not st["ok"]:
                    raise SystemExit(f"ANOMALY: front status of {name} draw {d}: {st}")
                rows = (
                    host(out).reshape(-1, 2048)[:32].clone()
                )  # the tail's output is persistent: read before the next launch
                idx = blk.last_routing[0].reshape(32, 8)
                outs[name] = dict(out=rows, idx=idx, scores=blk.last_routing[1].reshape(32, 8))
                if kind == "fill":
                    ttnn.deallocate(xin)
            ref_o = outs["fill"]
            a_ref = active(ref_o["idx"], local)
            for name in arms:
                o = outs[name]
                A = active(o["idx"], local)
                r = dict(
                    ev="block_cmp", draw=d, arm=name, live_tokens=arms[name][1],
                    out_live_bit_equal=bool(torch.equal(bits(o["out"][:N]), bits(ref_o["out"][:N]))),
                    out_dead_bit_equal=bool(torch.equal(bits(o["out"][N:]), bits(ref_o["out"][N:]))),
                    out_finite=bool(torch.isfinite(o["out"]).all()),
                    out_dead_zero=bool((o["out"][N:] == 0).all()),
                    idx_equal_all=bool(torch.equal(o["idx"], ref_o["idx"])),
                    scores_equal_all=bool(torch.equal(bits(o["scores"]), bits(ref_o["scores"]))),
                    A_per_chip=A[0], A_busiest=A[1], A_busiest_fill=a_ref[1],
                    max_abs_live=float((o["out"][:N] - ref_o["out"][:N]).abs().max()),
                )  # fmt: skip
                same_route = r["idx_equal_all"] and r["scores_equal_all"]
                if name in ("fold", "fold_junk"):
                    ok = r["out_live_bit_equal"] and same_route and A[1] == a_ref[1] and r["out_finite"]
                    r["verdict"] = "PASS" if ok else "FAIL"
                elif name in BROKEN:
                    r["verdict"] = "CAUGHT" if not (same_route and r["out_live_bit_equal"]) else "NOT_CAUGHT"
                else:
                    r["verdict"] = "baseline"
                bad += r["verdict"] in ("FAIL", "NOT_CAUGHT")
                rec(**r)
                SAVED[f"block_d{d}_{name}"] = {
                    k: bits(v).clone() if v.dtype.is_floating_point else v.clone() for k, v in o.items()
                }
            for name in arms:
                key = f"block_d{d}_{name}"
                if key in REF:
                    eq = {k: bool(torch.equal(SAVED[key][k], REF[key][k])) for k in SAVED[key]}
                    rec(ev="ref_cmp", key=key, all_equal=all(eq.values()), per_output=eq)
                    if not all(eq.values()):
                        MISMATCH.append(key)
        rec(ev="block_total", failures=bad)
        if bad:
            raise SystemExit(f"{bad} arms failed or a broken variant was NOT caught")
finally:
    if a.save:
        torch.save(SAVED, a.save)
    rec(ev="closing", saved=a.save or None, arms=len(SAVED), ref_mismatch=MISMATCH)
    ttnn.close_mesh_device(mesh)
