# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 3: ``ttnn/draft/mesh.py`` ``MeshDrafter`` against ``LockstepDrafter`` on the ttsim simulator (one chip: no CCL, no mesh). NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_mesh -t 3000 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/mesh_drafter_sim.py [--mode views|spmd1] [--rounds N]

``--mode views`` (tp 4 fixture of ``draft_sim_check``): the mesh drafter is tp ``ViewRank`` ranks of one device whose weights come through ``place.stack_ranks`` / ``PerRank`` (the constructor path of the real 1 x 4 mesh) and whose selector
is the split one (per-chip top-16 read, host merge, per-chip codebook rows, device words): everything the SPMD drafter runs except the mesh calls. ``--mode spmd1``: tp 1, ONE rank object on the 1 x 1 MESH device of the simulator
(``place.Mesh``: ``PerDevice`` uploads, replicated tensors, SPMD ops, no all-reduce). ``--mode mesh4`` (SILICON, the first cell of ``ke_ge4_window.sh``: the REAL 1 x 4 ring, tp 4 fixture): ONE SPMD rank object
on the 4 chips, ``ttnn.all_reduce`` on the ring, per-chip top-16 read; the reference is a ``LockstepDrafter`` whose 4 ranks are replicated on every chip (each chip runs the whole lockstep), gates: hidden PCC >= 0.999
(the ring all-reduce adds in another order than the lockstep sum: not bit-equal) and the SELECTOR bit-equal on one shared hidden (the reference's ``selector_lockstep`` fed the mesh drafter's selected rows gives the mesh drafter's
proposals; with --trace the hidden is judged on those rows); the plain ref-vs-mesh proposals fraction is reported only (the random fixture's scores are near-tied: isolated flips). ``--mock``: a MOCK 1 x 4 cluster, host API only. Reference in all modes: ``LockstepDrafter`` built the stock way (``shard_weights`` per rank, ``selector_lockstep``).
Same lanes / rounds as ``drafter_sim_check`` (first draft without taps, random ADV, K cycling 7 / 3 / 5 / 4, one dead lane round, a cold lane at position 40, slot-list taps on even rounds); per round the proposals must be EQUAL
and the block hidden BIT-EQUAL, DLEN equal. One SUMMARY line, exit 0 iff all rounds pass."""

import argparse
import sys
import tempfile
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG, CFG_TP4, PROGRAM
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, close_ring, open_dev, open_ring
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter, RoundIn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.lockstep import selector_lockstep
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import build_mesh_drafter
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import Mesh
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lanes",
        type=int,
        default=4,
        choices=[4, 8, 16],
        help="D-759: B lanes of R = 32 / B block rows (B 4 keeps R 8)",
    )
    ap.add_argument("--mode", default="views", choices=["views", "spmd1", "mesh4"])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument(
        "--merge",
        default="host",
        choices=["host", "dev", "check", "devk", "checkk"],
        help="D-738 2b: the top-16 merge on the device (devmerge; the views stand-in concatenates the chips' keys on the one device) / both, compared per round",
    )
    ap.add_argument("--fused", default="v3")
    ap.add_argument(
        "--async-words",
        action="store_true",
        help="D-749 R4: every mesh round reads its words through ``words_async()`` (device-0 D2H + event) instead of the blocking read",
    )
    ap.add_argument(
        "--pcc",
        action="store_true",
        help="D-749 R2: the hidden is judged by PCC >= 0.999 and the proposals by an equal fraction >= 0.75 instead of bit-equal (a numerically different but correct variant, e.g. --fused v3,attn_decode --ref-fused v3)",
    )
    ap.add_argument(
        "--ref-fused",
        default=None,
        help="D-749: the FusedOpts spec of the REFERENCE drafter (default: --fused). E.g. --fused v3,stage_pack,host_lean --ref-fused v3: the packed / lean staging against the stock staging, bit-equal",
    )
    ap.add_argument("--k", type=int, default=0, help="one K for every round (so a traced stage reaches its capture)")
    ap.add_argument(
        "--trace",
        action="store_true",
        help="MeshDrafter(trace=True): the sim refuses the capture, the stages must fall back to eager and say so",
    )
    ap.add_argument(
        "--persistent-taps",
        action="store_true",
        help="the five tap slots are allocated once and rewritten in place every round (the K-G form; implied by --trace: a trace captures their addresses)",
    )
    ap.add_argument(
        "--mock",
        action="store_true",
        help="MOCK 1 x 4 cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH = blackhole_4xP150.yaml, no chip): nothing executes and every read is zeros, so only the host API is exercised (reads, uploads, SPMD op construction, all-reduce, carry); numerics not compared",
    )
    a = ap.parse_args(argv)
    B, n = a.lanes, 400
    LR = LANE_ROWS if B <= 4 else 32 // B  # D-759: rows per lane (8 = B 4, 4 = B 8, 2 = B 16)
    tp = 1 if a.mode == "spmd1" else 4
    CFG_ = CFG_TP4 if tp == 4 else CFG  # (tp 1: the single-KV-head fixture)
    t0 = time.time()
    d = synth_draft(tempfile.mkdtemp(), CFG_, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
    g = torch.Generator().manual_seed(2)
    embed = (torch.randn(CFG_.vocab, CFG_.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(CFG_.vocab, CFG_.hidden, generator=g) * 0.5).to(torch.bfloat16)
    ids = [torch.randint(0, 900, (n,), generator=g) for _ in range(B)]
    taps = [(torch.randn(CFG_.ntaps, n, CFG_.hidden, generator=g) * 0.7).to(torch.bfloat16) for _ in range(B)]
    raw = load_raw(d)
    dev = open_ring(128 if a.trace else 0) if a.mode == "mesh4" else open_dev()
    per = CFG_.vocab // tp
    opts = FusedOpts.from_spec(a.fused)
    ref_opts = FusedOpts.from_spec(a.ref_fused) if a.ref_fused else opts
    emb_t = ttnn.from_torch(
        embed, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ref = LockstepDrafter(
        [
            DraftFused(
                dev,
                shard_weights(raw, CFG_, tp, r),
                CFG_,
                lanes=B,
                lane_rows=LR,
                embed=emb_t,
                lm_head_shard=head[r * per : (r + 1) * per],
                opts=ref_opts,
                place=Mesh(dev) if a.mode == "mesh4" else None,
            )
            for r in range(tp)
        ]
    )
    print(f"reference up {time.time() - t0:.0f}s", flush=True)
    mesh = build_mesh_drafter(
        dev,
        raw,
        CFG_,
        emb_t,
        head,
        tp=tp,
        B=B,
        opts=opts,
        spmd=a.mode != "views",
        trace=a.trace,
        merge=a.merge,
        lane_rows=LR,
    )
    print(
        f"mesh drafter up ({a.mode}, tp {tp}, {len(mesh.ranks)} rank objects, spmd={mesh.spmd}) {time.time() - t0:.0f}s",
        flush=True,
    )
    start = ([0, 0, 0, 40] + [13 * u for u in range(4, B)])[:B]
    for dr in (ref, mesh):
        for u in range(B):
            dr.start_lane(u, start[u])
    p = list(start)
    rng = np.random.default_rng(5)
    bad, res = [], []
    slots = None
    ks = [a.k] if a.k else ([7, 3, 5, 4, 7, 5] if LR == 8 else [LR - 1, 1, LR - 1, 1, LR - 1, 1])
    for (
        r
    ) in (
        ref.ranks
    ):  # (the reference's lazily allocated per-K selection matrix would be a tensor allocated after a capture, alive across its replays: allocate before the first one)
        for k in set(ks):
            r.prep_k(k)
    for rnd in range(a.rounds):
        k = ks[rnd % len(ks)]
        live = np.ones(B, bool)
        if rnd == 3:
            live[2] = False
        if rnd == 0:
            tap_dev, adv = None, np.zeros(B, np.int64)
        else:
            adv = np.where(live, rng.integers(1, LR + 1, B), 0)
            rows = torch.zeros(CFG_.ntaps, B * LR, CFG_.hidden, dtype=torch.bfloat16)
            for u in range(B):
                for j in range(LR):
                    rows[:, j * B + u] = taps[u][:, p[u] + j] if live[u] else 0
            mk = lambda x, shape: ttnn.from_torch(
                x.reshape(shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if a.trace or a.persistent_taps:
                if slots is None:
                    slots = [mk(rows[j], (1, 1, B * LR, CFG_.hidden)) for j in range(CFG_.ntaps)]
                else:
                    for j, sl in enumerate(slots):
                        ttnn.copy_host_to_device_tensor(
                            ttnn.from_torch(
                                rows[j].reshape(1, 1, B * LR, CFG_.hidden).contiguous(),
                                dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT,
                            ),
                            sl,
                        )
                tap_dev = slots
            elif rnd % 2 == 0:
                tap_dev = [mk(rows[j], (1, 1, B * LR, CFG_.hidden)) for j in range(CFG_.ntaps)]
            else:
                tap_dev = mk(rows, (CFG_.ntaps, 1, B * LR, CFG_.hidden))
        pos = np.array(p)
        x_next = np.array([int(ids[u][p[u] + int(adv[u])]) for u in range(B)])
        rin = RoundIn(pos, np.maximum(adv, 1), x_next, live)
        # ORDER matters with --trace: the reference runs eagerly and allocates device tensors; one still alive when the mesh drafter's traces replay may sit on a freed intermediate of a trace and be overwritten
        # (tt-metal's unsafe allocation: G-E4 traced smoke, rounds 3.. read junk in the reference's ``last_hid``). So the reference's results go to the host and its device tensors are dropped BEFORE ``mesh.step``.
        r_out = ref.step(tap_dev, rin, k)
        dr_, nv_r = r_out.read()
        h_r = ref.ranks[0].place.read(ref.last_hid)
        rows_r = ref.ranks[0].place.read(ref.ranks[0].select_rows(ref.last_hid, k)) if a.mode == "mesh4" else None
        r_out = ref.last_hid = None
        m_out = mesh.step(tap_dev, rin, k)
        if a.async_words:  # D-749 R4: the non-blocking D2H + event first, ``read`` then consumes it
            mesh.words_async()
        dm_, nv_m = m_out.read()
        h_m = mesh.ranks[0].place.read(mesh.last_hid) if mesh.last_hid is not None else None
        extra = ""
        if a.mock:  # mock device: reads are zeros, nothing to compare (the host API ran: that was the point)
            eq = hid_eq = True
        elif a.mode == "mesh4":
            # the block is not bit-equal (the ring all-reduce adds in another order): hidden PCC >= 0.999. The proposals of the two drafters then differ at near-tied scores of the random fixture
            # (isolated flips that cascade through the walk; informational: ``prop_frac``). The SELECTOR (per-chip top-16, host merge, codebook rows + their all-reduce, walk) is judged on ONE shared input:
            # the reference's selector fed the mesh drafter's own selected rows must give the mesh drafter's proposals BIT-EQUAL (the codebook all-reduce adds zero rows: exact in any order).
            # With --trace the mesh drafter does not expose its hidden (``last_hid`` is None: a traced stage returns persistent tensors only), the hidden is judged on ``rows[k]`` (the persistent selected rows B
            # reads: exactly what the production round consumes).
            def pcc_of(x, y):
                return float(torch.corrcoef(torch.stack([x.float().flatten(), y.float().flatten()]))[0, 1])

            pcc_hid = pcc_of(h_r, h_m) if h_m is not None else float("nan")
            pcc_rows = pcc_of(rows_r, mesh.ranks[0].place.read(mesh.rows[k]))
            hid_eq = pcc_rows >= 0.999 and (a.trace or pcc_hid >= 0.999)
            sel = np.asarray(selector_lockstep(ref.ranks, None, x_next, k, rows=mesh.rows[k]))
            eq = bool((sel[live] == dm_[live]).all())
            prop_frac = float((dr_[live] == dm_[live]).mean())
            extra = (
                f" hidden_pcc={pcc_hid:.5f} rows_pcc={pcc_rows:.5f} selector_bit_equal_on_shared_rows={eq}"
                f" ref_vs_mesh_proposals_equal_frac={prop_frac:.3f}"
            )
        elif a.pcc:
            pcc_hid = float(torch.corrcoef(torch.stack([h_r.float().flatten(), h_m.float().flatten()]))[0, 1])
            frac = float((dr_[live] == dm_[live]).mean())
            hid_eq, eq = pcc_hid >= 0.999, frac >= 0.75
            extra = f" hidden_pcc={pcc_hid:.6f} proposals_equal_frac={frac:.3f}"
        else:
            eq = bool((dr_[live] == dm_[live]).all())
            hid_eq = h_m is None or bool(torch.equal(h_r, h_m))  # (None: --trace, the traced drafter exposes no hidden)
        dl = bool((ref.dlen == mesh.dlen).all())
        nv = bool((nv_r == nv_m).all())
        res.append((rnd, k, eq, hid_eq, dl, nv))
        if not (eq and hid_eq and dl and nv):
            bad.append(res[-1])
            print("  ref ", dr_.tolist(), "\n  mesh", dm_.tolist(), flush=True)
        p = [p[u] + int(adv[u]) for u in range(B)]
        print(
            f"round {rnd} k={k} adv={adv.tolist()} proposals_equal={eq} hidden_bit_equal={hid_eq} dlen_equal={dl} num_valid_equal={nv}{extra} {time.time() - t0:.0f}s",
            flush=True,
        )
    # the carry (record of a lane, restore into another) on the mesh drafter == the reference
    rec_m, rec_r = mesh.snapshot_lane(0), ref.snapshot_lane(0)
    carry_ok = rec_m.dlen == rec_r.dlen and rec_m.lo == rec_r.lo
    for h in (
        rec_m.tensors if a.mode != "mesh4" and not a.pcc else ()
    ):  # (mesh4: the rings beyond DLEN hold the block's own K / V, which follow the reduction order)
        carry_ok = carry_ok and bool(
            torch.equal(mesh.ranks[0].place.read(rec_m.tensors[h]), ref.ranks[0].place.read(rec_r.tensors[h]))
        )
    if tp == 4:
        mesh.restore_lane(1, rec_m)
        carry_ok = carry_ok and int(mesh.dlen[1]) == rec_m.dlen
    print(f"carry (snapshot lane 0 equal to the reference's, restore): {carry_ok}", flush=True)
    if not carry_ok:
        bad.append(("carry",))
    if a.merge in ("check", "checkk"):
        print(f"merge check: {mesh.merge_mismatch} mismatching rounds {mesh.merge_diff}", flush=True)
        if mesh.merge_mismatch and not a.mock:  # (mock: every read is zeros, nothing to compare)
            bad.append(("merge", mesh.merge_mismatch))
    if a.trace:
        print(f"trace_errors: {mesh.trace_errors}", flush=True)
        n_unsafe, reports = mesh.trace_unsafe
        print(f"trace_unsafe_replays: {n_unsafe} (TT_METAL_TRACE_ALLOC_TRACKING=1 reports them)", flush=True)
        for rep in reports:
            print("TRACE_UNSAFE_REPORT " + rep.replace("\n", "\nTRACE_UNSAFE_REPORT "), flush=True)
    close_ring(dev) if a.mode == "mesh4" else close_dev(dev)
    sim = int(a.mode != "mesh4")
    print(
        f"SUMMARY sim={sim} mesh_drafter mode={a.mode} rounds={len(res)} bad={len(bad)} {bad[:2]} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
