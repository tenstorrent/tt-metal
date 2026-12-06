# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP4 (ttnn/mtp_v2.py ``MtpV2Model`` on the REAL 1x4 ring: FABRIC_1D_RING, ``RingHooks`` = 82 all-reduces + the candidate gather per round, device d = converter chip d).

Needs ALL FOUR chips (``chips.sh run b5-model -- python run_mtp_ring.py <mode> ...`` with the window granted).

  probe    no model: per-device upload / in-place feed / read-back (``mesh_slices.PerDevice``), all_reduce of per-device rows (2 min, run FIRST).
  smoke    a few layers: plain ring tokens vs V2 ring tokens (forced + own drafts, eager, then traced), the chip-identity assertion on every round.
  plain    plain greedy tokens of the same build on the ring (B live users; pair 1's lanes are dead rows) -> ``--out`` json (the reference of g1).
  g1       G1' on the ring: ``generate_mtp`` vs the plain ring tokens for EVERY user (forced patterns x3 + own drafts), per batch;
           ``--mutate {gdn,ple,qsa,pairpos}`` (pairpos: every device is fed pair 0's lane positions) must FAIL the gate.
  loop     the real decode loop (own drafts, traced): loop acceptance, tokens / round / user, wall per round, replay-only A|P|B and commit time.
           batches: main / docs0 / docs1 (the 32-token prompts of the accuracy batches) and gsm0 / gsm1 / gsm2 (GSM8K questions, ``run_mtp_v2.gsm_group``).
  experts  eager rounds with the router ids of every layer read on every device: active experts per chip range (mean per layer) -> the slice-0 +2 ms question.

    chips.sh run b5-model -- python run_mtp_ring.py probe
    chips.sh run b5-model -- python run_mtp_ring.py smoke --layers 4 --live 4
    chips.sh run b5-model -- python run_mtp_ring.py plain --live 4 --layers 40 --batches main,docs0,docs1 --out ref.json
    chips.sh run b5-model -- python run_mtp_ring.py g1 --live 4 --layers 40 --batches main,docs0,docs1 --ref ref.json
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import run_mtp_v2 as H  # noqa: E402  (single-chip WP2b harness: batch_prompts, spreads, run_plain, run_g1; SIGTERM -> exit 143)
import torch  # noqa: E402
from cells_util import parse_cells  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import ExpertLog, MtpV2Model  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.phase_log import phase  # noqa: E402

CHIPS = tuple(
    int(c) for c in os.environ.get("RING_CHIPS", "0,1,2,3").split(",")
)  # RING_CHIPS=2,3,0,1: device d holds converter slice 2,3,0,1 (diagnostics)
emit = H.emit


# ------------------------------------------------------------------------------------------------ mesh + model
def open_ring(a):
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    phase("mesh_open_start")
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, len(CHIPS)), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small
    )
    phase("mesh_open_done")
    return mesh


def close_ring(mesh):
    msl.MeshSlices.reset_programs()
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def make_builder(mesh, a, use_trace=None):
    """``builder(lanes) -> model``: the plain (``lanes=False``) or V2 (``lanes=True``) model on the ring, every layer / part / draft with per-device slice weights."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3

    def builder(lanes: bool):
        gdn_p3.configure()
        ids = [int(i) for i in a.layer_ids.split(",") if i != ""] if a.layer_ids is not None else list(range(a.layers))
        opts = M.ModelOptions(
            context=a.context, live=a.live, split_trace=True, ple_mode=a.ple_mode, ple_warm=a.ple_warm, mtp_lanes=lanes, ring_devices=len(CHIPS),
            mesh_chips=CHIPS, warm_calls=1, use_trace=(a.trace if use_trace is None else use_trace) if lanes else False,
            **(dict(v2_dead_rows=a.dead_rows) if lanes and a.dead_rows else {}),
            **(dict(mtp_pair_users=a.pair_users) if lanes and a.pair_users else {}),
        )  # fmt: skip
        ms = msl.MeshSlices(mesh, CHIPS)
        ms.install()
        t0 = time.time()
        phase("construct_start", lanes=lanes, layers=len(ids), live=a.live)
        try:
            cls = MtpV2Model if lanes else M.Qwen4Model
            m = cls(
                mesh, CFG, a.root, chip=CHIPS[0], layer_ids=ids, options=opts,
                hooks=M.RingHooks(cluster_axis=1, topology=ttnn.Topology.Ring, reduce_memory_config=ttnn.DRAM_MEMORY_CONFIG),
                **msl.ring_factories(ms, draft=lanes),
            )  # fmt: skip
        finally:
            ms.uninstall()
        phase("construct_done")
        emit(ev="built", lanes=lanes, layers=len(ids), live=a.live, secs=round(time.time() - t0, 1), uploads=ms.stats,
             check_chips=getattr(m, "check_chips", None), dead_rows=m.v2.dead_rows if lanes else None,
             ple_warm=getattr(m.parts, "ple_warm_info", None))  # fmt: skip
        if lanes and a.mutate == "pairpos":
            m.feed_pairs = [0] * len(CHIPS)  # mutation sanity: every device gets pair 0's lane positions
        return m

    return builder


# ------------------------------------------------------------------------------------------------ probe
def run_probe(mesh, a):
    """PerDevice upload / feed / read + an all_reduce of per-device data (what the pair-dependent V2 data relies on)."""
    pd = msl.PerDevice(mesh)
    n = pd.n
    val = lambda base: [torch.full((1, 1, 32, 32), float(base + d)) for d in range(n)]  # noqa: E731
    dev = pd.upload(val(10), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    got = ttnn.to_torch(dev, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(n, -1)
    emit(
        ev="probe_upload",
        per_device=[float(got[d, 0]) for d in range(n)],
        ok=all(float(got[d].min()) == float(got[d].max()) == 10 + d for d in range(n)),
    )
    pd.feed(pd.hosts(val(20), ttnn.bfloat16, ttnn.TILE_LAYOUT), dev)
    got = ttnn.to_torch(dev, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(n, -1)
    emit(
        ev="probe_feed",
        per_device=[float(got[d, 0]) for d in range(n)],
        ok=all(float(got[d].min()) == float(got[d].max()) == 20 + d for d in range(n)),
    )
    red = ttnn.all_reduce(dev, cluster_axis=1, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    got = ttnn.to_torch(red, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(n, -1)
    want = float(sum(20 + d for d in range(n)))
    emit(
        ev="probe_allreduce",
        per_device=[float(got[d, 0]) for d in range(n)],
        want=want,
        ok=all(float(got[d].min()) == float(got[d].max()) == want for d in range(n)),
    )
    ids = torch.arange(n * 32, dtype=torch.float32).reshape(n, 1, 1, 32)
    row = ttnn.from_torch(
        ids[0:1],
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model_build import FileParts

    class _P:  # the two read helpers of FileParts on a bare mesh
        multi, users = True, 32
        read_all = FileParts.read_all
        read_tokens_all = FileParts.read_tokens_all

    _P.mesh = mesh
    r = _P().read_tokens_all(row)
    emit(ev="probe_read_all", shape=list(r.shape), identical=bool((r == r[0]).all()))


def first_diffs(res_tokens, ref, n):
    for u, (t, r) in enumerate(zip(res_tokens, ref)):
        if t != r[:n]:
            k = next(i for i, (p, q) in enumerate(zip(t, r)) if p != q)
            emit(ev="first_diff", user=u, index=k, v2=t[max(0, k - 2) : k + 3], plain=r[max(0, k - 2) : k + 3])


def run_arprobe(mesh, a):
    """all_reduce numerics on the ring: is the result of a row independent of the tile row and of WHICH devices hold the nonzero terms?"""
    pd = msl.PerDevice(mesh)
    g = torch.Generator().manual_seed(1)
    ar = lambda ts: ttnn.all_reduce(  # noqa: E731
        pd.upload(ts, ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        cluster_axis=1,
        topology=ttnn.Topology.Ring,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    rd = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(4, 32, 2048)
    # 1. four nonzero terms: row r and row r + 16 hold the same per-device values
    base = [torch.randn(16, 2048, generator=g).bfloat16().float() * 4 for _ in range(4)]
    ts = [torch.cat([b, b]).reshape(1, 1, 32, 2048) for b in base]
    out = rd(ar(ts))
    emit(
        ev="arprobe_rows",
        devices_identical=bool((out == out[0]).all()),
        rows_lo_hi_equal=bool(torch.equal(out[0, :16], out[0, 16:])),
        n_diff_elems=int((out[0, :16] != out[0, 16:]).sum()),
    )
    # 2. two nonzero terms (a, b) on devices (0, 1) vs the same values on devices (2, 3)
    a_, b_ = [torch.randn(32, 2048, generator=g).bfloat16().float() for _ in range(2)]
    z = torch.zeros(32, 2048)
    outs2 = {}
    for name, terms in (
        ("01", [a_, b_, z, z]),
        ("23", [z, z, a_, b_]),
        ("02", [a_, z, b_, z]),
        ("13", [z, a_, z, b_]),
        ("10", [b_, a_, z, z]),
        ("32", [z, z, b_, a_]),
    ):
        out = rd(ar([t.reshape(1, 1, 32, 2048) for t in terms]))
        ref = (a_ + b_).bfloat16().float()
        outs2[name] = out[0]
        emit(
            ev="arprobe_two_terms",
            on_devices=name,
            devices_identical=bool((out == out[0]).all()),
            equals_bf16_sum=bool(torch.equal(out[0], ref)),
            n_diff=int((out[0] != ref).sum()),
            max_rel_err=float(((out[0] - (a_ + b_)).abs() / (a_ + b_).abs().clamp(min=1e-3)).max()),
        )
    emit(ev="arprobe_placement", n_diff_vs_01={k: int((v != outs2["01"]).sum()) for k, v in outs2.items()})
    # 3. four nonzero terms: different association
    terms = [torch.randn(32, 2048, generator=g).bfloat16().float() * 4 for _ in range(4)]
    outs = {}
    for perm in ((0, 1, 2, 3), (2, 3, 0, 1), (1, 0, 3, 2)):
        outs[perm] = rd(ar([terms[i].reshape(1, 1, 32, 2048) for i in perm]))[0]
    emit(
        ev="arprobe_order",
        n_diff_vs_identity_order={str(k): int((v != outs[(0, 1, 2, 3)]).sum()) for k, v in outs.items()},
    )


# ------------------------------------------------------------------------------------------------ smoke
def run_smoke(mesh, a):
    builder = make_builder(mesh, a)
    B = a.live
    prompts = H.batch_prompts(a, "main")
    m = builder(False)
    ref = m.generate(prompts, a.new_tokens + a.margin).tokens
    emit(ev="smoke_plain", tokens=[r[:8] for r in ref[:2]])
    m.close()
    del m
    ttnn.synchronize_device(mesh)
    m = builder(True)
    ok = {}
    for name, p_ok in (("forced", 0.6), ("own", None)):
        rng = np.random.default_rng(a.seed + len(name))

        def hook(rnd, emitted, d, rng=rng, p_ok=p_ok):
            out = d.clone()
            for u in range(B):
                nxt = ref[u][len(emitted[u])] if len(emitted[u]) < len(ref[u]) else 0
                out[u] = nxt if rng.random() < p_ok else (nxt + 1) % CFG.vocab_size
            return out

        m.opts.use_trace = False
        t0 = time.time()
        res = m.generate_mtp(prompts, a.new_tokens, draft_hook=None if p_ok is None else hook)
        same = [res.tokens[u] == ref[u][: a.new_tokens] for u in range(B)]
        acc = np.array([r["acc"] for r in res.rounds])
        ok[name] = all(same)
        first_diffs(res.tokens, ref, a.new_tokens)
        emit(
            ev="smoke_v2_eager",
            drafts=name,
            equal=all(same),
            per_user_equal=same,
            rounds=len(res.rounds),
            tokens_per_round=round(float(1 + acc.mean()), 3),
            secs=round(time.time() - t0, 1),
        )
    m.opts.use_trace = True
    for i in range(2):  # traced: the first pass captures A | P | B + commit, the second replays
        t0 = time.time()
        res = m.generate_mtp(prompts, a.new_tokens)
        same = [res.tokens[u] == ref[u][: a.new_tokens] for u in range(B)]
        emit(
            ev="smoke_v2_traced",
            pass_=i,
            equal=all(same),
            per_user_equal=same,
            rounds=len(res.rounds),
            variants=len(m._traces),
            commit_traced=m._cm is not None,
            secs=round(time.time() - t0, 1),
        )
        ok[f"traced{i}"] = all(same)
    rnd, com = m.round_us(reps=a.reps, windows=a.windows)
    emit(ev="smoke_round_us", round_us=round(rnd, 1), commit_us=round(com, 1))
    emit(ev="smoke_done", ok=all(ok.values()), detail=ok)
    m.close()


# ------------------------------------------------------------------------------------------------ dup
def run_dup(mesh, a):
    """Plain ring, B = 32: user u + 16 gets the SAME prompt as user u (pair 1 serves rows 16..31, pair 0 rows 0..15). Do the two pairs give the same tokens?
    Writes ``--out``: the G1' reference for every B (V2 user u sits on pair u // (B / 2), so its reference row is 16 * (u // (B / 2)) + u).
    """
    a.live = 32
    m = make_builder(mesh, a)(False)
    out = {}
    for batch in a.batches.split(","):
        base = H.batch_prompts(a, batch)[:16]
        t0 = time.time()
        res = m.generate(base + base, a.new_tokens + a.margin)
        out[batch] = res.tokens
        bad = {}
        for u in range(16):
            x, y = res.tokens[u][: a.new_tokens], res.tokens[u + 16][: a.new_tokens]
            if x != y:
                bad[u] = next(i for i, (p, q) in enumerate(zip(x, y)) if p != q)
        emit(
            ev="dup",
            batch=batch,
            layers=a.layers,
            new_tokens=a.new_tokens,
            pairs_differ_users=bad,
            n_differ=len(bad),
            secs=round(time.time() - t0, 1),
        )
        json.dump(
            dict(live=32, layers=a.layers, new_tokens=a.new_tokens, prompt_len=a.prompt_len, pair_dup=True, tokens=out),
            open(a.out, "w"),
        )
    m.close()


def run_dupv2(mesh, a):
    """V2 on the ring: user h + u gets the SAME prompt as user u (pair 0 serves users 0..h-1, pair 1 users h..2h-1): do the two pairs give the same tokens?"""
    B = a.live
    h = pair_users(B, a.pair_users or None)
    m = make_builder(mesh, a)(True)
    m.opts.use_trace = False
    for batch in a.batches.split(","):
        base = H.batch_prompts(a, batch)[:h]
        res = m.generate_mtp(base + base, a.new_tokens)
        bad = {
            u: next(i for i, (p, q) in enumerate(zip(res.tokens[u], res.tokens[u + h])) if p != q)
            for u in range(h)
            if res.tokens[u] != res.tokens[u + h]
        }
        emit(
            ev="dupv2",
            batch=batch,
            live=B,
            layers=a.layers,
            new_tokens=a.new_tokens,
            pairs_differ_users=bad,
            n_differ=len(bad),
            of=h,
        )
    m.close()


# ------------------------------------------------------------------------------------------------ loop
def run_loop(mesh, a):
    B = a.live
    m = make_builder(mesh, a, use_trace=True)(True)
    out = []
    warm = H.batch_prompts(a, a.batches.split(",")[0])
    m.generate_mtp(warm, 8)  # eager rounds + capture of A | P | B + commit
    emit(ev="loop_warm", variants=len(m._traces), commit_traced=m._cm is not None)
    for batch in a.batches.split(","):
        prompts = H.batch_prompts(a, batch)
        stamps, walls = [], []
        m.phase_s = {}
        table = getattr(getattr(m.parts, "ple_host", None), "table", None)
        resident = (
            round(table.resident_fraction(), 4) if table is not None else None
        )  # PLE table pages in the page cache before this batch
        t_gen = time.time()
        res = m.generate_mtp(
            prompts, a.new_tokens, on_round=lambda r, ro: (stamps.append(time.perf_counter()), walls.append(ro.wall_s))
        )
        loop_t = [
            round(t_gen + res.prefill_s, 1),
            round(time.time(), 1),
        ]  # epoch s of the timed loop (after the prefill): the PLE residency samples inside it are looked up by these
        acc = np.array([r["acc"] for r in res.rounds])
        alpha_u = acc.mean(0)
        tpr = float(1 + acc.mean())
        steady = [b - x for x, b in zip(stamps, stamps[1:])][4:]
        med = statistics.median(steady) if steady else float("nan")
        row = dict(ev="loop", dead_rows=m.v2.dead_rows, batch=batch, live=B, layers=a.layers, prompt_len=len(prompts[0]), new_tokens=a.new_tokens, rounds=len(res.rounds),
                   loop_acceptance=round(float(acc.mean()), 4), alpha_per_user=[round(float(x), 3) for x in alpha_u],
                   tokens_per_round_per_user=round(tpr, 3), wall_per_round_ms_median=round(med * 1e3, 3),
                   round_wall_ms_median=round(statistics.median(walls[4:]) * 1e3, 3) if len(walls) > 4 else None,
                   tok_s_user_wall=round(tpr / med, 2), prefill_s=round(res.prefill_s, 1), **H.spreads(res.rounds, B))  # fmt: skip
        ph = {
            k: round(statistics.median(v[8:]) * 1e3, 3) for k, v in m.phase_s.items() if len(v) > 8
        }  # steady rounds, host ms (read_wait = the device round)
        row["phase_ms"] = ph
        row["phase_p90_ms"] = {
            k: round(sorted(v[8:])[int(0.9 * len(v[8:]))] * 1e3, 3) for k, v in m.phase_s.items() if len(v) > 8
        }
        row["ple_resident"] = resident
        row["loop_epoch_s"] = loop_t
        if steady:
            row["wall_per_round_ms_min"] = round(min(steady) * 1e3, 3)
            row["wall_per_round_ms_p90_max"] = [
                round(sorted(steady)[int(0.9 * len(steady))] * 1e3, 3),
                round(max(steady) * 1e3, 3),
            ]
        out.append(row)
        emit(**row)
    m.phase_s = None
    rnd, com, rnd_min, com_min = m.round_us(reps=a.reps, windows=a.windows, with_min=True)
    tot = (rnd + com) / 1e3
    emit(ev="loop_replay_only", dead_rows=m.v2.dead_rows, live=B, layers=a.layers, round_us=round(rnd, 1), commit_us=round(com, 1), total_ms=round(tot, 3),
         total_ms_min=round((rnd_min + com_min) / 1e3, 3),
         tok_s_user_at_batch_acceptance={r["batch"]: round(r["tokens_per_round_per_user"] / tot * 1e3, 2) for r in out})  # fmt: skip
    m.close()


# ------------------------------------------------------------------------------------------------ cells
def run_cells(mesh, a):
    """ONE device open, several cells (a device open costs host memory: D-190): each cell rebuilds the model at its own B / pair users and closes it, then the next starts.
    ``g1`` = ``H.run_g1`` (G1' against ``--ref``), ``loop`` = ``run_loop`` ([wall] rows and the [replay-only] round of one process).
    """
    for mode, B, pu in parse_cells(a.cells, a.live, a.pair_users):
        a.live, a.pair_users = B, pu
        emit(
            ev="cell_start",
            cell=mode,
            live=B,
            pair_users=pu,
            dup_prompt=bool(a.dup_prompt),
            t=time.strftime("%FT%TZ", time.gmtime()),
        )
        ok = True
        if mode == "g1":
            nt, a.new_tokens = (
                a.new_tokens,
                a.g1_new_tokens,
            )  # G1' compares against a 96-token reference; the loop cells run long (--new-tokens)
            try:
                ok = H.run_g1(mesh, a, builder=make_builder(mesh, a))
            finally:
                a.new_tokens = nt
        else:
            run_loop(mesh, a)
        emit(ev="cell_done", cell=mode, live=B, ok=ok, t=time.strftime("%FT%TZ", time.gmtime()))
        ttnn.synchronize_device(mesh)
        if not ok and a.stop_on_fail:
            emit(
                ev="cells_stop",
                cell=mode,
                live=B,
                why="G1' not bit-equal: the remaining cells of this process are not run",
            )
            raise SystemExit(7)


# ------------------------------------------------------------------------------------------------ experts
def run_experts(mesh, a):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

    B = a.live
    m = make_builder(mesh, a, use_trace=False)(True)
    ranges = [
        (es.Geo.from_config(CFG, ep=4, chip=c).local_lo, es.Geo.from_config(CFG, ep=4, chip=c).local_lo + 64)
        for c in CHIPS
    ]
    for batch in a.batches.split(","):
        prompts = H.batch_prompts(a, batch)
        log = ExpertLog(m.parts, ranges, 2 * B)
        n = {"rounds": 0}

        def hook(rnd, emitted, d):
            if rnd == 0:
                m.set_expert_log(log)  # the decode rounds only (the prefill rounds carry forced prompt tokens)
            n["rounds"] = rnd + 1
            return d

        m.generate_mtp(prompts, a.new_tokens, draft_hook=hook)
        m.set_expert_log(None)
        s = log.summary()
        per_layer = {k: v for k, v in s.items() if not k.startswith("per_layer")}
        emit(
            ev="experts",
            dead_rows=m.v2.dead_rows,
            batch=batch,
            live=B,
            model_layers=a.layers,
            decode_rounds=n["rounds"],
            **per_layer,
        )
        json.dump(s, open(Path(a.out).with_suffix(f".{batch}.json"), "w"))
    m.close()


# ------------------------------------------------------------------------------------------------ hostbench
def run_hostbench(mesh, a):
    """WP7a, no model: what the per-round feeds of the V2 round cost on the ring.  The 21 per-lane QSA tables of the 2 pairs (``StepInputs.host_lanes``) are converted
    (``PerDevice.hosts``), assembled (``from_host_shards``) and copied in place (``copy_host_to_device_tensor``) the way ``QsaShard.set_lane_pos`` does; compared with ONE
    packed copy of the same bytes, with the 10 small mask tensors, and with the cost of a single tiny copy."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import lane_positions

    B = a.live
    h, n, ctx = pair_users(B, a.pair_users or None), B, a.context + 128
    pd = msl.PerDevice(mesh)
    pairs = [int(c) // 2 for c in CHIPS]
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(ctx, 64, generator=g), torch.randn(ctx, 64, generator=g)
    si = qs.StepInputs(qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, h, ctx), 0, cos, sin, h, 2)
    rng = np.random.default_rng(0)

    def lanes():
        lp = lane_positions(rng.integers(100, 3000, size=B), B, h)
        return {p: si.host_lanes(lp[16 * p : 16 * p + n]) for p in set(pairs)}

    def med(fn, reps=50):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return round(statistics.median(ts) * 1e6, 1)

    def sync():
        ttnn.synchronize_device(mesh)

    by_pair = lanes()
    names = list(by_pair[pairs[0]])
    dev = {
        nm: pd.upload(
            [by_pair[p][nm][0] for p in pairs],
            by_pair[pairs[0]][nm][1],
            by_pair[pairs[0]][nm][2],
            ttnn.DRAM_MEMORY_CONFIG,
        )
        for nm in names
    }
    emit(
        ev="hb_setup",
        live=B,
        tensors=len(names),
        bytes_per_pair=sum(t.numel() * t.element_size() for t, _, _ in by_pair[pairs[0]].values()),
    )
    emit(ev="hb_host_lanes_x2pairs_us", us=med(lanes, 30))
    hosts = {
        nm: pd.hosts([by_pair[p][nm][0] for p in pairs], by_pair[pairs[0]][nm][1], by_pair[pairs[0]][nm][2])
        for nm in names
    }
    emit(
        ev="hb_convert_all_us",
        us=med(
            lambda: [
                pd.hosts([by_pair[p][nm][0] for p in pairs], by_pair[pairs[0]][nm][1], by_pair[pairs[0]][nm][2])
                for nm in names
            ],
            30,
        ),
    )
    emit(ev="hb_from_host_shards_all_us", us=med(lambda: [pd.shards(hosts[nm]) for nm in names], 30))
    shards = {nm: pd.shards(hosts[nm]) for nm in names}

    def copy_all():
        for nm in names:
            ttnn.copy_host_to_device_tensor(shards[nm], dev[nm])

    emit(ev="hb_copy21_enqueue_us", us=med(copy_all, 30))
    sync()

    def copy_all_sync():
        copy_all()
        sync()

    emit(ev="hb_copy21_plus_sync_us", us=med(copy_all_sync, 30))
    emit(ev="hb_sync_idle_us", us=med(sync, 50))
    big = ["keep_bits", "fill", "neg_mask"]
    emit(
        ev="hb_copy_big3_plus_sync_us",
        us=med(lambda: ([ttnn.copy_host_to_device_tensor(shards[nm], dev[nm]) for nm in big], sync()), 30),
    )
    small = [nm for nm in names if nm not in big]
    emit(
        ev="hb_copy_small18_plus_sync_us",
        us=med(lambda: ([ttnn.copy_host_to_device_tensor(shards[nm], dev[nm]) for nm in small], sync()), 30),
        tensors=len(small),
    )
    one = small[0]
    emit(
        ev="hb_copy_one_tiny_plus_sync_us",
        name=one,
        us=med(lambda: (ttnn.copy_host_to_device_tensor(shards[one], dev[one]), sync()), 50),
    )
    # one packed copy of the same bytes per device (uint32 words, what a device-side unpack would receive)
    words = [
        torch.cat(
            [
                by_pair[p][nm][0].reshape(-1).view(torch.uint8)
                if by_pair[p][nm][0].dtype != torch.bfloat16
                else by_pair[p][nm][0].reshape(-1).view(torch.uint8)
                for nm in names
            ]
        )
        for p in pairs
    ]
    pad = (-words[0].numel()) % 4
    packed = [torch.cat([w, torch.zeros(pad, dtype=torch.uint8)]).view(torch.int32).reshape(1, 1, 1, -1) for w in words]
    pdev = pd.upload(packed, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    emit(ev="hb_packed_bytes", bytes=packed[0].numel() * 4)
    phost = pd.shards(pd.hosts(packed, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT))
    emit(ev="hb_copy_packed1_plus_sync_us", us=med(lambda: (ttnn.copy_host_to_device_tensor(phost, pdev), sync()), 50))
    emit(ev="hb_pack_convert_us", us=med(lambda: pd.shards(pd.hosts(packed, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)), 50))
    # the 10 small mask tensors (6 PLE taps + 2 writes + 2 accepts: tile bf16 [9,1,32,1] / [1,1,B,1])
    masks = [torch.zeros(9, 1, 32, 1).bfloat16() for _ in range(8)] + [
        torch.zeros(1, 1, B, 1).bfloat16(),
        torch.zeros(1, B, 1, 1).bfloat16(),
    ]
    mdev = [ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh) for m in masks]
    mhost = [ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for m in masks]
    emit(
        ev="hb_masks10_replicated_copy_plus_sync_us",
        us=med(lambda: ([ttnn.copy_host_to_device_tensor(hh, dd) for hh, dd in zip(mhost, mdev)], sync()), 50),
    )
    # WP7a: the 8 tables the chain reads every round (``host_feed.LaneTables``) instead of 21: host build and the copy
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import host_feed as HF

    used = [nm for nm in names if nm in HF.SUPPORTED and nm not in ("neg_mask", "row_mask")]
    fast = HF.LaneTables(si, used)

    def lanes_fast():
        lp = lane_positions(rng.integers(100, 3000, size=B), B, h)
        return {p: fast(lp[16 * p : 16 * p + n]) for p in set(pairs)}

    emit(ev="hb_host_lanes_fast_x2pairs_us", us=med(lanes_fast, 30), tensors=len(used))
    fp = lanes_fast()
    fhosts = {nm: pd.hosts([fp[p][nm][0] for p in pairs], fp[pairs[0]][nm][1], fp[pairs[0]][nm][2]) for nm in used}
    fshards = {nm: pd.shards(fhosts[nm]) for nm in used}
    emit(
        ev="hb_copy8_enqueue_us",
        us=med(lambda: [ttnn.copy_host_to_device_tensor(fshards[nm], dev[nm]) for nm in used], 30),
    )
    sync()
    emit(
        ev="hb_copy8_plus_sync_us",
        us=med(lambda: ([ttnn.copy_host_to_device_tensor(fshards[nm], dev[nm]) for nm in used], sync()), 30),
    )
    # the verdict / draft rows: two blocking mesh reads vs one async read of both (``FileParts.read_all_async`` / ``read_all_finish``)
    rows = [
        ttnn.from_torch(torch.arange(32.0).reshape(1, 1, 1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        for _ in range(2)
    ]  # fmt: skip
    nd = int(mesh.get_num_devices())

    def read_blocking():
        return [ttnn.to_torch(r, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(nd, -1) for r in rows]

    def read_async():
        hosts_ = [ttnn.from_device(r, blocking=False) for r in rows]
        ev = ttnn.record_event(mesh, 0)
        ttnn.event_synchronize(ev)
        return [torch.stack([ttnn.to_torch(s) for s in ttnn.get_device_tensors(hh)]).reshape(nd, -1) for hh in hosts_]

    assert all(torch.equal(x, y) for x, y in zip(read_blocking(), read_async()))
    emit(ev="hb_read2_blocking_us", us=med(read_blocking, 50))
    emit(ev="hb_read2_async_us", us=med(read_async, 50))
    emit(ev="hb_done")


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "mode",
        choices=["probe", "smoke", "plain", "g1", "loop", "experts", "dup", "dupv2", "arprobe", "hostbench", "cells"],
    )
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument(
        "--ple-mode",
        choices=["pread", "mmap"],
        default="pread",
        help="host PLE row gather (WP7a: pread + advise is 2-3x faster than mmap first touches on a resident table and bounded when cold)",
    )
    ap.add_argument(
        "--no-ple-warm",
        dest="ple_warm",
        action="store_false",
        help="skip the page-cache warm-up of the PLE table (default: warm it before decode)",
    )
    ap.add_argument("--layer-ids", default=None)
    ap.add_argument("--live", type=int, default=4)
    ap.add_argument(
        "--pair-users",
        type=int,
        default=0,
        help="V2 only: users per QSA pair (default B // 2). B = 1 or odd B needs ceil(B / 2) (B = 1: --pair-users 1, pair 1 runs dead lanes); B = 1 or odd B without it is a ValueError",
    )
    ap.add_argument(
        "--dup-prompt",
        action="store_true",
        help="g1 / loop: every user gets prompt 0 and its reference is dup32 row 16 * pair (B = 2 dup prompt = the B = 1 cost proxy: the SPMD programs and the routed experts are those of B = 1)",
    )
    ap.add_argument(
        "--cells",
        default="",
        help="mode 'cells': several cells in ONE device open, e.g. g1@2,g1@4 or g1@2,loop@2 (mode@B, optionally mode@B/users-per-pair); each cell builds its own model and closes it",
    )
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--new-tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=H.ROOT)
    ap.add_argument("--batches", default="main")
    ap.add_argument("--out", default="ref.json")
    ap.add_argument("--ref", default="ref.json")
    ap.add_argument("--p-correct", type=float, default=0.6)
    ap.add_argument("--margin", type=int, default=48)
    ap.add_argument("--mutate", choices=["none", "gdn", "ple", "qsa", "pairpos"], default="none")
    ap.add_argument("--qsa-offset", type=int, default=1)
    ap.add_argument("--trace", action="store_true", help="g1: traced rounds")
    ap.add_argument("--trace-mb", type=int, default=1024)
    ap.add_argument(
        "--dead-rows",
        choices=["off", "ple", "moe"],
        default=None,
        help="WP5 lever (default: env QWEN4_V2_DEAD_ROWS, else moe)",
    )
    ap.add_argument(
        "--canary",
        action="store_true",
        help="g1 / cells g1: audit-2 F2 diagnostic (report only): the trace-allocation tracker counts (start the process with TT_METAL_TRACE_ALLOC_TRACKING=1) + an L1 canary replayed over the V2 round after the cell; needs --trace",
    )
    ap.add_argument(
        "--g1-new-tokens",
        type=int,
        default=48,
        help="cells: --new-tokens of the g1 cells (the loop cells use --new-tokens)",
    )
    ap.add_argument(
        "--stop-on-fail",
        action="store_true",
        help="cells: a g1 cell that is not bit-equal ends the process (exit 7) before the next cell",
    )
    ap.add_argument("--l1-small", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument(
        "--k",
        type=int,
        default=1,
        help="MTP k: the ring harness here runs k = 1 (k = 2 | 3 on the ring: ssinghal/qwen4-model-wp6q); run_mtp_v2.run_g1 reads a.k",
    )
    a = ap.parse_args()
    if a.k != 1:
        raise SystemExit("--k > 1 on the ring needs the WP6 ring side (branch ssinghal/qwen4-model-wp6q)")
    a.chip = 0
    torch.set_num_threads(1)
    mesh = open_ring(a)
    try:
        if a.mode == "probe":
            run_probe(mesh, a)
        elif a.mode == "smoke":
            run_smoke(mesh, a)
        elif a.mode == "plain":
            H.run_plain(mesh, a, builder=make_builder(mesh, a))
        elif a.mode == "g1":
            H.run_g1(mesh, a, builder=make_builder(mesh, a))
        elif a.mode == "arprobe":
            run_arprobe(mesh, a)
        elif a.mode == "hostbench":
            run_hostbench(mesh, a)
        elif a.mode == "dup":
            run_dup(mesh, a)
        elif a.mode == "dupv2":
            run_dupv2(mesh, a)
        elif a.mode == "loop":
            run_loop(mesh, a)
        elif a.mode == "cells":
            run_cells(mesh, a)
        else:
            run_experts(mesh, a)
    finally:
        close_ring(mesh)


if __name__ == "__main__":
    main()
