# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Ph3 G2 (track tail): the whole tail on the device, end to end into rel7's own decode-side objects.

P = all 40 layers, DECODER_SKIP=exact with the tail zone (rel7's tt/p_tail.zone_plan: last=False outside [n - R, n), every layer inside),
the tail sink rel7's tt/p_tail.PTail on rel7's REAL objects, built before P (as in rel7's process): the decode chain's mesh config + CCL
(make_lean / make_ccl / make_lean_sems), the head (DSV41DeviceHead: norm + vocab-sharded bfp8 head, sample_global / gather_logits), the
drafter taps stash (PrefillTaps), the ratio-2 prev_cs rows (decode layout [1, 1, rows U, 1024] fp32 sharded over the mesh rows, initialised
as SpecPaged's init_state: kv 0 | score -1e9).

Arms (same tokens, same P model, the same rel7 objects; prev_cs re-initialised before each request):
  B  layers TAILG2_REL (21-39) on rel7's dense shards (DENSE_SRC=rel7: the TP path, the zero-head adapter)  = the tail under test
  A  the same layers on P's own weights (sp32 modules swapped in)                                          = the reference
Requests: TAILG2_NS (default 12017 = taps inside the last chunk, 2 zone chunks; 10317 = taps across two chunks), user TAILG2_USER (5).
Checks (per request): first token A vs B logged (not a gate: user policy 11-29, no exact-token-equality gate); logits row PCC >= TAILG2_PCC (0.999); taps (rel7's stash rows of the user) PCC >= 0.999 per tap
layer, written exactly on the user's rows, tap_n == n; prev_cs rows (2 / 8 / 14) A == B bit-equal (they come from layers 2 / 8 / 14, before
the tail) and == P's own projection row; other users / rows untouched.
Latency: per arm, synced wall ms per request (median of TAILG2_REPS (3) after a warm-up), the zone chunks' and the other chunks' synced ms,
and PTail.finish's ms (taps scatter + head + sample + prev_cs).
TAILG2_MODE=mock: arm B once (every program built and enqueued), no checks.

The 1024 lane (pone M1, wire's PONE_P_SIZES=5120,1024 path; TAILG2_LANE=1024): the tail (layers 21-39 on rel7's dense shards + the sink) at a
1024 chunk on a SIBLING of the 5120 model (build_size: every weight the main model's, its own geometry, tables, buffers and trace keys), one
PTail built for both sizes (bind(chunk=) per request). Two runs, the same tokens per n (seed 1357 + n):
  TAILG2_LANE_MODE=save  BRINGUP_CHUNK=1024, PONE_P_SIZES unset: a P of that one size + PTail(m, 1024), eager = the reference; per n the first
                         token, logits row, the user's tap rows, prev_cs rows, tap_n saved to TAILG2_LANE_REF/lane_ref_<lane>_n<n>.pt
  TAILG2_LANE_MODE=cmp   BRINGUP_CHUNK=5120, PONE_P_SIZES=5120,1024: the main model + its 1024 sibling, PTail(m, 5120, sizes=(5120, 1024)),
                         each n on the sibling: BIT-EQUAL to the reference (first token, logits, every tap row of every column, prev_cs, tap_n)
                         is the gate; plus the same request on the main 5120 model (first token, logits / taps PCC: another chunking, not a
                         gate) and both latencies (synced wall per request, zone chunk ms, PTail.finish ms; median of TAILG2_REPS).
The sink tracker (programs built after warm + a dry request on each size) must stay 0, as in the base test.

TAILG2_PROF=1 (coordinator 12-04 ~01:10Z: size trace B): the zone / final chunk's time split, per size (the main model, and the 1024 sibling with
TAILG2_LANE=1024 cmp), per n of TAILG2_PROF_NS (default: one full and one partial zone chunk at start 0 of each size):
  served  the request as served (tail bound), synced per request (median of TAILG2_REPS): wall, chunk, PTail.finish
  layers  the same chunk with a sync before and after every layer (and begin_chunk / embed): per layer the host enqueue ms (call -> return,
          the device idle at the call) and the drain ms (return -> synced): host-bound when the drain is ~0
  steps   for the layers of TAILG2_PROF_STEPS (default 10, 20, 30), the same split per block step (engram / attention / MoE / shared expert ...)
  pipe    the chunk with no sync inside (one at the end), the host enqueue ms of every layer: the eager served path's host total
  trace   (TAILG2_PROF_TRACE=1) every layer captured as its own trace (tail unbound: its select-ids write is a host write) and replayed:
          the device-only ms per layer (median of 5 replays) = what a traced chunk pays; a layer whose capture fails is logged with the error
          and run eager. Engram jobs: ENGRAM_TABLE as the run sets it (their waits land in layers 1 / 14; model.engram_times logged).
Out: res["prof"] + 'TAILG2 ... prof' lines. No gate (diagnostics).

TAILG2_TRACE_AB=1 (pone trace B, the PTail parts; the run sets PONE_TAIL_TRACE=1 so PTail has its table): per size and n of TAILG2_NS,
three arms of the same request with the sink bound:
  direct  tail.trace off: today's path (host writes inside the hooks, direct row offsets)
  eager   tail.trace on, eager: begin_chunk's host half + device-only hooks + indirect row copies
  traced  tail.trace on, every layer of every chunk captured as its own trace WITH the sink bound and replayed (the hooks' ops inside
          the captures), then the finish's device half (PTail.finish_device: taps scatter, head, sample, prev_cs) captured as its own trace
          and replayed, its host half (finish_host: the reads) after (TAILG2_FINISH_TRACE=0: PTail.finish eager)
Gate: first token, logits, every tap row of every column, prev_cs 2 / 8 / 14, tap_n bit-equal across the three; no capture error; the
sink tracker 0. Latency: synced wall per request (direct / eager, median of TAILG2_REPS) and the traced arm's device ms per layer.

TAILG2_CARRY_AB=1 (pone trace B step 3: the window carry read from the ring, captured on F-S10's fixed read; the run sets PONE_TAIL_TRACE=1):
the chunks that read their carry from the ring (the zone chunk after a partial cut, PONE_TAIL_STAIR=split, n 12017 at 5120; the chunk at
a resume h whose prefix ended partial, n 12017 h 11264 at 5120 and, with the lane, n 2600 h 1536 at 1024; PONE_TAIL_RESUME_B=1), arms:
  old     DS41_RING_CARRY_FIXED=0 eager (the page-copy / owner-run path)
  fixed   DS41_RING_CARRY_FIXED=1 eager (F-S10's fixed read)
  traced  fixed + PONE_P_TRACE_RING_CARRY=1: every layer of every chunk of the request captured and replayed, the carry ids written in each
          chunk's host half (runners/adapter._prewrite_carry_ids; a capture needing a write raises "carry ids not prepared")
Gate: fixed and traced bit-equal to old (first token, logits, taps, prev_cs, tap_n, P's window rings of layers 0 / 20 / 39 after the request),
the ring-read chunks seen, no capture error, no prewrite refusal.

TAILG2_CLASS_AB=1 (pone trace B step 4, tail's half: off-grid starts; the run sets PONE_TAIL_TRACE=1, PONE_P_TRACE_B / START_CLASS as wanted):
a resumed request at an off-grid h1 CAPTURES its chunks (each ONE full-chunk trace: embed from a pinned ids buffer + every layer + end_chunk,
the final chunk's last output kept, the sink bound; the host bookkeeping recorded by runners/adapter._HostBook; the finish's device half its
own trace), and a second request of the same start class h2 = h1 + lcm(chunk, 192) (15360 at 5120, 3072 at 1024) on the SAME slot state
REPLAYS them at its own host half (begin_chunk: chunk scalars, Engram, the sink's tap ids / row words; the carry ids; _HostBook.apply).
Gate: bit-equal to request 2 run eager on a fresh state (first token, logits, taps, prev_cs, tap_n, P's rings L0 / 20 / 39); the same bsel
bucket at h1 and h2 (else the key would differ); every host book replayable; no prewrite refusal. Cases: 5120 h 1024 -> 16384 (a full
off-grid zone chunk + a partial final), 5120 h 11264 -> 26624 (one partial zone chunk), the 1024 lane h 1536 -> 4608.
"""

from __future__ import annotations

import json
import os
import time
import types

import pytest
import torch
from loguru import logger

from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec

S = spec()
pytestmark = device_timeout(S)

REL = [int(v) for v in os.environ.get("TAILG2_REL", ",".join(map(str, range(21, 40)))).split(",")]
NS = [int(v) for v in os.environ.get("TAILG2_NS", "12017,10317").split(",")]
USER = int(os.environ.get("TAILG2_USER", "5"))
U = int(os.environ.get("TAILG2_U", "2"))
MODE = os.environ.get("TAILG2_MODE", "device")
OUT = os.environ.get("TAILG2_OUT", os.environ.get("TAILG1_OUT", "/tmp"))
REPS = int(os.environ.get("TAILG2_REPS", "3"))
PCC_MIN = float(os.environ.get("TAILG2_PCC", "0.999"))
# T-stair step 0 (PONE_TAIL_STAIR=split): also run the rel7 arm on the split grid (one zone chunk) and compare it with the uniform grid's
# result (the last 128 rows are exact in both: logits / taps / prev_cs) + its latency
SPLIT_AB = os.environ.get("TAILG2_SPLIT_AB", "0") == "1"
# T-stair step 0, H1 / H2 (coordinator 12-03 10:3xZ): is split vs uniform's PCC gap P's grid noise (H1) or a partial non-last chunk's state
# (H2)? TAILG2_PROBE_ONLY=1: after load / warm / the dry request, each n once per grid of TAILG2_PROBE_GRIDS (uniform, split) on the rel7
# arm, the outputs of layers TAILG2_SPLIT_PROBE (default 1,19) read back per position: per-position error between the grids (H2: big
# right after the cut, decaying; H1: small, flat), + the result rows (logits, taps, prev_cs, layer 19's last 1024 rows) saved to
# TAILG2_SAVE_DIR for the cross-run compare (another chunk size: BRINGUP_CHUNK=3072). Tokens per n from seed 1357 + n (the same in
# every run). No gate: diagnostics only.
PROBE_ONLY = os.environ.get("TAILG2_PROBE_ONLY", "0") == "1"
PROBE_LAYERS = [int(v) for v in os.environ.get("TAILG2_SPLIT_PROBE", "1,19").split(",") if v.strip()]
PROBE_GRIDS = [v for v in os.environ.get("TAILG2_PROBE_GRIDS", "uniform,split").split(",") if v.strip()]
SAVE_DIR = os.environ.get("TAILG2_SAVE_DIR", "")
# apc's resume contract row 6 (TAILG2_RESUME=1): per n and suffix s of TAILG2_RESUME_SUFFIX, h = floor512(n - s): (cold) the request [0, n)
# on a fresh slot; (B) a prefix request [0, h) then the request resumed at h on the SAME slot with PONE_TAIL_RESUME_B=1 + carry_from=h:
# its zone starts at h and every layer's window reads P's own ring carry [h - 128, h) (what store ST-3 makes of the APC's restored halos:
# the stand-in until resume_ok); (noB) the same with the decoder layers' carry dropped at h (truncate: their windows cut at h, today's
# Ph2 gap). Logged: logits / taps / prev_cs PCC vs cold, first tokens, synced walls. Gate: (B) vs cold logits PCC >= TAILG2_RESUME_PCC
# (default 0.995: P's grid noise is ~0.998, a resume moves the grid) and no ValueError.
RESUME = os.environ.get("TAILG2_RESUME", "0") == "1"
RESUME_SUFFIX = [int(v) for v in os.environ.get("TAILG2_RESUME_SUFFIX", "700,2600").split(",") if v.strip()]
RESUME_PCC = float(os.environ.get("TAILG2_RESUME_PCC", "0.995"))
LANE = int(os.environ.get("TAILG2_LANE", "0"))  # (0: off; 1024: the lane test above)
LANE_MODE = os.environ.get("TAILG2_LANE_MODE", "cmp")
LANE_REF = os.environ.get("TAILG2_LANE_REF", OUT)
PROF = os.environ.get("TAILG2_PROF", "0") == "1"
PROF_NS = [int(v) for v in os.environ.get("TAILG2_PROF_NS", "").split(",") if v.strip()]
PROF_STEPS = [int(v) for v in os.environ.get("TAILG2_PROF_STEPS", "10,20,30").split(",") if v.strip()]
PROF_TRACE = os.environ.get("TAILG2_PROF_TRACE", "1") == "1"
TRACE_AB = os.environ.get("TAILG2_TRACE_AB", "0") == "1"
CARRY_AB = os.environ.get("TAILG2_CARRY_AB", "0") == "1"
CLASS_AB = os.environ.get("TAILG2_CLASS_AB", "0") == "1"
FINISH_TRACE = (
    os.environ.get("TAILG2_FINISH_TRACE", "1") == "1"
)  # (TRACE_AB's traced arm: the finish's device half traced too, part 4)


def _pcc(a, b) -> float:
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-300))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("DS41_DECODER_SKIP", "exact")
    monkeypatch.setenv("DS41_DENSE_SRC", "rel7")
    monkeypatch.setenv("DS41_DENSE_SRC_LAYERS", ",".join(map(str, REL)))


@mesh_parametrize
def test_tail_g2(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
    from models.demos.blackhole.deepseek_v41_flash.tt.ccl_full_grid import make_ccl
    from models.demos.blackhole.deepseek_v41_flash.tt.ccl_lean import make_lean, make_lean_sems
    from models.demos.blackhole.deepseek_v41_flash.tt.device_head import DSV41DeviceHead
    from models.demos.blackhole.deepseek_v41_flash.tt.prefill_taps import PrefillTaps
    from models.demos.common.bringup.reference.golden import hf_path
    from models.demos.deepseek_v41_flash_d_p.reference.weights import Checkpoint
    from models.demos.deepseek_v41_flash_d_p.tt import weight_source as WS
    from models.demos.deepseek_v41_flash_d_p.tt.attention import attention_weights
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings
    from models.demos.deepseek_v41_flash_d_p.tt.sparse_attention import TtSparseAttention
    from models.demos.gpt_oss.config import mesh_4x8

    chunk = int(S.get("target.chunk"))
    rows, cols = tuple(mesh_device.shape)
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("TAILG1_ART"):
        paths["art"] = os.environ["TAILG1_ART"]
    S.data["target"]["seq"] = max(int(S.data["target"]["seq"]), (max(NS) // chunk + 2) * chunk)
    rid = f"rel{REL[0]}-{REL[-1]}-{chunk}-n{'_'.join(map(str, NS))}-u{USER}-{MODE}"
    if LANE:
        assert LANE_MODE in ("save", "cmp"), LANE_MODE
        assert (
            chunk == LANE if LANE_MODE == "save" else chunk != LANE
        ), f"TAILG2_LANE_MODE={LANE_MODE}: BRINGUP_CHUNK {chunk}, lane {LANE}"
        rid += f"-lane{LANE}-{LANE_MODE}"
    res = dict(id=rid, rel=REL, chunk=chunk, ns=NS, user=USER, U=U, mode=MODE, R=PT.zone_rows(), lane=LANE or None)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    # ---- rel7's objects first (rel7's process builds them before P; the CCL before any of P's persistent L1)
    ck = Checkpoint(hf_path(S))
    mc = make_lean(mesh_4x8())
    ccl = make_ccl(mesh_device, 2, ttnn.Topology.Ring)
    make_lean_sems(ccl)
    from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config

    eps = Config.from_dir(hf_path(S)).eps  # (the checkpoint's norm_eps, as rel7's R.model_args().norm_eps)
    head = DSV41DeviceHead(mesh_device, ck.weight("norm.weight", torch.float32), ck.get("head.weight"), norm_eps=eps)
    taps = PrefillTaps(mesh_device, U)
    cs0 = torch.cat([torch.zeros(rows * U, 512), torch.full((rows * U, 512), -1e9)], dim=-1).reshape(
        1, 1, rows * U, 1024
    )

    def cs_tensor():
        return ttnn.from_torch(
            cs0.clone(),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(2, None), mesh_shape=(rows, cols)),
        )

    attns = {L: types.SimpleNamespace(prev_cs=cs_tensor()) for L in PT.PREV_CS_LAYERS}
    m = types.SimpleNamespace(
        md=mesh_device, U=U, tap_n={}, mc=mc, ccl=ccl, head=head, attns=attns, sink=types.SimpleNamespace(taps=taps)
    )
    # ---- rel7's dense shards of the tail layers, then P (40 layers) through the provider
    shards = {}
    for L in REL:
        p = f"layers.{L}.attn."
        shards[L] = PT.upload_dense(
            mesh_device,
            *PT.dense_host(
                ck.weight(p + "wq_b.weight", torch.float32),
                ck.weight(p + "wo_a.weight", torch.float32),
                ck.weight(p + "wo_b.weight", torch.float32),
            ),
        )
    # rel7's top-of-L1 floor simulated (wire r3, 12-03): TAILG2_L1_FLOOR bytes a core held at the top of L1 for the whole test (default
    # 131072 > the ~91 KiB rel7 + P held at wire's crash [C]; 0 = off)
    floor = PT.l1_floor(mesh_device, int(os.environ.get("TAILG2_L1_FLOOR", "131072")))
    res["l1_floor_bytes"] = int(os.environ.get("TAILG2_L1_FLOOR", "131072"))
    prev = WS.install(PT.Rel7Weights(standalone=shards))
    lane_model = None
    try:
        settings.thaw()
        model = S.hooks().device_model(mesh_device, S, list(range(40)), lm_head=False)
        if (
            LANE and LANE_MODE == "cmp"
        ):  # (the 1024 sibling, at load as PInProc._add_sizes: its rel7 layers through the same provider)
            tb = time.time()
            lane_model = model.build_size(LANE)
            res["lane_build_s"] = round(time.time() - tb, 1)
    finally:
        WS.install(prev)
    assert model.skip_mode == "exact" and model.decoder == list(range(20, 40)), (model.skip_mode, model.decoder)
    if lane_model is not None:
        assert lane_model.chunk == LANE and lane_model.decoder == model.decoder, (lane_model.chunk, lane_model.decoder)
    tail = PT.PTail(
        m, chunk, sizes=(chunk, LANE) if lane_model is not None else None
    )  # (load-time buffers: before any request)
    tail.warm()  # (every sink program built now, as before rel7's first capture: store F-S10 / wire F-W2)
    if TRACE_AB:  # (both forms' programs: the direct path's too)
        assert tail.trace, "TAILG2_TRACE_AB needs PONE_TAIL_TRACE=1 (PTail's table)"
        tail.trace = False
        tail.warm()
        tail.trace = True
    # tracker (coordinator 12-03): programs the sink builds after warm(), counted around its own calls; must stay 0 for every request
    sink_new = {"n": 0, "calls": 0, "steps": [], "last": None}

    def probe(
        label, specs
    ):  # (PTail.probe: after each sink step; the program-cache delta since the previous step of the same call)
        c = mesh_device.num_program_cache_entries()
        if sink_new["last"] is not None and c > sink_new["last"]:
            sink_new["steps"].append((label, c - sink_new["last"], specs))
        sink_new["last"] = c

    tail.probe = probe

    def counted(fn):
        def run(*a, **k):
            n0 = mesh_device.num_program_cache_entries()
            sink_new["last"] = n0
            out = fn(*a, **k)
            sink_new["n"] += mesh_device.num_program_cache_entries() - n0
            sink_new["calls"] += 1
            return out

        return run

    tail.layer_in, tail.proj_rows = counted(tail.layer_in), counted(tail.proj_rows)
    rel_att = {L: model.blocks[L].attention for L in REL}
    own_att = {}
    if MODE != "mock" and not LANE:  # (the lane test's reference is the single-size run, not P's own weights)
        monkeypatch.setenv("DS41_DENSE_SRC", "own")
        settings.refresh()
        cfg = model.cfg
        for L in REL:
            o = TtSparseAttention(
                mesh_device,
                cfg,
                attention_weights(model.ck, L),
                model.rope(cfg.ratio(L)),
                model.tables,
                model.sparse_tables(),
            )
            o.keep_rows, o.q_prescaled = rel_att[L].keep_rows, rel_att[L].q_prescaled
            own_att[L] = o
    res["load_s"] = round(time.time() - t0, 1)
    logger.info(f"TAILG2 {rid}: loaded in {res['load_s']} s")

    def use(which):
        for L in REL:
            model.blocks[L].attention = rel_att[L] if which == "rel7" else own_att[L]

    def stash_rows(n):
        """the user's tap rows from rel7's stash: [3, 128, 5120] (positions n - 128 + j), every column of its mesh row"""
        r, ud = USER // U, USER % U
        devs = ttnn.get_device_tensors(taps.stash)
        out = []
        for c in range(cols):
            st = ttnn.to_torch(devs[r * cols + c]).float().reshape(-1, 512)
            per = []
            for li in range(3):
                idx = [li * taps.S10 + 10 * (ud * 128 + (p % 128)) + k for p in range(n - 128, n) for k in range(10)]
                per.append(st[idx].reshape(128, 5120))
            out.append(torch.stack(per))
        return out

    def cs_rows():
        r, ud = USER // U, USER % U
        return {
            L: ttnn.to_torch(ttnn.get_device_tensors(a.prev_cs)[r * cols]).float().reshape(-1, 1024)[ud].clone()
            for L, a in attns.items()
        }

    def request(which, n, tokens, timed=False, want_logits=True, dry=False, pm=None):
        use(which)
        pm = model if pm is None else pm  # (the lane test: the 1024 sibling)
        for a in attns.values():  # (prev_cs re-initialised: the request writes the user's row)
            ttnn.copy(cs_tensor(), a.prev_cs)
        st = pm.new_state(int(S.data["target"]["seq"]))
        times = {"zone": [], "other": []}
        tc = [time.perf_counter()]

        def on_chunk(lo, hi, last, h):
            if timed:
                pm.sync()
                t = time.perf_counter()
                times["zone" if last is None else "other"].append((t - tc[0]) * 1e3)
                tc[0] = t

        pm.sync()
        t = time.perf_counter()
        tc[0] = t
        orig = tail.finish
        fin = {}

        def finish(out, lo):
            pm.sync()
            tf = time.perf_counter()
            r_ = orig(out, lo)
            pm.sync()
            fin["ms"] = (time.perf_counter() - tf) * 1e3
            return r_

        tail.finish = counted(finish)
        try:
            tok, row, plan = PT.run_request(
                pm, st, tokens, n, tail, user=USER, want_logits=want_logits, on_chunk=on_chunk, dry=dry
            )
        finally:
            tail.finish = orig
        pm.sync()
        wall = (time.perf_counter() - t) * 1e3
        st.free()
        return dict(tok=tok, row=row, plan=plan, wall=wall, fin=fin.get("ms"), times=times)

    g = torch.Generator().manual_seed(1357)
    if MODE == "mock":  # (a mock device holds no data: the first token's read-back returns zeros, no host logits)
        monkeypatch.setattr(ttnn, "to_torch", lambda t, *a, **k: torch.zeros([int(x) for x in t.shape]))
        for n in NS:
            request("rel7", n, torch.randint(100, 120000, (n,), generator=g, dtype=torch.int64), want_logits=False)
            if lane_model is not None:  # (the lane's programs: every chunk of the request at 1024 on the sibling)
                request(
                    "rel7",
                    n,
                    torch.randint(100, 120000, (n,), generator=g, dtype=torch.int64),
                    want_logits=False,
                    pm=lane_model,
                )
            if SPLIT_AB:  # (the split grid's programs: its partial non-zone chunk)
                monkeypatch.setenv("PONE_TAIL_STAIR", "split")
                try:
                    request(
                        "rel7", n, torch.randint(100, 120000, (n,), generator=g, dtype=torch.int64), want_logits=False
                    )
                finally:
                    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
        if RESUME:  # (the resumed request's programs: a zone chunk at an unaligned start h reading the decoder carry)
            _resume_probe(PT, model, stash_rows, cs_rows, tail, m, attns, cs_tensor, res, rid, monkeypatch, mock=True)
        res["result"] = "BUILD_OK"
        logger.info(f"TAILG2_RESULT {rid}: BUILD_OK (mock)")
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        return
    # ---- a DRY real request (writes nothing) after warm(): the programs warm() missed, per step, with the real tensors' specs; the
    # tracker gate starts after it (the integration warms the same way: its junk request before rel7's first capture)
    request("rel7", NS[0], torch.randint(100, 120000, (NS[0],), generator=g, dtype=torch.int64), dry=True)
    if lane_model is not None:  # (and on the lane: its own geometry's sink programs with the real specs)
        request(
            "rel7", NS[0], torch.randint(100, 120000, (NS[0],), generator=g, dtype=torch.int64), dry=True, pm=lane_model
        )
    if TRACE_AB:  # (the direct form's dry requests too)
        tail.trace = False
        for pm_ in [model] + ([lane_model] if lane_model is not None else []):
            request(
                "rel7", NS[0], torch.randint(100, 120000, (NS[0],), generator=g, dtype=torch.int64), dry=True, pm=pm_
            )
        tail.trace = True
    res["missed_by_warm"] = [(lb, d, sp) for lb, d, sp in sink_new["steps"]]
    res["dry_request_new_programs"] = sink_new["n"]
    logger.info(
        f"TAILG2 {rid}: programs warm() missed (built by the dry request): {sink_new['n']}: {res['missed_by_warm']}"
    )
    sink_new.update(n=0, calls=0, steps=[])
    assert m.tap_n.get(USER) is None, "a dry request wrote tap_n"
    if RESUME:
        good = _resume_probe(PT, model, stash_rows, cs_rows, tail, m, attns, cs_tensor, res, rid, monkeypatch)
        res["sink_new_programs_after_warm"] = {k: sink_new[k] for k in ("n", "calls", "steps")}
        res["result"] = "RESUME_PASS" if good else "RESUME_FAIL"
        logger.info(f"TAILG2_RESULT {rid}: {res['result']} (sink programs after warm: {sink_new['n']})")
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        assert good, res["resume"]
        return
    if CLASS_AB:
        good = _class_ab(
            PT, model, lane_model, tail, stash_rows, cs_rows, m, attns, cs_tensor, res, rid, mesh_device, monkeypatch
        )
        res.update(ok=good, result="PASS" if good else "FAIL")
        logger.info(f"TAILG2_RESULT {rid}: {res['result']} class AB")
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        assert good, res.get("class_ab")
        return
    if CARRY_AB:
        good = _carry_ab(
            PT, model, lane_model, tail, stash_rows, cs_rows, m, attns, cs_tensor, res, rid, mesh_device, monkeypatch
        )
        res["sink_new_programs_after_warm"] = {k: sink_new[k] for k in ("n", "calls", "steps")}
        res.update(ok=good, result="PASS" if good else "FAIL")
        logger.info(
            f"TAILG2_RESULT {rid}: {res['result']} carry AB (sink programs after warm: {sink_new['n']}, not gated)"
        )
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        assert good, res.get("carry_ab")
        return
    if TRACE_AB:
        good = _trace_ab(
            PT, model, lane_model, tail, request, stash_rows, cs_rows, m, attns, cs_tensor, res, rid, mesh_device, cols
        )
        res["sink_new_programs_after_warm"] = {k: sink_new[k] for k in ("n", "calls", "steps")}
        good = good and sink_new["n"] == 0
        res.update(ok=good, result="PASS" if good else "FAIL")
        logger.info(f"TAILG2_RESULT {rid}: {res['result']} trace AB (sink programs after warm: {sink_new['n']})")
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        assert good, res.get("trace_ab")
        return
    if PROF:
        _prof_zone(PT, model, lane_model, tail, request, res, rid, mesh_device)
        res["sink_new_programs_after_warm"] = {k: sink_new[k] for k in ("n", "calls", "steps")}
        res["result"] = "PROF_DONE"
        logger.info(f"TAILG2_RESULT {rid}: PROF_DONE")
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        return
    if LANE:
        good = _lane_g1(request, stash_rows, cs_rows, m, model, lane_model, res, rid, cols)
        res["sink_new_programs_after_warm"] = {k: sink_new[k] for k in ("n", "calls", "steps")}
        good = good and sink_new["n"] == 0
        res.update(ok=good, result=("SAVED" if LANE_MODE == "save" else "PASS") if good else "FAIL")
        logger.info(f"TAILG2_RESULT {rid}: {res['result']} (sink programs after warm: {sink_new['n']})")
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        assert good, res.get("lane")
        return
    if PROBE_ONLY:
        _probe_grids(PT, model, request, stash_rows, cs_rows, chunk, res, rid, monkeypatch)
        res["sink_new_programs_after_warm"] = {k: sink_new[k] for k in ("n", "calls", "steps")}
        res["result"] = "PROBE_DONE"
        logger.info(f"TAILG2_RESULT {rid}: PROBE_DONE (sink programs after warm: {sink_new['n']})")
        json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
        return
    ok, per = True, {}
    for n in NS:
        tokens = torch.randint(100, 120000, (n,), generator=g, dtype=torch.int64)
        out = {}
        for which in ("rel7", "own"):
            r = request(which, n, tokens)
            out[which] = dict(r, taps=stash_rows(n), cs=cs_rows(), tap_n=m.tap_n.get(USER))
            lat = [request(which, n, tokens, timed=True) for _ in range(REPS)]
            med = lambda xs: round(sorted(xs)[len(xs) // 2], 3)  # noqa: E731
            out[which]["lat"] = dict(
                wall_ms=med([x["wall"] for x in lat]),
                finish_ms=med([x["fin"] for x in lat]),
                zone_chunk_ms=med([v for x in lat for v in x["times"]["zone"]]),
                other_chunk_ms=med([v for x in lat for v in x["times"]["other"]]) if lat[0]["times"]["other"] else None,
                walls=[round(x["wall"], 2) for x in lat],
            )
        if SPLIT_AB:  # (the split grid, rel7 arm; the uniform grid's rel7 result is the reference)
            monkeypatch.setenv("PONE_TAIL_STAIR", "split")
            try:
                r = request("rel7", n, tokens)
                sp = dict(r, taps=stash_rows(n), cs=cs_rows(), tap_n=m.tap_n.get(USER))
                lat = [request("rel7", n, tokens, timed=True) for _ in range(REPS)]
            finally:
                monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
            med = lambda xs: round(sorted(xs)[len(xs) // 2], 3)  # noqa: E731
            u = out["rel7"]
            split_rec = dict(
                plan=[(lo, hi, last) for lo, hi, last in sp["plan"]],
                tok_equal=sp["tok"] == u["tok"],
                logits_pcc=round(_pcc(u["row"], sp["row"]), 6),
                logits_bit_equal=bool(torch.equal(u["row"], sp["row"])),
                taps_pcc=[
                    round(min(_pcc(u["taps"][c][li], sp["taps"][c][li]) for c in range(cols)), 6) for li in range(3)
                ],
                taps_bit_equal_frac=float((u["taps"][0] == sp["taps"][0]).float().mean()),
                prev_cs_equal={L: bool(torch.equal(u["cs"][L], sp["cs"][L])) for L in u["cs"]},
                tap_n=sp["tap_n"],
                lat=dict(
                    wall_ms=med([x["wall"] for x in lat]),
                    finish_ms=med([x["fin"] for x in lat]),
                    zone_chunk_ms=med([v for x in lat for v in x["times"]["zone"]]),
                    other_chunk_ms=med([v for x in lat for v in x["times"]["other"]])
                    if lat[0]["times"]["other"]
                    else None,
                    walls=[round(x["wall"], 2) for x in lat],
                ),
            )
            split_rec["ok"] = (
                split_rec["logits_pcc"] >= PCC_MIN
                and min(split_rec["taps_pcc"]) >= PCC_MIN
                and split_rec["tap_n"] == n
                and all(split_rec["prev_cs_equal"].values())
                and sum(1 for *_, last in split_rec["plan"] if last is None) == 1
            )
        b, a = out["rel7"], out["own"]
        rec = dict(
            plan=[(lo, hi, last) for lo, hi, last in b["plan"]],
            tok_rel7=b["tok"],
            tok_own=a["tok"],
            tok_equal=b["tok"] == a["tok"],
            logits_pcc=round(_pcc(a["row"], b["row"]), 6),
            tap_n=(b["tap_n"], a["tap_n"]),
            taps_pcc=[round(min(_pcc(a["taps"][c][li], b["taps"][c][li]) for c in range(cols)), 6) for li in range(3)],
            taps_cols_equal=all(torch.equal(b["taps"][0], b["taps"][c]) for c in range(cols)),
            taps_bit_equal_frac=float((a["taps"][0] == b["taps"][0]).float().mean()),
            prev_cs_equal={L: bool(torch.equal(a["cs"][L], b["cs"][L])) for L in a["cs"]},
            prev_cs_set={L: bool(b["cs"][L][512:].max() > -1e8) for L in b["cs"]},
            lat_rel7=b["lat"],
            lat_own=a["lat"],
        )
        # (user policy 11-29: no exact-token-equality gate; the first tokens are logged, the gates are PCC / tap_n / prev_cs)
        good = (
            rec["logits_pcc"] >= PCC_MIN
            and min(rec["taps_pcc"]) >= PCC_MIN
            and rec["taps_cols_equal"]
            and rec["tap_n"] == (n, n)
            and all(rec["prev_cs_equal"].values())
            and all(rec["prev_cs_set"].values())
        )
        if SPLIT_AB:
            rec["split"] = split_rec
            good = good and split_rec["ok"]
        rec["ok"] = good
        ok &= good
        per[str(n)] = rec
        logger.info(f"TAILG2 {rid} n={n}: {json.dumps(rec, default=str)}")
    res["sink_new_programs_after_warm"] = {k: sink_new[k] for k in ("n", "calls", "steps")}
    ok &= sink_new["n"] == 0
    logger.info(
        f"TAILG2 {rid}: sink programs built after warm(): {sink_new['n']} over {sink_new['calls']} sink calls (must be 0)"
    )
    res.update(per=per, ok=ok, result="PASS" if ok else "FAIL")
    logger.info(f"TAILG2_RESULT {rid}: {res['result']}")
    json.dump(res, open(os.path.join(OUT, f"tail_g2_{rid}.json"), "w"), indent=1, default=str)
    assert ok, per


_STEP_GROUP = {
    "engram_rows": "engram",
    "engram_kv": "engram",
    "engram_add": "engram",
    "router": "moe",
    "experts": "moe",
    "shared_expert": "shared_expert",
    "moe_add": "moe",
}


def _step_group(name: str) -> str:
    if name in _STEP_GROUP:
        return _STEP_GROUP[name]
    if name.startswith("ffn") or name == "ffn_residual":
        return "ffn_glue"
    return "attention"  # (attn_hc .. attn_residual: q_a, kv, compressor, indexer, attention)


def _prof_zone(PT, model, lane_model, tail, request, res, rid, md):
    """TAILG2_PROF: see the module docstring. Every timing is synced wall clock on the host (time.perf_counter)."""
    import ttnn

    med = lambda xs: round(sorted(xs)[len(xs) // 2], 3) if xs else None  # noqa: E731
    seq = int(S.data["target"]["seq"])
    sizes = [(model.chunk, model)] + ([(lane_model.chunk, lane_model)] if lane_model is not None else [])
    out = {}

    def sync():
        ttnn.synchronize_device(md)

    def groups_of(per):
        g = {"L0-19": 0.0, "L20": 0.0, "L21-36": 0.0, "L37-39": 0.0}
        for i, v in per.items():
            k = "L0-19" if i < 20 else "L20" if i == 20 else "L21-36" if i < 37 else "L37-39"
            g[k] += v
        return {k: round(v, 3) for k, v in g.items()}

    for c, pm in sizes:
        ns = PROF_NS or [c, c - 300]
        for n in ns:
            if n > c:
                continue  # (one zone chunk at start 0: the request is its own final chunk)
            key = f"{c}/n{n}"
            tokens = torch.randint(
                100, 120000, (n,), generator=torch.Generator().manual_seed(2468 + n), dtype=torch.int64
            )
            rec = {}
            # ---- served (tail bound), synced per request
            lat = [request("rel7", n, tokens, timed=True, pm=pm) for _ in range(REPS)]
            rec["served"] = dict(
                wall_ms=med([x["wall"] for x in lat]),
                chunk_ms=med([v for x in lat for v in x["times"]["zone"]]),
                finish_ms=med([x["fin"] for x in lat]),
            )
            # ---- layers / steps: a sync around every layer (and every step of PROF_STEPS); pipe: no sync inside
            orig_layer, orig_begin, orig_embed = pm.layer, pm.begin_chunk, pm.embed
            step_tab, patched = {}, []

            def timed_steps(L):
                blk = pm.blocks[L]
                saved = dict(blk.fns)
                for name, fn in saved.items():

                    def wrap(*a, _fn=fn, _name=name, **k):
                        if not mode["sync"]:
                            return _fn(*a, **k)
                        sync()
                        t0 = time.perf_counter()
                        r_ = _fn(*a, **k)
                        t1 = time.perf_counter()
                        sync()
                        step_tab.setdefault(L, []).append((_name, (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3))
                        return r_

                    blk.fns[name] = wrap
                blk.__dict__.pop("_lean_ov", None)
                patched.append((blk, saved))

            mode = {"sync": True, "host": {}, "drain": {}}

            def layer_w(i, h, start, st, end=None):
                if mode["sync"]:
                    sync()
                t0 = time.perf_counter()
                o = orig_layer(i, h, start, st, end=end)
                t1 = time.perf_counter()
                mode["host"][i] = mode["host"].get(i, 0.0) + (t1 - t0) * 1e3
                if mode["sync"]:
                    sync()
                    mode["drain"][i] = mode["drain"].get(i, 0.0) + (time.perf_counter() - t1) * 1e3
                return o

            def wrap_plain(fn, label):
                def w(*a, **k):
                    if mode["sync"]:
                        sync()
                    t0 = time.perf_counter()
                    o = fn(*a, **k)
                    t1 = time.perf_counter()
                    mode["host"][label] = mode["host"].get(label, 0.0) + (t1 - t0) * 1e3
                    if mode["sync"]:
                        sync()
                        mode["drain"][label] = mode["drain"].get(label, 0.0) + (time.perf_counter() - t1) * 1e3
                    return o

                return w

            for L in PROF_STEPS:
                if L in pm.blocks:
                    timed_steps(L)
            pm.layer, pm.begin_chunk, pm.embed = (
                layer_w,
                wrap_plain(orig_begin, "begin_chunk"),
                wrap_plain(orig_embed, "embed"),
            )
            try:
                request("rel7", n, tokens, pm=pm)  # (one pass with every sync)
                lay = {k: (round(mode["host"][k], 3), round(mode["drain"].get(k, 0.0), 3)) for k in mode["host"]}
                host_l = {i: v[0] for i, v in lay.items() if isinstance(i, int)}
                tot_l = {i: v[0] + v[1] for i, v in lay.items() if isinstance(i, int)}
                rec["layers"] = dict(
                    per_layer={str(k): v for k, v in lay.items()},
                    host_by_group=groups_of(host_l),
                    synced_by_group=groups_of(tot_l),
                    host_sum=round(sum(host_l.values()), 3),
                    synced_sum=round(sum(tot_l.values()), 3),
                )
                steps = {}
                for L, rows in step_tab.items():
                    g = {}
                    for name, h_, d_ in rows:
                        a = g.setdefault(_step_group(name), [0.0, 0.0])
                        a[0] += h_
                        a[1] += d_
                    steps[str(L)] = dict(
                        by_group={k: (round(v[0], 3), round(v[1], 3)) for k, v in g.items()},
                        per_step=[(nm, round(h_, 3), round(d_, 3)) for nm, h_, d_ in rows],
                    )
                rec["steps"] = steps
                step_tab.clear()
                # pipe: no sync inside the chunk; the host enqueue per layer (one sync at the end, in request)
                mode.update(sync=False, host={}, drain={})
                tp = time.perf_counter()
                request("rel7", n, tokens, pm=pm)
                rec["pipe"] = dict(
                    wall_ms=round((time.perf_counter() - tp) * 1e3, 3),
                    host_by_group=groups_of({i: v for i, v in mode["host"].items() if isinstance(i, int)}),
                    host_sum=round(sum(v for i, v in mode["host"].items() if isinstance(i, int)), 3),
                    begin_embed_host=round(mode["host"].get("begin_chunk", 0.0) + mode["host"].get("embed", 0.0), 3),
                )
            finally:
                pm.layer, pm.begin_chunk, pm.embed = orig_layer, orig_begin, orig_embed
                for blk, saved in patched:
                    blk.fns.clear()
                    blk.fns.update(saved)
                    blk.__dict__.pop("_lean_ov", None)
            et = getattr(pm, "engram_times", None)
            rec["engram_times"] = {str(k): v for k, v in et.items()} if isinstance(et, dict) else None
            # ---- trace: every layer its own capture, replayed (tail unbound)
            if PROF_TRACE:
                rec["trace"] = _prof_trace(pm, tokens, n, seq, md, groups_of, med)
            out[key] = rec
            logger.info(f"TAILG2 {rid} prof {key}: {json.dumps(rec, default=str)}")
    res["prof"] = out


def _prof_trace(pm, tokens, n, seq, md, groups_of, med):
    """one zone chunk at start 0 layer by layer, each layer captured as a trace and replayed (median of 5 synced replays = its device ms)"""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import tail_api

    C = pm.chunk
    plan = PT_zone_plan(pm, n)
    assert len(plan) == 1 and plan[0][2] is None, plan
    prev = tail_api.install(None)
    st = pm.new_state(seq)
    dev, errs, cap_ms = {}, {}, {}
    try:
        ids = torch.full((C,), 0xFFFFFFFF, dtype=torch.int64)
        ids[:n] = tokens[:n]
        st.note_tokens(ids, 0, n)
        pm.begin_chunk(ids, 0, last=None)
        if hasattr(pm, "wait_engram"):
            pm.wait_engram()
        h = pm.embed(ids, 0)
        ttnn.synchronize_device(md)
        for i in pm.layers:
            t0 = time.perf_counter()
            tid, h2 = None, None
            try:
                tid = ttnn.begin_trace_capture(md, cq_id=0)
                try:
                    h2 = pm.layer(i, h, 0, st, end=n)
                finally:
                    ttnn.end_trace_capture(md, tid, cq_id=0)
                cap_ms[i] = round((time.perf_counter() - t0) * 1e3, 1)
                ttnn.execute_trace(md, tid, cq_id=0, blocking=True)  # (the capture recorded only: this computes h2)
                ts = []
                for _ in range(5):
                    ttnn.synchronize_device(md)
                    tr = time.perf_counter()
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    ts.append((time.perf_counter() - tr) * 1e3)
                dev[i] = med(ts)
            except Exception as e:  # noqa: BLE001 - a layer that cannot be captured is a finding; it runs eager
                errs[str(i)] = f"{type(e).__name__}: {str(e)[:400]}"
                if h2 is None:
                    h2 = pm.layer(i, h, 0, st, end=n)
            finally:
                if tid is not None:
                    try:
                        ttnn.release_trace(md, tid)
                    except Exception:  # noqa: BLE001
                        pass
            pm.free(h)
            h = h2
        ttnn.synchronize_device(md)
        pm.free(h)
        if hasattr(pm, "end_chunk"):
            pm.end_chunk(st)
    finally:
        st.free()
        tail_api.install(prev)
    return dict(
        device_ms_by_layer={str(k): v for k, v in dev.items()},
        device_by_group=groups_of(dev),
        device_sum=round(sum(dev.values()), 3),
        layers_traced=len(dev),
        capture_errors=errs,
        capture_ms_median=med(list(cap_ms.values())),
    )


def _class_ab(PT, model, lane_model, tail, stash_rows, cs_rows, m, attns, cs_tensor, res, rid, md, monkeypatch):
    """TAILG2_CLASS_AB: see the module docstring"""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import ccl as PCCL
    from models.demos.deepseek_v41_flash_d_p.tt import tail_api
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import (
        _bsel_at,
        _HostBook,
        _prewrite_carry_ids,
        _ring_reads,
    )

    monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
    monkeypatch.setenv("PONE_P_TRACE_RING_CARRY", "1")
    seq = int(S.data["target"]["seq"])
    # (identity controls first: h2 = h1 replays at the capture's own start: a mismatch there is the harness / the replay itself, not the start
    #  class; then the same-class pairs h2 = h1 + lcm(chunk, 192))
    cases = [(model, 1024, 1024, 5820), (model, 1024, 1024 + 15360, 5820), (model, 11264, 11264 + 15360, 1100)]
    if lane_model is not None:
        cases += [(lane_model, 1536, 1536, 1100), (lane_model, 1536, 1536 + 3072, 1100)]
    out, good = {}, True

    def rows(tok, row, n, st):
        t = stash_rows(n)
        rg = {}
        for i in (0, 20, 39):
            r_ = getattr(st.window.get(i), "ring", None)
            if r_ is not None and getattr(r_, "t", None) is not None:
                rg[i] = torch.cat([ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(r_.t)]).clone()
        return dict(
            tok=tok,
            row=row.clone(),
            taps=[x.clone() for x in t],
            cs={L: v.clone() for L, v in cs_rows().items()},
            tap_n=m.tap_n.get(USER),
            rings=rg,
        )

    def reset_cs():
        for a in attns.values():
            ttnn.copy(cs_tensor(), a.prev_cs)

    def resume(pm, st, toks, n, h, buf, traces, capture):
        """the request [h, n) resumed on ``st`` (its prefix [0, h) ran eager on st), every chunk ONE full-chunk trace (embed from the pinned ids
        buffer + every layer + end_chunk, the final chunk's last output kept) with the sink bound: ``capture`` records them (+ the host
        bookkeeping, _HostBook, + the finish's device half), else replays the recorded ones at this request's own host half
        """
        plan = PT.zone_plan(n, pm.chunk, start=h, exact_rows=pm.exact_rows() if pm.decoder else 2668, carry_from=h)
        layers = list(pm.layers)
        prev = tail_api.install(tail)
        tail.bind(USER, n, True, chunk=pm.chunk)
        info = dict(plan=[tuple(p) for p in plan], prewrite_refused=[], ring_reads={})
        try:
            last_out, last_lo = None, plan[-1][0]
            for k, (lo, hi, last) in enumerate(plan):
                ids = torch.full((pm.chunk,), 0xFFFFFFFF, dtype=torch.int64)
                ids[: hi - lo] = toks[lo:hi]
                st.note_tokens(ids, lo, hi)
                # (P's host half: chunk scalars, Engram, the sink's begin_chunk; ``valid`` = the chunk's real end: without it the chunk
                #  scalars' end is lo + chunk and every Ind word of a partial chunk is wrong in a capture / replay (eager falls back to its
                #  direct values): perf-trace c8fa31a1291, the cause of CLASS_AB run 1's mismatches)
                pm.begin_chunk(ids, lo, last=last, valid=hi - lo)
                if hasattr(pm, "wait_engram"):
                    pm.wait_engram()
                reads = _ring_reads(st, lo)
                if reads:
                    info["ring_reads"][lo] = len(reads)
                    why = _prewrite_carry_ids(st, lo, reads)
                    if why is not None:
                        info["prewrite_refused"].append((lo, why))
                host = ttnn.from_torch(
                    ids.reshape(-1).clamp(0, pm.vocab - 1).to(torch.int32).reshape(pm.sp, pm.chunk // pm.sp),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ShardTensor2dMesh(md, mesh_shape=tuple(md.shape), dims=(0, None)),
                )
                ttnn.copy_host_to_device_tensor(host, buf)
                final = k == len(plan) - 1
                if capture:

                    def device_half(lo=lo, hi=hi, final=final):
                        h_ = pm.embed(None, lo, dev_ids=buf)
                        for i in layers:
                            h2 = pm.layer(i, h_, lo, st, end=hi)
                            pm.free(h_)
                            h_ = h2
                        if not final:
                            pm.free(h_)
                        pm.end_chunk(st)
                        return h_ if final else None

                    book = _HostBook(st, layers, lo, hi, partial=int(hi) < int(lo) + pm.chunk)
                    tid = ttnn.begin_trace_capture(md, cq_id=0)
                    try:
                        o = device_half()
                    finally:
                        ttnn.end_trace_capture(md, tid, cq_id=0)
                        book.stop()
                    traces[k] = (tid, o, book)
                    info.setdefault("books_ok", []).append(bool(book.ok))
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
                else:
                    tid, o, book = traces[k]
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                    book.apply(pm, st, lo, hi)
                if final:
                    last_out = o
            if capture:
                ftid = ttnn.begin_trace_capture(md, cq_id=0)
                try:
                    fo = tail.finish_device(last_out)
                finally:
                    ttnn.end_trace_capture(md, ftid, cq_id=0)
                traces["fin"] = (ftid, fo)
                ttnn.execute_trace(md, ftid, cq_id=0, blocking=True)
            else:
                tail.finish_check(last_lo)
                ttnn.execute_trace(md, traces["fin"][0], cq_id=0, blocking=False)
            tok, row = tail.finish_host(*traces["fin"][1], own=False)
        except BaseException:
            tail.unbind()
            raise
        finally:
            tail_api.install(prev)
        pm.sync()
        return tok, row, info

    for pm, h1, h2, sfx in cases:
        n1, n2 = h1 + sfx, h2 + sfx
        key = f"{pm.chunk}/h{h1}->h{h2}/sfx{sfx}"
        t1 = torch.randint(100, 120000, (n1,), generator=torch.Generator().manual_seed(7000 + n1), dtype=torch.int64)
        t2 = torch.randint(100, 120000, (n2,), generator=torch.Generator().manual_seed(7000 + n2), dtype=torch.int64)
        rec = {}
        # the reference: request 2 eager (its prefix, then the resume at h2), on a fresh slot state
        reset_cs()
        st_r = pm.new_state(seq)
        try:
            PT.run_request(pm, st_r, t2, h2, tail, user=USER, want_logits=False)
            reset_cs()
            tok, row, plan = PT.run_request(
                pm, st_r, t2, n2, tail, user=USER, want_logits=True, start=h2, carry_from=h2
            )
            pm.sync()
            ref = rows(tok, row, n2, st_r)
            rec["bsel_ref"] = bool(_bsel_at(pm, st_r, h2))
        finally:
            st_r.free()
        # every program of request 1's resume built eagerly first (a scratch slot): the capture must build none
        reset_cs()
        st_w = pm.new_state(seq)
        try:
            PT.run_request(pm, st_w, t1, h1, tail, user=USER, want_logits=False)
            reset_cs()
            PT.run_request(pm, st_w, t1, n1, tail, user=USER, want_logits=True, start=h1, carry_from=h1)
            pm.sync()
        finally:
            st_w.free()
        # ONE slot state for both requests (as P's served slot): request 1 captures at h1, request 2 replays at h2
        st = pm.new_state(seq)
        buf = pm._host_emb_ids(torch.zeros(pm.chunk, dtype=torch.int64))
        PCCL.pin(md, buf)
        traces = {}
        try:
            reset_cs()
            PT.run_request(pm, st, t1, h1, tail, user=USER, want_logits=False)
            rec["bsel_h1"] = bool(_bsel_at(pm, st, h1))
            reset_cs()
            _, _, info1 = resume(pm, st, t1, n1, h1, buf, traces, capture=True)
            reset_cs()
            PT.run_request(pm, st, t2, h2, tail, user=USER, want_logits=False)
            rec["bsel_h2"] = bool(_bsel_at(pm, st, h2))
            reset_cs()
            tok2, row2, info2 = resume(pm, st, t2, n2, h2, buf, traces, capture=False)
            got = rows(tok2, row2, n2, st)
        finally:
            for k, v in traces.items():
                try:
                    ttnn.release_trace(md, v[0])
                except Exception:  # noqa: BLE001
                    pass
            st.free()
        eq = dict(
            plan=[(lo - h1, hi - h1, last) for lo, hi, last in info1["plan"]]
            == [(lo - h2, hi - h2, last) for lo, hi, last in info2["plan"]],
            tok=got["tok"] == ref["tok"],
            logits=bool(torch.equal(got["row"], ref["row"])),
            taps=all(torch.equal(a, b) for a, b in zip(got["taps"], ref["taps"])),
            prev_cs=all(torch.equal(got["cs"][L], ref["cs"][L]) for L in ref["cs"]),
            tap_n=got["tap_n"] == ref["tap_n"] == n2,
            rings=set(got["rings"]) == set(ref["rings"])
            and all(torch.equal(got["rings"][i], ref["rings"][i]) for i in ref["rings"]),
        )
        rec["rings_by_layer"] = {
            i: bool(torch.equal(got["rings"][i], ref["rings"][i])) for i in ref["rings"] if i in got["rings"]
        }
        same_class = rec["bsel_h1"] == rec["bsel_h2"]
        ok = (
            same_class
            and all(eq.values())
            and all(info1.get("books_ok", []))
            and not info1["prewrite_refused"]
            and not info2["prewrite_refused"]
        )
        rec.update(equal=eq, same_bsel=same_class, capture=info1, replay=info2, ok=ok, tok=ref["tok"])
        good &= ok
        out[key] = rec
        logger.info(f"TAILG2 {rid} class_ab {key}: {json.dumps(rec, default=str)}")
    res["class_ab"] = out
    return good


def _carry_ab(PT, model, lane_model, tail, stash_rows, cs_rows, m, attns, cs_tensor, res, rid, md, monkeypatch):
    """TAILG2_CARRY_AB: see the module docstring"""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import tail_api
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import _prewrite_carry_ids, _ring_reads

    seq = int(S.data["target"]["seq"])
    cases = [("split", model, 12017, None), ("resume", model, 12017, 11264)]
    if lane_model is not None:
        cases.append(("resume", lane_model, 2600, 1536))
    ring_layers = [0, 20, 39]
    out, good = {}, True

    def rows(r_, n):
        t = stash_rows(n)
        return dict(
            tok=r_["tok"],
            row=r_["row"].clone(),
            taps=[x.clone() for x in t],
            cs={L: v.clone() for L, v in cs_rows().items()},
            tap_n=m.tap_n.get(USER),
        )

    def rings_of(st):
        o = {}
        for i in ring_layers:
            r_ = getattr(st.window.get(i), "ring", None)
            if r_ is not None and getattr(r_, "t", None) is not None:
                o[i] = torch.cat([ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(r_.t)]).clone()
        return o

    def traced_run(pm, st, tokens, n, start, carry_from):
        """every layer of every chunk its own capture, the ring-carry ids written in each chunk's host half (_prewrite_carry_ids)"""
        plan = PT.zone_plan(
            n, pm.chunk, start=start, exact_rows=pm.exact_rows() if pm.decoder else 2668, carry_from=carry_from
        )
        prev = tail_api.install(tail)
        tail.bind(USER, n, True, chunk=pm.chunk)
        errs, refused, reads_seen = {}, [], {}
        try:
            out_h, last_lo = None, plan[-1][0]
            for lo, hi, last in plan:
                ids = torch.full((pm.chunk,), 0xFFFFFFFF, dtype=torch.int64)
                ids[: hi - lo] = tokens[lo:hi]
                st.note_tokens(ids, lo, hi)
                pm.begin_chunk(ids, lo, last=last)
                if hasattr(pm, "wait_engram"):
                    pm.wait_engram()
                reads = _ring_reads(st, lo)
                if reads:
                    reads_seen[lo] = len(reads)
                    why = _prewrite_carry_ids(st, lo, reads)
                    if why is not None:
                        refused.append((lo, why))
                h = pm.embed(ids, lo)
                ttnn.synchronize_device(md)
                for i in pm.layers:
                    tid, h2 = None, None
                    try:
                        tid = ttnn.begin_trace_capture(md, cq_id=0)
                        try:
                            h2 = pm.layer(i, h, lo, st, end=hi)
                        finally:
                            ttnn.end_trace_capture(md, tid, cq_id=0)
                        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
                    except Exception as e:  # noqa: BLE001
                        errs[f"{lo}/{i}"] = f"{type(e).__name__}: {str(e)[:300]}"
                        if h2 is None:
                            h2 = pm.layer(i, h, lo, st, end=hi)
                    finally:
                        if tid is not None:
                            try:
                                ttnn.release_trace(md, tid)
                            except Exception:  # noqa: BLE001
                                pass
                    pm.free(h)
                    h = h2
                if lo == last_lo:
                    out_h = h
                else:
                    pm.free(h)
            tok, row = tail.finish(out_h, last_lo)
            pm.free(out_h)
        except BaseException:
            tail.unbind()
            raise
        finally:
            tail_api.install(prev)
        return dict(tok=tok, row=row, plan=plan), errs, refused, reads_seen

    for name, pm, n, h in cases:
        key = f"{name}/{pm.chunk}/n{n}" + (f"/h{h}" if h else "")
        tokens = torch.randint(100, 120000, (n,), generator=torch.Generator().manual_seed(4242 + n), dtype=torch.int64)
        got, info = {}, {}
        for arm in ("old", "fixed", "traced"):
            monkeypatch.setenv("DS41_RING_CARRY_FIXED", "0" if arm == "old" else "1")
            monkeypatch.setenv("PONE_P_TRACE_RING_CARRY", "1" if arm == "traced" else "0")
            if name == "split":
                monkeypatch.setenv("PONE_TAIL_STAIR", "split")
            else:
                monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
            for a in attns.values():
                ttnn.copy(cs_tensor(), a.prev_cs)
            st = pm.new_state(seq)
            try:
                if h:
                    PT.run_request(
                        pm, st, tokens, h, tail, user=USER, want_logits=False
                    )  # (the prefix: its last chunk partial)
                    for a in attns.values():
                        ttnn.copy(cs_tensor(), a.prev_cs)
                start, cf = (h, h) if h else (0, None)
                if arm == "traced":
                    r_, errs, refused, reads_seen = traced_run(pm, st, tokens, n, start, cf)
                    info = dict(capture_errors=errs, prewrite_refused=refused, ring_read_chunks=reads_seen)
                else:
                    tok, row, plan = PT.run_request(
                        pm, st, tokens, n, tail, user=USER, want_logits=True, start=start, carry_from=cf
                    )
                    r_ = dict(tok=tok, row=row, plan=plan)
                pm.sync()
                got[arm] = dict(rows(r_, n), rings=rings_of(st), plan=[tuple(p) for p in r_["plan"]])
            finally:
                st.free()
                monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
                monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)
        monkeypatch.setenv("DS41_RING_CARRY_FIXED", "1")
        monkeypatch.delenv("PONE_P_TRACE_RING_CARRY", raising=False)
        ref = got["old"]
        eq = {}
        for arm in ("fixed", "traced"):
            x = got[arm]
            eq[arm] = dict(
                plan=x["plan"] == ref["plan"],
                tok=x["tok"] == ref["tok"],
                logits=bool(torch.equal(x["row"], ref["row"])),
                taps=all(torch.equal(a, b) for a, b in zip(x["taps"], ref["taps"])),
                prev_cs=all(torch.equal(x["cs"][L], ref["cs"][L]) for L in ref["cs"]),
                tap_n=x["tap_n"] == ref["tap_n"] == n,
                rings=set(x["rings"]) == set(ref["rings"])
                and all(torch.equal(x["rings"][i], ref["rings"][i]) for i in ref["rings"]),
            )
        ok = (
            all(all(v.values()) for v in eq.values())
            and not info.get("capture_errors")
            and not info.get("prewrite_refused")
            and bool(info.get("ring_read_chunks"))
        )
        rec = dict(plan=ref["plan"], tok=ref["tok"], equal=eq, ok=ok, **info)
        good &= ok
        out[key] = rec
        logger.info(f"TAILG2 {rid} carry_ab {key}: {json.dumps(rec, default=str)}")
    res["carry_ab"] = out
    return good


def _trace_ab(PT, model, lane_model, tail, request, stash_rows, cs_rows, m, attns, cs_tensor, res, rid, md, cols):
    """TAILG2_TRACE_AB: see the module docstring"""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import tail_api

    med = lambda xs: round(sorted(xs)[len(xs) // 2], 3) if xs else None  # noqa: E731
    seq = int(S.data["target"]["seq"])
    sizes = [(model.chunk, model)] + ([(lane_model.chunk, lane_model)] if lane_model is not None else [])
    out, good = {}, True

    def rows(r_):
        t = stash_rows(r_["n"])
        return dict(
            tok=r_["tok"],
            row=r_["row"].clone(),
            taps=[x.clone() for x in t],
            cs={L: v.clone() for L, v in cs_rows().items()},
            tap_n=m.tap_n.get(USER),
        )

    def traced(pm, tokens, n):
        """every layer of every chunk its own capture (sink bound, trace mode), replayed; finish eager"""
        for a in attns.values():
            ttnn.copy(cs_tensor(), a.prev_cs)
        plan = PT_zone_plan(pm, n)
        st = pm.new_state(seq)
        prev = tail_api.install(tail)
        tail.bind(USER, n, True, chunk=pm.chunk)
        dev, errs = {}, {}
        try:
            out_h, last_lo = None, plan[-1][0]
            for lo, hi, last in plan:
                ids = torch.full((pm.chunk,), 0xFFFFFFFF, dtype=torch.int64)
                ids[: hi - lo] = tokens[lo:hi]
                st.note_tokens(ids, lo, hi)
                pm.begin_chunk(ids, lo, last=last)  # (P's host half: also the sink's, tail_api.begin_chunk)
                if hasattr(pm, "wait_engram"):
                    pm.wait_engram()  # (no write may land during a capture)
                h = pm.embed(ids, lo)
                ttnn.synchronize_device(md)
                for i in pm.layers:
                    tid, h2 = None, None
                    try:
                        tid = ttnn.begin_trace_capture(md, cq_id=0)
                        try:
                            h2 = pm.layer(i, h, lo, st, end=hi)
                        finally:
                            ttnn.end_trace_capture(md, tid, cq_id=0)
                        ttnn.synchronize_device(md)
                        tr = time.perf_counter()
                        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                        ttnn.synchronize_device(md)
                        dev.setdefault(i, []).append((time.perf_counter() - tr) * 1e3)
                    except Exception as e:  # noqa: BLE001
                        errs[f"{lo}/{i}"] = f"{type(e).__name__}: {str(e)[:400]}"
                        if h2 is None:
                            h2 = pm.layer(i, h, lo, st, end=hi)
                    finally:
                        if tid is not None:
                            try:
                                ttnn.release_trace(md, tid)
                            except Exception:  # noqa: BLE001
                                pass
                    pm.free(h)
                    h = h2
                if lo == last_lo:
                    out_h = h
                else:
                    pm.free(h)
            # (part 4: the finish's device half captured as its own trace with the final chunk's kept output, replayed; host half after)
            fin_dev = None
            if FINISH_TRACE:
                tid = ttnn.begin_trace_capture(md, cq_id=0)
                try:
                    tok_t, logits = tail.finish_device(out_h)
                finally:
                    ttnn.end_trace_capture(md, tid, cq_id=0)
                ttnn.synchronize_device(md)
                tf = time.perf_counter()
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                fin_dev = (time.perf_counter() - tf) * 1e3
                tok, row = tail.finish_host(tok_t, logits, own=False)
                ttnn.release_trace(md, tid)
                pm.free(tok_t)
                pm.free(logits)
            else:
                tok, row = tail.finish(out_h, last_lo)
            pm.free(out_h)
        except BaseException:
            tail.unbind()
            raise
        finally:
            tail_api.install(prev)
            st.free()
        pm.sync()
        return dict(tok=tok, row=row, n=n, fin_dev=fin_dev), dev, errs

    for c, pm in sizes:
        for n in NS:
            key = f"{c}/n{n}"
            tokens = torch.randint(
                100, 120000, (n,), generator=torch.Generator().manual_seed(1357 + n), dtype=torch.int64
            )
            got, lat = {}, {}
            for arm in ("direct", "eager"):
                tail.trace = arm == "eager"
                r_ = request("rel7", n, tokens, pm=pm)
                got[arm] = rows(dict(r_, n=n))
                xs = [request("rel7", n, tokens, timed=True, pm=pm) for _ in range(REPS)]
                lat[arm] = dict(wall_ms=med([x["wall"] for x in xs]), finish_ms=med([x["fin"] for x in xs]))
            tail.trace = True
            t_r, dev, errs = traced(pm, tokens, n)
            got["traced"] = rows(t_r)
            ref = got["direct"]
            eq = {}
            for arm in ("eager", "traced"):
                x = got[arm]
                eq[arm] = dict(
                    tok=x["tok"] == ref["tok"],
                    logits=bool(torch.equal(x["row"], ref["row"])),
                    taps=all(torch.equal(a, b) for a, b in zip(x["taps"], ref["taps"])),
                    prev_cs=all(torch.equal(x["cs"][L], ref["cs"][L]) for L in ref["cs"]),
                    tap_n=x["tap_n"] == ref["tap_n"] == n,
                )
            ok = all(all(v.values()) for v in eq.values()) and not errs
            rec = dict(
                plan=[(lo, hi, last) for lo, hi, last in PT_zone_plan(pm, n)],
                tok=ref["tok"],
                equal=eq,
                capture_errors=errs,
                lat=lat,
                traced_device_ms_sum=round(sum(med(v) for v in dev.values()), 3) if dev else None,
                traced_layer_calls=sum(len(v) for v in dev.values()),
                traced_finish_device_ms=None if t_r.get("fin_dev") is None else round(t_r["fin_dev"], 3),
                ok=ok,
            )
            good &= ok
            out[key] = rec
            logger.info(f"TAILG2 {rid} trace_ab {key}: {json.dumps(rec, default=str)}")
    res["trace_ab"] = out
    return good


def PT_zone_plan(pm, n):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

    return PT.zone_plan(n, pm.chunk, exact_rows=pm.exact_rows() if pm.decoder else 2668)


def _lane_g1(request, stash_rows, cs_rows, m, model, lane_model, res, rid, cols):
    """TAILG2_LANE: per n the request on the lane (save: the single-size model at the lane's chunk; cmp: the main model's sibling), its
    result rows and latency; save writes them, cmp compares them bit for bit with the saved ones and also runs the main size (see above).
    """
    med = lambda xs: round(sorted(xs)[len(xs) // 2], 3)  # noqa: E731

    def lat_of(xs):
        return dict(
            wall_ms=med([x["wall"] for x in xs]),
            finish_ms=med([x["fin"] for x in xs]),
            zone_chunk_ms=med([v for x in xs for v in x["times"]["zone"]]),
            other_chunk_ms=med([v for x in xs for v in x["times"]["other"]]) if xs[0]["times"]["other"] else None,
            walls=[round(x["wall"], 2) for x in xs],
        )

    pm = model if lane_model is None else lane_model
    out, good = {}, True
    for n in NS:
        tokens = torch.randint(100, 120000, (n,), generator=torch.Generator().manual_seed(1357 + n), dtype=torch.int64)
        r = request("rel7", n, tokens, pm=pm)
        taps = stash_rows(n)
        got = dict(
            tok=r["tok"],
            row=r["row"].clone(),
            taps=taps[0].clone(),
            cs={L: v.clone() for L, v in cs_rows().items()},
            tap_n=m.tap_n.get(USER),
            plan=[(lo, hi, last) for lo, hi, last in r["plan"]],
        )
        rec = dict(
            plan=got["plan"],
            tok=got["tok"],
            tap_n=got["tap_n"],
            taps_cols_equal=all(torch.equal(taps[0], taps[c]) for c in range(cols)),
            lat=lat_of([request("rel7", n, tokens, timed=True, pm=pm) for _ in range(REPS)]),
        )
        ok = rec["taps_cols_equal"] and rec["tap_n"] == n and all(last is None for *_, last in got["plan"])
        path = os.path.join(LANE_REF, f"lane_ref_{LANE}_n{n}.pt")
        if LANE_MODE == "save":
            os.makedirs(LANE_REF, exist_ok=True)
            torch.save(got, path)
            rec["saved"] = path
        else:
            ref = torch.load(path)
            rec.update(
                ref_plan_equal=ref["plan"] == got["plan"],
                tok_equal=ref["tok"] == got["tok"],
                logits_bit_equal=bool(torch.equal(ref["row"], got["row"])),
                taps_bit_equal=bool(torch.equal(ref["taps"], got["taps"])),
                prev_cs_bit_equal={L: bool(torch.equal(ref["cs"][L], got["cs"][L])) for L in got["cs"]},
                ref_tap_n=ref["tap_n"],
            )
            if not rec["logits_bit_equal"]:
                rec["logits_pcc_vs_ref"] = round(_pcc(ref["row"], got["row"]), 8)
            ok = (
                ok
                and rec["ref_plan_equal"]
                and rec["tok_equal"]
                and rec["logits_bit_equal"]
                and rec["taps_bit_equal"]
                and all(rec["prev_cs_bit_equal"].values())
            )
            # the same request on the main size (another chunking: PCC, not bit-equality; not a gate) and its latency
            r5 = request("rel7", n, tokens, pm=model)
            t5 = stash_rows(n)[0]
            rec["main"] = dict(
                chunk=model.chunk,
                plan=[(lo, hi, last) for lo, hi, last in r5["plan"]],
                tok=r5["tok"],
                tok_equal_lane=r5["tok"] == got["tok"],
                logits_pcc=round(_pcc(got["row"], r5["row"]), 6),
                taps_pcc=[round(_pcc(got["taps"][li], t5[li]), 6) for li in range(3)],
                lat=lat_of([request("rel7", n, tokens, timed=True, pm=model) for _ in range(REPS)]),
            )
        rec["ok"] = ok
        good &= ok
        out[str(n)] = rec
        logger.info(f"TAILG2 {rid} lane n={n}: {json.dumps(rec, default=str)}")
    res["lane"] = out
    return good


def _probe_grids(PT, model, request, stash_rows, cs_rows, chunk, res, rid, monkeypatch):
    """TAILG2_PROBE_ONLY: per n and grid, the rel7 arm once with the outputs of PROBE_LAYERS read back per position (layer wrapper around
    model.layer); per layer the per-position difference between the first two grids; results saved for the cross-run compare.
    """
    cap = {"on": False, "rows": {}}
    orig = model.layer

    def layer_cap(i, h, start, st_, end=None):
        out = orig(i, h, start, st_, end=end)
        if cap["on"] and i in PROBE_LAYERS and hasattr(out, "streams"):
            hi = start + chunk if end is None else int(end)
            cap["rows"][(i, int(start))] = model.to_host(out)[: hi - start].to(torch.bfloat16)
        return out

    monkeypatch.setattr(model, "layer", layer_cap)
    out = {}
    try:
        for n in NS:
            tokens = torch.randint(
                100, 120000, (n,), generator=torch.Generator().manual_seed(1357 + n), dtype=torch.int64
            )
            got = {}
            for grid in PROBE_GRIDS:
                if grid == "split":
                    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
                else:
                    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
                cap.update(on=True, rows={})
                try:
                    r = request("rel7", n, tokens)
                finally:
                    cap["on"] = False
                    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
                full = {}
                for L in PROBE_LAYERS:
                    parts = sorted((lo, t) for (i, lo), t in cap["rows"].items() if i == L)
                    full[L] = torch.cat([t for _, t in parts], dim=0)[:n]
                got[grid] = dict(
                    plan=[(lo, hi, last) for lo, hi, last in r["plan"]],
                    tok=r["tok"],
                    row=r["row"],
                    taps=stash_rows(n)[0],
                    cs=cs_rows(),
                    layers=full,
                )
                if SAVE_DIR:
                    os.makedirs(SAVE_DIR, exist_ok=True)
                    torch.save(
                        dict(
                            plan=got[grid]["plan"],
                            tok=r["tok"],
                            row=r["row"],
                            taps=got[grid]["taps"],
                            cs=got[grid]["cs"],
                            l19_last1024=full[max(PROBE_LAYERS)][max(0, n - 1024) :].clone(),
                            chunk=chunk,
                        ),
                        os.path.join(SAVE_DIR, f"probe_{chunk}_{grid}_n{n}.pt"),
                    )
            rec = {g: dict(plan=v["plan"], tok=v["tok"]) for g, v in got.items()}
            if len(PROBE_GRIDS) >= 2:
                a, b = got[PROBE_GRIDS[0]], got[PROBE_GRIDS[1]]
                cut = b["plan"][-1][0]
                rec["cut"] = cut
                rec["logits_pcc"] = round(_pcc(a["row"], b["row"]), 6)
                rec["taps_pcc"] = [round(_pcc(a["taps"][li], b["taps"][li]), 6) for li in range(3)]
                rec["prev_cs_pcc"] = {L: round(_pcc(a["cs"][L], b["cs"][L]), 8) for L in a["cs"]}
                for L in PROBE_LAYERS:
                    x, y = a["layers"][L].float(), b["layers"][L].float()
                    d = (x - y).abs().amax(-1)
                    nz = (d > 0).nonzero()
                    bins = {}
                    for lo in range(0, n, 256):
                        hi = min(lo + 256, n)
                        den = x[lo:hi].norm().clamp_min(1e-30)
                        bins[lo] = float((x[lo:hi] - y[lo:hi]).norm() / den)
                    rec[f"L{L}"] = dict(
                        first_diff=int(nz[0]) if nz.numel() else None,
                        rows_diff=int(nz.numel()),
                        max_abs=float(d.max()),
                        rel_by_256=bins,
                        rel_cut_0_256=bins.get(cut // 256 * 256),
                        rel_last_256=bins[max(bins)],
                    )
            out[str(n)] = rec
            logger.info(f"TAILG2 {rid} probe n={n}: {json.dumps(rec, default=str)}")
    finally:
        monkeypatch.setattr(model, "layer", orig)
    res["probe"] = out


def _resume_probe(PT, model, stash_rows, cs_rows, tail, m, attns, cs_tensor, res, rid, monkeypatch, mock=False):
    """TAILG2_RESUME (apc's resume contract row 6): cold vs resumed-with-B vs resumed-without-B on the rel7 arm (see RESUME above)."""
    import ttnn

    seq = int(S.data["target"]["seq"])

    def run(st, tokens, n, start=0, carry_from=None):
        for a in attns.values():
            ttnn.copy(cs_tensor(), a.prev_cs)
        model.sync()
        t = time.perf_counter()
        tok, row, plan = PT.run_request(
            model, st, tokens, n, tail, user=USER, want_logits=not mock, start=start, carry_from=carry_from
        )
        model.sync()
        wall = (time.perf_counter() - t) * 1e3
        if mock:
            return dict(plan=plan, wall=wall)
        return dict(
            tok=tok, row=row, plan=plan, wall=wall, taps=stash_rows(n)[0], cs=cs_rows(), tap_n=m.tap_n.get(USER)
        )

    out, good, warmed = {}, True, set()
    for n in NS:
        tokens = torch.randint(100, 120000, (n,), generator=torch.Generator().manual_seed(1357 + n), dtype=torch.int64)
        st = model.new_state(seq)
        cold = run(st, tokens, n)
        st.free()
        for sfx in RESUME_SUFFIX:
            h = (n - sfx) // 512 * 512
            got = {}
            for arm in ("B", "noB"):
                st = model.new_state(seq)
                run(st, tokens, h)  # (the prefix: P's own rings hold every layer's [h - 128, h) after it)
                if arm == "noB":
                    # (the decoder layers' carry not restored: [h - 128, h) marked skipped -> carry_class 0 at h, their windows cut there.
                    # g2r_a's truncate(h) was undone by begin_chunk's _window_policy (truncate(None) for a ready carry): B == noB)
                    for i in model.decoder:
                        st.window[i].skip(h - 128, h)
                monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
                try:
                    if (
                        not mock and f"{arm}/{n - h}" not in warmed
                    ):  # (the first resume of a shape compiles: a discarded warm pass)
                        st_w = model.new_state(seq)
                        run(st_w, tokens, h)
                        if arm == "noB":
                            for i in model.decoder:
                                st_w.window[i].skip(h - 128, h)
                        run(st_w, tokens, n, start=h, carry_from=h)
                        st_w.free()
                        warmed.add(f"{arm}/{n - h}")
                    got[arm] = run(st, tokens, n, start=h, carry_from=h)
                except ValueError as e:
                    got[arm] = dict(error=str(e)[:300])
                finally:
                    monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)
                    st.free()
            rec = dict(h=h, suffix=n - h, cold_wall=round(cold["wall"], 2))
            for arm, r in got.items():
                if "error" in r:
                    rec[arm] = r
                    continue
                d = dict(plan=r["plan"], wall=round(r["wall"], 2))
                if not mock:
                    d.update(
                        tok=r["tok"],
                        tok_equal_cold=r["tok"] == cold["tok"],
                        logits_pcc=round(_pcc(cold["row"], r["row"]), 6),
                        taps_pcc=[round(_pcc(cold["taps"][i], r["taps"][i]), 6) for i in range(3)],
                        prev_cs_pcc={L: round(_pcc(cold["cs"][L], r["cs"][L]), 8) for L in cold["cs"]},
                        tap_n=r["tap_n"],
                    )
                rec[arm] = d
            if not mock and "row" in got.get("B", {}) and "row" in got.get("noB", {}):
                rec["B_vs_noB_logits_pcc"] = round(_pcc(got["B"]["row"], got["noB"]["row"]), 6)
                rec["B_vs_noB_logits_bit_equal"] = bool(torch.equal(got["B"]["row"], got["noB"]["row"]))
            if not mock:
                b = rec.get("B", {})
                rec["ok"] = "error" not in b and b.get("logits_pcc", 0) >= RESUME_PCC and b.get("tap_n") == n
                good &= rec["ok"]
            out[f"{n}/{n - h}"] = rec
            logger.info(f"TAILG2 {rid} resume n={n} h={h}: {json.dumps(rec, default=str)}")
    res["resume"] = out
    return good
