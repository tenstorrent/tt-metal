# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-op device profile of ONE served decode round of the rel10 tree (lane kf_attn), 40 layers, forced agent routes, on the 4x8 mesh.

Built like tests/test_fusedec_round_prof.py (``_setup``: the demo model on FD_LAYERS, the adaptive runner set of DSV41_SPEC_SET), with the forced
routes of tests/test_stack_round_ab.py (``_Routes``: every MoE layer of every runner takes the ids of KF_ROUTES key ``off_k{k}_s{KF_ROUTE_SEED}``;
the router program still runs). The OpRecorder is armed during every trace capture: each recorded ttnn call keeps its caller, tensor shapes,
generic_op kernel names and its device-operation id range (== GLOBAL CALL COUNT >> 10 of the profiler digest), plus phase marks (embedding,
engramN, layerN, head, mono_tail, accept_commit, commit, drafter_*).

Order (chosen so that only ONE profiler-buffer flush is large): build, compile pass + capture of every runner, unprofiled walls, one warm served
round, then the flush read (whatever the build / compile left in the device buffers, at most TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT programs per
RISC; normal-mode profiling drops markers once a buffer is full, so the wall loops add nothing), then the profiled steps, each followed by its own
ReadDeviceProfiler:
  SRV: one served sampled round ``runner._round`` (A in parts with the Engram row uploads between them | S2 Stage B verify | B1 | B2), the round
       the vLLM server runs at B=8/16 with DSV41_SPEC2_SAMPLED=1 and sampled rows;
  M:   the mono greedy round (its parts replayed back to back), the round of an all-greedy step;
  S:   (optional) the shared sampler trace S (grammar-masked rounds use it);
  SPLIT: (automatic fallback, or on request) every trace of SRV replayed alone with a read after each, for when one round overflows the buffers.
The walls are taken with the profiler-instrumented kernels (TT_METAL_DEVICE_PROFILER=1 compiles the zone markers in), so they read slightly above
an unprofiled build; the lane's plain walls come from the stack / draft2 harness.

Outputs (FD_OUT): oprows.json (recorder rows, marks, traces, meta), walls.json, segments.json (byte ranges of every profiled step in the raw
profile_log_device.csv and in cpp_device_perf_report.csv under TT_METAL_PROFILER_DIR/.logs), prof/<step>_cpp.csv (the digest rows of the step,
header included), l1_report.json (L1 / L1_SMALL / DRAM views after the build, after the captures and after the profiled steps), prof_map.json.
Post-processing: kf_prof_tables.py.

Env: KF_ROUTES (npz), KF_ROUTE_SEED (0), KF_PROF ("SRV,M"), KF_REPS (1), KF_WALLS (1), KF_WALL_LIST ("M,A,S2,B1,B2,SRV,H"), KF_SAMPLE
("0.6,0,0.95": temperature, top_k, top_p of the sampled rows), KF_SPLIT_FALLBACK (1), KF_L1_SMALL (24576), plus FD_B, FD_K, FD_LAYERS, FD_MAX_CTX, FD_BASE_POS, FD_OUT
of test_fusedec_round_prof.py.
"""

import csv
import io
import json
import os
import time

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from models.demos.blackhole.deepseek_v41_flash.tests.op_table_recorder import OpRecorder
from models.demos.blackhole.deepseek_v41_flash.tests.test_stack_round_ab import _Routes

ROUTES = os.environ.get("KF_ROUTES", "")
SEED = int(os.environ.get("KF_ROUTE_SEED", "0"))
PROF = [s for s in os.environ.get("KF_PROF", "SRV,M").split(",") if s]
REPS = int(os.environ.get("KF_REPS", "1"))
WALLS = os.environ.get("KF_WALLS", "1") == "1"
WALL_LIST = os.environ.get("KF_WALL_LIST", "M,A,S2,B1,B2,SRV,H").split(",")
_t, _k, _p = os.environ.get("KF_SAMPLE", "0.6,0,0.95").split(",")
SCFG = dict(temperature=float(_t), top_k=int(_k), top_p=float(_p))
SPLIT_FALLBACK = os.environ.get("KF_SPLIT_FALLBACK", "1") == "1"
OUT = RP.OUT
PDIR = os.environ.get("TT_METAL_PROFILER_DIR", "")
RAW = os.path.join(PDIR, ".logs", "profile_log_device.csv") if PDIR else ""
DIG = os.path.join(PDIR, ".logs", "cpp_device_perf_report.csv") if PDIR else ""
# the served device params (catalog override_tt_config: l1_small_size 24576, trace region per B) instead of the round harness's 16384, so the
# L1 report sees the served L1 split
PARAMS = [
    pytest.param(
        {
            "l1_small_size": int(os.environ.get("KF_L1_SMALL", "24576")),
            "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
            "trace_region_size": int(os.environ.get("DSV41_TRACE_REGION", "1200000000")),
            # DSV41_HARNESS_WL1=<bytes>: the served catalog's worker_l1_size (1344544), as test_fusedec_round_prof.py
            **({"worker_l1_size": int(os.environ["DSV41_HARNESS_WL1"])} if os.environ.get("DSV41_HARNESS_WL1") else {}),
        },
        id="ring",
    )
]


def _log(m):
    print(m, flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# L1 / DRAM state
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _view(dev, bt):
    mv = ttnn.get_memory_view(dev, bt)
    out = dict(
        num_banks=int(mv.num_banks),
        total_bytes_per_bank=int(mv.total_bytes_per_bank),
        total_bytes_allocated_per_bank=int(mv.total_bytes_allocated_per_bank),
        total_bytes_free_per_bank=int(mv.total_bytes_free_per_bank),
        largest_contiguous_bytes_free_per_bank=int(mv.largest_contiguous_bytes_free_per_bank),
    )
    blocks = []
    try:
        for b in mv.block_table:
            blocks.append({str(k): str(v) for k, v in dict(b).items()})
    except Exception as e:  # noqa: BLE001 (report only)
        out["block_table_error"] = f"{type(e).__name__}: {e}"
    alloc = [int(b["address"]) for b in blocks if b.get("allocated") == "yes" and "address" in b]
    out["n_blocks"] = len(blocks)
    out["n_allocated_blocks"] = len(alloc)
    out["lowest_allocated_address_raw"] = min(alloc) if alloc else None
    if bt != ttnn.BufferType.DRAM:
        out["block_table"] = blocks
    return out


class L1Report:
    """ttnn.get_memory_view of the mesh (lockstep allocator: the same on every chip) for L1 / L1_SMALL / DRAM, the allocator base address
    (worker-L1 unreserved base: a program's circular buffers must fit between it and the lowest allocated L1 buffer), and the occupied L1
    ranges of one chip per mesh row when the HYBRID allocator is on (TT_METAL_ALLOCATOR_MODE_HYBRID=1; otherwise the error is recorded).
    """

    def __init__(self, md):
        self.md, self.snaps = md, []

    def snap(self, tag):
        md = self.md
        t0 = time.time()
        s = dict(tag=tag, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        try:
            ttnn.synchronize_device(md)
        except Exception as e:  # noqa: BLE001
            s["sync_error"] = repr(e)
        for name, bt in (
            ("L1", ttnn.BufferType.L1),
            ("L1_SMALL", ttnn.BufferType.L1_SMALL),
            ("DRAM", ttnn.BufferType.DRAM),
        ):
            try:
                s[name] = _view(md, bt)
            except Exception as e:  # noqa: BLE001
                s[name] = dict(error=f"{type(e).__name__}: {e}")
        for name, bt in (
            ("L1", ttnn.BufferType.L1),
            ("L1_SMALL", ttnn.BufferType.L1_SMALL),
            ("DRAM", ttnn.BufferType.DRAM),
        ):
            try:
                s.setdefault("allocator_base", {})[name] = int(ttnn.get_allocator_base_address(md, bt))
            except Exception as e:  # noqa: BLE001
                s.setdefault("allocator_base", {})[name] = f"{type(e).__name__}: {e}"
        try:
            s["max_worker_l1_unreserved_size"] = int(ttnn.get_max_worker_l1_unreserved_size())
        except Exception as e:  # noqa: BLE001
            s["max_worker_l1_unreserved_size"] = f"{type(e).__name__}: {e}"
        lo, base = s.get("L1", {}).get("lowest_allocated_address_raw"), s.get("allocator_base", {}).get("L1")
        if isinstance(lo, int) and isinstance(base, int):
            # FreeList blocks may be bank-relative (offsets from the base) or absolute: below the base means relative
            absolute = lo if lo >= base else base + lo
            s["L1_lowest_allocated_absolute"] = absolute
            s["L1_cb_room_bytes"] = absolute - base
        # the mesh allocator is lockstep (one view for all 32 chips); per-chip ranges exist only under the HYBRID allocator
        try:
            s["device_ids"] = [int(x) for x in md.get_device_ids()]
        except Exception as e:  # noqa: BLE001
            s["device_ids"] = f"{type(e).__name__}: {e}"
        occ = []
        for r in range(md.shape[0]):
            try:
                o = ttnn.experimental_get_l1_occupied_ranges(md, ttnn.MeshCoordinate(r, 0))
                lows = [min(a for a, _ in v) for v in o.values() if v]
                occ.append(
                    dict(
                        row=r,
                        cores=len(o),
                        lowest_occupied_min=min(lows) if lows else None,
                        lowest_occupied_max=max(lows) if lows else None,
                    )
                )
            except Exception as e:  # noqa: BLE001 (needs TT_METAL_ALLOCATOR_MODE_HYBRID=1)
                occ.append(dict(row=r, error=f"{type(e).__name__}: {str(e)[:200]}"))
                break
        s["occupied_ranges"] = occ
        s["seconds"] = round(time.time() - t0, 2)
        self.snaps.append(s)
        json.dump(self.snaps, open(os.path.join(OUT, "l1_report.json"), "w"), indent=1)
        l1 = s.get("L1", {})
        _log(
            f"KF_L1 {tag}: L1 alloc/free/largest per bank {l1.get('total_bytes_allocated_per_bank')}/{l1.get('total_bytes_free_per_bank')}/"
            f"{l1.get('largest_contiguous_bytes_free_per_bank')} lowest {s.get('L1_lowest_allocated_absolute')} base {base} cb_room {s.get('L1_cb_room_bytes')}; "
            f"DRAM free/bank {s.get('DRAM', {}).get('total_bytes_free_per_bank')}"
        )


# ---------------------------------------------------------------------------------------------------------------------------------------------
# phase marks (rel10 SpecDecoder: verify_staged / forward_staged / tails); only the methods that exist are wrapped
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _marks(rec, dec):
    def wrap(obj, attr, name_of):
        if obj is None or not hasattr(obj, attr):
            return False
        f = getattr(obj, attr)

        def w(*a, **k):
            if rec.enabled:
                rec.mark(name_of(a))
            return f(*a, **k)

        setattr(obj, attr, w)
        return True

    got = {}
    got["embedding"] = wrap(dec.embedding, "forward", lambda a: "embedding")
    got["head"] = wrap(dec.head, "forward", lambda a: "head")
    # the Engram slice of a parted trace runs in _layer_rows (right after the part boundary); the unparted path enters at _engram_fwd
    got["engram_rows"] = wrap(dec, "_layer_rows", lambda a: f"engram{a[0]}")
    got["engram"] = wrap(dec, "_engram_fwd", lambda a: f"engram{a[0]}")
    got["mono_tail"] = wrap(dec, "_mono_tail", lambda a: "mono_tail")
    got["accept"] = wrap(dec, "_accept_commit_draft", lambda a: "accept_commit")
    got["tail1"] = wrap(dec, "_tail1_fused", lambda a: "accept_commit")
    got["commit"] = wrap(dec, "_commit_draft", lambda a: "commit_draft")
    got["s2"] = wrap(dec, "forward_sampler_spec2", lambda a: "s2_verify")
    got["sampler"] = wrap(dec, "forward_sampler", lambda a: "sampler")
    for nm in ("write_main_full", "draft_full"):
        got[nm] = wrap(dec.drafter, nm, lambda a, nm=nm: "drafter_" + nm)
    for lid, layer, _ in dec.layers:
        f = layer.forward

        def lw(*a, _f=f, _l=lid, **k):
            if rec.enabled:
                rec.mark(f"layer{_l}")
            return _f(*a, **k)

        layer.forward = lw
    return got


def _layer_types(dec):
    out = {}
    for lid, layer, st in dec.layers:
        a = getattr(layer, "attention", None)
        e = dict(state=str(st), engram=bool(lid in getattr(dec, "engram", {})))
        for k in ("ratio", "compress_ratio", "owner", "is_owner", "index_only", "has_indexer"):
            v = getattr(a, k, None)
            if isinstance(v, (bool, int, float, str)):
                e[k] = v
        e["attn_cls"] = type(a).__name__ if a is not None else None
        e["indexer"] = getattr(a, "indexer", None) is not None
        out[int(lid)] = e
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# profiler segments
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _size(p):
    return os.path.getsize(p) if p and os.path.exists(p) else 0


def _header(p, n):
    if not p or not os.path.exists(p):
        return ""
    with open(p) as f:
        return "".join(f.readline() for _ in range(n))


def _ids(v):
    return [int(x) for x in v] if isinstance(v, list) else ([] if v is None else [int(v)])


def _check(rows_text, want, nchips):
    """digest rows of one step -> {tid: [programs seen x chips, expected, sessions]}"""
    seen, sess = {}, {}
    for r in csv.DictReader(io.StringIO(rows_text)):
        t = r.get("METAL TRACE ID", "")
        if t == "" or int(t) not in want:
            continue
        t = int(t)
        if (r.get("DEVICE KERNEL DURATION [ns]") or "") != "":
            seen[t] = seen.get(t, 0) + 1
        sess.setdefault(t, set()).add(r.get("METAL TRACE REPLAY SESSION ID"))
    return {t: [seen.get(t, 0), want[t] * nchips, sorted(sess.get(t, ()))] for t in want}


# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@pytest.mark.timeout(5400)
@torch.no_grad()
def test_kf_round_prof(mesh_device):
    md = mesh_device
    assert ROUTES, "KF_ROUTES: the forced agent routes npz (routes_b<B>.npz)"
    assert not RP.ROUTES, "FD_ROUTES is replaced by KF_ROUTES here"
    os.makedirs(os.path.join(OUT, "prof"), exist_ok=True)
    T0 = time.time()
    tl = {}

    def mark(nm):
        tl[nm] = round(time.time() - T0, 1)
        _log(f"KF_T {nm} {tl[nm]} s")
        json.dump(tl, open(os.path.join(OUT, "timeline.json"), "w"))

    Z = dict(np.load(ROUTES))
    l1 = L1Report(md)
    rec = OpRecorder()
    rec.install()
    cap = RP.Cap(rec)
    gen, runner, X, base = RP._setup(md, None)
    mark("built")
    l1.snap("after_build")
    spec = gen.spec
    runners = dict(spec.runners) if hasattr(spec, "runners") else {runner.k: runner}
    master = spec.seedr if hasattr(spec, "seedr") else runner
    routes = {}
    for k, r_ in runners.items():
        key = f"off_k{k}_s{SEED}"
        assert Z[key].shape[1] == r_.U * r_.n * md.shape[0], (k, Z[key].shape, r_.U, r_.n)
        routes[k] = _Routes(md, r_.dec, Z[key])
    r = runner
    dec = r.dec
    got = _marks(rec, dec)
    _log(f"KF marks wrapped: {got}")
    from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

    if moe_rc.rc_R():
        moe_rc.set_tables(
            md, on=True
        )  # (as the stack harness: the replica choice runs only in traces captured with it active)
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    if getattr(master, "siblings", None):
        master._capture_all(lambda nn: Xw[:, :nn], base)
    else:
        r.capture(Xw[:, : r.n], base)
    mark("captured")
    l1.snap("after_capture")
    Xr = Xw[:, : r.n]
    r._ensure(base)
    r._use(base)
    snaps = r.snaps
    assert (
        r.sampled and r.split_tail
    ), "the served sampled round needs DSV41_INTRACE_SAMPLE=1 and DSV41_SPLIT_TAIL=1 (catalog)"
    tids = dict(M=r.tid, A=r.tid_a, S2=r.tid_s2, B1=r.tid_b1, B2=r.tid_b2)
    want = {}  # tid -> programs recorded at its capture
    for row in rec.rows:
        if "tid" in row:
            want[row["tid"]] = want.get(row["tid"], 0) + (row["id1"] - row["id0"])
    meta = dict(
        layers=RP.LAYERS,
        B=RP.B,
        k=RP.K,
        n=r.n,
        U=r.U,
        T=r.U * r.n,
        base=base.tolist(),
        bucket=str(r.cur_bucket),
        tids={k_: _ids(v) for k_, v in tids.items()},
        sampler_tids={str(f): int(t) for f, t in r.tid_s.tids.items()} if r.tid_s is not None else {},
        s2_on=bool(r.s2_on),
        parts=bool(r._parts),
        cut_ids=list(getattr(r, "cut_ids", [])),
        engram_layers=sorted(int(x) for x in getattr(dec, "engram", {})),
        layer_types=_layer_types(dec),
        programs_per_trace={str(t): n for t, n in want.items()},
        routes=ROUTES,
        route_key=f"off_k{RP.K}_s{SEED}",
        sample=SCFG,
        prof=PROF,
        reps=REPS,
        marks_wrapped=got,
        env={
            k_: v
            for k_, v in os.environ.items()
            if k_.startswith(
                ("DSV41_", "DS41_", "MOE_", "TT_METAL_PROFILER", "TT_METAL_DEVICE_PROFILER", "MZ_", "FD_", "KF_")
            )
        },
    )
    json.dump(
        dict(rows=rec.rows, marks=rec.marks, traces=cap.traces, meta=meta), open(os.path.join(OUT, "oprows.json"), "w")
    )
    _log(
        f"KF captured: {len(rec.rows)} recorded calls; k={RP.K} traces {meta['tids']} programs {[(t, want.get(t)) for v in meta['tids'].values() for t in v]}"
    )

    def fresh():
        dec.restore_states(snaps)
        dec.set_force(r.n - 1)
        r._feed(Xr, base)

    tobj = {}  # int trace id -> the runner's trace id object (execute_trace takes the object, the digest the int)
    for v in tids.values():
        for o in v if isinstance(v, list) else ([] if v is None else [v]):
            tobj[int(o)] = o

    def xt(tid):
        for t in _ids(tid):
            ttnn.execute_trace(md, tobj.get(t, t), cq_id=0, blocking=False)

    def params():
        """the per-round inputs of a sampled round (S2 parameters + uniforms, or the sampler's) without replaying anything"""
        r.sample_cfg = dict(SCFG, gens=torch.Generator().manual_seed(7))
        try:
            if r.s2_on:
                r._spec2_params(None)
            else:
                r._set_sample_params()
        finally:
            r.sample_cfg = None

    def served():
        r.sample_cfg = dict(SCFG, gens=torch.Generator().manual_seed(7))
        try:
            a, m, d = r._round(Xr, base, None, lazy_tail=False)
        finally:
            r.sample_cfg = None
        return [int(x) for x in torch.as_tensor(m).reshape(-1).tolist()]

    # one served round first: it sets the Stage B store flags (qok) of the sampled users, as in steady serving
    fresh()
    acc_warm = served()
    ttnn.synchronize_device(md)
    _log(f"KF warm served round: accept counts {acc_warm}")
    # ---- walls (profiler-instrumented kernels, profiler not read)
    walls = {}
    if WALLS:
        fresh()
        params()
        for nm in WALL_LIST:
            if nm in ("M", "A", "S2", "B1", "B2") and tids.get(nm) is not None:
                walls[nm] = RP._wall(md, lambda tid=tids[nm]: xt(tid))
            elif nm == "SRV":

                def srv_traces():
                    xt(r.tid_a)
                    if r.s2_on:
                        xt(r.tid_s2)
                    else:
                        r.tid_s.replay()
                    xt(r.tid_b1)
                    xt(r.tid_b2)

                walls[nm] = RP._wall(md, srv_traces)
            elif nm == "H":

                def h():
                    r.sample_cfg = dict(SCFG, gens=torch.Generator().manual_seed(7))
                    try:
                        r._round(Xr, base, None, lazy_tail=False)
                    finally:
                        r.sample_cfg = None

                walls[nm] = RP._wall(md, h, reps=5)
        dec.restore_states(snaps)
        _log("KF_WALL_MS " + json.dumps({k_: round(v, 4) for k_, v in walls.items()}))
    mark("walls")
    json.dump(
        dict(
            meta={k_: meta[k_] for k_ in ("B", "k", "n", "U", "T", "bucket", "tids")}, walls=walls, accept_warm=acc_warm
        ),
        open(os.path.join(OUT, "walls.json"), "w"),
    )
    # ---- profiled steps
    segs, prof_map = {}, {}
    if os.environ.get("TT_METAL_DEVICE_PROFILER") == "1":
        nchips = md.shape[0] * md.shape[1]
        ttnn.synchronize_device(md)
        f0 = (_size(RAW), _size(DIG))
        ttnn.ReadDeviceProfiler(md)  # flush: what the build / compile / capture / walls left in the buffers
        segs["_flush"] = dict(raw=[f0[0], _size(RAW)], cpp=[f0[1], _size(DIG)])
        mark("flushed")
        hdr_raw, hdr_cpp = _header(RAW, 2), _header(DIG, 1)
        open(os.path.join(OUT, "prof", "raw_header.csv"), "w").write(hdr_raw)

        def step(name, run, step_tids):
            ttnn.synchronize_device(md)
            o = (_size(RAW), _size(DIG))
            out = run()
            ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            e = (_size(RAW), _size(DIG))
            if not os.path.exists(DIG):
                # this tt-metal writes the digest only at device close: the step is cut from the final digest offline
                # (kf_attn/tools/rebuild_srv.py, last replay session per trace)
                segs[name] = dict(raw=[o[0], e[0]], cpp=None, tids=step_tids, check={}, complete=True, out=out)
                prof_map[name] = step_tids
                json.dump(segs, open(os.path.join(OUT, "segments.json"), "w"), indent=1)
                return True
            with open(DIG, "rb") as f:
                f.seek(o[1])
                body = f.read(e[1] - o[1]).decode()
            open(os.path.join(OUT, "prof", f"{name}_cpp.csv"), "w").write(hdr_cpp + body)
            chk = _check(hdr_cpp + body, {t: want.get(t, 0) for t in step_tids}, nchips)
            # a full profiler buffer drops whole runs of programs; a few programs without a kernel zone (e.g. on no worker core of a chip) do not
            ok = all(v[1] > 0 and v[0] >= 0.95 * v[1] for v in chk.values())
            segs[name] = dict(
                raw=[o[0], e[0]],
                cpp=[o[1], e[1]],
                tids=step_tids,
                check={str(t): v for t, v in chk.items()},
                complete=ok,
                out=out,
            )
            prof_map[name] = step_tids
            json.dump(segs, open(os.path.join(OUT, "segments.json"), "w"), indent=1)
            json.dump(prof_map, open(os.path.join(OUT, "prof_map.json"), "w"), indent=1)
            _log(
                f"KF profiled {name}: raw {(e[0] - o[0]) / 1e9:.2f} GB, digest {(e[1] - o[1]) / 1e6:.1f} MB, complete {ok} {json.dumps({t: v[:2] for t, v in chk.items()})}"
            )
            mark(name)
            return ok

        srv_tids = _ids(r.tid_a) + _ids(r.tid_s2 if r.s2_on else None) + _ids(r.tid_b1) + _ids(r.tid_b2)
        for rep in range(REPS):
            if "SRV" in PROF:

                def srv():
                    fresh()
                    return served()

                ok = step(f"SRV_r{rep}", srv, srv_tids)
                if (not ok and SPLIT_FALLBACK) or "SPLIT" in PROF:
                    fresh()
                    params()
                    for nm in ("A", "S2", "B1", "B2"):
                        for i, t in enumerate(_ids(tids[nm])):
                            step(f"SPLIT_r{rep}_{nm}{i}", lambda t=t: xt(t), [t])
            if "M" in PROF:

                def mono():
                    fresh()
                    xt(r.tid)

                step(f"M_r{rep}", mono, _ids(r.tid))
            if "S" in PROF and r.tid_s is not None:
                fast = getattr(getattr(r, "samp", None), "fast", False)

                def samp():
                    params()
                    r.tid_s.replay()

                step(f"S_r{rep}", samp, [int(r.tid_s.tids[fast])])
        dec.restore_states(snaps)
    l1.snap("after_profile")
    mark("done")
    _log("FD_DONE KF_DONE")
