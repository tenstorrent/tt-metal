"""pone perf-trace (audit-p) prototype 1: a P chunk's first layers captured as ONE device trace and replayed at the SAME start
(P.21's ceiling method, tt/perf_trace.py, on the 4x8 1D_RING mesh with random ids and a fresh state; no golden needed).
Per start: begin_chunk once (host: engram rows, ids) outside the trace; the engram rows kept and cloned inside the layers (as P.21);
layer 0's embedding made once (a fixed input); WARM untraced runs; SETTLE runs until WeightedCombine sees no new address-keyed
descriptor; capture; RUNS replays. Measures [M]: untraced vs traced wall (synced, median), replay == untraced (torch.equal of the
last layer's streams), trace region MiB/bank (ttnn BufferType.TRACE) and the DRAM held after the capture.
TR_SAVE / TR_CMP (dirs): save the eager output per (chunk, start, layers) / compare against a saved one (bit-equal, max abs).
TR_LAYERS: an explicit layer list (one layer per kind, e.g. 0,1,2,3,14,20) instead of 0..TR_NLAYERS-1.
Env: TR_NLAYERS (3: layers 0..2 = window-only 0, engram 1, the first KV / index source 2), TR_STARTS (chunk,131072-ish), TR_WARM (6),
TR_RUNS (8), TR_REGION (bytes, 400 MiB a device), PT_ART, BRINGUP_CHUNK. -> 'PONE_TRACE {json}' lines + PT_OUT/pone_trace.jsonl."""

from __future__ import annotations

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import spec

S = spec()
NL = int(os.environ.get("TR_NLAYERS", "3"))
SUBSETS = [
    int(v) for v in os.environ.get("TR_SUBSETS", str(NL)).split(",") if v
]  # layer counts captured (<= NL), same load
WARM = int(os.environ.get("TR_WARM", "6"))
RUNS = int(os.environ.get("TR_RUNS", "8"))
SETTLE = 2
PROF = os.environ.get("TR_PROF", "0") == "1"  # (tracy: drain the device profiler after every synced run / replay; op-id marks)
REGION = int(os.environ.get("TR_REGION", str(400 * 1024 * 1024)))
OUT = os.environ.get("PT_OUT", "/tmp")
MESH = (4, 8)


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    p["trace_region_size"] = REGION
    return p


def _mib(md, bt):
    v = ttnn.get_memory_view(md, bt)
    return round(v.total_bytes_allocated_per_bank / 2**20, 2)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-trace")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_trace1(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.deepseek_v41_flash_d_p.tt.common import DRAM
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    md = mesh_device
    chunk = int(S.get("target.chunk"))
    starts = [int(v) for v in os.environ.get("TR_STARTS", f"{chunk},{131072 // chunk * chunk}").split(",") if v]
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("PT_ART"):
        paths["art"] = os.environ["PT_ART"]
    S.data["target"]["seq"] = max(int(S.data["target"]["seq"]), max(starts) + 2 * chunk)
    layers = [int(v) for v in os.environ["TR_LAYERS"].split(",")] if os.environ.get("TR_LAYERS") else list(range(NL))
    t0 = time.time()
    model = S.hooks().device_model(md, S, layers, lm_head=False)
    hdr = dict(
        chunk=chunk,
        layers=",".join(str(i) for i in layers),
        skip=settings.get("DECODER_SKIP"),
        load_s=round(time.time() - t0, 1),
        dram_after_load=_mib(md, ttnn.BufferType.DRAM),
        region_mib_per_dev=REGION / 2**20,
    )
    print(f"PONE_TRACE load {json.dumps(hdr)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    jl = open(os.path.join(OUT, "pone_trace.jsonl"), "a")
    from models.demos.deepseek_v41_flash_d_p.tt import weighted_combine as WC

    def n_seen():
        return sum(len(wc.seen) for _, wc in WC._STATES.values())

    g = torch.Generator().manual_seed(77)
    for start, nsub in [(a, b) for a in starts for b in SUBSETS]:
        rec = dict(hdr, start=start, captured_layers=",".join(str(i) for i in layers[:nsub]))
        sub = layers[:nsub]
        try:
            state = model.new_state(start + chunk)
            tokens = torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64)
            model.steady_state(start)
            tb = time.time()
            begin_chunk(model, tokens, start, last=False)
            if hasattr(model, "wait_engram"):
                model.wait_engram()
            ttnn.synchronize_device(md)
            rec["begin_chunk_ms"] = round((time.time() - tb) * 1e3, 1)
            rows = dict(getattr(model, "_engram_dev", {}) or {})
            if rows:
                model._engram_dev.clear()
                from models.demos.deepseek_v41_flash_d_p.tt import model as _M

                def take(
                    layer, _r=rows
                ):  # model.take_engram_rows without the host wait: the kept share, gathered over TP
                    t = ttnn.clone(_r[layer], memory_config=DRAM)  # into the layer's load-time buffer (HOST_HIDE, P.78)
                    full = model._engram_full.get(layer)
                    if full is None or t.shape[-2] == full.shape[-2]:
                        return t
                    if _M.ccl.fabric() and _M.ccl._fits(t, 2):
                        _M.ccl.all_gather(t, 2, _M.TP_AXIS, out=full)
                        ttnn.deallocate(t)
                        return full
                    out = _M.ccl.all_gather(t, 2, _M.TP_AXIS)
                    ttnn.deallocate(t)
                    return out

                model.take_engram_rows = take
            h0 = model.embed(tokens)

            marks = []

            def fwd(mark=False):
                from ttnn import _ttnn

                if getattr(state, "memo", None) is not None:
                    state.memo.clear()
                model.steady_state(
                    start
                )  # (host only: every run takes the kept-tail carry path, as test_pone_time's runs)
                h = h0
                for i in sub:
                    if mark:  # (tracy: capture-time device-op ids at each layer start; replays keep them)
                        marks.append((f"L{i}", int(_ttnn.get_device_operation_id())))
                    h2 = model.layer(i, h, start, state)
                    if not isinstance(getattr(h2, "streams", h2), ttnn.Tensor):  # decode skip: layer 20 = KV head only
                        model.free(h2) if hasattr(h2, "tensors") else None
                        continue  # (a Skipped marker: keep the last real output)
                    if h is not h0:
                        model.free(h)
                    h = h2
                return h

            def host(t):
                x = getattr(t, "streams", t)
                return torch.cat([ttnn.to_torch(d).float().reshape(-1) for d in ttnn.get_device_tensors(x)])

            walls = []
            out = None
            for k in range(WARM + RUNS):
                tw = time.time()
                out = fwd()
                ttnn.synchronize_device(md)
                if k >= WARM:
                    walls.append((time.time() - tw) * 1e3)
                if PROF:
                    ttnn.ReadDeviceProfiler(md)
                if k < WARM + RUNS - 1:
                    model.free(out)
            ref = host(out)
            model.free(out)
            if os.environ.get("TR_SAVE"):  # (the reference of another run's TR_CMP: a flag-off vs flag-on check)
                torch.save(ref, os.path.join(os.environ["TR_SAVE"], f"ref_{chunk}_{start}_{nsub}.pt"))
            if os.environ.get("TR_CMP"):
                other = torch.load(os.path.join(os.environ["TR_CMP"], f"ref_{chunk}_{start}_{nsub}.pt"))
                rec["eager_bit_equal_vs_cmp"] = bool(torch.equal(other, ref))
                rec["eager_maxabs_vs_cmp"] = float((other - ref).abs().max())
            settle, quiet = 0, 0
            while quiet < SETTLE and settle < 40:
                before = n_seen()
                model.free(fwd())
                settle += 1
                if PROF:
                    ttnn.synchronize_device(md)
                    ttnn.ReadDeviceProfiler(md)
                quiet = quiet + 1 if n_seen() == before else 0
            ttnn.synchronize_device(md)
            d0, t0_ = _mib(md, ttnn.BufferType.DRAM), _mib(md, ttnn.BufferType.TRACE)
            if getattr(state, "memo", None) is not None:
                state.memo.clear()
            if PROF:
                ttnn.ReadDeviceProfiler(md)
            tid = ttnn.begin_trace_capture(md, cq_id=0)
            try:
                tout = fwd(mark=PROF)
            finally:
                ttnn.end_trace_capture(md, tid, cq_id=0)
            if PROF:
                from ttnn import _ttnn

                marks.append(("END", int(_ttnn.get_device_operation_id())))
                json.dump(marks, open(os.path.join(OUT, f"opmarks_{chunk}_{start}_{nsub}.json"), "w"))
            ttnn.synchronize_device(md)
            d1, t1_ = _mib(md, ttnn.BufferType.DRAM), _mib(md, ttnn.BufferType.TRACE)
            tw_ = []
            for k in range(2 + RUNS):
                tw = time.time()
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                if k >= 2:
                    tw_.append((time.time() - tw) * 1e3)
                if PROF:
                    ttnn.ReadDeviceProfiler(md)
            got = host(tout)
            ttnn.release_trace(md, tid)
            rec.update(
                settle_runs=settle,
                untraced_ms=round(statistics.median(walls), 2),
                untraced_walls=[round(x, 2) for x in walls],
                traced_ms=round(statistics.median(tw_), 2),
                traced_walls=[round(x, 2) for x in tw_],
                replay_bit_equal=bool(torch.equal(got, ref)),
                trace_mib_per_bank=round(t1_ - t0_, 2),
                dram_held_by_capture_mib_per_bank=round(d1 - d0, 2),
            )
            model.free(tout)
            state.free()
        except Exception as e:  # noqa: BLE001 - a capture blocker is a finding
            rec["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        print(f"PONE_TRACE {json.dumps(rec)}", flush=True)
        jl.write(json.dumps(rec) + "\n")
        jl.flush()
    jl.close()
