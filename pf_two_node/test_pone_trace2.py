"""pone perf-trace G1 harness: P layers captured ONCE at one start and replayed at OTHER starts (the position-independence
gate). Per layer subset n (TR_SUBSETS, e.g. 1,2,3,21: layers 0..n-1; a bisect: the first failing n names the layer):
  1. one state for every start (sized for the largest); every chunk at a gate start s follows its PREDECESSOR [s - chunk, s)
     (eager, a request start there: the window truncated at s - chunk), as serving runs a continued chunk: its carry
     from the ring the predecessor wrote; every start's eager output (WARM + 1 runs, the last kept on the host);
  2. capture at starts[0] (after SETTLE runs): the layer stack reading FIXED inputs (the embedding of the chunk, the
     Engram rows: persistent tensors), every per-chunk value from device data (PONE_P_TRACE=1: ChunkScalars, written by
     begin_chunk; the converted call sites);
  3. per other start (and starts[0] again): one eager chunk at it (the carry state a chunk leaves is then that start's
     own, as for its reference), then begin_chunk (host: Engram rows, chunk scalars), the chunk's embedding (and, without
     the load-time Engram inputs, its rows) copied into the fixed inputs, execute_trace x RUNS -> the last output == that
     start's eager output (torch.equal)?
Measures [M]: eager vs traced synced ms (median), per-start bit-equality, trace MiB/bank. 'PONE_TRACE2 {json}' lines.
Env: TR_NLAYERS, TR_SUBSETS, TR_STARTS (>= 3, one class: e.g. chunk-aligned continued), TR_WARM, TR_RUNS, PT_ART, BRINGUP_CHUNK."""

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
SUBSETS = [int(v) for v in os.environ.get("TR_SUBSETS", str(NL)).split(",") if v]
WARM = int(os.environ.get("TR_WARM", "3"))
RUNS = int(os.environ.get("TR_RUNS", "5"))
SETTLE = 2
REGION = int(os.environ.get("TR_REGION", str(400 * 1024 * 1024)))
# TR_CARRY: where a gate chunk's window carry comes from. "ring" (default): steady_state(None) before every chunk, so the
# carry is read from the ring at (start - 128) mod 192 (attention._ring_carry: direct slice offsets, a start-mod-192 graph
# bucket). "kept": the gate chunk keeps the predecessor's tail (rtail_end == start, as consecutive chunks of one request
# run in serving): no ring read in the captured chunk.
CARRY = os.environ.get("TR_CARRY", "ring")
OUT = os.environ.get("PT_OUT", "/tmp")
MESH = (4, 8)


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    p["trace_region_size"] = REGION
    return p


def _mib(md, bt):
    return round(ttnn.get_memory_view(md, bt).total_bytes_allocated_per_bank / 2**20, 2)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-trace2")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_trace2(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.deepseek_v41_flash_d_p.tt import model as _M
    from models.demos.deepseek_v41_flash_d_p.tt.common import DRAM
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    md = mesh_device
    chunk = int(S.get("target.chunk"))
    starts = [int(v) for v in os.environ.get("TR_STARTS", f"{chunk},{2 * chunk},{131072 // chunk * chunk}").split(",")]
    assert len(starts) >= 2, starts
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("PT_ART"):
        paths["art"] = os.environ["PT_ART"]
    S.data["target"]["seq"] = max(int(S.data["target"]["seq"]), max(starts) + 2 * chunk)
    layers = list(range(NL))
    t0 = time.time()
    model = S.hooks().device_model(md, S, layers, lm_head=False)
    hdr = dict(
        chunk=chunk,
        layers=f"0..{NL - 1}",
        skip=settings.get("DECODER_SKIP"),
        pone_p_trace=os.environ.get("PONE_P_TRACE", "0"),
        load_s=round(time.time() - t0, 1),
        starts=starts,
    )
    print(f"PONE_TRACE2 load {json.dumps(hdr)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    jl = open(os.path.join(OUT, "pone_trace2.jsonl"), "a")
    from models.demos.deepseek_v41_flash_d_p.tt import weighted_combine as WC

    def n_seen():
        return sum(len(wc.seen) for _, wc in WC._STATES.values())

    def host(t):
        x = getattr(t, "streams", t)
        return torch.cat([ttnn.to_torch(d).float().reshape(-1) for d in ttnn.get_device_tensors(x)])

    g = torch.Generator().manual_seed(91)
    toks = {s: torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64) for s in starts}
    toks_prev = {s: torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64) for s in starts}
    state = model.new_state(max(starts) + chunk)
    fixed = {}  # layer -> the captured Engram row tensor (persistent)
    live = {}  # this chunk's Engram rows (from begin_chunk)

    native = bool(getattr(model, "_engram_share", None))  # PONE_P_TRACE=1 + HOST_HIDE: load-time Engram inputs
    trace_safe = settings.get("TRACE_SAFE") == "on" and hasattr(model, "end_chunk")
    hdr["trace_safe"] = trace_safe
    hdr["carry"] = CARRY

    def prepare(s, prev=False):
        """host half of a chunk at s: begin_chunk (Engram rows + chunk scalars); without the load-time Engram inputs
        the rows are taken out of the model (and cloned from FIXED copies inside the capture). ``prev``: s is the
        predecessor chunk of a gate start (its own tokens; a request start there: the window truncated at s)"""
        if prev or CARRY != "kept":
            model.steady_state(None)  # (the normal path: the carry from the ring the predecessor chunk wrote)
        if prev:
            model.begin_chunk(toks_prev[s + chunk], s, last=False, replay=True)
        else:
            begin_chunk(model, toks[s], s, last=False)
        if hasattr(model, "wait_engram"):
            model.wait_engram()
        if native:  # (the model's own take_engram_rows reads its load-time share buffers)
            return
        for t in live.values():  # (the previous chunk's rows: consumed by now)
            if t.is_allocated():
                ttnn.deallocate(t)
        live.clear()
        live.update(dict(getattr(model, "_engram_dev", {}) or {}))
        if live:
            model._engram_dev.clear()

    def take(layer):  # model.take_engram_rows inside the layers: a clone of the fixed (or live) rows, gathered over TP
        src = fixed.get(layer, live.get(layer))
        t = ttnn.clone(src, memory_config=DRAM)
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

    if not native:
        model.take_engram_rows = take
    hdr["engram_inputs"] = "load-time share buffers" if native else "fixed clones (test)"

    for nsub in SUBSETS:
        sub = layers[:nsub]
        rec = dict(hdr, captured_layers=f"0..{nsub - 1}")

        def fwd(s, h0):
            if getattr(state, "memo", None) is not None:
                state.memo.clear()
            h = h0
            for i in sub:
                h2 = model.layer(i, h, s, state)
                if not isinstance(getattr(h2, "streams", h2), ttnn.Tensor):  # decode skip: layer 20 = KV head only
                    model.free(h2) if hasattr(h2, "tensors") else None
                    continue
                if h is not h0:
                    model.free(h)
                h = h2
            if trace_safe:  # (store's TRACE_SAFE D1-D5, as the runtime ends every chunk: the kept window tail into its
                model.end_chunk(state)  # persistent buffer, memos freed; inside the capture when the chunk is captured)
            return h

        def run_prev(s):
            """the predecessor chunk [s - chunk, s), eager: a continued chunk at s then reads its carry from the ring
            [s - 128, s) this chunk wrote (the serving order), and the history it wrote"""
            saved = dict(fixed)
            fixed.clear()
            prepare(s - chunk, prev=True)
            hp = model.embed(toks_prev[s])
            model.free(fwd(s - chunk, hp))
            model.free(hp)
            fixed.update(saved)

        try:
            # 1. eager reference per start
            ref, eager_ms = {}, {}
            prev_eager = None
            for s in starts:
                ws = []
                for k in range(WARM + 1):
                    fixed.clear()
                    run_prev(s)
                    prepare(s)
                    h0 = model.embed(toks[s])
                    tw = time.time()
                    out = fwd(s, h0)
                    ttnn.synchronize_device(md)
                    ws.append((time.time() - tw) * 1e3)
                    if k == WARM:
                        ref[s] = host(out)
                        if prev_eager is not None:  # (eager determinism: the last two eager runs at s, each after
                            rep = bool(torch.equal(prev_eager, ref[s]))  # its own predecessor chunk)
                            rec.setdefault("eager_repeat_equal", {})[s] = rep
                            if not rep:
                                rec.setdefault("eager_repeat_maxabs", {})[s] = float((prev_eager - ref[s]).abs().max())
                    elif k == WARM - 1:
                        prev_eager = host(out)
                    model.free(out)
                    model.free(h0)
                prev_eager = None
                eager_ms[s] = round(statistics.median(ws[1:]), 2)
                if os.environ.get("TR_CARRY_AB") == "1":  # (one more eager run with PONE_P_IND_CARRY flipped: the
                    flip = "0" if os.environ.get("PONE_P_IND_CARRY", "0") == "1" else "1"  # carry read == the slices)
                    keep_env = os.environ.get("PONE_P_IND_CARRY", "0")
                    os.environ["PONE_P_IND_CARRY"] = flip
                    try:
                        fixed.clear()
                        run_prev(s)
                        prepare(s)
                        h0 = model.embed(toks[s])
                        out = fwd(s, h0)
                        ttnn.synchronize_device(md)
                        alt = host(out)
                        model.free(out)
                        model.free(h0)
                    finally:
                        os.environ["PONE_P_IND_CARRY"] = keep_env
                    ab = bool(torch.equal(alt, ref[s]))
                    rec.setdefault("carry_ab_equal", {})[s] = ab
                    if not ab:
                        rec.setdefault("carry_ab_maxabs", {})[s] = float((alt - ref[s]).abs().max())
            # 2. capture at starts[0]: fixed embedding + Engram rows (persistent copies of this chunk's)
            s0 = starts[0]
            run_prev(s0)
            prepare(s0)
            h0f = model.embed(toks[s0])
            fixed.clear()
            if not native:
                fixed.update({i: ttnn.clone(t, memory_config=DRAM) for i, t in live.items()})
            settle, quiet = 0, 0
            while quiet < SETTLE and settle < 40:
                before = n_seen()
                if settle:
                    run_prev(s0)
                    prepare(s0)
                model.free(fwd(s0, h0f))
                settle += 1
                quiet = quiet + 1 if n_seen() == before else 0
            run_prev(s0)
            ttnn.synchronize_device(md)
            t_0 = _mib(md, ttnn.BufferType.TRACE)
            prepare(s0)
            tid = ttnn.begin_trace_capture(md, cq_id=0)
            try:
                tout = fwd(s0, h0f)
            finally:
                ttnn.end_trace_capture(md, tid, cq_id=0)
            ttnn.synchronize_device(md)
            rec["trace_mib_per_bank"] = round(_mib(md, ttnn.BufferType.TRACE) - t_0, 2)
            # 3. replay at every start
            eq, traced_ms = {}, {}
            for s in starts[1:] + [s0]:
                ws = []
                for k in range(RUNS):  # (each replay after its own predecessor chunk: the ring holds s's carry)
                    run_prev(s)
                    prepare(s)
                    h0 = model.embed(toks[s])
                    ttnn.copy(
                        h0.streams if hasattr(h0, "streams") else h0, h0f.streams if hasattr(h0f, "streams") else h0f
                    )
                    model.free(h0)
                    if not native:
                        for i, t in live.items():
                            ttnn.copy(t, fixed[i])
                    ttnn.synchronize_device(md)
                    tw = time.time()
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    ws.append((time.time() - tw) * 1e3)
                got = host(tout)
                eq[s] = bool(torch.equal(got, ref[s]))
                if not eq[s]:
                    rec.setdefault("maxabs", {})[s] = float((got - ref[s]).abs().max())
                traced_ms[s] = round(statistics.median(ws), 2)
            ttnn.release_trace(md, tid)
            model.free(tout)
            model.free(h0f)
            rec.update(
                captured_at=s0,
                settle_runs=settle,
                eager_ms=eager_ms,
                traced_ms=traced_ms,
                replay_bit_equal=eq,
                all_equal=all(eq.values()),
            )
        except Exception as e:  # noqa: BLE001 - a capture / replay blocker is a finding
            rec["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        print(f"PONE_TRACE2 {json.dumps(rec)}", flush=True)
        jl.write(json.dumps(rec) + "\n")
        jl.flush()
    state.free()
    jl.close()
