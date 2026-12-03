"""pone perf-trace G1 of the RUNTIME's traced chunk path (tt/runners/adapter.py: enable_ptraces / ptrace_capture /
_ptrace_chunk; relpf/pone/audit_trace.md §9.5): P built as in-process P (pf_two_node/p7_inproc.PInProc: the adapter runtime
+ engine caches + compile), one request of RT_CHUNKS whole chunks driven through runtime.prefill_chunk (ids from the
request: PONE_IDS_CALLER), every layer's window ring read back after each chunk.
  E1, E2: two eager requests (E2 the reference; E1 == E2 is the determinism check);
  T1:     enable_ptraces + ptrace_capture: each chunk kind (cold, continued) captured at its first chunk, then replayed;
  T2:     ptraces frozen: every chunk a replay.
Per chunk: rings of T1 / T2 == E2 (torch.equal), synced wall ms (E2 vs T2). The runtime's eager reasons (ptrace_why) and the
trace set's stats. 'PONE_RTRACE {json}'. Env: RT_CHUNKS (4), RT_SLOTS (1), P7_P_LAYERS (21 under DECODER_SKIP=decode)."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import spec

S = spec()
MESH = (4, 8)
NCH = int(os.environ.get("RT_CHUNKS", "4"))
REGION = int(os.environ.get("TR_REGION", str(400 * 1024 * 1024)))
OUT = os.environ.get("PT_OUT", "/tmp")


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    p["trace_region_size"] = REGION
    return p


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-rtrace")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_runtime_trace(mesh_device, device_params, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    from pf_two_node.p7_inproc import PInProc

    md = mesh_device
    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    cap = NCH * chunk
    max_seq = (
        int(os.environ.get("P_MAXSEQ", "0")) or -(-max(cap + chunk, 131072) // (4 * chunk)) * 4 * chunk
    )  # (a whole number of chunks)
    assert max_seq % chunk == 0, (max_seq, chunk)
    if os.environ.get("PT_ART"):  # (the runtime loads its own spec (adapter.bringup_spec): the same art override there)
        from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

        S.data.setdefault("paths", {})["art"] = os.environ["PT_ART"]
        orig = AD.bringup_spec

        def _spec_art():
            s = orig()
            s.data.setdefault("paths", {})["art"] = os.environ["PT_ART"]
            return s

        monkeypatch.setattr(AD, "bringup_spec", _spec_art)
    monkeypatch.setitem(S.data["target"], "seq", max_seq)
    t0 = time.time()
    P = PInProc(md, nslot=int(os.environ.get("RT_SLOTS", "1")), max_seq=max_seq)
    rt, kv = P.runtime, P.kv
    hdr = dict(
        chunk=chunk,
        chunks=NCH,
        build_s=round(time.time() - t0, 1),
        skip=P.model.skip_mode,
        ids_caller=P.ids_ctx is not None,
        layers=P.n_layers,
    )
    print(f"PONE_RTRACE build {json.dumps(hdr)}", flush=True)
    assert P.ids_ctx is not None, "the traced path takes the chunk's ids from the request (PONE_IDS_CALLER=1)"
    g = torch.Generator().manual_seed(23)
    ids = torch.randint(100, 120000, (cap + 1,), generator=g, dtype=torch.int64).numpy()

    def rings():
        st = rt.state(kv, 0)
        out = {}
        for i, c in st.window.items():
            r = getattr(c, "ring", None)
            if r is not None and getattr(r, "t", None) is not None:
                out[i] = ttnn.to_torch(ttnn.get_device_tensors(r.t)[0]).clone()
        return out

    def request(name):
        snaps, walls = [], []
        for k in range(NCH):
            lo, hi = k * chunk, (k + 1) * chunk
            inp = C.payload_tensor(md, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=P.sp))
            ttnn.synchronize_device(md)
            tw = time.time()
            rt.prefill_chunk(
                inp,
                kv,
                slot_id=0,
                actual_start=lo,
                actual_end=hi,
                request_id=0,
                last=False,
                global_write_start=lo,
                req_ids=ids,
            )
            ttnn.synchronize_device(md)
            walls.append(round((time.time() - tw) * 1e3, 2))
            ttnn.deallocate(inp)
            snaps.append(rings())
        print(f"PONE_RTRACE pass {name} walls {walls}", flush=True)
        return snaps, walls

    def pipelined(name):
        """the request as serving runs it: no sync and no read-back between chunks (the host half of chunk k + 1 may
        run during chunk k's device work); one sync at the end -> ms a chunk, and the last chunk's rings"""
        inps, host_s = [], 0.0
        ttnn.synchronize_device(md)
        tw = time.time()
        for k in range(NCH):
            lo, hi = k * chunk, (k + 1) * chunk
            inp = C.payload_tensor(md, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=P.sp))
            th = time.time()
            rt.prefill_chunk(
                inp,
                kv,
                slot_id=0,
                actual_start=lo,
                actual_end=hi,
                request_id=0,
                last=False,
                global_write_start=lo,
                req_ids=ids,
            )
            host_s += time.time() - th  # (the host's time inside prefill_chunk: what an interleaved server pays)
            inps.append(inp)
        ttnn.synchronize_device(md)
        ms = round((time.time() - tw) * 1e3 / NCH, 2)
        for t in inps:
            ttnn.deallocate(t)
        hms = round(host_s * 1e3 / NCH, 2)
        print(f"PONE_RTRACE pass {name} pipelined {ms} ms a chunk, host {hms} ms a chunk in prefill_chunk", flush=True)
        return rings(), ms, hms

    def same(a, b):
        return [all(torch.equal(x[i], y[i]) for i in x) and set(x) == set(y) for x, y in zip(a, b)]

    rec = dict(hdr)
    try:
        e1, _ = request("E1")
        e2, w_e = request("E2")
        from pf_two_node import host_digest as HD

        def host_state():  # (P's host bookkeeping after a request: the replay path must leave the same as eager)
            d = HD.digest(rt.state(kv, 0), "st")
            d.update(HD.digest(P.model.blocks, "blocks"))
            return d

        h_e2 = host_state()
        rec["eager_deterministic"] = same(e1, e2)
        rec["eager_ms"] = w_e
        e3, rec["eager_pipelined_ms"], rec["eager_host_ms"] = pipelined("E3")
        rec["e3_last_equal"] = same([e3], [e2[-1]])[0]
        rt.enable_ptraces(graph_check=os.environ.get("RT_GRAPH", "0") == "1")
        rt.ptrace_capture = True
        t1, w_t1 = request("T1")
        rt.ptrace_capture = False
        rt.ptraces.freeze()
        rec["t1_ms"] = w_t1
        rec["t1_equal"] = same(t1, e2)
        t2, w_t2 = request("T2")
        h_t2 = host_state()
        rec["host_state_vs_eager"] = HD.diff(h_e2, h_t2)
        full = HD.diff(h_e2, h_t2, limit=100000)["first"]
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "host_state_diff.json"), "w") as f:
            json.dump(full, f, indent=0)
        import re as _re

        pat = {}
        for k in full:  # (the diff's patterns: layer / index numbers folded)
            pk = _re.sub(r"\[\d+\]", "[*]", k)
            pat[pk] = pat.get(pk, 0) + 1
        rec["host_state_diff_patterns"] = pat
        rec["traced_ms"] = w_t2
        rec["t2_equal"] = same(t2, e2)
        t3, rec["traced_pipelined_ms"], rec["traced_host_ms"] = pipelined("T3")
        rec["t3_last_equal"] = same([t3], [e2[-1]])[0]
        rec["keys"] = [str(k) for k in rt.ptraces.traces]
        rec["graph_check"] = bool(getattr(rt.ptraces, "graph_check", False))
        if rec["graph_check"]:
            rec["kept_beyond_outputs"] = {str(k): len(r.kept) for k, r in rt.ptraces.traces.items()}
        rec["stats"] = dict(rt.ptraces.stats)
        rec["why_eager"] = dict(rt.ptrace_why)
        rec["trace_mib_per_bank"] = round(
            ttnn.get_memory_view(md, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank / 2**20, 2
        )
    except Exception as e:  # noqa: BLE001 - a blocker is a finding
        import traceback

        rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        print("PONE_RTRACE traceback\n" + "".join(traceback.format_exc().splitlines(keepends=True)[-60:]), flush=True)
    print(f"PONE_RTRACE {json.dumps(rec)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pone_rtrace.json"), "w") as f:
        json.dump(rec, f, indent=1)
    if getattr(rt, "ptraces", None) is not None:
        rt.ptraces.release_all()
    assert "error" not in rec, rec["error"]
