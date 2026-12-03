"""pone perf-trace: where the store's per-chunk device cost goes (coordinator 12-03 ~12:25Z: with the store 98.7 ms a 5120 chunk
vs ~86 for P alone). Under `python -m tracy -p -r`: P with ONE LAYER PER KIND (SP_LAYERS, default 0,1,2,3,8,14,20: swa, swa +
Engram, KV / index source (2 and 8: every store source), reuse, source + Engram, the KV head; profiling rule: a layer subset, scaled per kind), the store
standalone (rel7's PagedPStore over store's test _D: pool + key slabs, as test_p_store_time). One request [0, SP_CHUNKS x c)
per arm, eager, synced per chunk, the device profiler drained after each chunk:
  arm "store": DS41_STORE=paged (the store installed, its id tables per chunk: store.chunk);
  arm "slab":  the same chunks with the store paused (store_api.paused: P's own caches only).
The profiled chunk is the last one of each arm (a continued chunk): its device-op ids per layer are written to
SP_OUT/opmarks_<arm>.json for drivers/store_ops.py, which splits the device report by layer and op and diffs the arms.
'PONE_SPROF {json}'. Env: SP_LAYERS, SP_CHUNKS (3), PONE_STORE_KEY_IDS (refresh), BRINGUP_CHUNK."""

from __future__ import annotations

import json
import os
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import spec

S = spec()
MESH = (4, 8)
LAYERS = [int(v) for v in os.environ.get("SP_LAYERS", "0,1,2,3,8,14,20").split(",")]
NCH = int(os.environ.get("SP_CHUNKS", "3"))
OUT = os.environ.get("PT_OUT", "/tmp")


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    return p


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-sprof")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_store_prof(mesh_device, device_params, monkeypatch):
    from ttnn import _ttnn

    from models.demos.blackhole.deepseek_v41_flash.tests import test_p_store_device as SD
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.deepseek_v41_flash_d_p.tt import store_api
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    md = mesh_device
    monkeypatch.setenv("DS41_STORE", "paged")
    if os.environ.get("PONE_STORE_KEY_IDS") is None:
        monkeypatch.setenv("PONE_STORE_KEY_IDS", "refresh")
    chunk = int(S.get("target.chunk"))
    cap = NCH * chunk
    # (a whole number of chunks, a multiple of 4 of them: PONE_P_TRACE_HIST=full gathers every source's whole capacity, rows a
    #  chip = chunks x stripe / ratio, which must be a multiple of 32 for ckv_bfp4_rows: 3072 with 43 chunks gave 2064)
    max_seq = -(-max(cap + chunk, 131072) // (4 * chunk)) * 4 * chunk
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("PT_ART"):
        paths["art"] = os.environ["PT_ART"]
    S.data["target"]["seq"] = max_seq
    t0 = time.time()
    model = S.hooks().device_model(md, S, LAYERS, lm_head=False)
    settings.refresh()
    d = SD._D(md, maxseq=max_seq, layers=LAYERS, head_pos=32768, pages=-(-(cap + 256) // 128))
    store = PS.PagedPStore(d, chunk_sizes=(chunk,))
    store.warm()
    user = SD.USER
    hdr = dict(
        chunk=chunk,
        chunks=NCH,
        layers=LAYERS,
        load_s=round(time.time() - t0, 1),
        key_ids=os.environ.get("PONE_STORE_KEY_IDS"),
    )
    print(f"PONE_SPROF load {json.dumps(hdr)}", flush=True)
    g = torch.Generator().manual_seed(31)
    toks = [torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64) for _ in range(NCH)]

    calls = (
        []
    )  # (label, first op id, end op id): the store's own calls in the profiled chunk (op names are not in the eager report)

    def _wrap(name):
        orig = getattr(store, name)

        def rec(layer, *a, **k):
            a0 = int(_ttnn.get_device_operation_id())
            out = orig(layer, *a, **k)
            calls.append((f"{name}:L{layer}", a0, int(_ttnn.get_device_operation_id())))
            return out

        return rec

    def request(arm, mark_last):
        state = model.new_state(max_seq)
        prev = store_api.install(store)
        marks, walls = [], []
        wrapped = arm == "store" and mark_last
        if wrapped:
            for nm in ("write_latents", "write_keys"):
                setattr(store, nm, _wrap(nm))
        try:
            if arm == "store":
                store.bind(user, None, 0, cap, False)
            for k in range(NCH):
                lo, hi = k * chunk, (k + 1) * chunk
                if arm == "store":
                    store.chunk(lo, hi, chunk)
                model.steady_state(None)
                begin_chunk(model, toks[k], lo, last=False)
                if hasattr(model, "wait_engram"):
                    model.wait_engram()
                ttnn.synchronize_device(md)
                ttnn.ReadDeviceProfiler(md)
                mark = mark_last and k == NCH - 1
                tw = time.time()
                ctx = store_api.paused() if arm == "slab" else _null()
                with ctx:
                    h = model.embed(toks[k], lo)
                    h0 = h
                    for i in LAYERS:
                        if mark:
                            marks.append((f"L{i}", int(_ttnn.get_device_operation_id())))
                        h2 = model.layer(i, h, lo, state)
                        if not isinstance(getattr(h2, "streams", h2), ttnn.Tensor):
                            model.free(h2) if hasattr(h2, "tensors") else None
                            continue
                        if h is not h0:
                            model.free(h)
                        h = h2
                    if mark:
                        marks.append(("END", int(_ttnn.get_device_operation_id())))
                    model.free(h)
                    if settings.get("TRACE_SAFE") == "on":
                        model.end_chunk(state)
                ttnn.synchronize_device(md)
                walls.append(round((time.time() - tw) * 1e3, 2))
                ttnn.ReadDeviceProfiler(md)
        finally:
            if wrapped:
                for nm in ("write_latents", "write_keys"):
                    delattr(store, nm)
            store_api.install(prev)
            if arm == "store":
                if getattr(store, "binding", None) is not None:
                    store.finish()  # (the request's binding ends, as prefill_store's)
                store.pool.release(int(user))
                store.pool.sync_page_table()
            state.free()
        return marks, walls

    rec = dict(hdr)
    try:
        for arm in ("store", "slab"):
            request(arm, False)  # (warm: every program of the arm built, outside the profiled chunk)
        for arm in ("store", "slab"):
            marks, walls = request(arm, True)
            rec[f"{arm}_walls_ms"] = walls
            os.makedirs(OUT, exist_ok=True)
            json.dump(marks, open(os.path.join(OUT, f"opmarks_{arm}.json"), "w"))
            rec[f"{arm}_ops"] = marks[-1][1] - marks[0][1]
            if arm == "store":
                lo_, hi_ = marks[0][1], marks[-1][1]
                json.dump([c for c in calls if lo_ <= c[1] < hi_], open(os.path.join(OUT, "opcalls_store.json"), "w"))
    except Exception as e:  # noqa: BLE001 - a blocker is a finding
        import traceback

        rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        print("PONE_SPROF traceback\n" + "".join(traceback.format_exc().splitlines(keepends=True)[-40:]), flush=True)
    print(f"PONE_SPROF {json.dumps(rec)}", flush=True)
    assert "error" not in rec, rec["error"]


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
