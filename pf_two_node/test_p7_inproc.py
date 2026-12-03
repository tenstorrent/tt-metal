"""p7demo device test / records producer: P in-process (pf_two_node/p7_inproc.PInProc) on P's own mesh (spec: 8x4 TORUS_XY today), the demo prompts'
prefixes at cap = floor512(n - 2560) -> FAKE_D_SAVE-layout files (req_<rid>.frames, ids_<rid>.npy = ids[:cap + 1], geometry.json) + p_times.json,
which the D demo's precs / precs_dec arms load. One warm-up request first (compile), not saved.
Env: P7_OUT (dir), P7_IDS_DIR (u<k>.npy), P7_GEOM (json), P7_RID0 (7400), P7_USERS (0-7), P7_TAIL (2560), P_SLOTS / P_MAXSEQ.
    DS41_DECODER_SKIP=decode P7_OUT=... pytest pf_two_node/test_p7_inproc.py -s"""
import json
import os
import shutil
import time

import numpy as np

import pytest

import ttnn
from models.demos.common.bringup.testing.harness import spec
from pf_two_node.p7_inproc import FrameFile, PInProc

S = spec()
MESH = tuple(int(v) for v in os.environ.get("P7_MESH", "x".join(map(str, S.mesh))).split("x"))  # 8x4 (P's own) or 4x8 (D's mesh)
FAB = os.environ.get("P7_FAB", "")  # "" = the spec's (TORUS_XY); else a ttnn.FabricConfig name, e.g. FABRIC_1D_RING


def _params():
    """P's device params (its fabric payload etc.), the fabric overridden by P7_FAB (as pfab's test_pfab_layer)."""
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    if FAB:
        p["fabric_config"] = getattr(ttnn.FabricConfig, FAB)
    if os.environ.get("P7_P_CQS"):  # (2: P7_P_ASYNC's reads on CQ1, as on D's mesh)
        p["num_command_queues"] = int(os.environ["P7_P_CQS"])
    if os.environ.get("P7_L1_SMALL"):  # (D's mesh opens with l1_small 20480; P's spec asks 24576, which clashes D's decode MoE CBs: can P live with D's?)
        p["l1_small_size"] = int(os.environ["P7_L1_SMALL"])
    print(f"P7 P device params {p}", flush=True)
    return p
OUT = os.environ.get("P7_OUT", "/tmp/p7_records")
IDS = os.environ.get("P7_IDS_DIR", "/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/p7demo/prompts/ids")
GEOM = os.environ.get("P7_GEOM", "/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/p7demo/prompts/geometry_b8.json")
RID0 = int(os.environ.get("P7_RID0", "7400"))
USERS = [int(x) for x in os.environ.get("P7_USERS", ",".join(map(str, range(8)))).split(",")]
TAIL = int(os.environ.get("P7_TAIL", "2560"))


@pytest.mark.parametrize("mesh_device, device_params", [pytest.param(MESH, _params(), id=f"{MESH[0]}x{MESH[1]}-{FAB or 'spec'}")], indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(6 * 3600)
def test_p7_inproc(mesh_device, device_params, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    monkeypatch.setitem(S.data["target"], "seq", int(os.environ.get("P_MAXSEQ", "1044480")))
    os.makedirs(OUT, exist_ok=True)
    geom = json.load(open(GEOM))
    shutil.copy(GEOM, os.path.join(OUT, "geometry.json"))
    P = PInProc(mesh_device, nslot=int(os.environ.get("P_SLOTS", "2")), max_seq=int(os.environ.get("P_MAXSEQ", "1044480")))
    mv = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    times = {"start_done": {}, "compute": {}, "detail": {}, "build_s": round(P.build_s, 1), "skip_mode": P.model.skip_mode, "mesh": list(MESH), "fabric": FAB or "spec",
             "dram_after_build_mib": dict(alloc=round(mv.total_bytes_allocated_per_bank / 2**20, 1), free=round(mv.total_bytes_free_per_bank / 2**20, 1))}
    print(f"P7 P build {times['build_s']} s, DRAM per bank after the P build {times['dram_after_build_mib']}", flush=True)
    times["mem_stages"] = getattr(P, "mem_stages", None)
    times["mem_breakdown"] = getattr(P, "mem_breakdown", None)
    # warm-up (compile): user 0's prefix, not saved
    ids0 = np.load(os.path.join(IDS, f"u{USERS[0]}.npy")).astype(np.int64)
    cap0 = max((ids0.size - TAIL) // 512 * 512, 512)
    t = P.prefill(RID0 - 1, ids0[: cap0 + 1], cap0, lambda fr: None, geom)
    print(f"P7 P warm-up {t}", flush=True)
    # P7_P_PASSES (timing study): ';'-separated passes over USERS, each 'name:VAR=v,VAR=v' (env set for that pass only), e.g.
    # 'exp:;exp2:;noexp:P7_P_NOEXPORT=1' -> the records of the LAST pass are the ones saved (rids are reused); default one pass, no change
    passes = [(q.split(":", 1)[0], dict(kv.split("=", 1) for kv in q.split(":", 1)[1].split(",") if kv)) for q in os.environ.get("P7_P_PASSES", "main:").split(";") if q]
    for pname, penv in passes:
        keep = {k: os.environ.get(k) for k in penv}
        os.environ.update(penv)
        try:
            _pass(P, pname, geom, times)
        finally:
            for k, v in keep.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    _finish(times)


def _pass(P, pname, geom, times):
    for u in USERS:
        ids = np.load(os.path.join(IDS, f"u{u}.npy")).astype(np.int64)
        cap = max((ids.size - TAIL) // 512 * 512, 512)
        rid = RID0 + u
        ff = FrameFile(OUT, rid, ids[: cap + 1])
        t0 = time.perf_counter()
        tm = P.prefill(rid, ids[: cap + 1], cap, ff, geom, slot=0)
        ff.close()
        tm["bytes"] = ff.bytes
        times["start_done"][str(rid)] = round(time.perf_counter() - t0, 4)
        times["compute"][str(rid)] = tm["compute_s"]
        times["detail"][str(rid)] = dict(n=int(ids.size), cap=cap, **tm)
        times.setdefault("passes", {}).setdefault(pname, {})[str(rid)] = dict(n=int(ids.size), cap=cap, **tm)
        print(f"P7 P pass={pname} rid={rid} u={u} n={ids.size} cap={cap} {tm} tok/s(compute) {cap / tm['compute_s']:.0f}", flush=True)
        json.dump(times, open(os.path.join(OUT, "p_times.json"), "w"), indent=1)


def _finish(times):
    json.dump(times, open(os.path.join(OUT, "p_times.json"), "w"), indent=1)
