"""pone perf-trace, the bfp4 dense lever (relpf/pone/audit_trace.md §8.1 lever 2): P's own attention projections wq_b / wo_a /
wo_b (ATTN_SP32_PROJ=on: the whole matrices on every chip, weight-bound at small chunks) as bfloat4_b vs bfloat8_b (the
default) vs bf16 (the checkpoint's fp8 values exactly), in ONE load: the three matrices of every loaded layer are
re-uploaded in place between arms (DENSE_WEIGHTS + P7_DENSE_BFP4, settings.refresh(); tt/common.dense_dtype). Layers 21-39
(rel7's shards under pone) are not loaded or touched.
Per arm (DP_ARMS, default bfp8,bfp4,bf16,bfp8: the last arm re-uploads bfp8 and must equal the first, the swap's check;
"bfp4:wq_b+wo_b" = only those matrices in bfloat4_b):
  1. a fresh state; the predecessor chunk [0, chunk) then the gate chunk [chunk, 2 chunk), eager, DP_WARM + 1 times; the
     last gate chunk's per-layer outputs (the mHC streams) and each layer's window ring (the KV rows decode reads) kept on
     the host; the gate chunk's synced wall (median);
  2. DP_TRACE=1 (needs PONE_P_TRACE=1: load-time Engram inputs): the gate chunk L0-20 captured at its start and replayed
     DP_RUNS times (each after its predecessor): traced ms, replay == eager.
PCC per layer of the streams and of the ring: each arm vs bf16, bfp4 vs bfp8. DRAM MiB/bank per arm.
'PONE_DENSE {json}' lines. Env: DP_NLAYERS (21), DP_ARMS, DP_WARM (2), DP_TRACE (0), DP_RUNS (5), PT_ART, BRINGUP_CHUNK."""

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
NL = int(os.environ.get("DP_NLAYERS", "21"))
ARMS = [a for a in os.environ.get("DP_ARMS", "bfp8,bfp4,bf16,bfp8").split(",") if a]
WARM = int(os.environ.get("DP_WARM", "2"))
TRACE = os.environ.get("DP_TRACE", "0") == "1"
RUNS = int(os.environ.get("DP_RUNS", "5"))
REGION = int(os.environ.get("TR_REGION", str(400 * 1024 * 1024)))
OUT = os.environ.get("PT_OUT", "/tmp")
MESH = (4, 8)
BFP4_SET = "attn.wq_b,attn.wo_a,attn.wo_b"


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    p["trace_region_size"] = REGION
    return p


def _mib(md, bt):
    return round(ttnn.get_memory_view(md, bt).total_bytes_allocated_per_bank / 2**20, 2)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    a, b = a - a.mean(), b - b.mean()
    d = float(a.norm() * b.norm())
    return float((a @ b) / d) if d else (1.0 if torch.equal(a, b) else 0.0)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-dense")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_dense_pcc(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.deepseek_v41_flash_d_p.tt.attention import attention_weights
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    md = mesh_device
    chunk = int(S.get("target.chunk"))
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("PT_ART"):
        paths["art"] = os.environ["PT_ART"]
    S.data["target"]["seq"] = max(int(S.data["target"]["seq"]), 3 * chunk)
    layers = list(range(NL))
    loaded = settings.get("DENSE_WEIGHTS")
    assert loaded == "bfp8" and not os.environ.get("P7_DENSE_BFP4"), "load with the default dense dtype (bfp8)"
    t0 = time.time()
    model = S.hooks().device_model(md, S, layers, lm_head=False)
    hdr = dict(
        chunk=chunk,
        layers=f"0..{NL - 1}",
        skip=settings.get("DECODER_SKIP"),
        arms=ARMS,
        trace=TRACE,
        load_s=round(time.time() - t0, 1),
        sp32=settings.get("ATTN_SP32_PROJ"),
    )
    print(f"PONE_DENSE load {json.dumps(hdr)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    native = bool(getattr(model, "_engram_share", None))
    assert native or not TRACE, "DP_TRACE=1 needs the load-time Engram inputs (PONE_P_TRACE=1)"
    trace_safe = settings.get("TRACE_SAFE") == "on" and hasattr(model, "end_chunk")

    g = torch.Generator().manual_seed(17)
    toks_a = torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64)  # [0, chunk)
    toks_b = torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64)  # [chunk, 2 chunk): the gate chunk

    def host(t):
        x = getattr(t, "streams", t)
        return torch.cat([ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(x)]).bfloat16()

    def set_dense(arm: str) -> int:
        """the three matrices of every loaded layer re-uploaded as ``arm``; returns how many layers"""
        os.environ["DS41_DENSE_WEIGHTS"] = "bf16" if arm == "bf16" else "bfp8"
        if arm.startswith("bfp4:"):  # (a subset: "bfp4:wq_b+wo_b" -> attn.wq_b, attn.wo_b in bfloat4_b, the rest bfp8)
            os.environ["P7_DENSE_BFP4"] = ",".join(f"attn.{m}" for m in arm[5:].split("+") if m)
        else:
            os.environ["P7_DENSE_BFP4"] = BFP4_SET if arm == "bfp4" else ""
        settings.refresh()
        n = 0
        for i in layers:
            a = model.blocks[i].attention
            if getattr(a, "ext", None) is not None:
                continue  # (rel7's shards: not ours)
            for t in (a.wq_b, a.wo_a, a.wo_b):
                ttnn.deallocate(t)
            a._own_weights(md, attention_weights(model.ck, i), lambda d, a=a: None if a.sp32 else d)
            n += 1
        ttnn.synchronize_device(md)
        return n

    def fwd(s, h0, state, keep=None):
        h = h0
        for i in layers:
            h2 = model.layer(i, h, s, state)
            if not isinstance(getattr(h2, "streams", h2), ttnn.Tensor):  # decode skip: layer 20 = the KV head only
                model.free(h2) if hasattr(h2, "tensors") else None
                continue
            if keep is not None:
                keep[i] = host(h2)
            if h is not h0:
                model.free(h)
            h = h2
        if trace_safe:
            model.end_chunk(state)
        return h

    def prepare(state, toks, s):
        model.steady_state(None)
        begin_chunk(model, toks, s, last=False)
        if hasattr(model, "wait_engram"):
            model.wait_engram()

    def run_prev(state):
        prepare(state, toks_a, 0)
        hp = model.embed(toks_a)
        model.free(fwd(0, hp, state))
        model.free(hp)

    def rings(state):
        out = {}
        for i, c in getattr(state, "window", {}).items():
            r = getattr(c, "ring", None)
            if r is not None and getattr(r, "t", None) is not None:
                out[i] = ttnn.to_torch(ttnn.get_device_tensors(r.t)[0]).bfloat16()
        return out

    res = {}
    for k, arm in enumerate(ARMS):
        rec = dict(hdr, arm=arm)
        try:
            tr = time.time()
            rec["layers_reuploaded"] = 0 if (k == 0 and arm == loaded) else set_dense(arm)
            rec["reupload_s"] = round(time.time() - tr, 1)
            rec["dram_mib_per_bank"] = _mib(md, ttnn.BufferType.DRAM)
            state = model.new_state(3 * chunk)  # (its constructor makes it the model's active state)
            ws, keep = [], {}
            for w in range(WARM + 1):
                run_prev(state)
                prepare(state, toks_b, chunk)
                h0 = model.embed(toks_b)
                kp = keep if w == WARM else None
                tw = time.time()
                out = fwd(chunk, h0, state, kp)
                ttnn.synchronize_device(md)
                ws.append((time.time() - tw) * 1e3)  # (the last run's host copies inside: excluded below)
                ref = host(out) if w == WARM else None
                model.free(out)
                model.free(h0)
            rec["eager_ms"] = round(statistics.median(ws[:-1] if len(ws) > 1 else ws), 2)
            res[k] = dict(arm=arm, out=keep, ring=rings(state), last=ref)
            if TRACE:
                run_prev(state)
                prepare(state, toks_b, chunk)
                h0f = model.embed(toks_b)
                for _ in range(2):  # (settle)
                    model.free(fwd(chunk, h0f, state))
                    run_prev(state)
                    prepare(state, toks_b, chunk)
                ttnn.synchronize_device(md)
                t_0 = _mib(md, ttnn.BufferType.TRACE)
                tid = ttnn.begin_trace_capture(md, cq_id=0)
                try:
                    tout = fwd(chunk, h0f, state)
                finally:
                    ttnn.end_trace_capture(md, tid, cq_id=0)
                ttnn.synchronize_device(md)
                rec["trace_mib_per_bank"] = round(_mib(md, ttnn.BufferType.TRACE) - t_0, 2)
                tws = []
                for _ in range(RUNS):
                    run_prev(state)
                    prepare(state, toks_b, chunk)
                    h0 = model.embed(toks_b)
                    ttnn.copy(
                        h0.streams if hasattr(h0, "streams") else h0, h0f.streams if hasattr(h0f, "streams") else h0f
                    )
                    model.free(h0)
                    ttnn.synchronize_device(md)
                    tw = time.time()
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    tws.append((time.time() - tw) * 1e3)
                rec["traced_ms"] = round(statistics.median(tws), 2)
                rec["replay_bit_equal"] = bool(torch.equal(host(tout), ref))
                ttnn.release_trace(md, tid)
                model.free(tout)
                model.free(h0f)
            state.free()
        except Exception as e:  # noqa: BLE001 - a failing arm is a finding
            rec["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        print(f"PONE_DENSE {json.dumps(rec)}", flush=True)
        if "error" in rec:
            break

    def ref_of(name):
        for k, r in res.items():
            if r["arm"] == name:
                return r
        return None

    cmp = dict(hdr)
    names = list(dict.fromkeys(ARMS))
    pairs = [(a, "bf16") for a in names if a != "bf16"] + [(a, "bfp8") for a in names if a not in ("bf16", "bfp8")]
    for a, b in pairs:
        ra, rb = ref_of(a), ref_of(b)
        if ra is None or rb is None:
            continue
        cmp[f"{a}_vs_{b}"] = dict(
            streams={i: round(pcc(ra["out"][i], rb["out"][i]), 6) for i in sorted(ra["out"]) if i in rb["out"]},
            ring={i: round(pcc(ra["ring"][i], rb["ring"][i]), 6) for i in sorted(ra["ring"]) if i in rb["ring"]},
        )
    firsts = [k for k, r in res.items() if r["arm"] == "bfp8"]
    if len(firsts) >= 2:  # (the swap's check: bfp8 re-uploaded == bfp8 as loaded)
        a, b = res[firsts[0]], res[firsts[-1]]
        cmp["bfp8_reupload_bit_equal"] = bool(torch.equal(a["last"], b["last"])) and all(
            torch.equal(a["out"][i], b["out"][i]) for i in a["out"]
        )
    print(f"PONE_DENSE_PCC {json.dumps(cmp)}", flush=True)
    with open(os.path.join(OUT, "pone_dense_pcc.json"), "w") as f:
        json.dump(cmp, f, indent=1)
