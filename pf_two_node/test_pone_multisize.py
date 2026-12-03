"""pone perf-trace M1 (relpf/pone/audit_trace.md §10): sibling models of other chunk sizes sharing the main model's weights.
  MS_MODE=save (one size, PONE_P_SIZES unset): P L0-20 at BRINGUP_CHUNK, one request of MS_CHUNKS chunks (cold + continued)
          eager; every chunk's output and every layer's window ring saved to PT_OUT/ms_ref_<chunk>.pt (the single-size
          reference).
  MS_MODE=build: the cmp mode's construction only (DRAM per sibling, weight_share stats): the mock's G0m.
  MS_MODE=cmp (PONE_P_SIZES = "<main>,<sibling>,..."): the main model at BRINGUP_CHUNK (records its weights), then
          build_size(c) for every other size (reuses them): DRAM MiB/bank before / after each sibling (the per-size cost);
          then the same request on every size's own model and state, compared bit-for-bit with MS_REF_DIR/ms_ref_<c>.pt.
'PONE_MS {json}' lines. Env: MS_MODE, MS_CHUNKS (2), MS_SET (every size of the experiment: one max_seq for both modes), MS_REF_DIR (default
PT_OUT), PT_ART, BRINGUP_CHUNK, PONE_P_SIZES."""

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
MODE = os.environ.get("MS_MODE", "save")
NCH = int(os.environ.get("MS_CHUNKS", "2"))
OUT = os.environ.get("PT_OUT", "/tmp")
REF = os.environ.get("MS_REF_DIR", OUT)


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    return p


def _mib(md):
    return round(ttnn.get_memory_view(md, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank / 2**20, 2)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-multisize")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_multisize(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.deepseek_v41_flash_d_p.tt import weight_share as WS
    from models.demos.deepseek_v41_flash_d_p.tt.model import multi_size_sizes

    md = mesh_device
    chunk = int(S.get("target.chunk"))
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("PT_ART"):
        paths["art"] = os.environ["PT_ART"]
    sizes = multi_size_sizes(chunk) or [chunk]
    # (one max_seq for the save and the cmp runs of an experiment: MS_SET = every size of it; a multiple of 4 x lcm so
    #  every size has a whole number of chunks, a multiple of 4: PONE_P_TRACE_HIST=full's capacity rows)
    import math

    exp = [int(v) for v in os.environ.get("MS_SET", ",".join(map(str, sizes))).split(",") if v]
    lcm = 1
    for c in exp:
        lcm = lcm * c // math.gcd(lcm, c)
    max_seq = -(-max(NCH * max(exp) + max(exp), 131072) // (4 * lcm)) * 4 * lcm
    S.data["target"]["seq"] = max_seq
    layers = list(range(int(os.environ.get("MS_NLAYERS", "21"))))
    t0 = time.time()
    d0 = _mib(md)
    model = S.hooks().device_model(md, S, layers, lm_head=False)
    rec = dict(
        mode=MODE,
        sizes=sizes,
        main_chunk=chunk,
        max_seq=max_seq,
        load_s=round(time.time() - t0, 1),
        dram_before=d0,
        dram_main=_mib(md),
    )
    models = {chunk: model}
    for c in sizes:
        if c == chunk:
            continue
        d_a = _mib(md)
        tb = time.time()
        models[c] = model.build_size(c)
        rec[f"sibling_{c}"] = dict(build_s=round(time.time() - tb, 1), dram_mib_per_bank=round(_mib(md) - d_a, 2))
    rec["weight_share"] = WS.stats()
    print(f"PONE_MS load {json.dumps(rec)}", flush=True)

    def host(t):
        x = getattr(t, "streams", t)
        return torch.cat([ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(x)]).bfloat16()

    def run(m, c):
        g = torch.Generator().manual_seed(41)
        toks = [torch.randint(100, 120000, (c,), generator=g, dtype=torch.int64) for _ in range(NCH)]
        state = m.new_state(max_seq)
        outs, rings, walls = [], [], []
        try:
            for k in range(NCH):
                lo = k * c
                m.steady_state(None)
                begin_chunk(m, toks[k], lo, last=False)
                if hasattr(m, "wait_engram"):
                    m.wait_engram()
                tw = time.time()
                h = m.embed(toks[k], lo)
                h0 = h
                for i in layers:
                    h2 = m.layer(i, h, lo, state)
                    if not isinstance(getattr(h2, "streams", h2), ttnn.Tensor):
                        m.free(h2) if hasattr(h2, "tensors") else None
                        continue
                    if h is not h0:
                        m.free(h)
                    h = h2
                ttnn.synchronize_device(md)
                walls.append(round((time.time() - tw) * 1e3, 2))
                outs.append(host(h))
                m.free(h)
                if hasattr(m, "end_chunk"):
                    m.end_chunk(state)
                rr = {}
                for i, wc in state.window.items():
                    r = getattr(wc, "ring", None)
                    if r is not None and getattr(r, "t", None) is not None:
                        rr[i] = ttnn.to_torch(ttnn.get_device_tensors(r.t)[0]).clone()
                rings.append(rr)
        finally:
            state.free()
        return outs, rings, walls

    os.makedirs(OUT, exist_ok=True)
    try:
        if (
            MODE == "build" and os.environ.get("MS_WARM", "0") == "1"
        ):  # (the lazies: first-call buffers / weights a size
            for (
                c
            ) in sizes:  # makes (MoE head, host_alloc sites, indexer buffers); DRAM after each size's first request)
                d_a = _mib(md)
                run(models[c], c)
                rec[f"warm_{c}_dram_delta"] = round(_mib(md) - d_a, 2)
            rec["dram_after_warm"] = _mib(md)
        for c in sizes if MODE != "build" else []:  # (MS_MODE=build: construction + DRAM only, e.g. on the mock)
            outs, rings, walls = run(models[c], c)
            r = dict(chunk=c, walls_ms=walls)
            if MODE == "save":
                os.makedirs(REF, exist_ok=True)
                torch.save(dict(outs=outs, rings=rings), os.path.join(REF, f"ms_ref_{c}.pt"))
                r["saved"] = True
            else:
                ref = torch.load(os.path.join(REF, f"ms_ref_{c}.pt"))
                r["outs_equal"] = [bool(torch.equal(a, b)) for a, b in zip(outs, ref["outs"])]
                r["rings_equal"] = [
                    all(torch.equal(x[i], y[i]) for i in x) and set(x) == set(y) for x, y in zip(rings, ref["rings"])
                ]
            print(f"PONE_MS {json.dumps(r)}", flush=True)
            rec[f"run_{c}"] = r
    except Exception as e:  # noqa: BLE001 - a blocker is a finding
        import traceback

        rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        print("PONE_MS traceback\n" + "".join(traceback.format_exc().splitlines(keepends=True)[-40:]), flush=True)
    print(f"PONE_MS {json.dumps(rec)}", flush=True)
    assert "error" not in rec, rec["error"]
