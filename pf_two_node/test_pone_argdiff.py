"""pone perf-trace: the per-start argument diff of P's L0-20 chunk (pf_two_node/pone_argdiff.py), the inventory of what a
captured chunk freezes. Eager chunks of one size at AD_STARTS (default: chunk, 2 chunk, the chunk-aligned start nearest
131072: continued class; each a fresh state, steady_state(start), begin_chunk outside the recording, as test_pone_trace1),
every outermost ttnn call recorded (phase 'fwd': embed + layers). Pairs (starts[i], starts[i+1]) diffed -> PT_OUT/argdiff.json
(full) + 'PONE_ARGDIFF {json}' summary lines (per caller site: value / address diff counts, sequence changes).
Runs on the simulated Galaxy (AD_MODE=mock: device data meaningless, the arguments are not) or on the device.
Env: AD_NLAYERS (21), AD_STARTS, PT_ART, BRINGUP_CHUNK, PONE_P_TRACE (0/1: the trace-safe forms on/off).
Trace B (audit_trace.md §15): AD_PREV=ring: each chunk follows a partial piece / a resume (no kept window tail: the window caches' rings
hold [start - 128, start) by load_ring_device's bookkeeping, no data), so it reads its carry from the ring; AD_CAPTURE_PATH=1: the
recorded forward runs with p_trace_set.capturing() on (the capture's carry path, not F-S10's eager fixed read; nothing is captured)."""

from __future__ import annotations

import json
import os
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import spec

S = spec()
NL = int(os.environ.get("AD_NLAYERS", "21"))
OUT = os.environ.get("PT_OUT", "/tmp")
MESH = (4, 8)


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    return p


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-argdiff")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_argdiff(mesh_device, device_params):
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    import pone_argdiff as AD

    from models.demos.common.bringup.testing.harness import begin_chunk

    md = mesh_device
    chunk = int(S.get("target.chunk"))
    dflt = f"{chunk},{2 * chunk},{131072 // chunk * chunk}"
    starts = [int(v) for v in os.environ.get("AD_STARTS", dflt).split(",") if v]
    # (trace B, audit_trace.md §13: AD_RUNS="start:end,..." diffs chunks by their END too (a partial final chunk: run_end < start + chunk);
    # AD_LAST=none runs them as zone chunks (every layer, DECODER_SKIP=exact), else not-last (False))
    runs_se = [tuple(int(x) for x in v.split(":")) for v in os.environ.get("AD_RUNS", "").split(",") if v]
    if runs_se:
        starts = [a for a, _ in runs_se]
    ends = {a: b for a, b in runs_se}
    last_arg = None if os.environ.get("AD_LAST", "false") == "none" else False
    prev_ring = os.environ.get("AD_PREV", "whole") == "ring"
    cap_path = os.environ.get("AD_CAPTURE_PATH", "0") == "1"
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("PT_ART"):
        paths["art"] = os.environ["PT_ART"]
    S.data["target"]["seq"] = max(int(S.data["target"]["seq"]), max(starts) + 2 * chunk)
    layers = [int(v) for v in os.environ["AD_LAYERS"].split(",")] if os.environ.get("AD_LAYERS") else list(range(NL))
    t0 = time.time()
    model = S.hooks().device_model(md, S, layers, lm_head=False)
    print(
        f"PONE_ARGDIFF load layers {layers} in {time.time() - t0:.1f} s, PONE_P_TRACE={os.environ.get('PONE_P_TRACE', '0')}"
    )
    rec = AD.Recorder(ttnn).install()
    g = torch.Generator().manual_seed(5)
    runs = {}
    kept_by = {}
    try:
        for rnd in range(2):  # round 0 warms (first-build programs, memos), round 1 is recorded
            for start in starts:
                state = model.new_state(max(starts) + chunk)  # (one size for every start: no shape diff from it)
                tokens = torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64)
                if prev_ring:  # (after a partial piece / a resume: no kept tail, the ring holds the carry)
                    model.steady_state(None)
                    for wc in (getattr(state, "window", None) or {}).values():
                        if getattr(wc, "ring", None) is not None:
                            wc.load_ring_device(start, lambda ring_t: None)
                else:
                    model.steady_state(start)
                if (
                    start in ends
                ):  # (the chunk's real end -> P's begin_chunk ``valid``: the chunk scalars' ctx end, as the served
                    #  adapter passes it; without it every partial chunk's Ind forms saw end = start + chunk and fell back to host values)
                    model.begin_chunk(tokens, start, last=last_arg, valid=int(ends[start]) - int(start))
                else:
                    begin_chunk(model, tokens, start, last=last_arg)
                if hasattr(model, "wait_engram"):
                    model.wait_engram()
                rec.phase, rec.on = "fwd", rnd == 1
                gcap = rnd == 1 and os.environ.get("AD_GRAPH", "1") == "1"
                if gcap:  # (the buffers the chunk leaves alive: Blocker 4's list)
                    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
                PTS.CAPTURING[0] = cap_path
                try:
                    h = model.embed(tokens)
                    h0 = h
                    for i in layers:
                        h2 = model.layer(i, h, start, state, end=ends.get(start))
                        if not isinstance(getattr(h2, "streams", h2), ttnn.Tensor):  # decode skip: layer 20 = KV head
                            model.free(h2) if hasattr(h2, "tensors") else None
                            continue
                        if h is not h0:
                            model.free(h)
                        h = h2
                finally:
                    PTS.CAPTURING[0] = False
                rec.on = False
                graph = ttnn.graph.end_graph_capture() if gcap else None
                ttnn.synchronize_device(md)
                if gcap:
                    kb = AD.attribute(AD.kept(graph), rec.rows)
                    kept_by[start] = kb
                    tot = {}
                    for t, a, n, who in kb:
                        tot[str(t)] = tot.get(str(t), 0) + n
                    print(f"PONE_ARGDIFF kept {json.dumps(dict(start=start, buffers=len(kb), bytes=tot))}", flush=True)
                model.free(h)
                state.free()
                if rnd == 1:
                    runs[start] = rec.take()
                else:
                    rec.take()
    finally:
        rec.uninstall()
    os.makedirs(OUT, exist_ok=True)
    report = {"starts": starts, "ops": {s: len(r) for s, r in runs.items()}, "pairs": [], "kept": kept_by}
    for a, b in zip(starts, starts[1:]):
        d = AD.diff(runs[a], runs[b])
        sm = AD.summary(d)
        report["pairs"].append(dict(a=a, b=b, summary=sm, **d))
        line = dict(
            a=a,
            b=b,
            ops=[len(runs[a]), len(runs[b])],
            value_sites=len([k for k, v in sm.items() if v["value"]]),
            address_sites=len([k for k, v in sm.items() if v["address"] and not v["value"]]),
            sequence_changes=len(d["sequence"]),
            top=list(sm.items())[:40],
        )
        print(f"PONE_ARGDIFF {json.dumps(line)}", flush=True)
    json.dump(report, open(os.path.join(OUT, "argdiff.json"), "w"), indent=1, default=str)
    json.dump({s: r for s, r in runs.items()}, open(os.path.join(OUT, "argdiff_runs.json"), "w"), default=str)
