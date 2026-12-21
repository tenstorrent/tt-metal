# SPDX-License-Identifier: Apache-2.0
"""LingBot-Video 30B-A3B. Synthetic weights, on-device router, sustained full MoE trace."""

import copy
from functools import partial
import json
import os
from pathlib import Path
import statistics
import threading
import time

import pytest
import torch
import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block import block_cases as bc
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import MoEBlockWeights
from tests.ttnn.integration_tests.deepseek_moe import block_stages as bs
from tests.ttnn.integration_tests.deepseek_moe.block_stages import host_weights  # noqa: F401


class LingBot:
    NUM_ROUTED_EXPERTS = 128
    NUM_EXPERTS_PER_TOKEN = 8
    EMB_SIZE = 2048
    MOE_INTERMEDIATE_SIZE = SHARED_EXPERT_INTERMEDIATE_SIZE = 768
    SCORE_FUNC = "sigmoid"
    ROUTE_SCALE = 2.5


MODEL = bc.BlockModel("lingbot", LingBot, None, None, pcc=0.98)

UNIQUE = os.getenv("LB_UNIQUE", "0") == "1"
GROUPED = os.getenv("LB_GROUPED", "1") == "1"
R = int(os.getenv("LB_ROWS", "1"))
MESH = (R, 4)
DP = int(os.getenv("LB_DP", "1"))
PHYSICAL = (R * DP, 4)
TP = torus_x_device_params if R == 1 else torus_xy_device_params

PARAMS = TP(**MODEL.mesh_params(trace_region=128 << 20))
LENGTHS = [int(n) for n in os.getenv("LB_LENGTHS", "6144").split(",")]


def monitor(done, samples):
    clocks = list(Path("/sys/class/tenstorrent").glob("*/tt_aiclk"))
    while not done.is_set():
        samples.append((time.monotonic_ns(), [int(p.read_text()) for p in clocks]))
        done.wait(0.002)


def timing(calls):
    """One trace per disjoint submesh. Enqueue a pass on all replicas before the next pass."""
    traces = []

    def run(k):
        for _ in range(k):
            for mesh, tid, _, _ in traces:
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        for mesh, _, _, _ in traces:
            ttnn.synchronize_device(mesh)

    try:
        for mesh, fn, check in calls:
            y = fn()
            ttnn.synchronize_device(mesh)
            del y
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            y = fn()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            traces.append((mesh, tid, y, check))
        run(2)
        ref = [read(y) for _, _, y, read in traces]
        stop = threading.Event()
        samples = []
        m = threading.Thread(target=monitor, args=(stop, samples), daemon=True)
        m.start()
        reps = int(os.getenv("LB_REPS", "12"))
        times, clocks = [], []
        try:
            run(4)
            for _ in range(3):
                start = time.monotonic_ns()
                run(reps)
                end = time.monotonic_ns()
                times.append((end - start) * 1e-6 / reps)
                clocks.append(statistics.median([v for ts, vs in samples if start <= ts <= end for v in vs] or [0]))
        finally:
            stop.set()
            m.join()
        for before, (_, _, out, read) in zip(ref, traces):
            assert torch.equal(before, read(out)), "unstable output"
        return ref, dict(
            ms=statistics.median(times), times=times, mhz=statistics.median(clocks), clocks=clocks, reps=reps
        )
    finally:
        for mesh, tid, _, _ in traces:
            ttnn.release_trace(mesh, tid)


def picks(st):
    ids, ws, x = st.routing_on_host()

    # Head and dispatch use [SP, TP, row block, token]. The tail restores SP, block, TP, token.
    def natural(t):
        return t.view(R, 4, st.block.row_blocks, -1, t.shape[1]).transpose(1, 2).reshape_as(t)

    ids, ws, x = map(natural, (ids, ws, x))
    assert torch.equal(x, st.hw.x.reshape_as(x).float()), "dispatch row order"
    scores = (x @ ttnn.to_torch(st.hw.head[-1]).float().T).sigmoid()
    biased = scores + bs._bias(128, "uniform", st.case.seed, st.N)
    groups = biased.reshape(-1, 4, 32).topk(2).values.sum(-1)
    allowed = groups.topk(2).indices
    if GROUPED:
        mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, allowed, True)
        biased = biased.masked_fill(~mask.repeat_interleave(32, 1), -torch.inf)
    top = biased.topk(8).indices
    hit = (top[:, :, None] == ids[:, None, :]).any(2).float().mean().item()
    assert len(ids) == st.case.chunk and ids.min() >= 0 and ids.max() < 128
    groups_used = (torch.nn.functional.one_hot(ids // 32, 4).sum(1) > 0).sum(1)
    selected = scores.gather(1, ids)
    err = (ws - 2.5 * selected / selected.sum(-1, keepdim=True)).abs().max().item()
    print("ROUTES", hit, err, groups_used.max().item(), flush=True)
    assert not GROUPED or groups_used.max() <= 2
    assert torch.all(ids.sort().values.diff(dim=1) > 0)
    assert (ws.sum(1) - 2.5).abs().max() < 0.02
    assert hit > 0.98 and err < 0.03
    return ids, ws, x, hit, err, top, scores


@pytest.mark.parametrize("mesh_device,device_params", [(PHYSICAL, PARAMS)], indirect=True)
@pytest.mark.parametrize("chunk", LENGTHS)
def test_lingbot(mesh_device, device_params, chunk, host_weights, monkeypatch):
    if os.getenv("LB_JIT") != "1":
        pytest.skip("Private LingBot experiment. Run via lingbot_jit.py.")
    monkeypatch.setitem(bc.MODELS, "lingbot", MODEL)
    monkeypatch.setitem(bc.MESHES, f"{R}x4", (MESH, TP, f"mesh-{R}x4"))
    torch.set_num_threads(8)
    actual = int(os.getenv("LB_ACTUAL", chunk))
    assert 0 < actual <= chunk and chunk % (R * 128) == 0
    if "LB_ACC" in os.environ:
        monkeypatch.setattr(bs, "MoEBlock", partial(bs.MoEBlock, accumulators=int(os.environ["LB_ACC"])))
    bits = int(os.getenv("LB_BITS", "4"))
    assert bits in (4, 8)
    if bits == 8:
        # Keep the standard block's shared expert at BFP8. The stage fixture
        # normally prepares the routed weights and its reference at BFP4.
        dtypes = bs.moe_block_utils.MoEDtypes()
        dtypes.routed_weights = ttnn.bfloat8_b
        monkeypatch.setattr(bs.moe_block_utils, "MoEDtypes", lambda: dtypes)
        monkeypatch.setattr(bs.fw, "FlatRoutedExpert", partial(bs.fw.FlatRoutedExpert, wdtype="bf8"))

        def q8(w):
            return ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).bfloat16()

        monkeypatch.setattr(bs, "_q4", q8)
    if UNIQUE:
        # Build all expert weights once. The fast fixture normally repeats one
        # shard so it cannot detect delivery to the wrong chip's local slot.
        build = bs.HostWeights.build
        flat = bs.fw.FlatRoutedExpert

        def distinct(mesh, weights, **kwargs):
            all_experts = weights[0]
            assert len(all_experts) == 128
            shard = 128 // len(weights)
            return flat(mesh, [all_experts[i : i + shard] for i in range(0, 128, shard)], **kwargs)

        monkeypatch.setattr(bs.HostWeights, "build", staticmethod(lambda case, d, n: build(case, d, 128)))
        monkeypatch.setattr(bs.fw, "FlatRoutedExpert", distinct)
    bf16 = os.getenv("LB_BF16", "0") == "1"
    layout = bs.moe_block_utils.FlatLayoutOptions(x_bf16=True, h_bf16=True) if bf16 else None
    meshes = mesh_device.create_submeshes(ttnn.MeshShape(*MESH)) if "LB_DP" in os.environ else [mesh_device]
    assert len(meshes) == DP
    stages = []
    calls = []
    routes = []
    try:
        for rank, mesh in enumerate(meshes):
            # Replicate model weights, generating independent sequence shards.
            cache = host_weights
            if rank:
                cache = {key: copy.copy(hw) for key, hw in host_weights.items()}
                for hw in cache.values():
                    hw.x = torch.randn(
                        hw.x.shape, dtype=torch.float32, generator=torch.Generator().manual_seed(123 + rank)
                    ).bfloat16()
            st = bs.BlockStages(mesh, bs.Case("lingbot", f"{R}x4", chunk), cache, layout=layout)
            stages.append(st)
            st.route("uniform")
            routes.append(picks(st))
            print("PLAN", rank, st.block.row_blocks, st.block.accumulators, flush=True)
            e = st.experts
            weights = MoEBlockWeights(st.head_w["uniform"], e.gidx, e.w_gu, e.w_d)
            compose = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=MESH, dims=(2, 3))
            span = st.block.chunk_scalars(0, actual) if actual < chunk else ()

            def host(y, compose=compose):
                return ttnn.to_torch(y, mesh_composer=compose).reshape(chunk, -1)[:actual].float()

            calls.append((mesh, partial(st.block, st.x, weights, *span), host))
        if os.getenv("LB_STAGE") == "1":
            _, stage = timing([(st.mesh, st, st.y_on_host) for st in stages])
            print("EXPERTS_COMBINE", json.dumps(dict(tokens=chunk * DP, **stage)), flush=True)
        results, metric = timing(calls)
        print("TIMED", json.dumps(metric), flush=True)
        checks = [validate(st, y, route, actual, chunk) for st, y, route in zip(stages, results, routes)]
        print(
            "LINGBOT",
            json.dumps(
                dict(
                    shape=PHYSICAL,
                    dp=DP,
                    chunk=chunk * DP,
                    actual=actual * DP,
                    distinct=UNIQUE,
                    routed_bits=bits,
                    bf16_xh=bf16,
                    acc=stages[0].block.accumulators,
                    grouped=GROUPED,
                    expert_recall=min(row[3] for row in routes),
                    max_gate_err=max(row[4] for row in routes),
                    independent_pcc=min(c[0] for c in checks),
                    pcc=min(c[1] for c in checks),
                    rel=max(c[2] for c in checks),
                    **metric,
                )
            ),
            flush=True,
        )
    finally:
        for st in stages:
            st.close()


def validate(st, y, route, actual, chunk):
    ids, ws, x, _, _, top, scores = route
    assert torch.isfinite(y).all()
    sample = torch.linspace(0, actual - 1, 128).long()
    if UNIQUE:
        # The reference indexes by id modulo EPC. It now has every global id.
        st = copy.copy(st)
        st.EPC = st.E
    routed = st.reference(ids[sample], ws[sample], x[sample])
    gate, up, down = [ttnn.to_torch(t).float() for t in st.hw.head[:3]]
    xx = st.hw.x.reshape(chunk, -1)[sample].float()
    shared = (torch.nn.functional.silu(xx @ gate.T) * (xx @ up.T)) @ down.T
    ref = shared + routed
    pcc = torch.corrcoef(torch.stack([y[sample].flatten(), ref.flatten()]))[0, 1].item()
    rel = ((y[sample] - ref).norm() / ref.norm()).item()
    expected = top[sample]
    gates = scores[sample].gather(1, expected)
    independent = shared + st.reference(expected, 2.5 * gates / gates.sum(1, keepdim=True), x[sample])
    full_pcc = torch.corrcoef(torch.stack([y[sample].flatten(), independent.flatten()]))[0, 1].item()
    assert pcc > 0.98 and full_pcc > 0.97, (pcc, full_pcc)
    return full_pcc, pcc, rel
