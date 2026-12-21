# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Stationary LingBot EP4 and EP8 on Blackhole.

LB_SOAK=N adds N full-layer replays and checks every chip against eager every 512 calls.
LB_ROTATE=1 cycles four input traces during LB_SOAK, checking every 127 calls.
LB_DIRTY=1 prefills worker L1 before the first expert launch. WS_DBG=/path/to/map.json
records full-K queue state on that launch and writes a sibling .pt file on success.
"""

import json
import os

import pytest
import torch
import ttnn

from models.demos.weight_streaming import common, fold, head, layer, stream
from models.demos.weight_streaming.rows import common as programs
from models.demos.weight_streaming.rows import ep
from models.demos.weight_streaming.tests import test_lingbot_ws as ws


def launch_combine(mesh, build, counters, bar, bar_out, axis):
    with programs.allocations() as pending:
        b = build()
    programs.zero_pending(pending)

    def state(io):
        return [t for t in io if t.dtype == ttnn.uint32 and t.memory_config().buffer_type == ttnn.BufferType.L1]

    held = state(b[1])
    addresses = [t.buffer_address() for t in held]
    programs.free_l1(b[1], held)
    del b
    ttnn.all_gather(bar, 3, cluster_axis=axis, num_links=1, topology=ttnn.Topology.Ring, output_tensor=bar_out)
    programs.free_l1(held, [counters])
    b = build()
    assert [t.buffer_address() for t in state(b[1])] == addresses
    programs.submit(b, [counters])


def rotated_inputs(mesh, host, T):
    """Use the same weights and shape with different routes. Leave the final pad rows zero."""
    x = host["x"]
    wr = host["wr"].float()
    for mode in ("negated", "global_hot", "source_hot"):
        data = -x if mode == "negated" else x.clone()
        if mode != "negated":
            for chip in range(len(x)):
                # One favored expert in each 32-expert group. Keep the chip totals roughly balanced.
                offset = 0 if mode == "global_hot" else chip % 4
                direction = wr[:, offset::32].sum(dim=1)
                data[chip, :T] = (x[chip, :T].float() + 2 * direction).to(torch.bfloat16)
        yield mode, ttnn.from_torch(
            data.reshape(-1, x.shape[-1]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )


def bench(mesh, T):
    N = mesh.get_num_devices()
    C = int(os.getenv("LB_C", "4"))
    assert C == 4 or (N == 32 and C == 8)
    axis = 1 if C == 4 else 0
    lc = ep.EPConfig(
        C=C,
        T=T,
        H=2048,
        I=768,
        nexp=128,
        K=8,
        IS=768,
        lingbot_groups=True,
        matched=True,
        score="sigmoid",
        route_scale=2.5,
        w_dt=ttnn.bfloat8_b,
        SP=int(os.environ.get("LB_SP", "768")),
    )
    print("LB_INIT", N, T, lc, flush=True)
    res = ep.dispatch_resources(mesh, lc)
    st, h = layer.make_layer(mesh, lc, ws.stream_config(mesh, 8))
    sc, rc, sh = st["rlc"], st["rcfg"], st["scfg"]
    assert sc.replicas == "chip" and rc.nexp == 128 // C and rc.math_fidelity == sh.fidelity == ttnn.MathFidelity.HiFi2
    assert sh.x_dt == sh.h_dt == rc.x_dt == rc.h_dt == ttnn.bfloat16
    assert sh.w_dt == rc.w_dt == ttnn.bfloat8_b
    empty = lambda shape, dt=ttnn.bfloat16: ttnn.empty(
        shape, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    hout = st["hout"]
    hout["w"] = empty([lc.TX // 32, 1024], ttnn.uint32)
    routes = hout["route_pieces"] = [
        ttnn.zeros(
            [1, 1, 1, lc.SP * (1 if N == 4 else 2)], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh
        )
        for _ in range(lc.KP)
    ]
    xbuf = empty([1, 1, ep.x_rows(lc, N), lc.H])
    grp = ep.grp_tensor(mesh, lc)
    lo = ep.lists_outputs(mesh, lc)
    lo["trace_relay"] = empty([(8 if C == 8 else 2) * lc.TX, lc.H + 32])
    pos = torch.zeros(lc.EPC, dtype=torch.int32)
    for g in range(4):
        for k, e in enumerate(st["rtb"]["meta"][0, g]["order"]):
            pos[e] = 4 * k + g
    pos_t = ep.pos_tensor(mesh, pos)
    o, partial = ep.o_tensor(mesh, lc), ep.p_tensor(mesh, lc)
    fence = empty([16, 16], ttnn.uint32)
    sides = [[0] * 5 for _ in range(N)]
    with programs.allocations() as pending:
        counters = ep.counters_tensor(mesh, lc)
    programs.zero_pending(pending)
    x, y = st["x_rm"], st["y_t"]
    clocks = layer.dram_clocks(mesh, 9)
    common.zero_pending()
    bar = ttnn.zeros([1, 1, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
    # Keep a dedicated output for the barrier until every trace using its address has been released.
    # Freeing it inside capture lets a later input reuse the pages the earlier trace still writes.
    bar_out = ttnn.empty(
        [1, 1, 32, 32 * C],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    # Warm the exact same output_tensor variant before planning combine L1. It caches its own semaphores.
    ttnn.all_gather(bar, 3, cluster_axis=axis, num_links=1, topology=ttnn.Topology.Ring, output_tensor=bar_out)
    overlap = os.getenv("LB_OVERLAP", "0") == "1"
    mgr = None
    sh.NCL = int(os.getenv("LB_CLUSTERS", "2"))
    if sh.NCL == 3:
        sh.row0 = 1
    if overlap:
        sh.avoid = tuple(ep.port_cores_xy(res))
        sh.row0 = 0
        print("LB_PORTS", sh.avoid, flush=True)
        fold.clusters(mesh, sh)

    def run(debug=False, marked=False, capture=False, x=x):
        nonlocal mgr
        traces = []

        def begin():
            if capture:
                traces.append(ttnn.begin_trace_capture(mesh, cq_id=0))

        def end():
            if capture:
                ttnn.end_trace_capture(mesh, traces[-1], cq_id=0)

        begin()

        def point(i, name):
            if debug:
                ttnn.synchronize_device(mesh)
                print("LB_PHASE", T, name, flush=True)
            if marked:
                ttnn.generic_op(clocks[1], clocks[0][i])

        point(0, "start")
        with common.self_zeroing():
            b = layer.head_program(mesh, lc, dict(st, x_rm=x))
        programs.submit(b)
        point(1, "head")
        ttnn.all_gather(hout["w"], 0, cluster_axis=axis, output_tensor=grp)
        point(2, "metadata")
        programs.submit(ep.local_rows(mesh, lc, x, xbuf))
        point(3, "stage")
        if not overlap:
            ep.dispatch(lc, xbuf, routes, res, N)
            point(4, "dispatch")
        else:
            end()
            if mgr is None:
                ep.dispatch(lc, xbuf, routes, res, N)
                ttnn.synchronize_device(mesh)
                mgr = ep.port_subdevices(mesh, res)[0]
        with common.self_zeroing():
            parts = fold.shared_parts(mesh, sh, x, st["w13_t"], st["w2s_t"], partial, None)
        desc = ttnn.ProgramDescriptor(kernels=parts["kernels"], semaphores=parts["sems"], cbs=parts["cbs"])
        program = head.mesh_program(mesh, desc)
        if overlap:
            mesh.load_sub_device_manager(mgr)
            try:
                begin()
                ttnn.generic_op(parts["io"], program)
                ep.dispatch(lc, xbuf, routes, res, N)
                end()
            finally:
                mesh.clear_loaded_sub_device_manager()
            programs.free_l1(parts["io"])
            begin()
        else:
            programs.submit((program, parts["io"]))
        point(5, "shared+dispatch" if overlap else "shared")
        programs.submit(ep.build_lists(mesh, lc, grp, pos_t, lo))
        point(6, "lists")
        if debug and os.getenv("LB_DIRTY") == "1":
            # Cover the FK state and rings with nonzero words before the normal zeroing pass.
            size = [8192, 32]
            cores = [xy for group in range(lc.G) for xy in stream.group_cores(sc, group)]
            mem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(common.crs(cores), size, ttnn.ShardOrientation.ROW_MAJOR),
            )
            dirty = ttnn.from_torch(
                torch.full([len(cores) * size[0], size[1]], 0x56789ABC, dtype=torch.int32),
                dtype=ttnn.uint32,
                device=mesh,
                memory_config=mem,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.synchronize_device(mesh)
            print("LB_DIRTY", dirty.buffer_address(), flush=True)
            ttnn.deallocate(dirty)
        rx = ttnn.reshape(xbuf, [xbuf.shape[-2], lc.H])
        b = stream.build_stream_fk(
            mesh, rc, sc, rx, lo["idx"], lo["counts"], st["ws_t"], o, st["tab_t"], st["rtb"], lo["dest"], ep.o_pages(lc)
        )
        common.zero_pending()
        if debug and os.getenv("WS_DBG"):
            ttnn.generic_op(b[1], b[0])
            ttnn.synchronize_device(mesh)
            # build_stream_fk appends the debug tensor only when WS_DBG is set.
            dump = torch.stack([get(b[1][-1], c).reshape(-1, 256).long() for c in range(N)])
            torch.save(dump, os.environ["WS_DBG"] + ".pt")
            # BRISC and NCRISC must agree on total rows and core index.
            budgets = dump[:, :, 12]
            print("LB_DBG", torch.unique(budgets, return_counts=True), dump[:, :, 9].min().item(), flush=True)
            assert budgets.min() > 0
            assert (dump[:, :, 9] == dump[:, :, 144]).all()
            assert (dump[:, :, 10] == dump[:, :, 145]).all()
            assert (dump[:, :, 3] == 0).all()
            programs.free_l1(b[1])
        else:
            programs.submit(b)
        point(7, "experts")
        build = lambda: ep.build_combine(
            mesh, lc, res, lo, o, partial, counters, fence, sides, (hout["w"], lo["rcounts"], y)
        )
        launch_combine(mesh, build, counters, bar, bar_out, axis)
        point(8, "combine")
        end()
        return traces

    chips = [0, N - 1]

    def get(t, c):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[c]).clone()

    run(True, True)
    before = [get(y, c) for c in chips]
    goal = int(os.getenv("LB_SOAK", "0"))
    rotate = os.getenv("LB_ROTATE") == "1"
    if rotate:
        assert goal > 0 and C == 4 and goal % 4 == 0

    def snapshot(name):
        outputs = [get(y, c) for c in range(N)]
        if rotate:
            picks = torch.stack([get(hout["w"], c).reshape(-1, 32)[:T, 16:24].long() for c in range(N)])
            counts = torch.stack([torch.bincount(row.flatten(), minlength=128) for row in picks.split(C)])
            print("LB_LOAD", name, "peak rows", counts.max().item(), "mean", counts.float().mean().item(), flush=True)
        return outputs

    references = [snapshot("original")] if goal else []

    def capture(mark, data=x):
        run(marked=mark, x=data)
        ttnn.synchronize_device(mesh)
        return run(marked=mark, capture=True, x=data)

    def execute(traces, release=False):
        for index, tid in enumerate(traces):
            if index == 1:
                mesh.load_sub_device_manager(mgr)
            try:
                if release:
                    ttnn.release_trace(mesh, tid)
                else:
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            finally:
                if index == 1:
                    mesh.clear_loaded_sub_device_manager()

    mark = capture(True)
    for _ in range(3):
        execute(mark)
    ttnn.synchronize_device(mesh)
    ticks = layer.dram_clock_ticks(clocks[2], 0, 9)
    execute(mark, True)
    if overlap:
        del ticks[4]
    tid = capture(False)
    variants = [tid]
    # Keep the input buffers alive for all replays, including those of earlier captures.
    inputs = [x]
    try:
        metric = ws.timed(mesh, tid, execute)
        if rotate:
            for name, data in rotated_inputs(mesh, h, T):
                inputs.append(data)
                run(x=data)
                ttnn.synchronize_device(mesh)
                reference = snapshot(name)
                # Chip 0 favors the same four experts in both hot cases. Compare full meshes.
                for prev in references:
                    assert any(not torch.equal(a, b) for a, b in zip(reference, prev)), name
                references.append(reference)
                variants.append(capture(False, data))
        # An odd checkpoint interval samples each variant. End on the original for the Torch check.
        if goal:
            interval = 127 if rotate else 512
            for start in range(0, goal, interval):
                stop = min(start + interval, goal)
                for i in range(start + 1, stop + 1):
                    execute(variants[i % len(variants)])
                ttnn.synchronize_device(mesh)
                print("LB_REPLAY", T, stop, layer.chip_aiclks(), flush=True)
                all_before = references[stop % len(variants)]
                for c, previous in enumerate(all_before):
                    assert torch.equal(get(y, c), previous), (T, stop, c)
                print("LB_SOAK_EQUAL", T, stop, len(all_before), flush=True)
    finally:
        for traces in variants:
            execute(traces, True)
        if mgr is not None:
            mesh.remove_sub_device_manager(mgr)
    print(
        "LB_EP_TIME",
        json.dumps(
            dict(
                shared_clusters=sh.NCL,
                overlap=overlap,
                C=C,
                T=T,
                total=T * N,
                sp=lc.SP,
                mcycles=[round((b - a) / 1e6, 4) for a, b in zip(ticks, ticks[1:])],
                **metric,
            )
        ),
        flush=True,
    )
    ref = layer.Ref(lc, st, h)
    checks = []
    for c, prev in zip(chips, before):
        tk = get(hout["w"], c).reshape(-1, 32)[:T]
        top = tk[:, 16:24].long()
        assert top.min() >= 0 and top.max() < 128
        assert (top.sort(1).values.diff(dim=1) > 0).all()
        assert (torch.nn.functional.one_hot(top // 32, 4).sum(1).gt(0).sum(1) <= 2).all()
        tok = torch.linspace(0, T - 1, 64).long()
        xx = h["x"][c, tok].float()
        ids = top[tok]
        gates = tk[tok, :8].contiguous().view(torch.float32)
        scores = (xx @ h["wr"].float()).sigmoid()
        groups = scores.reshape(-1, 4, 32).topk(2).values.sum(2).topk(2).indices
        mask = torch.zeros(len(tok), 4, dtype=torch.bool).scatter_(1, groups, True)
        gold = scores.masked_fill(~mask.repeat_interleave(32, 1), -torch.inf).topk(8).indices
        same = int((gold.sort(1).values == ids.sort(1).values).all(1).sum())
        picked = scores.gather(1, ids)
        gw = picked / picked.sum(1, keepdim=True) * 2.5
        target = ref.shared(xx) + (ref.routed(xx, ids) * gates.unsqueeze(2)).sum(1)
        got = get(y, c)
        pcc = layer.pcc(got[tok].float(), target)
        checks.append(dict(chip=c, exact=same, pcc=pcc, gate=layer.pcc(gates, gw), equal=torch.equal(got, prev)))
    print("LB_EP_CHECK", T, checks, flush=True)
    assert all(q["pcc"] > 0.999 and q["gate"] > 0.999 and q["exact"] >= 58 and q["equal"] for q in checks)


@pytest.mark.parametrize("mesh_device,device_params", [(ws.SHAPE, ws.PARAMS)], indirect=True)
def test_lingbot_ep(mesh_device, device_params, monkeypatch):
    if "LB_EP" not in os.environ:
        pytest.skip("Set LB_EP to tokens per chip")
    torch.set_num_threads(8)
    monkeypatch.setenv("WS_FK", "1")
    monkeypatch.setattr(common, "DEVICE_ZERO", True)
    monkeypatch.setattr(ws, "REPLICAS", "chip")
    monkeypatch.setattr(ws, "STRIPED", False)
    for t in os.environ["LB_EP"].split(","):
        bench(mesh_device, int(t))
