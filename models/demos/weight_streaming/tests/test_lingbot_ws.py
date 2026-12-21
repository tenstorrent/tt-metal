# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""LingBot-Video 30B-A3B pure weight streaming, synthetic weights, zero gate correction bias."""

import json
import os
import statistics
import threading
import time
from dataclasses import replace

import pytest
import torch
import ttnn

from models.demos.weight_streaming import common, layer
from models.demos.weight_streaming.config import LayerConfig, chip_stream, ring_stream, torus_stream
from models.demos.weight_streaming.tests.test_layer import GALAXY, QB_RING

QB = os.getenv("LB_MESH", "qb") == "qb"
SHAPE = (1, 4) if QB else (8, 4)
REPLICAS = os.getenv("LB_REPLICAS", "")
STRIPED = os.getenv("LB_STRIPE", "0" if QB or REPLICAS else "1") == "1"
PARAMS = dict(QB_RING if QB else GALAXY, trace_region_size=64 << 20)


def stream_config(mesh, bits):
    local = mesh.get_num_devices() == 1 or REPLICAS == "chip"
    if QB or REPLICAS:
        sc = replace(chip_stream() if local else ring_stream(4), replicas=REPLICAS)
        if mesh.compute_with_storage_grid_size().x == 11:
            sc = replace(
                sc,
                origins=((0, 0), (0, 5), (6, 0), (6, 5)),
                mux_cols=(5, 5, 5, 5),
                mux_rows=((1, 3), (6, 8), (3, 1), (8, 6)),
            )
    else:
        sc = torus_stream(SHAPE)
    if STRIPED:
        assert mesh.get_num_devices() > 1
        sc = replace(sc, NL=1, oneway=True, striped=True, slots="d0,d0,any,any")
        if QB:
            sc = replace(sc, origins=sc.origins[:2], mux_cols=(5, 5), mux_rows=((1, 3), (6, 8)))
    if bits == 8:
        sc = replace(sc, oneway=True, CHT=8, slots="any,any" if local else "d0,any", keep=0, sched_c=14)
    else:
        sc = replace(sc, CHT=16)
    return replace(sc, **json.loads(os.getenv("WS_SC", "{}")))


def timed(mesh, tid, execute=None):
    def replay(n):
        for _ in range(n):
            if execute is None:
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            else:
                execute(tid)
        ttnn.synchronize_device(mesh)

    samples = []
    done = threading.Event()

    def monitor():
        while not done.is_set():
            samples.append((time.perf_counter_ns(), layer.chip_aiclks()))
            done.wait(0.002)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    wall, clocks = [], []
    try:
        replay(4)
        for _ in range(3):
            t = time.perf_counter_ns()
            replay(8)
            end = time.perf_counter_ns()
            wall.append((end - t) / 8e6)
            clocks.append(statistics.median([c for ts, a in samples if t <= ts <= end for c in a] or [0]))
    finally:
        done.set()
        th.join()
    return dict(ms=statistics.median(wall), mhz=statistics.median(clocks), blocks=wall, clocks=clocks)


def bench(mesh, T, bits):
    n = mesh.get_num_devices()
    chips = sorted({0, n - 1})
    lc = LayerConfig(
        G=2 if QB and STRIPED else 4,
        T=T,
        H=2048,
        I=768,
        nexp=128,
        K=8,
        IS=768,
        score="sigmoid",
        route_scale=2.5,
        lingbot_groups=True,
        matched=True,
        side_rows=os.getenv("WS_SIDE", "0") == "1",
        w_dt=ttnn.bfloat4_b if bits == 4 else ttnn.bfloat8_b,
    )
    sc = stream_config(mesh, bits)
    st, h = layer.make_layer(mesh, lc, sc)
    print("LB_CONFIG", T, bits, st["rlc"], flush=True)
    ref = layer.Ref(lc, st, h)

    def snap():
        return [ttnn.to_torch(ttnn.get_device_tensors(st["y_t"])[c]).clone() for c in chips]

    clocks = layer.dram_clocks(mesh, 4)
    layer.layer_programs(mesh, lc, st, clocks=clocks)
    ttnn.synchronize_device(mesh)
    # Phase markers only in the diagnostic trace, after JIT compilation.
    mark = ttnn.begin_trace_capture(mesh, cq_id=0)
    layer.layer_programs(mesh, lc, st, clocks=clocks)
    ttnn.end_trace_capture(mesh, mark, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh, mark, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    ticks = layer.dram_clock_ticks(clocks[2], 0, 4)
    ttnn.release_trace(mesh, mark)
    before = snap()
    hd = layer.layer_programs(mesh, lc, st)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    hd = layer.layer_programs(mesh, lc, st)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        metric = timed(mesh, tid)
        layer.check_counts(hd)
        assert all(torch.equal(a, b) for a, b in zip(before, snap()))
        checks = [layer.check_chip(lc, ref, c, hd, st, 64, "ws", full=True)[0] for c in chips]
        for r in checks:
            assert r["counts"] and r["lists"] and r["dests"] and min(r["y_pcc"], r["w_pcc"], r["rows_pcc"]) > 0.999, r
        print(
            "LB_WS",
            json.dumps(
                dict(
                    chips=n,
                    slots=st["rlc"].slots,
                    owned=len(st["rtb"]["own"][0]),
                    replicas=REPLICAS,
                    groups=lc.G,
                    striped=STRIPED,
                    T=T,
                    total=n * T,
                    bits=bits,
                    device_mcycles=[(b - a) / 1e6 for a, b in zip(ticks, ticks[1:])],
                    pcc=min(r["y_pcc"] for r in checks),
                    top=[r["same_topk"] for r in checks],
                    **metric,
                )
            ),
            flush=True,
        )
    finally:
        ttnn.release_trace(mesh, tid)


@pytest.mark.parametrize("mesh_device,device_params", [(SHAPE, PARAMS)], indirect=True)
def test_lingbot_ws(mesh_device, device_params, monkeypatch):
    if "LB_WS" not in os.environ:
        pytest.skip("Set LB_WS to a comma-separated list of tokens per chip")
    torch.set_num_threads(8)
    monkeypatch.setenv("WS_FK", "1")
    monkeypatch.setattr(common, "DEVICE_ZERO", True)
    if os.getenv("LB_LOCAL") == "1":
        mesh_device = mesh_device.create_submesh(ttnn.MeshShape(1, 1), offset=ttnn.MeshCoordinate(0, 0))
    for T in map(int, os.environ["LB_WS"].split(",")):
        bench(mesh_device, T, int(os.getenv("LB_BITS", "4")))
