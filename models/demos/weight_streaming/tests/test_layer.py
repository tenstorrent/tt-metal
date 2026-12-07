# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The weight-streaming layer (layer.py) on its three meshes:

- one chip (the proxy: no fabric, every expert the chip's own; on a multi-chip box TT_VISIBLE_DEVICES and a 1 x 1
  mesh graph descriptor in TT_MESH_GRAPH_DESC_PATH);
- the QuietBox (4 chips as a 1 x 4 X torus; TT_MESH_GRAPH_DESC_PATH a 1 x 4 RING descriptor, 2 links a pair): one-way
  lanes, G 4 (WS_QB_LANES=bidir: bidirectional, G 2);
- the Galaxy (8 x 4, FABRIC_2D_TORUS_XY).

Eager runs check every phase against torch and report per-phase device times; traced runs replay the whole layer and
compare it bit for bit with the eager one; soaks replay it WS_SOAK_ITERS times. Environment: WS_WARM / WS_MEAS (layers
or replays), WS_TOKENS (tokens a chip checked), WS_CHIPS (chips checked), WS_T (tokens a chip), WS_HASH=1 (the outputs'
hashes logged), WS_CHECK=0 (eager runs: timing only, no torch checks), WS_CAPTURE=<path> (every kernel's build and
every program's runtime args, CBs and semaphores appended to <path>.kernels / <path>.programs as JSON lines: the
cleanup's no-change check). On this repo's device tests use ./scripts/run_safe_pytest.sh."""

import json
import os

import pytest

import ttnn
from models.demos.weight_streaming.config import LayerConfig, group_config, proxy_stream, ring_stream, torus_stream
from models.demos.weight_streaming.layer import run_layer, run_soak, run_trace
from models.demos.weight_streaming.schedule import make_tables, replay, slot_packets, slot_types

WARM = int(os.environ.get("WS_WARM", "20"))
MEAS = int(os.environ.get("WS_MEAS", "5"))
TOKENS = int(os.environ.get("WS_TOKENS", "64"))
HASH = os.environ.get("WS_HASH", "0") == "1"
CHECK = os.environ.get("WS_CHECK", "1") != "0"  # (WS_CHECK=0: timing only, no torch checks - eager layers)
TRACE_REGION = 64 << 20


def _router_cfg(payload):
    c = ttnn._ttnn.fabric.FabricRouterConfig()
    c.max_packet_payload_size_bytes = payload
    return c


# (the stream's weight packets: 24 bfp4 tiles = 13.8 KB; the router's payload 15232 B)
GALAXY = {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "fabric_router_config": _router_cfg(15232)}
QB_RING = {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_X, "fabric_router_config": _router_cfg(15232)}


def _chips(default):
    """The checked chips (none with WS_CHECK=0)."""
    return [int(c) for c in os.environ.get("WS_CHIPS", default).split(",")] if CHECK else []


def _assert_ok(res):
    """Every checked chip's head exact and its routed rows and y against torch (nothing with WS_CHECK=0)."""
    assert all(r["counts"] and r["lists"] and r["dests"] for r in res)
    assert not res or (min(r["y_pcc"] for r in res) > 0.999 and min(r["rows_pcc"] for r in res) > 0.999)


def _layer(G=4):
    return LayerConfig(T=int(os.environ.get("WS_T", "31250")), G=G)


def _qb():
    """(LayerConfig, StreamConfig) on the QuietBox ring: one-way lanes (G 4) or, WS_QB_LANES=bidir, bidirectional (G 2)."""
    bidir = os.environ.get("WS_QB_LANES", "oneway") == "bidir"
    return _layer(2 if bidir else 4), ring_stream(4, oneway=not bidir)


# ---------------------------------------------------------------- the no-change capture (WS_CAPTURE)

if os.environ.get("WS_CAPTURE"):
    _KD = ttnn.KernelDescriptor

    def _captured_kd(*a, **kw):
        with open(os.environ["WS_CAPTURE"] + ".kernels", "a") as f:
            f.write(
                json.dumps(
                    dict(
                        src=os.path.basename(str(kw.get("kernel_source", ""))),
                        defines=sorted([list(map(str, d)) for d in kw.get("defines", [])]),
                        ct=[int(v) for v in kw.get("compile_time_args", [])],
                    )
                )
                + "\n"
            )
        return _KD(*a, **kw)

    def _cores(crs):
        return [
            (x, y) for r in crs.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
        ]

    class _CapturedMPD(ttnn.MeshProgramDescriptor):
        def __setitem__(self, rng, p):
            prog = dict(
                chips=str(rng),
                kernels=[
                    dict(
                        src=os.path.basename(str(k.kernel_source)),
                        rt={f"{x},{y}": [int(v) for v in k.runtime_args[x][y]] for x, y in _cores(k.core_ranges)},
                        crt=[int(v) for v in k.common_runtime_args],
                    )
                    for k in p.kernels
                ],
                cbs=[
                    dict(
                        cores=_cores(c.core_ranges),
                        size=int(c.total_size),
                        addr=int(c.buffer_address()) if c.has_buffer() else None,
                        fmts=[
                            (int(f.buffer_index), int(f.page_size), int(f.data_format_as_uint8))
                            for f in c.format_descriptors
                        ],
                    )
                    for c in p.cbs
                ],
                sems=[dict(id=int(s.id), init=int(s.initial_value), cores=_cores(s.core_ranges)) for s in p.semaphores],
            )
            with open(os.environ["WS_CAPTURE"] + ".programs", "a") as f:
                f.write(json.dumps(prog) + "\n")
            super().__setitem__(rng, p)

    ttnn.KernelDescriptor = _captured_kd
    ttnn.MeshProgramDescriptor = _CapturedMPD


# ---------------------------------------------------------------- host only


@pytest.mark.parametrize("shape", [(8, 4), (1, 4)], ids=["galaxy", "qb"])
def test_schedule(shape):
    """The stream's schedule on the mesh: tables built, every expert computed once a chip, and the schedule replayed
    with random step costs to its end (no deadlock)."""
    lc = torus_stream(shape) if shape[0] >= 3 else ring_stream(shape[1])
    cfg = group_config(640, 4, 31250)
    T = make_tables(shape, cfg, lc)
    assert T["tabs"].shape[:2] == (shape[0] * shape[1], 4)
    GU, P = slot_packets(cfg, lc)
    model = dict(P=P, GU=GU, C=lc.sched_c, keep=lc.keep, types=slot_types(lc.slots), oneway=lc.oneway)
    for seed in range(3):
        ok, _ = replay(len(T["sch"]["order"]), T["E"], T["sch"], seed=seed, **model)
        assert ok, f"schedule replay {seed} deadlocked"


# ---------------------------------------------------------------- one chip (the proxy)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_layer_chip(mesh_device):
    lc = _layer(int(os.environ.get("WS_G", "4")))
    res = run_layer(
        mesh_device, lc, proxy_stream(lc.G), f"chip e{lc.nexp} T {lc.T}", _chips("0"), TOKENS, WARM, MEAS, HASH
    )
    _assert_ok(res)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
def test_layer_trace_chip(mesh_device):
    lc = _layer()
    run_trace(mesh_device, lc, proxy_stream(lc.G), f"trace chip e{lc.nexp} T {lc.T}", [0], TOKENS, WARM, MEAS)


# ---------------------------------------------------------------- the QuietBox (1 x 4 ring)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [QB_RING], indirect=True)
def test_layer_qb(mesh_device):
    lc, sc = _qb()
    res = run_layer(mesh_device, lc, sc, f"qb G {lc.G} e{lc.nexp} T {lc.T}", _chips("0,3"), TOKENS, WARM, MEAS, HASH)
    _assert_ok(res)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(QB_RING, trace_region_size=TRACE_REGION)], indirect=True)
def test_layer_trace_qb(mesh_device):
    lc, sc = _qb()
    run_trace(mesh_device, lc, sc, f"trace qb G {lc.G} e{lc.nexp} T {lc.T}", _chips("0,3"), TOKENS, WARM, MEAS)


# ---------------------------------------------------------------- the Galaxy (8 x 4 torus)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [GALAXY], indirect=True)
def test_layer_galaxy(mesh_device):
    lc = _layer()
    res = run_layer(
        mesh_device, lc, torus_stream((8, 4)), f"galaxy e{lc.nexp} T {lc.T}", _chips("0,31"), TOKENS, WARM, MEAS, HASH
    )
    _assert_ok(res)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(GALAXY, trace_region_size=TRACE_REGION)], indirect=True)
def test_layer_trace_galaxy(mesh_device):
    lc = _layer()
    run_trace(
        mesh_device, lc, torus_stream((8, 4)), f"trace galaxy e{lc.nexp} T {lc.T}", _chips("0,31"), TOKENS, WARM, MEAS
    )


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(GALAXY, trace_region_size=TRACE_REGION)], indirect=True)
def test_layer_soak_galaxy(mesh_device):
    lc = _layer()
    iters, every = int(os.environ.get("WS_SOAK_ITERS", "10000")), int(os.environ.get("WS_SOAK_CHECK", "500"))
    run_soak(mesh_device, lc, torus_stream((8, 4)), "soak galaxy", _chips("0,31"), iters, every, WARM)
