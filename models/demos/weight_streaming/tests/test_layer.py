# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The weight-streaming layer (layer.py) on its two meshes:

- the QuietBox (4 chips as a 1 x 4 X torus; TT_MESH_GRAPH_DESC_PATH a 1 x 4 RING descriptor, 2 links a pair): one-way
  lanes, G 4 (WS_QB_LANES=bidir: bidirectional, G 2);
- the Galaxy (8 x 4, FABRIC_2D_TORUS_XY).

Eager runs check every phase against torch and report per-phase device times; traced runs replay the whole layer and
compare it bit for bit with the eager one; soaks replay it WS_SOAK_ITERS times; test_layer_qb_perf times both QuietBox
lane kinds in one device open. Environment: WS_WDT=bfp8 (bfp8 routed weights: config.bfp8_stream, one-way lanes only),
WS_FID=lofi / hifi2 / hifi4 (the stream's math fidelity; default LoFi for bfp4, HiFi2 for bfp8), WS_SIDE=1
(LayerConfig.side_rows: result rows on the DRAM banks of their lane's chip half), WS_MM=0 / 1 / 2 (StreamConfig.matmul:
matmul_block a K step / matmul_block_k / with the row MOP), WS_OVERLAP=1 (StreamConfig.overlap), WS_PERF=1 (timing only), WS_WARM / WS_MEAS (layers
or replays), WS_TOKENS (tokens a chip checked), WS_CHIPS (chips checked), WS_T (tokens a chip), WS_HASH=1 (the outputs'
hashes logged), WS_CHECK=0 / full (eager runs: timing only / every list entry and output row), WS_CAPTURE=<path> (every kernel's build and
every program's runtime args, CBs and semaphores appended to <path>.kernels / <path>.programs as JSON lines: the
cleanup's no-change check). On this repo's device tests use ./scripts/run_safe_pytest.sh."""

import json
import os
from dataclasses import replace

import pytest

import ttnn
from models.demos.weight_streaming.config import (
    PAYLOAD,
    LayerConfig,
    bfp8_stream,
    chip_stream,
    group_config,
    ring_stream,
    torus_stream,
)
from models.demos.weight_streaming.layer import run_layer, run_soak, run_trace
from models.demos.weight_streaming.schedule import make_tables, replay, slot_packets, slot_types
from models.demos.weight_streaming.tests.queue_model import overlap_rule, table_replay

WARM = int(os.environ.get("WS_WARM", "20"))
MEAS = int(os.environ.get("WS_MEAS", "5"))
TOKENS = int(os.environ.get("WS_TOKENS", "64"))
HASH = os.environ.get("WS_HASH", "0") == "1"  # (the outputs' hashes: 128 tokens' rows a chip; full: every row)
# WS_CHECK: 1 (default) the torch checks on WS_TOKENS tokens a checked chip, 0 timing only, full also every list entry
# (and with WS_HASH every output row hashed); WS_PERF=1 timing only (as WS_CHECK=0, no hashes)
CHECK = os.environ.get("WS_CHECK", "1") != "0"
FULL = os.environ.get("WS_CHECK") == "full"
PERF = os.environ.get("WS_PERF", "0") == "1"
TRACE_REGION = 64 << 20
W8 = os.environ.get("WS_WDT", "bfp4") == "bfp8"
_FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
FID = _FID[os.environ["WS_FID"]] if os.environ.get("WS_FID") else None
SIDE = os.environ.get("WS_SIDE") == "1"


def _router_cfg(payload):
    c = ttnn._ttnn.fabric.FabricRouterConfig()
    c.max_packet_payload_size_bytes = payload
    return c


# (the stream's weight packets: 20 bfp4 tiles = 11.5 KB, 10 bfp8 tiles = 10.6 KB; the router's payload 15232 B)
GALAXY = {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "fabric_router_config": _router_cfg(PAYLOAD)}
QB_RING = {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_X, "fabric_router_config": _router_cfg(PAYLOAD)}


def _chips(default):
    """The checked chips (none with WS_CHECK=0)."""
    return [int(c) for c in os.environ.get("WS_CHIPS", default).split(",")] if CHECK and not PERF else []


def _assert_ok(res):
    """Every checked chip's head exact and its routed rows and y against torch (nothing with WS_CHECK=0)."""
    assert all(r["counts"] and r["lists"] is not False and r["dests"] for r in res)
    assert not res or (min(r["y_pcc"] for r in res) > 0.999 and min(r["rows_pcc"] for r in res) > 0.999)


def _ovr(obj, var):
    """obj with the fields of the JSON object in env var (scratch sweeps: WS_LC for the LayerConfig, WS_SC for the
    StreamConfig, e.g. WS_LC='{"dn_lag":5,"NS":7}')."""
    import dataclasses

    return dataclasses.replace(obj, **json.loads(os.environ[var])) if os.environ.get(var) else obj


def _layer(G=4):
    w_dt = ttnn.bfloat8_b if W8 else ttnn.bfloat4_b
    return _ovr(
        LayerConfig(
            T=int(os.environ.get("WS_T", "31250")),
            G=G,
            nexp=int(os.environ.get("WS_NEXP", "640")),
            w_dt=w_dt,
            fidelity=FID,
            side_rows=SIDE,
        ),
        "WS_LC",
    )


def _weights(sc):
    """sc for the run's weights (WS_WDT=bfp8: bfp8_stream), WS_SC's fields and stream knobs (WS_MM, WS_OVERLAP)."""
    sc = _ovr(bfp8_stream(sc) if W8 else sc, "WS_SC")
    mm = int(os.environ.get("WS_MM", sc.matmul))
    ovl = os.environ.get("WS_OVERLAP", "1" if sc.overlap else "0") == "1"
    return replace(sc, matmul=mm, overlap=ovl)


def _torus():
    """The Galaxy's stream: two-way lanes, or one-way (WS_ONEWAY=1; the default with bfp8 weights, WS_ONEWAY=0 their
    two-way lanes: config.bfp8_stream)."""
    return torus_stream((8, 4), oneway=os.environ.get("WS_ONEWAY", "1" if W8 else "0") == "1")


def _sweep():
    """WS_SWEEP "name:k=v,k=v|name:..." (StreamConfig fields that keep the tables: matmul, overlap, ...) as
    [(name, {field: int})]; WS_SWEEP_REPS repeats the list."""
    out = []
    for item in filter(None, os.environ.get("WS_SWEEP", "").split("|")):
        name, _, kv = item.partition(":")
        out.append((name, {k: int(v) for k, v in (x.split("=", 1) for x in filter(None, kv.split(",")))}))
    assert out, "WS_SWEEP is empty"
    return out * int(os.environ.get("WS_SWEEP_REPS", "1"))


def _qb():
    """(LayerConfig, StreamConfig) on the QuietBox ring: one-way lanes (G 4) or, WS_QB_LANES=bidir, bidirectional (G 2)."""
    bidir = os.environ.get("WS_QB_LANES", "oneway") == "bidir"
    return _layer(2 if bidir else 4), _weights(ring_stream(4, oneway=not bidir))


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


@pytest.mark.parametrize(
    "shape, w8", [((8, 4), False), ((1, 4), False), ((1, 4), True)], ids=["galaxy", "qb", "qb-bfp8"]
)
def test_schedule(shape, w8):
    """The stream's schedule on the mesh: tables built, every expert computed once a chip, and the schedule replayed
    with random step costs to its end (no deadlock)."""
    lc = torus_stream(shape) if shape[0] >= 3 else ring_stream(shape[1])
    lc = bfp8_stream(lc) if w8 else lc
    cfg = group_config(640, 4, 31250, ttnn.bfloat8_b if w8 else ttnn.bfloat4_b)
    T = make_tables(shape, cfg, lc)
    assert T["tabs"].shape[:2] == (shape[0] * shape[1], 4)
    GU, P = slot_packets(cfg, lc)
    model = dict(P=P, GU=GU, C=lc.sched_c, keep=lc.keep, types=slot_types(lc.slots), oneway=lc.oneway)
    for seed in range(3):
        ok, _ = replay(len(T["sch"]["order"]), T["E"], T["sch"], seed=seed, **model)
        assert ok, f"schedule replay {seed} deadlocked"


@pytest.mark.parametrize(
    "shape, oneway, w8",
    [((8, 4), False, False), ((1, 4), True, False), ((1, 4), False, False), ((1, 4), True, True)],
    ids=["galaxy", "qb", "qb-bidir", "qb-bfp8"],
)
def test_schedule_overlap(shape, oneway, w8):
    """The tables driven by the queue model (tests/queue_model.py) with random step costs and fabric delays, with and
    without StreamConfig.overlap's rule, every group: every chip computes every expert (no deadlock)."""
    lc = torus_stream(shape) if shape[0] >= 3 else ring_stream(shape[1], oneway=oneway)
    lc = bfp8_stream(lc) if w8 else lc
    G = 4 if shape[0] >= 3 or oneway else 2
    cfg = group_config(640, G, 31250, ttnn.bfloat8_b if w8 else ttnn.bfloat4_b)
    T = make_tables(shape, cfg, lc)
    GU, P = slot_packets(cfg, lc)
    N = len(T["sch"]["order"])
    for g in range(G):
        for rule in (None, overlap_rule(T, g)):
            for seed in range(3):
                for prob, delay in ((0.5, 6), (0.3, 12)):
                    ok = table_replay(T, N, GU, P, seed=seed, prob=prob, delay=delay, overlap=rule, g=g)
                    assert ok, f"group {g} overlap {rule is not None} seed {seed} ({prob}, {delay}) deadlocked"


# ---------------------------------------------------------------- the QuietBox (1 x 4 ring)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [QB_RING], indirect=True)
def test_layer_qb(mesh_device):
    lc, sc = _qb()
    tag = f"qb G {lc.G} e{lc.nexp} T {lc.T}"
    res = run_layer(mesh_device, lc, sc, tag, _chips("0,3"), TOKENS, WARM, MEAS, HASH and not PERF, FULL)
    _assert_ok(res)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [QB_RING], indirect=True)
def test_layer_qb_perf(mesh_device):
    """Timing only, both lane kinds in one device open: one-way G 4, then bidirectional G 2 (bfp4 weights only);
    WS_WARM / WS_MEAS default 2 / 3."""
    warm, meas = int(os.environ.get("WS_WARM", "2")), int(os.environ.get("WS_MEAS", "3"))
    for bidir in (False,) if W8 else (False, True):
        lc = _layer(2 if bidir else 4)
        sc = _weights(ring_stream(4, oneway=not bidir))
        tag = f"perf qb G {lc.G} e{lc.nexp} T {lc.T}" + (" bfp8" if W8 else "")
        run_layer(mesh_device, lc, sc, tag, [], 0, warm, meas)


# ---------------------------------------------------------------- one chip (config.chip_stream: no fabric)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_layer_chip(mesh_device):
    """The layer on one chip: every expert the chip's own, its weights read from DRAM by its group (4 x 25 cores, the
    12 x 10 grid: TT_METAL_SLOW_DISPATCH_MODE=1 on p300c). WS_NEXP experts (default 640), WS_T tokens; checked like
    test_layer_qb."""
    lc, sc = _layer(4), _weights(chip_stream())
    tag = f"chip G {lc.G} e{lc.nexp} T {lc.T}"
    res = run_layer(mesh_device, lc, sc, tag, _chips("0"), TOKENS, WARM, MEAS, HASH and not PERF, FULL)
    _assert_ok(res)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [QB_RING], indirect=True)
def test_layer_qb_sweep(mesh_device):
    """The QuietBox layer (eager: the stream's 12 x 10 grid needs slow dispatch on p300c, so no traces) for every
    WS_SWEEP variant of the stream in one device open; timing only unless WS_CHIPS / WS_CHECK ask for checks."""
    from models.demos.weight_streaming.layer import make_layer

    lc, base = _qb()
    prepared = make_layer(mesh_device, lc, base)
    warm, meas = int(os.environ.get("WS_WARM", "2")), int(os.environ.get("WS_MEAS", "3"))
    for name, kv in _sweep():
        sc = replace(base, **kv)
        run_layer(
            mesh_device,
            lc,
            sc,
            f"qb sweep {name} G {lc.G}",
            _chips("") if os.environ.get("WS_CHIPS") else [],
            TOKENS,
            warm,
            meas,
            prepared=prepared,
        )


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
    tag = f"galaxy e{lc.nexp} T {lc.T}"
    sc = _weights(_torus())
    res = run_layer(mesh_device, lc, sc, tag, _chips("0,31"), TOKENS, WARM, MEAS, HASH and not PERF, FULL)
    _assert_ok(res)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(GALAXY, trace_region_size=TRACE_REGION)], indirect=True)
def test_layer_trace_galaxy(mesh_device):
    lc = _layer()
    run_trace(
        mesh_device,
        lc,
        _weights(_torus()),
        f"trace galaxy e{lc.nexp} T {lc.T}",
        _chips("0,31"),
        TOKENS,
        WARM,
        MEAS,
    )


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [GALAXY], indirect=True)
def test_layer_galaxy_sweep(mesh_device):
    """The Galaxy layer eagerly (as test_layer_qb_perf: timing only, WS_WARM / WS_MEAS default 2 / 3, per-phase device
    times) for every WS_SWEEP variant of the stream in one device open: the layer built once, the stream's config
    swapped a variant. Checks only with WS_CHIPS."""
    from models.demos.weight_streaming.layer import make_layer

    lc = _layer()
    base = _weights(_torus())
    prepared = make_layer(mesh_device, lc, base)
    warm, meas = int(os.environ.get("WS_WARM", "2")), int(os.environ.get("WS_MEAS", "3"))
    chips = _chips("0,31") if os.environ.get("WS_CHIPS") else []
    for name, kv in _sweep():
        res = run_layer(
            mesh_device,
            lc,
            replace(base, **kv),
            f"galaxy sweep {name}" + (" side" if lc.side_rows else ""),
            chips,
            TOKENS,
            warm,
            meas,
            prepared=prepared,
        )
        _assert_ok(res)


def _hot():
    """WS_HOT "name:chip/expert/rows+chip/expert/rows|name:..." (layer.hot_routing; an empty list: the uniform
    routing) as [(name, ((chip, expert, rows), ...))]."""
    out = []
    for item in filter(None, os.environ.get("WS_HOT", "").split("|")):
        name, _, spec = item.partition(":")
        out.append((name, tuple(tuple(int(v) for v in h.split("/")) for h in filter(None, spec.split("+")))))
    assert out, "WS_HOT is empty"
    return out


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [GALAXY], indirect=True)
def test_layer_galaxy_hot(mesh_device):
    """Uneven experts: the Galaxy layer eagerly (as test_layer_galaxy_sweep: timing only unless WS_CHIPS) for every
    WS_HOT routing - chosen experts given many rows on chosen chips, in one device open - with device times on every
    chip. WS_HOT_OUT: a directory that gets a file a routing (its measured layers' per-chip stream ms, the routed rows
    a chip and expert, and with WS_XSTAMP=1 the last layer's expert start stamps)."""
    import torch

    from models.demos.weight_streaming.layer import hot_routing, make_layer, set_routing

    lc = _layer()
    sc = _weights(_torus())
    prepared = make_layer(mesh_device, lc, sc)
    st, host = prepared
    x0, wr0 = host["x"], host["wr"]
    warm, meas = int(os.environ.get("WS_WARM", "2")), int(os.environ.get("WS_MEAS", "3"))
    chips = _chips("0,31") if os.environ.get("WS_CHIPS") else []
    out = os.environ.get("WS_HOT_OUT")
    for name, hot in _hot():
        set_routing(mesh_device, st, host, *hot_routing(lc, x0, wr0, hot))
        st.pop("xstarts", None)
        res = run_layer(
            mesh_device, lc, sc, f"galaxy hot {name}", chips, TOKENS, warm, meas, prepared=prepared, span_all=True
        )
        _assert_ok(res)
        if out:
            os.makedirs(out, exist_ok=True)
            rec = dict(hot=hot, clk=st["clk"], counts=st["counts_M"], xstarts=st.get("xstarts"))
            rec["dev"] = [r[1] for r in st["span_rows"]]
            torch.save(rec, os.path.join(out, f"{name}.pt"))


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(GALAXY, trace_region_size=TRACE_REGION)], indirect=True)
def test_layer_trace_galaxy_sweep(mesh_device):
    """test_layer_trace_galaxy for every WS_SWEEP variant of the stream in one device open: the layer (weights, tokens,
    tables) built once, the stream's config swapped a variant. A variant whose checks fail is logged and the sweep goes
    on; the test fails at the end if any did."""
    from loguru import logger

    from models.demos.weight_streaming.layer import make_layer

    lc = _layer()
    base = _weights(_torus())
    prepared = make_layer(mesh_device, lc, base)
    failed = []
    for name, kv in _sweep():
        try:
            run_trace(
                mesh_device,
                lc,
                replace(base, **kv),
                f"trace galaxy sweep {name}",
                _chips("0,31"),
                TOKENS,
                WARM,
                MEAS,
                prepared=prepared,
            )
        except AssertionError as e:
            logger.error(f"WSY sweep {name}: {e}")
            failed.append(name)
    assert not failed, failed


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(GALAXY, trace_region_size=TRACE_REGION)], indirect=True)
def test_layer_soak_galaxy(mesh_device):
    lc = _layer()
    iters, every = int(os.environ.get("WS_SOAK_ITERS", "10000")), int(os.environ.get("WS_SOAK_CHECK", "500"))
    run_soak(mesh_device, lc, _weights(_torus()), "soak galaxy", _chips("0,31"), iters, every, WARM)
