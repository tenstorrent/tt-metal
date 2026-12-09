# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX window v2: the TR cell's TRACE DISCIPLINE on the MOCK device (``idx_cases_v2.tr_run``).  The first silicon window's TR cell died with ``TT_FATAL: Writes are not supported during trace capture``:
``w1_launch`` uploaded its nine input tensors (``ttnn.from_torch(device=...)``) INSIDE ``begin_trace_capture .. end_trace_capture``.  The simulator (DRY) cannot capture a trace, and a mock device has no command
queue, so the real capture calls are replaced here by a capture-aware shim: ``begin_trace_capture`` / ``end_trace_capture`` only flip a flag, ``execute_trace`` / ``release_trace`` are logged, and every host
write / read (``from_torch`` onto a device, ``to_device``, ``copy_host_to_device_tensor``, ``to_torch``, ``from_device``) RAISES while the flag is set (what the real queue does); everything else is the real code
on the mock device (the programs JIT-compile, nothing executes: the mock device returns no data, so the cell's own ``ok`` is not asserted, only the call structure).
Checks: (1) the real ``tr_run(trace=True)`` runs through with no write / read inside the capture, the capture contains exactly ONE launch, two replays follow the capture, the release follows the replays,
no tensor of the captured launch (inputs, output) is deallocated before the release; (2) the guard has teeth: the first-window flow (``w1_launch`` / ``tile_tensor`` inside a capture) raises.
Run: env -u TT_VISIBLE_DEVICES python -m pytest --confcutdir=tests <this file>   (JIT-compiles the K1 and index_tail4 programs: minutes on a cold cache)
"""

import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import idx_cases_v2 as cv

TRACE_ID = 7
HOST_IO = ("from_torch", "to_device", "copy_host_to_device_tensor", "to_torch", "from_device")


class TraceViolation(AssertionError):
    pass


def violation():
    return pytest.raises(TraceViolation)  # allow-pytest.raises: no repo-level fixture under --confcutdir


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def _tensors(x):
    if isinstance(x, (list, tuple)):
        return [t for y in x for t in _tensors(y)]
    if hasattr(x, "deallocate"):
        return [x]
    if hasattr(x, "__dict__"):  # the ``pos`` namespace of index_tail4
        return [t for y in vars(x).values() for t in _tensors(y)]
    return []


@pytest.fixture
def trace(monkeypatch):
    """A capture-aware ttnn: -> the event log (``capturing`` flag, ``events`` list of (name, detail))."""
    log = type("Log", (), {})()
    log.capturing, log.events, log.captured, log.out = False, [], [], []

    def guarded(name):
        real = getattr(ttnn, name)

        def f(*a, **k):
            device_side = name != "from_torch" or k.get("device") is not None
            if log.capturing and device_side:
                raise TraceViolation(f"ttnn.{name} inside a trace capture")
            log.events.append((name, None))
            return real(*a, **k)

        return f

    for name in HOST_IO:
        monkeypatch.setattr(ttnn, name, guarded(name))

    real_dealloc = ttnn.deallocate

    def dealloc(t, *a, **k):
        log.events.append(("deallocate", id(t)))
        return real_dealloc(t, *a, **k)

    def begin(dev, cq_id=0):
        assert not log.capturing, "nested capture"
        log.capturing = True
        log.events.append(("begin", None))
        return TRACE_ID

    def end(dev, tid, cq_id=0):
        assert log.capturing and tid == TRACE_ID
        log.capturing = False
        log.events.append(("end", None))

    def execute(dev, tid, cq_id=0, blocking=True):
        assert (
            not log.capturing and tid == TRACE_ID and ("end", None) in log.events
        ), "replay before / inside the capture"
        log.events.append(("execute", None))

    def release(dev, tid):
        assert not log.capturing and tid == TRACE_ID
        log.events.append(("release", None))

    real_tail4 = cv.qsa_q4.index_tail4

    def tail4(*a, **k):
        log.events.append(("launch", None))
        out = real_tail4(*a, **k)
        if log.capturing:
            log.captured = _tensors([a, list(k.values())])
            log.out = _tensors(out)
        return out

    monkeypatch.setattr(ttnn, "deallocate", dealloc)
    monkeypatch.setattr(ttnn, "begin_trace_capture", begin)
    monkeypatch.setattr(ttnn, "end_trace_capture", end)
    monkeypatch.setattr(ttnn, "execute_trace", execute)
    monkeypatch.setattr(ttnn, "release_trace", release)
    monkeypatch.setattr(cv.qsa_q4, "index_tail4", tail4)
    return log


def test_tr_cell_has_no_host_io_inside_the_capture(mesh, trace):
    cv.tr_run(mesh, trace=True)  # raises TraceViolation on the first-window bug
    names = [n for n, _ in trace.events]
    b, e = names.index("begin"), names.index("end")
    assert names.count("begin") == names.count("end") == 1
    assert names[b + 1 : e] == ["launch"], names[b : e + 1]  # the capture holds exactly one launch, nothing else
    assert names[e + 1 :].count("execute") == 2 and names.index("release") > max(
        i for i, n in enumerate(names) if n == "execute"
    )
    live = {id(t) for t in trace.captured + trace.out}
    assert len(live) >= 10  # the nine staged inputs (+ pos's two), the ring, the pool, the tile vector and the output
    rel = names.index("release")
    # only the window from the capture's begin to the release: an eager-phase tensor freed earlier can leave its id() to a later live tensor (audit V2-A1, a false positive of the first version)
    early = [d for n, d in trace.events[b:rel] if n == "deallocate" and d in live]
    assert not early, "a tensor of the captured launch was deallocated before the trace was released"


def test_the_guard_catches_the_first_window_flow(mesh, trace):
    spec = dict(users=4, rpu=2, tpu=2, phase=1, kind="perm")
    h, _, init, tiles, _, pages = cv.w1_setup(spec, 7)
    pool, ring = cv.up(mesh, init, cv.BF, cv.TILE), cv.up(mesh, h["ring"], cv.BF, cv.TILE)
    tv = cv.tile_tensor(mesh, tiles, pages)
    ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        with violation():
            cv.w1_launch(mesh, h, 4, 2, pool, ring, tv)  # the v1 TR cell: the nine uploads inside the capture
        with violation():
            cv.tile_tensor(mesh, tiles, pages)
        with violation():
            ttnn.copy_host_to_device_tensor(cv.tile_host(tiles, pages), tv)
        with violation():
            ttnn.to_torch(pool)
        assert cv.tile_host(tiles, pages) is not None  # a host-only tensor is not a device write
    finally:
        ttnn.end_trace_capture(mesh, TRACE_ID, cq_id=0)


def test_the_timed_ops_of_the_bw_hot_cells_do_no_host_io_inside_the_capture(mesh, trace):
    """The BW / HOT cells time ``index_score_paged`` (S1), the stock ``indexer_score_dsa`` control and ``ttnn.relu`` (BW-DRAM) through ``bench_util.trace_time`` (real code, capture calls shimmed): the op closures
    take pre-staged tensors only, so the capture holds no upload (the closures of ``idx_probe``: ``time_s1`` / ``stock_control`` / ``bw_extras``).
    """
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import trace_time
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

    pool_pages, heads, lanes, width = 40, 4, 2, 1024
    up = lambda x, dt, lay: ttnn.from_torch(
        x, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )  # noqa: E731
    u32 = lambda x: x.to(torch.int64).to(torch.uint32)  # noqa: E731
    pool = up(torch.randn(pool_pages, 1, 32, 128).bfloat16(), cv.BF, cv.TILE)
    iqr = up(torch.randn(1, heads, 32, 128).bfloat16(), cv.BF, cv.TILE)
    gate = up(torch.full((1, 1, 32, heads), 0.1).bfloat16(), cv.BF, cv.TILE)
    table = up(u32(torch.randint(1, pool_pages, (1, 1, 32, width // 32))), cv.U32, cv.RM)
    valid = up(u32(torch.tensor([[900], [500]])), cv.U32, cv.RM)
    out = up(torch.zeros(lanes, 1, 1, width).bfloat16(), cv.BF, cv.RM)
    bound = up(u32(torch.tensor([[900]])), cv.U32, cv.RM)
    keys = up(torch.randn(1, 1, width, 128).bfloat16(), cv.BF, cv.TILE)
    x = up(torch.zeros(1, 1, 32 * 64, 128).bfloat16(), cv.BF, cv.TILE)
    ckc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    pc = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=64, head_group_size=4)

    def s1():
        qsa_q4.index_score_paged(iqr, gate, pool, table, valid, out, lanes=lanes, row0=0, segments=1, bound=bound)

    def stock():
        return ttnn.experimental.indexer_score_dsa(
            iqr,
            keys,
            gate,
            chunk_start_idx=width - 32,
            compute_kernel_config=ckc,
            program_config=pc,
            seq_shard_axes=[0],
        )

    for fn in (s1, stock, lambda: ttnn.relu(x)):
        trace.events.clear()
        trace_time(
            mesh, fn, reps=2, secs=0.0, min_windows=1, replays=1
        )  # raises TraceViolation on a write / read inside the capture
        names = [n for n, _ in trace.events]
        b, e = names.index("begin"), names.index("end")
        assert b < e and "execute" in names[e:] and names[-1] == "release"
