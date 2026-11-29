# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The merged hyper-connection read (QWEN38_HC_READ_V2, tt/fused/hc_read.py read_v2_program, Task 137) on the host.

No device: the program descriptors of the merged read and of today's two programs (read_a_program + read_b_program)
are built from fake addresses and NoC coordinates and checked against what the kernels read (named args, runtime-arg
positions, accessor args, CBs, semaphores, multicast rectangles), the L1 budget on the Galaxy decode grid, the dispatch
(HyperConnection, DecodeBoundary). Then the read's data flow is emulated in torch
from each program's runtime args (which worker's partial lands in which slot of which reducer, which root writes which
act tile, which worker sums which stream's gated tile): the merged read's reduction trees are today's, so the emulated
results are bit for bit equal, and a changed sum order is caught (it changes the fp32 di)."""

import re
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import boundary_reference as ref
from models.demos.qwen38_flash_next.tt import hyper_connection as hc_module
from models.demos.qwen38_flash_next.tt.fused import boundary as bd
from models.demos.qwen38_flash_next.tt.fused import hc_read
from models.demos.qwen38_flash_next.tt.fused import program as fp

STREAMS, HIDDEN_TILES, USERS = 4, 80, 4
DI_TILES = 11  # Flash-Next: 320 low-rank columns + one inject tile
# The Galaxy chips' compute_with_storage_grid_size in our runs (research/HW.md): room for 4 di reducer groups.
GRID = ttnn.CoreCoord(13, 10)
TPC = hc_read.TILES_PER_WORKER
TILE = ttnn.TILE_SIZE
NUM_SEMAPHORES = 16  # tt_metal/impl/buffers/semaphore.hpp
A_NAMES = ("h", "scale", "w_di", "xn", "act", "gains", "y", "write_gains", "h_out")
V2_NAMES = ("h", "scale", "w_di", "w_up", "x", "gains", "y", "write_gains", "h_out")
B_NAMES = ("act", "w_up", "xn", "x")
DSUM_WRITER_ARGS = 8  # dsum_writer.cpp: 0..7, then (fuse_gate) the workers' rectangles and the collector args
GATE_WRITER_ARGS = 6  # norm_writer.cpp's gate block: x addr, first x tile, is owner, stream, owner NoC x, y
KERNEL_DIR = fp.REPO_ROOT / fp.KERNEL_ROOT / hc_read.NAME


def _io(names):
    return hc_read.ReadAIO(
        addresses={n: 0x10000 * (i + 1) for i, n in enumerate(names)},
        accessors={n: [100 + i] for i, n in enumerate(names)},
    )


def _contiguous_noc(core):
    """A fake NoC map whose worker block is one rectangle."""
    return core.x + 1, core.y + 16


def _gap_noc(core):
    """A fake NoC map with two non-worker NoC columns after logical column 6 (as Blackhole's)."""
    return core.x + 1 + (2 if core.x >= 7 else 0), core.y + 2


def _v2(
    write=False, block_dtype=ttnn.bfloat16, inject=True, noc_xy=_contiguous_noc, streams=STREAMS, hidden=HIDDEN_TILES
):
    ndi = DI_TILES if inject else DI_TILES - 1
    io = _io(V2_NAMES)
    return hc_read.read_v2_program(GRID, noc_xy, streams, hidden, ndi, 1e-6, inject, io, write, block_dtype)


def _a(
    write=False, block_dtype=ttnn.bfloat16, inject=True, noc_xy=_contiguous_noc, streams=STREAMS, hidden=HIDDEN_TILES
):
    ndi = DI_TILES if inject else DI_TILES - 1
    io = _io(A_NAMES)
    return hc_read.read_a_program(GRID, noc_xy, streams, hidden, ndi, 1e-6, inject, io, write, block_dtype)


def _b(noc_xy=_contiguous_noc, streams=STREAMS, hidden=HIDDEN_TILES):
    nlr = DI_TILES - 1
    return hc_read.read_b_program(GRID, noc_xy, streams, hidden, nlr, _io(B_NAMES))


def _args(kernel, core):
    return list(kernel.runtime_args[core.x][core.y])


def _named(kernel):
    return dict(kernel.named_compile_time_args)


def _named_read(path):
    source = path.read_text()
    wanted = set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', source))
    for header in re.findall(r'#include "(\w+\.h)"', source):
        if (path.parent / header).is_file():
            wanted |= _named_read(path.parent / header)
    return wanted


def _layout(inject=True, streams=STREAMS, hidden=HIDDEN_TILES):
    return hc_read.layout(streams, hidden, DI_TILES if inject else DI_TILES - 1, GRID)


# ================================================================================================ multicast rectangles


def test_the_worker_block_is_one_rectangle_on_a_contiguous_noc():
    workers, _, _ = _layout()
    assert hc_read.mcast_rects(workers, _contiguous_noc) == [(1, 16, 8, 25, 80)]
    # From a sender inside the block a non-loopback multicast skips it.
    assert hc_read.mcast_rects(workers, _contiguous_noc, sender=workers[0]) == [(1, 16, 8, 25, 79)]


def test_a_noc_gap_splits_the_rectangles_and_each_holds_only_the_cores():
    workers, _, cps = _layout()
    rects = hc_read.mcast_rects(workers, _gap_noc)
    assert rects == [(1, 2, 7, 11, 70), (10, 2, 10, 11, 10)]
    stream3 = workers[3 * cps :]
    assert hc_read.mcast_rects(stream3, _gap_noc, sender=stream3[0]) == [(7, 2, 7, 11, 9), (10, 2, 10, 11, 10)]
    covered = {(x, y) for x0, y0, x1, y1, _ in rects for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
    assert covered == {_gap_noc(c) for c in workers}


def test_partial_columns_and_a_sender_alone_in_its_rectangle():
    cores = [
        ttnn.CoreCoord(0, 9),
        ttnn.CoreCoord(1, 0),
        ttnn.CoreCoord(1, 1),
        ttnn.CoreCoord(2, 0),
        ttnn.CoreCoord(2, 1),
    ]
    rects = hc_read.mcast_rects(cores, _contiguous_noc, sender=cores[0])
    assert rects == [(2, 16, 3, 17, 4)]  # the sender's own one-core rectangle is left out


def test_too_many_rectangles_are_refused(expect_error):
    scattered = [ttnn.CoreCoord(2 * i, 0) for i in range(hc_read.MAX_RECTS + 1)]
    with expect_error(ValueError, "NoC rectangles"):
        hc_read.mcast_rects(scattered, _contiguous_noc)
    assert not hc_read.v2_layout_fits(GRID, lambda c: (3 * c.x, 3 * c.y), STREAMS, HIDDEN_TILES, DI_TILES)
    assert hc_read.v2_layout_fits(GRID, _gap_noc, STREAMS, HIDDEN_TILES, DI_TILES)


def test_rect_args_are_the_kernels_block():
    header = (KERNEL_DIR / "mcast_rects.h").read_text()
    assert int(re.search(r"RECT_FIELDS = (\d+)", header).group(1)) == hc_read.RECT_FIELDS
    block = hc_read.rect_args([(1, 2, 3, 4, 5)])
    assert len(block) == hc_read.RECT_ARGS and block[:6] == [1, 1, 2, 3, 4, 5] and not any(block[6:])
    assert hc_read.NO_RECTS == [0] * hc_read.RECT_ARGS


# ============================================================================================== the program's args


def test_program_b_named_args_are_passed():
    """gate_compute.cpp now takes its steps from gate_steps.h: still every named arg passed."""
    kernels, _, _ = _b()
    for kernel in kernels:
        missing = _named_read(fp.REPO_ROOT / kernel.kernel_source) - set(_named(kernel))
        assert not missing, f"{kernel.kernel_source}: {sorted(missing)}"


FRONTS = [(False, ttnn.bfloat16), (True, ttnn.bfloat16), (True, ttnn.float32)]
FRONT_IDS = ["read", "write", "write_fp32_block"]


@pytest.mark.parametrize("write, block_dtype", FRONTS, ids=FRONT_IDS)
def test_the_reader_keeps_program_a_args_and_adds_the_gate_args(write, block_dtype):
    a_reader = _a(write, block_dtype)[0][0]
    v2_reader = _v2(write, block_dtype)[0][0]
    workers, _, cps = _layout()
    gate_arg = _named(v2_reader)["gate_arg"]
    assert _named(a_reader)["gate_arg"] == 0
    io = _io(V2_NAMES)
    for k, core in enumerate(workers):
        a_args, v2_args = _args(a_reader, core), _args(v2_reader, core)
        # Program A's args first (the write stage's unchanged), then the gate args at gate_arg.
        assert v2_args[: len(a_args)] == a_args and len(a_args) == gate_arg
        assert len(v2_args) == gate_arg + 2
        assert v2_args[gate_arg:] == [io.addresses["w_up"], int(k < cps)]
    acc = io.accessors
    write_acc = acc["y"] + acc["write_gains"] if write else acc["h"] * 2
    assert list(v2_reader.compile_time_args) == acc["h"] + acc["scale"] + acc["w_di"] + write_acc + acc["w_up"]


@pytest.mark.parametrize("write", [False, True], ids=["read", "write"])
def test_the_writer_args(write):
    kernels, _, _ = _v2(write)
    writer = kernels[1]
    workers, _, cps = _layout()
    io = _io(V2_NAMES)
    stream_xy = 7 + 2 * DI_TILES  # norm_writer.cpp
    for k, core in enumerate(workers):
        args = _args(writer, core)
        assert args[0] == 0  # no xn tensor
        is_reducer = k % cps == 0
        block = args[stream_xy : stream_xy + hc_read.RECT_ARGS]
        stream = workers[(k // cps) * cps : (k // cps + 1) * cps]
        expected = hc_read.mcast_rects(stream, _contiguous_noc, sender=core) if is_reducer else []
        assert block == hc_read.rect_args(expected)
        if is_reducer:  # the multicast reaches every other worker of the stream
            assert sum(r[4] for r in expected) == cps - 1
        tail = stream_xy + hc_read.RECT_ARGS
        if write:
            assert args[tail] == io.addresses["h_out"]
            tail += 1
        owner = k % cps
        assert args[tail:] == [
            io.addresses["x"],
            owner * TPC,
            int(k == owner),
            k // cps,
            *_contiguous_noc(workers[owner]),
        ]
        assert len(args[tail:]) == GATE_WRITER_ARGS
    acc = io.accessors
    assert list(writer.compile_time_args) == acc["x"] + (acc["h_out"] if write else acc["x"]) + acc["x"]


@pytest.mark.parametrize("inject", [True, False], ids=["inject", "mixer"])
def test_the_collector_root_multicasts_act_and_the_inject_root_writes_gains(inject):
    """The act hand-off through one collector (hc_read.ACT_COLLECTOR_PAGE's root): only it has the workers' rectangles;
    every reducer's writer gets the collector flag and the collector's NoC x, y after the rectangle block."""
    kernels, _, _ = _v2(inject=inject)
    dwriter, dcompute = kernels[4], kernels[5]
    workers, reducers, _ = _layout(inject)
    ndi = DI_TILES if inject else DI_TILES - 1
    nlr = DI_TILES - 1
    source = (KERNEL_DIR / "dsum_writer.cpp").read_text()
    assert int(re.search(r"worker_rects = (\d+)", source).group(1)) == DSUM_WRITER_ARGS
    assert "worker_rects + 1 + hc_mcast::RECT_FIELDS * max_rects" in source  # the collector args follow the block
    all_workers = hc_read.mcast_rects(workers, _contiguous_noc)
    collector = reducers[0][hc_read.ACT_COLLECTOR_PAGE]
    collectors = 0
    for g, group in enumerate(reducers):
        assert len(group) == ndi
        for j, core in enumerate(group):
            args = _args(dwriter, core)
            assert len(args) == DSUM_WRITER_ARGS + hc_read.RECT_ARGS + 3 and args[4] == 0  # no act tensor
            is_gain = inject and j == nlr
            is_collector = g == 0 and j == hc_read.ACT_COLLECTOR_PAGE
            collectors += is_collector
            block = args[DSUM_WRITER_ARGS : DSUM_WRITER_ARGS + hc_read.RECT_ARGS]
            assert block == hc_read.rect_args(all_workers if is_collector else [])
            assert args[-3:] == [int(is_collector), *_contiguous_noc(collector)]
            assert args[6] == (0 if is_gain else j) and args[7] == int(is_gain)
            assert _args(dcompute, core)[3] == int(is_gain)
    assert collectors == 1
    # The collector sits outside the workers' rectangle (a multicast increment must not include its sender).
    x0, y0, x1, y1, _ = all_workers[0]
    x, y = _contiguous_noc(collector)
    assert not (x0 <= x <= x1 and y0 <= y <= y1)


def test_the_workers_wait_for_the_collectors_single_increment():
    """The workers wait for sem_act == nlr; the collector raises it by nlr in one multicast increment and waits for the
    nlr - 1 other roots' tiles first."""
    reader = (KERNEL_DIR / "norm_reader.cpp").read_text()
    writer = (KERNEL_DIR / "dsum_writer.cpp").read_text()
    assert "noc_semaphore_wait(act_landed, nlr);" in reader
    assert "noc_semaphore_wait(landed, nlr - 1);" in writer
    assert "get_semaphore(sem_act)), nlr, dst.dests)" in writer


def test_compute_args_name_the_owner():
    kernels, _, _ = _v2()
    workers, _, cps = _layout()
    for k, core in enumerate(workers):
        assert _args(kernels[2], core) == [int(k % cps == 0), int(k < cps)]


@pytest.mark.parametrize("write, block_dtype", FRONTS, ids=FRONT_IDS)
def test_cbs_and_semaphores(write, block_dtype):
    _, cbs, sems = _v2(write, block_dtype)
    workers, reducers, _ = _layout()
    worker, root = workers[0], reducers[0][0]
    by_index = defaultdict(list)
    for cb in cbs:
        by_index[cb.format_descriptors[0].buffer_index].append(cb)
    assert all(len(v) == 1 for v in by_index.values()), "a CB index is declared twice"
    assert hc_read.WORKER_CBS["cb_out"][0] not in by_index  # no xn tensor: no cb_out
    tables = (hc_read.WORKER_CBS, hc_read.SHARED_CBS, hc_read.REDUCER_CBS, hc_read.WRITE_CBS, hc_read.GATE_CBS)
    indices = [i for t in tables + (hc_read.ACT_CBS,) for i, _, _ in t.values()]
    assert len(indices) == len(set(indices)) and max(indices) < fp.CB_COUNT
    for name, (index, dtype, pages) in hc_read.GATE_CBS.items():
        (cb,) = by_index[index]
        assert cb.core_ranges.contains(worker) and not cb.core_ranges.contains(root), name
    (act,) = by_index[hc_read.ACT_CBS["cb_act"][0]]
    assert act.core_ranges.contains(worker) and act.core_ranges.contains(root)  # one address on roots and workers
    assert act.total_size == (DI_TILES - 1) * fp.TILE_BYTES[ttnn.bfloat16]
    (wup,) = by_index[hc_read.GATE_CBS["cb_wup"][0]]
    assert wup.total_size == (DI_TILES - 1) * TPC * fp.TILE_BYTES[ttnn.bfloat16]
    block_index = hc_read.WRITE_CBS["cb_block"][0]
    if write:  # the write stage's block CB in y's dtype, as program A's
        (block,) = by_index[block_index]
        assert block.format_descriptors[0].page_size == fp.TILE_BYTES[block_dtype]
    else:
        assert block_index not in by_index
    ids = [s.id for s in sems]
    assert len(ids) == len(set(ids)) and max(ids) < NUM_SEMAPHORES
    one = next(s for s in sems if s.id == hc_read.SEM_ONE)
    assert one.initial_value == 1
    act_sem = next(s for s in sems if s.id == hc_read.SEM_ACT)
    assert act_sem.core_ranges.contains(worker) and act_sem.core_ranges.contains(root)


def test_an_fp32_block_output_is_unpacked_exactly_in_the_merged_read_too():
    kernels, _, _ = _v2(True, ttnn.float32)
    modes = list(kernels[2].config.unpack_to_dest_mode)
    fp32_cbs = [i for i, m in enumerate(modes) if m == ttnn.UnpackToDestMode.UnpackToDestFp32]
    assert fp32_cbs == [hc_read.WRITE_CBS["cb_block"][0]]
    assert _named(kernels[2])["block_fp32"] == 1


def test_the_mixer_has_no_gains_root():
    kernels, _, _ = _v2(inject=False)
    _, reducers, _ = _layout(False)
    assert all(_args(kernels[4], c)[7] == 0 for c in reducers[0])


def test_program_a_is_unchanged_by_the_merged_read_switches():
    """Program A passes the merged read's switches off and its runtime args as before (9 reader args with the write
    stage, no rectangle blocks, 8 dsum writer args)."""
    kernels, cbs, sems = _a(write=True)
    workers, reducers, cps = _layout()
    for kernel in kernels:
        named = _named(kernel)
        assert (named["fuse_gate"], named["mcast_rms"], named["batched_dsum"]) == (0, 0, 0)
    assert len(_args(kernels[0], workers[0])) == 9
    assert len(_args(kernels[1], workers[1])) == 7 + 2 * DI_TILES + 1
    assert len(_args(kernels[1], workers[0])) == 7 + 2 * DI_TILES + 2 * cps + 1
    assert all(len(_args(kernels[4], c)) == DSUM_WRITER_ARGS for g in reducers for c in g)
    assert hc_read.WORKER_CBS["cb_out"][0] in [cb.format_descriptors[0].buffer_index for cb in cbs]
    assert {s.id for s in sems} == {hc_read.SEM_GATHER, hc_read.SEM_R, hc_read.SEM_D, hc_read.SEM_SUB}


@pytest.mark.parametrize("program", ["a", "b", "v2"])
def test_every_core_set_is_a_few_rectangles(program):
    """Kernels, CBs and semaphores of programs A, B and the merged read sit on merged rectangles (_ranges), not one
    range per core: dispatch writes binaries and launch messages once per range (~30 us before program A with 113
    single-core ranges). A column-major block is at most three rectangles; the cores and their runtime args stay."""
    kernels, cbs, sems = {"a": _a, "b": _b, "v2": _v2}[program]()
    workers, reducers, _ = _layout()
    everyone = {(c.x, c.y) for c in workers + [c for g in reducers for c in g]}
    for item in [*kernels, *cbs, *sems]:
        ranges = item.core_ranges.ranges()
        assert len(ranges) <= 3
        covered = {(x, y) for r in ranges for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)}
        assert covered <= everyone and len(covered) == item.core_ranges.num_cores()


# =================================================================================================== the L1 budget


def _bytes_on(cbs, core):
    return sum(cb.total_size for cb in cbs if cb.core_ranges.contains(core))


def test_the_merged_read_fits_l1():
    """The merged read's CBs (with the write stage and an fp32 block output, the largest) on a worker: not more than
    program A's plus program B's (no cb_out, act / W_up in L1 as program B had them), and inside the worker CB budget
    the boundary plan keeps (tt/fused/boundary.py WORKER_L1_BYTES / 2); a reducer holds only program A's CBs and
    cb_act."""
    _, cbs, _ = _v2(True, ttnn.float32)
    workers, reducers, _ = _layout()
    worker_bytes = _bytes_on(cbs, workers[0])
    a_cbs = _a(True, ttnn.float32)[1]
    assert worker_bytes <= _bytes_on(a_cbs, workers[0]) + _bytes_on(_b()[1], workers[0])
    assert worker_bytes < bd.WORKER_L1_BYTES // 2
    act_bytes = (DI_TILES - 1) * fp.TILE_BYTES[ttnn.bfloat16]
    assert _bytes_on(cbs, reducers[0][0]) == _bytes_on(a_cbs, reducers[0][0]) + act_bytes


# ======================================================================================================== dispatch


def _stub_hc(monkeypatch, read_v2, fused=True, v2_ok=True, combine=True):
    hc = object.__new__(hc_module.HyperConnection)
    hc._fused = fused
    hc.read_v2 = read_v2
    hc.norm_scale_all, hc.w_di, hc.w_up, hc.hc_count, hc.eps, hc.combine = "s", "di", "up", 4, 1e-6, combine
    calls = []
    monkeypatch.setattr(hc_read, "supports", lambda *a: True)
    monkeypatch.setattr(hc_read, "v2_supports", lambda *a: v2_ok)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)

    def v2(h, scale, w_di, w_up, streams, eps, inject, write=None):
        calls.append(("v2", write))
        return ("x2", "g2") if write is None else ("h2", "x2", "g2")

    def read_a(h, scale, w_di, streams, eps, inject, write=None):
        calls.append(("a", write))
        return ("xn", "act", "g1") if write is None else ("h1", "xn", "act", "g1")

    monkeypatch.setattr(hc_read, "hc_read_v2", v2)
    monkeypatch.setattr(hc_read, "hc_read_a", read_a)
    monkeypatch.setattr(hc_read, "hc_read_b", lambda act, xn, w_up, streams: "x1")
    return hc, calls


@pytest.mark.parametrize(
    "read_v2, v2_ok, path",
    [
        (True, True, "v2"),
        (False, True, "a"),
        (True, False, "a"),  # operands the merged read does not take (v2_supports)
    ],
    ids=["on", "off", "unsupported"],
)
def test_the_hyper_connection_runs_the_merged_read_where_it_is_on(monkeypatch, read_v2, v2_ok, path):
    hc, calls = _stub_hc(monkeypatch, read_v2, v2_ok=v2_ok)
    out = hc.forward_pre("h")
    assert [c[0] for c in calls] == [path]
    assert out == (("x2", "g2") if path == "v2" else ("x1", "g1"))
    assert hc.runs_read_v2("h") == (path == "v2")


def test_the_mixer_runs_the_merged_read_too(monkeypatch):
    hc, calls = _stub_hc(monkeypatch, True, combine=False)
    assert hc.mix("h") == "x2" and calls == [("v2", None)]


def test_without_the_fused_programs_the_switch_does_nothing(monkeypatch):
    hc, calls = _stub_hc(monkeypatch, True, fused=False)
    assert not hc.runs_read_v2("h")
    assert hc._fused_read("h") is None and calls == []


@pytest.mark.parametrize("read_v2", [True, False], ids=["v2", "programs_a_b"])
def test_the_boundary_reads_through_the_merged_read_where_the_read_runs_it(monkeypatch, read_v2):
    hc, calls = _stub_hc(monkeypatch, read_v2)
    write = hc_read.WriteStage("y", "g")
    out = bd._read_with_write("h", hc, write)
    assert calls == [("v2" if read_v2 else "a", write)]
    assert out == (("h2", "x2", "g2") if read_v2 else ("h1", "x1", "g1"))


# ======================================================================================= emulation: bit for bit


REFERENCE_PCC = 0.9999


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _bf16(t):
    return t.to(torch.bfloat16).float()


def _mm(a, b):
    """One tile product in fp32 (through fp64: the same bits whatever the call's memory layout)."""
    return (a.double() @ b.double()).float()


def _dest_tiles(file):
    return int(re.search(r"FP32_DEST_TILES = (\d+)", (KERNEL_DIR / file).read_text()).group(1))


def _add_order(first, n, batched, dest_tiles):
    """The tile order dsum_compute.cpp / gate_steps.h add into dest 0 (their loops, batched or one at a time)."""
    if not batched:
        return list(range(first, n))
    order, scratch = [], dest_tiles - 1
    for k in range(first, n, scratch):
        order += [k + b for b in range(min(scratch, n - k))]
    return order


@pytest.mark.parametrize("count", range(1, 26))
def test_the_batched_sums_add_in_the_same_order(count):
    for file in ("dsum_compute.cpp", "gate_steps.h"):
        tiles = _dest_tiles(file)
        assert _add_order(1, count, True, tiles) == _add_order(1, count, False, tiles) == list(range(1, count))


def _decode(a_kernels, b_kernels, merged, streams, hidden, inject, noc_xy):
    """The reduction trees of a read from its programs' runtime args: per worker its tiles, stream reducer and slot, di
    reducer per tile and slot, owner / stream of its gated tiles; per di reducer its count, root, forward slot, act
    page."""
    ndi = DI_TILES if inject else DI_TILES - 1
    workers, reducers, cps = hc_read.layout(streams, hidden, ndi, GRID)
    reader, writer = a_kernels[0], a_kernels[1]
    dreader, dwriter = a_kernels[3], a_kernels[4]
    core_at = {tuple(noc_xy(c)): (c.x, c.y) for c in workers + [c for g in reducers for c in g]}
    w = {}
    for core in workers:
        r, wr = _args(reader, core), _args(writer, core)
        if merged:
            gate = wr[-GATE_WRITER_ARGS:]
        else:
            gate = _args(b_kernels[1], core)
        w[(core.x, core.y)] = SimpleNamespace(
            first=r[2],
            reducer=core_at[(wr[2], wr[3])],
            slot=wr[4],
            dslot=wr[6],
            di=[core_at[(wr[7 + 2 * j], wr[8 + 2 * j])] for j in range(ndi)],
            first_x=gate[1],
            is_owner=gate[2],
            stream=gate[3],
            owner=core_at[(gate[4], gate[5])],
        )
    d = {}
    for group in reducers:
        for core in group:
            rd, wd = _args(dreader, core), _args(dwriter, core)
            d[(core.x, core.y)] = SimpleNamespace(
                count=rd[0], is_root=rd[1], subs=rd[2], root=core_at[(wd[1], wd[2])], fwd=wd[3], page=wd[6], gain=wd[7]
            )
    named = _named(a_kernels[0])
    batched = bool(_named(a_kernels[5])["batched_dsum"])
    return SimpleNamespace(workers=w, reducers=d, cps=named["cps"], batched=batched, nlr=ndi - int(inject))


def _emulate(tree, h, scale, w_di, w_up, eps, hidden, reverse_groups=False):
    """The read on one tile row as the kernels compute it, along the decoded trees -> (x, gains, di fp32 by page)."""
    tile = lambda t, c: t[:, c * TILE : (c + 1) * TILE]  # noqa: E731
    dest = _dest_tiles("dsum_compute.cpp")
    inv_h = torch.tensor(1.0 / (hidden * TILE), dtype=torch.float32)
    part, rms, xn, partial = {}, {}, {}, {}
    for core, wk in tree.workers.items():
        acc = None
        for i in range(TPC):
            rows = (tile(h, wk.first + i).float() ** 2).sum(-1)
            acc = rows if acc is None else acc + rows
        part[core] = acc
    gathered = defaultdict(dict)
    for core, wk in tree.workers.items():
        gathered[wk.reducer][wk.slot] = part[core]
    for red, slots in gathered.items():
        assert sorted(slots) == list(range(tree.cps))
        total = slots[0]
        for s in range(1, tree.cps):
            total = total + slots[s]
        rms[red] = torch.rsqrt(total * inv_h + eps)
    for core, wk in tree.workers.items():
        xn[core] = [
            _bf16(tile(h, wk.first + i) * rms[wk.reducer][:, None] * tile(scale, wk.first + i)) for i in range(TPC)
        ]
        partial[core] = []
        for j in range(len(wk.di)):
            acc = None
            for i in range(TPC):
                rows = w_di[(wk.first + i) * TILE : (wk.first + i + 1) * TILE, j * TILE : (j + 1) * TILE]
                prod = _mm(xn[core][i], rows)
                acc = prod if acc is None else acc + prod
            partial[core].append(acc)
    dgather = defaultdict(dict)
    for core, wk in tree.workers.items():
        for j, red in enumerate(wk.di):
            dgather[red][wk.dslot] = partial[core][j]
    group_sum = {}
    for red, rd in tree.reducers.items():
        slots = dgather[red]
        assert sorted(slots) == list(range(rd.count))
        total = slots[0]
        for k in _add_order(1, rd.count, tree.batched, dest):
            total = total + slots[k]
        group_sum[red] = total
    dsub = defaultdict(dict)
    for red, rd in tree.reducers.items():
        if not rd.is_root:
            dsub[rd.root][rd.fwd] = group_sum[red]
    act, gains, di = {}, None, {}
    for red, rd in tree.reducers.items():
        if not rd.is_root:
            continue
        total = group_sum[red]
        order = _add_order(0, rd.subs, tree.batched, dest)
        for k in reversed(order) if reverse_groups else order:
            total = total + dsub[red][k]
        if rd.gain:
            gains, di["gain"] = _bf16(torch.sigmoid(total)), total
        else:
            act[rd.page], di[rd.page] = _bf16(torch.nn.functional.silu(total)), total
    assert sorted(act) == list(range(tree.nlr))
    gated = {}
    for core, wk in tree.workers.items():
        gated[core] = []
        for i in range(TPC):
            acc = None
            for r in range(tree.nlr):
                col = wk.first + i
                prod = _mm(act[r], w_up[r * TILE : (r + 1) * TILE, col * TILE : (col + 1) * TILE])
                acc = prod if acc is None else acc + prod
            gated[core].append(_bf16(_bf16(torch.sigmoid(acc)) * xn[core][i]))
    sgather = defaultdict(dict)
    for core, wk in tree.workers.items():
        if not wk.is_owner:
            sgather[wk.owner][wk.stream] = gated[core]
    x = torch.zeros(TILE, hidden * TILE)
    for core, wk in tree.workers.items():
        if not wk.is_owner:
            continue
        others = sorted(sgather[core])
        for i in range(TPC):
            total = gated[core][i]
            for s in _add_order(0, len(others), tree.batched, _dest_tiles("gate_steps.h")):
                total = total + sgather[core][others[s]][i]
            x[:, (wk.first_x + i) * TILE : (wk.first_x + i + 1) * TILE] = _bf16(total)
    return x, gains, di


def _inputs(streams, hidden, inject, seed):
    g = torch.Generator().manual_seed(seed)
    width = streams * hidden * TILE
    ndi = DI_TILES if inject else DI_TILES - 1
    nlr = DI_TILES - 1
    scales = torch.tensor([0.5, 1.0, 2.0, 4.0] * streams)[:streams].repeat_interleave(hidden * TILE)
    h = torch.zeros(TILE, width)
    h[:USERS] = _bf16(torch.randn(USERS, width, generator=g) * scales)
    scale = torch.zeros(TILE, width)
    scale[0] = (1.0 + 0.1 * torch.randn(width, generator=g)) / streams  # fp32, row 0 (the kernels broadcast it)
    scale = scale[0:1].expand(TILE, width)
    w_di = _bf16(torch.randn(width, ndi * TILE, generator=g) / width**0.5)
    if inject:
        w_di[:, nlr * TILE + streams :] = 0  # the inject tile's padding columns
    w_up = _bf16(torch.randn(nlr * TILE, width, generator=g) / (nlr * TILE) ** 0.5)
    return h, scale, w_di, w_up


CASES = [
    pytest.param(STREAMS, HIDDEN_TILES, True, _contiguous_noc, id="flash_next_attn_mlp"),
    pytest.param(STREAMS, HIDDEN_TILES, False, _gap_noc, id="flash_next_mixer_noc_gap"),
    pytest.param(2, 8, True, _contiguous_noc, id="two_streams_small"),
]


def _trees(streams, hidden, inject, noc_xy):
    ndi = DI_TILES if inject else DI_TILES - 1
    a = hc_read.read_a_program(GRID, noc_xy, streams, hidden, ndi, 1e-6, inject, _io(A_NAMES))[0]
    b = hc_read.read_b_program(GRID, noc_xy, streams, hidden, DI_TILES - 1, _io(B_NAMES))[0]
    v2 = hc_read.read_v2_program(GRID, noc_xy, streams, hidden, ndi, 1e-6, inject, _io(V2_NAMES))[0]
    return _decode(a, b, False, streams, hidden, inject, noc_xy), _decode(
        v2, None, True, streams, hidden, inject, noc_xy
    )


@pytest.mark.parametrize("streams, hidden, inject, noc_xy", CASES)
def test_the_merged_read_is_the_two_programs_bit_for_bit(streams, hidden, inject, noc_xy):
    """Both reads emulated along the trees their own descriptors encode: x, gains and the fp32 di equal bit for bit."""
    tree_ab, tree_v2 = _trees(streams, hidden, inject, noc_xy)
    assert not tree_ab.batched and tree_v2.batched
    h, scale, w_di, w_up = _inputs(streams, hidden, inject, seed=7)
    x_ab, g_ab, di_ab = _emulate(tree_ab, h, scale, w_di, w_up, 1e-6, hidden)
    x_v2, g_v2, di_v2 = _emulate(tree_v2, h, scale, w_di, w_up, 1e-6, hidden)
    torch.testing.assert_close(x_v2, x_ab, rtol=0, atol=0)
    assert set(di_v2) == set(di_ab)
    for page in di_ab:
        torch.testing.assert_close(di_v2[page], di_ab[page], rtol=0, atol=0)
    if inject:
        torch.testing.assert_close(g_v2, g_ab, rtol=0, atol=0)
    else:
        assert g_v2 is None and g_ab is None
    # The emulation is the read: close to the torch reference (whose sum order differs).
    x_ref, g_ref, _ = ref.hc_read(h[:USERS], scale[0], w_di, w_up, streams, 1e-6, (DI_TILES - 1) * TILE, inject)
    assert _pcc(x_v2[:USERS], x_ref) > REFERENCE_PCC
    if inject:
        torch.testing.assert_close(g_v2[:USERS, :streams], g_ref, rtol=0, atol=2**-7)


def test_a_changed_sum_order_is_caught():
    """The check is sensitive: the root adding the group sums in another order changes the fp32 di."""
    _, tree_v2 = _trees(STREAMS, HIDDEN_TILES, True, _contiguous_noc)
    h, scale, w_di, w_up = _inputs(STREAMS, HIDDEN_TILES, True, seed=8)
    _, _, di = _emulate(tree_v2, h, scale, w_di, w_up, 1e-6, HIDDEN_TILES)
    _, _, di_reordered = _emulate(tree_v2, h, scale, w_di, w_up, 1e-6, HIDDEN_TILES, reverse_groups=True)
    assert any(not torch.equal(di[p], di_reordered[p]) for p in di)


# ======================================================================================================= program cache


class _FakeMesh:
    def __init__(self, noc=_contiguous_noc):
        self.noc = noc

    def compute_with_storage_grid_size(self):
        return GRID

    def arch(self):
        return "BLACKHOLE"

    def worker_core_from_logical_core(self, core):
        return SimpleNamespace(x=self.noc(core)[0], y=self.noc(core)[1])


class _FakeTensor:
    _next = [0x100000]

    def __init__(self, mesh, shape, acc=7):
        self.mesh, self.shape, self.padded_shape, self.acc = mesh, list(shape), list(shape), acc
        self.dtype = ttnn.bfloat16
        _FakeTensor._next[0] += 0x10000
        self.address = _FakeTensor._next[0]

    def device(self):
        return self.mesh

    def buffer_address(self):
        return self.address

    def memory_config(self):
        return "DRAM interleaved"

    def tensor_topology(self):
        return None

    def update_tensor_topology(self, topology):
        pass


def _v2_operands(mesh):
    width = STREAMS * HIDDEN_TILES * TILE
    return (
        _FakeTensor(mesh, [1, 1, 32, width], acc=1),
        _FakeTensor(mesh, [1, 1, 32, width], acc=2),
        _FakeTensor(mesh, [1, 1, width, DI_TILES * TILE], acc=3),
        _FakeTensor(mesh, [1, 1, (DI_TILES - 1) * TILE, width], acc=4),
    )


@pytest.fixture
def launches(monkeypatch):
    """fp.run recorded instead of launched; allocations as fake tensors; a fresh program cache."""
    runs = []
    monkeypatch.setattr(hc_read, "_PROGRAMS", {})
    monkeypatch.setattr(fp, "accessor_args", lambda t: [100 + t.acc])
    monkeypatch.setattr(
        ttnn, "allocate_tensor_on_device", lambda shape, dtype, layout, mesh, mc: _FakeTensor(mesh, list(shape), acc=9)
    )
    monkeypatch.setattr(
        fp,
        "run",
        lambda io, kernels, cbs, sems=(), common_args=(), runtime_args=(): runs.append((io, kernels, runtime_args)),
    )
    return runs


def _per_core(args):
    return [((core.x, core.y), list(a)) for core, a in args]


def _expected_v2_args(tensors, mesh):
    """The per-core args of a fresh build with these tensors' real addresses."""
    io = hc_read.ReadAIO(
        addresses={k: t.buffer_address() for k, t in tensors.items()},
        accessors={k: [100 + t.acc] for k, t in tensors.items()},
    )
    noc = lambda core: fp.noc_xy(mesh, core)
    return hc_read._read_program(GRID, noc, STREAMS, HIDDEN_TILES, DI_TILES, 1e-6, True, io, False, ttnn.bfloat16, True)


def test_the_merged_read_is_built_once_and_each_launch_takes_its_own_addresses(launches, monkeypatch):
    """Two launches with other tensors: one build; each launch's per-core args equal a fresh build with its addresses
    (the cache changes nothing the kernels read), and only the address args differ between them."""
    mesh = _FakeMesh()
    builds = []
    build = hc_read._read_program
    monkeypatch.setattr(hc_read, "_read_program", lambda *a, **k: builds.append(1) or build(*a, **k))
    for _ in range(2):
        h, scale, w_di, w_up = _v2_operands(mesh)
        hc_read.hc_read_v2(h, scale, w_di, w_up, STREAMS, 1e-6, True)
    assert builds == [1] and len(hc_read._PROGRAMS) == 1
    for io, kernels, runtime_args in launches:
        h, scale, w_di, w_up, x, gains = io
        tensors = {"h": h, "scale": scale, "w_di": w_di, "w_up": w_up, "x": x, "gains": gains}
        exp_kernels, _, _, exp_args = _expected_v2_args(tensors, mesh)
        got = {kernels.index(kernel): _per_core(args) for kernel, args in runtime_args}
        for index, args in enumerate(exp_args):
            expected = [((core.x, core.y), list(a)) for core, a in args]
            has_address = any(v in {t.buffer_address() for t in tensors.values()} for _, a in expected for v in a)
            if has_address:
                assert got[index] == expected, f"kernel {index}"
            else:
                assert index not in got  # no address: its cached args stand
    first, second = (dict(enumerate(_per_core(a) for _, a in r[2])) for r in launches)
    assert first.keys() == second.keys() and first != second


def test_programs_a_and_b_are_cached_too(launches):
    mesh = _FakeMesh()
    h, scale, w_di, w_up = _v2_operands(mesh)
    for _ in range(2):
        xn, act, gains = hc_read.hc_read_a(h, scale, w_di, STREAMS, 1e-6, True)
        hc_read.hc_read_b(_FakeTensor(mesh, [1, 1, 32, (DI_TILES - 1) * TILE]), xn, w_up, STREAMS)
    assert sorted(key[0] for key in hc_read._PROGRAMS) == ["a", "b"]
    assert len(launches) == 4


def test_another_core_translation_gets_its_own_program(launches):
    """mesh_key: a mesh whose NoC coordinates differ (another translation) never takes the first mesh's program."""
    for mesh in (_FakeMesh(_contiguous_noc), _FakeMesh(_gap_noc), _FakeMesh(_contiguous_noc)):
        hc_read.hc_read_v2(*_v2_operands(mesh), STREAMS, 1e-6, True)
    assert len(hc_read._PROGRAMS) == 2
    assert hc_read.mesh_key(_FakeMesh()) == hc_read.mesh_key(_FakeMesh())  # not the Python object's id


def test_no_runtime_arg_besides_an_address_takes_a_placeholder_value():
    """The placeholders (ADDRESS_MARK + i) are found by value: every other runtime arg of the three programs stays
    below them (core coordinates, counts and flags) or is NO_SLOT."""
    io = hc_read.ReadAIO(addresses={n: 0 for n in V2_NAMES + A_NAMES}, accessors={n: [100] for n in V2_NAMES + A_NAMES})
    builds = [
        hc_read._read_program(GRID, _gap_noc, STREAMS, HIDDEN_TILES, DI_TILES, 1e-6, True, io, w, ttnn.float32, g)
        for w in (False, True)
        for g in (False, True)
    ]
    builds.append(hc_read._read_b_program(GRID, _gap_noc, STREAMS, HIDDEN_TILES, DI_TILES - 1, io))
    values = {v for b in builds for per_core in b[3] for _, args in per_core for v in args}
    assert all(v < hc_read.ADDRESS_MARK or v == hc_read.NO_SLOT for v in values)


def test_run_sets_the_per_core_args_of_a_cached_kernel(monkeypatch):
    """fp.run's runtime_args reach the kernel descriptor (and so the ProgramDescriptor generic_op gets)."""
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    kernel = fp.reader_kernel(str(KERNEL_DIR / "norm_reader.cpp"), cores, [], [(core, [1, 2])])
    seen = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, descriptor: seen.append(descriptor))
    fp.run([], [kernel], [], runtime_args=[(kernel, [(core, [5, 6])])])
    assert _args(kernel, core) == [5, 6] and len(seen) == 1
