# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The boundary's fused stage 1 on the host (Task 113): the hyper-connection write folded in front of the read's
program A (tt/fused/hc_read.py read_a_program(write=True), kernels/hc_read/norm_*.cpp + write_addcmul.h).

Without a device: the program descriptor is built from fake addresses and accessor args and checked against what the
kernels read (named args, runtime-arg positions, CBs), and the kernels' per-worker math (the gain column move, the
fp32 multiply-add, the round to nearest even) is emulated in torch and compared bitwise with the write of
tests/boundary_reference.py (= tt/fused/hc_write.py). A GDN's fp32 block output goes into the program as it is and is
rounded to bf16 there (ttnn.typecast's conversion) before the multiply: checked here on the program's descriptor and in
the emulation, bitwise on the Galaxy (test_galaxy_boundary.py test_fp32_block_output_is_the_typecast_bitwise)."""

import re
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import boundary_reference as ref
from models.demos.qwen38_flash_next.tt.fused import boundary as bd
from models.demos.qwen38_flash_next.tt.fused import hc_read, hc_write
from models.demos.qwen38_flash_next.tt.fused import program as fp

STREAMS, HIDDEN_TILES, DI_TILES, USERS = 4, 80, 11, 4
BLACKHOLE_GRID = ttnn.CoreCoord(12, 10)
TILE = ttnn.TILE_SIZE
NAMES = ("h", "scale", "w_di", "xn", "act", "gains", "y", "write_gains", "h_out")
V2_NAMES = ("h", "scale", "w_di", "w_up", "x", "gains", "y", "write_gains", "h_out")  # the merged read (hc_read_v2)
READER_ARGS, READER_WRITE_ARGS = 5, 4  # norm_reader.cpp: 0..4, then (fuse_write) 5..8


def _io(names=NAMES):
    """Distinct fake addresses and one-int accessor args per tensor, so every position can be traced back."""
    return hc_read.ReadAIO(
        addresses={n: 0x10000 * (i + 1) for i, n in enumerate(names)},
        accessors={n: [100 + i] for i, n in enumerate(names)},
    )


def _program(write, inject=True, block_dtype=ttnn.bfloat16, merged=False):
    """Program A (read_a_program) or, merged, the one-program read (read_v2_program, QWEN38_HC_READ_V2)."""
    noc = {}

    def noc_xy(core):  # a fake, distinct NoC coordinate per logical core
        return noc.setdefault((core.x, core.y), (core.x + 1, core.y + 16))

    build = hc_read.read_v2_program if merged else hc_read.read_a_program
    io = _io(V2_NAMES if merged else NAMES)
    return build(
        BLACKHOLE_GRID, noc_xy, STREAMS, HIDDEN_TILES, DI_TILES, 1e-6, inject, io, write, block_dtype=block_dtype
    )


def _args(kernel, core):
    return list(kernel.runtime_args[core.x][core.y])


def _named(kernel):
    return dict(kernel.named_compile_time_args)


WRITE_CASES = [(False, ttnn.bfloat16), (True, ttnn.bfloat16), (True, ttnn.float32)]
WRITE_IDS = ["read_only", "with_write", "with_write_fp32_block"]


def _named_args_read(source_path):
    """The named compile-time args a kernel source reads, with those of the local headers it includes."""
    source = source_path.read_text()
    wanted = set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', source))
    for header in re.findall(r'#include "(\w+\.h)"', source):
        local = source_path.parent / header
        if local.is_file():
            wanted |= _named_args_read(local)
    return wanted


@pytest.mark.parametrize("merged", [False, True], ids=["program_a", "hc_read_v2"])
@pytest.mark.parametrize("inject", [True, False], ids=["inject", "mixer"])
@pytest.mark.parametrize("write, block_dtype", WRITE_CASES, ids=WRITE_IDS)
def test_every_named_arg_a_kernel_reads_is_passed(write, block_dtype, inject, merged):
    """Each kernel source's get_named_compile_time_arg_val names are in its descriptor (a missing one fails the JIT
    compile on the device, also on the path that does not use it: if constexpr does not discard it here); program A
    and the merged read (the same sources, their switches set apart)."""
    kernels, _, _ = _program(write, inject=inject, block_dtype=block_dtype, merged=merged)
    root = fp.REPO_ROOT
    for kernel in kernels:
        wanted = _named_args_read(root / kernel.kernel_source)
        missing = wanted - set(_named(kernel))
        assert not missing, f"{Path(kernel.kernel_source).name}: named args not passed: {sorted(missing)}"
        assert _named(kernel)["fuse_write"] == int(write)
        assert _named(kernel)["block_fp32"] == int(write and block_dtype == ttnn.float32)
        for switch in ("fuse_gate", "mcast_rms", "batched_dsum"):
            assert _named(kernel)[switch] == int(merged), switch


@pytest.mark.parametrize("write, block_dtype", WRITE_CASES, ids=WRITE_IDS)
def test_every_core_set_is_a_few_rectangles(write, block_dtype):
    """Program A's kernels, CBs and semaphores sit on merged rectangles (hc_read._ranges), not one range per core:
    dispatch writes binaries and launch messages once per range (~54 us before program A with 113 single-core ranges in
    the traced boundary profile, ~12 us merged). A column-major block is at most three rectangles; the cores stay."""
    kernels, cbs, sems = _program(write, block_dtype=block_dtype)
    workers, reducers, _ = hc_read.layout(STREAMS, HIDDEN_TILES, DI_TILES, BLACKHOLE_GRID)
    everyone = {(c.x, c.y) for c in workers + [c for group in reducers for c in group]}
    for item in [*kernels, *cbs, *sems]:
        ranges = item.core_ranges.ranges()
        assert len(ranges) <= 3
        covered = {(x, y) for r in ranges for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)}
        assert covered <= everyone and len(covered) == item.core_ranges.num_cores()


def _unpack_to_dest_fp32(kernel):
    """The CB indices the kernel unpacks straight into the fp32 dest."""
    modes = list(kernel.config.unpack_to_dest_mode)
    return [i for i, m in enumerate(modes) if m == ttnn.UnpackToDestMode.UnpackToDestFp32]


@pytest.mark.parametrize("write, block_dtype", WRITE_CASES, ids=WRITE_IDS)
def test_an_fp32_block_output_is_unpacked_exactly(write, block_dtype):
    """With an fp32 y the block CB holds fp32 tiles and the norm's compute unpacks it straight into the fp32 dest (the
    FPU path would truncate it to tf32 before the rounding to bf16; ttnn.typecast unpacks it the same way); with bf16
    nothing changes: no CB unpacks to the dest."""
    kernels, cbs, _ = _program(write, block_dtype=block_dtype)
    compute = next(k for k in kernels if k.kernel_source.endswith("norm_compute.cpp"))
    block_index = hc_read.WRITE_CBS["cb_block"][0]
    fp32_block = write and block_dtype == ttnn.float32
    assert _unpack_to_dest_fp32(compute) == ([block_index] if fp32_block else [])
    pages = {f.buffer_index: f.page_size for cb in cbs for f in cb.format_descriptors}
    if write:
        assert pages[block_index] == fp.TILE_BYTES[block_dtype]
        # The other write CBs stay bf16.
        others = [index for name, (index, _, _) in hc_read.WRITE_CBS.items() if name != "cb_block"]
        assert all(pages[i] == fp.TILE_BYTES[ttnn.bfloat16] for i in others)
    else:
        assert block_index not in pages


def test_the_write_stage_refuses_other_block_dtypes(expect_error):
    with expect_error(ValueError, "bf16 or fp32 block output"):
        _program(True, block_dtype=ttnn.bfloat8_b)


@pytest.mark.parametrize("write", [False, True], ids=["read_only", "with_write"])
def test_the_runtime_and_accessor_args_are_where_the_kernels_read_them(write):  # the same for an fp32 y
    kernels, cbs, _ = _program(write)
    reader, writer = kernels[0], kernels[1]
    io = _io()
    workers, _, cps = hc_read.layout(STREAMS, HIDDEN_TILES, DI_TILES, BLACKHOLE_GRID)
    # Accessor args chained in the kernels' order; the write's are placeholders (the residual's / xn's) without it.
    write_acc = io.accessors["y"] + io.accessors["write_gains"] if write else io.accessors["h"] * 2
    # The merged read's W_up (reader) and x (writer) are placeholders in program A: the residual's and xn's.
    assert (
        list(reader.compile_time_args)
        == io.accessors["h"] + io.accessors["scale"] + io.accessors["w_di"] + write_acc + io.accessors["h"]
    )
    assert (
        list(writer.compile_time_args)
        == io.accessors["xn"] + (io.accessors["h_out"] if write else io.accessors["xn"]) + io.accessors["xn"]
    )
    for k, core in enumerate(workers):
        args = _args(reader, core)
        assert args[:2] == [io.addresses["h"], io.addresses["scale"]] and args[2] == k * hc_read.TILES_PER_WORKER
        assert len(args) == READER_ARGS + (READER_WRITE_ARGS if write else 0)
        if write:
            stream, column = args[7], args[8]
            assert args[5:7] == [io.addresses["y"], io.addresses["write_gains"]]
            # The worker's residual tiles are hidden columns column .. column + tpc - 1 of stream `stream`.
            assert stream * HIDDEN_TILES + column == k * hc_read.TILES_PER_WORKER and stream < STREAMS
        w_args = _args(writer, core)
        is_reducer = k % cps == 0
        stream_xy = 7 + 2 * DI_TILES  # norm_writer.cpp: di reducers' NoC x, y from 7, then the stream's workers
        expected = stream_xy + (2 * cps if is_reducer else 0)
        assert len(w_args) == expected + (1 if write else 0)
        if write:
            assert w_args[expected] == io.addresses["h_out"]
    indices = [f.buffer_index for cb in cbs for f in cb.format_descriptors]
    write_indices = [index for index, _, _ in hc_read.WRITE_CBS.values()]
    assert all((i in indices) == write for i in write_indices)


@pytest.mark.parametrize("block_dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16_block", "fp32_block"])
def test_the_write_cbs_do_not_collide_and_fit_l1(block_dtype):
    tables = (hc_read.WORKER_CBS, hc_read.SHARED_CBS, hc_read.REDUCER_CBS, hc_read.WRITE_CBS)
    indices = [index for table in tables for index, _, _ in table.values()]
    assert len(indices) == len(set(indices)) and max(indices) < fp.CB_COUNT
    _, cbs, _ = _program(write=True, block_dtype=block_dtype)
    worker = ttnn.CoreCoord(0, 0)
    on_worker = sum(cb.total_size for cb in cbs if cb.core_ranges.contains(worker))
    assert on_worker < bd.WORKER_L1_BYTES // 2


def test_the_write_stage_refuses_too_many_streams(expect_error):
    with expect_error(ValueError, "at most 16 streams"):
        hc_read.read_a_program(BLACKHOLE_GRID, lambda c: (0, 0), 17, 20, 11, 1e-6, True, _io(), write=True)


# ------------------------------------------------------------------------------------------------- kernel math


def _round_bf16_rne_bits(x):
    """write_addcmul.h's rounding (float32_to_bf16_rne: + 0x7fff + lsb, clear the low 16 bits) on fp32 values."""
    bits = x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    lsb = (bits >> 16) & 1
    bits = ((bits + 0x7FFF + lsb) & 0xFFFF0000) & 0xFFFFFFFF
    return torch.where(bits >= 2**31, bits - 2**32, bits).to(torch.int32).view(torch.float32)


def test_the_rounding_is_torch_bf16():
    """The SFPU rounding equals torch's bf16 conversion (round to nearest even), ties included."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1 << 16, generator=g) * torch.logspace(-8, 8, 1 << 16)
    ties = torch.randn(4096, generator=g).to(torch.bfloat16).float()
    ties = (ties.view(torch.int32) | 0x8000).view(torch.float32)  # exactly halfway between two bf16 values
    for values in (x, ties, -ties):
        torch.testing.assert_close(_round_bf16_rne_bits(values), values.to(torch.bfloat16).float(), rtol=0, atol=0)


def _face_words(tile):
    f = bd.FACE
    return torch.cat([tile[r : r + f, c : c + f].reshape(-1) for r in (0, f) for c in (0, f)])


def _from_face_words(words):
    f = bd.FACE
    tile = torch.empty(TILE, TILE, dtype=words.dtype)
    for i, (r, c) in enumerate((r, c) for r in (0, f) for c in (0, f)):
        tile[r : r + f, c : c + f] = words[i * f * f : (i + 1) * f * f].view(f, f)
    return tile


def _gain_column(gains_tile, stream):
    """norm_reader.cpp: words[row_start] = words[row_start + stream] per row, row_start = (r >> 4) * 512 + (r & 15) * 16;
    then the compute broadcasts column 0 along the rows."""
    words = _face_words(gains_tile).clone()
    for r in range(TILE):
        row_start = (r >> 4) * 2 * 256 + (r & 15) * 16
        words[row_start] = words[row_start + stream]
    return _from_face_words(words)[:, 0:1]


def _emulate_write_stage(h, y, gains, streams, hidden_tiles, block_fp32=False):
    """h [32, S*H], y [32, H], gains [32, 32] (one padded tile row each, bf16 values; y fp32 values with block_fp32,
    rounded to bf16 first as the compute's typecast_tile does) -> h' as the workers make it."""
    if block_fp32:
        y = _round_bf16_rne_bits(y)
    _, _, cps = hc_read.layout(streams, hidden_tiles, 0, BLACKHOLE_GRID)
    out = torch.empty_like(h)
    for k in range(streams * cps):
        stream, column = hc_read.write_columns(k, cps)
        gain = _gain_column(gains, stream).double()
        for i in range(hc_read.TILES_PER_WORKER):
            t = k * hc_read.TILES_PER_WORKER + i
            h_tile = h[:, t * TILE : (t + 1) * TILE].double()
            y_tile = y[:, (column + i) * TILE : (column + i + 1) * TILE].double()
            # (2 * y) * g + h as one fp32 multiply-add (the products of bf16 values are exact), then rounded to bf16.
            fused = ((2.0 * y_tile) * gain + h_tile).float()
            out[:, t * TILE : (t + 1) * TILE] = _round_bf16_rne_bits(fused)
    return out


def test_the_kernel_math_is_the_write_bitwise():
    """The workers' write stage, emulated tile by tile from the kernels' indexing, equals the reference write (and so
    tt/fused/hc_write.py, bitwise equal to the unfused chain) bit for bit, padding rows included."""
    g = torch.Generator().manual_seed(1)
    hidden = HIDDEN_TILES * TILE
    scales = torch.tensor((0.5, 1.0, 2.0, 4.0)).repeat_interleave(hidden)
    h = torch.zeros(TILE, STREAMS * hidden)
    y = torch.zeros(TILE, hidden)
    gains = torch.zeros(TILE, TILE)
    h[:USERS] = ref.bf16(torch.randn(USERS, STREAMS * hidden, generator=g) * scales)
    y[:USERS] = ref.bf16(torch.randn(USERS, hidden, generator=g))
    gains[:USERS, :STREAMS] = ref.bf16(torch.sigmoid(torch.randn(USERS, STREAMS, generator=g)))
    expected = ref.hc_write(h, y, gains, STREAMS)
    torch.testing.assert_close(_emulate_write_stage(h, y, gains, STREAMS, HIDDEN_TILES), expected, rtol=0, atol=0)


def test_an_fp32_block_output_is_rounded_where_the_typecast_rounds_it():
    """An fp32 y (GDN) rounded inside the program (calculate_typecast_fp32_to_fp16b: + 0x7fff + lsb, the low 16 bits
    cleared, the rounding _round_bf16_rne_bits emulates) gives the write of the typecast y bit for bit; using the fp32
    y unrounded would not (so the check can fail)."""
    g = torch.Generator().manual_seed(2)
    hidden = HIDDEN_TILES * TILE
    h = torch.zeros(TILE, STREAMS * hidden)
    y = torch.zeros(TILE, hidden)
    gains = torch.zeros(TILE, TILE)
    h[:USERS] = ref.bf16(torch.randn(USERS, STREAMS * hidden, generator=g))
    y[:USERS] = torch.randn(USERS, hidden, generator=g)  # fp32 values, most not bf16
    gains[:USERS, :STREAMS] = ref.bf16(torch.sigmoid(torch.randn(USERS, STREAMS, generator=g)))
    assert not torch.equal(ref.bf16(y), y)
    expected = ref.hc_write(h, ref.bf16(y), gains, STREAMS)  # ttnn.typecast, then the write
    folded = _emulate_write_stage(h, y, gains, STREAMS, HIDDEN_TILES, block_fp32=True)
    torch.testing.assert_close(folded, expected, rtol=0, atol=0)
    unrounded = ((2.0 * y.double().repeat(1, STREAMS)) * _expand_gains(gains, hidden) + h.double()).float()
    assert not torch.equal(_round_bf16_rne_bits(unrounded), expected)


def _expand_gains(gains, hidden):
    """gains [32, 32] -> [32, S*H]: stream s's gain over its hidden columns."""
    return gains[:, :STREAMS].double().repeat_interleave(hidden, dim=1)


# ------------------------------------------------------------------------------------------------- DecodeBoundary


class _StubHC:
    def __init__(self, combine=True, fused=True, read_v2=False):
        self.fused, self.combine, self.read_v2 = fused, combine, read_v2
        self.calls = []

    def runs_read_v2(self, h):
        return self.fused and self.read_v2

    def forward_post(self, h, y, gains):
        self.calls.append("post")
        return "h_new"

    def forward_pre(self, h):
        self.calls.append("pre")
        return "x", "gains_next"


class _StubTensor:
    """What the supports checks read of a tensor: one tile row [1, 1, rows, width] TILE, interleaved."""

    def __init__(self, width, dtype, rows=USERS):
        self.shape, self.padded_shape = (1, 1, rows, width), (1, 1, TILE, width)
        self.dtype, self.layout = dtype, ttnn.TILE_LAYOUT

    def is_sharded(self):
        return False


def _write_operands(block_dtype):
    hidden = HIDDEN_TILES * TILE
    return (
        _StubTensor(STREAMS * hidden, ttnn.bfloat16),
        _StubTensor(hidden, block_dtype),
        _StubTensor(TILE, ttnn.bfloat16),
    )


def test_the_write_stage_takes_an_fp32_block_output_the_separate_write_does_not():
    assert hc_read.write_supports(*_write_operands(ttnn.bfloat16), STREAMS)
    assert hc_read.write_supports(*_write_operands(ttnn.float32), STREAMS)
    assert not hc_read.write_supports(*_write_operands(ttnn.bfloat8_b), STREAMS)
    # The separate write (and the staged mode) still takes bf16 only: forward_post typecasts an fp32 y first.
    assert hc_write.supports(*_write_operands(ttnn.bfloat16), STREAMS)
    assert not hc_write.supports(*_write_operands(ttnn.float32), STREAMS)


@pytest.mark.parametrize("read_v2", [False, True], ids=["programs_a_b", "hc_read_v2"])
def test_fused_write_passes_an_fp32_block_output_without_a_typecast(monkeypatch, read_v2):
    """The fused_write mode hands the GDN's fp32 y to program A (or the merged read, where the read hyper-connection
    runs it) as it is (no separate typecast program, no bf16 copy of y): the program rounds it."""
    h, y, gains = _write_operands(ttnn.float32)
    seen = {}

    def read_a(h_in, scale, w_di, streams, eps, inject, write=None):
        seen["write"] = write
        return "h_new", "xn", "act", "gains_next"

    def read_v2_program(h_in, scale, w_di, w_up, streams, eps, inject, write=None):
        seen["write"] = write
        return "h_new", "x", "gains_next"

    def no_typecast(*args, **kwargs):
        raise AssertionError("the fused_write mode must not typecast the block output")

    monkeypatch.setattr(bd, "fused_supports", lambda *args: True)
    monkeypatch.setattr(hc_read, "hc_read_a", read_a)
    monkeypatch.setattr(hc_read, "hc_read_b", lambda act, xn, w_up, streams: "x")
    monkeypatch.setattr(hc_read, "hc_read_v2", read_v2_program)
    monkeypatch.setattr(ttnn, "typecast", no_typecast)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    read = _StubHC(read_v2=read_v2)
    read.hc_count, read.norm_scale_all, read.w_di, read.w_up, read.eps = STREAMS, "scale", "w_di", "w_up", 1e-6
    boundary = bd.DecodeBoundary(mesh=None, kind=bd.REDUCE, mode=bd.FUSED_WRITE)
    assert boundary(h, gains, _StubHC(), read, y=y) == ("h_new", "x", "gains_next")
    assert seen["write"].y is y and seen["write"].gains is gains


def test_fused_write_runs_the_staged_path_where_the_programs_do_not_fit(expect_error):
    """With hyper-connections that are not fused (or prefill shapes) the fused_write mode is the separate write and
    read, unchanged."""
    boundary = bd.DecodeBoundary(mesh=None, kind=bd.REDUCE)
    assert boundary.mode == bd.FUSED_WRITE
    write, read = _StubHC(fused=False), _StubHC(fused=False)
    assert boundary("h", "g", write, read, y="y") == ("h_new", "x", "gains_next")
    assert write.calls == ["post"] and read.calls == ["pre"]
    with expect_error(ValueError, "boundary mode"):
        bd.DecodeBoundary(mesh=None, kind=bd.REDUCE, mode="fused")
