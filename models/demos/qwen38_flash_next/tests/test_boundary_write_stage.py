# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The boundary's fused stage 1 on the host (Task 113): the hyper-connection write folded in front of the read's
program A (tt/fused/hc_read.py read_a_program(write=True), kernels/hc_read/norm_*.cpp + write_addcmul.h).

Without a device: the program descriptor is built from fake addresses and accessor args and checked against what the
kernels read (named args, runtime-arg positions, CBs), and the kernels' per-worker math (the gain column move, the
fp32 multiply-add, the round to nearest even) is emulated in torch and compared bitwise with the write of
tests/boundary_reference.py (= tt/fused/hc_write.py)."""

import re
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import boundary_reference as ref
from models.demos.qwen38_flash_next.tt.fused import boundary as bd
from models.demos.qwen38_flash_next.tt.fused import hc_read
from models.demos.qwen38_flash_next.tt.fused import program as fp

STREAMS, HIDDEN_TILES, DI_TILES, USERS = 4, 80, 11, 4
BLACKHOLE_GRID = ttnn.CoreCoord(12, 10)
TILE = ttnn.TILE_SIZE
NAMES = ("h", "scale", "w_di", "xn", "act", "gains", "y", "write_gains", "h_out")
READER_ARGS, READER_WRITE_ARGS = 5, 4  # norm_reader.cpp: 0..4, then (fuse_write) 5..8


def _io():
    """Distinct fake addresses and one-int accessor args per tensor, so every position can be traced back."""
    return hc_read.ReadAIO(
        addresses={n: 0x10000 * (i + 1) for i, n in enumerate(NAMES)},
        accessors={n: [100 + i] for i, n in enumerate(NAMES)},
    )


def _program(write, inject=True):
    noc = {}

    def noc_xy(core):  # a fake, distinct NoC coordinate per logical core
        return noc.setdefault((core.x, core.y), (core.x + 1, core.y + 16))

    return hc_read.read_a_program(BLACKHOLE_GRID, noc_xy, STREAMS, HIDDEN_TILES, DI_TILES, 1e-6, inject, _io(), write)


def _args(kernel, core):
    return list(kernel.runtime_args[core.x][core.y])


def _named(kernel):
    return dict(kernel.named_compile_time_args)


@pytest.mark.parametrize("write", [False, True], ids=["read_only", "with_write"])
def test_every_named_arg_a_kernel_reads_is_passed(write):
    """Each kernel source's get_named_compile_time_arg_val names are in its descriptor (a missing one fails the JIT
    compile on the device, also on the path that does not use it: if constexpr does not discard it here)."""
    kernels, _, _ = _program(write)
    root = fp.REPO_ROOT
    for kernel in kernels:
        source = (root / kernel.kernel_source).read_text()
        wanted = set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', source))
        missing = wanted - set(_named(kernel))
        assert not missing, f"{Path(kernel.kernel_source).name}: named args not passed: {sorted(missing)}"
        if "norm_" in kernel.kernel_source:
            assert _named(kernel)["fuse_write"] == int(write)


@pytest.mark.parametrize("write", [False, True], ids=["read_only", "with_write"])
def test_the_runtime_and_accessor_args_are_where_the_kernels_read_them(write):
    kernels, cbs, _ = _program(write)
    reader, writer = kernels[0], kernels[1]
    io = _io()
    workers, _, cps = hc_read.layout(STREAMS, HIDDEN_TILES, DI_TILES, BLACKHOLE_GRID)
    # Accessor args chained in the kernels' order; the write's are placeholders (the residual's / xn's) without it.
    write_acc = io.accessors["y"] + io.accessors["write_gains"] if write else io.accessors["h"] * 2
    assert (
        list(reader.compile_time_args) == io.accessors["h"] + io.accessors["scale"] + io.accessors["w_di"] + write_acc
    )
    assert list(writer.compile_time_args) == io.accessors["xn"] + (
        io.accessors["h_out"] if write else io.accessors["xn"]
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


def test_the_write_cbs_do_not_collide_and_fit_l1():
    tables = (hc_read.WORKER_CBS, hc_read.SHARED_CBS, hc_read.REDUCER_CBS, hc_read.WRITE_CBS)
    indices = [index for table in tables for index, _, _ in table.values()]
    assert len(indices) == len(set(indices)) and max(indices) < fp.CB_COUNT
    _, cbs, _ = _program(write=True)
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


def _emulate_write_stage(h, y, gains, streams, hidden_tiles):
    """h [32, S*H], y [32, H], gains [32, 32] (one padded tile row each, bf16 values) -> h' as the workers make it."""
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


# ------------------------------------------------------------------------------------------------- DecodeBoundary


class _StubHC:
    def __init__(self, combine=True, fused=True):
        self.fused, self.combine = fused, combine
        self.calls = []

    def forward_post(self, h, y, gains):
        self.calls.append("post")
        return "h_new"

    def forward_pre(self, h):
        self.calls.append("pre")
        return "x", "gains_next"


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
