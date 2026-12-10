# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A row-major operand beside a tile one, in either position.

Regime row_major_tilize (add_program_artifacts._tilize_artifacts): the row-major operand's rows are gathered by its
reader into one ring entry per unit (a chunk of one tile-row), tilized on the NEO (compute_kernel_lib::tilize), and
added by the stream path's chain; the result is in tile layout. One dispatch.

1. [1,3,32,64], in either position, in every placement, bfloat16 (both DEST widths) and float32 (exact: the tilize
   to DEST keeps all 32 bits).
2. Ragged shapes (padding rows and columns, rank 1 and 2), a row split into several units (chunk_tiles), blocks of
   several units (tilize_block_units), and every thread plan into a sentinel (a NEO or a hart that did not run leaves
   tiles unwritten; padded rounds store a unit twice).
3. Placement of the result (where the first operand is, also beside a sharded row-major operand), arguments that
   compose (dtype=, an activation, output_tensor), and the refusals that stay (a broadcast beside a tile operand).
4. One device session: a tt-metal program before, an untagged one (to_layout) after.
5. The row-major reader's own thread count, the DEST groups per block and the plan's C cap.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL, placement_of, put
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import core_set_for, create_program_artifacts, select_regime

WORDS = ("DRAM", "L1", "height", "width", "block")


def _put(t, device, layout, word="DRAM", dtype=ttnn.bfloat16):
    return put(t, device, dtype, word, layout)


def _operands(device, shape, rows="b", word="DRAM", dtype=ttnn.bfloat16, seed=0):
    """a and b of `shape` placed at `word`, the `rows` one row-major; with the float64 values they hold."""
    torch.manual_seed(seed)
    ta, tb = torch.randn(shape), torch.randn(shape)
    la = ttnn.ROW_MAJOR_LAYOUT if rows == "a" else ttnn.TILE_LAYOUT
    lb = ttnn.ROW_MAJOR_LAYOUT if rows == "b" else ttnn.TILE_LAYOUT
    a, b = _put(ta, device, la, word, dtype), _put(tb, device, lb, word, dtype)
    return a, b, ttnn.to_torch(a).double(), ttnn.to_torch(b).double()


def _check(out, expected64, dtype):
    got = ttnn.to_torch(out).double()
    assert out.layout == ttnn.TILE_LAYOUT  # a tile operand makes the result a tile one
    assert tuple(got.shape) == tuple(expected64.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    if dtype == ttnn.float32:
        diff = got != expected64.to(torch.float32).double()
        assert not diff.any(), f"{int(diff.sum())} of {diff.numel()} differ (max {(got - expected64).abs().max()})"
    else:
        expected = expected64.to(torch.bfloat16).double()
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def _config(fp32_dest_acc_en):
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en)


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("rows", ["b", "a"])
@pytest.mark.parametrize(
    "dtype, acc",
    [(ttnn.bfloat16, True), (ttnn.bfloat16, False), (ttnn.float32, True)],
    ids=["bf16", "bf16-acc16", "f32"],
)
def test_every_placement(device, word, rows, dtype, acc):
    """[1,3,32,64] with one operand row-major, in every placement, either position."""
    a, b, ta, tb = _operands(device, (1, 3, 32, 64), rows, word, dtype)
    out = add(a, b, compute_kernel_config=_config(acc))
    _check(out, ta + tb, dtype)
    assert placement_of(out) == (
        "L1" if word != "DRAM" else "DRAM",
        word if word in ("height", "width", "block") else "interleaved",
    )  # where the first operand is


SHAPES = {
    "ragged": (1, 1, 17, 50),  # padding rows and columns: the edge entry zeroed
    "rank2-w": (32, 17),
    "rank2-h": (17, 64),
    "rank1": (512,),
    "images": (2, 3, 40, 96),  # several images, each with a padded last tile-row
    "wide": (1, 1, 64, 1024),
}


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("rows", ["b", "a"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
def test_shapes(device, shape, rows, dtype):
    a, b, ta, tb = _operands(device, SHAPES[shape], rows, "DRAM", dtype)
    _check(add(a, b), ta + tb, dtype)


@pytest.mark.parametrize("word", ["DRAM", "L1", "width"])
@pytest.mark.parametrize(
    "threads", [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2)], ids=lambda p: "R%dC%dW%d" % p
)
@pytest.mark.parametrize(
    "knobs", [{}, {"chunk_tiles": 1}, {"chunk_tiles": 1, "tilize_block_units": 3}], ids=["row", "chunk1", "block3"]
)
def test_every_thread_ran(device, word, threads, knobs):
    """Every NEO, reader hart and writer hart of the plan ran: the result goes into a sentinel tensor, and a unit
    nobody computed or stored stays SENTINEL. 13 tile-rows of 3 tiles: rounds that run out (padding) at C = 2, 4."""
    shape = (1, 1, 13 * 32 - 5, 96)
    a, b, ta, tb = _operands(device, shape, "b", word)
    out = _put(torch.full(shape, SENTINEL), device, ttnn.TILE_LAYOUT, "DRAM")
    spec, _, _ = create_program_artifacts(
        a, b, out, default_compute_kernel_config(), core_set=core_set_for(device), threads=threads, **knobs
    )
    assert {k.unique_id: k.num_threads for k in spec.kernels} == {
        "reader_a": threads[0],
        "reader_b": threads[0],
        "compute": threads[1],
        "writer": threads[2],
    }
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), threads=threads, **knobs)
    _check(out, ta + tb, ttnn.bfloat16)


# The row-major reader's own thread count (tilize_rows_threads), the add chain's DEST groups
# (tilize_sync_tiles) and the auto plan's C cap (TILIZE_MAX_COMPUTE_THREADS).
@pytest.mark.parametrize("word", ["DRAM", "width"])
@pytest.mark.parametrize("rows", ["b", "a"])
@pytest.mark.parametrize("sync", [None, 1, 2], ids=["chosen", "sync1", "sync2"])
def test_rows_threads(device, word, rows, sync):
    """Four row-reader threads beside one tile-reader and one writer thread at C = 4, units of 2 tiles (two pieces
    per row on a width shard), into a sentinel: 13 tile-rows of 4 tiles, the last padded, rounds that run out."""
    shape = (1, 1, 13 * 32 - 5, 128)
    a, b, ta, tb = _operands(device, shape, rows, word)
    out = _put(torch.full(shape, SENTINEL), device, ttnn.TILE_LAYOUT, "DRAM")
    knobs = {"threads": (1, 4, 1), "tilize_rows_threads": 4, "chunk_tiles": 2, "sync_tiles": sync}
    spec, _, _ = create_program_artifacts(
        a, b, out, default_compute_kernel_config(), core_set=core_set_for(device), **knobs
    )
    tile_reader = "reader_a" if rows == "b" else "reader_b"
    assert {k.unique_id: k.num_threads for k in spec.kernels} == {
        f"reader_{rows}": 4,
        tile_reader: 1,
        "compute": 4,
        "writer": 1,
    }
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    _check(out, ta + tb, ttnn.bfloat16)


def test_groups_and_plan(device):
    """The DEST group per block and plan (host only), and the C cap on a call of four units per cluster."""
    from types import SimpleNamespace

    from ttnn.operations.generated.add.add_program_artifacts import tilize_sync_tiles

    bf16, f32 = SimpleNamespace(dtype=ttnn.bfloat16), SimpleNamespace(dtype=ttnn.float32)
    assert [tilize_sync_tiles(bf16, (2, 2, 2), n) for n in (4, 8, 16, 32, 64)] == [1, 2, 4, 8, 8]
    assert tilize_sync_tiles(bf16, (1, 1, 1), 32) == 1  # DRAM-bound plan
    assert tilize_sync_tiles(f32, (2, 2, 2), 32) == 2  # vector-unit add
    assert tilize_sync_tiles(bf16, (2, 2, 2), 32, out_dtype=ttnn.float32) == 2  # a float32 result: the wide sum
    assert tilize_sync_tiles(bf16, (2, 2, 2), 32, ((), ("relu",), ())) == 1  # a list on an operand
    assert tilize_sync_tiles(bf16, (2, 2, 2), 32, (("relu",), (), ())) == 8  # RELU on the sum: the packer's clamp
    a, b, _, _ = _operands(device, (1, 1, 4096, 256), "b", "L1")
    out = _put(torch.zeros(1, 1, 4096, 256), device, ttnn.TILE_LAYOUT, "L1")
    spec, _, _ = create_program_artifacts(a, b, out, default_compute_kernel_config(), core_set=core_set_for(device))
    assert {k.unique_id: k.num_threads for k in spec.kernels}["compute"] == 2


def test_regime_and_plan(device):
    a, b, _, _ = _operands(device, (1, 3, 32, 64), "b", "L1")
    out = add(a, ttnn.to_layout(b, ttnn.TILE_LAYOUT))  # a tile result to stand for the call's
    assert select_regime("none", (a, b, out), core_set_for(device)) == "row_major_tilize"
    assert select_regime("none", (b, a, out), core_set_for(device)) == "row_major_tilize"
    spec, _, _ = create_program_artifacts(a, b, out, default_compute_kernel_config(), core_set=core_set_for(device))
    assert {k.unique_id for k in spec.kernels} == {"reader_a", "reader_b", "compute", "writer"}


def test_arguments_compose(device):
    """dtype=float32 from bfloat16 operands (exact), an activation on the sum and on the row-major operand, the result
    into a caller's tensor and into the tile operand itself, a memory_config elsewhere."""
    a, b, ta, tb = _operands(device, (1, 1, 64, 128), "b", "DRAM")
    _check(add(a, b, dtype=ttnn.float32), ta + tb, ttnn.float32)
    relu = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
    _check(add(a, b, activations=relu), (ta + tb).clamp(min=0), ttnn.bfloat16)
    _check(add(a, b, input_tensor_b_activations=[ttnn.UnaryOpType.RELU]), ta + tb.clamp(min=0), ttnn.bfloat16)
    out = add(a, b, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    _check(out, ta + tb, ttnn.bfloat16)
    given = _put(torch.full((1, 1, 64, 128), SENTINEL), device, ttnn.TILE_LAYOUT, "L1")
    assert add(a, b, output_tensor=given) is given
    _check(given, ta + tb, ttnn.bfloat16)
    assert add(a, b, output_tensor=a) is a
    _check(a, ta + tb, ttnn.bfloat16)


def test_refusals_that_stay(device, expect_error):
    a, b, _, _ = _operands(device, (1, 1, 32, 64), "b", "DRAM")
    # (two row-major operands, and a number beside a row-major tensor, are served: test_add_row_major_operands.py)
    with expect_error(NotImplementedError, "add: unsupported combination"):
        add(a, _put(torch.randn(1, 1, 1, 64), device, ttnn.ROW_MAJOR_LAYOUT))  # a broadcast
    with expect_error(SupportRefusal, "add: a row-major output_tensor is refused"):
        add(a, b, output_tensor=b)


def test_one_device_session(device):
    """A tt-metal program before the op, an untagged one (to_layout) after it, in one session."""
    a, b, ta, tb = _operands(device, (1, 1, 64, 128), "b", "DRAM")
    ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)
    out = add(a, b)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    expected = (ta + tb).to(torch.bfloat16)
    assert torch.allclose(ttnn.to_torch(rm).double(), expected.double(), rtol=2**-7, atol=1e-6)
    a2, b2, ta2, tb2 = _operands(device, (1, 1, 64, 128), "a", "L1", seed=1)
    _check(add(a2, b2), ta2 + tb2, ttnn.bfloat16)
