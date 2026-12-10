# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two row-major operands, and a row-major tensor beside a number.

Regime row_major_tilize (add_program_artifacts._tilize_artifacts) with a row-major result: each row-major operand's
rows are gathered per unit by its reader (broadcast over rows and leading dims by the gather's addresses; a column
operand one element per row), tilized on the NEO, added by the stream path's chain (a column operand with a column
broadcast on the vector unit, a number with the scalar broadcast), the sum untilized on the NEO into one ring entry
per unit, and its rows scattered to the result's pages by the writer. One dispatch.

1. One shape of each alignment and rank in every placement, bfloat16 (both DEST widths) and float32 (exact).
2. Every broadcast, a number, `dtype=` both ways, the fused activations, `memory_config=`.
3. Every thread plan into a sentinel (a NEO or a hart that did not run leaves rows unwritten; padded rounds store a
   unit twice), units narrower than a row, blocks of several units.
4. The refusals that stay: a row-major output_tensor, an output_tensor beside two row-major operands, an MX dtype
   with a row-major result.
5. One device session: a tt-metal program before, and one after.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import (
    SENTINEL,
    activated,
    number_as_computed,
    pcc,
    placement_of,
    put,
    sharded_memory_config,
)
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import core_set_for, create_program_artifacts, select_regime

RM = ttnn.ROW_MAJOR_LAYOUT
WORDS = ("DRAM", "L1", "height", "width", "block")


def _put(t, device, word="DRAM", dtype=ttnn.bfloat16):
    return put(t, device, dtype, word, RM)


def _operands(device, a_shape, b_shape, word="DRAM", dtype=ttnn.bfloat16, seed=0, b_word=None):
    torch.manual_seed(seed)
    a = _put(torch.randn(a_shape), device, word, dtype)
    b = _put(torch.randn(b_shape), device, b_word or word, dtype)
    return a, b, ttnn.to_torch(a).double(), ttnn.to_torch(b).double()


def _check(out, expected64, out_dtype, layout=RM):
    got = ttnn.to_torch(out).double()
    assert out.layout == layout  # row-major when both operands are
    assert tuple(got.shape) == tuple(expected64.shape), (tuple(got.shape), tuple(expected64.shape))
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    if out_dtype == ttnn.float32:
        diff = got != expected64.to(torch.float32).double()
        assert not diff.any(), f"{int(diff.sum())} of {diff.numel()} differ (max {(got - expected64).abs().max()})"
    else:
        expected = expected64.to(torch.bfloat16).double()
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def _config(fp32_dest_acc_en):
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en)


DTYPES = [(ttnn.bfloat16, True), (ttnn.bfloat16, False), (ttnn.float32, True)]
DTYPE_IDS = ["bf16", "bf16-acc16", "f32"]

# Row-major pairs (a, b): of one shape, and of every broadcast.
PAIRS = {
    "tile": ((1, 1, 32, 64), (1, 1, 32, 64)),
    "ragged": ((1, 1, 17, 50), (1, 1, 17, 50)),
    "rank2-w": ((32, 17), (32, 17)),
    "rank2-h": ((17, 64), (17, 64)),
    "rank1": ((512,), (512,)),
    "rank6": ((2, 2, 1, 2, 17, 50), (2, 2, 1, 2, 17, 50)),
    "images": ((1, 2, 400), (1, 2, 400)),
    "over_w": ((1, 1, 32, 64), (1, 1, 32, 1)),
    "over_w_a": ((1, 1, 32, 1), (1, 1, 32, 64)),
    "over_h": ((2, 4, 128, 512), (2, 4, 1, 512)),
    "over_h_a": ((1, 512), (128, 512)),
    "bias_rank1": ((1, 1, 128, 512), (512,)),
    "over_hw": ((1, 1, 64, 128), (1, 1, 1, 1)),
    "col_row": ((1, 1, 32, 1), (1, 1, 1, 64)),
    "leading": ((4, 8, 32, 64), (32, 64)),
    "rank5": ((2, 1, 2, 32, 64), (1, 3, 2, 32, 64)),
    "rank7": ((1, 2, 1, 1, 2, 32, 32), (2, 1, 1, 2, 32, 32)),
}


@pytest.mark.parametrize("pair", list(PAIRS))
@pytest.mark.parametrize("dtype, acc", DTYPES, ids=DTYPE_IDS)
def test_pairs(device, pair, dtype, acc):
    a_shape, b_shape = PAIRS[pair]
    a, b, ta, tb = _operands(device, a_shape, b_shape, "DRAM", dtype)
    _check(add(a, b, compute_kernel_config=_config(acc)), ta + tb, dtype)


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("pair", ["tile", "ragged", "over_h", "over_w_a", "col_row", "images"])
@pytest.mark.parametrize("dtype, acc", DTYPES, ids=DTYPE_IDS)
def test_placements(device, word, pair, dtype, acc):
    """Both operands placed alike at `word`; the result where the first operand is, row-major."""
    a_shape, b_shape = PAIRS[pair]
    a, b, ta, tb = _operands(device, a_shape, b_shape, word, dtype)
    out = add(a, b, compute_kernel_config=_config(acc))
    _check(out, ta + tb, dtype)
    assert placement_of(out)[0] == ("DRAM" if word == "DRAM" else "L1")


@pytest.mark.parametrize("b_word", WORDS)
@pytest.mark.parametrize("word", ["DRAM", "height"])
def test_operands_placed_apart(device, word, b_word):
    a, b, ta, tb = _operands(device, (1, 1, 64, 256), (1, 1, 64, 256), word, b_word=b_word)
    _check(add(a, b), ta + tb, ttnn.bfloat16)


@pytest.mark.parametrize("shape", [(1, 1, 32, 64), (32, 17), (2, 1, 64, 128)])
@pytest.mark.parametrize("word", ["DRAM", "L1", "height"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
def test_number(device, shape, word, dtype):
    """A number beside a row-major tensor counts as row-major: the result is row-major."""
    torch.manual_seed(1)
    a = _put(torch.randn(shape), device, word, dtype)
    ta = ttnn.to_torch(a).double()
    number = 2.37
    _check(add(a, number), ta + number_as_computed(number, dtype), dtype)


@pytest.mark.parametrize(
    "dtype, out_dtype", [(ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.bfloat16), (ttnn.bfloat16, ttnn.bfloat16)]
)
@pytest.mark.parametrize("pair", ["tile", "over_h"])
def test_result_dtype(device, dtype, out_dtype, pair):
    a_shape, b_shape = PAIRS[pair]
    a, b, ta, tb = _operands(device, a_shape, b_shape, "DRAM", dtype)
    out = add(a, b, dtype=out_dtype)
    assert out.dtype == out_dtype
    _check(out, ta + tb, out_dtype)


ACTS = {
    "relu": ([ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)], None, None, lambda a, b: torch.relu(a + b)),
    "silu": ([ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)], None, None, lambda a, b: activated(a + b, "silu")),
    "relu_ab": (None, [ttnn.UnaryOpType.RELU], [ttnn.UnaryOpType.RELU], lambda a, b: torch.relu(a) + torch.relu(b)),
    "gelu_a": (None, [ttnn.UnaryOpType.GELU], None, lambda a, b: activated(a, "gelu") + b),
    "tanh_b": (None, None, [ttnn.UnaryOpType.TANH], lambda a, b: a + torch.tanh(b)),
}


@pytest.mark.parametrize("act", list(ACTS))
@pytest.mark.parametrize("pair", ["tile", "over_w"])
def test_activations(device, act, pair):
    on_sum, on_a, on_b, ref = ACTS[act]
    a_shape, b_shape = PAIRS[pair]
    a, b, ta, tb = _operands(device, a_shape, b_shape)
    out = add(a, b, activations=on_sum, input_tensor_a_activations=on_a, input_tensor_b_activations=on_b)
    got = ttnn.to_torch(out).double()
    assert out.layout == RM
    expected = ref(ta, tb)
    assert pcc(got, expected) > 0.997


@pytest.mark.parametrize("word", ["DRAM", "L1", "L1/height", "L1/width", "L1/block", "L1/height/auto"])
def test_memory_config(device, word):
    """`memory_config=` places the row-major result exactly there."""
    shape = (1, 1, 64, 128)
    a, b, ta, tb = _operands(device, shape, shape, "L1")
    if word in ("DRAM", "L1"):
        config = {"L1": ttnn.L1_MEMORY_CONFIG, "DRAM": ttnn.DRAM_MEMORY_CONFIG}[word]
    elif word.endswith("auto"):
        config = ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG
    else:
        config = sharded_memory_config(word.split("/")[1], shape, RM, device)
    out = add(a, b, memory_config=config)
    _check(out, ta + tb, ttnn.bfloat16)
    if not word.endswith("auto"):
        assert out.memory_config() == config


def test_empty(device):
    a = ttnn.from_torch(torch.zeros((1, 1, 0, 32)), dtype=ttnn.bfloat16, layout=RM, device=device)
    out = add(a, a)
    assert out.layout == RM and tuple(out.shape) == (1, 1, 0, 32)


@pytest.mark.parametrize("word", ["DRAM", "width"])
@pytest.mark.parametrize(
    "threads", [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (1, 4, 2)], ids=lambda p: "R%dC%dW%d" % p
)
@pytest.mark.parametrize(
    "knobs", [{}, {"chunk_tiles": 1}, {"chunk_tiles": 1, "tilize_block_units": 3}], ids=["row", "chunk1", "block3"]
)
@pytest.mark.parametrize("pair", ["same", "over_h", "over_w"])
def test_every_thread_ran(device, word, threads, knobs, pair):
    """Every NEO, reader hart and writer hart of the plan ran: the result goes into a sentinel tensor, and a unit
    nobody computed or stored stays SENTINEL. 13 tile-rows of 3 tiles: rounds that run out (padding) at C = 2, 4."""
    shape = (1, 1, 13 * 32 - 5, 96)
    b_shape = {"same": shape, "over_h": (1, 1, 1, 96), "over_w": (1, 1, 13 * 32 - 5, 1)}[pair]
    a, b, ta, tb = _operands(device, shape, b_shape, word, b_word="DRAM")
    out = _put(torch.full(shape, SENTINEL), device, "DRAM")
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


# Direct mode's handshake quantum (tilize_push_tiles, add_tilize::piece_quantum). Pieces of 1 to cw
# pseudo-tiles; rows narrower than a pseudo-tile (13 tile-rows of 3 tiles, ragged), a row of two pseudo-tiles with more
# pieces than transaction ids ([64, 2048]: 64 pieces, 8 ids), a row that straddles pseudo-tiles (33 tiles); plans with a
# DM thread per NEO (pieces) and without (the whole unit), into a sentinel.
PUSH_SHAPES = {"ragged": (1, 1, 13 * 32 - 5, 96), "wide": (1, 1, 64, 2048), "straddle": (1, 1, 40, 1056)}


@pytest.mark.parametrize("word", ["DRAM", "L1", "width"])
@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 2), (1, 2, 1)], ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("push", [1, 2, 4])
@pytest.mark.parametrize("shape", list(PUSH_SHAPES))
def test_push_pieces(device, shape, push, threads, word):
    shape = PUSH_SHAPES[shape]
    a, b, ta, tb = _operands(device, shape, shape, word)
    out = _put(torch.full(shape, SENTINEL), device, "DRAM")
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), threads=threads, tilize_push_tiles=push)
    _check(out, ta + tb, ttnn.bfloat16)


# Bank-run units (tilize_bank_runs, add_tilize::bank_span): 32 consecutive pages of one bank per unit,
# one transfer each. Rows that fill banks evenly and not ([411, 96]: a bank's last chunk short, some banks one row
# more), images, a number, a float32 result; plans with and without a DM thread per NEO, pieces; into a sentinel in the
# operands' buffer. [1, 2, 400] in DRAM has padded row pages (800 B, 64 B alignment): tile-row units.
BANK_SHAPES = {
    "tall": (1, 1, 2048, 256),
    "ragged": (1, 1, 13 * 32 - 5, 96),
    "images": (2, 3, 40, 96),
    "w400": (1, 2, 400),
}


@pytest.mark.parametrize("word", ["DRAM", "L1"])
@pytest.mark.parametrize(
    "threads",
    [None, (1, 1, 1), (2, 2, 2), (1, 2, 1), (1, 4, 1)],
    ids=lambda p: "auto" if p is None else "R%dC%dW%d" % p,
)
@pytest.mark.parametrize("push", [None, 1])
@pytest.mark.parametrize("case", ["bf16", "number", "into-f32", "f32"])
@pytest.mark.parametrize("shape", list(BANK_SHAPES))
def test_bank_runs(device, shape, case, push, threads, word):
    """... and nothing outside the result written: the operands and two sentinel tensors allocated around the result
    in its buffer hold what they held (a run's span is its pages, not its block's rows: W = 400 is not 32-aligned)."""
    from ttnn.operations.generated.add.add_program_artifacts import bank_run_banks

    shape = BANK_SHAPES[shape]
    dtype = ttnn.float32 if case == "f32" else ttnn.bfloat16
    a, b, ta, tb = _operands(device, shape, shape, word, dtype)
    if case == "number":
        b, tb = 0.71, number_as_computed(0.71, ttnn.bfloat16)
    out_dtype = ttnn.float32 if case in ("into-f32", "f32") else ttnn.bfloat16
    before = _put(torch.full(shape, SENTINEL), device, word, out_dtype)
    out = _put(torch.full(shape, SENTINEL), device, word, out_dtype)
    after = _put(torch.full(shape, SENTINEL), device, word, out_dtype)
    tensors = [a, out] if case == "number" else [a, b, out]
    eligible = not (word == "DRAM" and shape[-1] * (4 if dtype == ttnn.float32 else 2) % 64)
    assert (bank_run_banks(tensors, tuple(shape)) is not None) == eligible
    knobs = {"tilize_push_tiles": push, **({"threads": threads} if threads else {})}
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    _check(out, ta + tb, out_dtype)
    for t in (before, after):
        assert (ttnn.to_torch(t) == SENTINEL).all(), "a tensor beside the result was written"
    assert torch.equal(ttnn.to_torch(a).double(), ta)
    if case != "number":
        assert torch.equal(ttnn.to_torch(b).double(), tb)


def test_regime(device):
    a, b, _, _ = _operands(device, (1, 1, 32, 64), (1, 1, 1, 64))
    assert select_regime("over_h", (a, b, a), core_set_for(device)) == "row_major_tilize"
    assert select_regime("number", (a, 2.0, a), core_set_for(device)) == "row_major_tilize"


def test_refusals(device, expect_error):
    a, b, _, _ = _operands(device, (1, 1, 32, 64), (1, 1, 32, 64))
    # an MX tensor has no row-major form
    with expect_error(SupportRefusal, "with a row-major result is refused"):
        add(a, b, dtype=ttnn.mxfp8_e4m3)
    with expect_error(SupportRefusal, "with a row-major result is refused"):  # a number counts as row-major
        add(a, 1.0, dtype=ttnn.mxint8)
    with expect_error(SupportRefusal, "add: a row-major output_tensor is refused"):
        add(a, b, output_tensor=a)
    given = ttnn.from_torch(torch.zeros((1, 1, 32, 64)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(SupportRefusal, "add: output_tensor is refused where both operands are row-major"):
        add(a, b, output_tensor=given)
    col = _put(torch.randn(1, 1, 32, 1), device)
    # EXCLUSIONS: a float32 sum of bfloat16 operands beside a column operand
    with expect_error(NotImplementedError, "add: unsupported combination"):
        add(a, col, dtype=ttnn.float32)


def test_one_session(device):
    """A tt-metal program before, and one after (to_layout, untagged transfers), in one device session."""
    shape = (1, 1, 96, 160)
    torch.manual_seed(3)
    ta, tb = torch.randn(shape), torch.randn(shape)
    a = ttnn.to_layout(ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device), RM)
    b = _put(tb, device)
    out = add(a, b)
    tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    out2 = add(out, b)
    expected = (ttnn.to_torch(a).double() + ttnn.to_torch(b).double()).to(torch.bfloat16).double()
    _check(out, expected, ttnn.bfloat16)
    assert torch.equal(ttnn.to_torch(tiled).double(), ttnn.to_torch(out).double())
    _check(out2, expected + ttnn.to_torch(b).double(), ttnn.bfloat16)


# Row-major shards of whole tiles, a, b and the result sharded alike: regime sharded_in_place, every ring borrowed from
# its shard as pseudo-tiles (row_major_shard_group, page_as_tile): no NoC transfer.
IN_PLACE = {"height": (1, 1, 2048, 256), "width": (1, 1, 64, 1024), "block": (1, 1, 256, 256)}


@pytest.mark.parametrize("word", list(IN_PLACE))
@pytest.mark.parametrize(
    "dtype, out_dtype, b_number",
    [
        (ttnn.bfloat16, None, False),
        (ttnn.float32, None, False),
        (ttnn.bfloat16, ttnn.float32, False),
        (ttnn.bfloat16, None, True),
        (ttnn.float32, None, True),
    ],
    ids=["bf16", "f32", "bf16-into-f32", "bf16-number", "f32-number"],
)
def test_in_place(device, word, dtype, out_dtype, b_number):
    shape = IN_PLACE[word]
    torch.manual_seed(4)
    a = _put(torch.randn(shape), device, word, dtype)
    ta = ttnn.to_torch(a).double()
    if b_number:
        b, tb = 0.71, number_as_computed(0.71, dtype)
    else:
        b = _put(torch.randn(shape), device, word, dtype)
        tb = ttnn.to_torch(b).double()
    regime = select_regime("number" if b_number else "none", (a, b, a), core_set_for(device))
    assert regime == "sharded_in_place"
    out = add(a, b, dtype=out_dtype)
    assert out.memory_config() == a.memory_config()  # where the first operand is
    _check(out, ta + tb, out_dtype or dtype)
