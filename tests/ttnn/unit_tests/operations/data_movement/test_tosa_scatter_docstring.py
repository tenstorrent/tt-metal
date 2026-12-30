# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch
import ttnn

from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input
from tt_py_test_utils_common.utility_functions import is_quasar

_INPUT_TABLE = "Supported dtypes and layouts for input and source tensor values"
_INDEX_TABLE = "Supported dtypes and layouts for index tensor values"

# (N, K, C, W): sizes that are not multiples of 32, a single channel, and more than 256 rows and written rows.
_SHAPES = [(2, 37, 50, 19), (3, 8, 1, 5), (1, 300, 70, 129)]


def _index(N, K, W, seed):
    """Output rows for the W source rows of each batch, each in [0, K) and at most once per batch."""
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(K, generator=generator)[:W] for _ in range(N)])


def _docstring_nan_and_signed_zero_rule(op):
    """The (dtype, layout) pairs that the op's docstring says must not hold NaN and whose -0.0 can come out as 0.0, in
    a sentence like "``BFLOAT16`` input and source values in TILE layout must not be NaN, and ``-0.0`` can come out
    as ``0.0``"."""
    pairs = re.findall(
        r"``(\w+)`` input(?: and source)? values in (\w+) layout must not be NaN, and ``-0\.0`` can come out as ``0\.0``",
        op.__doc__,
    )
    return {(getattr(ttnn.DataType, dtype), getattr(ttnn.Layout, layout)) for dtype, layout in pairs}


# What a dtype the docstring's Quasar sentence rules out raises with on Quasar: the data format check of a dataflow
# buffer, or the dtype check of an op tosa_scatter runs (reshape, repeat).
_QUASAR_ERROR = "not supported on architecture quasar|Can only work with"


def _docstring_quasar_rules():
    """The Quasar limits in the ttnn.tosa_scatter docstring, from its sentence "On Quasar, input and source values
    can't be ``<DTYPE>`` or ``<DTYPE>``, and index values must be ``<DTYPE>``.": the input and source dtypes it rules
    out, and the index dtypes it allows. Fails the test if the sentence isn't there or names an unknown dtype."""
    doc = " ".join(ttnn.tosa_scatter.__doc__.split())
    match = re.search(r"On Quasar, input and source values can't be (.+?), and index values must be (.+?)\.", doc)
    if not match:
        pytest.fail('no "On Quasar, input and source values can\'t be ..." sentence in the ttnn.tosa_scatter docstring')
    rules = []
    for group in match.groups():
        names = re.findall(r"``(\w+)``", group)
        dtypes = {getattr(ttnn.DataType, name, None) for name in names}
        if not names or not all(isinstance(dtype, ttnn.DataType) for dtype in dtypes):
            pytest.fail(f"not a list of ttnn.DataType names in the ttnn.tosa_scatter Quasar sentence: {group!r}")
        rules.append(dtypes)
    return {"excluded_values": rules[0], "index": rules[1]}


def _index_dtype(layout):
    """``UINT32``; on Quasar, the first dtype in the docstring's index table that its Quasar sentence allows in
    ``layout``."""
    if not is_quasar():
        return ttnn.uint32
    allowed = _docstring_quasar_rules()["index"]
    for param in docstring_dtype_layout_params(ttnn.tosa_scatter, _INDEX_TABLE):
        dtype, index_layout = param.values
        if index_layout == layout and dtype in allowed:
            return dtype
    pytest.fail(f"no index dtype in {layout} that the ttnn.tosa_scatter docstring allows on Quasar")


def _expected(input_tensor, index, source):
    expected = ttnn.to_torch(input_tensor).double()
    rows = ttnn.to_torch(source).double()
    for n in range(expected.shape[0]):
        expected[n, index[n]] = rows[n]
    return expected


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.tosa_scatter))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.tosa_scatter, _INPUT_TABLE))
def test_tosa_scatter_docstring_supported_inputs(dtype, layout, buffer_type, device, expect_error):
    """Runs every input and source dtype and layout and every interleaved buffer type the ttnn.tosa_scatter docstring
    lists, with a UINT32 index, with values over each dtype's whole range, leaving out NaN and comparing zeros without
    their sign where the docstring says so. On Quasar, the index takes the dtype the docstring's Quasar sentence allows,
    and input and source values in a dtype that sentence rules out must raise."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    if is_quasar() and dtype in _docstring_quasar_rules()["excluded_values"]:
        N, K, C, W = _SHAPES[1]
        input_tensor, source = (
            ttnn.from_torch(
                full_range_input(shape, dtype, nan=False),
                dtype=dtype,
                layout=layout,
                device=device,
                memory_config=memory_config,
            )
            for shape in ((N, K, C), (N, W, C))
        )
        index_tensor = ttnn.from_torch(
            _index(N, K, W, seed=0).to(torch.int32), dtype=_index_dtype(layout), layout=layout, device=device
        )
        with expect_error(RuntimeError, _QUASAR_ERROR):
            ttnn.tosa_scatter(input_tensor, index_tensor, source, memory_config=memory_config)
        return
    exact = (dtype, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.tosa_scatter)
    for case, (N, K, C, W) in enumerate(_SHAPES):
        index = _index(N, K, W, seed=case)
        input_tensor = ttnn.from_torch(
            full_range_input((N, K, C), dtype, seed=case, nan=exact),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
        )
        source = ttnn.from_torch(
            full_range_input((N, W, C), dtype, seed=case + 100, nan=exact),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
        )
        index_tensor = ttnn.from_torch(
            index.to(torch.int32), dtype=_index_dtype(layout), layout=layout, device=device, memory_config=memory_config
        )

        output = ttnn.tosa_scatter(input_tensor, index_tensor, source, memory_config=memory_config)

        assert output.dtype == dtype
        assert output.layout == layout
        assert output.memory_config().buffer_type == buffer_type
        assert_exact(_expected(input_tensor, index, source), ttnn.to_torch(output), signed_zeros=exact)


@pytest.mark.parametrize("index_dtype, index_layout", docstring_dtype_layout_params(ttnn.tosa_scatter, _INDEX_TABLE))
def test_tosa_scatter_docstring_supported_index_inputs(index_dtype, index_layout, device, expect_error):
    """Runs every index dtype and layout the ttnn.tosa_scatter docstring lists, with a BFLOAT16 input and source in
    both layouts, in L1 and with the default memory_config, which uses the input's. On Quasar, an index dtype the
    docstring's Quasar sentence doesn't allow must raise."""
    check_readable(index_dtype, index_layout)
    N, K, C, W = _SHAPES[0]
    index = _index(N, K, W, seed=0)
    if is_quasar() and index_dtype not in _docstring_quasar_rules()["index"]:
        input_tensor = ttnn.from_torch(torch.ones((N, K, C), dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
        source = ttnn.from_torch(torch.ones((N, W, C), dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
        index_tensor = ttnn.from_torch(index.to(torch.int32), dtype=index_dtype, layout=index_layout, device=device)
        with expect_error(RuntimeError, _QUASAR_ERROR):
            ttnn.tosa_scatter(input_tensor, index_tensor, source)
        return
    for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        exact = (ttnn.bfloat16, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.tosa_scatter)
        input_tensor = ttnn.from_torch(
            full_range_input((N, K, C), ttnn.bfloat16, nan=exact),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        source = ttnn.from_torch(
            full_range_input((N, W, C), ttnn.bfloat16, seed=1, nan=exact),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        index_tensor = ttnn.from_torch(index.to(torch.int32), dtype=index_dtype, layout=index_layout, device=device)

        output = ttnn.tosa_scatter(input_tensor, index_tensor, source)

        assert output.memory_config() == input_tensor.memory_config()
        assert_exact(_expected(input_tensor, index, source), ttnn.to_torch(output), signed_zeros=exact)


def _check_docstring_says(sentence):
    """Fail the test unless the ttnn.tosa_scatter docstring says ``sentence``, wherever its lines wrap, so a test of
    that rule fails once the sentence changes."""
    if sentence not in " ".join(ttnn.tosa_scatter.__doc__.split()):
        pytest.fail(f"the ttnn.tosa_scatter docstring no longer says: {sentence!r}")


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["TILE", "ROW_MAJOR"])
@pytest.mark.parametrize(
    "input_shape, index_shape",
    [((2, 8, 4), (2, 0)), ((2, 8, 0), (2, 3))],
    ids=["empty-index", "empty-input"],
)
def test_tosa_scatter_docstring_empty_operand_returns_input(input_shape, index_shape, layout, device):
    """An empty input or index gives back the input tensor itself, in its own buffer and memory configuration, even
    with an L1 memory_config for a DRAM input."""
    _check_docstring_says(
        "If `input` or `index` has no elements, returns `input` itself, without copying it or applying `memory_config`."
    )
    N, W = index_shape
    C = input_shape[2]
    input_tensor = ttnn.from_torch(
        torch.ones(input_shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    index_tensor = ttnn.from_torch(
        torch.zeros(index_shape, dtype=torch.int32), dtype=_index_dtype(ttnn.ROW_MAJOR_LAYOUT), device=device
    )
    source = ttnn.from_torch(
        torch.full((N, W, C), 2.0, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=layout, device=device
    )

    output = ttnn.tosa_scatter(input_tensor, index_tensor, source, memory_config=ttnn.L1_MEMORY_CONFIG)

    assert output.buffer_address() == input_tensor.buffer_address()
    assert output.memory_config() == input_tensor.memory_config()
    assert torch.equal(ttnn.to_torch(output), ttnn.to_torch(input_tensor))


@pytest.mark.parametrize("operand", ["input", "src"])
def test_tosa_scatter_docstring_rejects_16x32_tiles(operand, device, expect_error):
    """A TILE input or source with 16x32 tiles raises; the other tests run 32x32 tiles."""
    _check_docstring_says("Input and source tensors in TILE layout must use 32x32 tiles.")
    N, K, C, W = _SHAPES[0]
    input_tensor = ttnn.from_torch(
        torch.ones((N, K, C), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        tile=ttnn.Tile((16, 32) if operand == "input" else (32, 32)),
    )
    source = ttnn.from_torch(
        torch.ones((N, W, C), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        tile=ttnn.Tile((16, 32) if operand == "src" else (32, 32)),
    )
    index_tensor = ttnn.from_torch(
        _index(N, K, W, seed=0).to(torch.int32), dtype=_index_dtype(ttnn.ROW_MAJOR_LAYOUT), device=device
    )

    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        ttnn.tosa_scatter(input_tensor, index_tensor, source)
