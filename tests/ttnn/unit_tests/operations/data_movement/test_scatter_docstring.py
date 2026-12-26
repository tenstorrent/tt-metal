# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch
import ttnn

from tests.ttnn.utils.docstring_support import (
    UnreadableDocstring,
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input
from tt_py_test_utils_common.utility_functions import is_quasar

_INPUT_TABLE = "Supported dtypes and layouts for input and source tensor values"
_INDEX_TABLE = "Supported dtypes and layouts for index tensor values"

# (input shape, index and source shape, dim): ranks 1 to 5, sizes that are not multiples of 32, and the last dim as well
# as outer ones.
_CASES = [
    ((70,), (40,), 0),
    ((37, 70), (37, 50), -1),
    ((2, 37, 70), (2, 20, 70), 1),
    ((2, 3, 37, 70), (2, 3, 37, 50), -1),
    ((2, 2, 3, 37, 70), (2, 1, 3, 20, 70), 3),
]


def _unique_index(input_shape, index_shape, dim, seed=0):
    """Index values in ``[0, input_shape[dim])`` with no repeats along ``dim``, so the output doesn't depend on the order
    of the writes."""
    generator = torch.Generator().manual_seed(seed)
    keys_shape = list(index_shape)
    keys_shape[dim] = input_shape[dim]
    return torch.rand(keys_shape, generator=generator).argsort(dim=dim).narrow(dim, 0, index_shape[dim])


_FLOAT_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b)


def _small_values(shape, dtype, seed):
    """Small integers in ``dtype``: every sum and product of a few of them is exact, whatever the order."""
    generator = torch.Generator().manual_seed(seed)
    low = 0 if dtype in (ttnn.uint32, ttnn.uint16, ttnn.uint8) else -2
    values = torch.randint(low, 3, shape, generator=generator)
    if dtype in _FLOAT_DTYPES:
        return values.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    return values.to(torch.int32)


def _docstring_reductions():
    """The reductions the ttnn.scatter docstring lists on its `reduce` line, such as ``'add' or 'multiply'``."""
    match = re.search(r"reduce \(str, optional\):[^\n]*?one of ((?:'\w+'(?:, | or )?)+)", ttnn.scatter.__doc__)
    if not match:
        return [UnreadableDocstring("no `reduce` line with \"one of '...'\" in the ttnn.scatter docstring")]
    return re.findall(r"'(\w+)'", match.group(1))


def _docstring_nan_and_signed_zero_rule(op):
    """The (dtype, layout) pairs that the op's docstring says must not hold NaN and whose -0.0 can come out as 0.0, in
    a sentence like "``BFLOAT16`` and ``BFLOAT8_B`` input and source values in TILE layout must not be NaN, and
    ``-0.0`` can come out as ``0.0``"."""
    doc = " ".join(op.__doc__.split())
    matches = re.findall(
        r"``(\w+)``(?: and ``(\w+)``)? input(?: and source)? values in (\w+) layout must not be NaN, and ``-0\.0`` can "
        r"come out as ``0\.0``",
        doc,
    )
    return {
        (getattr(ttnn.DataType, dtype), getattr(ttnn.Layout, layout))
        for first, second, layout in matches
        for dtype in (first, second)
        if dtype
    }


def _docstring_output_dtype(dtype):
    """The output dtype the ttnn.scatter docstring gives for an input in ``dtype``: the input's, except where its
    Returns line says "except that the dtype is ``BFLOAT16`` for a ``BFLOAT8_B`` input"."""
    doc = " ".join(ttnn.scatter.__doc__.split())
    for output, source in re.findall(r"the dtype is ``(\w+)`` for a ``(\w+)`` input", doc):
        if dtype == getattr(ttnn.DataType, source):
            return getattr(ttnn.DataType, output)
    return dtype


def _docstring_mixed_source_dtypes():
    """The (source dtype, input dtype) pairs the ttnn.scatter docstring allows besides a source in the input's dtype,
    from its `src` line, such as "or ``BFLOAT8_B`` with a ``BFLOAT16`` input"."""
    line = re.search(r"src \(ttnn\.Tensor\):[^\n]*", ttnn.scatter.__doc__)
    if not line:
        reason = UnreadableDocstring("no `src` line in the ttnn.scatter docstring")
        return [pytest.param(reason, reason, id="docstring-unreadable")]
    pairs = re.findall(r"``(\w+)`` with a ``(\w+)`` input", line.group(0))
    return [
        pytest.param(getattr(ttnn.DataType, src), getattr(ttnn.DataType, inp), id=f"{src}-source-{inp}-input")
        for src, inp in pairs
    ]


def _docstring_quasar_rules():
    """The Quasar limits in the ttnn.scatter docstring, from its sentence "On Quasar, input and source values can't be
    ``<DTYPE>``; ``<DTYPE>`` and ``<DTYPE>`` input and source values, and ``<DTYPE>`` index values, must be in
    ROW_MAJOR layout; and when `dim` isn't the last dimension, no input, source or index values can be ``<DTYPE>``
    or ``<DTYPE>``.", as sets of dtypes. Fails the test if the sentence isn't there or names an unknown dtype."""
    doc = " ".join(ttnn.scatter.__doc__.split())
    match = re.search(
        r"On Quasar, input and source values can't be (.+?); (.+?) input and source values, and (.+?) index values, "
        r"must be in ROW_MAJOR layout; and when `dim` isn't the last dimension, no input, source or index values can "
        r"be (.+?)\.",
        doc,
    )
    if not match:
        pytest.fail('no "On Quasar, input and source values can\'t be ..." sentence in the ttnn.scatter docstring')
    rules = []
    for group in match.groups():
        names = re.findall(r"``(\w+)``", group)
        dtypes = {getattr(ttnn.DataType, name, None) for name in names}
        if not names or not all(isinstance(dtype, ttnn.DataType) for dtype in dtypes):
            pytest.fail(f"not a list of ttnn.DataType names in the ttnn.scatter Quasar sentence: {group!r}")
        rules.append(dtypes)
    excluded, row_major_values, row_major_index, outer_excluded = rules
    return {
        "excluded": excluded,
        "row_major_values": row_major_values,
        "row_major_index": row_major_index,
        "outer_excluded": outer_excluded,
    }


def _skip_values_on_quasar(dtype, layout):
    """On Quasar, skip input and source values in ``dtype`` and ``layout`` if the docstring rules them out there."""
    if not is_quasar():
        return
    rules = _docstring_quasar_rules()
    if dtype in rules["excluded"] or (dtype in rules["row_major_values"] and layout != ttnn.ROW_MAJOR_LAYOUT):
        pytest.skip(f"the ttnn.scatter docstring rules out {dtype} input and source values in {layout} on Quasar")


def _is_last_dim(dim, rank):
    return dim % rank == rank - 1


def _case_runs_on_quasar(value_dtype, dim, rank):
    """False for a case along an outer `dim` with input and source values in a dtype the docstring rules out there on
    Quasar; True otherwise, and on every other architecture."""
    return not is_quasar() or _is_last_dim(dim, rank) or value_dtype not in _docstring_quasar_rules()["outer_excluded"]


def _index_dtype(layout, dim, rank):
    """``UINT32``; on Quasar, the first dtype in the docstring's index table that it allows there for an index in
    ``layout`` along ``dim``."""
    if not is_quasar():
        return ttnn.uint32
    rules = _docstring_quasar_rules()
    for param in docstring_dtype_layout_params(ttnn.scatter, _INDEX_TABLE):
        dtype, index_layout = param.values
        if index_layout != layout:
            continue
        if dtype in rules["row_major_index"] and layout != ttnn.ROW_MAJOR_LAYOUT:
            continue
        if not _is_last_dim(dim, rank) and dtype in rules["outer_excluded"]:
            continue
        return dtype
    pytest.fail(f"no index dtype in {layout} that the ttnn.scatter docstring allows on Quasar")


def _to_device(torch_tensor, dtype, layout, device, memory_config=None):
    return ttnn.from_torch(torch_tensor, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.scatter))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.scatter, _INPUT_TABLE))
def test_scatter_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every input and source dtype and layout and every interleaved buffer type the ttnn.scatter docstring lists,
    over ranks 1 to 5, along the last dim and outer ones, with values over each dtype's whole range, leaving out NaN and
    comparing zeros without their sign where the docstring says so. On Quasar, it leaves out what the docstring rules
    out there."""
    check_readable(dtype, layout, buffer_type)
    _skip_values_on_quasar(dtype, layout)
    memory_config = interleaved_memory_config(buffer_type)
    exact = (dtype, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.scatter)
    for case, (input_shape, index_shape, dim) in enumerate(_CASES):
        if not _case_runs_on_quasar(dtype, dim, len(input_shape)):
            continue
        index = _unique_index(input_shape, index_shape, dim, seed=case)
        input_tensor = _to_device(
            full_range_input(input_shape, dtype, seed=case, nan=exact), dtype, layout, device, memory_config
        )
        source = _to_device(
            full_range_input(index_shape, dtype, seed=case + 100, nan=exact), dtype, layout, device, memory_config
        )
        index_dtype = _index_dtype(layout, dim, len(input_shape))
        index_tensor = _to_device(index.to(torch.int32), index_dtype, layout, device, memory_config)

        output = ttnn.scatter(input_tensor, dim, index_tensor, source, memory_config=memory_config)

        assert output.dtype == _docstring_output_dtype(dtype)
        assert output.layout == layout
        assert output.memory_config().buffer_type == buffer_type
        expected = ttnn.to_torch(input_tensor).double().scatter(dim, index, ttnn.to_torch(source).double())
        assert_exact(expected, ttnn.to_torch(output), signed_zeros=exact)


@pytest.mark.parametrize("index_dtype, index_layout", docstring_dtype_layout_params(ttnn.scatter, _INDEX_TABLE))
def test_scatter_docstring_supported_index_inputs(index_dtype, index_layout, device):
    """Runs every index dtype and layout the ttnn.scatter docstring lists, with a BFLOAT16 input and source in both
    layouts, in L1 and with the default memory_config, which uses the input's. On Quasar, it leaves out what the
    docstring rules out there."""
    check_readable(index_dtype, index_layout)
    if is_quasar() and index_dtype in _docstring_quasar_rules()["row_major_index"]:
        if index_layout != ttnn.ROW_MAJOR_LAYOUT:
            pytest.skip(f"the ttnn.scatter docstring rules out {index_dtype} index values in {index_layout} on Quasar")
    input_shape, index_shape, dim = (2, 37, 70), (2, 37, 50), -1
    index = _unique_index(input_shape, index_shape, dim)
    for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        exact = (ttnn.bfloat16, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.scatter)
        input_tensor = _to_device(
            full_range_input(input_shape, ttnn.bfloat16, nan=exact),
            ttnn.bfloat16,
            layout,
            device,
            ttnn.L1_MEMORY_CONFIG,
        )
        source = _to_device(
            full_range_input(index_shape, ttnn.bfloat16, seed=1, nan=exact),
            ttnn.bfloat16,
            layout,
            device,
            ttnn.L1_MEMORY_CONFIG,
        )
        index_tensor = _to_device(index.to(torch.int32), index_dtype, index_layout, device)

        output = ttnn.scatter(input_tensor, dim, index_tensor, source)

        assert output.memory_config() == input_tensor.memory_config()
        expected = ttnn.to_torch(input_tensor).double().scatter(dim, index, ttnn.to_torch(source).double())
        assert_exact(expected, ttnn.to_torch(output), signed_zeros=exact)


@pytest.mark.parametrize("reduce", _docstring_reductions())
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.scatter, _INPUT_TABLE))
def test_scatter_docstring_reductions(dtype, layout, reduce, device):
    """Runs each reduction the ttnn.scatter docstring lists for every input dtype and layout it lists, with indices that
    repeat along dim, over ranks 1 to 5. On Quasar, it leaves out what the docstring rules out there."""
    check_readable(dtype, layout, reduce)
    _skip_values_on_quasar(dtype, layout)
    exact = (dtype, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.scatter)
    # Integers multiply to integers: no -0.0, which a float64 product of 0 and a negative value would give.
    reference_dtype = torch.float64 if dtype in _FLOAT_DTYPES else torch.int64
    for case, (input_shape, index_shape, dim) in enumerate(_CASES):
        if not _case_runs_on_quasar(dtype, dim, len(input_shape)):
            continue
        index = torch.randint(0, input_shape[dim], index_shape, generator=torch.Generator().manual_seed(case))
        input_tensor = _to_device(_small_values(input_shape, dtype, seed=case), dtype, layout, device)
        source = _to_device(_small_values(index_shape, dtype, seed=case + 100), dtype, layout, device)
        index_tensor = _to_device(index.to(torch.int32), _index_dtype(layout, dim, len(input_shape)), layout, device)

        output = ttnn.scatter(input_tensor, dim, index_tensor, source, reduce=reduce)

        assert output.dtype == _docstring_output_dtype(dtype)
        assert output.layout == layout
        expected = (
            ttnn.to_torch(input_tensor)
            .to(reference_dtype)
            .scatter_reduce(
                dim, index, ttnn.to_torch(source).to(reference_dtype), {"add": "sum", "multiply": "prod"}[reduce]
            )
        )
        assert_exact(expected, ttnn.to_torch(output), signed_zeros=exact)


@pytest.mark.parametrize("source_dtype, input_dtype", _docstring_mixed_source_dtypes())
def test_scatter_docstring_mixed_source_dtypes(source_dtype, input_dtype, device):
    """Runs each source and input dtype pair the ttnn.scatter docstring allows besides a source in the input's dtype,
    in TILE layout, the one layout both dtypes take, and checks the output dtype its Returns line gives. On Quasar, it
    leaves out what the docstring rules out there."""
    check_readable(source_dtype, input_dtype)
    layout = ttnn.TILE_LAYOUT
    _skip_values_on_quasar(source_dtype, layout)
    _skip_values_on_quasar(input_dtype, layout)
    rule = _docstring_nan_and_signed_zero_rule(ttnn.scatter)
    exact = (input_dtype, layout) not in rule and (source_dtype, layout) not in rule
    for case, (input_shape, index_shape, dim) in enumerate(_CASES):
        index = _unique_index(input_shape, index_shape, dim, seed=case)
        input_tensor = _to_device(
            full_range_input(input_shape, input_dtype, seed=case, nan=exact), input_dtype, layout, device
        )
        source = _to_device(
            full_range_input(index_shape, source_dtype, seed=case + 100, nan=exact), source_dtype, layout, device
        )
        index_tensor = _to_device(index.to(torch.int32), _index_dtype(layout, dim, len(input_shape)), layout, device)
        output = ttnn.scatter(input_tensor, dim, index_tensor, source)
        assert output.dtype == _docstring_output_dtype(input_dtype)
        assert output.layout == layout
        expected = ttnn.to_torch(input_tensor).double().scatter(dim, index, ttnn.to_torch(source).double())
        assert_exact(expected, ttnn.to_torch(output), signed_zeros=exact)
