# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_cumsum pre-migration suite.

- Every test in this directory except the host-perf spec runs on one module-scoped device opened with a trace region
  (the output-tensor file's trace replay test needs one). The host-perf spec keeps the plain function-scoped device the
  harness expects.
- ``cumsum_util``: building an input from the golden helpers' distributions, uploading it with poisoned tile padding,
  the call's keyword arguments, and the full check of one call (the golden suite's own reference and tolerances via
  ``helpers.check_cumsum``, plus memory config, storage, a fresh output buffer and an untouched input). The reference is
  torch on the CPU; the operation's own output is never its oracle.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch
import ttnn

from eval.golden_tests.aten_cumsum import helpers as golden

HERE = Path(__file__).resolve().parent
HOST_PERF_FILE = "test_aten_cumsum_host_perf.py"
TRACE_REGION_SIZE = 4 * 1024 * 1024


def pytest_collection_modifyitems(items):
    # On the module node: the module-scoped device fixture reads its device params from the module's marker.
    marked = set()
    for item in items:
        module = item.getparent(pytest.Module)
        if module is None or id(module) in marked:
            continue
        path = Path(str(module.path)).resolve()
        if path.parent == HERE and path.name != HOST_PERF_FILE:
            module.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))
            marked.add(id(module))


# --------------------------------------------------------------------------- shared case helpers

HOLDER_NAME = {ttnn.float32: "float32", ttnn.bfloat16: "bfloat16", ttnn.int32: "int32"}


def make_x(shape, dim, op="sum", src="float32", values=None, seed=0):
    """x of torch dtype ``src``, from the golden helpers' seeded distributions (helpers.make_input), or from
    ``values(shape, generator)`` when it is a callable."""
    if callable(values):
        x = values(tuple(shape), torch.Generator().manual_seed(seed))
        assert x.dtype == golden.TORCH_DTYPE[src], f"test construction: values gave {x.dtype}, not {src}"
        return x
    return golden.make_input(tuple(shape), dim, op, src, values=values, seed=seed)


def upload(x, src, device, memory_config=None):
    """x in its holder (TILE), its tile padding poisoned with the value that breaks a scan that reads it."""
    return golden.create_ttnn_input_tensor(
        golden.to_holder(x),
        device,
        dtype=golden.HOLDER[src],
        layout=ttnn.TILE_LAYOUT,
        pad_value=golden.poison(golden.DTYPE_CLASS[src]),
        memory_config=memory_config,
    )


def result_name(src, dtype_arg):
    return golden.result_dtype(src, dtype_arg)


def call_kwargs(op=None, src=None, dtype=None, memory_config=None):
    """Only the keywords a case sets: an absent keyword exercises the default."""
    kwargs = {}
    if op is not None:
        kwargs["op"] = op
    if src is not None:
        kwargs["src"] = src
    if dtype is not None:
        kwargs["dtype"] = dtype
    if memory_config is not None:
        kwargs["memory_config"] = memory_config
    return kwargs


def _host_equal(a, b):
    if a.dtype.is_floating_point:
        return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
    return bool(torch.equal(a, b))


def check(out, x, tx, dim, *, op="sum", src="float32", dtype=None, memory_config=None):
    """The full check of one call's result ``out`` on input ``tx`` (made from torch ``x``)."""
    assert isinstance(out, ttnn.Tensor), f"aten_cumsum returns one ttnn.Tensor, got {type(out)}"
    result = result_name(src, dtype)
    expected = golden.pytorch_aten_cumsum(x, dim, op, result)
    golden.check_cumsum(out, expected, x=x, dim=dim, op=op, result=result, expected_layout=ttnn.TILE_LAYOUT)
    assert out.storage_type() == ttnn.StorageType.DEVICE, "the result lives on the device"
    want = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    got = out.memory_config()
    assert got.buffer_type == want.buffer_type, f"output buffer type {got.buffer_type}, expected {want.buffer_type}"
    assert got.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output must be interleaved, got {got}"
    if got.buffer_type == tx.memory_config().buffer_type:
        assert out.buffer_address() != tx.buffer_address(), "the result is a new buffer, never x's"
    # x is not mutated (its logical values read back unchanged).
    assert _host_equal(ttnn.to_torch(tx).reshape(x.shape), golden.to_holder(x)), "aten_cumsum changed its input x"
    return out


def run_case(
    entry,
    device,
    shape,
    dim,
    *,
    op=None,
    src="float32",
    dtype=None,
    memory_config=None,
    in_memory_config=None,
    values=None,
    seed=0,
    pass_src=None,
    dim_as_keyword=False,
):
    """Build x, call the operation through ``entry`` and check it. ``pass_src``: True passes src= even when x's holder
    names it, False never; None passes it only when the holder cannot tell it (bool, int64, int16, int8, uint8)."""
    op_name = op or "sum"
    x = make_x(shape, dim, op_name, src, values=values, seed=seed)
    tx = upload(x, src, device, in_memory_config)
    if pass_src is None:
        pass_src = src != HOLDER_NAME[golden.HOLDER[src]]
    kwargs = call_kwargs(op=op, src=src if pass_src else None, dtype=dtype, memory_config=memory_config)
    out = entry(tx, dim=dim, **kwargs) if dim_as_keyword else entry(tx, dim, **kwargs)
    if entry.mode == "source":
        assert entry.last_dispatches == 1, f"one ttnn.generic_op dispatch per call, saw {entry.last_dispatches}"
    check(out, x, tx, dim, op=op_name, src=src, dtype=dtype, memory_config=memory_config)
    return x, tx, out


@pytest.fixture
def cumsum_util():
    return types.SimpleNamespace(
        golden=golden,
        make_x=make_x,
        upload=upload,
        call_kwargs=call_kwargs,
        check=check,
        run_case=run_case,
        result_name=result_name,
    )
