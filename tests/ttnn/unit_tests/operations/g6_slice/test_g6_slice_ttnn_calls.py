# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7: g6_slice answers every ttnn.slice call form of ttnn's own unit tests (ttnn_unit_test_refusals.md).

ttnn_call_forms.json lists the call forms of ttnn's tests (test_slice.py, test_getitem.py, test_fold_op.py,
test_zero_divisor_guards.py, recorded through g6_slice_shim.py with G6_SLICE_SHIM_FORMS) that the streaming programs
do not take: strided slices, rank 1 / 5 / 7, uint8 / uint16, a memory_config other than the input's (interleaved,
height / block / ND sharded), output_tensor, sub_core_grids, empty selections, index tensors without the device-begin
program, and the calls ttnn.slice rejects. Each is replayed on a fresh input with the same shape, dtype, layout and
memory config: g6_slice and ttnn.slice must agree on the shape, padded shape, dtype, layout, memory config and every
bit of the output - or both raise.

Before Refinement 7 every one of these calls was refused (936 refusals in run r19); the public g6_slice answered them
only by running ttnn.slice itself.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
import ttnn

_spec = importlib.util.spec_from_file_location("g6_slice_shim", Path(__file__).parent / "g6_slice_shim.py")
_shim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shim)
memory_config_from_desc = _shim.memory_config_from_desc

g6 = importlib.import_module("ttnn.operations.g6_slice.g6_slice")

FORMS = json.loads((Path(__file__).parent / "ttnn_call_forms.json").read_text())

# ttnn.slice divergences from its own documented semantics on this build, observed by replaying the forms: with
# sub_core_grids stock returns a [0, 0] tensor (torch and g6_slice give the sliced extent; the test itself grades with a
# PCC check that an empty tensor passes). The values are graded against torch instead of stock.
STOCK_DIVERGES = {"test_slice.py::test_slice_subcores"}


def _keeps_width_shard_spec(args, kwargs):
    """The lead's contract (golden suite, production width-sharded calls): a width-sharded L1 TILE input with no
    memory_config gives an output on x's own shard spec. Stock ttnn.slice rescales that spec; g6_slice keeps it."""
    x = args[0]
    mc = x.memory_config()
    return (
        kwargs.get("memory_config") is None
        and "output_tensor" not in kwargs
        and mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
        and mc.buffer_type == ttnn.BufferType.L1
        and x.layout == ttnn.TILE_LAYOUT
    )


def _dtype(name):
    return getattr(ttnn.DataType, name.split(".")[-1])


def _layout(name):
    return getattr(ttnn.Layout, name.split(".")[-1])


def _torch_data(dtype, shape, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype in (ttnn.int32,):
        return torch.randint(-(2**31), 2**31 - 1, shape, generator=g, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**31 - 1, shape, generator=g, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 2**16, shape, generator=g, dtype=torch.int32)
    if dtype == ttnn.uint8:
        return torch.randint(0, 2**8, shape, generator=g, dtype=torch.int32).to(torch.uint8)
    if dtype == ttnn.float32:
        return torch.randn(shape, generator=g, dtype=torch.float32)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(torch.bfloat16)


def _tensor(desc, device, seed):
    dtype, layout = _dtype(desc["dtype"]), _layout(desc["layout"])
    data = _torch_data(dtype, desc["shape"], seed)
    if desc.get("values") is not None:
        data = torch.tensor(desc["values"], dtype=torch.int32)
    if desc["memory_config"] is None:  # a host tensor (index lists given as host tensors)
        return ttnn.from_torch(data, dtype=dtype, layout=layout)
    mc = memory_config_from_desc(desc["memory_config"])
    return ttnn.from_torch(data, dtype=dtype, layout=layout, device=device, memory_config=mc)


def _value(v, device, seed):
    if isinstance(v, dict) and v.get("tensor"):
        return _tensor(v, device, seed)
    if isinstance(v, dict) and "memory_config" in v:
        return memory_config_from_desc(v["memory_config"])
    if isinstance(v, dict) and "core_range_set" in v:
        return ttnn.CoreRangeSet.from_json(v["core_range_set"])
    return v


def _build(form, device):
    """(args, kwargs) of the form; every tensor rebuilt, output_tensor zero-filled. Seeded: the same input twice."""
    args = [_value(a, device, 1 + i) for i, a in enumerate(form["args"])]
    kwargs = {k: _value(v, device, 100 + i) for i, (k, v) in enumerate(form["kwargs"].items())}
    if "output_tensor" in kwargs:
        desc = form["kwargs"]["output_tensor"]
        dtype = _dtype(desc["dtype"])
        zeros = torch.zeros(
            desc["shape"], dtype=torch.float32 if dtype in (ttnn.bfloat16, ttnn.float32) else torch.int32
        )
        kwargs["output_tensor"] = ttnn.from_torch(
            zeros,
            dtype=dtype,
            layout=_layout(desc["layout"]),
            device=device,
            memory_config=memory_config_from_desc(desc["memory_config"]),
        )
    return args, kwargs


def _bits(t):
    t = ttnn.to_torch(t)
    return t, t.contiguous().view(-1).view(torch.uint8)


def _torch_reference(form, x):
    """x[start:end:step] of a form's host lists / index tensors. With slice_dim / num_devices only starts[slice_dim] is
    read and the extent along slice_dim is N / num_devices (ttnn.slice's documented device-begin form)."""
    vals = []
    for a in form["args"][1:4]:
        vals.append(a.get("values") if isinstance(a, dict) else a)
    starts, ends = list(vals[0]), list(vals[1])
    steps = vals[2] if len(vals) > 2 and vals[2] is not None else [1] * len(starts)
    sd, nd = form["kwargs"].get("slice_dim"), form["kwargs"].get("num_devices")
    if sd is not None and nd is not None:
        sd %= x.dim()
        starts = [0] * x.dim()
        starts[sd] = vals[0][sd]
        ends = list(x.shape)
        ends[sd] = starts[sd] + x.shape[sd] // nd
    return x[tuple(slice(b, e, s) for b, e, s in zip(starts, ends, steps))]


@pytest.mark.parametrize("form", FORMS, ids=[f"{f['id']}-{f['kind']}-{f['test'].split('::')[-1]}" for f in FORMS])
def test_g6_slice_ttnn_call(form, device, expect_error):
    stock = getattr(ttnn.slice, "_stock", ttnn.slice)  # the original op even when the shim is loaded

    args, kwargs = _build(form, device)
    if form["kind"] == "both_raise":
        with expect_error(Exception, ""):
            stock(*args, **kwargs)
        args, kwargs = _build(form, device)
        with expect_error(Exception, ""):
            g6.g6_slice(*args, **kwargs)
        return

    out = g6.g6_slice(*args, **kwargs)
    keeps_spec = _keeps_width_shard_spec(args, kwargs)
    # Answered by one of g6_slice's own paths (the recorded route is the one of the day the form was recorded; a form
    # may since have moved from gather to the streaming programs).
    assert g6.LAST_ROUTE in ("gather", "empty", "stream", "stream_device", "identity") or g6.LAST_ROUTE.endswith(
        "+host_begins"
    ), g6.LAST_ROUTE
    if "output_tensor" in kwargs:
        assert out is kwargs["output_tensor"] or out.buffer_address() == kwargs["output_tensor"].buffer_address()
    g6_host, g6_bits = _bits(out)

    s_args, s_kwargs = _build(form, device)  # same seeds: the same input values
    ref = stock(*s_args, **s_kwargs)
    ref_host, ref_bits = _bits(ref)

    if form["test"] in STOCK_DIVERGES and list(ref.shape) != list(out.shape):
        expected = _torch_reference(form, ttnn.to_torch(args[0]))
        assert tuple(g6_host.shape) == tuple(expected.shape)
        assert torch.equal(g6_host.view(-1).view(torch.uint8), expected.contiguous().view(-1).view(torch.uint8))
        return

    assert list(out.shape) == list(ref.shape)
    assert list(out.padded_shape) == list(ref.padded_shape)
    assert out.dtype == ref.dtype
    assert out.layout == ref.layout
    if keeps_spec:
        assert out.memory_config() == args[0].memory_config()
    else:
        assert out.memory_config() == ref.memory_config(), f"{out.memory_config()} vs stock {ref.memory_config()}"
    assert tuple(g6_host.shape) == tuple(ref_host.shape)
    assert torch.equal(g6_bits, ref_bits), "values differ from ttnn.slice"


def test_g6_slice_has_no_native_fallback():
    """The module never calls ttnn.slice: no fallback switch, no fallback counter, no call of the native op."""
    src = Path(g6.__file__).read_text()
    assert "ttnn.slice(" not in src
    assert "FALLBACK_CALLS" not in src
    assert not hasattr(g6, "_prefer_native")
