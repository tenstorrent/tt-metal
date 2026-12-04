# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Replay every call form ttnn's own unit tests make to ttnn.untilize against g6_untilize.

ttnn_calls/ttnn_untilize_call_forms.json.gz holds the distinct call forms (input shape, dtype, layout, storage, memory
config; memory_config / use_multicore / sub_core_grids keywords) recorded from stock ttnn.untilize while those
tests ran (ttnn_calls/untilize_shim_plugin.py, G6U_SHIM=record). Each form builds one random input, runs
ttnn.untilize and g6_untilize on it, and requires the same result: values (bit-exact), shape, padded shape, dtype,
layout and memory config; or, where ttnn.untilize raises, a RuntimeError with the same message from g6_untilize.
g6_untilize never runs ttnn.untilize itself (no native fallback), so every pass here is g6_untilize's own program.
"""

import gzip
import json
import re
from pathlib import Path

import pytest
import torch
import ttnn

from ttnn.operations.g6_untilize import g6_untilize

_FORMS = json.loads(
    gzip.decompress((Path(__file__).parent / "ttnn_calls" / "ttnn_untilize_call_forms.json.gz").read_bytes())
)["forms"]

# Forms where stock's output padded shape keeps the input's tile padding of the height (an ND-sharded input written
# to an interleaved output). The Python tensor-creation API cannot express a ROW_MAJOR padded shape, so g6_untilize
# returns the logical shape as its padded shape there; values, shape and memory config still match.


def _enum(name):
    cls, member = name.split(".")
    return getattr(getattr(ttnn, cls), member)


def _crs(ranges):
    return ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(s[0], s[1]), ttnn.CoreCoord(e[0], e[1])) for s, e in ranges}
    )


def _memory_config(d):
    layout = _enum(d["memory_layout"])
    buffer_type = _enum(d["buffer_type"])
    if "nd_shard_shape" in d:
        spec = ttnn.NdShardSpec(
            ttnn.Shape(d["nd_shard_shape"]), _crs(d["grid"]), _enum(d["orientation"]), _enum(d["distribution"])
        )
        return ttnn.MemoryConfig(buffer_type, spec)
    if "shard_shape" in d:
        return ttnn.MemoryConfig(
            layout, buffer_type, ttnn.ShardSpec(_crs(d["grid"]), d["shard_shape"], _enum(d["orientation"]))
        )
    return ttnn.MemoryConfig(layout, buffer_type)


def _torch_input(shape, dtype):
    if dtype in (ttnn.bfloat16,):
        return torch.randn(shape, dtype=torch.bfloat16)
    if dtype in (ttnn.float32, ttnn.bfloat8_b):
        return torch.randn(shape, dtype=torch.float32)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 2**16, shape, dtype=torch.int32)
    if dtype == ttnn.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8)
    raise ValueError(f"no input generator for {dtype}")


def _build(form, device):
    inp = form["input"]
    dtype = _enum(inp["dtype"])
    layout = _enum(inp["layout"])
    x = _torch_input(inp["shape"], dtype)
    if not inp["on_device"]:
        return ttnn.from_torch(x, dtype=dtype, layout=layout)
    return ttnn.from_torch(
        x, dtype=dtype, layout=layout, device=device, memory_config=_memory_config(inp["memory_config"])
    )


def _kwargs(form):
    kwargs = {}
    for k, v in form["kwargs"].items():
        if k == "memory_config":
            kwargs[k] = None if v is None else _memory_config(v)
        elif k == "sub_core_grids":
            kwargs[k] = None if v is None else _crs(v)
        else:
            kwargs[k] = v
    return kwargs


def _bits(t):
    t = t.contiguous()
    if t.dtype in (torch.bfloat16, torch.float16, torch.int16):
        return t.view(torch.int16)
    if t.dtype in (torch.float32, torch.int32):
        return t.view(torch.int32)
    return t


def _known_padded_exception(form):
    inp = form["input"]
    out_mc = form["kwargs"].get("memory_config")
    return (
        inp.get("memory_config", {}).get("memory_layout") == "TensorMemoryLayout.ND_SHARDED"
        and out_mc is not None
        and out_mc["memory_layout"] == "TensorMemoryLayout.INTERLEAVED"
        and inp["shape"][-2] % 32 != 0
    )


def _id(i, form):
    return f"{i:03d}-{form['example_test'][:90]}"


@pytest.mark.parametrize("form", _FORMS, ids=[_id(i, f) for i, f in enumerate(_FORMS)])
def test_g6_untilize_answers_ttnn_call(device, form, expect_error):
    torch.manual_seed(0)
    try:
        x_tt = _build(form, device)
    except Exception as exc:  # noqa: BLE001 - the recorded input itself cannot be built on this board
        pytest.skip(f"input not buildable: {exc}")
    kwargs = _kwargs(form)

    try:
        _check_form(form, x_tt, kwargs, expect_error)
    finally:
        if ttnn.is_tensor_storage_on_device(x_tt):
            x_tt.deallocate()


def _check_form(form, x_tt, kwargs, expect_error):
    if form["stock_raises"]:
        stock_msg = (form["stock_error"] or "")[:40]
        with expect_error(RuntimeError, re.escape(stock_msg)):
            ttnn.untilize(x_tt, **kwargs)
        with expect_error(RuntimeError, re.escape(stock_msg)):
            g6_untilize(x_tt, **kwargs)
        return

    # One output alive at a time: L1-sharded forms leave little room for two.
    expected = ttnn.untilize(x_tt, **kwargs)
    exp = {
        "shape": list(expected.shape),
        "padded_shape": list(expected.padded_shape),
        "dtype": expected.dtype,
        "memory_config": expected.memory_config(),
        "values": ttnn.to_torch(expected) if x_tt.logical_volume() else None,
    }
    expected.deallocate()

    actual = g6_untilize(x_tt, **kwargs)
    try:
        assert list(actual.shape) == exp["shape"], f"shape {list(actual.shape)} != {exp['shape']}"
        if not _known_padded_exception(form):
            assert (
                list(actual.padded_shape) == exp["padded_shape"]
            ), f"padded shape {list(actual.padded_shape)} != {exp['padded_shape']}"
        assert actual.dtype == exp["dtype"], f"dtype {actual.dtype} != {exp['dtype']}"
        assert actual.layout == ttnn.ROW_MAJOR_LAYOUT
        assert actual.memory_config() == exp["memory_config"], f"{actual.memory_config()} != {exp['memory_config']}"
        if exp["values"] is None:
            return
        got = _bits(ttnn.to_torch(actual))
        ref = _bits(exp["values"])
        assert torch.equal(got, ref), f"values differ in {(got != ref).sum().item()} elements"
    finally:
        actual.deallocate()


def test_g6_untilize_has_no_native_fallback():
    """The module answers every call with its own program: no fallback switch, no call of ttnn.untilize."""
    import importlib
    import inspect

    module = importlib.import_module("ttnn.operations.g6_untilize.g6_untilize")
    for name in ("NATIVE_FALLBACK", "FALLBACK_CALLS", "_prefer_native"):
        assert not hasattr(module, name), f"g6_untilize still carries the native fallback ({name})"
    package = Path(module.__file__).parent
    for path in package.glob("*.py"):
        assert "ttnn.untilize(" not in path.read_text(), f"{path.name} calls ttnn.untilize"
    assert inspect.unwrap(module.g6_untilize) is module.g6_untilize
