# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros_like: +0.0 into every page of a DRAM- or L1-interleaved TILE or ROW_MAJOR tensor shaped like the input.

Matches torch.zeros_like(x), and torch.ops.aten.zeros_like.out(x, out=optional_tensor) when
optional_tensor is given. The input's data is never read: only its metadata shapes the program.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import g6_zeros_like_program_descriptor as _pd

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------
#
# `inputs` is (scenario,), scenario = {"input_shape", "dtype", "with_optional_tensor"}.


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


INPUT_TAGGERS = {
    "dtype": tag_dtype,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

# Every dtype ttnn.zeros_like takes (Refinement 6). Zero is the all-zero bit pattern in each of them, block
# floats included (exponent 0, mantissa 0), so the device program writes the same bytes whatever the dtype;
# the dtype only sizes the page. The output dtype (dtype= override) is checked against the same list.
SUPPORTED = {
    "dtype": [
        ttnn.float32,
        ttnn.bfloat8_b,
        ttnn.bfloat16,
        ttnn.bfloat4_b,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _is_device_tensor(t):
    return isinstance(t, ttnn.Tensor) and ttnn.is_tensor_storage_on_device(t)


def _is_interleaved_dram_or_l1(memory_config):
    return memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and memory_config.buffer_type in (
        ttnn.BufferType.DRAM,
        ttnn.BufferType.L1,
    )


_BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)


@dataclass(frozen=True)
class OutputForm:
    """What the output is: the input's shape with the (possibly overridden) dtype, layout and placement."""

    dtype: object
    layout: object
    memory_config: object


def output_form(input_tensor, *, dtype=None, layout=None, memory_config=None):
    return OutputForm(
        dtype=input_tensor.dtype if dtype is None else dtype,
        layout=input_tensor.layout if layout is None else layout,
        memory_config=input_tensor.memory_config() if memory_config is None else memory_config,
    )


def output_spec(input_tensor, form: OutputForm):
    """The input's own spec when nothing is overridden (padded shape and tile kept); else a spec on its shape."""
    if (form.dtype, form.layout, form.memory_config) == (
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.memory_config(),
    ):
        return input_tensor.spec
    return ttnn.TensorSpec(input_tensor.shape, form.dtype, form.layout, form.memory_config)


def _validate_structure(input_tensor, optional_tensor=None, form: OutputForm = None):
    """Checks that hold for every TARGET cell; no SUPPORTED gate.

    The input's data is never read: only its shape (any rank, rank 0 included, any extent; a TILE output
    carries its tile padding, which is zero-filled too) and its device. The output is DRAM or L1
    interleaved, TILE or ROW_MAJOR; block floats only in TILE.
    """
    if not _is_device_tensor(input_tensor):
        raise ValueError("g6_zeros_like: input_tensor must be a ttnn.Tensor on device")
    if form is None:
        form = output_form(input_tensor)

    if form.layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError(f"g6_zeros_like: layout must be TILE or ROW_MAJOR, got {form.layout}")
    if form.dtype in _BLOCK_FLOATS and form.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"g6_zeros_like: {form.dtype} exists only in TILE layout, got {form.layout}")
    if not _is_interleaved_dram_or_l1(form.memory_config):
        raise ValueError(f"g6_zeros_like: output must be DRAM or L1 interleaved, got {form.memory_config}")

    if optional_tensor is not None:
        if not _is_device_tensor(optional_tensor):
            raise ValueError("g6_zeros_like: optional_tensor must be a ttnn.Tensor on device")
        for name, got, want in (
            ("shape", tuple(optional_tensor.shape), tuple(input_tensor.shape)),
            ("dtype", optional_tensor.dtype, form.dtype),
            ("layout", optional_tensor.layout, form.layout),
            ("memory_config", optional_tensor.memory_config(), form.memory_config),
        ):
            if got != want:
                raise ValueError(f"g6_zeros_like: optional_tensor {name} {got} != output {name} {want}")


def validate(input_tensor, *, optional_tensor=None, dtype=None, layout=None, memory_config=None):
    form = output_form(input_tensor, dtype=dtype, layout=layout, memory_config=memory_config)
    _validate_structure(input_tensor, optional_tensor, form)

    scenario = {
        "input_shape": tuple(input_tensor.shape),
        "dtype": input_tensor.dtype,
        "with_optional_tensor": optional_tensor is not None,
    }
    inputs = (scenario,)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_zeros_like: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    if form.dtype not in SUPPORTED["dtype"]:
        raise UnsupportedAxisValue(f"g6_zeros_like: output dtype={form.dtype!r} not in SUPPORTED {SUPPORTED['dtype']}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_zeros_like: unsupported combination (refinement candidate): {exc}")
    return form


# ---------------------------------------------------------------------------
# Plan report
# ---------------------------------------------------------------------------


def describe_plan(input_tensor):
    """One entry per participating core; cores not listed carry no kernel.

    A core writes pages start_page + k * page_stride for k < num_pages; `bank` is the DRAM bank of all of
    them in the bank_run_coalesced regime, None in the page split. The first `head_pages` of them are written
    straight from the firmware zero region; the core fills its scratch only if pages remain after them.
    """
    _validate_structure(input_tensor)
    plan = _pd.plan(input_tensor)
    return [
        {
            "core": (c.core.x, c.core.y),
            "role": "writer",
            "regime": plan.regime,
            "start_page": c.start_page,
            "num_pages": c.num_pages,
            "page_stride": c.page_stride,
            "bank": c.bank,
            "head_pages": min(plan.head_pages, c.num_pages),
        }
        for c in plan.cores
    ]


# ---------------------------------------------------------------------------
# Host-written forms (Refinements 5, 6)
# ---------------------------------------------------------------------------
#
# Native zeros_like launches no device program for most forms (probed black-box on BH with graph capture on a
# cleared program cache): it fills on the host and writes the bytes in with Tensor::to_device (new output) or
# copy_to_device (into optional_tensor's own buffer). It launches a device program only for a TILE output of
# a TILE input whose output dtype is the input's own bf16 / fp32 dtype, or bfloat8_b (bfloat4_b is packed on
# the host, whatever the input).
# Every other form is host-written: any ROW_MAJOR output, any integer dtype (uint8/16/32, int32), a float
# dtype change (bf16 <-> fp32, uint32 -> bf16, ...), a layout change. No device program can beat a host write
# in device time, so this op host-writes exactly those forms, with its own host tensor of zeros: the same
# Tensor::to_device / copy_to_device native runs, and no native zeros_like call.


def _native_writes_from_host(input_tensor, form: OutputForm, optional_tensor=None):
    if form.layout != ttnn.TILE_LAYOUT or input_tensor.layout != ttnn.TILE_LAYOUT:
        return True
    if form.dtype == ttnn.bfloat4_b:
        return True  # probed: native packs bf4b on the host (to_dtype) for every input dtype and call form
    if form.dtype == ttnn.bfloat8_b:
        return False
    if form.dtype not in (ttnn.bfloat16, ttnn.float32):
        return True
    return form.dtype != input_tensor.dtype


# Host tensors of zeros, by (shape, dtype, layout): the host fill (and the host tilize of a TILE form) is
# paid once per form; to_device / copy_host_to_device_tensor copy it, so a cached tensor is never aliased.
_HOST_ZEROS_CACHE_SIZE = 64
_host_zeros_cache: "OrderedDict" = OrderedDict()


def _host_zeros(shape, form: OutputForm):
    key = (shape, form.dtype, form.layout)
    host = _host_zeros_cache.get(key)
    if host is None:
        import torch  # ttnn keeps torch out of its module-level imports

        torch_dtype = (
            torch.float32
            if form.dtype in (ttnn.float32, *_BLOCK_FLOATS)
            else (torch.bfloat16 if form.dtype == ttnn.bfloat16 else torch.int32)
        )
        host = ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=form.dtype, layout=form.layout)
        _host_zeros_cache[key] = host
        if len(_host_zeros_cache) > _HOST_ZEROS_CACHE_SIZE:
            _host_zeros_cache.popitem(last=False)
    else:
        _host_zeros_cache.move_to_end(key)
    return host


def _host_zeros_like(input_tensor, form: OutputForm, optional_tensor=None):
    host = _host_zeros(tuple(input_tensor.shape), form)
    if optional_tensor is not None:
        ttnn.copy_host_to_device_tensor(host, optional_tensor)
        return optional_tensor
    return ttnn.to_device(host, input_tensor.device(), memory_config=form.memory_config)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _device_zeros_like(input_tensor, optional_tensor=None, form: OutputForm = None):
    """The device program (any TILE or ROW_MAJOR interleaved form); the public entry uses it where native does."""
    if form is None:
        form = output_form(input_tensor)
    if optional_tensor is not None:
        output_tensor = optional_tensor
    else:
        output_tensor = ttnn.allocate_tensor_on_device(output_spec(input_tensor, form), input_tensor.device())
        # A fresh allocation gets the device's full mesh topology. Native's output keeps the input's topology
        # when the dtype is the input's, and keeps the fresh one on a dtype override (bf8b; probed).
        if form.dtype == input_tensor.dtype:
            output_tensor.update_tensor_topology(input_tensor.tensor_topology())
    if output_tensor.buffer_num_pages() == 0:
        return output_tensor  # zero volume: nothing to write (native launches no program either)

    descriptor = _pd.get_program_descriptor(output_tensor)
    # The output is the only io tensor: the input's buffer is never bound to the program.
    ttnn.generic_op([output_tensor], descriptor)
    return output_tensor


def g6_zeros_like(
    tensor: ttnn.Tensor = None,
    *,
    dtype=None,
    layout=None,
    device=None,
    memory_config=None,
    optional_tensor: ttnn.Tensor = None,
    input_tensor: ttnn.Tensor = None,
) -> ttnn.Tensor:
    """ttnn.zeros_like's call signature (`tensor` positional or keyword; `input_tensor=` also taken)."""
    if (tensor is None) == (input_tensor is None):
        raise TypeError("g6_zeros_like: pass exactly one input tensor (positional, tensor= or input_tensor=)")
    if tensor is None:
        tensor = input_tensor
    if device is not None and _is_device_tensor(tensor) and device is not tensor.device():
        if not hasattr(device, "id") or device.id() != tensor.device().id():
            raise ValueError(f"g6_zeros_like: device {device} differs from the input's device: not supported")

    form = validate(tensor, optional_tensor=optional_tensor, dtype=dtype, layout=layout, memory_config=memory_config)
    if _native_writes_from_host(tensor, form, optional_tensor):
        return _host_zeros_like(tensor, form, optional_tensor)
    return _device_zeros_like(tensor, optional_tensor, form)
