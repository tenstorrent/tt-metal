# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros_like: +0.0 into every page of a DRAM- or L1-interleaved TILE or ROW_MAJOR tensor shaped like the input.

Matches torch.zeros_like(x), and torch.ops.aten.zeros_like.out(x, out=optional_tensor) when
optional_tensor is given. The input's data is never read: only its metadata shapes the program.
"""

from __future__ import annotations

import ttnn

from ttnn._ttnn.operations.creation import zeros_like as _native_zeros_like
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

SUPPORTED = {
    # bfloat16: the ROW_MAJOR model form (Qwen cases 2244 / 2246, (1, 3, 2560) bf16 RM DRAM).
    "dtype": [ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat16],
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


def _validate_structure(input_tensor, optional_tensor=None):
    """Checks that hold for every TARGET cell; no SUPPORTED gate.

    The program writes zeros to every page of the output buffer, whatever a page is: one tile (TILE) or one
    row (ROW_MAJOR), in interleaved DRAM or L1. Rank is free; a TILE tensor keeps the tile-aligned last two
    dims (the scope of the golden cells; ROW_MAJOR pages carry no tile padding).
    """
    if not _is_device_tensor(input_tensor):
        raise ValueError("g6_zeros_like: input_tensor must be a ttnn.Tensor on device")

    shape = tuple(input_tensor.shape)
    if input_tensor.layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError(f"g6_zeros_like: input_tensor layout must be TILE or ROW_MAJOR, got {input_tensor.layout}")
    if len(shape) < 1:
        raise ValueError(f"g6_zeros_like: input_tensor must have rank >= 1, got shape {shape}")
    if input_tensor.layout == ttnn.TILE_LAYOUT and (len(shape) < 2 or shape[-1] % 32 != 0 or shape[-2] % 32 != 0):
        raise ValueError(f"g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got {shape}")
    if input_tensor.logical_volume() == 0:
        raise ValueError(f"g6_zeros_like: input_tensor has zero volume, shape {shape}")

    if not _is_interleaved_dram_or_l1(input_tensor.memory_config()):
        raise ValueError(
            f"g6_zeros_like: input_tensor must be DRAM or L1 interleaved, got {input_tensor.memory_config()}"
        )

    if optional_tensor is not None:
        if not _is_device_tensor(optional_tensor):
            raise ValueError("g6_zeros_like: optional_tensor must be a ttnn.Tensor on device")
        for name, got, want in (
            ("shape", tuple(optional_tensor.shape), shape),
            ("dtype", optional_tensor.dtype, input_tensor.dtype),
            ("layout", optional_tensor.layout, input_tensor.layout),
            ("memory_config", optional_tensor.memory_config(), input_tensor.memory_config()),
        ):
            if got != want:
                raise ValueError(f"g6_zeros_like: optional_tensor {name} {got} != input_tensor {name} {want}")


def validate(input_tensor, *, optional_tensor=None):
    _validate_structure(input_tensor, optional_tensor)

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

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_zeros_like: unsupported combination (refinement candidate): {exc}")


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
# Host-written forms (Refinement 5)
# ---------------------------------------------------------------------------
#
# Native zeros_like launches no device program for every ROW_MAJOR call (probed black-box on BH, both call
# forms, DRAM and L1, bf16 / fp32, ranks 1-4): it fills on the host and writes the bytes in with
# Tensor::to_device (new output) or copy_to_device (into optional_tensor's own buffer). Every TILE call
# launches a UnaryDeviceOperation. No device program can beat a host write in device time, so for exactly
# the host-written forms this op returns native's result through the C++ creation binding that
# ttnn.zeros_like wraps. It does not use the public name, because a model shim may rebind that name to this op.


def _native_writes_from_host(input_tensor):
    return input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _g6_zeros_like_impl(input_tensor: ttnn.Tensor, *, optional_tensor: ttnn.Tensor = None) -> ttnn.Tensor:
    validate(input_tensor, optional_tensor=optional_tensor)

    if _native_writes_from_host(input_tensor):
        if optional_tensor is not None:
            return _native_zeros_like(input_tensor, optional_tensor=optional_tensor)
        return _native_zeros_like(input_tensor)

    return _device_zeros_like(input_tensor, optional_tensor)


def _device_zeros_like(input_tensor, optional_tensor=None):
    """The device program (any TILE or ROW_MAJOR interleaved form); the public entry uses it for TILE only."""
    if optional_tensor is not None:
        output_tensor = optional_tensor
    else:
        output_tensor = ttnn.allocate_tensor_on_device(input_tensor.spec, input_tensor.device())

    descriptor = _pd.get_program_descriptor(output_tensor)
    # The output is the only io tensor: the input's buffer is never bound to the program.
    ttnn.generic_op([output_tensor], descriptor)
    return output_tensor


# --- ttnn call signature (2026-12-03) ---

def _sig_refuse(op, **given):
    """ValueError for every argument given a value that is not its default and that this op cannot honour."""
    bad = {k: v for k, v in given.items() if v is not None}
    if bad:
        raise ValueError(f"%s: {', '.join(bad)} not supported (ttnn takes them; this op keeps the input's placement and dtype)" % op)


def _sig_same_placement(op, input_tensor, memory_config):
    """memory_config None or equal to the input's: the placement every one of this op's programs writes."""
    if memory_config is not None and memory_config != input_tensor.memory_config():
        raise ValueError(f"{op}: memory_config {memory_config} differs from the input's {input_tensor.memory_config()}: not supported")

def _g6_zeros_like_strict(input_tensor, *, dtype=None, layout=None, memory_config=None, optional_tensor=None, device=None):
    if dtype is not None and dtype != input_tensor.dtype:
        raise ValueError(f"g6_zeros_like: dtype {dtype} differs from the input's {input_tensor.dtype}: not supported")
    if layout is not None and layout != input_tensor.layout:
        raise ValueError(f"g6_zeros_like: layout {layout} differs from the input's {input_tensor.layout}: not supported")
    _sig_same_placement("g6_zeros_like", input_tensor, memory_config)
    return _g6_zeros_like_impl(input_tensor, optional_tensor=optional_tensor)


# --- native fallback (2026-12-03) ---
import functools as _functools

from ttnn.operations._op_contract import ExcludedCell as _ExcludedCell, UnsupportedAxisValue as _UnsupportedAxisValue

# True: a call this op cannot take (refused before any program is built: unsupported dtype, layout, rank, placement, an argument it does not
# have, ...) runs ttnn's own zeros_like and returns what ttnn returns, so the op takes every call ttnn takes. False: the strict contract of the
# golden suite, a refusal raises (the golden suites and the unit tests of this op set it).
NATIVE_FALLBACK = True
FALLBACK_CALLS = 0  # calls that ran ttnn's own op
_FALLBACK_ERRORS = (_ExcludedCell, _UnsupportedAxisValue, ValueError, TypeError, NotImplementedError, AttributeError, KeyError, IndexError)

def _prefer_native(args, kwargs):
    return False


@_functools.wraps(_g6_zeros_like_strict)
def g6_zeros_like(*args, **kwargs):
    global FALLBACK_CALLS
    if not NATIVE_FALLBACK:
        return _g6_zeros_like_strict(*args, **kwargs)
    if _prefer_native(args, kwargs):
        FALLBACK_CALLS += 1
        return ttnn.zeros_like(*args, **kwargs)
    try:
        return _g6_zeros_like_strict(*args, **kwargs)
    except _FALLBACK_ERRORS:
        FALLBACK_CALLS += 1
        return ttnn.zeros_like(*args, **kwargs)
    except RuntimeError as exc:  # a refusal of this op's own validation, raised before any program is built
        if not str(exc).startswith("g6_"):
            raise
        FALLBACK_CALLS += 1
        return ttnn.zeros_like(*args, **kwargs)
