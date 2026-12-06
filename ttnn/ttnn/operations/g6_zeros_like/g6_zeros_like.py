# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros_like: +0.0 into every page of a DRAM or L1 (interleaved or sharded) TILE or ROW_MAJOR tensor shaped like the input.

Matches PyTorch zeros_like(x), and aten zeros_like.out(x, out=optional_tensor) when
optional_tensor is given. The input's data is never read: only its metadata shapes the program.
"""

from __future__ import annotations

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


def _is_supported_placement(memory_config):
    """DRAM or L1, interleaved or sharded (height / width / block, with a 2D shard spec)."""
    if memory_config.buffer_type not in (ttnn.BufferType.DRAM, ttnn.BufferType.L1):
        return False
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return True
    return memory_config.shard_spec is not None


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
    carries its tile padding, which is zero-filled too) and its device. The output is DRAM or L1,
    interleaved or sharded (2D shard spec), TILE or ROW_MAJOR; block floats only in TILE.
    """
    if not _is_device_tensor(input_tensor):
        raise ValueError("g6_zeros_like: input_tensor must be a ttnn.Tensor on device")
    if form is None:
        form = output_form(input_tensor)

    if form.layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError(f"g6_zeros_like: layout must be TILE or ROW_MAJOR, got {form.layout}")
    if form.dtype in _BLOCK_FLOATS and form.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"g6_zeros_like: {form.dtype} exists only in TILE layout, got {form.layout}")
    if not _is_supported_placement(form.memory_config):
        raise ValueError(
            f"g6_zeros_like: output must be DRAM or L1, interleaved or 2D-sharded, got {form.memory_config}"
        )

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
# Public entry point
# ---------------------------------------------------------------------------


def _native_keeps_fresh_topology(input_tensor, form: OutputForm) -> bool:
    """A fresh allocation gets the device's full mesh topology; native's output (probed on BH) has the input's,
    except where native runs its own device program with a dtype override: TILE input, TILE interleaved
    bfloat8_b output from another dtype. Its host-written forms (dtype changes included) carry the input's."""
    return (
        form.dtype == ttnn.bfloat8_b
        and input_tensor.dtype != ttnn.bfloat8_b
        and form.layout == ttnn.TILE_LAYOUT
        and input_tensor.layout == ttnn.TILE_LAYOUT
        and form.memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _device_zeros_like(input_tensor, optional_tensor=None, form: OutputForm = None):
    """The device program: every output form (any dtype, TILE or ROW_MAJOR, interleaved or sharded) is written
    by it (Refinement 7: no form is filled on the host and uploaded). Zero volume launches nothing."""
    if form is None:
        form = output_form(input_tensor)
    return _first_call(input_tensor, optional_tensor, form)[0]


@dataclass(frozen=True)
class _CallPlan:
    """Everything a call derives from its signature: output spec, topology rule, the cached program."""

    form: OutputForm
    spec: object
    keep_input_topology: bool
    program: object  # _pd.CachedProgram, or None for a zero-volume output (nothing to write, no program)


# Perf 1: the nanobind functions behind ttnn.allocate_tensor_on_device / ttnn.generic_op. Their FastOperation
# wrappers cost ~1 us each per call; when the wrapper would take its fast path anyway (fast runtime mode, no
# comparison mode, no logging, no python-io graph recording) the op calls the function directly, which is
# exactly what the wrapper would run. Otherwise it goes through the wrapper.
# The op module is imported while ttnn itself is still initializing, so these are looked up on first use.
_wrapped = None  # (allocate, allocate_fn, generic_op, generic_op_fn, config, is_python_io_recording_enabled)


def _ttnn_entry_points():
    global _wrapped
    if _wrapped is None:
        _wrapped = (
            ttnn.allocate_tensor_on_device,
            ttnn.allocate_tensor_on_device.function,
            ttnn.generic_op,
            ttnn.generic_op.function,
            ttnn.CONFIG,
            ttnn.graph.is_python_io_recording_enabled,
        )
    return _wrapped


def _wrappers_bypassable() -> bool:
    config, recording = _ttnn_entry_points()[4:]
    return (
        config.enable_fast_runtime_mode
        and not config.enable_comparison_mode
        and not config.enable_logging
        and not recording()
    )


def _output(input_tensor, optional_tensor, spec, keep_input_topology, raw=False):
    if optional_tensor is not None:
        return optional_tensor
    allocate, allocate_fn = _ttnn_entry_points()[0:2]
    output_tensor = (allocate_fn if raw else allocate)(spec, input_tensor.device())
    # A fresh allocation gets the device's full mesh topology; native's has the input's on most forms.
    if keep_input_topology:
        output_tensor.update_tensor_topology(input_tensor.tensor_topology())
    return output_tensor


def _launch(output_tensor, program, raw=False):
    if program is not None:  # None: zero volume, nothing to write (native launches no program either)
        # The output is the only io tensor: the input's buffer is never bound to the program.
        generic_op, generic_op_fn = _ttnn_entry_points()[2:4]
        (generic_op_fn if raw else generic_op)([output_tensor], program.descriptor_for(output_tensor))
    return output_tensor


def _first_call(input_tensor, optional_tensor, form: OutputForm):
    """A call whose signature is not memoized: derive the plan from the real output, run it, return both."""
    spec = output_spec(input_tensor, form)
    keep = not _native_keeps_fresh_topology(input_tensor, form)
    output_tensor = _output(input_tensor, optional_tensor, spec, keep)
    program = _pd.get_cached_program(output_tensor) if output_tensor.buffer_num_pages() != 0 else None
    return _launch(output_tensor, program), _CallPlan(form, spec, keep, program)


# Host-time fast path: a call signature seen before skips validate() and the plan. Keyed by the hashable
# parts of the signature; the input spec (hash is identity-based, equality is by value) is matched by ==.
# A hit still checks optional_tensor against the output form (it is not part of the key).
_CALL_CACHE_SIZE = 256
_call_cache: dict = {}


def _check_optional(input_tensor, optional_tensor, call: _CallPlan):
    if not _is_device_tensor(optional_tensor):
        raise ValueError("g6_zeros_like: optional_tensor must be a ttnn.Tensor on device")
    if optional_tensor.spec == call.spec:
        return  # one compare covers shape, dtype, layout and memory config
    form = call.form
    if (
        optional_tensor.dtype != form.dtype
        or optional_tensor.layout != form.layout
        or optional_tensor.memory_config() != form.memory_config
        or optional_tensor.shape != input_tensor.shape
    ):
        _validate_structure(input_tensor, optional_tensor, form)  # raises with the mismatching attribute


class _Recent:
    """The most recent signature (Perf 1): a repeated call is matched by identity / equality on the objects the
    call already holds, with no key tuple built. Equal input spec covers shape, padded shape, dtype, layout,
    memory config and tile; the device is compared by identity and the overrides by value."""

    __slots__ = ("device", "spec", "overrides", "knobs", "call")

    def __init__(self, device, spec, overrides, knobs, call):
        self.device = device
        self.spec = spec
        self.overrides = overrides
        self.knobs = knobs
        self.call = call


_recent = None


def _run_memoized(tensor, optional_tensor, call: _CallPlan):
    raw = _wrappers_bypassable()
    if optional_tensor is not None:
        _check_optional(tensor, optional_tensor, call)
    return _launch(_output(tensor, optional_tensor, call.spec, call.keep_input_topology, raw), call.program, raw)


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
    global _recent
    recent = _recent
    if recent is not None and input_tensor is None and device is None and isinstance(tensor, ttnn.Tensor):
        if (
            recent.overrides == (dtype, layout, memory_config)
            and tensor.spec == recent.spec
            and ttnn.is_tensor_storage_on_device(tensor)
            and tensor.device() is recent.device
            and recent.knobs == _pd.knobs()
        ):
            return _run_memoized(tensor, optional_tensor, recent.call)

    if (tensor is None) == (input_tensor is None):
        raise TypeError("g6_zeros_like: pass exactly one input tensor (positional, tensor= or input_tensor=)")
    if tensor is None:
        tensor = input_tensor
    if device is not None and _is_device_tensor(tensor) and device is not tensor.device():
        if not hasattr(device, "id") or device.id() != tensor.device().id():
            raise ValueError(f"g6_zeros_like: device {device} differs from the input's device: not supported")

    if not _is_device_tensor(tensor):
        validate(tensor)  # raises: the input must be a device tensor
    knobs = _pd.knobs()
    key = (
        tensor.device().id(),
        tensor.dtype,
        tensor.layout,
        tensor.memory_config(),
        dtype,
        layout,
        memory_config,
        knobs,
    )
    spec = tensor.spec
    entries = _call_cache.get(key)
    if entries is not None:
        for entry_spec, call in entries:
            if entry_spec == spec:
                _recent = _Recent(tensor.device(), spec, (dtype, layout, memory_config), knobs, call)
                return _run_memoized(tensor, optional_tensor, call)

    form = validate(tensor, optional_tensor=optional_tensor, dtype=dtype, layout=layout, memory_config=memory_config)
    output_tensor, call = _first_call(tensor, optional_tensor, form)
    if len(_call_cache) >= _CALL_CACHE_SIZE:
        _call_cache.clear()
    entries = _call_cache.setdefault(key, [])
    if len(entries) >= _CALL_CACHE_SIZE:
        entries.clear()
    entries.append((spec, call))
    _recent = _Recent(tensor.device(), spec, (dtype, layout, memory_config), knobs, call)
    return output_tensor
