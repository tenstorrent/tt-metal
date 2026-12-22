# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import inspect
import weakref
from types import NoneType
from typing import TYPE_CHECKING, Any, overload

import torch
from loguru import logger

import ttnn
from models.tt_dit.utils import tensor, trace_store

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import ClassVar

_OMITTED = object()

_live: weakref.WeakSet[Tracer] = weakref.WeakSet()


class StateTensor:
    """A persistent device buffer refreshed in place under tracing.

    A ttnn trace bakes its inputs' absolute addresses, so a traced input must keep the same buffer
    and only update its contents; untraced, ``update`` rebinds to the new value.
    """

    def __init__(self) -> None:
        self._data: ttnn.Tensor | None = None
        self._bound_before_traces = False

    @property
    def data(self) -> ttnn.Tensor | None:
        return self._data

    @property
    def value(self) -> ttnn.Tensor | None:
        return self._data

    @property
    def keeps_value(self) -> bool:
        """Whether the buffer still holds what the last ``update`` wrote.

        A trace replay may overwrite any buffer allocated after that trace's capture, so only a buffer
        bound while no trace was live is trusted; a caller that skips an ``update`` checks this first.
        """
        return self._data is not None and self._bound_before_traces

    def update(
        self,
        value: torch.Tensor | ttnn.Tensor,
        traced: bool,
        dtype: ttnn.DataType = ttnn.bfloat16,
        mesh_axes: list[int] | None = None,
        device: ttnn.Device | None = None,
    ) -> None:
        """Update the state tensor with a new value.
           If the tensor is used during tracing, the value is copied to (or used to initalize) the underlying tensor.

        Args:
            value: The new value to update the state tensor with.
            traced: Whether the tensor is used during tracing.
            dtype: The data type of the value.
            mesh_axes: The mesh axes of the value.
            device: The device of the value.
        """
        if torch.is_tensor(value):
            assert device is not None, "device must be provided if using torch tensor"
            value = tensor.from_torch(value, device=device, mesh_axes=mesh_axes, dtype=dtype)
        if self._data is None or not traced:
            self._data = value
            self._bound_before_traces = not any(tracer.trace_captured for tracer in live_tracers())
        else:
            ttnn.copy(value, self._data)

    def release(self) -> None:
        """Free the device buffer (a host tensor is only dropped); the next ``update`` allocates."""
        data, self._data = self._data, None
        if isinstance(data, ttnn.Tensor) and data.storage_type() == ttnn.StorageType.DEVICE:
            ttnn.deallocate(data)


# Set by the kernel-prewarm in-process cold-start around its capture pass. When active, a traced call
# constructs + records the trace-VARIANT kernels (the persistent-buffer program configs the real traced
# run uses, which an eager warmup never builds) by running the wrapped function once, but SKIPS the
# device trace capture: capture-only skips dispatch, so begin/end_trace_capture would assert on the
# setup writes and record nothing. The kernel recipes are written at program construction, which the
# forward performs -- so the prewarm records the trace kernels without a real trace. Real runs (flag
# off) capture the trace normally.
_kernel_prewarm_capturing = False


def set_kernel_prewarm_capturing(active: bool) -> None:
    global _kernel_prewarm_capturing
    _kernel_prewarm_capturing = active


class Tracer:
    """Wrapper for capturing and executing a trace of a given function.

    All inputs and outputs of the traced function must be ``ttnn.Tensor`` instances or plain
    Python scalars (``int``, ``float``, ``str``, ``bool``, ``None``), optionally nested in
    tuples, lists, or dicts.

    Important caveats:

    1. Tensors allocated after trace capture may be overwritten during trace execution.
       Host tensors are not affected. Input tensors are copied before trace execution, so
       they can safely be allocated on device if their content is not needed after execution.

    2. The tracer returns the same output tensor objects every time; a subsequent call
       overwrites previous results in place.
    """

    _traces_live: ClassVar[dict[int, int]] = {}
    # Every live tracer, for live_tracers() (shape resets and DRAM accounting); weak, so it keeps none alive.
    _instances: ClassVar[weakref.WeakSet[Tracer]] = weakref.WeakSet()

    @overload
    def __init__(
        self,
        function: Callable[..., Any],
        /,
        *,
        device: ttnn.MeshDevice,
        prep_run: bool = True,
        clone_prep_inputs: bool = True,
        hold_capture_frees: bool = False,
    ) -> None:
        ...

    @overload
    def __init__(
        self,
        function: Callable[..., Any],
        /,
        *,
        devices: Sequence[ttnn.MeshDevice],
        prep_run: bool = True,
        clone_prep_inputs: bool = True,
        hold_capture_frees: bool = False,
    ) -> None:
        ...

    def __init__(
        self,
        function: Callable[..., Any],
        /,
        *,
        device: ttnn.MeshDevice | None = None,
        devices: Sequence[ttnn.MeshDevice] | None = None,
        prep_run: bool = True,
        clone_prep_inputs: bool = True,
        hold_capture_frees: bool = False,
    ) -> None:
        """Initialize the tracer.

        If the function modifies its input tensors in place, set ``clone_prep_inputs`` to ``True``
        so that preparation runs operate on cloned inputs, leaving the originals intact for trace
        capture.

        Exactly one of ``device`` or ``devices`` must be provided. When ``devices`` is given, a
        trace is captured and executed on each device simultaneously.

        Args:
            function: Function to be traced.
            device: Single device on which to capture and execute the trace.
            devices: Multiple devices on which to capture and execute the trace simultaneously.
            prep_run: Whether to run the function once before capturing the trace.
            clone_prep_inputs: Whether to clone tensor inputs for the preparation run.
            hold_capture_frees: Keep the DRAM the function frees during capture reserved until the
                trace is released (``ttnn.set_trace_capture_hold``), so buffers allocated after
                capture (a later job's) cannot land on the trace's intermediates and be overwritten
                by a replay. Costs those intermediates without reuse, for the trace's lifetime.
        """
        if (device is None) == (devices is None):
            msg = "exactly one of 'device' or 'devices' must be provided"
            raise ValueError(msg)

        if devices is None:
            assert device is not None
            devices = (device,)

        for d in devices:
            if d.id() not in Tracer._traces_live:
                Tracer._traces_live[d.id()] = 0

        Tracer._instances.add(self)
        self._function = function
        self._devices: tuple[ttnn.MeshDevice, ...] = tuple(devices)
        self._prep_run = prep_run
        self._clone_prep_inputs = clone_prep_inputs
        self._hold_capture_frees = hold_capture_frees
        # Per-bank DRAM bytes the last capture holds (0 when the hold is off or unsupported).
        self.capture_hold_bytes = 0
        self._args: tuple[Any, ...] = ()
        self._kwargs: dict[str, Any] = {}
        self._outputs: Any = None
        self._trace_ids: tuple[ttnn.MeshTraceId, ...] | None = None
        self.capture_count = 0
        self.restore_count = 0
        self.replay_count = 0
        # Set by prepare(): inputs are on device and the prep run is done; capture_prepared() records.
        self._prepared = False
        _live.add(self)

    @staticmethod
    def release_all() -> None:
        """Release the captured trace of every live tracer."""
        for tracer in list(_live):
            try:
                tracer.release_trace()
            except RuntimeError as e:
                # e.g. the tracer's mesh was closed; release_trace cleared its state before throwing
                _live.discard(tracer)
                logger.warning(f"could not release a trace: {e}")

    def prepare(self, *args: Any, **kwargs: Any) -> Any:
        """Allocate the input buffers and run the prep run now, but capture later.

        Lets a caller put a trace's inputs and everything its first run allocates below other
        traces, and record the trace itself after every other persistent allocation, so no later
        allocation sits in its activation region. Returns the prep run's outputs (``None`` without
        ``prep_run``). Follow with ``capture_prepared()``."""
        if self._trace_ids is not None or self._prepared:
            msg = "prepare() must come before the capture, once"
            raise RuntimeError(msg)
        self._stage_inputs(args, kwargs)
        outputs = self._run_prep()
        self._prepared = True
        return outputs

    def capture_prepared(self, *, cq_id: int = 0, execute: bool = False) -> None:
        """Capture the trace of a ``prepare()``d tracer on its stored inputs."""
        if not self._prepared or self._trace_ids is not None:
            msg = "capture_prepared() needs a prepared, uncaptured tracer"
            raise RuntimeError(msg)
        self._record(cq_id=cq_id, blocking_execution=True, execute=execute)

    def __call__(
        self,
        *args: Any,
        traced: bool = True,
        tracer_cq_id: int = 0,
        tracer_blocking_execution: bool = True,
        tracer_execute_on_capture: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Capture or execute trace.

        In traced mode, the first call captures the trace and subsequent calls execute it. The
        first call's inputs initialize the stored input state; subsequent calls must pass the
        same number of positional arguments and the same set of keyword argument names. Tensor
        inputs are validated for shape/dtype/layout match; non-tensor inputs (scalars, ``None``)
        must compare equal to the captured values. Host tensor inputs are automatically moved
        to the tracer device.

        Args:
            traced: Whether to capture/execute the trace on this call. If ``False``, the wrapped
                function is called directly without tracing.
            tracer_cq_id: Command queue id.
            tracer_blocking_execution: Whether ``ttnn.execute_trace`` should block.
            tracer_execute_on_capture: Whether to execute the trace immediately after capturing it
                on the first call. If ``False``, only the trace is captured and outputs are not
                computed.
            *args: Positional inputs to pass to the wrapped function.
            **kwargs: Named inputs to pass to the wrapped function.

        Returns:
            The outputs of the wrapped function.

        Raises:
            TypeError: If outputs have unsupported types, or if subsequent traced calls do not
                match the captured arity/keyword set.
            Any exception raised by the wrapped function during first invocation.
        """
        if not traced:
            if self._function is None:
                msg = "untraced execution is not possible after the captured function has been released"
                raise RuntimeError(msg)
            if self._trace_ids is not None:
                msg = "untraced execution is not allowed after the trace has been captured"
                raise RuntimeError(msg)

            self._args = args
            self._kwargs = kwargs
            return self._function(*args, **kwargs)

        if tracer_blocking_execution and len(self._devices) != 1:
            tracer_blocking_execution = False
            logger.warning("blocking execution is not supported with multiple devices")

        if self._trace_ids is None:
            self._capture(
                args,
                kwargs,
                cq_id=tracer_cq_id,
                blocking_execution=tracer_blocking_execution,
                execute=tracer_execute_on_capture,
            )
        else:
            self._execute(args, kwargs, cq_id=tracer_cq_id, blocking=tracer_blocking_execution)

        return self._outputs

    def _capture(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        cq_id: int,
        blocking_execution: bool,
        execute: bool,
    ) -> None:
        if self._function is None:
            msg = "tracer cannot be reused after the trace was released"
            raise RuntimeError(msg)

        if self._prepared:
            # Inputs already sit in their buffers from prepare(): copy this call's values in.
            _tree_map(self._update_input, self._args, args, path_label="args")
            for name, new in kwargs.items():
                _tree_map(self._update_input, self._kwargs[name], new, path_label=f'kwargs["{name}"]')
            self._record(cq_id=cq_id, blocking_execution=blocking_execution, execute=execute)
            return

        self._stage_inputs(args, kwargs)

        if _kernel_prewarm_capturing:
            # Record the trace-variant kernels by running the forward once (program construction writes
            # the manifest recipe), then return without a device trace. trace_ids stays None, so the real
            # run captures the trace normally. See _kernel_prewarm_capturing.
            self._outputs = self._function(*self._args, **self._kwargs)
            return

        self._run_prep()
        self._record(cq_id=cq_id, blocking_execution=blocking_execution, execute=execute)

    def _stage_inputs(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        args = _tree_map(_verify_value, args, path_label="args")
        kwargs = _tree_map(_verify_value, kwargs, path_label="kwargs")
        self._args = _tree_map(self._tensor_to_device, args, path_label="args")
        self._kwargs = _tree_map(self._tensor_to_device, kwargs, path_label="kwargs")
        _tree_map(_force_copy_compile, self._args, path_label="args")
        _tree_map(_force_copy_compile, self._kwargs, path_label="kwargs")

    def _run_prep(self) -> Any:
        if not self._prep_run:
            return None
        if self._clone_prep_inputs:
            prep_args = _tree_map(_clone_tensor, self._args, path_label="args")
            prep_kwargs = _tree_map(_clone_tensor, self._kwargs, path_label="kwargs")
        else:
            prep_args = self._args
            prep_kwargs = self._kwargs
        return self._function(*prep_args, **prep_kwargs)

    def _record(self, *, cq_id: int, blocking_execution: bool, execute: bool) -> None:
        # Trace store (TT_DIT_TRACE_STORE=1): install a stored trace in place of a capture.
        store_key = None
        if trace_store.enabled() and len(self._devices) == 1 and not self._hold_capture_frees:
            d = self._devices[0]
            store_pre = trace_store.live_buffers(d)
            store_key = trace_store.key_for(self, d, cq_id, store_pre)
            restored = trace_store.restore(self, d, cq_id, store_key, store_pre)
            if restored is not None:
                trace_id, self._outputs = restored
                Tracer._traces_live[d.id()] += 1
                self._trace_ids = (trace_id,)
                self.capture_hold_bytes = 0
                self.restore_count += 1
                if execute:
                    ttnn.execute_trace(d, trace_id, cq_id=cq_id, blocking=blocking_execution)
                return

        # capture trace
        logger.debug("capturing trace...")
        trace_ids = self._begin_capture(cq_id)
        try:
            try:
                outputs = self._function(*self._args, **self._kwargs)
            finally:
                for d, trace_id in zip(self._devices, trace_ids, strict=True):
                    ttnn.end_trace_capture(d, trace_id, cq_id=cq_id)

            outputs = _tree_map(_verify_value, outputs, path_label="outputs")
        except BaseException:
            for d, trace_id in zip(self._devices, trace_ids, strict=True):
                ttnn.release_trace(d, trace_id)
            raise

        for d in self._devices:
            Tracer._traces_live[d.id()] += 1
        self._trace_ids = trace_ids
        if self._hold_capture_frees and hasattr(ttnn, "trace_capture_hold_bytes"):
            self.capture_hold_bytes = max(
                ttnn.trace_capture_hold_bytes(d, t) for d, t in zip(self._devices, trace_ids, strict=True)
            )
        self._outputs = outputs
        self.capture_count += 1
        if store_key is not None:
            trace_store.dump(self, self._devices[0], trace_ids[0], store_key, store_pre, outputs)
            trace_store.note_captured(store_key)

        if execute:
            # Trace capture records commands but does not execute them. Execute the trace to
            # actually compute outputs.
            for d, trace_id in zip(self._devices, trace_ids, strict=True):
                ttnn.execute_trace(d, trace_id, cq_id=cq_id, blocking=blocking_execution)

    def _begin_capture(self, cq_id: int) -> tuple[ttnn.MeshTraceId, ...]:
        hold = self._hold_capture_frees
        if hold and not hasattr(ttnn, "set_trace_capture_hold"):
            msg = "hold_capture_frees needs ttnn.set_trace_capture_hold (ltx-rt task #6000)"
            raise RuntimeError(msg)
        trace_ids: list[ttnn.MeshTraceId] = []
        try:
            for d in self._devices:
                # The hold binds to the capture begun while it is set; clear it right after.
                if hold:
                    ttnn.set_trace_capture_hold(d, True)
                try:
                    trace_ids.append(ttnn.begin_trace_capture(d, cq_id=cq_id))
                finally:
                    if hold:
                        ttnn.set_trace_capture_hold(d, False)
        except BaseException:
            for d, trace_id in zip(self._devices, trace_ids):
                ttnn.end_trace_capture(d, trace_id, cq_id=cq_id)
                ttnn.release_trace(d, trace_id)
            raise
        return tuple(trace_ids)

    def _execute(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        cq_id: int,
        blocking: bool,
    ) -> None:
        trace_ids = self._trace_ids
        assert trace_ids is not None

        if len(args) != len(self._args):
            msg = f"expected {len(self._args)} positional args, got {len(args)}"
            raise TypeError(msg)

        if kwargs.keys() != self._kwargs.keys():
            msg = f"expected kwargs {sorted(self._kwargs)}, got {sorted(kwargs)}"
            raise TypeError(msg)

        _tree_map(self._update_input, self._args, args, path_label="args")
        for name, new in kwargs.items():
            _tree_map(self._update_input, self._kwargs[name], new, path_label=f'kwargs["{name}"]')

        for d, trace_id in zip(self._devices, trace_ids, strict=True):
            ttnn.execute_trace(d, trace_id, cq_id=cq_id, blocking=blocking)

        self.replay_count += 1

    @property
    def trace_captured(self) -> bool:
        """Whether a trace has been captured and is ready for execution."""
        return self._trace_ids is not None

    @property
    def inputs(self) -> dict[int | str, Any]:
        """Stored inputs from the most recent call (empty before the first call).

        Keyed by parameter name (``str``) for keyword inputs, or by index (``int``) for positional
        inputs. After the trace has been captured, tensor entries are the trace's input buffers, so
        the reference is a safe handle to the latest value of that input, which is useful when the
        caller needs to consume an input after trace execution. In untraced mode, tensor entries are
        simply the most recently passed references.
        """
        return {**dict(enumerate(self._args)), **self._kwargs}

    def release_trace(self) -> None:
        """Release the captured trace and clear inputs and outputs."""
        trace_ids = self._trace_ids
        # Failed capture and kernel-prewarm calls also retain input/output buffers.
        self._trace_ids = None
        self._prepared = False
        self._args = ()
        self._kwargs = {}
        self._outputs = None
        if trace_ids is None:
            return
        for d, trace_id in zip(self._devices, trace_ids, strict=True):
            Tracer._traces_live[d.id()] -= 1
            ttnn.release_trace(d, trace_id)

    def release_inputs(self) -> None:
        """Drop the references to the last call's inputs, freeing the device memory they hold.

        Only meaningful before a trace has been captured: afterwards the stored inputs are the
        trace's own input buffers, which every execution writes through.
        """
        if self._trace_ids is not None:
            msg = "inputs cannot be released once the trace has been captured"
            raise RuntimeError(msg)

        self._args = ()
        self._kwargs = {}

    def release_function(self) -> None:
        """Drop the reference to the wrapped function.

        This allows resources held by the function to be garbage collected.
        """
        self._function = None

    def _tensor_to_device(self, value: Any, *, path_label: str) -> Any:
        if not isinstance(value, ttnn.Tensor):
            return value

        if value.device() is None:
            if len(self._devices) != 1:
                msg = (
                    f"input '{path_label}' is a host tensor; host tensors are not supported "
                    "during capture when the tracer manages multiple devices"
                )
                raise ValueError(msg)
            return value.to(self._devices[0])

        if any(value.device() == d for d in self._devices):
            return value

        msg = f"input '{path_label}' device {value.device()} does not match any tracer device"
        raise ValueError(msg)

    def _update_input(self, prev: Any, new: Any, *, path_label: str) -> None:
        """Copy ``new`` into the slot ``prev`` in place."""
        if type(new) is not type(prev):
            msg = f"input '{path_label}' type {type(new)} does not match the initial type {type(prev)}"
            raise TypeError(msg)

        if isinstance(new, ttnn.Tensor):
            if new.shape != prev.shape or new.dtype != prev.dtype or new.layout != prev.layout:
                msg = f"input '{path_label}' tensor properties do not match the initial value"
                raise ValueError(msg)

            if new.device() is None:
                ttnn.copy_host_to_device_tensor(new, prev)
            else:
                if new.device() != prev.device():
                    msg = f"input '{path_label}' tensor device does not match the initial device"
                    raise ValueError(msg)

                if new.buffer_address() != prev.buffer_address():
                    ttnn.copy(new, prev)

        elif new != prev:
            msg = f"input '{path_label}' does not match the initial value"
            raise ValueError(msg)


_TRACER_VALID_INPUT_TYPES = (ttnn.Tensor, int, float, str, bool, NoneType)

_MESH_DEVICE_PARAM_NAMES: tuple[str, ...] = ("mesh_device", "device")
"""Parameter names that ``traced_function`` recognises as the Tracer's mesh device, in priority order."""


def _verify_value(value: Any, *, path_label: str) -> Any:
    if not isinstance(value, _TRACER_VALID_INPUT_TYPES):
        msg = f"value '{path_label}' has unsupported type {type(value)}"
        raise TypeError(msg)

    return value


def _is_tracer_valid_value(value: Any) -> bool:
    """Return True if ``value`` can be passed through to a ``Tracer`` as an input.

    Matches ``_TRACER_VALID_INPUT_TYPES`` plus any nesting of those inside ``tuple``,
    ``list``, or ``dict`` (the containers supported by ``Tracer._tree_map``). Used at
    call time by ``traced_function`` to classify each argument as either a tracer input
    or a bindable config value.
    """
    if isinstance(value, _TRACER_VALID_INPUT_TYPES):
        return True
    if isinstance(value, (tuple, list)):
        return all(_is_tracer_valid_value(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, _TRACER_VALID_INPUT_TYPES) and _is_tracer_valid_value(v) for k, v in value.items())
    return False


def _force_copy_compile(value: Any, *, path_label: str) -> None:
    """Compile the copy that replay uses to refresh a device input; capture itself never runs it."""
    del path_label
    if isinstance(value, ttnn.Tensor):
        ttnn.copy(value, value)


def _clone_tensor(value: Any, *, path_label: str) -> Any:
    """Clone a tensor, passing through non-tensor values unchanged."""
    del path_label
    return ttnn.clone(value) if isinstance(value, ttnn.Tensor) else value


def _tree_map(f: Callable[..., Any], x: Any, /, *xs: Any, path_label: str) -> Any:
    """Apply a function to leaves of nested data structures.

    Recursively traverses nested structures (tuples, named ones included, lists, dicts) and applies
    the given function to corresponding leaf elements across all input structures.

    Args:
        f: A callable that takes N arguments, where N is the number of input
            structures (1 + len(xs)). Applied to leaf elements.
        x: The first nested data structure to traverse.
        *xs: Additional nested data structures with the same shape as x.
        path_label: String representing the current traversal path (used for error messages).

    Returns:
        A new nested structure with the same shape as the inputs, where each leaf has been
        transformed by applying f to the corresponding leaves from all input structures.

    Raises:
        TypeError: If the input structures don't have matching types at corresponding positions.
        ValueError: If tuples/lists have different lengths or dicts have different keys.
    """
    if not isinstance(x, (tuple, list, dict)):
        return f(x, *xs, path_label=path_label)

    for y in xs:
        if not isinstance(y, type(x)):
            msg = f"types of '{path_label}' should be the same: {type(x)} != {type(y)}"
            raise TypeError(msg)

    if isinstance(x, tuple) and all(isinstance(y, tuple) for y in xs):
        for y in xs:
            if len(x) != len(y):
                msg = f"tuple lengths of '{path_label}' should be the same: {len(x)} != {len(y)}"
                raise ValueError(msg)

        items = [
            _tree_map(f, *elts, path_label=f"{path_label}[{i}]") for i, elts in enumerate(zip(x, *xs, strict=True))
        ]
        return type(x)(*items) if hasattr(type(x), "_fields") else tuple(items)

    if isinstance(x, list) and all(isinstance(y, list) for y in xs):
        for y in xs:
            if len(x) != len(y):
                msg = f"list lengths of '{path_label}' should be the same: {len(x)} != {len(y)}"
                raise ValueError(msg)

        return [_tree_map(f, *elts, path_label=f"{path_label}[{i}]") for i, elts in enumerate(zip(x, *xs, strict=True))]

    if isinstance(x, dict) and all(isinstance(y, dict) for y in xs):
        for y in xs:
            if x.keys() != y.keys():
                msg = f"dict keys of '{path_label}' should be the same: {x.keys()} != {y.keys()}"
                raise ValueError(msg)
        return {key: _tree_map(f, *(d[key] for d in (x, *xs)), path_label=f'{path_label}["{key}"]') for key in x}

    raise AssertionError  # unreachable


def live_tracers() -> list[Tracer]:
    """Every Tracer still referenced anywhere (captured or not)."""
    return list(Tracer._instances)


def tracer_io_tensors(tracer: Tracer) -> list[ttnn.Tensor]:
    """The device tensors a tracer holds: its stored inputs (the trace's input buffers once
    captured) and its outputs."""
    out: list[ttnn.Tensor] = []

    def take(value: Any, *, path_label: str) -> Any:
        if isinstance(value, ttnn.Tensor) and value.storage_type() == ttnn.StorageType.DEVICE:
            out.append(value)
        return value

    for tree in (tracer._args, tracer._kwargs, tracer._outputs):
        _tree_map(take, tree, path_label="io")
    return out


def release_traced_functions(context: Any) -> int:
    """Release every trace the @traced_function methods hold for ``context`` (keyed or not) and
    drop the entries, so the next traced call captures afresh. Returns how many were captured."""
    released = 0
    try:
        weakref.ref(context)
    except TypeError:
        return 0  # never a key of the per-instance stores
    for wrapper in list(_TRACED_WRAPPERS):
        stores = [wrapper._tracers.get(context)] + list(wrapper._tracers_keyed.get(context, {}).values())
        for tracer in stores:
            if tracer is not None:
                released += tracer.trace_captured
                tracer.release_trace()
        wrapper._tracers.pop(context, None)
        wrapper._tracers_keyed.pop(context, None)
    return released


# Every @traced_function wrapper, for release_traced_functions().
_TRACED_WRAPPERS: weakref.WeakSet[Callable[..., Any]] = weakref.WeakSet()


_TRACER_CALL_KWARGS = frozenset(
    name
    for name, param in inspect.signature(Tracer.__call__).parameters.items()
    if param.kind == inspect.Parameter.KEYWORD_ONLY
)


def traced_function(
    _fn: Callable[..., Any] | None = None,
    *,
    device: ttnn.MeshDevice | Callable[..., ttnn.MeshDevice] | None = None,
    inject_mesh_device: bool = False,
    prep_run: bool = True,
    clone_prep_inputs: bool = True,
    hold_capture_frees: bool | Callable[..., bool] = False,
) -> Any:
    """Decorator that adds optional tracing to any function or method via the ``Tracer`` class.

    Can be applied with or without arguments::

        # Method — device resolved lazily via callable from the bound context (self):
        @traced_function(device=lambda self: self.mesh_device, clone_prep_inputs=False)
        def my_method(self, x: ttnn.Tensor, scale: float) -> ttnn.Tensor: ...

        # Standalone function — device and other non-tracer-valid args are classified
        # dynamically on the first traced call. The parameter must be named `mesh_device`:
        @traced_function(clone_prep_inputs=False)
        def my_function(x, mesh_device, ccl_manager=None, pre_transfer_fn=None): ...

        # Standalone function — `mesh_device` is auto-injected as a wrapper-only kwarg
        # (like `traced`) and never forwarded to the wrapped function:
        @traced_function(inject_mesh_device=True, clone_prep_inputs=False)
        def my_pure_function(x: ttnn.Tensor, scale: float) -> ttnn.Tensor: ...

        # Call without tracing (original function, no overhead):
        result = my_function(x, mesh_device=md)
        result = my_pure_function(x, scale=1.0)
        result = model.my_method(x, scale=1.0)

        # Call with tracing (captures on first call, replays on subsequent calls):
        result = my_function(x, mesh_device=md, traced=True)
        result = my_pure_function(x, scale=1.0, mesh_device=md, traced=True)
        result = model.my_method(x, scale=1.0, traced=True)

        # With optional Tracer call-time kwargs:
        result = my_function(x, mesh_device=md, traced=True, tracer_cq_id=1, tracer_blocking_execution=False)

    The decorated callable gains a ``traced`` keyword argument at call time. When
    ``traced=False`` (the default) the original function is called directly. When
    ``traced=True`` a ``Tracer`` is lazily created on the first call and subsequent
    calls execute the captured trace.

    Three modes for supplying the Tracer's device:

    1. **Context-bound** — ``device=<callable>`` (or literal). The first
       positional argument is treated as a bindable context (typical for
       methods: ``self``), bound away via ``functools.partial``, and — when
       ``device`` is callable — passed through it to resolve the device. One
       ``Tracer`` per unique context in a ``WeakKeyDictionary``.
    2. **Auto-discovered** — ``device=None`` (omitted). The function must
       declare a parameter literally named ``mesh_device`` or ``device``
       (first match in that priority order). On the first traced call,
       each argument is classified at runtime: any value that isn't a
       ``Tracer``-valid input (``ttnn.Tensor``, scalar, ``None``, or a
       nested ``tuple``/``list``/``dict`` of those) is bound into a
       ``functools.partial``. The bind set is frozen after the first call
       and reused. The matched mesh parameter drives the ``Tracer``'s
       device. One ``Tracer`` is cached per unique tuple of bound-value
       identities.
    3. **Injected** — ``inject_mesh_device=True``. The wrapper accepts
       either ``mesh_device=`` or ``device=`` as an auto-added kwarg
       (analogous to ``traced=``), consumes it, and never forwards it to
       the wrapped function. Exactly one of the two may be supplied per
       call. The function itself must *not* declare a ``mesh_device`` or
       ``device`` parameter. Other non-tracer-valid args from the wrapped
       function's signature are still classified and bound on the first
       traced call, exactly as in mode (2).

    Decoration-time validation:
      - ``device=`` and ``inject_mesh_device=True`` are mutually exclusive.
      - ``inject_mesh_device=True`` requires the wrapped function *not* to
        declare a ``mesh_device`` or ``device`` parameter (to avoid ambiguity).
      - Omitting ``device=`` with ``inject_mesh_device=False`` on a function
        that declares neither ``mesh_device`` nor ``device`` raises ``ValueError``.

    Tracer call-time kwargs (``tracer_cq_id``, ``tracer_blocking_execution``,
    ``tracer_execute_on_capture``) are forwarded to the ``Tracer`` when tracing
    and stripped before calling the original function in the untraced path.

    A wrapper-only ``tracer_trace_key`` kwarg selects which trace to capture/replay for a
    given context, so one instance can hold several traces (e.g. the same step method captured
    at two input shapes). It defaults to ``None`` and is never forwarded to the function.

    Args:
        _fn: The function to wrap when used without parentheses (``@traced_function``).
        device: Device for tracing. For methods, pass a callable
            (e.g. ``lambda self: self.mesh_device``) so it can be resolved lazily
            from the bound context. Omit entirely for standalone functions that
            declare a ``mesh_device`` parameter or set ``inject_mesh_device=True``.
        inject_mesh_device: If ``True``, the wrapper accepts ``mesh_device=`` as an
            auto-added kwarg and consumes it without forwarding to the wrapped
            function. Mutually exclusive with ``device=``.
        prep_run: Forwarded to ``Tracer.__init__``.
        clone_prep_inputs: Forwarded to ``Tracer.__init__``.
        hold_capture_frees: Forwarded to ``Tracer.__init__``. A callable is resolved on the bound
            context when the tracer is made (e.g. ``lambda self: self.hold_capture_frees``), so a
            module can opt in per instance; it needs the context-bound path.
    """

    def _resolve_hold(context: Any) -> bool:
        if not callable(hold_capture_frees):
            return bool(hold_capture_frees)
        if context is None:
            msg = "@traced_function: a callable hold_capture_frees needs a bound context (self)"
            raise TypeError(msg)
        return bool(hold_capture_frees(context))

    def _resolve_device(context: Any) -> ttnn.MeshDevice:
        if device is None:
            msg = (
                "device= must be provided to @traced_function. "
                "Pass a ttnn.MeshDevice directly, or a callable that accepts the bound context "
                "and returns one (e.g. device=lambda self: self.mesh_device)."
            )
            raise ValueError(msg)
        return device(context) if callable(device) else device

    if inject_mesh_device and device is not None:
        msg = "@traced_function: inject_mesh_device=True is mutually exclusive with device="
        raise ValueError(msg)

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(fn)

        # First matching parameter name (in priority order) is what we'll look up at call time.
        sig_mesh_param = next((n for n in _MESH_DEVICE_PARAM_NAMES if n in sig.parameters), None)

        if inject_mesh_device and sig_mesh_param is not None:
            msg = (
                f"@traced_function: {fn.__qualname__} declares a {sig_mesh_param!r} parameter but "
                "inject_mesh_device=True would also add one. Rename the parameter, or drop "
                "inject_mesh_device=True to use signature-based auto-discovery instead."
            )
            raise ValueError(msg)

        if device is None and not inject_mesh_device and sig_mesh_param is None:
            msg = (
                f"@traced_function: {fn.__qualname__} was decorated without device= and has no "
                f"parameter named any of {_MESH_DEVICE_PARAM_NAMES}. Provide "
                "device=<callable returning a ttnn.MeshDevice> (e.g. lambda self: self.mesh_device) "
                "for methods, declare a 'mesh_device' (or 'device') parameter on the function for "
                "auto-discovery, or pass inject_mesh_device=True to have the wrapper accept one as "
                "an auto-added kwarg."
            )
            raise ValueError(msg)

        _tracers: weakref.WeakKeyDictionary[Any, Tracer] = weakref.WeakKeyDictionary()
        # Set only when ``tracer_trace_key`` is used: one context holding several traces keyed by it
        # — e.g. one method captured at multiple input shapes. Keeps ``_tracers`` (the default,
        # one-per-context store) unchanged for callers that don't key.
        _tracers_keyed: weakref.WeakKeyDictionary[Any, dict[Any, Tracer]] = weakref.WeakKeyDictionary()
        _tracers_auto: dict[tuple[int, ...], Tracer] = {}
        _auto_bind_names: tuple[str, ...] | None = None  # frozen on the first traced call

        def _needs_new_tracer(tracer: Tracer | None) -> bool:
            return tracer is None or (not tracer.trace_captured and tracer._function is None)

        @functools.wraps(fn)
        def wrapper(*args: Any, traced: bool = False, **kwargs: Any) -> Any:
            nonlocal _auto_bind_names

            # Wrapper-only: selects the trace for this context; never forwarded to fn or the Tracer.
            trace_key = kwargs.pop("tracer_trace_key", None)

            # When injecting, accept either name but only one at a time. The kwarg is consumed
            # by the wrapper in every path — it is never forwarded to the wrapped function.
            injected_mesh_device: Any = _OMITTED
            if inject_mesh_device:
                supplied = [(n, kwargs.pop(n)) for n in _MESH_DEVICE_PARAM_NAMES if n in kwargs]
                if len(supplied) > 1:
                    msg = (
                        f"@traced_function: pass only one of {_MESH_DEVICE_PARAM_NAMES} as the "
                        f"injected mesh-device kwarg; got "
                        f"{ {n: v for n, v in supplied} !r}"
                    )
                    raise TypeError(msg)
                if supplied:
                    injected_mesh_device = supplied[0][1]

            if not traced:
                for k in _TRACER_CALL_KWARGS:
                    kwargs.pop(k, None)
                return fn(*args, **kwargs)

            # Auto-discovery path: classify args at runtime on the first traced call.
            # Everything that isn't a Tracer-valid value is bound into the partial.
            if device is None:
                tracer_call_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in _TRACER_CALL_KWARGS}
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()

                if _auto_bind_names is None:
                    _auto_bind_names = tuple(
                        name
                        for name in sig.parameters
                        if name in bound.arguments and not _is_tracer_valid_value(bound.arguments[name])
                    )
                    if not inject_mesh_device and sig_mesh_param not in _auto_bind_names:
                        md = bound.arguments.get(sig_mesh_param, None) if sig_mesh_param else None
                        msg = (
                            f"@traced_function: {fn.__qualname__} expected {sig_mesh_param!r} to "
                            f"be a non-tracer-valid value (e.g. ttnn.MeshDevice), got "
                            f"{type(md).__name__}={md!r}"
                        )
                        raise TypeError(msg)

                bind_values = {n: bound.arguments.pop(n) for n in _auto_bind_names}
                if inject_mesh_device:
                    if injected_mesh_device is _OMITTED:
                        msg = (
                            f"@traced_function: {fn.__qualname__} was called with traced=True "
                            f"but none of {_MESH_DEVICE_PARAM_NAMES} were supplied as kwargs "
                            "(required when inject_mesh_device=True)."
                        )
                        raise TypeError(msg)
                    mesh_device_val = injected_mesh_device
                    key = (id(mesh_device_val), *(id(v) for v in bind_values.values()))
                else:
                    mesh_device_val = bind_values[sig_mesh_param]
                    key = tuple(id(v) for v in bind_values.values())

                t = _tracers_auto.get(key)
                if _needs_new_tracer(t):
                    _tracers_auto[key] = Tracer(
                        functools.partial(fn, **bind_values),
                        device=mesh_device_val,
                        prep_run=prep_run,
                        clone_prep_inputs=clone_prep_inputs,
                        hold_capture_frees=_resolve_hold(None),
                    )
                return _tracers_auto[key](*bound.args, **bound.kwargs, **tracer_call_kwargs)

            # Context-bound path: first arg is a non-tracer-valid context (e.g. self); bind it away.
            # Default (no trace_key) is one Tracer per instance in _tracers; a trace_key selects
            # among several per instance in _tracers_keyed.
            if args and not isinstance(args[0], _TRACER_VALID_INPUT_TYPES):
                context, rest = args[0], args[1:]
                if trace_key is None:
                    store, store_key = _tracers, context
                else:
                    store, store_key = _tracers_keyed.setdefault(context, {}), trace_key
                if _needs_new_tracer(store.get(store_key)):
                    store[store_key] = Tracer(
                        functools.partial(fn, context),
                        device=_resolve_device(context),
                        prep_run=prep_run,
                        clone_prep_inputs=clone_prep_inputs,
                        hold_capture_frees=_resolve_hold(context),
                    )
                return store[store_key](*rest, **kwargs)

            # device= was supplied but the first positional argument is a valid Tracer input
            # (or absent), so there's no context to bind. Standalone functions should omit
            # device= and declare a 'mesh_device' parameter for auto-discovery instead.
            msg = (
                f"@traced_function: {fn.__qualname__} was called with traced=True, but device= "
                "was provided at decoration time and the first positional argument is not a "
                "bindable context (it is a tracer-valid type). For standalone functions, omit "
                "device= and declare a 'mesh_device' parameter to use auto-discovery; for "
                "methods, ensure self is passed positionally."
            )
            raise TypeError(msg)

        wrapper._tracers = _tracers  # type: ignore[attr-defined]
        wrapper._tracers_keyed = _tracers_keyed  # type: ignore[attr-defined]
        wrapper._tracers_auto = _tracers_auto  # type: ignore[attr-defined]
        _TRACED_WRAPPERS.add(wrapper)
        return wrapper

    if _fn is not None:
        return decorator(_fn)

    return decorator
