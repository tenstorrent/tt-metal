# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import contextlib
import json
import os
import threading
import traceback
from typing import Callable, Union
from loguru import logger
import pathlib
import graphviz

from ttnn._ttnn.graph import (
    RunMode,
    begin_graph_capture as _cpp_begin_graph_capture,
    end_graph_capture as _cpp_end_graph_capture,
    end_graph_capture_to_file as _cpp_end_graph_capture_to_file,
    REPORT_VERSION,
    extract_calltrace,
    extract_levelized_graph,
    TensorInfo,
    extract_peak_L1_memory_usage,
    count_intermediate_and_output_tensors,
    extract_output_info,
    extract_output_tensors,
    extract_resource_usage_per_core,
    enable_detailed_buffer_tracing,
    disable_detailed_buffer_tracing,
    is_detailed_buffer_tracing_enabled,
    is_graph_capture_active,
    track_function_start as _cpp_track_function_start,
    track_function_end as _cpp_track_function_end,
    unwind_open_functions as _cpp_unwind_open_functions,
)

from ttnn.graph_report import (
    import_report,
    extract_total_duration_from_graph,
    extract_operation_durations,
)

# ---------------------------------------------------------------------------
# Python-level I/O tracking
# ---------------------------------------------------------------------------
# The C++ graph trace does not capture Python function arguments or return
# values.  The decorator records them here so that end_graph_capture_to_file
# can embed them in the JSON report.  The offline importer then uses them
# to set correct input_tensors / output_tensors associations.

_python_io_data: list = []
_python_io_recording_enabled: bool = False
_python_stack_traces_enabled: bool = False
_python_stack_traces_auto_for_session: bool = False
_comparison_records_data: dict = {}

COMPARISON_RECORDS_SIDECAR_SUFFIX = ".comparison_records.json"


def _new_comparison_records_data() -> dict:
    return {
        "version": 1,
        "local_tensor_comparison_records": [],
        "global_tensor_comparison_records": [],
        "tensors": [],
    }


def reset_comparison_records_data():
    """Clear accumulated comparison-mode sidecar data (call at test boundaries)."""
    global _comparison_records_data
    _comparison_records_data = _new_comparison_records_data()


# Glob patterns for frames to strip from stack traces (pathlib-style).
# Matches ttnn internals (decorators/graph), pytest, pluggy, and the pytest entry script.
_STACK_TRACE_INTERNAL_PATTERNS = (
    "**/ttnn/**/decorators.py",
    "**/ttnn/decorators.py",
    "**/ttnn/**/graph.py",
    "**/ttnn/graph.py",
    "**/_pytest/**",
    "**/_pytest/config/__init__.py",
    "**/pluggy/**",
    "**/bin/pytest",
)


def enable_python_io_recording():
    """Enable recording Python-level operation arguments and tensor IDs during graph capture.

    When enabled, each operation records its kwargs, tensor summaries, and
    (optionally) Python stack traces.  This is required for
    ``end_graph_capture_to_file`` / ``graph_report`` but adds significant
    overhead — disable it when graph capture is used only for memory tracking.

    Automatically enabled by :func:`begin_graph_capture` and disabled by
    :func:`end_graph_capture` / :func:`end_graph_capture_to_file`.
    """
    global _python_io_recording_enabled
    _python_io_recording_enabled = True


def disable_python_io_recording():
    """Disable Python-level I/O recording during graph capture."""
    global _python_io_recording_enabled
    _python_io_recording_enabled = False


def is_python_io_recording_enabled() -> bool:
    """Return whether Python I/O recording is currently enabled."""
    return _python_io_recording_enabled


# ---------------------------------------------------------------------------
# Python-level operation scopes
# ---------------------------------------------------------------------------
# The operation decorators wrap every ttnn operation in a function scope so that the C++
# sub-operations it dispatches are nested under the name the user called.  The depth of those
# scopes is what tells the next operation whether it is a top-level one; see
# :func:`track_function_start`.  It is kept per thread to match the graph processor stack,
# which is thread-local in C++: a capture only ever observes the thread that began it.


class _OperationScopeDepth(threading.local):
    value = 0


_operation_scope_depth = _OperationScopeDepth()


def track_function_start(function_name):
    """Open a function scope for a Python-level operation in the active graph capture.

    A top-level operation first unwinds whatever scopes the capture still holds open.  An
    operation that raised from a call site with no scope guard never emitted its
    ``function_end``, and leaving its scope open would record this operation — and every one
    after it — as a child of an operation that is already dead, hiding them from the report.
    Nothing can legitimately be open at this point: the decorators close
    their scope in a ``finally``, so a depth of zero means no operation is in flight.

    Args:
        function_name: The operation name (e.g. ``"ttnn.conv2d"``)
    """
    if _operation_scope_depth.value == 0:
        _cpp_unwind_open_functions(
            f"Operation did not complete: its graph scope was still open when '{function_name}' started"
        )
    _cpp_track_function_start(function_name)
    _operation_scope_depth.value += 1


def track_function_end():
    """Close the function scope opened by the matching :func:`track_function_start`."""
    if _operation_scope_depth.value > 0:
        _operation_scope_depth.value -= 1
    _cpp_track_function_end()


def _configure_python_stack_traces_for_outer_graph_capture(ttnn_mod) -> None:
    """Outermost ``begin_graph_capture`` only: turn on Python stacks if ``CONFIG`` allows.

    Stack traces are enabled when either ``enable_graph_python_stack_traces`` or
    ``enable_detailed_tensor_report`` on ``ttnn_mod.CONFIG`` is true (each defaults to
    false if missing on older ``_ttnn`` builds).  The latter is required for
    ``tensor_lifetime`` source file/line columns in :mod:`ttnn.graph_report`.
    Sets ``_python_stack_traces_auto_for_session`` so the matching
    ``end_graph_capture`` / ``end_graph_capture_to_file`` can disable traces again
    when this path enabled them.
    """
    global _python_stack_traces_auto_for_session
    if _python_stack_traces_enabled:
        _python_stack_traces_auto_for_session = False
        return
    enable_traces = getattr(ttnn_mod.CONFIG, "enable_graph_python_stack_traces", False) or getattr(
        ttnn_mod.CONFIG, "enable_detailed_tensor_report", False
    )
    if enable_traces:
        enable_python_stack_traces()
        _python_stack_traces_auto_for_session = True
    else:
        _python_stack_traces_auto_for_session = False


def enable_python_stack_traces():
    """Enable capturing Python call stacks in graph trace records.

    Ignores ``ttnn.CONFIG.enable_graph_python_stack_traces`` (use for tests, for
    :func:`full_graph_capture`, or explicit ``record_python_operation`` use
    outside graph capture).
    """
    global _python_stack_traces_enabled
    _python_stack_traces_enabled = True


def disable_python_stack_traces():
    """Disable capturing Python call stacks in graph trace records."""
    global _python_stack_traces_enabled
    _python_stack_traces_enabled = False


def is_python_stack_trace_enabled() -> bool:
    """Return whether Python stack trace capture is currently enabled."""
    return _python_stack_traces_enabled


def _capture_python_stack_trace() -> list[str]:
    """Capture the current Python call stack, filtering out ttnn internals.

    Returns a list of formatted frame strings (file:line in function) with
    infrastructure frames from decorators.py and graph.py removed.
    """
    frames = traceback.extract_stack()
    result = []

    for frame in frames:
        try:
            filename = str(frame.filename)
            path = pathlib.PurePath(filename)

            # Match without filesystem resolution to avoid fragile behavior during capture
            if any(path.match(p) for p in _STACK_TRACE_INTERNAL_PATTERNS):
                continue

            result.append(f'  File "{filename}", line {frame.lineno}, in {frame.name}\n    {frame.line}\n')
        except Exception:
            # Never let stack-trace capture break graph capture
            continue

    return result[::-1]


def _collect_tensor_ids(value) -> list:
    """Recursively extract tensor_id ints from ttnn.Tensor and torch.Tensor objects."""
    import ttnn

    try:
        import torch

        _tensor_types = (ttnn.Tensor, torch.Tensor)
    except ImportError:
        _tensor_types = (ttnn.Tensor,)

    ids: list[int] = []
    if isinstance(value, _tensor_types):
        tid = getattr(value, "tensor_id", None)
        if tid is not None:
            ids.append(int(tid))
    elif isinstance(value, (list, tuple)):
        for item in value:
            ids.extend(_collect_tensor_ids(item))
    return ids


def begin_graph_capture(run_mode=None, *, _internal=False):
    """Wrapper that clears Python I/O state before starting C++ capture.

    Automatically enables Python I/O recording so that
    ``end_graph_capture_to_file`` can embed operation arguments,
    tensor IDs, and (when enabled) Python stack traces in the JSON report / sidecar.

    On the outermost Python-started capture only, Python stack traces may be
    turned on by ``_configure_python_stack_traces_for_outer_graph_capture`` when
    ``ttnn.CONFIG.enable_graph_python_stack_traces`` or
    ``ttnn.CONFIG.enable_detailed_tensor_report`` is true (set via
    ``TTNN_CONFIG_OVERRIDES``).  Detailed tensor reporting enables traces for
    ``tensor_lifetime`` source file/line columns in :mod:`ttnn.graph_report`.

    If traces were already enabled before that configure step (for example
    after :func:`enable_python_stack_traces` or from :func:`full_graph_capture`),
    the outer session does not auto-disable them on end.

    When the outermost session ends, :func:`end_graph_capture` /
    :func:`end_graph_capture_to_file` turn traces off again only if this
    outer begin turned them on (internal ``_python_stack_traces_auto_for_session``).

    When graph capture is started from C++ (e.g. ``MemoryUsageTracker``),
    this wrapper is bypassed and Python I/O recording stays disabled,
    avoiding the associated overhead.
    """
    global _python_io_data
    global _python_io_recording_enabled
    global _python_stack_traces_auto_for_session
    global _comparison_records_data
    if not is_graph_capture_active():
        import ttnn

        _python_io_data = []
        # A user-initiated (non-internal) outermost capture starts a fresh comparison
        # sidecar scope: any records left over from earlier comparison-mode activity
        # in this process must not leak into this capture's sidecar. The per-op
        # auto-capture inside the operation wrapper passes _internal=True so that
        # comparison records still accumulate across per-op sessions (comparison mode
        # without enable_graph_report, later drained by flush_comparison_records_to_db).
        if not _internal:
            _comparison_records_data = _new_comparison_records_data()
        elif not _comparison_records_data:
            _comparison_records_data = _new_comparison_records_data()
        _python_io_recording_enabled = True
        _configure_python_stack_traces_for_outer_graph_capture(ttnn)

        if ttnn.CONFIG.enable_fast_runtime_mode:
            logger.warning(
                "Graph capture started with enable_fast_runtime_mode=true (fast dispatch). "
                "FastOperation records arguments, tensor IDs, and output tensor IDs, "
                "but does not produce per-operation captured sub-graphs. "
                "For full captured-graph detail, disable fast runtime mode via "
                "TTNN_CONFIG_OVERRIDES or ttnn.manage_config."
            )
    if run_mode is None:
        return _cpp_begin_graph_capture()
    return _cpp_begin_graph_capture(run_mode)


def _end_python_session_if_outermost() -> bool:
    """After a C++ capture has ended, successfully or not: when no capture is left active, stop Python I/O recording
    and turn off the stack traces this session's begin turned on. Returns whether that was the outermost capture."""
    global _python_io_recording_enabled, _python_stack_traces_auto_for_session
    if is_graph_capture_active():
        return False
    _python_io_recording_enabled = False
    if _python_stack_traces_auto_for_session:
        disable_python_stack_traces()
        _python_stack_traces_auto_for_session = False
    return True


def end_graph_capture():
    """End graph capture and return the captured graph.

    Automatically disables Python I/O recording when the outermost
    capture session ends.  If Python stack traces were enabled by auto-capture they are disabled again.
    """
    try:
        result = _cpp_end_graph_capture()
    finally:
        # The C++ capture ends even when finalizing it throws, so end the Python side on that path too.
        _end_python_session_if_outermost()
    return result


def end_graph_capture_to_file(report_path):
    """End graph capture, write the C++ report to *report_path* and the Python I/O and comparison records to sidecars
    beside it, and return the captured graph.

    The capture ends even when a write fails. When it was the outermost capture, the Python side ends with it: I/O
    recording stops, the stack traces this capture turned on are turned off, and its I/O and comparison records are
    dropped, whether they were written or not. A failed nested write leaves the records to the outer capture, which can
    still write them.
    """
    global _python_io_data
    try:
        result_str = _cpp_end_graph_capture_to_file(report_path)
        if _python_io_data:
            _write_python_io_sidecar(report_path)
        if has_comparison_records():
            _write_comparison_records_sidecar(report_path)
            if is_graph_capture_active():
                # Written to this nested capture's sidecar; the outer capture's starts from what comes after.
                reset_comparison_records_data()
    finally:
        if _end_python_session_if_outermost():
            # Kept, the records of a report that may not exist would wait for the next capture, and the comparison
            # records be stored by a later flush_comparison_records_to_db with another session's.
            reset_comparison_records_data()
            _python_io_data = []
    return json.loads(result_str)


# Mesh coordinates listed one by one in a tensor summary before the rest are counted instead. Every tensor argument of
# every operation carries the summary, in the Python I/O sidecar and the report DB, so a tensor spread over a
# 16x8 multi-host mesh would otherwise add 128 coordinates to each.
_MAX_MESH_COORDS_LISTED = 8
# The two shortened forms, kept fixed so a tool can parse the count back out: the whole mesh, and the last entry after
# the first few coordinates. The marker counts every coordinate, where _safe_arg_str's "... +N more" counts the sequence
# elements it dropped: a different thing, and a different spelling, so a tool that treats "+N more" as a cut operand
# list (the Quasar graph-ops generator does) doesn't skip every argument of a tensor spread over a large mesh.
_MESH_COORDS_WHOLE_MESH_FORMAT = "all {count}"
_MESH_COORDS_COUNT_MARKER_FORMAT = "... {count} in all"


def _mesh_coords_summary(mesh_coords, device) -> list[str] | str:
    """The tensor's mesh coordinates: a list of each one for a few; for more, the string ``all <n>`` when a device
    tensor spans its whole mesh, else a list of the first few and a ``... <n> in all`` count. A host tensor has no mesh
    to compare with, so it always gets the list form."""
    listed = [str(c) for c in mesh_coords[:_MAX_MESH_COORDS_LISTED]]
    if len(mesh_coords) <= _MAX_MESH_COORDS_LISTED:
        return listed
    if device is not None and len(mesh_coords) == device.get_num_devices():
        return _MESH_COORDS_WHOLE_MESH_FORMAT.format(count=len(mesh_coords))
    return listed + [_MESH_COORDS_COUNT_MARKER_FORMAT.format(count=len(mesh_coords))]


def _ttnn_tensor_summary(t) -> str:
    """Build a rich one-line summary of a ttnn.Tensor.

    All properties accessed here are always present on ttnn.Tensor and never
    trigger device data reads:
      - shape, dtype, layout, tensor_id: plain attributes on every tensor
      - memory_config(): stored in TensorSpec, available for host and device tensors
      - storage_type(), is_allocated(): always safe
      - device(): returns None for host tensors, MeshDevice* otherwise
      - tensor_topology(): always returns a TensorTopology reference
    """
    info: dict = {}

    info["shape"] = t.shape
    info["dtype"] = t.dtype
    info["layout"] = t.layout
    info["memory_config"] = t.memory_config()
    info["storage_type"] = t.storage_type()
    info["tensor_id"] = t.tensor_id
    info["is_allocated"] = t.is_allocated()

    device = t.device()
    if device is not None:
        info["device_id"] = device.id()
        info["mesh_shape"] = str(device.shape)

    topology = t.tensor_topology()
    mesh_coords = topology.mesh_coords()
    if mesh_coords:
        info["mesh_coords"] = _mesh_coords_summary(mesh_coords, device)
    dist_shape = topology.distribution_shape()
    if dist_shape is not None:
        info["distribution_shape"] = str(dist_shape)
    placements = topology.placements()
    if placements:
        info["placements"] = [str(p) for p in placements]

    parts = [f"{k}={v}" for k, v in info.items() if v is not None]
    return f"ttnn.Tensor({', '.join(parts)})"


# Cap on how many elements of a sequence argument are summarized individually. A captured
# ttnn.concat takes as many operands as the model splits into -- 6 for a Qwen3-VL LM head -- so 32
# records every sequence seen so far with room to spare, while bounding the cost of an argument
# repr on a pathological call.
_MAX_SEQUENCE_ELEMENTS = 32
# How deep the element-wise walk goes. Every sequence argument observed in a capture so far is a
# flat list of tensors (depth 1: ttnn.concat, the CCL ops); the limit exists to bound recursion on
# an unexpected or self-referential structure, not to describe a shape we expect, so it is set a
# few levels above the observed maximum. Crossing it is safe by construction: the walk elides
# rather than falling back to str(), and _holds_tensor treats "too deep to search" as "assume a
# tensor is in there".
_MAX_SEQUENCE_DEPTH = 4


def _tensor_types():
    """(ttnn.Tensor, torch.Tensor) -- or just ttnn's when torch is not installed."""
    import ttnn

    try:
        import torch

        return (ttnn.Tensor, torch.Tensor)
    except ImportError:
        return (ttnn.Tensor,)


def _holds_tensor(v, _depth=0):
    """Is ``v`` a tensor, or a sequence holding one at any depth?

    Mirrors ``_collect_tensor_ids``' recursive treatment: a tensor nested inside
    ``[[tensor]]`` reaches ``str()`` just as readily as a top-level one.

    The depth limit answers "maybe" as True: a sequence too deep to search cannot be
    shown tensor-free, and summarizing one that turns out to hold only scalars is
    harmless, where str()-ing one that holds a tensor is the device read this exists to
    prevent.
    """
    if isinstance(v, _tensor_types()):
        return True
    if isinstance(v, (list, tuple)):
        return True if _depth >= _MAX_SEQUENCE_DEPTH else any(_holds_tensor(e, _depth + 1) for e in v)
    return False


def _safe_arg_str(v, _depth=0):
    """Stringify a function argument without triggering graph-tracked operations."""
    import ttnn

    if isinstance(v, ttnn.Tensor):
        return _ttnn_tensor_summary(v)
    try:
        import torch

        if isinstance(v, torch.Tensor):
            return f"torch.Tensor(shape={list(v.shape)}, dtype={v.dtype})"
    except ImportError:
        pass
    # A sequence holding tensors -- at any nesting depth -- must be summarized element-wise. str()
    # on a list of ttnn.Tensors calls repr() on each one, which reads the whole tensor back to host
    # (ttnn::to_string -> Tensor::cpu). That is expensive everywhere, dumps tensor contents into the
    # report, and is outright fatal inside a device trace capture ("Reads are not supported during
    # trace capture") -- which is how ttnn.concat, the one op taking a tensor list, killed capture
    # runs. torch tensors in a sequence are summarized for the same no-dump reason (host-side, so
    # noise rather than a fault).
    if isinstance(v, (list, tuple)) and _holds_tensor(v):
        open_, close = ("(", ")") if isinstance(v, tuple) else ("[", "]")
        # Past the depth limit, elide rather than fall through to str(): the whole point is that a
        # tensor below here must never be repr()'d.
        if _depth >= _MAX_SEQUENCE_DEPTH:
            return f"{open_}... {len(v)} element(s) below the summary depth limit{close}"
        head = [_safe_arg_str(e, _depth + 1) for e in v[:_MAX_SEQUENCE_ELEMENTS]]
        if len(v) > _MAX_SEQUENCE_ELEMENTS:
            head.append(f"... +{len(v) - _MAX_SEQUENCE_ELEMENTS} more")
        return f"{open_}{', '.join(head)}{close}"

    # Recording arguments is diagnostic, so a value whose repr misbehaves (e.g. a binding whose
    # std::string-returning __repr__ has no registered caster) must not take down the operation.
    try:
        return str(v)
    except Exception as e:
        return f"<unprintable {type(v).__name__}: {type(e).__name__}: {e}>"


def append_python_io_record(name):
    """Reserve a ``python_io`` slot for this operation before argument capture.

    The importer pairs records to ``function_start`` nodes by name, in order.
    Appending first keeps that queue aligned if later setup raises: the failed
    start consumes this slot instead of a later same-name operation's record.
    """
    record = {
        "name": name,
        "arguments": {},
        "input_tensor_ids": [],
    }
    _python_io_data.append(record)
    return record


def record_python_operation(name, function_args, function_kwargs, *, record=None):
    """Record a Python-level operation's arguments and I/O tensor ids.

    Called from ``FastOperation.__call__`` and ``runtime_decorator.call_wrapper``
    to capture the Python-visible arguments (named kwargs + positional args)
    that the C++ graph trace does not see.

    Decorators pass ``record`` from :func:`append_python_io_record` so the slot
    exists even if argument capture raises. Direct callers may omit it.
    """
    if record is None:
        record = append_python_io_record(name)

    args_dict = {}
    for k, v in function_kwargs.items():
        args_dict[k] = _safe_arg_str(v)
    for idx, v in enumerate(function_args):
        args_dict[str(idx)] = _safe_arg_str(v)

    record["arguments"] = args_dict
    record["input_tensor_ids"] = _collect_tensor_ids((*function_args, *function_kwargs.values()))

    if _python_stack_traces_enabled:
        try:
            record["python_stack_trace"] = _capture_python_stack_trace()
        except Exception:
            record["python_stack_trace"] = []

    return record


def record_python_operation_error(record, error_type, error_message):
    """Attach the exception to the python_io record created for this call.

    ``record`` is the object returned by :func:`append_python_io_record` or
    :func:`record_python_operation`. If no slot was reserved for this call, pass
    ``None``; do not search older records by name.
    """
    if record is None or "error" in record:
        return
    record["error"] = {"type": error_type, "message": error_message}


def store_output_tensor_ids(output_tensor_ids, record=None):
    """Attach output tensor IDs to this operation's python_io record.

    Called from both ``FastOperation.__call__`` and ``runtime_decorator.call_wrapper``,
    which pass the ``record`` they reserved with :func:`append_python_io_record`. An
    operation that calls other recorded operations is no longer the last entry when
    it finishes, so the latest entry is used only when no record is passed.
    """
    if record is None:
        if not _python_io_data:
            return
        record = _python_io_data[-1]
    record["output_tensor_ids"] = output_tensor_ids


def store_captured_graph(captured_graph_json, record=None):
    """Attach a per-op captured graph to this operation's python_io record.

    Called from ``runtime_decorator.call_wrapper`` (slow dispatch) right after
    ``end_graph_capture()`` with the ``record`` reserved for the call. Nested
    operations append their own records during the call, so the latest entry is
    used only when no record is passed.
    """
    if record is None:
        if not _python_io_data:
            return
        record = _python_io_data[-1]
    record["captured_graph"] = captured_graph_json


def record_tensor_comparison_data(
    *,
    local_tensor_comparison_records=None,
    global_tensor_comparison_records=None,
    tensors=None,
):
    """Record comparison-mode sidecar data for offline graph_report import."""
    global _comparison_records_data
    if not _comparison_records_data:
        _comparison_records_data = _new_comparison_records_data()

    if local_tensor_comparison_records:
        _comparison_records_data["local_tensor_comparison_records"].extend(local_tensor_comparison_records)
    if global_tensor_comparison_records:
        _comparison_records_data["global_tensor_comparison_records"].extend(global_tensor_comparison_records)
    if tensors:
        existing_tensor_ids = {tensor["tensor_id"] for tensor in _comparison_records_data["tensors"]}
        for tensor in tensors:
            if tensor["tensor_id"] in existing_tensor_ids:
                continue
            _comparison_records_data["tensors"].append(tensor)
            existing_tensor_ids.add(tensor["tensor_id"])


def has_comparison_records():
    return bool(
        _comparison_records_data
        and (
            _comparison_records_data["local_tensor_comparison_records"]
            or _comparison_records_data["global_tensor_comparison_records"]
            or _comparison_records_data["tensors"]
        )
    )


def _write_python_io_sidecar(report_path):
    """Write python_io data as a sidecar JSON file next to the main report.

    Avoids the expensive read-modify-write cycle on potentially huge
    (hundreds of MB) graph capture files.  The importer picks up the
    sidecar automatically when it sits alongside the main report.
    """
    report_path = pathlib.Path(report_path)
    sidecar_path = report_path.with_suffix(".python_io.json")
    with open(sidecar_path, "w") as f:
        json.dump(_python_io_data, f)


def _write_comparison_records_sidecar(report_path):
    """Write comparison-mode data next to the main graph capture report."""
    report_path = pathlib.Path(report_path)
    sidecar_path = report_path.with_suffix(COMPARISON_RECORDS_SIDECAR_SUFFIX)
    with open(sidecar_path, "w") as f:
        json.dump(_comparison_records_data, f)


def _distributed_rank_and_size():
    """(rank, world_size) of this process in the distributed context, or (0, 1) without one."""
    try:
        from ttnn._ttnn.multi_device import get_rank, get_size, is_initialized

        if is_initialized():
            return int(get_rank()), int(get_size())
    except (ImportError, OSError):
        pass
    return 0, 1


def flush_comparison_records_to_db(report_dir, *, rank=None, world_size=None):
    """Write accumulated comparison-mode records into report_dir/db.sqlite, or on a multi-rank run into this rank's own
    ``comparison_records_<r>_of_<N>.json`` for rank 0 to merge.

    Used when enable_comparison_mode is on without a full graph report import
    (enable_graph_report=false). PCC still runs during the model; this persists
    local/global_tensor_comparison_records for the visualizer.

    On a multi-rank run every rank would write comparison_records.json and open the same db.sqlite at once, so each
    rank writes only its own file and no database: a caller must then have rank 0 merge the files into db.sqlite with
    ``graph_report.import_rank_comparison_records`` once every rank has written, as the pytest graph report fixture
    does. ``rank`` and ``world_size`` are given together, or neither, for this process's place in the distributed
    context.

    Returns the file written (the database, or this rank's file), or None when there were no records to write.
    """
    if (rank is None) != (world_size is None):
        raise TypeError("flush_comparison_records_to_db takes rank and world_size together, or neither")
    if not has_comparison_records():
        return None

    from ttnn.graph_report import (
        COMPARISON_RECORDS_FALLBACK_NAME,
        rank_comparison_records_name,
        write_comparison_records,
    )

    report_dir = pathlib.Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    if rank is None:
        rank, world_size = _distributed_rank_and_size()
    if world_size > 1:
        path = report_dir / rank_comparison_records_name(rank, world_size)
        # Moved into place once complete, so a rank killed or out of space mid-write leaves no truncated file under the
        # name rank 0 reads. (A process killed outright can leave this hidden partial file, which nothing reads.)
        partial_path = path.with_name(f".{path.name}.partial.{os.getpid()}")
        try:
            with open(partial_path, "w") as f:
                json.dump(_comparison_records_data, f)
            os.replace(partial_path, path)
        finally:
            partial_path.unlink(missing_ok=True)
            reset_comparison_records_data()
        logger.info(
            f"Comparison records of rank {rank} written to {path}; rank 0 merges them into db.sqlite "
            "(graph_report.import_rank_comparison_records)"
        )
        return path

    sidecar_path = report_dir / COMPARISON_RECORDS_FALLBACK_NAME
    with open(sidecar_path, "w") as f:
        json.dump(_comparison_records_data, f)

    db_path = report_dir / "db.sqlite"
    try:
        write_comparison_records(db_path, [(rank, _comparison_records_data)])
    finally:
        reset_comparison_records_data()
    return db_path


@contextlib.contextmanager
def full_graph_capture(report_path: str, *, run_mode=None, slow_dispatch: bool = True):
    """Context manager that captures a complete graph trace with all features enabled.

    Enables Python I/O recording, Python stack traces, and detailed buffer
    tracing.  Optionally switches to slow dispatch (``Operation`` decorator)
    for per-operation captured sub-graphs.

    On exit the trace is written to *report_path* and all settings are
    restored to their previous values.

    Example::

        with ttnn.graph.full_graph_capture("my_report.json"):
            # ... run your model ...

    Args:
        report_path: Destination JSON file for the graph report.
        run_mode: ``RunMode.NORMAL`` (default) or ``RunMode.NO_DISPATCH``.
        slow_dispatch: If ``True`` (default), temporarily disables
            ``enable_fast_runtime_mode`` so ``Operation`` produces
            per-operation captured sub-graphs.
    """
    import ttnn

    prev_stack_traces = _python_stack_traces_enabled
    prev_buffer_tracing = is_detailed_buffer_tracing_enabled()
    prev_fast_runtime = ttnn.CONFIG.enable_fast_runtime_mode

    enable_python_stack_traces()
    enable_detailed_buffer_tracing()
    if slow_dispatch:
        ttnn.CONFIG.enable_fast_runtime_mode = False

    capture_open = False
    try:
        begin_graph_capture(run_mode if run_mode is not None else RunMode.NORMAL)
        capture_open = True
        yield
        # Ends this context's capture whether or not the report is written.
        capture_open = False
        end_graph_capture_to_file(report_path)
    finally:
        # Only when the body raised. Ending whatever capture is active instead would end an enclosing one (the graph
        # report fixture's, say) after this context's own capture had already ended.
        if capture_open:
            try:
                end_graph_capture()
            except Exception as exception:
                # Finalizing the capture threw. It has still ended; the body's own error is the one to raise.
                logger.warning(f"full_graph_capture could not end its graph capture: {exception}")
        if not prev_buffer_tracing:
            disable_detailed_buffer_tracing()
        if not prev_stack_traces:
            disable_python_stack_traces()
        ttnn.CONFIG.enable_fast_runtime_mode = prev_fast_runtime


class ExitStackWithPop(contextlib.ExitStack):
    def pop(self):
        _, context_manager = self._exit_callbacks.pop()
        context_manager(None, None, None)


def pretty_format(captured_graph):
    output = ""
    tabs = ""
    for node in captured_graph:
        if node["node_type"] == "function_end":
            tabs = tabs[:-4]

        length = 50 - len(tabs)
        format_string = f"{{:{length}}}"

        if node["node_type"] == "capture_start":
            node_string = format_string.format("Capture Start")
        elif node["node_type"] == "capture_end":
            node_string = format_string.format("Capture End")
        elif node["node_type"] == "buffer":
            node_string = format_string.format("Add Device Buffer")
        elif node["node_type"] == "buffer_allocate":
            node_string = format_string.format("Allocate Device Buffer")
        elif node["node_type"] == "buffer_deallocate":
            node_string = format_string.format("Deallocate Device Buffer")
        elif node["node_type"] == "function_start":
            node_string = format_string.format("Function Start: " + node["params"]["name"])
        elif node["node_type"] == "function_end":
            node_string = format_string.format("Function End:   " + node["params"]["name"])
        elif node["node_type"] == "tensor":
            node_string = format_string.format("Add Tensor: " + str(node["params"]["tensor_id"]))
        elif node["node_type"] == "circular_buffer_allocate":
            node_string = format_string.format("Allocate Circular Buffer")
        elif node["node_type"] == "dataflow_buffer_allocate":
            node_string = format_string.format("Allocate Dataflow Buffer")
        elif node["node_type"] == "scratchpad_allocate":
            node_string = format_string.format("Allocate Kernel Scratchpad")
        elif node["node_type"] == "circular_buffer_deallocate_all":
            node_string = format_string.format("Deallocate All Program-Scope L1")
        elif node["node_type"] == "sub_device_manager":
            node_string = format_string.format("Sub-Device Manager: " + str(node["params"]["sub_device_manager_id"]))
        elif node["node_type"] == "program_execution":
            sub_device_id = node["params"].get("sub_device_id")
            node_string = format_string.format(
                "Program Execution: sub-device " + (str(sub_device_id) if sub_device_id is not None else "unresolved")
            )
        else:
            raise ValueError(f"Unknown node type: {node['node_type']}")

        output += f"{tabs}{node_string}\n"

        if node["node_type"] == "function_start":
            tabs += "    "

    return output


def pretty_print(captured_graph):
    print(pretty_format(captured_graph))


def visualize_node(
    graphviz_graph,
    node,
):
    node_type = node["node_type"]
    params = node["params"]

    label = node_type
    if node_type == "function_start":
        function_name = params["name"]
        label += f"\n{function_name}"
    elif node_type == "function_end":
        function_name = params["name"]
        label += f"\n{function_name}"
    elif node_type == "tensor":
        tensor_id = params["tensor_id"]
        label += f"\n{tensor_id}"

    node_id = node["counter"]
    graphviz_graph.node(
        f"node_{node_id}",
        label,
        fillcolor="#DCDCDC",
    )


def visualize_edge(graphviz_graph, source_node_id, sink_node_id):
    graphviz_graph.edge(f"node_{source_node_id}", f"node_{sink_node_id}")


_LEVEL_COLORS = [
    "#0000ff80",
    "#ee00ee80   ",
    "#ff000080",
    "#eeee0080",
    "#00ff0080",
    "#00eeee80",
]


def _visualize(
    context_stack,
    graphviz_graph,
    captured_graph,
    *,
    file_name,
    visualize_node,
    visualize_edge,
) -> graphviz.Digraph:
    subgraph_counter = 0
    graph_stack = []
    level = 0
    for node in captured_graph:
        if node["node_type"] == "function_start":
            graph_stack.append(graphviz_graph)
            graphviz_graph = context_stack.enter_context(graphviz_graph.subgraph(name=f"subgraph_{subgraph_counter}"))
            subgraph_counter += 1
            level += 1

            graphviz_graph.attr(
                fontcolor="black",
                bgcolor=_LEVEL_COLORS[level % len(_LEVEL_COLORS)],
                cluster="true",
                label=node["params"]["name"],
                rankdir="TB",
                shape="hexagon",
            )
            graphviz_graph.node_attr["style"] = "filled"

        visualize_node(graphviz_graph, node)

        if node["node_type"] == "function_end":
            context_stack.pop()
            graphviz_graph = graph_stack.pop()
            level -= 1

    if graph_stack:
        raise ValueError("Call stack not empty")

    for node in captured_graph:
        for connection in node["connections"]:
            visualize_edge(graphviz_graph, node["counter"], connection)

    if file_name is not None:
        file_name = pathlib.Path(file_name)
        if file_name.suffix not in {".svg", ".png", ".pdf"}:
            raise ValueError(f"file_name must have a .svg, .png or .pdf suffix, not {file_name.suffix}")
        format = file_name.suffix[1:]
        graphviz_graph.render(file_name.with_suffix(""), format=format)
        logger.info(f'Graph visualization saved to "{file_name}"')

    return graphviz_graph


def visualize(
    captured_graph,
    *,
    file_name: Union[pathlib.Path, str] = None,
    visualize_node: Callable = visualize_node,
    visualize_edge: Callable = visualize_edge,
) -> graphviz.Digraph:
    if isinstance(file_name, str):
        file_name = pathlib.Path(file_name)

    graph_attr = {"ordering": "in", "rankdir": "TB"}

    node_attr = {
        "style": "filled",
        "border": "1",
        "fontsize": "10",
        "ranksep": "0.1",
        "height": "0.2",
        "fontname": "Linux libertine",
        "margin": "0",
        "shape": "box",
    }

    edge_attr = {
        "fontsize": "10",
    }

    graphviz_graph = graphviz.Digraph(
        engine="dot",
        graph_attr=graph_attr,
        node_attr=node_attr,
        edge_attr=edge_attr,
    )

    with ExitStackWithPop() as context_stack:
        return _visualize(
            context_stack,
            graphviz_graph,
            captured_graph,
            file_name=file_name,
            visualize_node=visualize_node,
            visualize_edge=visualize_edge,
        )
