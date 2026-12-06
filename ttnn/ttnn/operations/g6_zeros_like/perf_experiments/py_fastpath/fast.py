# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""py_fastpath candidates: g6_zeros_like's cached call cut down to "allocate + one dispatch".

Every variant reuses the real op's miss path (validate + plan + first launch, imported read-only from
ttnn.operations.g6_zeros_like) and only replaces what a memo hit does. One device program per call, no host
data write, same output tensor (spec + topology rule) as the real op.

  baseline  the real op's g6_zeros_like (imported).
  v1_addr   memo hit = one MRU check (input spec ==, device identity, overrides, knobs) in front of the
            real op's dict memo; per output buffer address a held ProgramDescriptor (no per-call rebuild).
  v2_mesh   v1 + the held object is a MeshProgramDescriptor over the device's mesh (what generic_op builds
            from a ProgramDescriptor on every call: skips one C++ copy of the whole descriptor).
  v4_table  v3 + the program's per-core [start_page, num_pages] move from unique runtime args into a common
            runtime-arg table (kernel copy writer_common_table.cpp in this dir); generic_op's cache-hit cost no
            longer scales with the core count. Falls back to the real op's program when the table would not
            fit the 341-word runtime-arg limit.
  v3_raw    v2 + calls allocate_tensor_on_device / generic_op through their nanobind functions (bypasses
            the ttnn FastOperation Python wrapper) whenever the wrapper would take its fast path anyway
            (fast runtime mode, no comparison mode, no logging, no python-io graph recording).
"""

from __future__ import annotations

import importlib
import os

import ttnn

M = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
_pd = M._pd

baseline = M.g6_zeros_like

_ALLOC_FN = ttnn.allocate_tensor_on_device.function
_GENERIC_FN = ttnn.generic_op.function
_ALLOC = ttnn.allocate_tensor_on_device
_GENERIC = ttnn.generic_op
_CONFIG = ttnn.CONFIG
_is_recording = ttnn.graph.is_python_io_recording_enabled

_ADDR_CACHE_SIZE = 64  # held descriptors per program; a steady loop alternates between 2 addresses


TABLE_KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "writer_common_table.cpp")
_MAX_COMMON_WORDS = 341


class _TableProgram:
    """The real op's plan, launched with the per-core args in a common-arg table (word 0 = output address)."""

    def __init__(self, writer, cbs):
        self._writer = writer
        self._cbs = cbs

    def descriptor_for(self, output_tensor):
        args = list(self._writer.common_runtime_args)
        args[0] = output_tensor.buffer_address()
        self._writer.common_runtime_args = args
        return ttnn.ProgramDescriptor(kernels=[self._writer], semaphores=[], cbs=self._cbs)


def _build_table(output_tensor):
    p = _pd.plan(output_tensor)
    xs = [c.core.x for c in p.cores]
    ys = [c.core.y for c in p.cores]
    x0, y0 = min(xs), min(ys)
    w, h = max(xs) - x0 + 1, max(ys) - y0 + 1
    if 1 + 2 * w * h > _MAX_COMMON_WORDS:
        return None
    table = [0] * (2 * w * h)
    for c in p.cores:
        slot = (c.core.y - y0) * w + (c.core.x - x0)
        table[2 * slot] = c.start_page
        table[2 * slot + 1] = c.num_pages
    zero_scratch_bytes = p.zero_scratch_bytes
    cb = ttnn.CBDescriptor(
        total_size=zero_scratch_bytes,
        core_ranges=p.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=_pd.CB_ZERO_PAGE, data_format=output_tensor.dtype, page_size=p.page_size
            )
        ],
    )
    ct = [_pd.CB_ZERO_PAGE, p.page_size, zero_scratch_bytes, p.bank_run_stride, p.head_pages, p.shard_stride, x0, y0, w]
    ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=TABLE_KERNEL,
        core_ranges=p.all_cores,
        compile_time_args=ct,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[output_tensor.buffer_address()] + table,
        config=ttnn.DataMovementConfigDescriptor(processor=_pd.WRITER_PROCESSOR, noc=_pd.WRITER_NOC),
    )
    return _TableProgram(writer, [cb])


_TABLE_CACHE: dict = {}


def _table_program(output_tensor, fallback):
    key = _pd.cache_key(output_tensor)
    prog = _TABLE_CACHE.get(key)
    if prog is None:
        prog = _build_table(output_tensor) or fallback
        _TABLE_CACHE[key] = prog
    return prog


class _Hit:
    """One memoized signature: everything a hit needs, plus held descriptors keyed by output address."""

    __slots__ = ("device", "spec", "overrides", "knobs", "call", "descs", "mesh_range", "program")

    def __init__(self, device, spec, overrides, knobs, call, program=None):
        self.program = call.program if program is None else program
        self.device = device
        self.spec = spec
        self.overrides = overrides
        self.knobs = knobs
        self.call = call
        self.descs = {}
        self.mesh_range = None


def _make(mode):
    use_mesh = mode in ("v2_mesh", "v3_raw", "v4_table")
    raw = mode in ("v3_raw", "v4_table")
    table = mode == "v4_table"
    memo: dict = {}  # (device id, dtype, layout, memory_config, overrides, knobs) -> [ _Hit ]
    mru = [None]
    stats = {"mru": 0, "memo": 0, "miss": 0, "desc_build": 0}

    def descriptor(hit, output_tensor):
        addr = output_tensor.buffer_address()
        d = hit.descs.get(addr)
        if d is None:
            stats["desc_build"] += 1
            program = hit.program
            d = program.descriptor_for(output_tensor)
            if use_mesh:
                if hit.mesh_range is None:
                    hit.mesh_range = ttnn.MeshCoordinateRange(output_tensor.device().shape)
                md = ttnn.MeshProgramDescriptor()
                md[hit.mesh_range] = d
                d = md
            if len(hit.descs) >= _ADDR_CACHE_SIZE:
                hit.descs.clear()
            hit.descs[addr] = d
        return d

    def run_hit(hit, tensor, optional_tensor):
        call = hit.call
        fast = raw and not (
            not _CONFIG.enable_fast_runtime_mode
            or _CONFIG.enable_comparison_mode
            or _CONFIG.enable_logging
            or _is_recording()
        )
        if optional_tensor is not None:
            M._check_optional(tensor, optional_tensor, call)
            out = optional_tensor
        else:
            out = (_ALLOC_FN if fast else _ALLOC)(call.spec, hit.device)
            if call.keep_input_topology:
                out.update_tensor_topology(tensor.tensor_topology())
        if hit.program is not None:
            (_GENERIC_FN if fast else _GENERIC)([out], descriptor(hit, out))
        return out

    def g6_zeros_like(
        tensor=None,
        *,
        dtype=None,
        layout=None,
        device=None,
        memory_config=None,
        optional_tensor=None,
        input_tensor=None,
    ):
        if input_tensor is not None and tensor is None:
            tensor = input_tensor
            input_tensor = None
        hit = mru[0]
        if hit is not None and input_tensor is None and tensor is not None and device is None:
            # The MRU check: spec == covers shape, padded shape, dtype, layout, memory config and tile.
            try:
                dev = tensor.device()
            except Exception:
                dev = None
            if (
                dev is hit.device
                and hit.overrides == (dtype, layout, memory_config)
                and tensor.spec == hit.spec
                and hit.knobs == _pd.knobs()
            ):
                stats["mru"] += 1
                return run_hit(hit, tensor, optional_tensor)
        # The real op's checks (argument errors, device=, host input) and its memo, then the miss path.
        if (tensor is None) == (input_tensor is None):
            raise TypeError("g6_zeros_like: pass exactly one input tensor (positional, tensor= or input_tensor=)")
        if device is not None and M._is_device_tensor(tensor) and device is not tensor.device():
            if not hasattr(device, "id") or device.id() != tensor.device().id():
                raise ValueError(f"g6_zeros_like: device {device} differs from the input's device: not supported")
        if not M._is_device_tensor(tensor):
            M.validate(tensor)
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
        entries = memo.get(key)
        if entries is not None:
            for h in entries:
                if h.spec == spec:
                    mru[0] = h
                    stats["memo"] += 1
                    return run_hit(h, tensor, optional_tensor)
        form = M.validate(
            tensor, optional_tensor=optional_tensor, dtype=dtype, layout=layout, memory_config=memory_config
        )
        stats["miss"] += 1
        if table:
            # The real op's first call, with the table program in place of its program.
            out_spec = M.output_spec(tensor, form)
            keep = not M._native_keeps_fresh_topology(tensor, form)
            output_tensor = M._output(tensor, optional_tensor, out_spec, keep)
            base = _pd.get_cached_program(output_tensor) if output_tensor.buffer_num_pages() != 0 else None
            program = None if base is None else _table_program(output_tensor, base)
            call = M._CallPlan(form, out_spec, keep, base)
            h = _Hit(tensor.device(), spec, (dtype, layout, memory_config), knobs, call, program)
            if program is not None:
                _GENERIC([output_tensor], program.descriptor_for(output_tensor))
        else:
            output_tensor, call = M._first_call(tensor, optional_tensor, form)
            h = _Hit(tensor.device(), spec, (dtype, layout, memory_config), knobs, call)
        if len(memo) >= 256:
            memo.clear()
        entries = memo.setdefault(key, [])
        if len(entries) >= 256:
            entries.clear()
        entries.append(h)
        mru[0] = h
        return output_tensor

    g6_zeros_like.memo = memo
    g6_zeros_like.stats = stats
    return g6_zeros_like


v1_addr = _make("v1_addr")
v2_mesh = _make("v2_mesh")
v3_raw = _make("v3_raw")
v4_table = _make("v4_table")

VARIANTS = {"baseline": baseline, "v1_addr": v1_addr, "v2_mesh": v2_mesh, "v3_raw": v3_raw, "v4_table": v4_table}
