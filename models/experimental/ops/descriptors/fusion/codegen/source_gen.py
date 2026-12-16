# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Fused kernel source generation: source utilities, phase namespace generation,
and the unified fused source generator.
"""

import datetime
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import ttnn

from models.experimental.ops.descriptors.fusion.cb_allocator import PhaseInfo
from models.experimental.ops.descriptors.fusion.common import (
    MultiBarrierSpec,
    _require_within_tt_metal_home,
    _tt_metal_home,
)
from models.experimental.ops.descriptors.fusion.codegen.cpp_parser import (
    inline_local_includes,
    collect_includes,
    collect_defines,
)
from models.experimental.ops.descriptors.fusion.codegen.barrier import (
    _generate_barrier_namespace,
)
from models.experimental.ops.descriptors.fusion.codegen.args import (
    _collect_phase_defines,
    _emit_define_lines,
    _emit_undef_lines,
)


# =============================================================================
# Module Constants
# =============================================================================

_SECTION_SEP = "// " + "=" * 76
_PROFILER_INCLUDE = '#include "api/debug/kernel_profiler.hpp"'
_ARRAY_INCLUDE = "#include <array>"


def _spdx_header() -> List[str]:
    """Return SPDX license header lines."""
    return [
        f"// SPDX-FileCopyrightText: \u00a9 {datetime.date.today().year} Tenstorrent USA, Inc.",
        "//",
        "// SPDX-License-Identifier: Apache-2.0",
    ]


# =============================================================================
# Source Code Utilities
# =============================================================================


def _read_kernel_source(kernel_desc: "ttnn.KernelDescriptor") -> Tuple[str, Optional[str]]:
    """Read kernel source code from a kernel descriptor.

    Returns (source_code, kernel_file_dir) where kernel_file_dir is the
    directory of the source file (for resolving local includes), or None
    if the kernel is inline SOURCE_CODE.
    """
    if kernel_desc.source_type == ttnn.KernelDescriptor.SourceType.SOURCE_CODE:
        return kernel_desc.kernel_source, None

    home = _tt_metal_home()
    source = kernel_desc.kernel_source
    # Absolute paths are used as given. Relative paths are tried under TT_METAL_HOME first, then
    # against the working directory, which is where a descriptor such as kernels/reader.cpp lives
    # when the process is already inside a subdirectory of the repo. Either candidate must resolve
    # inside TT_METAL_HOME before it is opened.
    if os.path.isabs(source):
        candidates = [source]
    else:
        candidates = [os.path.join(home, source), source]
    checked = []
    for full_path in candidates:
        try:
            resolved = _require_within_tt_metal_home(full_path)
        except ValueError:
            checked.append(full_path)
            continue
        checked.append(resolved)
        if os.path.isfile(resolved):
            with open(resolved, "r") as f:
                return f.read(), os.path.dirname(resolved)
    raise FileNotFoundError(
        f"Kernel source file not found: '{source}'. "
        f"Looked for {checked}. Each candidate must stay inside TT_METAL_HOME ({home})."
    )


# =============================================================================
# Source Transformations for Phase N>0
# =============================================================================


def _offset_compile_time_args_in_source(source: str, phase_idx: int, ct_arg_offset: int) -> str:
    """Offset get_compile_time_arg_val(N) and TensorAccessorArgs<N> for phase N>0.

    Instead of substituting literal values, we offset the indices so that
    each phase reads from its own slice of the concatenated compile-time arg
    array.  This also handles TensorAccessorArgs<N> which internally calls
    get_compile_time_arg_val(N).
    """
    if phase_idx == 0 or ct_arg_offset == 0:
        return source

    def offset_ct_arg(match):
        arg_idx = int(match.group(1))
        return f"get_compile_time_arg_val({arg_idx + ct_arg_offset})"

    source = re.sub(
        r"get_compile_time_arg_val\((\d+)\)",
        offset_ct_arg,
        source,
    )

    def offset_tensor_accessor(match):
        arg_idx = int(match.group(1))
        return f"TensorAccessorArgs<{arg_idx + ct_arg_offset}>"

    source = re.sub(
        r"TensorAccessorArgs<(\d+)>",
        offset_tensor_accessor,
        source,
    )

    return source


def _emit_rt_arg_wrapper(phase_idx: int, rt_offset: int) -> List[str]:
    """Emit the RT arg wrapper function definitions for a phase.

    Emitted once at file scope (before any #define redirect) so the
    wrapper body references the real ``get_arg_val`` / ``get_arg_addr``.
    All phases (including phase 0) get wrappers for uniform treatment.
    """
    val_name = f"phase_{phase_idx}_get_arg_val"
    addr_name = f"phase_{phase_idx}_get_arg_addr"
    return [
        f"template <typename T>",
        f"FORCE_INLINE T {val_name}(int arg_idx) {{",
        f"    return get_arg_val<T>(arg_idx + {rt_offset});",
        f"}}",
        f"static FORCE_INLINE uintptr_t {addr_name}(int arg_idx) {{",
        f"    return get_arg_addr(arg_idx + {rt_offset});",
        f"}}",
    ]


def _emit_rt_arg_define(phase_idx: int) -> List[str]:
    """Emit #define redirects for get_arg_val and get_arg_addr."""
    return [
        f"#define get_arg_val phase_{phase_idx}_get_arg_val",
        f"#define get_arg_addr phase_{phase_idx}_get_arg_addr",
    ]


def _emit_rt_arg_undef() -> List[str]:
    """Emit #undef to restore get_arg_val and get_arg_addr after a phase."""
    return ["#undef get_arg_val", "#undef get_arg_addr"]


def _emit_common_rt_arg_wrapper(phase_idx: int, crta_offset: int) -> List[str]:
    """Emit wrapper functions for common runtime arg access with offset.

    Emitted once at file scope (before any #define redirect) so the
    wrapper body references the real ``get_common_arg_val`` /
    ``get_common_arg_addr``.
    """
    name = f"phase_{phase_idx}_get_common_arg_val"
    addr_name = f"phase_{phase_idx}_get_common_arg_addr"
    return [
        f"template <typename T>",
        f"FORCE_INLINE T {name}(int arg_idx) {{",
        f"    return get_common_arg_val<T>(arg_idx + {crta_offset});",
        f"}}",
        f"static FORCE_INLINE uintptr_t {addr_name}(int arg_idx) {{",
        f"    return get_common_arg_addr(arg_idx + {crta_offset});",
        f"}}",
    ]


def _emit_common_rt_arg_define(phase_idx: int) -> List[str]:
    """Emit #define redirects for common RT arg access."""
    return [
        f"#define get_common_arg_val phase_{phase_idx}_get_common_arg_val",
        f"#define get_common_arg_addr phase_{phase_idx}_get_common_arg_addr",
    ]


def _emit_common_rt_arg_undef() -> List[str]:
    """Emit #undef to restore common RT arg access after a phase."""
    return ["#undef get_common_arg_val", "#undef get_common_arg_addr"]


# =============================================================================
# Preprocessor-Based Phase Generation
# =============================================================================


def _strip_include_lines(source: str) -> str:
    """Strip all ``#include`` lines from source.

    Used before pasting source into a namespace block — includes are
    collected separately and placed at file scope.
    """
    return "\n".join(line for line in source.split("\n") if not line.strip().startswith("#include"))


def _strip_file_scope_defines(source: str, define_names: Set[str]) -> str:
    """Strip ``#define`` lines whose name is in *define_names* from pre-main source.

    These defines are already emitted at file scope (before ``#include`` headers),
    so keeping them inside the phase namespace block would duplicate them.
    Only strips lines that appear before the first function body (``run()``
    after ``kernel_main`` renaming) to avoid touching defines inside functions.
    """
    if not define_names:
        return source

    out_lines: List[str] = []
    in_body = False
    for line in source.split("\n"):
        stripped = line.strip()
        if not in_body and stripped.startswith("void run()"):
            in_body = True
        if not in_body and stripped.startswith("#define"):
            # Extract the macro name (second token)
            parts = stripped.split(None, 2)
            if len(parts) >= 2 and parts[1] in define_names:
                continue
        out_lines.append(line)
    return "\n".join(out_lines)


_SPDX_BLOCK_RE = re.compile(
    r"(^\s*//\s*SPDX-[^\n]*\n)(^\s*//\s*\n)*(^\s*//\s*SPDX-[^\n]*\n?)*",
    re.MULTILINE,
)


def _clean_phase_source(source: str) -> str:
    """Remove SPDX comment blocks and collapse consecutive blank lines."""
    source = _SPDX_BLOCK_RE.sub("", source)
    return re.sub(r"\n{3,}", "\n\n", source).strip()


def _generate_phase_block(
    phase_idx: int,
    source_no_includes: str,
    defines: List[Tuple[str, str]],
    ct_arg_offset: int,
    phase_name: str = "",
    has_common_rt_args: bool = False,
) -> List[str]:
    """Generate a preprocessor-based phase block.

    Instead of extracting the ``kernel_main()`` body, pastes the entire
    source (with ``#include`` lines stripped, ``kernel_main`` renamed to
    ``run``, literal CT arg indices offset) into ``namespace phase_N {}``
    with preprocessor redirects:

    - ``get_named_compile_time_arg_val(name)`` → ``get_named_ct_arg("phase_N_" name)``
    - ``get_arg_val`` → ``phase_N_get_arg_val``
    - ``get_arg_addr`` → ``phase_N_get_arg_addr``
    - ``get_common_arg_val`` → ``phase_N_get_common_arg_val`` (when common RT args present)
    - ``get_common_arg_addr`` → ``phase_N_get_common_arg_addr`` (when common RT args present)

    Positional CT arg offsetting (``get_compile_time_arg_val(N)``) is done
    via regex in the caller, not via ``#define``, because some kernels use
    non-literal indices (e.g., ``method.next_compile_time_args_offset()``)
    that are already correct after ``TensorAccessorArgs<N>`` offsetting.
    """
    ns_name = f"phase_{phase_idx}"
    lines: List[str] = []

    label = f"Phase {phase_idx}: {phase_name}" if phase_name else f"Phase {phase_idx}"
    lines.append("// " + "=" * 76)
    lines.append(f"// {label}")
    lines.append("// " + "=" * 76)

    # Per-phase defines (from descriptor — preprocessor is namespace-unaware)
    if defines:
        lines.extend(_emit_define_lines(defines))

    # RT arg redirect (all phases, including phase 0)
    lines.extend(_emit_rt_arg_define(phase_idx))

    # Common RT arg redirect (when any phase has common args)
    if has_common_rt_args:
        lines.extend(_emit_common_rt_arg_define(phase_idx))

    # Named CT arg redirect (phase N>0 — phase 0 keeps original names)
    if phase_idx > 0:
        lines.append(f'#define get_named_compile_time_arg_val(name) get_named_ct_arg("phase_{phase_idx}_" name)')

    # Open namespace + paste entire source
    lines.append(f"namespace {ns_name} {{")
    lines.append("")
    lines.append(source_no_includes)
    lines.append("")
    lines.append(f"}} // namespace {ns_name}")

    # Undo named CT arg redirect
    if phase_idx > 0:
        lines.append("#undef get_named_compile_time_arg_val")

    # Undo common RT arg redirect
    if has_common_rt_args:
        lines.extend(_emit_common_rt_arg_undef())

    # Undo RT arg redirect
    lines.extend(_emit_rt_arg_undef())

    # Undo per-phase defines
    if defines:
        lines.extend(_emit_undef_lines(defines))

    lines.append("")
    return lines


# =============================================================================
# Fused Kernel Source Generation
# =============================================================================


def _generate_fused_source(
    phase_kernels: List[Dict[str, Any]],
    role_key: Any,
    phases: List[PhaseInfo],
    ct_arg_offsets: Dict[int, int],
    per_phase_cb_slots: List[List[int]],
    risc_type: str,
    role_label: str,
    rebind_info: Optional[Dict[int, List[Tuple[int, int, int]]]] = None,
    op_semaphore_info: Optional[List[Tuple[int, int]]] = None,
    multi_barrier: Optional[MultiBarrierSpec] = None,
    rt_arg_offsets: Optional[Dict[int, int]] = None,
    common_rt_arg_offsets: Optional[Dict[int, int]] = None,
    all_phase_indices: Optional[List[int]] = None,
    has_compute: bool = True,
    has_writer: bool = True,
    noop_phase_indices: frozenset = frozenset(),
) -> Optional[str]:
    """Generate fused kernel source for any RISC type.

    Uses preprocessor ``#define``/``#undef`` redirects instead of
    regex-based source transformations.  Each phase's entire source
    (with ``#include`` lines stripped) goes into ``namespace phase_N {}``
    with ``kernel_main`` redirected to ``run()``.  The outer
    ``kernel_main()`` calls ``phase_N::run()`` with barrier wait/reset
    between phases.
    """
    # Read and inline kernel sources for this role
    role_sources: List[Tuple[int, str]] = []
    phase_headers: Dict[int, List[Tuple[str, str]]] = {}

    for i, pk in enumerate(phase_kernels):
        kernel = pk.get(role_key)
        if kernel is None:
            continue
        source, kernel_dir = _read_kernel_source(kernel)
        if not source:
            continue
        headers, source = inline_local_includes(source, kernel_dir)
        phase_headers[i] = headers
        role_sources.append((i, source))

    if not role_sources:
        return None

    # Collect system includes and source-embedded defines from combined content
    all_combined = ["\n".join(c for _, c in phase_headers.get(i, [])) + "\n" + s for i, s in role_sources]
    includes = collect_includes(all_combined)
    source_defines = collect_defines(all_combined)
    must_match_defines, per_phase_defines = _collect_phase_defines(phase_kernels, role_key)

    # Deduplicate inlined header content for file scope
    header_path_seen: Set[str] = set()
    file_scope_blocks: List[str] = []
    for phase_idx, _ in role_sources:
        for resolved_path, content in phase_headers.get(phase_idx, []):
            if resolved_path not in header_path_seen:
                header_path_seen.add(resolved_path)
                # Strip #include lines (already collected at file scope)
                # and SPDX comments / blank line runs
                content_cleaned = _strip_include_lines(content)
                content_cleaned = _clean_phase_source(content_cleaned)
                if content_cleaned:
                    file_scope_blocks.append(content_cleaned)

    # File preamble
    lines = _spdx_header() + [
        "",
        f"// Auto-generated fused {role_label} kernel - {len(role_sources)} phases",
        "",
    ]

    # File-scope: MUST_MATCH defines + source-embedded defines + includes
    # Source-embedded defines (e.g., REDUCE_OP) must be at file scope so
    # system headers can reference them as template defaults.
    lines.extend(_emit_define_lines(must_match_defines))
    lines.extend(source_defines)

    # Build set of define names already at file scope so we can strip
    # their duplicates from phase source blocks.
    file_scope_define_names: Set[str] = set()
    for name, _ in must_match_defines:
        file_scope_define_names.add(name)
    for line in source_defines:
        parts = line.strip().split(None, 2)
        if len(parts) >= 2:
            file_scope_define_names.add(parts[1])
    lines.append("")
    lines.extend(includes)
    lines.append(_PROFILER_INCLUDE)
    lines.append(_ARRAY_INCLUDE)
    lines.append("")

    phase_names = {p.phase_idx: p.op_descriptor.name for p in phases}

    # File-scope: namespace blocks from inlined headers
    if file_scope_blocks:
        lines.extend([_SECTION_SEP, "// Inlined headers", _SECTION_SEP, ""])
        for block in file_scope_blocks:
            lines.append(block)
            lines.append("")
        lines.extend([_SECTION_SEP, "// End inlined headers", _SECTION_SEP, ""])

    # RT arg wrappers at file scope
    if rt_arg_offsets:
        for phase_idx, _ in role_sources:
            if phase_idx in rt_arg_offsets:
                lines.extend(_emit_rt_arg_wrapper(phase_idx, rt_arg_offsets[phase_idx]))
        lines.append("")

    # Common RT arg wrappers at file scope (when any phase has common args)
    has_common_rt_args = bool(common_rt_arg_offsets)
    if has_common_rt_args:
        for phase_idx, _ in role_sources:
            if phase_idx in common_rt_arg_offsets:
                lines.extend(_emit_common_rt_arg_wrapper(phase_idx, common_rt_arg_offsets[phase_idx]))
        lines.append("")

    # Phase blocks (preprocessor-based)
    for phase_idx, raw_source in role_sources:
        defines = per_phase_defines.get(phase_idx, [])
        ct_offset = ct_arg_offsets.get(phase_idx, 0)

        # Strip includes + file-scope defines, rename kernel_main → run,
        # offset literal CT args + TensorAccessorArgs
        source_no_includes = _strip_include_lines(raw_source)
        source_no_includes = _strip_file_scope_defines(source_no_includes, file_scope_define_names)
        source_no_includes = _clean_phase_source(source_no_includes)
        source_no_includes = re.sub(r"\bkernel_main\b", "run", source_no_includes)
        # Mark run() as noinline to reduce binary size — each phase's run()
        # is called exactly once from kernel_main(), so inlining wastes code space.
        source_no_includes = source_no_includes.replace("void run(", "__attribute__((noinline)) void run(", 1)
        source_no_includes = _offset_compile_time_args_in_source(source_no_includes, phase_idx, ct_offset)

        lines.extend(
            _generate_phase_block(
                phase_idx,
                source_no_includes,
                defines,
                ct_offset,
                phase_name=phase_names.get(phase_idx, ""),
                has_common_rt_args=has_common_rt_args,
            )
        )

    needs_barrier = multi_barrier is not None and len(multi_barrier.transition_map) > 0

    # Build set of phase indices that have a kernel for this role
    role_phase_set = set(idx for idx, _ in role_sources)

    # Determine the full list of phases for the dispatcher.
    # When mixing ops with different role sets (e.g. slice has no compute,
    # LN has compute), the dispatcher must include ALL phases so that barrier
    # wait/reset happens at every phase transition on every RISC.
    if all_phase_indices is not None:
        dispatch_phases = all_phase_indices
    else:
        dispatch_phases = [idx for idx, _ in role_sources]

    # Emit empty namespace blocks for phases without a kernel for this role.
    # Every phase gets a phase_N::run() — phases with no work get an empty body.
    for phase_idx in dispatch_phases:
        if phase_idx not in role_phase_set:
            lines.append(f"namespace phase_{phase_idx} {{ void run() {{}} }}")
            lines.append("")

    # Barrier namespace — use ALL phase indices, not just role_sources.
    # This ensures the barrier dispatch table includes ALL phase transitions
    # so that CB reset/resync and segment sync happen at every phase boundary
    # on every RISC — even if this RISC had no work in a phase.
    if needs_barrier:
        all_sources = [(i, "") for i in dispatch_phases]
        lines.extend(
            _generate_barrier_namespace(
                risc_type,
                multi_barrier,
                rebind_info or {},
                all_sources,
                per_phase_cb_slots,
                op_semaphore_info=op_semaphore_info,
                has_compute=has_compute,
                has_writer=has_writer,
                noop_phase_indices=noop_phase_indices,
            )
        )

    # kernel_main dispatcher
    lines.append("void kernel_main() {")
    if needs_barrier:
        lines.append("    barrier::init();")
        lines.append("")

    has_trailing = False
    if needs_barrier:
        last_phase_idx = dispatch_phases[-1]
        has_trailing = last_phase_idx in multi_barrier.transition_map or len(dispatch_phases) > 1

    for count, phase_idx in enumerate(dispatch_phases):
        pname = phase_names.get(phase_idx, "")
        label = f"Phase {phase_idx}: {pname}" if pname else f"Phase {phase_idx}"
        has_work = phase_idx in role_phase_set

        if has_work:
            lines.append(f"    // {label}")
            if pname:
                lines.append("    {")
                lines.append(f'#line {300 + phase_idx} "fused_zones"')
                lines.append(f'        DeviceZoneScopedN("{pname}");')
                lines.append(f"        phase_{phase_idx}::run();")
                lines.append("    }")
            else:
                lines.append(f"    phase_{phase_idx}::run();")
        else:
            lines.append(f"    // {label} (no-op)")
            lines.append(f"    phase_{phase_idx}::run();")

        is_last = count == len(dispatch_phases) - 1
        if needs_barrier and (not is_last or has_trailing):
            lines.append("    barrier::sync();")
            if not is_last:
                lines.append("")

    lines.append("}")
    lines.append("")

    return "\n".join(lines)


def _generate_coordinator_only_source(
    multi_barrier: "MultiBarrierSpec",
    rebind_info: Dict[int, List[Tuple[int, int, int]]],
    all_phase_indices: List[int],
    per_phase_cb_slots: List[List[int]],
    op_semaphore_info: Optional[List[Tuple[int, int]]],
    has_compute: bool,
    has_writer: bool,
    phase_names: Dict[int, str],
    noop_phase_indices: frozenset = frozenset(),
) -> str:
    """Generate a barrier-only coordinator source (no phase work).

    Called when no phase has a reader kernel but a barrier is needed.
    The generated kernel has no ``phase_N::run()`` calls — only barrier
    init, sync dispatch, and CB reset/rebind between phases.
    """
    lines = _spdx_header() + [
        "",
        "// Auto-generated barrier-only coordinator kernel",
        "",
        '#include "dataflow_api.h"',
        _PROFILER_INCLUDE,
        _ARRAY_INCLUDE,
        "",
    ]

    # Barrier namespace
    all_sources = [(i, "") for i in all_phase_indices]
    lines.extend(
        _generate_barrier_namespace(
            "riscv_1",
            multi_barrier,
            rebind_info,
            all_sources,
            per_phase_cb_slots,
            op_semaphore_info=op_semaphore_info,
            has_compute=has_compute,
            has_writer=has_writer,
            noop_phase_indices=noop_phase_indices,
        )
    )

    # Dispatcher — all phases are no-ops, barrier::sync() between them
    lines.append("void kernel_main() {")
    lines.append("    barrier::init();")
    lines.append("")
    has_trailing = all_phase_indices[-1] in multi_barrier.transition_map or len(all_phase_indices) > 1
    for count, phase_idx in enumerate(all_phase_indices):
        pname = phase_names.get(phase_idx, "")
        label = f"Phase {phase_idx}: {pname}" if pname else f"Phase {phase_idx}"
        lines.append(f"    // {label} (no-op for this RISC)")
        is_last = count == len(all_phase_indices) - 1
        if not is_last or has_trailing:
            lines.append("    barrier::sync();")
            if not is_last:
                lines.append("")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)
