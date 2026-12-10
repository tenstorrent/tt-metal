# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Attach a kernel-library multicast channel (`ttnn.Mcast`) to kernels of a ProgramSpec.

`ttnn.Mcast` lowers a channel onto a ProgramDescriptor's kernels; this module lowers it once onto stand-in
KernelDescriptors placed where the spec's kernels run, and moves what it produced into the spec as named array
arguments, read by `kernels/rms_norm_mcast_args.hpp` (MCAST_ARRAY_ARGS):

    <prefix>_mcast_ct        compile-time array: the channel's compile-time words (without semaphore ids)
    <prefix>_mcast_rt        runtime array: each core's runtime words
    <prefix>_mcast_<role>    a SemaphoreSpec on the channel's cores, bound under the same name (one per role used)
    <prefix>_mcast_<role>_type   a define naming the role's semaphore token, or std::nullptr_t

An absent channel (`attach_absent_mcast`) gets only its compile-time word (the library's ABSENT), a one-word
compile-time `<prefix>_mcast_rt` and std::nullptr_t roles.
"""

from __future__ import annotations

import ttnn

E = ttnn.experimental

ROLES = ("data_ready", "consumer_ready", "signal_source")
TOKEN = "dataflow_kernel_lib::detail::McastSemaphoreToken<sem::{}>"
# Two semaphore id bases for the stand-in lowering: the compile-time words that differ between them are the ids.
SEMAPHORE_BASES = (0, 1 << 16)


def _name(prefix, field):
    return f"{prefix}_mcast_{field}"


def _as_range_set(nodes):
    if isinstance(nodes, ttnn.CoreCoord):
        nodes = ttnn.CoreRange(nodes, nodes)
    if isinstance(nodes, ttnn.CoreRange):
        nodes = ttnn.CoreRangeSet([nodes])
    return nodes


def kernel_nodes(spec, kernel):
    """The cores `kernel` runs on: the union of the target nodes of the work units that hold it."""
    ranges = [
        r for unit in spec.work_units if kernel in unit.kernels for r in _as_range_set(unit.target_nodes).ranges()
    ]
    assert ranges, f"multicast kernel {kernel} is not placed"
    return ttnn.CoreRangeSet(ranges)


def _lower(channel, noc, prefix, nodes, first_semaphore_id):
    """The channel lowered onto one stand-in KernelDescriptor on `nodes`: (descriptor, kernel descriptor)."""
    descriptor = ttnn.ProgramDescriptor()
    stand_in = ttnn.KernelDescriptor(
        kernel_source="", core_ranges=nodes, config=ttnn.DataMovementConfigDescriptor(noc=noc)
    )
    channel.attach(descriptor, prefix, [stand_in], first_semaphore_id)
    return descriptor, stand_in


def _kernel_and_run_args(spec, run_args, kernel):
    kernels = list(spec.kernels)
    index = next(i for i, k in enumerate(kernels) if k.unique_id == kernel)
    assert kernels[index].is_data_movement_kernel(), f"multicast kernel {kernel} is not a data-movement kernel"
    kernel_run_args = list(run_args.kernel_run_args) if run_args is not None else []
    run_index = next((i for i, k in enumerate(kernel_run_args) if k.kernel == kernel), None)
    return kernels, index, kernel_run_args, run_index


def attach_mcast(channel, spec, run_args, prefix, kernels, noc=None):
    """Attach `channel` (a ttnn.Mcast built with a McastConfig on `noc`, default NOC_0) under `prefix` to the
    named data-movement `kernels` of `spec`, adding its semaphores to `spec` and each core's runtime words to
    `run_args`."""
    noc = ttnn.NOC.NOC_0 if noc is None else noc
    semaphores = list(spec.semaphores)
    added = False
    for kernel in kernels:
        nodes = kernel_nodes(spec, kernel)
        (descriptor, lowered), (_, moved) = (_lower(channel, noc, prefix, nodes, b) for b in SEMAPHORE_BASES)
        roles = len(descriptor.semaphores)
        ct, ct_moved = list(lowered.compile_time_args), list(moved.compile_time_args)
        words = [w for w, m in zip(ct, ct_moved) if w == m]
        assert len(words) == len(ct) - roles, "multicast compile-time words: semaphore ids not found"
        rt = {core: list(lowered.runtime_args[core.x][core.y]) for core in ttnn.corerange_to_cores(nodes)}
        size = len(next(iter(rt.values())))
        assert all(len(v) == size for v in rt.values()), "multicast runtime words differ in count between cores"

        if not added:
            names = {s.unique_id for s in semaphores}
            for role, sem in zip(ROLES, descriptor.semaphores):
                assert _name(prefix, role) not in names, f"multicast semaphore {_name(prefix, role)} already exists"
                semaphores.append(E.SemaphoreSpec(unique_id=_name(prefix, role), target_nodes=sem.core_ranges))
            added = True

        all_kernels, index, kernel_run_args, run_index = _kernel_and_run_args(spec, run_args, kernel)
        k = all_kernels[index]
        k.compile_time_array_args = {**k.compile_time_array_args, _name(prefix, "ct"): words}
        k.runtime_arg_schema.runtime_array_args = [
            *k.runtime_arg_schema.runtime_array_args,
            E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name=_name(prefix, "rt"), size=size),
        ]
        k.semaphore_bindings = [
            *k.semaphore_bindings,
            *(
                E.SemaphoreBinding(semaphore_spec_name=_name(prefix, role), accessor_name=_name(prefix, role))
                for role in ROLES[:roles]
            ),
        ]
        k.compiler_options.defines = {
            **k.compiler_options.defines,
            **{
                _name(prefix, role) + "_type": TOKEN.format(_name(prefix, role)) if i < roles else "std::nullptr_t"
                for i, role in enumerate(ROLES)
            },
        }
        spec.kernels = all_kernels

        if run_index is None:
            kernel_run_args.append(E.KernelRunArgs(kernel=kernel))
            run_index = len(kernel_run_args) - 1
        r = kernel_run_args[run_index]
        r.runtime_array_arg_values = {**r.runtime_array_arg_values, _name(prefix, "rt"): rt}
        run_args.kernel_run_args = kernel_run_args
    spec.semaphores = semaphores


def attach_absent_mcast(spec, prefix, kernels):
    """Give the named data-movement `kernels` of `spec` channel `prefix` absent: MCAST_ARRAY_ARGS(prefix) is
    inactive."""
    for kernel in kernels:
        stand_in = ttnn.KernelDescriptor(
            kernel_source="", core_ranges=kernel_nodes(spec, kernel), config=ttnn.DataMovementConfigDescriptor()
        )
        ttnn.attach_absent_mcast(stand_in, prefix)
        absent = list(stand_in.compile_time_args)
        all_kernels, index, _, _ = _kernel_and_run_args(spec, None, kernel)
        k = all_kernels[index]
        k.compile_time_array_args = {**k.compile_time_array_args, _name(prefix, "ct"): absent, _name(prefix, "rt"): [0]}
        k.compiler_options.defines = {
            **k.compiler_options.defines,
            **{_name(prefix, role) + "_type": "std::nullptr_t" for role in ROLES},
        }
        spec.kernels = all_kernels
