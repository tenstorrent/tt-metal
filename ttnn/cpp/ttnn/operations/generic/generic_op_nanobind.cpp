// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "generic_op_nanobind.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/experimental/kernel_config_buffer.hpp>

#include "device/generic_program_spec_device_operation.hpp"
#include "generic_op.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/program_spec.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt_stl/reflection.hpp>

namespace ttnn::operations::generic {

namespace {

using ttnn::experimental::MeshProgramRunArgs;
using ttnn::experimental::MeshProgramSpec;
using ttnn::experimental::ProgramRunArgs;
using ttnn::experimental::ProgramSpec;

// A tensor argument that holds only some devices of its tensor, such as a per-device view, for generic_op's check that
// it holds every device its program runs on (operation_attributes_t::tensor_views). generic_op's other checks, which
// run first, cover every tensor argument.
bool holds_some_devices(const Tensor& tensor) {
    return is_device_tensor(tensor) && tensor.is_allocated() && !tensor.device_storage().is_uniform_storage();
}

// On a one-device mesh every tensor holds the only device, so there are no views to read. generic_op rejects
// io_tensors with no tensor on a device, and a tensor argument on another MeshDevice than io_tensors.
bool on_one_device_mesh(const std::vector<Tensor>& io_tensors) {
    const auto entry = std::ranges::find_if(
        io_tensors, [](const Tensor& tensor) { return is_device_tensor(tensor) && tensor.is_allocated(); });
    return entry == io_tensors.end() || entry->device()->num_devices() == 1;
}

TensorViews::value_type view_of(const ProgramRunArgs& run_args, std::string_view name, const Tensor& tensor) {
    const auto devices = tensor.device_storage().get_coords();
    return {run_args, std::string(name), std::vector<ttnn::MeshCoordinate>(devices.begin(), devices.end())};
}

// The views in run args made in Python, read from the ttnn.Tensors they keep, with the GIL held. The visitors capture
// one reference each, which std::function holds without allocating.
TensorViews tensor_views(const std::vector<Tensor>& io_tensors, const ProgramRunArgs& run_args) {
    if (on_one_device_mesh(io_tensors)) {
        return {};
    }
    struct Found {
        const ProgramRunArgs& run_args;
        TensorViews views;
    } found{run_args, {}};
    ttnn::program_spec::for_each_python_tensor_arg(run_args, [&found](std::string_view name, const Tensor& tensor) {
        if (holds_some_devices(tensor)) {
            found.views.push_back(view_of(found.run_args, name, tensor));
        }
    });
    return std::move(found.views);
}

TensorViews tensor_views(const std::vector<Tensor>& io_tensors, const MeshProgramRunArgs& run_args) {
    if (on_one_device_mesh(io_tensors)) {
        return {};
    }
    struct Found {
        const MeshProgramRunArgs& run_args;
        TensorViews views;
    } found{run_args, {}};
    ttnn::program_spec::for_each_python_tensor_arg(
        run_args, [&found](std::size_t program, std::string_view name, const Tensor& tensor) {
            if (holds_some_devices(tensor)) {
                found.views.push_back(view_of(found.run_args.programs[program].second, name, tensor));
            }
        });
    return std::move(found.views);
}

// The Metal 2.0 forms as Python calls them: each reads the views while it holds the GIL, then releases it for the call
// itself, as bind_function does for other overloads. ttnn::experimental's C++ functions call the same ttnn::prim
// functions without views.
Tensor generic_op_from_python(
    const std::vector<Tensor>& io_tensors, const ProgramSpec& spec, const ProgramRunArgs& run_args) {
    auto views = tensor_views(io_tensors, run_args);
    const nb::gil_scoped_release release;
    return ttnn::prim::generic_op(io_tensors, spec, run_args, std::move(views));
}

Tensor generic_op_from_python(
    const std::vector<Tensor>& io_tensors, const MeshProgramSpec& spec, const MeshProgramRunArgs& run_args) {
    auto views = tensor_views(io_tensors, run_args);
    const nb::gil_scoped_release release;
    return ttnn::prim::generic_op(io_tensors, spec.programs, run_args.programs, std::move(views));
}

void prepare_generic_op_from_python(
    const std::vector<Tensor>& io_tensors, const ProgramSpec& spec, const ProgramRunArgs& run_args) {
    auto views = tensor_views(io_tensors, run_args);
    const nb::gil_scoped_release release;
    ttnn::prim::prepare_generic_op(io_tensors, spec, run_args, std::move(views));
}

void prepare_generic_op_from_python(
    const std::vector<Tensor>& io_tensors, const MeshProgramSpec& spec, const MeshProgramRunArgs& run_args) {
    auto views = tensor_views(io_tensors, run_args);
    const nb::gil_scoped_release release;
    ttnn::prim::prepare_generic_op(io_tensors, spec.programs, run_args.programs, std::move(views));
}

// generic_op on a MeshProgramDescriptor as Python calls it: a per-range performance declaration is a dict from
// MeshCoordinateRange, as MeshProgramDescriptor takes its programs, read while the GIL is held.
Tensor mesh_program_generic_op_from_python(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor,
    const std::optional<std::variant<ttnn::experimental::ProgramPerformanceDescriptor, nb::dict>>& performance) {
    std::optional<ttnn::experimental::MeshProgramPerformance> declared;
    if (performance) {
        if (const auto* one = std::get_if<ttnn::experimental::ProgramPerformanceDescriptor>(&*performance)) {
            declared = *one;
        } else {
            std::vector<std::pair<ttnn::MeshCoordinateRange, ttnn::experimental::ProgramPerformanceDescriptor>>
                per_range;
            for (const auto& [range, program_performance] : std::get<nb::dict>(*performance)) {
                per_range.emplace_back(
                    nb::cast<ttnn::MeshCoordinateRange>(range),
                    nb::cast<ttnn::experimental::ProgramPerformanceDescriptor>(program_performance));
            }
            declared = std::move(per_range);
        }
    }
    const nb::gil_scoped_release release;
    return ttnn::generic_op(io_tensors, mesh_program_descriptor, declared);
}

}  // namespace

// Defined in generic_op_device_operation.cpp
ttsl::hash::hash_t compute_program_descriptor_hash(const tt::tt_metal::ProgramDescriptor& program_descriptor);

// The paragraphs that the Note sections of both generic_op forms' docstrings share, after each form's own first
// paragraph.
constexpr const char* OUTPUT_LABEL_FIX = R"doc(
            After a call that raises, or a ``ttnn.experimental.prepare_generic_op`` call, the label may have changed but
            the program has not run, so give back the label the output had before the call with
            ``output.update_tensor_topology(topology)``, which moves no data. Save that label first with
            ``output.tensor_topology()``, which returns a copy.

            If the program places the output's data otherwise, such as the same data on every device from a sharded
            input, or different data on each device from replicated inputs, fix the label the same way after each call
            that runs it. When every tensor in io_tensors is on every device of the mesh, build the label that ttnn
            gives its own tensors with that placement, from the output's devices::

                coords = output.tensor_topology().mesh_coords()
                shape = output.device().shape
                # The same data on every device, as ttnn.allocate_tensor_on_device labels a tensor
                # (ttnn.from_torch gives it the 1-D form, MeshShape([len(coords)]) with one Replicate):
                same = ttnn.TensorTopology(shape, [ttnn.PlacementReplicate()] * shape.dims(), coords)
                # Split along tensor dimension dim, device by device, as ttnn.shard_tensor_to_mesh_mapper does:
                split = ttnn.TensorTopology(ttnn.MeshShape([len(coords)]), [ttnn.PlacementShard(dim)], coords)

            A label can also give each mesh axis its own placement: ``shape`` with one placement for each of its
            axes, as ``ttnn.create_mesh_mapper`` labels a tensor for a ``ttnn.MeshMapperConfig`` that does not
            override the mesh shape. Split each tensor dimension across one mesh axis at most: ttnn's ops relabel any
            other axis it is split across as replicated. Tensors on part of the mesh, and data that no label
            describes, such as a partial sum on each device, are not covered here. Fix another tensor's label the
            same way if the program changes how its data is placed.
)doc";

void bind_generic_operation(nb::module_& mod) {
    std::string doc =
        R"doc(
        Executes a custom operation with user-defined kernels on the device.

        The generic_op provides a flexible interface for constructing and executing custom operations
        on device hardware. It allows specifying custom compute kernels, data movement, and control flow.

        Args:
            io_tensors (List[ttnn.Tensor]): List of input tensors and output tensor(s). Output tensor(s) must be
                pre-allocated and included as the last element(s) in the list.
            program_descriptor (ttnn.ProgramDescriptor or ttnn.MeshProgramDescriptor): Descriptor containing
                kernel specifications, computational buffer configurations, semaphores, and other execution
                parameters. Use ProgramDescriptor for SPMD mode (same program on all devices) or
                MeshProgramDescriptor for explicit per-device control.
            performance (ttnn.experimental.ProgramPerformanceDescriptor, optional): Experimental. The work each
                program does on one device: DRAM bytes read and written, FLOPs and math fidelity. Execution ignores
                it; the op profiler reports it in ATTRIBUTES (declared_dram_bytes_read, declared_dram_bytes_written,
                declared_flops, declared_math_fidelity: the largest over the mesh's programs) and in the PM columns.
                With a MeshProgramDescriptor, one declaration applies to every device's program, or a dict from
                ttnn.MeshCoordinateRange to ttnn.experimental.ProgramPerformanceDescriptor declares per program, each
                range equal to that program's range. For a program made by merge_program_descriptors, declare the
                merged program's work. The op profiler caches op info per program and declaration, so calls with other
                declared values report their own.

        Returns:
            ttnn.Tensor: Handle to the output tensor, the last entry of io_tensors. When the tensors are not all on
            the same devices, it holds only its parts on the devices of the tensor in io_tensors that is on the
            fewest devices.

        Note:
            The output's tensor topology is a label of how its data is placed across the mesh: its mesh placements and
            distribution shape. As for most ops, each generic_op call merges this label from the labels of all the
            tensors in io_tensors, the output's own included, so a tensor sharded along a mesh axis usually makes the
            output sharded along it. Other tensors in io_tensors keep their labels. The label changes before the program
            is compiled and before some of generic_op's checks, so a call that raises can still change it.
)doc";
    doc += OUTPUT_LABEL_FIX;
    doc += R"doc(
        Example:
            Refer to tests/ttnn/unit_tests/operations/debug/test_generic_op.py for usage examples. For the Metal 2.0
            ProgramSpec form, see ttnn.experimental.generic_op and the TT-NN guide "Running your own kernels with
            generic_op and a ProgramSpec".
        )doc";

    // Overload for MeshProgramDescriptor (explicit mesh control)
    auto mesh_program_overload = ttnn::gil_held_overload_t(
        static_cast<Tensor (*)(
            const std::vector<Tensor>&,
            const tt::tt_metal::experimental::MeshProgramDescriptor&,
            const std::optional<std::variant<ttnn::experimental::ProgramPerformanceDescriptor, nb::dict>>&)>(
            &mesh_program_generic_op_from_python),
        nb::arg("io_tensors"),
        nb::arg("mesh_program_descriptor"),
        nb::arg("performance") = nb::none());

    // Overload for ProgramDescriptor (SPMD mode - broadcasts to all devices)
    auto program_overload = ttnn::overload_t(
        static_cast<Tensor (*)(
            const std::vector<Tensor>&,
            const tt::tt_metal::ProgramDescriptor&,
            const std::optional<ttnn::experimental::ProgramPerformanceDescriptor>&)>(&ttnn::generic_op),
        nb::arg("io_tensors"),
        nb::arg("program_descriptor"),
        nb::arg("performance") = nb::none());

    ttnn::bind_function<"generic_op">(mod, doc.c_str(), mesh_program_overload, program_overload);

    mod.def(
        "compute_program_descriptor_hash",
        &compute_program_descriptor_hash,
        nb::arg("program_descriptor"),
        R"pbdoc(
            Compute structural hash of a ProgramDescriptor.

            Hashes kernel sources, compile-time args, core ranges, CB structure,
            and semaphores. Excludes runtime arg values and buffer addresses,
            making it suitable as a cache key for structural equivalence. The
            one exception is a global CB's addresses, which are hashed because a
            cache hit does not re-point them.
        )pbdoc");
}

void bind_generic_operation_preparation(nb::module_& mod) {
    const char* doc =
        R"doc(
        Compiles and finalizes the program that a generic_op call with the same arguments would enqueue, without
        enqueueing it: ``ttnn.generic_op`` for a ProgramDescriptor, ``ttnn.experimental.generic_op`` for a
        ProgramSpec.

        Use it to find out whether a program compiles and fits the device's kernel-configuration buffer before
        committing resources to it. The prepared workload is inserted into the program cache, so the next
        generic_op call with the same tensors and program is a cache hit. A failed preparation leaves the program
        cache unchanged, with one exception: when a ProgramSpec is already cached, its run args are applied to the
        cached program first, so DFB size overrides stay in effect even if the preparation then fails.

        Like the generic_op call it prepares, it changes the output's tensor topology: the label of how the data of the
        output, the last entry of io_tensors, is placed across the mesh. A failed preparation can leave the label
        changed too. The note of ttnn.generic_op or ttnn.experimental.generic_op says how to give the old label back.

        Args:
            io_tensors (List[ttnn.Tensor]): The tensors the generic_op call would receive.
            program_descriptor (ttnn.ProgramDescriptor): The program to prepare in SPMD mode (same program on all
                devices).
            mesh_program_descriptor (ttnn.MeshProgramDescriptor): The per-device programs to prepare, for explicit
                per-device control. Pass exactly one of ``program_descriptor`` and ``mesh_program_descriptor``, or
                pass ``spec`` and ``run_args`` instead.
            spec (ttnn.experimental.ProgramSpec or ttnn.experimental.MeshProgramSpec): The Metal 2.0 program, as for
                ``ttnn.experimental.generic_op``.
            run_args (ttnn.experimental.ProgramRunArgs or ttnn.experimental.MeshProgramRunArgs): Its run args, with
                real tensors.

        Raises:
            RuntimeError: If a kernel does not compile, if the program configuration does not fit the
                kernel-configuration buffer, or if the tensors' MeshDevice has no local devices. With a ProgramSpec,
                also for each error ``ttnn.experimental.generic_op`` raises.

        Example:
            Refer to tests/ttnn/unit_tests/operations/debug/test_generic_op_preparation.py and
            test_generic_op_program_spec.py for usage examples
        )doc";

    auto mesh_program_overload = ttnn::overload_t(
        static_cast<void (*)(const std::vector<Tensor>&, const tt::tt_metal::experimental::MeshProgramDescriptor&)>(
            &ttnn::experimental::prepare_generic_op),
        nb::arg("io_tensors"),
        nb::arg("mesh_program_descriptor"));

    auto program_overload = ttnn::overload_t(
        static_cast<void (*)(const std::vector<Tensor>&, const tt::tt_metal::ProgramDescriptor&)>(
            &ttnn::experimental::prepare_generic_op),
        nb::arg("io_tensors"),
        nb::arg("program_descriptor"));

    // The Metal 2.0 forms join this binding: a second prepare_generic_op in the module would replace the first.
    auto program_spec_overload = ttnn::gil_held_overload_t(
        static_cast<void (*)(
            const std::vector<Tensor>&,
            const ttnn::experimental::ProgramSpec&,
            const ttnn::experimental::ProgramRunArgs&)>(&prepare_generic_op_from_python),
        nb::arg("io_tensors"),
        nb::arg("spec"),
        nb::arg("run_args"));

    auto mesh_program_spec_overload = ttnn::gil_held_overload_t(
        static_cast<void (*)(
            const std::vector<Tensor>&,
            const ttnn::experimental::MeshProgramSpec&,
            const ttnn::experimental::MeshProgramRunArgs&)>(&prepare_generic_op_from_python),
        nb::arg("io_tensors"),
        nb::arg("spec"),
        nb::arg("run_args"));

    ttnn::bind_function<"prepare_generic_op", "ttnn.experimental.">(
        mod, doc, mesh_program_overload, program_overload, program_spec_overload, mesh_program_spec_overload);
}

void bind_generic_operation_program_spec(nb::module_& mod) {
    const char* doc = R"doc(
        Runs a Metal 2.0 program, given as a ttnn.experimental.ProgramSpec (everything fixed about the program) and
        a ttnn.experimental.ProgramRunArgs (the values of this call), with named arguments and tensors bound by name.
        Experimental: the API may still change.

        The first call with a given program compiles its kernels; later calls with the same program write only the
        new argument values. Every call checks the run args against the spec: each kernel gets exactly its declared
        arguments, each array with its declared length, each tensor parameter gets a tensor from io_tensors that
        matches its spec, each GlobalSemaphore parameter gets a GlobalSemaphore on the MeshDevice the program runs on,
        and each DFB size override names a DFB of the spec, at most once and with no size of 0.
        Whether every core got its per-core values is checked on later calls only when
        ttnn.CONFIG.validate_program_args is on; with it off, a core that a later call leaves out keeps the values it
        was given before.

        Args:
            io_tensors (List[ttnn.Tensor]): The tensors the program uses, with the preallocated output last. Each
                tensor parameter binds its own entry, so a tensor bound to two parameters is listed twice. The list
                may hold only the output.
            spec (ttnn.experimental.ProgramSpec or ttnn.experimental.MeshProgramSpec): The program, run on the
                devices of the tensor in io_tensors that is on the fewest devices (every other tensor must be on them
                too), or a program for each mesh coordinate range.
            run_args (ttnn.experimental.ProgramRunArgs or ttnn.experimental.MeshProgramRunArgs): The values of this
                call, or of each range's program. A tensor argument that is another view of a tensor io_tensors lists,
                such as one device's view from ttnn.get_device_tensors, must hold every device its program runs on,
                since on each device a program reads that device's part of the tensor: bind a one-device view only in a
                program that runs on that device alone.

        Returns:
            ttnn.Tensor: The output tensor, the last entry of io_tensors. When the tensors are not all on the same
            devices, it holds only its parts on the devices of the tensor in io_tensors that is on the fewest
            devices.

        Note:
            The output's tensor topology is a label of how its data is placed across the mesh: its mesh placements
            and distribution shape. As for most ops, each generic_op or prepare_generic_op call merges this label
            from the labels of all the tensors in io_tensors, the output's own included, so a tensor sharded along a
            mesh axis usually makes the output sharded along it. Other tensors in io_tensors keep their labels. The
            label changes before the program is compiled and before some of the call's checks, such as those of the
            run args against the spec, so a call that raises can still change it.
)doc";
    const char* doc_after_note = R"doc(
        Raises:
            RuntimeError: If the run args do not match the spec, naming the kernel, argument, tensor parameter,
                GlobalSemaphore parameter or DFB at fault; if a tensor or a GlobalSemaphore is on another MeshDevice,
                or a tensor in io_tensors misses a device the program runs on; if the MeshProgramSpec has no
                programs, its ranges overlap or reach outside the mesh, or the run args' ranges differ from the
                spec's; if a tensor argument misses a device its program runs on, such as a per-device view; if
                io_tensors is empty or holds a tensor that is not allocated on a device, or one allocated per core; if
                Metal rejects the run args, such as a DFB size it cannot take; or, on a first call, if Metal rejects
                the spec, a kernel does not compile or the program does not fit the kernel-configuration buffer.

        Example:
            See the TT-NN guide "Running your own kernels with generic_op and a ProgramSpec", and
            tests/ttnn/unit_tests/operations/debug/test_generic_op_program_spec.py for more examples.
        )doc";
    const std::string full_doc = std::string(doc) + OUTPUT_LABEL_FIX + doc_after_note;

    auto program_spec_overload = ttnn::gil_held_overload_t(
        static_cast<Tensor (*)(const std::vector<Tensor>&, const ProgramSpec&, const ProgramRunArgs&)>(
            &generic_op_from_python),
        nb::arg("io_tensors"),
        nb::arg("spec"),
        nb::arg("run_args"));

    auto mesh_program_spec_overload = ttnn::gil_held_overload_t(
        static_cast<Tensor (*)(const std::vector<Tensor>&, const MeshProgramSpec&, const MeshProgramRunArgs&)>(
            &generic_op_from_python),
        nb::arg("io_tensors"),
        nb::arg("spec"),
        nb::arg("run_args"));

    ttnn::bind_function<"generic_op", "ttnn.experimental.">(
        mod, full_doc.c_str(), program_spec_overload, mesh_program_spec_overload);

    mod.def(
        "compute_program_spec_hash",
        &ttnn::experimental::compute_program_spec_hash,
        nb::arg("spec"),
        R"doc(
        The hash of a ttnn.experimental.ProgramSpec that ttnn.experimental.generic_op keys its program cache on,
        combined with each program's mesh range. Runtime argument values, ProgramSpec.name and WorkUnitSpec.name are
        not part of it, and tensor parameter specs are hashed under their relaxations.
        )doc");
}

void bind_generic_operation_compilation(nb::module_& mod) {
    using tt::tt_metal::ProgramDescriptor;
    using tt::tt_metal::experimental::KernelConfigBuffer;
    using tt::tt_metal::experimental::MeshProgramDescriptor;
    using ttnn::device_operation::CompiledProgram;

    const char* compile_doc =
        R"doc(
        Compiles and lays out the program that ``ttnn.generic_op`` would enqueue, without enqueueing it or touching
        the program cache.

        Repeated compiles of the same program cache key on the same device reuse the cached program rather than
        building it again. Compiled programs that share a program must not run at the same time.

        Run the result with ``ttnn.experimental.run_compiled_program``, as many times as needed, with tensors and
        descriptors that have the same program cache key: runs may change runtime-argument values, io tensor shapes
        and the tensor buffers backing CBs, but not io tensor layouts or global circular buffers.

        In slow dispatch the program's kernel-configuration blocks are not checked against the KERNEL_CONFIG window
        here: a program whose kernel binaries make it too large for the window runs them from a kernel config buffer
        (``ttnn.experimental.create_kernel_config_buffer``), and running it without one fails.

        Args:
            io_tensors (List[ttnn.Tensor]): The input and output tensors ``ttnn.generic_op`` would receive.
            program_descriptor (ttnn.ProgramDescriptor): The program, in SPMD mode (same program on all devices).
            mesh_program_descriptor (ttnn.MeshProgramDescriptor): The per-device programs. Pass exactly one of
                ``program_descriptor`` and ``mesh_program_descriptor``.

        Returns:
            ttnn.experimental.CompiledProgram: The compiled program, tied to the tensors' MeshDevice.
        )doc";
    ttnn::bind_function<"compile_generic_op", "ttnn.experimental.">(
        mod,
        compile_doc,
        ttnn::overload_t(
            static_cast<CompiledProgram (*)(const std::vector<Tensor>&, const MeshProgramDescriptor&)>(
                &ttnn::experimental::compile_generic_op),
            nb::arg("io_tensors"),
            nb::arg("mesh_program_descriptor")),
        ttnn::overload_t(
            static_cast<CompiledProgram (*)(const std::vector<Tensor>&, const ProgramDescriptor&)>(
                &ttnn::experimental::compile_generic_op),
            nb::arg("io_tensors"),
            nb::arg("program_descriptor")));

    const char* run_doc =
        R"doc(
        ``ttnn.generic_op``, launching a program from ``ttnn.experimental.compile_generic_op`` instead of one from the
        program cache.

        The descriptor's runtime arguments, and the buffers its CBs name, are applied to the compiled program as a
        program cache hit applies them. The program is then enqueued with ``ttnn.generic_op``'s bookkeeping
        (profiler, inspector, graph capture). It cannot run while a trace is being captured, since the trace would
        not keep the compiled program's kernel binaries alive.

        Args:
            compiled_program (ttnn.experimental.CompiledProgram): The program, from ``compile_generic_op``.
            io_tensors (List[ttnn.Tensor]): The input and output tensors, output last.
            program_descriptor (ttnn.ProgramDescriptor): The program in SPMD mode, with this run's runtime
                arguments.
            mesh_program_descriptor (ttnn.MeshProgramDescriptor): The per-device programs, with this run's runtime
                arguments. Pass exactly one of ``program_descriptor`` and ``mesh_program_descriptor``; it must have
                the program cache key of the descriptor the program was compiled from.
            kernel_config_buffer (ttnn.experimental.KernelConfigBuffer, optional): Run the Tensix kernel binaries
                from this buffer instead of the KERNEL_CONFIG window. Slow dispatch only.

        Returns:
            ttnn.Tensor: Handle to the output tensor.

        Raises:
            RuntimeError: If the descriptor or tensors have a different program cache key than the compiled ones,
                if the kernel configuration does not fit the KERNEL_CONFIG window or the kernel binaries do not fit
                the kernel config buffer, if a kernel config buffer is given while a CommandListBuilder records on
                this thread, or if a trace is being captured on the command queue.
        )doc";
    ttnn::bind_function<"run_compiled_program", "ttnn.experimental.">(
        mod,
        run_doc,
        ttnn::overload_t(
            static_cast<Tensor (*)(
                CompiledProgram&, const std::vector<Tensor>&, const MeshProgramDescriptor&, const KernelConfigBuffer*)>(
                &ttnn::experimental::run_compiled_program),
            nb::arg("compiled_program"),
            nb::arg("io_tensors"),
            nb::arg("mesh_program_descriptor"),
            nb::arg("kernel_config_buffer") = nb::none()),
        ttnn::overload_t(
            static_cast<Tensor (*)(
                CompiledProgram&, const std::vector<Tensor>&, const ProgramDescriptor&, const KernelConfigBuffer*)>(
                &ttnn::experimental::run_compiled_program),
            nb::arg("compiled_program"),
            nb::arg("io_tensors"),
            nb::arg("program_descriptor"),
            nb::arg("kernel_config_buffer") = nb::none()));
}

}  // namespace ttnn::operations::generic
