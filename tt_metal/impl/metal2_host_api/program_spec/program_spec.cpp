// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <unordered_map>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/fmt.hpp>
#include <internal/dry_run.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "distributed/mesh_workload_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/metal2_host_api/program_spec/collection/collect_metadata.hpp"
#include "impl/metal2_host_api/program_spec/construction/construct_program.hpp"
#include "impl/metal2_host_api/program_spec/program_spec_internal.hpp"
#include "impl/metal2_host_api/program_spec/validation/validate_spec.hpp"
#include "impl/program/program_impl.hpp"

namespace tt::tt_metal {

// Builds the Program of `spec` that runs on `devices` of `mesh_device`.
Program BuildProgramFromSpec(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, const ProgramSpec& spec) {
    log_debug(tt::LogMetal, "Creating Program from ProgramSpec ({})", spec.name);
    MetalContext& metal_ctx = mesh_device.impl().metal_context();

    // Step 1a: Collect derived data (builds lookup tables, checks name uniqueness and references)
    CollectedSpecData collected = CollectSpecData(spec);

    // Step 1b: Validate semantic rules
    ValidateProgramSpec(spec, collected, metal_ctx, *mesh_device.allocator());

    // Step 2: Build the program
    return BuildProgram(mesh_device, devices, spec, collected, metal_ctx);
}

// ============================================================================
// Public Entry Points
// ============================================================================

Program::Program(distributed::MeshDevice& mesh_device, const ProgramSpec& spec, bool defer_compile) :
    Program(BuildProgramFromSpec(mesh_device, distributed::MeshCoordinateRange(mesh_device.shape()), spec)) {
    // defer_compile: hand back a built-but-uncompiled Program. The caller takes
    // responsibility for compiling it before any dispatch.
    if (!defer_compile) {
        impl().compile_and_allocate(&mesh_device, false);
    }
}

distributed::MeshWorkload::MeshWorkload(
    distributed::MeshDevice& mesh_device,
    const std::unordered_map<distributed::MeshCoordinateRange, ProgramSpec>& program_specs,
    bool defer_compile) :
    MeshWorkload() {
    const distributed::MeshCoordinateRange mesh_extent(mesh_device.shape());
    TT_FATAL(!program_specs.empty(), "At least one ProgramSpec is required to create a MeshWorkload.");
    for (const auto& [device_range, program_spec] : program_specs) {
        TT_FATAL(
            mesh_extent.contains(device_range),
            "Device range {} is outside MeshDevice shape {}",
            device_range,
            mesh_device.shape());
        impl().add_program(device_range, BuildProgramFromSpec(mesh_device, device_range, program_spec));
    }
    // defer_compile: skip compile + CB/DFB allocation + finalize, handing back an
    // uncompiled, unfinalized MeshWorkload. Not dispatch-ready; see the header.
    if (!defer_compile) {
        impl().compile(&mesh_device);
    }
}

distributed::MeshWorkload::MeshWorkload(
    distributed::MeshDevice& mesh_device, const ProgramSpec& program_spec, bool defer_compile) :
    MeshWorkload() {
    const distributed::MeshCoordinateRange devices(mesh_device.shape());
    impl().add_program(devices, BuildProgramFromSpec(mesh_device, devices, program_spec));
    if (!defer_compile) {
        impl().compile(&mesh_device);
    }
}

// Internal entry point (tt_metal/api/internal/dry_run.hpp).
void internal::dry_run::queue_kernel_builds(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, const ProgramSpec& spec) {
    // The constructors' lowering, on a Program that stays in here and is never compiled.
    Program program = BuildProgramFromSpec(mesh_device, devices, spec);
    program.impl().queue_builds(&mesh_device);
}

}  // namespace tt::tt_metal
