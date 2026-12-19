// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/mesh_program_descriptor.hpp>
#include <tt-metalium/experimental/program_performance_descriptor.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/distributed/types.hpp"
#include "ttnn/compiled_program.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

namespace experimental {

using tt::tt_metal::experimental::ProgramPerformanceDescriptor;

// The work the programs of a MeshProgramDescriptor declare for the op profiler: one declaration for every device's
// program, or one per mesh coordinate range, each equal to the range of one of its programs (a program whose range is
// not listed declares nothing). Each declaration is the work of one program on one device.
using MeshProgramPerformance = std::variant<
    ProgramPerformanceDescriptor,
    std::vector<std::pair<ttnn::MeshCoordinateRange, ProgramPerformanceDescriptor>>>;

}  // namespace experimental

// GenericOp exposes everything needed to construct and write an operation on device for the user.
// This includes: cb attributes, data movement attributes, compute attributes, rt args, compile time args.
// Unlike other operations, must create and pass in output tensor with the input tensors.
// See tests/ttnn/unit_tests/gtests/test_generic_op.cpp for some examples.
// The main use case right now is an interface for PyKernel to pass dynamic kernel paths.

// Primary entry point for mesh programs
Tensor generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor);

// Convenience entry point for single ProgramDescriptor (SPMD mode)
Tensor generic_op(const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor);

// As above, with the work the programs declare, which the op profiler reports (experimental). Execution ignores it.
Tensor generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor,
    const std::optional<experimental::MeshProgramPerformance>& performance);
Tensor generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::ProgramDescriptor& program_descriptor,
    const std::optional<experimental::ProgramPerformanceDescriptor>& performance);

namespace experimental {

// Compiles and finalizes the program that generic_op would enqueue, without enqueueing it. Throws if the program does
// not compile or does not fit the kernel-configuration buffer. The prepared workload is inserted into the program
// cache, so the next generic_op with the same tensors and descriptor is a cache hit.
void prepare_generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor);
void prepare_generic_op(
    const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor);

// generic_op on a Metal 2.0 ProgramSpec, which describes everything fixed about a program, and ProgramRunArgs, which
// hold the values of one call. Arguments are named and tensors are bound by name. Experimental while its API may still
// change. docs/source/ttnn/ttnn/generic_op_program_spec.rst is a guide, and
// tests/ttnn/unit_tests/operations/debug/test_generic_op_program_spec.py has examples.

using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;

// For both forms: a tensor argument binds the whole MeshTensor of the tensor it is given, and on each device a program
// runs on, it reads that device's part. The per-device views of a tensor share its MeshTensor, so a view's MeshTensor
// bound in a program on another device reads that device's part, not the view's. generic_op sees only MeshTensors
// here and cannot catch this, so bind a view's MeshTensor only in a program on the view's devices.

// Fixed: a ProgramSpec per mesh coordinate range. The ranges must stay inside the mesh and must not overlap, and every
// device in a range must hold every tensor.
struct MeshProgramSpec {
    std::vector<std::pair<ttnn::MeshCoordinateRange, ProgramSpec>> programs;
};

// Per call: the run args for each range of the MeshProgramSpec, for exactly its ranges.
struct MeshProgramRunArgs {
    std::vector<std::pair<ttnn::MeshCoordinateRange, ProgramRunArgs>> programs;
};

// Runs the same program on the devices of the tensor in io_tensors that is on the fewest devices; every other tensor
// must be on those devices too. It keys and runs as the MeshProgramSpec form would with those devices' ranges, so the
// two forms share cache entries. The output is the last tensor in io_tensors, which the caller preallocates, and each
// tensor parameter binds its own io_tensors entry. The program cache keys on a hash of the spec. PrefetcherPipes in
// the run args must outlive every program that uses them, and a program stays bound to its first pipe (or one
// re-carved in its place), so a call with another pipe needs another pipe parameter name. Every call must give a
// GlobalSemaphore for each GlobalSemaphore parameter, on the MeshDevice the program runs on, and generic_op checks
// that on every call. Keep each one alive until the last program that uses it has run; a later call may give another
// one without a new program, and a GlobalSemaphore keeps its value from one call to the next. generic_op does not
// check SRAMArenas yet: give every arena the spec declares on every call, and keep it allocated while a program that
// uses it can run, since a call that leaves one out runs with the arena the cached program got last.
Tensor generic_op(const std::vector<Tensor>& io_tensors, const ProgramSpec& spec, const ProgramRunArgs& run_args);

// Runs each range's program on the devices in that range.
Tensor generic_op(
    const std::vector<Tensor>& io_tensors,
    const MeshProgramSpec& mesh_program_spec,
    const MeshProgramRunArgs& mesh_run_args);

// Compiles the program that generic_op with the same arguments would run and puts it in the program cache, without
// running it. The arguments are checked as for generic_op. If the program is already cached, the run args are applied
// to it first, so they stay in effect, DFB size overrides included, even if the preparation then fails.
void prepare_generic_op(const std::vector<Tensor>& io_tensors, const ProgramSpec& spec, const ProgramRunArgs& run_args);

void prepare_generic_op(
    const std::vector<Tensor>& io_tensors,
    const MeshProgramSpec& mesh_program_spec,
    const MeshProgramRunArgs& mesh_run_args);

// The hash generic_op keys its program cache on, combined with each program's mesh range. Runtime argument values,
// ProgramSpec::name and WorkUnitSpec::name are not part of it.
uint64_t compute_program_spec_hash(const ProgramSpec& spec);

// Compiles and lays out the program that generic_op would enqueue, into a CompiledProgram, without enqueueing it or
// touching the program cache (ttnn::device_operation::compile). Repeated compiles of the same program cache key on the
// same device reuse the cached program instead of building it again. In slow dispatch its kernel binaries may outgrow
// the KERNEL_CONFIG window, to run from a kernel config buffer (ttnn::device_operation::create_kernel_config_buffer).
ttnn::device_operation::CompiledProgram compile_generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor);
ttnn::device_operation::CompiledProgram compile_generic_op(
    const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor);

// generic_op, launching `compiled` (from compile_generic_op) instead of a program from the program cache: the
// descriptor's runtime arguments, and the buffers of its CBs, are applied to it as a cache hit applies them
// (ttnn::device_operation::run). The descriptor must have the program cache key of the one `compiled` was compiled
// from. `kernel_config_buffer`, when given, holds the Tensix kernel binaries instead of the KERNEL_CONFIG window.
Tensor run_compiled_program(
    ttnn::device_operation::CompiledProgram& compiled,
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor,
    const tt::tt_metal::experimental::KernelConfigBuffer* kernel_config_buffer = nullptr);
Tensor run_compiled_program(
    ttnn::device_operation::CompiledProgram& compiled,
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::ProgramDescriptor& program_descriptor,
    const tt::tt_metal::experimental::KernelConfigBuffer* kernel_config_buffer = nullptr);

}  // namespace experimental

}  // namespace ttnn
