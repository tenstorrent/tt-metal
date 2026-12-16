// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal (non-public) remainder of the Metal 1.0 host API. The public API builds programs with Metal 2.0
// (workload/specification + workload/run_args). The runtime's own system programs (fast dispatch, fabric routers and
// muxes, profilers, tensor prefetcher, host RDMA, UDM, mem_bench) are still built with these calls.

#include <cstdint>
#include <initializer_list>
#include <string>
#include <variant>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt_stl/span.hpp>
#include "impl/kernels/kernel_types.hpp"
#include "impl/kernels/runtime_args_data.hpp"
#include "impl/buffers/circular_buffer_config.hpp"

namespace tt::tt_metal {

class Program;

namespace distributed {
class MeshDevice;
}  // namespace distributed

// Creates an empty Program bound to the MetalEnv that owns `mesh_device`. All later operations on the Program
// (CreateKernel, CreateCircularBuffer, ...) resolve their hardware description, runtime options, and build environment
// from that env. The Program can only be compiled and enqueued on devices from the same MetalEnv.
Program CreateProgram(distributed::MeshDevice& mesh_device);

// Creates a data movement or compute kernel from the source file `file_name` on the cores of `core_spec` and adds it
// to `program`. `file_name` is absolute/relative to CWD, falling back to TT_METAL_HOME/TT_METAL_KERNEL_PATH.
// Ethernet and DRAM kernels: see the EthernetConfig / DramConfig overloads in impl/kernels/kernel.hpp.
KernelHandle CreateKernel(
    Program& program,
    const std::string& file_name,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const std::variant<DataMovementConfig, ComputeConfig>& config);

// Creates a program-local (or, when `config` names a globally allocated address, dynamic) circular buffer in L1 of the
// cores of `core_spec` and adds it to `program`.
CBHandle CreateCircularBuffer(
    Program& program,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const CircularBufferConfig& config);

// Creates a semaphore with `initial_value` on the worker cores of `core_spec` and returns its id.
// For other core types: see the CoreType overload in impl/buffers/semaphore.hpp.
uint32_t CreateSemaphore(
    Program& program, const std::variant<CoreRange, CoreRangeSet>& core_spec, uint32_t initial_value);

// Sets the unique runtime args of `kernel` on each core of `core_spec`. Not for Metal 2.0 (ProgramSpec) programs.
void SetRuntimeArgs(
    const Program& program,
    KernelHandle kernel,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    ttsl::Span<const uint32_t> runtime_args);

void SetRuntimeArgs(
    const Program& program,
    KernelHandle kernel,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    std::initializer_list<uint32_t> runtime_args);

}  // namespace tt::tt_metal
