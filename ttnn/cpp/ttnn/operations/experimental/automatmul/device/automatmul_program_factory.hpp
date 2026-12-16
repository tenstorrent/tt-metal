// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "automatmul_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "bands/bands_program.hpp"

namespace ttnn::experimental::prim::automatmul {

// Builds the Program from the planned descriptor (cache miss) and patches only the io address slots (cache hit).
struct AutomatmulSpecProgramFactory {
    struct shared_variables_t {};
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const AutomatmulParams& operation_attributes, const AutomatmulInputs& tensor_args, Tensor& output);

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const AutomatmulParams& operation_attributes,
        const AutomatmulInputs& tensor_args,
        Tensor& output);
};

// Per-die planned programs (MeshLaunchSpec): one Program per mesh coordinate range, io slots patched per range.
struct AutomatmulMeshSpecFactory {
    struct shared_variables_t {
        uint32_t index = 0;  // which entry of MeshLaunchSpec::programs built this range's program
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const AutomatmulParams& operation_attributes,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const AutomatmulInputs& tensor_args,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const AutomatmulParams& operation_attributes,
        const AutomatmulInputs& tensor_args,
        Tensor& output);
};

// Programs built in C++ from a config (shared create / override; one factory type per mode).
struct NativeShared {
    std::vector<CommonSlot> common_slots;  // arg-table kernels: [row, io0, io1, io2]
    std::vector<CoreSlot> core_slots;      // kernels on per-core args
    bool w_cb = false;  // NWT-3: an in1 CB globally allocated on the weight's shards (its address follows the weight)
};
using NativeCachedProgram = ttnn::device_operation::CachedProgram<NativeShared>;
// the program as the factory builds it (before the arg-table conversion) and its io-address args
struct NativeDescriptor {
    tt::tt_metal::ProgramDescriptor program;
    std::vector<bands::IoSlot> io_slots;
};
NativeDescriptor native_descriptor(const NativeLaunch& launch, const AutomatmulInputs& tensor_args, const Tensor& output);
NativeCachedProgram native_create(const AutomatmulParams& attrs, const AutomatmulInputs& tensor_args, Tensor& output);
void native_override(NativeCachedProgram& cached, const AutomatmulInputs& tensor_args, Tensor& output);

// The BANDS program (port of _bands.program5).
struct AutomatmulBandsProgramFactory {
    using shared_variables_t = NativeShared;
    using cached_program_t = NativeCachedProgram;
    static cached_program_t create(const AutomatmulParams& a, const AutomatmulInputs& t, Tensor& o) {
        return native_create(a, t, o);
    }
    static void override_runtime_arguments(
        cached_program_t& c, const AutomatmulParams&, const AutomatmulInputs& t, Tensor& o) {
        native_override(c, t, o);
    }
};

// One 2D multicast program (port of _mm2d.program_2d).
struct Automatmul2DProgramFactory {
    using shared_variables_t = NativeShared;
    using cached_program_t = NativeCachedProgram;
    static cached_program_t create(const AutomatmulParams& a, const AutomatmulInputs& t, Tensor& o) {
        return native_create(a, t, o);
    }
    static void override_runtime_arguments(
        cached_program_t& c, const AutomatmulParams&, const AutomatmulInputs& t, Tensor& o) {
        native_override(c, t, o);
    }
};

// The L1S GATHER program (port of _l1s.program_gather).
struct AutomatmulGatherProgramFactory {
    using shared_variables_t = NativeShared;
    using cached_program_t = NativeCachedProgram;
    static cached_program_t create(const AutomatmulParams& a, const AutomatmulInputs& t, Tensor& o) {
        return native_create(a, t, o);
    }
    static void override_runtime_arguments(
        cached_program_t& c, const AutomatmulParams&, const AutomatmulInputs& t, Tensor& o) {
        native_override(c, t, o);
    }
};

// The 1D program (port of _mode1d.program_1d).
struct Automatmul1DProgramFactory {
    using shared_variables_t = NativeShared;
    using cached_program_t = NativeCachedProgram;
    static cached_program_t create(const AutomatmulParams& a, const AutomatmulInputs& t, Tensor& o) {
        return native_create(a, t, o);
    }
    static void override_runtime_arguments(
        cached_program_t& c, const AutomatmulParams&, const AutomatmulInputs& t, Tensor& o) {
        native_override(c, t, o);
    }
};

// The fused decode MLP (port of _mlp._run_fused): io [x, W_gu, W_down, hidden, y].
struct AutomatmulMlpProgramFactory {
    using shared_variables_t = NativeShared;
    using cached_program_t = NativeCachedProgram;
    static cached_program_t create(const AutomatmulParams& a, const AutomatmulInputs& t, Tensor& o) {
        return native_create(a, t, o);
    }
    static void override_runtime_arguments(
        cached_program_t& c, const AutomatmulParams&, const AutomatmulInputs& t, Tensor& o) {
        native_override(c, t, o);
    }
};

// The ROWS program (port of _rowsmode.program).
struct AutomatmulRowsProgramFactory {
    using shared_variables_t = NativeShared;
    using cached_program_t = NativeCachedProgram;
    static cached_program_t create(const AutomatmulParams& a, const AutomatmulInputs& t, Tensor& o) {
        return native_create(a, t, o);
    }
    static void override_runtime_arguments(
        cached_program_t& c, const AutomatmulParams&, const AutomatmulInputs& t, Tensor& o) {
        native_override(c, t, o);
    }
};

}  // namespace ttnn::experimental::prim::automatmul
