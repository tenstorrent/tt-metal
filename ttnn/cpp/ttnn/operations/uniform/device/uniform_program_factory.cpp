// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <ctime>
#include <limits>
#include <random>
#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/tensor/types.hpp"
#include "uniform_device_operation.hpp"
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::uniform {

using namespace tt;
using namespace tt::tt_metal;

namespace {
std::mt19937 rng(std::time(nullptr));
std::uniform_int_distribution<int32_t> distribution(1, std::numeric_limits<int32_t>::max());

uint32_t get_random_seed() { return distribution(rng); }

// Work split used by create_descriptor (cache miss) and override_runtime_arguments (cache hit) so
// both derive the identical core list.
struct UniformWorkSplit {
    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t units_per_core_group_1 = 0;
    uint32_t units_per_core_group_2 = 0;
    std::vector<CoreCoord> cores;
};

UniformWorkSplit uniform_work_split(Tensor& output) {
    auto grid = output.device()->compute_with_storage_grid_size();
    uint32_t units_to_divide = output.physical_volume() / constants::TILE_HW;
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2] =
        split_work_to_cores(grid, units_to_divide);
    auto cores = grid_to_cores(num_cores, grid.x, grid.y);
    return {
        num_cores,
        all_cores,
        core_group_1,
        core_group_2,
        units_per_core_group_1,
        units_per_core_group_2,
        std::move(cores)};
}

// Per-core work assignment, single-sourced so create_descriptor and override_runtime_arguments can
// never drift on core-group selection or tile_offset accumulation.
struct UniformCoreWork {
    CoreCoord core;
    uint32_t units_per_core;
    uint32_t tile_offset;
};

std::vector<UniformCoreWork> uniform_core_layout(const UniformWorkSplit& ws) {
    std::vector<UniformCoreWork> layout;
    layout.reserve(ws.cores.size());
    uint32_t tile_offset = 0;
    for (const auto& core : ws.cores) {
        uint32_t units_per_core;
        if (ws.core_group_1.contains(core)) {
            units_per_core = ws.units_per_core_group_1;
        } else if (ws.core_group_2.contains(core)) {
            units_per_core = ws.units_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges");
        }
        layout.push_back({core, units_per_core, tile_offset});
        tile_offset += units_per_core;
    }
    return layout;
}

// Per-core seed; shared so the miss-build and the hit-patch derive it identically.
uint32_t uniform_seed_for_core(const UniformDeviceOperation::operation_attributes_t& attrs, int i) {
    return attrs.seed != 0 ? attrs.seed + i : get_random_seed();
}

// Inclusive, destination-representable bounds as the bit patterns the compute
// kernel expects; shared so the miss-build and the hit-patch cannot drift.
struct UniformRange {
    uint32_t lower_bound_bits;
    uint32_t upper_bound_bits;
};

UniformRange uniform_range(const UniformDeviceOperation::operation_attributes_t& attrs) {
    return {std::bit_cast<uint32_t>(attrs.lower_bound), std::bit_cast<uint32_t>(attrs.upper_bound)};
}
}  // namespace

static constexpr const char* WRITER_KERNEL_PATH = "ttnn/cpp/ttnn/operations/uniform/device/kernels/writer_uniform.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/uniform/device/kernels/compute_uniform.cpp";

ProgramDescriptor UniformDeviceOperation::UniformProgramFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& output) {
    MeshDevice* device = output.device();
    const auto ws = uniform_work_split(output);
    const auto& all_cores = ws.all_cores;
    const auto num_cores_total = ws.cores.size();

    DataType output_dtype = output.dtype();
    auto out_data_format = datatype_to_dataformat_converter(output_dtype);
    const uint32_t dtype_tile_size = tile_size(out_data_format);

    constexpr uint32_t output_num_tiles = 2;

    constexpr uint32_t output_cb_id = CBIndex::c_24;

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    ProgramDescriptor desc;

    // Keep the SFPU destination in FP32, then let the packer perform the
    // destination-format conversion while writing this CB. In particular,
    // FP32-to-BF16 rounding is handled in hardware instead of by a scalar
    // conversion loop in the writer kernel.
    desc.cbs.push_back(CBDescriptor{
        .total_size = output_num_tiles * dtype_tile_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = output_cb_id,
            .data_format = out_data_format,
            .page_size = dtype_tile_size,
        }}},
    });

    // Writer kernel
    KernelDescriptor::CompileTimeArgs writer_ct_args{output_cb_id};
    TensorAccessorArgs(output.mesh_tensor()).append_to(writer_ct_args);

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = WRITER_KERNEL_PATH;
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = all_cores;
    writer_desc.compile_time_args = std::move(writer_ct_args);
    writer_desc.config = WriterConfigDescriptor{};
    writer_desc.runtime_args.reserve(num_cores_total);

    // Compute kernel
    KernelDescriptor compute_desc;
    compute_desc.kernel_source = COMPUTE_KERNEL_PATH;
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = all_cores;
    // One rand call per tile reads faster for Float32 outputs and slower for large Bfloat16 ones.
    compute_desc.compile_time_args = {output_cb_id, static_cast<uint32_t>(output_dtype == DataType::FLOAT32)};
    compute_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        // Retain generated values in FP32 until packing so reduced destination
        // precision cannot cross the validated inclusive bounds.
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = dst_full_sync_en,
        .math_approx_mode = math_approx_mode,
    };
    compute_desc.runtime_args.reserve(num_cores_total);

    // Runtime args per core
    const auto [lower_bound_bits, upper_bound_bits] = uniform_range(operation_attributes);

    const auto layout = uniform_core_layout(ws);
    for (int i = 0; i < static_cast<int>(layout.size()); ++i) {
        const auto& [core, units_per_core, tile_offset] = layout[i];

        // Each core has its own seed to increase the number of generated random numbers
        const uint32_t seed = uniform_seed_for_core(operation_attributes, i);

        // Seed/range bounds are DYNAMIC (excluded from compute_program_hash): baked here for the
        // cache-miss build, re-applied on every cache hit by override_runtime_arguments().
        compute_desc.runtime_args.emplace_back(
            core,
            KernelDescriptor::CoreRuntimeArgs{seed, lower_bound_bits, upper_bound_bits, tile_offset, units_per_core});

        writer_desc.emplace_runtime_args(core, {output.mesh_tensor(), tile_offset, units_per_core});
    }

    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));

    return desc;
}

void UniformDeviceOperation::UniformProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Patch the cached program in place: no descriptor rebuild. Per-dispatch state is the compute
    // kernel's seed/bounds (hash-excluded) and the writer's output address — override supersedes
    // resolve_bindings, so the address is ours to re-apply. tile_offset/units_per_core come from the
    // same shared work-split helpers create_descriptor uses, so the slots cannot drift.
    // Kernel push order in create_descriptor: writer 0, compute 1. No globally-allocated CBs.
    constexpr uint32_t writer_kernel_idx = 0;
    constexpr uint32_t compute_kernel_idx = 1;

    const auto [lower_bound_bits, upper_bound_bits] = uniform_range(operation_attributes);
    const uint32_t out_addr = output.mesh_buffer().address();

    const auto ws = uniform_work_split(output);
    const auto layout = uniform_core_layout(ws);
    for (int i = 0; i < static_cast<int>(layout.size()); ++i) {
        const auto& [core, units_per_core, tile_offset] = layout[i];

        auto& compute_args = GetRuntimeArgs(program, compute_kernel_idx, core);
        compute_args[0] = uniform_seed_for_core(operation_attributes, i);
        compute_args[1] = lower_bound_bits;
        compute_args[2] = upper_bound_bits;
        compute_args[3] = tile_offset;
        compute_args[4] = units_per_core;

        auto& writer_args = GetRuntimeArgs(program, writer_kernel_idx, core);
        writer_args[0] = out_addr;
        writer_args[1] = tile_offset;
        writer_args[2] = units_per_core;
    }
}

}  // namespace ttnn::operations::uniform
