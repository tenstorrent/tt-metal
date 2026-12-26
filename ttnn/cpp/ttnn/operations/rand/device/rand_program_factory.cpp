// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/tensor/types.hpp"
#include "rand_device_operation.hpp"

namespace ttnn::operations::rand {

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr const char* WRITER_KERNEL_PATH = "ttnn/cpp/ttnn/operations/uniform/device/kernels/writer_uniform.cpp";
constexpr const char* COMPUTE_KERNEL_PATH = "ttnn/cpp/ttnn/operations/uniform/device/kernels/compute_uniform.cpp";

const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const DFBSpecName OUTPUT_DFB{"out"};
const TensorParamName OUTPUT{"output"};

// Work split + per-device tile offset, shared by create_mesh_workload_artifacts (cache miss) and
// override_runtime_arguments (cache hit) so both derive the identical core list and tile offset.
struct RandWorkSplit {
    std::uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    std::uint32_t units_per_core_group_1 = 0;
    std::uint32_t units_per_core_group_2 = 0;
    std::vector<CoreCoord> cores;
    // Index of this device's first tile in the stream: each shard of a sharded output draws its own tiles. A shard's
    // values equal the matching part of a single-device rand of the whole tensor only when its tiles are a contiguous
    // run of that tensor's tiles: a leading dim sharded into whole tiles (e.g. dim -2 in multiples of 32 rows with
    // the dims above it 1). Width sharding or a shard height that pads to a tile gives other, still distinct, tiles.
    std::uint32_t device_tile_offset = 0;
};

RandWorkSplit compute_rand_work_split(
    const RandDeviceOperation::operation_attributes_t& attrs,
    RandDeviceOperation::tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    auto grid = output.device()->compute_with_storage_grid_size();
    std::uint32_t units_to_divide = output.physical_volume() / output.tensor_spec().tile().get_tile_hw();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2] =
        split_work_to_cores(grid, units_to_divide);
    auto cores = grid_to_cores(num_cores, grid.x, grid.y);

    const ttnn::MeshCoordinate physical_mesh_coordinate =
        mesh_dispatch_coordinate.value_or(ttnn::MeshCoordinate::zero_coordinate(attrs.device->shape().dims()));
    ttnn::MeshCoordinate distribution_coordinate = physical_mesh_coordinate;
    const tt::tt_metal::distributed::MeshShape* distribution_shape = std::addressof(attrs.device->shape());
    if (attrs.tensor_topology.has_value()) {
        auto tensor_coord = attrs.tensor_topology->get_tensor_coord(physical_mesh_coordinate);
        TT_FATAL(
            tensor_coord.has_value(),
            "Rand: physical mesh coordinate {} is not present in the tensor topology",
            physical_mesh_coordinate);
        distribution_coordinate = std::move(*tensor_coord);
        distribution_shape = std::addressof(attrs.tensor_topology->distribution_shape());
    }

    std::uint32_t device_tile_offset = 0;
    const auto& shard_mask = attrs.mesh_dim_is_sharded;
    if (!shard_mask.empty()) {
        size_t shard_linear_idx = 0;
        size_t shard_stride = 1;
        for (int i = static_cast<int>(shard_mask.size()) - 1; i >= 0; --i) {
            if (shard_mask[i]) {
                shard_linear_idx += distribution_coordinate[i] * shard_stride;
                shard_stride *= (*distribution_shape)[i];
            }
        }
        device_tile_offset = static_cast<std::uint32_t>(shard_linear_idx) * units_to_divide;
    }
    return {
        num_cores,
        all_cores,
        core_group_1,
        core_group_2,
        units_per_core_group_1,
        units_per_core_group_2,
        std::move(cores),
        device_tile_offset};
}

// The device's first tile in the stream. Only a sharded tensor offsets it per device, so only then does the cache hit
// need the device's work split.
std::uint32_t rand_device_tile_offset(
    const RandDeviceOperation::operation_attributes_t& attrs,
    RandDeviceOperation::tensor_return_value_t& output,
    const ttnn::MeshCoordinate& coord) {
    if (std::ranges::find(attrs.mesh_dim_is_sharded, true) == attrs.mesh_dim_is_sharded.end()) {
        return 0;
    }
    return compute_rand_work_split(attrs, output, coord).device_tile_offset;
}

// Per-core work assignment: core-group selection and tile_offset accumulation.
struct RandCoreWork {
    CoreCoord core;
    std::uint32_t units_per_core;
    std::uint32_t tile_offset;
};
std::vector<RandCoreWork> rand_core_layout(const RandWorkSplit& ws) {
    std::vector<RandCoreWork> layout;
    layout.reserve(ws.cores.size());
    std::uint32_t tile_offset = 0;
    for (const auto& core : ws.cores) {
        std::uint32_t units_per_core;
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

// The first stream tile of every device of `range`, in range order: the run arg in which the devices of a mesh differ.
std::vector<std::uint32_t> rand_device_tile_offsets(
    const RandDeviceOperation::operation_attributes_t& attrs,
    RandDeviceOperation::tensor_return_value_t& output,
    const ttnn::MeshCoordinateRange& range) {
    std::vector<std::uint32_t> offsets;
    for (const auto& coord : range) {
        offsets.push_back(rand_device_tile_offset(attrs, output, coord));
    }
    return offsets;
}

// Per-device values for the devices whose tile offset differs from the first device's, which the base carries. A
// one-device range, or a replicated tensor, has none and skips the per-device path on cache hits.
std::vector<ttnn::device_operation::DeviceRunArgs> rand_per_device_tile_offset_run_args(
    const ttnn::MeshCoordinateRange& range, const std::vector<std::uint32_t>& offsets) {
    std::vector<ttnn::device_operation::DeviceRunArgs> per_device;
    size_t i = 0;
    for (const auto& coord : range) {
        if (offsets[i] != offsets.front()) {
            KernelRunArgs compute_run_args{.kernel = COMPUTE};
            compute_run_args.common_runtime_arg_values = {{"device_tile_offset", offsets[i]}};
            ProgramRunArgs values;
            values.kernel_run_args.push_back(std::move(compute_run_args));
            per_device.push_back({.device = coord, .values = std::move(values)});
        }
        ++i;
    }
    return per_device;
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts RandDeviceOperation::RandProgramFactory::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& output,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    // A restricted coordinate set runs programs only on its own devices.
    std::vector<ttnn::MeshCoordinateRange> ranges;
    if (operation_attributes.restricted_mesh_coords.has_value()) {
        for (const auto& coord : *operation_attributes.restricted_mesh_coords) {
            ranges.emplace_back(coord);
        }
    } else {
        ranges = tensor_coords.ranges();
    }

    DataType output_dtype = output.dtype();
    auto out_data_format = datatype_to_dataformat_converter(output_dtype);
    const std::uint32_t dtype_tile_size = tile_size(out_data_format);

    constexpr std::uint32_t output_num_tiles = 2;

    const std::uint32_t lower_bound_bits = std::bit_cast<std::uint32_t>(operation_attributes.lower_bound);
    const std::uint32_t upper_bound_bits = std::bit_cast<std::uint32_t>(operation_attributes.upper_bound);

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    for (const auto& range : ranges) {
        const auto ws = compute_rand_work_split(operation_attributes, output, range.start_coord());
        const auto& all_cores = ws.all_cores;

        ProgramSpec spec;
        spec.name = "rand";
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = dtype_tile_size,
            .num_entries = output_num_tiles,
            .data_format_metadata = out_data_format,
        });

        spec.kernels.push_back(KernelSpec{
            .unique_id = WRITER,
            .source = WRITER_KERNEL_PATH,
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUTPUT_DFB,
                .accessor_name = "out",
                .endpoint_type = DFBEndpointType::CONSUMER,
            }},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
            .runtime_arg_schema = {.runtime_arg_names = {"start_id", "num_tiles"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        });

        spec.kernels.push_back(KernelSpec{
            .unique_id = COMPUTE,
            .source = COMPUTE_KERNEL_PATH,
            // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUTPUT_DFB,
                .accessor_name = "out",
                .endpoint_type = DFBEndpointType::PRODUCER,
            }},
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"start_id", "num_tiles"},
                    .common_runtime_arg_names = {"seed", "lower_bound", "upper_bound", "device_tile_offset"},
                },
            .hw_config =
                ComputeHardwareConfig{
                    .fpu_math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                    .sfpu_precision_mode = Precision::Approximate,  // math_approx_mode = true
                    // Retain generated values in FP32 until packing so reduced destination
                    // precision cannot cross the validated inclusive bounds.
                    .enable_32_bit_dest = true,
                    .double_buffer_dest = true,  // dst_full_sync_en = false
                },
        });

        spec.work_units.push_back(WorkUnitSpec{
            .name = "rand",
            .kernels = {WRITER, COMPUTE},
            .target_nodes = all_cores,
        });

        KernelRunArgs writer_run_args{.kernel = WRITER};
        KernelRunArgs compute_run_args{.kernel = COMPUTE};

        // seed/range bounds are DYNAMIC (omitted from the cache key / attribute_names): set here for the
        // cache-miss build, and re-applied on every cache hit via override_runtime_arguments().
        const auto offsets = rand_device_tile_offsets(operation_attributes, output, range);
        compute_run_args.common_runtime_arg_values = {
            {"seed", operation_attributes.seed},
            {"lower_bound", lower_bound_bits},
            {"upper_bound", upper_bound_bits},
            {"device_tile_offset", offsets.front()}};

        for (const auto& [core, units_per_core, tile_offset] : rand_core_layout(ws)) {
            AddRuntimeArgsForNode(
                compute_run_args.runtime_arg_values, core, {{"start_id", tile_offset}, {"num_tiles", units_per_core}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values, core, {{"start_id", tile_offset}, {"num_tiles", units_per_core}});
        }

        ProgramRunArgs run_args;
        run_args.kernel_run_args = {std::move(writer_run_args), std::move(compute_run_args)};
        run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

        artifacts.programs.push_back({
            .range = range,
            .spec = std::move(spec),
            .run_params = std::move(run_args),
            .per_device_run_params = rand_per_device_tile_offset_run_args(range, offsets),
        });
    }
    return artifacts;
}

ttnn::device_operation::RangeRunArgs RandDeviceOperation::RandProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& output,
    const ttnn::MeshCoordinateRange& range) {
    // Re-derive every per-dispatch arg on each cache hit: compute's seed/bounds (common args) and the output
    // binding, which the override must re-supply, plus the per-device tile offsets, which every call must list. The
    // per-core args derive from the hashed output spec, so the cache-miss values are kept. The base carries the
    // range's first device's tile offset.
    const auto offsets = rand_device_tile_offsets(operation_attributes, output, range);

    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    compute_run_args.common_runtime_arg_values = {
        {"seed", operation_attributes.seed},
        {"lower_bound", std::bit_cast<std::uint32_t>(operation_attributes.lower_bound)},
        {"upper_bound", std::bit_cast<std::uint32_t>(operation_attributes.upper_bound)},
        {"device_tile_offset", offsets.front()}};
    ProgramRunArgs base;
    base.kernel_run_args.push_back(std::move(compute_run_args));
    base.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return {.base = std::move(base), .per_device = rand_per_device_tile_offset_run_args(range, offsets)};
}

}  // namespace ttnn::operations::rand
