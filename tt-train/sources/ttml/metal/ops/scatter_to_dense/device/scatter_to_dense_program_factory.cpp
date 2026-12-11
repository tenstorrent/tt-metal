// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "scatter_to_dense_program_factory.hpp"

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "metal/common/program_utils.hpp"
#include "ttnn/operations/cb_utils.hpp"

namespace {

constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/scatter_to_dense/device/kernels/dataflow/scatter_to_dense_writer.cpp";

// Writer runtime arg indices
constexpr uint32_t kOutputBufferIdx = 0U;
constexpr uint32_t kIdsBufferIdx = 1U;
constexpr uint32_t kValuesBufferIdx = 2U;

constexpr auto kIdsCbIndex = tt::CBIndex::c_0;      // one 32-row block of ids (uint32)
constexpr auto kValuesCbIndex = tt::CBIndex::c_1;   // that block's values tile (bfloat16)
constexpr auto kChunkCbIndex = tt::CBIndex::c_2;    // the output chunk being written (bfloat16 tiles)
constexpr auto kPatchedCbIndex = tt::CBIndex::c_3;  // positions patched in the chunk (uint32)

constexpr uint32_t kChunkTiles = 32U;

}  // namespace

namespace ttml::metal::ops::scatter_to_dense::device {

namespace {

struct CreatedProgram {
    tt::tt_metal::Program program;
    ScatterToDenseProgramFactory::shared_variables_t shared_variables;
};

CreatedProgram create_program_for_device(
    uint32_t first_v,
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    const ttnn::Tensor& output) {
    const auto& ids = tensor_args.ids;
    auto* device = ids.device();
    tt::tt_metal::Program program = tt::tt_metal::CreateProgram(*device);

    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const auto& out_shape = output.padded_shape();
    const uint32_t Wt = out_shape[-1] / tt::constants::TILE_WIDTH;
    const uint32_t num_blocks = out_shape[0] * out_shape[1] * (out_shape[-2] / tt::constants::TILE_HEIGHT);
    const uint32_t n_chunks = (Wt + kChunkTiles - 1U) / kChunkTiles;
    const uint32_t chunk_tiles = std::min(kChunkTiles, Wt);
    const uint32_t ids_page_bytes = ids.logical_shape()[-1] * sizeof(uint32_t);
    const uint32_t block_bytes = tt::constants::TILE_HEIGHT * args.k * sizeof(uint32_t);

    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = grid.y;
    auto [num_cores, all_cores, core_group_1, core_group_2, units_1, units_2] =
        tt::tt_metal::split_work_to_cores(grid, num_blocks * n_chunks);

    tt::tt_metal::create_cb(kIdsCbIndex, program, all_cores, block_bytes, 1U, tt::DataFormat::UInt32);
    tt::tt_metal::create_cb(kValuesCbIndex, program, all_cores, tile_bytes, 1U, tt::DataFormat::Float16_b);
    tt::tt_metal::create_cb(kChunkCbIndex, program, all_cores, tile_bytes, chunk_tiles, tt::DataFormat::Float16_b);
    tt::tt_metal::create_cb(kPatchedCbIndex, program, all_cores, block_bytes, 1U, tt::DataFormat::UInt32);

    std::vector<uint32_t> ct_args{Wt, chunk_tiles, n_chunks, args.k, ids_page_bytes};
    tt::tt_metal::TensorAccessorArgs(output.buffer()).append_to(ct_args);
    tt::tt_metal::TensorAccessorArgs(ids.buffer()).append_to(ct_args);
    std::map<std::string, std::string> defines;
    if (tensor_args.values.has_value()) {
        tt::tt_metal::TensorAccessorArgs(tensor_args.values->buffer()).append_to(ct_args);
        defines["HAS_VALUES"] = "1";
    }
    auto writer = ttml::metal::create_kernel(
        program, kWriterKernelPath, all_cores, tt::tt_metal::WriterDataMovementConfig(ct_args, defines));

    const uint32_t values_addr = tensor_args.values.has_value() ? tensor_args.values->buffer()->address() : 0U;
    const uint32_t last_v = first_v + args.local_V;
    for_each_core_with_work(
        num_cores, num_cores_y, core_group_1, core_group_2, units_1, units_2, [&](const CoreWork& work) {
            SetRuntimeArgs(
                program,
                writer,
                work.core,
                {output.buffer()->address(),
                 ids.buffer()->address(),
                 values_addr,
                 work.start,
                 work.num_units,
                 first_v,
                 last_v});
        });
    return CreatedProgram{std::move(program), {writer, num_cores, num_cores_y}};
}

}  // namespace

ScatterToDenseProgramFactory::cached_mesh_workload_t ScatterToDenseProgramFactory::create_mesh_workload(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    auto* mesh_device = tensor_args.ids.device();
    TT_FATAL(mesh_device != nullptr, "scatter_to_dense: ids must be on a (mesh) device");
    const auto mesh_shape = mesh_device->shape();

    tt::tt_metal::distributed::MeshWorkload mesh_workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_vars;

    // One program per TP rank: the devices sharing a rank form the hyperplane that fixes the TP coordinate.
    const uint32_t tp_size = args.cluster_axis.has_value() ? mesh_shape[*args.cluster_axis] : 1U;
    for (uint32_t rank = 0; rank < tp_size; ++rank) {
        auto slab_start = ttnn::MeshCoordinate::zero_coordinate(mesh_shape.dims());
        auto slab_end = ttnn::MeshCoordinate::zero_coordinate(mesh_shape.dims());
        for (size_t d = 0; d < mesh_shape.dims(); ++d) {
            slab_end[static_cast<int32_t>(d)] = mesh_shape[d] - 1U;
        }
        if (args.cluster_axis.has_value()) {
            slab_start[static_cast<int32_t>(*args.cluster_axis)] = rank;
            slab_end[static_cast<int32_t>(*args.cluster_axis)] = rank;
        }
        ttnn::MeshCoordinateRange slab{slab_start, slab_end};
        for (const auto& range : tensor_coords.ranges()) {
            auto inter = slab.intersection(range);
            if (!inter.has_value()) {
                continue;
            }
            auto created = create_program_for_device(args.first_v + rank * args.local_V, args, tensor_args, output);
            mesh_workload.add_program(*inter, std::move(created.program));
            shared_vars[*inter] = created.shared_variables;
        }
    }
    return cached_mesh_workload_t{std::move(mesh_workload), std::move(shared_vars)};
}

void ScatterToDenseProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const operation_attributes_t& /*args*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    const uint32_t values_addr = tensor_args.values.has_value() ? tensor_args.values->buffer()->address() : 0U;
    for (auto& [coord_range, program] : cached_workload.workload.get_programs()) {
        auto& sv = cached_workload.shared_variables.at(coord_range);
        auto& writer_args = GetRuntimeArgs(program, sv.writer_kernel_id);
        for_each_core(sv.num_cores, sv.num_cores_y, [&](const tt::tt_metal::CoreCoord& core) {
            auto& a = writer_args[core.x][core.y];
            a[kOutputBufferIdx] = output.buffer()->address();
            a[kIdsBufferIdx] = tensor_args.ids.buffer()->address();
            a[kValuesBufferIdx] = values_addr;
        });
    }
}

}  // namespace ttml::metal::ops::scatter_to_dense::device
