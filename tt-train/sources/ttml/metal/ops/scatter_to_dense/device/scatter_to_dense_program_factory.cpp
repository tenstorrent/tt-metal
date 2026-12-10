// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "scatter_to_dense_program_factory.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <vector>

#include "metal/common/program_utils.hpp"

namespace {

constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/scatter_to_dense/device/kernels/dataflow/scatter_to_dense_writer.cpp";

constexpr auto kIdsCbIndex = tt::CBIndex::c_0;      // one 32-row block of ids (uint32)
constexpr auto kValuesCbIndex = tt::CBIndex::c_1;   // that block's values tile (bfloat16)
constexpr auto kChunkCbIndex = tt::CBIndex::c_2;    // the output chunk being written (bfloat16 tiles)
constexpr auto kPatchedCbIndex = tt::CBIndex::c_3;  // positions patched in the chunk (uint32)

constexpr uint32_t kChunkTiles = 32U;

}  // namespace

namespace ttml::metal::ops::scatter_to_dense::device {

tt::tt_metal::ProgramDescriptor ScatterToDenseProgramFactory::create_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    const auto& ids = tensor_args.ids;
    auto* device = ids.device();
    TT_FATAL(device != nullptr, "scatter_to_dense: ids must be on a (mesh) device");

    uint32_t tp_rank = 0U;
    if (args.cluster_axis.has_value()) {
        TT_FATAL(mesh_coordinate.has_value(), "scatter_to_dense: cluster_axis requires the device's mesh coordinate");
        tp_rank = (*mesh_coordinate)[*args.cluster_axis];
    }
    const uint32_t first_v = args.first_v + tp_rank * args.local_V;
    const uint32_t last_v = first_v + args.local_V;

    tt::tt_metal::ProgramDescriptor desc;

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

    desc.cbs.push_back(make_cb_descriptor_bytes(all_cores, kIdsCbIndex, tt::DataFormat::UInt32, block_bytes));
    desc.cbs.push_back(make_cb_descriptor(all_cores, kValuesCbIndex, tt::DataFormat::Float16_b, tile_bytes, 1U));
    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kChunkCbIndex, tt::DataFormat::Float16_b, tile_bytes, chunk_tiles));
    desc.cbs.push_back(make_cb_descriptor_bytes(all_cores, kPatchedCbIndex, tt::DataFormat::UInt32, block_bytes));

    auto* output_buffer = output.buffer();
    auto* ids_buffer = ids.buffer();

    std::vector<uint32_t> ct_args{Wt, chunk_tiles, n_chunks, args.k, ids_page_bytes};
    tt::tt_metal::TensorAccessorArgs(output_buffer).append_to(ct_args);
    tt::tt_metal::TensorAccessorArgs(ids_buffer).append_to(ct_args);
    std::map<std::string, std::string> defines;
    if (tensor_args.values.has_value()) {
        tt::tt_metal::TensorAccessorArgs(tensor_args.values->buffer()).append_to(ct_args);
        defines["HAS_VALUES"] = "1";
    }
    desc.kernels.push_back(make_writer_kernel_descriptor(all_cores, ct_args, defines, kWriterKernelPath));

    auto& writer = desc.kernels[0];
    auto* values_buffer = tensor_args.values.has_value() ? tensor_args.values->buffer() : nullptr;
    for_each_core_with_work(
        num_cores, num_cores_y, core_group_1, core_group_2, units_1, units_2, [&](const CoreWork& work) {
            if (values_buffer != nullptr) {
                writer.emplace_runtime_args(
                    work.core, {output_buffer, ids_buffer, values_buffer, work.start, work.num_units, first_v, last_v});
            } else {
                writer.emplace_runtime_args(
                    work.core, {output_buffer, ids_buffer, 0U, work.start, work.num_units, first_v, last_v});
            }
        });
    return desc;
}

}  // namespace ttml::metal::ops::scatter_to_dense::device
