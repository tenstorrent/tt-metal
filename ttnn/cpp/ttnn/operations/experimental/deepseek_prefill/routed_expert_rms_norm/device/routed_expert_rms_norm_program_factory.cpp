// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Every core of the compute grid runs the reader, compute and writer; each derives its share of
// the experts' tile-rows on device (kernels/routed_expert_rms_norm_split.hpp), so the program
// has no per-core runtime args and a core whose share is empty exits after the index reads.
//
// L1 per core holds one whole tile-row of y and one expert's gamma, both resident: the row
// between the sum-of-squares and the scale pass, the gamma across the expert's tile-rows. For
// H = 8192 that is 256 bfp8 tiles (272 KB) plus 256 bf16 tiles (512 KB); the squares, the
// normalized blocks and the output stream through two-block buffers.

#include "routed_expert_rms_norm_program_factory.hpp"

#include <bit>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm {

namespace {

constexpr auto kKernelDir =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/routed_expert_rms_norm/device/kernels/";

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_gamma = tt::CBIndex::c_1;
constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
constexpr uint32_t cb_eps = tt::CBIndex::c_3;
constexpr uint32_t cb_x2 = tt::CBIndex::c_4;
constexpr uint32_t cb_accumulate = tt::CBIndex::c_5;
constexpr uint32_t cb_ex2 = tt::CBIndex::c_6;
constexpr uint32_t cb_ex2pe = tt::CBIndex::c_7;
constexpr uint32_t cb_fusion = tt::CBIndex::c_8;
constexpr uint32_t cb_out = tt::CBIndex::c_9;
constexpr uint32_t cb_counts = tt::CBIndex::c_10;
constexpr uint32_t cb_offsets = tt::CBIndex::c_11;
constexpr uint32_t cb_idx = tt::CBIndex::c_12;

// Tiles per NOC read barrier; a multiple of both block sizes.
constexpr uint32_t kReadBatchTiles = 32;

}  // namespace

tt::tt_metal::ProgramDescriptor RoutedExpertRmsNormProgramFactory::create_descriptor(
    const RoutedExpertRmsNormParams& operation_attributes,
    const RoutedExpertRmsNormInputs& tensor_args,
    Tensor& tensor_return_value) {
    tt::tt_metal::ProgramDescriptor desc;

    const auto& y = tensor_args.y;
    const auto& gammas = tensor_args.gammas;
    auto* device = y.device();

    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    const uint32_t Wt = y.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t y_tile_rows = y.padded_shape()[-2] / tt::constants::TILE_HEIGHT;
    // One DEST half: 4 fp32 or 8 16-bit tiles.
    const uint32_t block_size = fp32_dest_acc_en ? 4 : 8;
    TT_FATAL(kReadBatchTiles % block_size == 0, "read batch must hold whole blocks");
    const uint32_t row_tiles = tt::round_up(Wt, kReadBatchTiles);

    const tt::DataFormat y_format = tt::tt_metal::datatype_to_dataformat_converter(y.dtype());
    const tt::DataFormat gamma_format = tt::tt_metal::datatype_to_dataformat_converter(gammas.front().dtype());
    const tt::DataFormat interm_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const tt::DataFormat idx_format =
        tt::tt_metal::datatype_to_dataformat_converter(tensor_args.expert_token_counts.dtype());
    const uint32_t y_tile_size = tt::tile_size(y_format);
    const uint32_t gamma_tile_size = tt::tile_size(gamma_format);
    const uint32_t interm_tile_size = tt::tile_size(interm_format);
    const uint32_t bf16_tile_size = tt::tile_size(tt::DataFormat::Float16_b);

    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = static_cast<uint32_t>(grid.x * grid.y);
    const CoreRangeSet all_cores{CoreRange{{0, 0}, {grid.x - 1, grid.y - 1}}};

    auto add_cb = [&](uint32_t cb_index, uint32_t num_pages, uint32_t page_size, tt::DataFormat data_format) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = num_pages * page_size,
            .core_ranges = all_cores,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_index),
                .data_format = data_format,
                .page_size = page_size,
            }}},
        });
    };
    add_cb(cb_x, row_tiles, y_tile_size, y_format);
    add_cb(cb_gamma, row_tiles, gamma_tile_size, gamma_format);
    add_cb(cb_scaler, 1, bf16_tile_size, tt::DataFormat::Float16_b);
    add_cb(cb_eps, 1, bf16_tile_size, tt::DataFormat::Float16_b);
    add_cb(cb_x2, 2 * block_size, interm_tile_size, interm_format);
    add_cb(cb_accumulate, 1, interm_tile_size, interm_format);
    add_cb(cb_ex2, 1, interm_tile_size, interm_format);
    add_cb(cb_ex2pe, 1, interm_tile_size, interm_format);
    add_cb(cb_fusion, 2 * block_size, interm_tile_size, interm_format);
    add_cb(cb_out, 2 * block_size, y_tile_size, y_format);
    for (const auto& [cb_index, index_tensor] :
         {std::pair{cb_counts, &tensor_args.expert_token_counts},
          std::pair{cb_offsets, &tensor_args.expert_region_offsets},
          std::pair{cb_idx, &tensor_args.global_expert_idx_table}}) {
        const uint32_t page_size = index_tensor->buffer()->aligned_page_size();
        add_cb(cb_index, 1, page_size, idx_format);
    }

    const tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs named_args = {
        {"cb_x", cb_x},
        {"cb_gamma", cb_gamma},
        {"cb_scaler", cb_scaler},
        {"cb_eps", cb_eps},
        {"cb_x2", cb_x2},
        {"cb_accumulate", cb_accumulate},
        {"cb_ex2", cb_ex2},
        {"cb_ex2pe", cb_ex2pe},
        {"cb_fusion", cb_fusion},
        {"cb_out", cb_out},
        {"cb_counts", cb_counts},
        {"cb_offsets", cb_offsets},
        {"cb_idx", cb_idx},
        {"Wt", Wt},
        {"block_size", block_size},
        {"row_tiles", row_tiles},
        {"read_batch", kReadBatchTiles},
        {"y_tile_rows", y_tile_rows},
        {"eps", std::bit_cast<uint32_t>(operation_attributes.epsilon)},
        {"num_experts", static_cast<uint32_t>(gammas.size())},
        {"grid_x", static_cast<uint32_t>(grid.x)},
        {"num_cores", num_cores},
    };

    auto* y_buffer = y.buffer();
    auto* out_buffer = tensor_return_value.buffer();
    auto* counts_buffer = tensor_args.expert_token_counts.buffer();
    auto* offsets_buffer = tensor_args.expert_region_offsets.buffer();
    auto* idx_buffer = tensor_args.global_expert_idx_table.buffer();

    tt::tt_metal::KernelDescriptor reader;
    reader.kernel_source = std::string(kKernelDir) + "dataflow/reader_routed_expert_rms_norm.cpp";
    reader.core_ranges = all_cores;
    reader.named_compile_time_args = named_args;
    tt::tt_metal::TensorAccessorArgs(y_buffer).append_to(reader.compile_time_args);
    // Every gamma shares the first one's layout.
    tt::tt_metal::TensorAccessorArgs(gammas.front().buffer()).append_to(reader.compile_time_args);
    tt::tt_metal::TensorAccessorArgs(counts_buffer).append_to(reader.compile_time_args);
    tt::tt_metal::TensorAccessorArgs(offsets_buffer).append_to(reader.compile_time_args);
    tt::tt_metal::TensorAccessorArgs(idx_buffer).append_to(reader.compile_time_args);
    tt::tt_metal::KernelDescriptor::RTArgList reader_args;
    reader_args.push_back(y_buffer);
    reader_args.push_back(counts_buffer);
    reader_args.push_back(offsets_buffer);
    reader_args.push_back(idx_buffer);
    for (const auto& gamma : gammas) {
        reader_args.push_back(gamma.buffer());
    }
    reader.emplace_common_runtime_args(reader_args);
    reader.config = tt::tt_metal::ReaderConfigDescriptor{};

    tt::tt_metal::KernelDescriptor writer;
    writer.kernel_source = std::string(kKernelDir) + "dataflow/writer_routed_expert_rms_norm.cpp";
    writer.core_ranges = all_cores;
    writer.named_compile_time_args = named_args;
    tt::tt_metal::TensorAccessorArgs(out_buffer).append_to(writer.compile_time_args);
    writer.emplace_common_runtime_args({out_buffer});
    writer.config = tt::tt_metal::WriterConfigDescriptor{};

    // Keep the spilled fp32 row sum exact.
    std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
        NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    if (fp32_dest_acc_en) {
        unpack_to_dest_mode[cb_accumulate] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    }

    tt::tt_metal::KernelDescriptor compute;
    compute.kernel_source = std::string(kKernelDir) + "compute/routed_expert_rms_norm.cpp";
    compute.core_ranges = all_cores;
    compute.named_compile_time_args = named_args;
    compute.config = tt::tt_metal::ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
        .math_approx_mode = math_approx_mode,
    };

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm
