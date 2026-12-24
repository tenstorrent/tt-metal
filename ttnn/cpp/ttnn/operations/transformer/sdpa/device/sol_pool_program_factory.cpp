// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sol_pool_program_factory.hpp"

#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/program.hpp>

namespace ttnn::prim {

namespace sol_pool_detail {

constexpr uint32_t kReaderKernelIndex = 0;
constexpr uint32_t kReaderAltKernelIndex = 1;

// Reader common runtime arg indices: 0 q_in, 1 k_in, 2 v_in, 3 shard_idx, 4 logical_n (or logical_n_tensor addr).
constexpr uint32_t kReaderLogicalNCommonArgIdx = 4;

constexpr uint32_t kRowsPerBatch = 8;
constexpr uint32_t kBatchesInCb = 3;

constexpr uint32_t kCbData = 0;
constexpr uint32_t kCbQData = 1;
constexpr uint32_t kCbPoolTiles = 2;
constexpr uint32_t kCbZero = 3;
constexpr uint32_t kCbMeta = 4;
constexpr uint32_t kCbPoolTable = 5;
constexpr uint32_t kCbOutKv = 16;
constexpr uint32_t kCbOutQ = 17;

tt::tt_metal::ProgramDescriptor build_sol_pool_program_descriptor(
    const SolPoolParams& args,
    const SolPoolInputs& tensor_args,
    SolPoolResult& output_tensors,
    const ttnn::MeshCoordinate& coord) {
    using tt::tt_metal::CBDescriptor;
    using tt::tt_metal::CBFormatDescriptor;
    using tt::tt_metal::ComputeConfigDescriptor;
    using tt::tt_metal::CoreRange;
    using tt::tt_metal::CoreRangeSet;
    using tt::tt_metal::DataMovementConfigDescriptor;
    using tt::tt_metal::DataMovementProcessor;
    using tt::tt_metal::KernelDescriptor;
    using tt::tt_metal::MathFidelity;
    using tt::tt_metal::NOC;
    using tt::tt_metal::ProgramDescriptor;
    using tt::tt_metal::TensorAccessorArgs;

    const auto& input_q = tensor_args.input_q;
    const auto& input_k = tensor_args.input_k;
    const auto& input_v = tensor_args.input_v;
    auto& q_bar = output_tensors[SOL_POOL_Q_BAR_IDX];
    auto& kc_local = output_tensors[SOL_POOL_KC_IDX];
    auto& vc_local = args.pack_kvc ? output_tensors[SOL_POOL_KVC_IDX] : output_tensors[SOL_POOL_VC_IDX];

    auto* mesh_device = input_q.device();
    const CoreCoord grid_size = args.compute_grid_size.value_or(mesh_device->compute_with_storage_grid_size());
    const CoreRange core_grid({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    const CoreRangeSet core_grid_set(core_grid);

    const auto& q_shape = input_q.logical_shape();
    const uint32_t num_heads = q_shape[1];
    const uint32_t shard_rows = q_shape[2];
    const uint32_t head_dim = q_shape[3];

    const uint32_t shard_row_tiles = shard_rows / tt::constants::TILE_HEIGHT;
    const uint32_t head_dim_tiles = head_dim / tt::constants::TILE_WIDTH;
    const uint32_t nb = tt::div_up(shard_rows, args.block_size);
    const uint32_t nb_pad = tt::round_up(nb, tt::constants::TILE_HEIGHT);
    const uint32_t shard_block_tiles = nb_pad / tt::constants::TILE_HEIGHT;
    const uint32_t num_units = 3u * num_heads * shard_block_tiles;

    const bool kv_diff_dtype = input_k.dtype() != input_q.dtype();
    const bool has_logical_n_tensor = tensor_args.logical_n_tensor.has_value();
    const uint32_t shard_idx = args.cluster_axis.has_value() ? static_cast<uint32_t>(coord[*args.cluster_axis]) : 0u;

    const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
    const tt::DataFormat kv_df = tt::tt_metal::datatype_to_dataformat_converter(input_k.dtype());
    const uint32_t bf16_tile_bytes = tt::tile_size(bf16_df);
    const uint32_t kv_tile_bytes = tt::tile_size(kv_df);

    ProgramDescriptor desc;

    const auto add_cb = [&](uint32_t cb_id, uint32_t num_pages, uint32_t page_size_bytes, tt::DataFormat df) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = num_pages * page_size_bytes,
            .core_ranges = core_grid_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_id),
                .data_format = df,
                .page_size = page_size_bytes,
            }}},
        });
    };

    const uint32_t data_cb_tiles = kBatchesInCb * kRowsPerBatch * head_dim_tiles;
    add_cb(kCbData, data_cb_tiles, kv_tile_bytes, kv_df);
    if (kv_diff_dtype) {
        add_cb(kCbQData, data_cb_tiles, bf16_tile_bytes, bf16_df);
    }
    add_cb(kCbPoolTiles, 2u * kRowsPerBatch, bf16_tile_bytes, bf16_df);
    add_cb(kCbZero, 1, bf16_tile_bytes, bf16_df);
    add_cb(kCbMeta, 1, 64, tt::DataFormat::RawUInt32);
    add_cb(kCbPoolTable, tt::constants::TILE_HEIGHT, bf16_tile_bytes, bf16_df);
    add_cb(kCbOutKv, 2u * head_dim_tiles, kv_tile_bytes, kv_df);
    if (kv_diff_dtype) {
        add_cb(kCbOutQ, 2u * head_dim_tiles, bf16_tile_bytes, bf16_df);
    }

    const std::vector<uint32_t> base_ct_args = {
        num_heads,                                    // 0 NUM_HEADS
        shard_row_tiles,                              // 1 SHARD_ROW_TILES
        head_dim_tiles,                               // 2 HEAD_DIM_TILES
        shard_block_tiles,                            // 3 SHARD_BLOCK_TILES
        shard_rows,                                   // 4 SHARD_ROWS
        static_cast<uint32_t>(grid_size.x),           // 5 GRID_X
        static_cast<uint32_t>(grid_size.y),           // 6 GRID_Y
        num_units,                                    // 7 NUM_UNITS
        kv_diff_dtype ? 1u : 0u,                      // 8 KV_DIFF_DTYPE
        has_logical_n_tensor ? 1u : 0u,               // 9 HAS_LOGICAL_N_TENSOR
        args.pack_kvc ? 1u : 0u,                      // 10 PACK_KVC
    };

    // Dual-NoC alternating-row split: even rows read on NOC_0 / write on NOC_1, odd rows read on NOC_1 / write on NOC_0.
    // Saturates both NoC rings symmetrically across all 8 DRAM banks without sharing a NoC between reader and writer.
    const bool dual_noc = (grid_size.y >= 2);
    std::set<CoreRange> even_ranges, odd_ranges;
    if (dual_noc) {
        for (uint32_t y = 0; y < grid_size.y; ++y) {
            CoreRange row({0, y}, {grid_size.x - 1, y});
            if ((y & 1u) == 0u) {
                even_ranges.insert(row);
            } else {
                odd_ranges.insert(row);
            }
        }
    }
    const CoreRangeSet even_set = dual_noc ? CoreRangeSet(even_ranges) : core_grid_set;
    const CoreRangeSet odd_set(odd_ranges);

    // Reader kernel(s)
    std::vector<uint32_t> reader_ct_args = base_ct_args;
    TensorAccessorArgs(input_q.mesh_tensor()).append_to(reader_ct_args);
    TensorAccessorArgs(input_k.mesh_tensor()).append_to(reader_ct_args);
    TensorAccessorArgs(input_v.mesh_tensor()).append_to(reader_ct_args);
    TensorAccessorArgs(has_logical_n_tensor ? tensor_args.logical_n_tensor->mesh_tensor() : input_q.mesh_tensor())
        .append_to(reader_ct_args);

    KernelDescriptor::RTArgList reader_common_args;
    reader_common_args.push_back(input_q.mesh_tensor());
    reader_common_args.push_back(input_k.mesh_tensor());
    reader_common_args.push_back(input_v.mesh_tensor());
    reader_common_args.push_back(shard_idx);
    if (has_logical_n_tensor) {
        reader_common_args.push_back(tensor_args.logical_n_tensor->mesh_tensor());
    } else {
        reader_common_args.push_back(static_cast<uint32_t>(args.logical_n));
    }

    KernelDescriptor reader_kernel{};
    reader_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_pool_reader.cpp";
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = even_set;
    reader_kernel.compile_time_args = reader_ct_args;
    reader_kernel.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = NOC::NOC_0,
    };
    reader_kernel.emplace_common_runtime_args(reader_common_args);

    // Writer kernel(s)
    std::vector<uint32_t> writer_ct_args = base_ct_args;
    TensorAccessorArgs(q_bar.mesh_tensor()).append_to(writer_ct_args);
    TensorAccessorArgs(kc_local.mesh_tensor()).append_to(writer_ct_args);
    TensorAccessorArgs(vc_local.mesh_tensor()).append_to(writer_ct_args);

    KernelDescriptor::RTArgList writer_common_args;
    writer_common_args.push_back(q_bar.mesh_tensor());
    writer_common_args.push_back(kc_local.mesh_tensor());
    if (args.pack_kvc) {
        writer_common_args.push_back(uint32_t{0});
    } else {
        writer_common_args.push_back(vc_local.mesh_tensor());
    }

    KernelDescriptor writer_kernel{};
    writer_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_pool_writer.cpp";
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = even_set;
    writer_kernel.compile_time_args = writer_ct_args;
    writer_kernel.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0,
        .noc = NOC::NOC_1,
    };
    writer_kernel.emplace_common_runtime_args(writer_common_args);

    // Compute kernel: HiFi2 + FP32 DST accumulation is bit-exact for BF16/BFP8_b inputs (2x FPU throughput vs HiFi4).
    KernelDescriptor compute_kernel{};
    compute_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sol_pool_compute.cpp";
    compute_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel.core_ranges = core_grid_set;
    compute_kernel.compile_time_args = base_ct_args;
    compute_kernel.config = ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi2,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = false,
        .math_approx_mode = false,
    };

    // Kernel index order: 0 = reader (NOC_0), [1 = reader_alt (NOC_1) when dual_noc], writer(s), compute.
    desc.kernels.push_back(std::move(reader_kernel));
    if (dual_noc) {
        KernelDescriptor reader_alt{};
        reader_alt.kernel_source =
            "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_pool_reader.cpp";
        reader_alt.source_type = KernelDescriptor::SourceType::FILE_PATH;
        reader_alt.core_ranges = odd_set;
        reader_alt.compile_time_args = std::move(reader_ct_args);
        reader_alt.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::NOC_1,
        };
        reader_alt.emplace_common_runtime_args(reader_common_args);
        desc.kernels.push_back(std::move(reader_alt));
    }
    desc.kernels.push_back(std::move(writer_kernel));
    if (dual_noc) {
        KernelDescriptor writer_alt{};
        writer_alt.kernel_source =
            "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_pool_writer.cpp";
        writer_alt.source_type = KernelDescriptor::SourceType::FILE_PATH;
        writer_alt.core_ranges = odd_set;
        writer_alt.compile_time_args = std::move(writer_ct_args);
        writer_alt.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::NOC_0,
        };
        writer_alt.emplace_common_runtime_args(writer_common_args);
        desc.kernels.push_back(std::move(writer_alt));
    }
    desc.kernels.push_back(std::move(compute_kernel));

    return desc;
}

}  // namespace sol_pool_detail

tt::tt_metal::WorkloadDescriptor SolPoolProgramFactory::create_workload_descriptor(
    const SolPoolParams& args,
    const SolPoolInputs& tensor_args,
    SolPoolResult& output_tensors,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor wd;
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        auto desc = sol_pool_detail::build_sol_pool_program_descriptor(args, tensor_args, output_tensors, coord);
        wd.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return wd;
}

SolPoolMeshWorkloadFactory::cached_mesh_workload_t SolPoolMeshWorkloadFactory::create_mesh_workload(
    const SolPoolParams& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const SolPoolInputs& tensor_args,
    SolPoolResult& output_tensors) {
    return descriptor_adapter_t::create_mesh_workload(args, tensor_coords, tensor_args, output_tensors);
}

void SolPoolMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const SolPoolParams& args,
    const SolPoolInputs& tensor_args,
    SolPoolResult& output_tensors) {
    descriptor_adapter_t::apply_descriptor(cached_workload, args, tensor_args, output_tensors);

    if (!tensor_args.logical_n_tensor.has_value()) {
        const uint32_t logical_n = static_cast<uint32_t>(args.logical_n);
        const CoreCoord grid_size =
            args.compute_grid_size.value_or(tensor_args.input_q.device()->compute_with_storage_grid_size());
        const bool dual_noc = (grid_size.y >= 2);
        for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
            (void)coordinate_range;
            auto& reader_common = tt::tt_metal::GetCommonRuntimeArgs(program, sol_pool_detail::kReaderKernelIndex);
            reader_common[sol_pool_detail::kReaderLogicalNCommonArgIdx] = logical_n;
            if (dual_noc) {
                auto& reader_alt_common =
                    tt::tt_metal::GetCommonRuntimeArgs(program, sol_pool_detail::kReaderAltKernelIndex);
                reader_alt_common[sol_pool_detail::kReaderLogicalNCommonArgIdx] = logical_n;
            }
        }
    }
}

}  // namespace ttnn::prim
