// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sol_threshold_program_factory.hpp"

#include <bit>
#include <cstdint>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/program.hpp>

namespace ttnn::prim {

namespace sol_threshold_detail {

constexpr uint32_t kReaderKernelIndex = 0;
constexpr uint32_t kWriterKernelIndex = 1;
constexpr uint32_t kComputeKernelIndex = 2;

// Reader common runtime args: 0 q_bar, 1 kc, 2 logical_n (or logical_n_tensor addr).
constexpr uint32_t kReaderLogicalNCommonArgIdx = 2;
// Compute common runtime args: 0 tau_bits, 1 eps_raw_bits.
constexpr uint32_t kComputeTauCommonArgIdx = 0;
constexpr uint32_t kComputeEpsRawCommonArgIdx = 1;

constexpr uint32_t kKcBatchDiag = 8;
constexpr uint32_t kKcBatchExact = 4;
constexpr uint32_t kPipelineSlots = 3;

// Sol-Attn variance floor in base-2 log score units, mapped to raw dot-product units.
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kVarEps = 1.0e-6f;

inline float compute_eps_raw(float scale) {
    const float log2_scale = scale * kLog2E;
    return kVarEps / (log2_scale * log2_scale);
}

// CB indices shared with the reader, writer, and compute kernels.
constexpr uint32_t kCbKc = 0;
constexpr uint32_t kCbQBar = 1;
constexpr uint32_t kCbOnes = 2;
constexpr uint32_t kCbMeta = 3;
// Diag-only constant CB
constexpr uint32_t kCbOnesF32 = 5;
// Exact-only constant CBs
constexpr uint32_t kCbEye = 5;
constexpr uint32_t kCbEyeF32 = 6;
constexpr uint32_t kCbColOnesF32 = 7;
// Shared intermediate CBs
constexpr uint32_t kCbSumK = 8;
constexpr uint32_t kCbQF32 = 9;
// Diag-only intermediate CBs
constexpr uint32_t kCbSumK2 = 10;
constexpr uint32_t kCbVarK = 11;
constexpr uint32_t kCbQSq = 12;
// Exact-only intermediate CBs
constexpr uint32_t kCbKcT = 10;
constexpr uint32_t kCbM2K = 11;
constexpr uint32_t kCbMuKT = 12;
constexpr uint32_t kCbProj = 13;
constexpr uint32_t kCbProdSum = 14;
// Output CBs
constexpr uint32_t kCbOutStats = 16;
constexpr uint32_t kCbWriterOut = 17;

tt::tt_metal::ProgramDescriptor build_sol_threshold_program_descriptor(
    const SolThresholdParams& args,
    const SolThresholdInputs& tensor_args,
    ttnn::Tensor& output_tensor) {
    using tt::tt_metal::CBDescriptor;
    using tt::tt_metal::CBFormatDescriptor;
    using tt::tt_metal::ComputeConfigDescriptor;
    using tt::tt_metal::CoreRange;
    using tt::tt_metal::CoreRangeSet;
    using tt::tt_metal::KernelDescriptor;
    using tt::tt_metal::MathFidelity;
    using tt::tt_metal::ProgramDescriptor;
    using tt::tt_metal::ReaderConfigDescriptor;
    using tt::tt_metal::TensorAccessorArgs;
    using tt::tt_metal::WriterConfigDescriptor;

    const auto& q_bar = tensor_args.q_bar;
    const auto& kc = tensor_args.kc;

    auto* mesh_device = q_bar.device();
    const CoreCoord grid_size = args.compute_grid_size.value_or(mesh_device->compute_with_storage_grid_size());
    const CoreRange core_grid({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    const CoreRangeSet core_grid_set(core_grid);

    const auto& q_shape = q_bar.logical_shape();
    const auto& k_shape = kc.logical_shape();
    const uint32_t num_heads = q_shape[1];
    const uint32_t nb_pad = q_shape[2];
    const uint32_t head_dim = q_shape[3];

    const uint32_t shard_block_tiles = nb_pad / tt::constants::TILE_HEIGHT;
    const uint32_t total_k_block_tiles = k_shape[2] / tt::constants::TILE_HEIGHT;
    const uint32_t head_dim_tiles = head_dim / tt::constants::TILE_WIDTH;

    const bool is_exact = args.is_exact();
    const bool has_logical_n_tensor = tensor_args.logical_n_tensor.has_value();
    const uint32_t kc_batch = is_exact ? kKcBatchExact : kKcBatchDiag;

    const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
    const tt::DataFormat fp32_df = tt::DataFormat::Float32;
    const tt::DataFormat kc_df = tt::tt_metal::datatype_to_dataformat_converter(kc.dtype());
    const uint32_t bf16_tile_bytes = tt::tile_size(bf16_df);
    const uint32_t fp32_tile_bytes = tt::tile_size(fp32_df);
    const uint32_t kc_tile_bytes = tt::tile_size(kc_df);
    const uint32_t out_page_bytes = nb_pad * sizeof(float);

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

    // Streaming inputs & shared constants (3-slot pipeline for TRID-overlapped DRAM reads)
    add_cb(kCbKc, kPipelineSlots * kc_batch * head_dim_tiles, kc_tile_bytes, kc_df);
    add_cb(kCbQBar, kPipelineSlots * head_dim_tiles, bf16_tile_bytes, bf16_df);
    add_cb(kCbOnes, 1, bf16_tile_bytes, bf16_df);
    add_cb(kCbMeta, 1, 64, tt::DataFormat::RawUInt32);

    // Shared intermediates
    add_cb(kCbSumK, (is_exact ? 2u : 1u) * head_dim_tiles, fp32_tile_bytes, fp32_df);
    add_cb(kCbQF32, head_dim_tiles, fp32_tile_bytes, fp32_df);

    if (!is_exact) {
        add_cb(kCbOnesF32, 1, fp32_tile_bytes, fp32_df);
        add_cb(kCbSumK2, head_dim_tiles, fp32_tile_bytes, fp32_df);
        add_cb(kCbVarK, head_dim_tiles, fp32_tile_bytes, fp32_df);
        add_cb(kCbQSq, head_dim_tiles, fp32_tile_bytes, fp32_df);
    } else {
        add_cb(kCbEye, 1, bf16_tile_bytes, bf16_df);
        add_cb(kCbEyeF32, 1, fp32_tile_bytes, fp32_df);
        add_cb(kCbColOnesF32, 1, fp32_tile_bytes, fp32_df);
        add_cb(kCbKcT, kc_batch * head_dim_tiles, bf16_tile_bytes, bf16_df);
        add_cb(kCbM2K, 2 * head_dim_tiles * head_dim_tiles, fp32_tile_bytes, fp32_df);
        add_cb(kCbMuKT, head_dim_tiles, fp32_tile_bytes, fp32_df);
        add_cb(kCbProj, head_dim_tiles, fp32_tile_bytes, fp32_df);
        add_cb(kCbProdSum, 1, fp32_tile_bytes, fp32_df);
    }

    // Outputs: 2-slot double-buffered FP32 tau_raw tiles (1 tile per qt) + 1 row-major staging page in writer
    add_cb(kCbOutStats, 2, fp32_tile_bytes, fp32_df);
    add_cb(kCbWriterOut, 1, out_page_bytes, tt::DataFormat::RawUInt32);

    const std::vector<uint32_t> base_ct_args = {
        num_heads,                                          // 0 NUM_HEADS
        shard_block_tiles,                                  // 1 SHARD_BLOCK_TILES
        total_k_block_tiles,                                // 2 TOTAL_K_BLOCK_TILES
        head_dim_tiles,                                     // 3 HEAD_DIM_TILES
        args.ring_size,                                     // 4 RING_SIZE
        static_cast<uint32_t>(args.local_seq_len),          // 5 LOCAL_SEQ_LEN
        args.block_size,                                    // 6 BLOCK_SIZE
        static_cast<uint32_t>(grid_size.x),                 // 7 GRID_X
        static_cast<uint32_t>(grid_size.y),                 // 8 GRID_Y
        is_exact ? 1u : 0u,                                 // 9 IS_EXACT
        has_logical_n_tensor ? 1u : 0u,                     // 10 HAS_LOGICAL_N_TENSOR
        kc_batch,                                           // 11 KC_BATCH
    };

    // Reader kernel
    std::vector<uint32_t> reader_ct_args = base_ct_args;
    TensorAccessorArgs(q_bar.mesh_tensor()).append_to(reader_ct_args);
    TensorAccessorArgs(kc.mesh_tensor()).append_to(reader_ct_args);
    TensorAccessorArgs(has_logical_n_tensor ? tensor_args.logical_n_tensor->mesh_tensor() : q_bar.mesh_tensor())
        .append_to(reader_ct_args);

    KernelDescriptor reader_kernel{};
    reader_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_threshold_reader.cpp";
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = core_grid_set;
    reader_kernel.compile_time_args = std::move(reader_ct_args);
    reader_kernel.config = ReaderConfigDescriptor{};

    KernelDescriptor::RTArgList reader_common_args;
    reader_common_args.push_back(q_bar.mesh_tensor());
    reader_common_args.push_back(kc.mesh_tensor());
    if (has_logical_n_tensor) {
        reader_common_args.push_back(tensor_args.logical_n_tensor->mesh_tensor());
    } else {
        reader_common_args.push_back(static_cast<uint32_t>(args.logical_n));
    }
    reader_kernel.emplace_common_runtime_args(reader_common_args);

    // Writer kernel (pure col-0 word copy + DRAM write; tau_raw finalized on SFPU in compute)
    std::vector<uint32_t> writer_ct_args = base_ct_args;
    TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(writer_ct_args);

    KernelDescriptor writer_kernel{};
    writer_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_threshold_writer.cpp";
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = core_grid_set;
    writer_kernel.compile_time_args = std::move(writer_ct_args);
    writer_kernel.config = WriterConfigDescriptor{};

    KernelDescriptor::RTArgList writer_common_args;
    writer_common_args.push_back(output_tensor.mesh_tensor());
    writer_kernel.emplace_common_runtime_args(writer_common_args);

    // Compute kernel: FP32 DST full-sync (8 FP32 DST tiles). Diag uses HiFi2 (bit-exact for BF16/BFP8_b KC
    // moments & 2x FPU throughput); exact D x D covariance retains HiFi4.
    const float eps_raw = compute_eps_raw(args.scale);
    KernelDescriptor compute_kernel{};
    compute_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sol_threshold_compute.cpp";
    compute_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel.core_ranges = core_grid_set;
    compute_kernel.compile_time_args = base_ct_args;
    compute_kernel.config = ComputeConfigDescriptor{
        .math_fidelity = is_exact ? MathFidelity::HiFi4 : MathFidelity::HiFi2,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = true,
        .math_approx_mode = false,
    };

    KernelDescriptor::RTArgList compute_common_args;
    compute_common_args.push_back(std::bit_cast<uint32_t>(args.tau));
    compute_common_args.push_back(std::bit_cast<uint32_t>(eps_raw));
    compute_kernel.emplace_common_runtime_args(compute_common_args);

    static_assert(kReaderKernelIndex == 0 && kWriterKernelIndex == 1 && kComputeKernelIndex == 2);
    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    desc.kernels.push_back(std::move(compute_kernel));

    return desc;
}

}  // namespace sol_threshold_detail

tt::tt_metal::WorkloadDescriptor SolThresholdProgramFactory::create_workload_descriptor(
    const SolThresholdParams& args,
    const SolThresholdInputs& tensor_args,
    ttnn::Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor wd;
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        auto desc = sol_threshold_detail::build_sol_threshold_program_descriptor(args, tensor_args, output_tensor);
        wd.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return wd;
}

SolThresholdMeshWorkloadFactory::cached_mesh_workload_t SolThresholdMeshWorkloadFactory::create_mesh_workload(
    const SolThresholdParams& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const SolThresholdInputs& tensor_args,
    ttnn::Tensor& output_tensor) {
    return descriptor_adapter_t::create_mesh_workload(args, tensor_coords, tensor_args, output_tensor);
}

void SolThresholdMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const SolThresholdParams& args,
    const SolThresholdInputs& tensor_args,
    ttnn::Tensor& output_tensor) {
    descriptor_adapter_t::apply_descriptor(cached_workload, args, tensor_args, output_tensor);

    const uint32_t tau_bits = std::bit_cast<uint32_t>(args.tau);
    const uint32_t eps_raw_bits = std::bit_cast<uint32_t>(sol_threshold_detail::compute_eps_raw(args.scale));
    const uint32_t logical_n = static_cast<uint32_t>(args.logical_n);

    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        (void)coordinate_range;
        if (!tensor_args.logical_n_tensor.has_value()) {
            auto& reader_common =
                tt::tt_metal::GetCommonRuntimeArgs(program, sol_threshold_detail::kReaderKernelIndex);
            reader_common[sol_threshold_detail::kReaderLogicalNCommonArgIdx] = logical_n;
        }
        auto& compute_common =
            tt::tt_metal::GetCommonRuntimeArgs(program, sol_threshold_detail::kComputeKernelIndex);
        compute_common[sol_threshold_detail::kComputeTauCommonArgIdx] = tau_bits;
        compute_common[sol_threshold_detail::kComputeEpsRawCommonArgIdx] = eps_raw_bits;
    }
}

}  // namespace ttnn::prim
