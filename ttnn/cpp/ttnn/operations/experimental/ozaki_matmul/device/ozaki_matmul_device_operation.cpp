// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_device_operation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ozaki_common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

namespace {

using namespace tt::constants;

bool bias_has_batch_dims(const std::optional<Tensor>& bias_tensor) {
    if (!bias_tensor.has_value()) {
        return false;
    }
    const auto& shape = bias_tensor->logical_shape();
    const uint32_t rank = shape.rank();
    if (rank <= 2) {
        return false;
    }
    for (uint32_t i = 0; i + 2 < rank; ++i) {
        if (shape[i] != 1) {
            return true;
        }
    }
    return false;
}

bool bias_is_single_row(const std::optional<Tensor>& bias_tensor) {
    if (!bias_tensor.has_value()) {
        return false;
    }
    const auto& shape = bias_tensor->logical_shape();
    if (shape.rank() == 1) {
        return true;
    }
    return shape[-2] == 1;
}

}  // namespace

L1ResidentGridPlan plan_l1_resident_grid(
    uint32_t Mt_total,
    uint32_t Kt,
    uint32_t Nt,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t num_pairs,
    bool has_bias,
    bool bias_is_1row,
    bool has_gelu,
    bool has_resid,
    uint32_t num_cores) {
    L1ResidentGridPlan best{};
    best.feasible = false;

    constexpr uint64_t kL1BudgetBytes = 1'120'000;
    constexpr uint64_t kFp32Tile = 4096;
    constexpr uint64_t kBf16Tile = 2048;
    constexpr uint64_t kBfp8Tile = 1088;

    const uint32_t max_ng = std::min(Nt, num_cores);
    double best_score = std::numeric_limits<double>::infinity();

    for (uint32_t ng = 1; ng <= max_ng; ++ng) {
        const uint32_t max_row_groups = num_cores / ng;
        if (max_row_groups == 0) {
            continue;
        }
        const uint32_t row_groups = std::min(Mt_total, max_row_groups);
        const uint32_t nt_max = tt::div_up(Nt, ng);
        const uint32_t nt_min = Nt / ng;
        const uint32_t rows_max = tt::div_up(Mt_total, row_groups);

        const bool use_ksplit = (ng >= 2 && ng <= 4 && (Kt % ng) == 0 && Kt >= ng && rows_max >= 2);
        const uint32_t ks = use_ksplit ? (Kt / ng) : Kt;

        // For wide K/N shapes where L1-resident is forced to use very narrow columns (nt_max < 4) without KSPLIT,
        // the streaming factory (Nb up to 8, dual-NoC A/B prefetch, hardware packer_l1_acc) is significantly faster.
        if (Nt >= 4 && nt_max < 4 && ng > 4) {
            continue;
        }

        // Exact CB memory footprint per core.
        uint64_t l1_bytes = 0;
        l1_bytes += 2ULL * ks * kFp32Tile;                                // cb_a
        l1_bytes += uint64_t(num_slices_b) * Kt * nt_max * kBf16Tile;     // cb_w
        l1_bytes += (use_ksplit ? 2ULL : 1ULL) * num_slices_a * Kt * kBfp8Tile;  // cb_s
        l1_bytes += 4ULL * kBfp8Tile;                                     // cb_q
        l1_bytes += 2ULL * nt_max * kFp32Tile;                            // cb_o
        if (use_ksplit) {
            l1_bytes += 2ULL * num_slices_a * ks * kBfp8Tile;             // cb_x
        }
        if (has_bias) {
            l1_bytes += uint64_t(nt_max) * kFp32Tile;                     // cb_b_raw
            if (bias_is_1row) {
                l1_bytes += uint64_t(nt_max) * kFp32Tile;                 // cb_b_bcast
            }
        }
        if (has_resid) {
            l1_bytes += 2ULL * nt_max * kFp32Tile;                        // cb_re
        }

        if (l1_bytes > kL1BudgetBytes) {
            continue;
        }

        const bool use_linovl = (has_gelu && !has_resid && nt_min >= 4);
        const uint32_t linovl_nch = (nt_min >= 5) ? 4u : 2u;

        // Performance model per core (cycles-proportional):
        //  - matmul_block_k reuses A across up to 4..8 columns per chunk (so fewer chunks & wider nt_max win).
        //  - A-slicing + DRAM read scales with ks.
        //  - LINOVL hides GELU latency behind the pair matmuls.
        const uint32_t nchunk = (!has_bias && !has_resid) ? 8u : ((nt_max <= 6 && nt_max != 4) ? 6u : 4u);
        const uint32_t num_nchunks = tt::div_up(nt_max, nchunk);
        const double mm_work = double(num_pairs) * double(Kt) * (double(nt_max) + 0.35 * double(num_nchunks));
        const double slice_work = double(num_slices_a) * double(ks) * 2.5;
        const double ksplit_comm = use_ksplit ? (double(ng) * double(num_slices_a) * double(ks) * 0.35) : 0.0;
        const double gelu_work = (has_gelu && !use_linovl) ? (double(nt_max) * 10.0) : 0.0;
        const double score = double(rows_max) * (mm_work + slice_work + ksplit_comm + gelu_work);

        if (!best.feasible || score < best_score - 1e-6 ||
            (std::abs(score - best_score) <= 1e-6 && ng < best.ng)) {
            best.feasible = true;
            best.ng = ng;
            best.row_groups = row_groups;
            best.nt_max = nt_max;
            best.nt_min = nt_min;
            best.ks = ks;
            best.use_ksplit = use_ksplit;
            best.use_linovl = use_linovl;
            best.linovl_nch = linovl_nch;
            best.l1_bytes = l1_bytes;
            best_score = score;
        }
    }

    return best;
}

OzakiMatmulDeviceOperation::program_factory_t OzakiMatmulDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& a = tensor_args.input_tensor;
    const auto& b = tensor_args.weight_sliced_tensor;
    const auto batch_info = compute_broadcast_batch_info(a.logical_shape(), b.logical_shape());

    if (batch_info.b_batches == 1 && !bias_has_batch_dims(tensor_args.bias_tensor)) {
        const uint32_t M = a.logical_shape()[-2];
        const uint32_t K = a.logical_shape()[-1];
        const uint32_t N = b.logical_shape()[-1];
        const uint32_t Mt = tt::div_up(M, TILE_HEIGHT);
        const uint32_t Kt = tt::div_up(K, TILE_WIDTH);
        const uint32_t Nt = tt::div_up(N, TILE_WIDTH);
        const uint32_t Mt_total = batch_info.total_batches * Mt;

        const auto pairs = make_ozaki_pairs(
            operation_attributes.num_slices_a,
            operation_attributes.num_slices_b,
            operation_attributes.max_bit_sum,
            kDefaultBitsA,
            kDefaultBitsB);

        const auto plan = plan_l1_resident_grid(
            Mt_total,
            Kt,
            Nt,
            operation_attributes.num_slices_a,
            operation_attributes.num_slices_b,
            static_cast<uint32_t>(pairs.size()),
            tensor_args.bias_tensor.has_value(),
            bias_is_single_row(tensor_args.bias_tensor),
            operation_attributes.activation == OzakiActivation::GELU,
            tensor_args.residual_tensor.has_value(),
            static_cast<uint32_t>(operation_attributes.worker_core_grid.num_cores()));

        if (plan.feasible) {
            return OzakiMatmulL1ResidentProgramFactory{};
        }
    }

    return OzakiMatmulStreamingProgramFactory{};
}

void OzakiMatmulDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_on_program_cache_miss(operation_attributes, tensor_args);
}

void OzakiMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& a = tensor_args.input_tensor;
    const auto& b = tensor_args.weight_sliced_tensor;

    TT_FATAL(
        a.storage_type() == StorageType::DEVICE && b.storage_type() == StorageType::DEVICE,
        "ozaki_matmul: input and weight tensors must be on device");
    TT_FATAL(a.buffer() != nullptr && b.buffer() != nullptr, "ozaki_matmul: input and weight must be allocated");
    TT_FATAL(
        a.device()->arch() == tt::ARCH::BLACKHOLE,
        "ozaki_matmul is currently implemented for Blackhole architecture");
    TT_FATAL(!a.is_sharded() && !b.is_sharded(), "ozaki_matmul: sharded inputs are not currently supported");
    TT_FATAL(
        !operation_attributes.output_mem_config.is_sharded(),
        "ozaki_matmul: sharded output memory_config is not currently supported");

    TT_FATAL(a.dtype() == DataType::FLOAT32, "ozaki_matmul: input_tensor must be FLOAT32, got {}", a.dtype());
    TT_FATAL(
        b.dtype() == DataType::BFLOAT16,
        "ozaki_matmul: pre-sliced weight tensor must be BFLOAT16, got {}",
        b.dtype());
    TT_FATAL(a.layout() == Layout::TILE && b.layout() == Layout::TILE, "ozaki_matmul: inputs must be TILE_LAYOUT");

    const auto& a_shape = a.logical_shape();
    const auto& b_shape = b.logical_shape();
    TT_FATAL(a_shape.rank() >= 2 && b_shape.rank() >= 2, "ozaki_matmul: inputs must have rank >= 2");
    TT_FATAL(
        operation_attributes.num_slices_a >= 1 && operation_attributes.num_slices_a <= 8,
        "ozaki_matmul: num_slices_a must be in [1, 8], got {}",
        operation_attributes.num_slices_a);
    TT_FATAL(
        operation_attributes.num_slices_b >= 1 && operation_attributes.num_slices_b <= 8,
        "ozaki_matmul: num_slices_b must be in [1, 8], got {}",
        operation_attributes.num_slices_b);

    const uint32_t M = a_shape[-2];
    const uint32_t K = a_shape[-1];
    const uint32_t Kt = tt::div_up(K, TILE_WIDTH);
    const uint32_t expected_b_rows = operation_attributes.num_slices_b * Kt * TILE_HEIGHT;
    const uint32_t N = b_shape[-1];
    TT_FATAL(M > 0 && K > 0 && N > 0, "ozaki_matmul: M, K, N must be > 0");
    TT_FATAL(
        b_shape[-2] == expected_b_rows,
        "ozaki_matmul: pre-sliced weight height {} does not match num_slices_b ({}) * ceil32(K) ({}) = {}",
        b_shape[-2],
        operation_attributes.num_slices_b,
        Kt * TILE_HEIGHT,
        expected_b_rows);

    const auto pairs = make_ozaki_pairs(
        operation_attributes.num_slices_a,
        operation_attributes.num_slices_b,
        operation_attributes.max_bit_sum,
        kDefaultBitsA,
        kDefaultBitsB);
    TT_FATAL(
        !pairs.empty() && pairs.size() <= 32,
        "ozaki_matmul: active slice pairs ({}) must be in [1, 32]",
        pairs.size());

    const auto batch_info = compute_broadcast_batch_info(a_shape, b_shape);

    if (tensor_args.bias_tensor.has_value()) {
        const auto& bias = tensor_args.bias_tensor.value();
        TT_FATAL(bias.storage_type() == StorageType::DEVICE && bias.buffer() != nullptr, "ozaki_matmul: bias must be on device");
        TT_FATAL(!bias.is_sharded(), "ozaki_matmul: sharded bias is not supported");
        TT_FATAL(bias.dtype() == DataType::FLOAT32, "ozaki_matmul: bias must be FLOAT32, got {}", bias.dtype());
        TT_FATAL(bias.layout() == Layout::TILE, "ozaki_matmul: bias must be TILE_LAYOUT");
        const auto& bi_shape = bias.logical_shape();
        TT_FATAL(bi_shape.rank() >= 1, "ozaki_matmul: bias rank must be >= 1");
        TT_FATAL(bi_shape[-1] == N, "ozaki_matmul: bias last dim ({}) must match N ({})", bi_shape[-1], N);
        if (bi_shape.rank() >= 2) {
            TT_FATAL(
                bi_shape[-2] == 1 || bi_shape[-2] == TILE_HEIGHT,
                "ozaki_matmul: bias height ({}) must be 1 or 32",
                bi_shape[-2]);
        }
        // Validate broadcastability of bias leading dims against output batch dims.
        if (bi_shape.rank() > 2) {
            const uint32_t bi_batch_rank = bi_shape.rank() - 2;
            TT_FATAL(
                bi_batch_rank <= batch_info.leading_shape.size(),
                "ozaki_matmul: bias batch rank ({}) exceeds output batch rank ({})",
                bi_batch_rank,
                batch_info.leading_shape.size());
            const uint32_t off = static_cast<uint32_t>(batch_info.leading_shape.size()) - bi_batch_rank;
            for (uint32_t i = 0; i < bi_batch_rank; ++i) {
                const uint32_t d_bi = bi_shape[i];
                const uint32_t d_out = batch_info.leading_shape[off + i];
                TT_FATAL(
                    d_bi == 1 || d_bi == d_out,
                    "ozaki_matmul: bias batch dim {} ({}) is not broadcastable to output batch dim ({})",
                    i,
                    d_bi,
                    d_out);
            }
        }
    }

    if (tensor_args.residual_tensor.has_value()) {
        const auto& resid = tensor_args.residual_tensor.value();
        TT_FATAL(
            resid.storage_type() == StorageType::DEVICE && resid.buffer() != nullptr,
            "ozaki_matmul: residual must be on device");
        TT_FATAL(!resid.is_sharded(), "ozaki_matmul: sharded residual is not supported");
        TT_FATAL(resid.dtype() == DataType::FLOAT32, "ozaki_matmul: residual must be FLOAT32, got {}", resid.dtype());
        TT_FATAL(resid.layout() == Layout::TILE, "ozaki_matmul: residual must be TILE_LAYOUT");
        const auto out_spec = compute_output_specs(operation_attributes, tensor_args);
        TT_FATAL(
            resid.logical_shape() == out_spec.logical_shape(),
            "ozaki_matmul: residual shape {} must match output shape {}",
            resid.logical_shape(),
            out_spec.logical_shape());
    }

    TT_FATAL(
        operation_attributes.worker_core_grid.num_cores() > 0,
        "ozaki_matmul: worker core grid must contain at least 1 core");
}

OzakiMatmulDeviceOperation::spec_return_value_t OzakiMatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& a_shape = tensor_args.input_tensor.logical_shape();
    const auto& b_shape = tensor_args.weight_sliced_tensor.logical_shape();
    const auto batch_info = compute_broadcast_batch_info(a_shape, b_shape);

    ttsl::SmallVector<uint32_t> out_dims;
    out_dims.reserve(batch_info.leading_shape.size() + 2);
    for (uint32_t d : batch_info.leading_shape) {
        out_dims.push_back(d);
    }
    out_dims.push_back(a_shape[-2]);
    out_dims.push_back(b_shape[-1]);

    return TensorSpec(
        ttnn::Shape(out_dims),
        tt::tt_metal::TensorLayout(
            DataType::FLOAT32,
            tt::tt_metal::PageConfig(Layout::TILE),
            operation_attributes.output_mem_config));
}

OzakiMatmulDeviceOperation::tensor_return_value_t OzakiMatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.input_tensor.device());
}

std::tuple<OzakiMatmulDeviceOperation::operation_attributes_t, OzakiMatmulDeviceOperation::tensor_args_t>
OzakiMatmulDeviceOperation::invoke(
    const Tensor& input_tensor,
    const Tensor& weight_sliced_tensor,
    const std::optional<Tensor>& bias_tensor,
    const std::optional<Tensor>& residual_tensor,
    OzakiActivation activation,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t max_bit_sum,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    const auto grid = input_tensor.device()->compute_with_storage_grid_size();
    CoreRangeSet worker_grid = sub_core_grids.value_or(
        CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})));

    return {
        OzakiMatmulParams{
            .num_slices_a = num_slices_a,
            .num_slices_b = num_slices_b,
            .max_bit_sum = max_bit_sum,
            .activation = activation,
            .output_mem_config = memory_config.value_or(input_tensor.memory_config()),
            .worker_core_grid = worker_grid,
        },
        OzakiMatmulInputs{
            .input_tensor = input_tensor,
            .weight_sliced_tensor = weight_sliced_tensor,
            .bias_tensor = bias_tensor,
            .residual_tensor = residual_tensor,
        },
    };
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
