// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/reduction/generic/device/reduce_op.hpp"
#include "ttnn/operations/reduction/generic/device/reduce_op_device_operation.hpp"
#include "ttnn/operations/reduction/generic/device/common.hpp"

#include <algorithm>
#include <optional>
#include <string>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>

#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/eltwise/unary_backward/unary_backward.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace reduce_op_utils {

std::map<std::string, std::string> get_defines(
    tt::tt_metal::ReduceOpMath reduce_op, tt::tt_metal::ReduceOpDim reduce_dim) {
    std::map<std::string, std::string> defines;
    // TODO(AP): need a sync with Reduce::Max from HLK headers
    std::string reduce_dim_str;
    switch (reduce_dim) {
        case tt::tt_metal::ReduceOpDim::W: reduce_dim_str = "ckernel::ReduceDim::REDUCE_ROW"; break;
        case tt::tt_metal::ReduceOpDim::H: reduce_dim_str = "ckernel::ReduceDim::REDUCE_COL"; break;
        case tt::tt_metal::ReduceOpDim::HW: reduce_dim_str = "ckernel::ReduceDim::REDUCE_SCALAR"; break;
        default: TT_THROW("Invalid reduce_dim!");
    }
    switch (reduce_op) {
        case tt::tt_metal::ReduceOpMath::MAX: defines["REDUCE_OP"] = "ckernel::PoolType::MAX"; break;
        case tt::tt_metal::ReduceOpMath::MIN: defines["REDUCE_OP"] = "ckernel::PoolType::MIN"; break;
        case tt::tt_metal::ReduceOpMath::AVG: defines["REDUCE_OP"] = "ckernel::PoolType::AVG"; break;
        default: defines["REDUCE_OP"] = "ckernel::PoolType::SUM"; break;
    }
    defines["REDUCE_DIM"] = reduce_dim_str;
    return defines;
}

// Padding identity for the pre-reduce tilize, mirroring get_pad_value() in generic_reductions.cpp.
static ttnn::PadValue get_tilize_pad_value(tt::tt_metal::ReduceOpMath reduce_math, tt::tt_metal::DataType dtype) {
    if (dtype == tt::tt_metal::DataType::INT32) {
        switch (reduce_math) {
            case tt::tt_metal::ReduceOpMath::MAX: return ttnn::PadValue{uint32_t{0x80000001}};  // INT32_MIN + 1
            case tt::tt_metal::ReduceOpMath::MIN: return ttnn::PadValue{uint32_t{0x7FFFFFFF}};  // INT32_MAX
            default: return ttnn::PadValue{uint32_t{0}};
        }
    }
    if (dtype == tt::tt_metal::DataType::UINT32) {
        switch (reduce_math) {
            case tt::tt_metal::ReduceOpMath::MIN: return ttnn::PadValue{uint32_t{0xFFFFFFFF}};  // UINT32_MAX
            default: return ttnn::PadValue{uint32_t{0}};  // MAX and SUM: 0 is the identity for both
        }
    }
    return ttnn::PadValue{ttnn::prim::get_reduce_pad_value(reduce_math)};
}

}  // namespace reduce_op_utils
namespace ttnn::operations::reduction::generic::detail {

// reduce min
// reduce min = - reduce_max( -x )
Tensor reduce_min(
    const Tensor& input_tensor,
    tt::tt_metal::ReduceOpDim reduce_dim,
    float scaler = 1.0f,
    const tt::tt_metal::MemoryConfig& output_mem_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt) {
    Tensor input = input_tensor;
    if (input.layout() == tt::tt_metal::Layout::ROW_MAJOR && input.storage_type() == ttnn::StorageType::DEVICE) {
        // Changing layout to TILE with +inf padding
        auto pad_shape = ttnn::operations::data_movement::pad_to_tile_shape(input.padded_shape());
        input = ttnn::tilize_with_val_padding(
            input,
            pad_shape,
            std::numeric_limits<float>::infinity(),
            output_mem_config,
            std::nullopt,
            true,
            sub_core_grids);
    }
    return detail::reduce(
        input,
        tt::tt_metal::ReduceOpMath::MAX,
        reduce_dim,
        scaler,
        output_mem_config,
        std::nullopt,
        compute_kernel_config,
        sub_core_grids,
        true);
}

// Minimum H tiles required to take the H-axis split.
static constexpr uint32_t k_min_ht_for_split_rm = 16;             // ~H >= 512 rows
static constexpr uint32_t k_min_ht_for_split_tile_sum_mean = 20;  // ~H >= 640 rows
static constexpr uint32_t k_min_ht_for_split_tile_min_max = 20;   // ~H >= 640 rows

static constexpr uint32_t k_min_ht_per_slice_rm = 1;
static constexpr uint32_t k_min_ht_per_slice_tile = 1;

// H-axis slice count; 1 leaves the reduce un-split.
// Fill the grid when col_groups < grid_cores, and also split tall-H shapes whose un-split column
// count causes significant wave imbalance across grid_cores (e.g. 128 cols on 120 cores -> 2 waves).
static uint32_t compute_h_slices(
    uint32_t col_groups, uint32_t Ht, uint32_t grid_cores, uint32_t min_ht_for_split, uint32_t min_ht_per_slice) {
    if (col_groups == 0 || Ht < min_ht_for_split || grid_cores <= 1) {
        return 1;
    }

    uint32_t best_slices = 1u;
    if (col_groups < grid_cores) {
        const uint32_t slices_to_fill_grid = grid_cores / col_groups;  // slices that keep the grid filled
        const uint32_t slices_at_min_work = Ht / min_ht_per_slice;     // floor => slice_Ht >= min_ht_per_slice
        best_slices = std::max(std::min(slices_to_fill_grid, slices_at_min_work), 1u);
        if (col_groups * best_slices == grid_cores) {
            return best_slices;
        }
    }

    // For tall-H reductions (Ht >= 256), check whether a small multi-wave H split (<= 32 slices)
    // eliminates severe core-wave imbalance (e.g. col_groups = 64 or 128 on 120 cores).
    constexpr uint32_t kMinHtForWaveBalance = 256u;
    constexpr uint32_t kMinHtPerWaveSlice = 64u;
    constexpr uint32_t kMaxWaveBalanceSlices = 32u;
    if (Ht >= kMinHtForWaveBalance) {
        const uint64_t base_max_tiles =
            uint64_t(tt::div_up(col_groups * best_slices, grid_cores)) * uint64_t(tt::div_up(Ht, best_slices));
        const uint32_t max_cand_slices = std::min(kMaxWaveBalanceSlices, Ht / kMinHtPerWaveSlice);
        uint64_t best_max_tiles = base_max_tiles;
        uint32_t wave_slices = best_slices;

        for (uint32_t s = 2u; s <= max_cand_slices; ++s) {
            const uint64_t cand_max_tiles =
                uint64_t(tt::div_up(col_groups * s, grid_cores)) * uint64_t(tt::div_up(Ht, s));
            // Require a meaningful reduction (>= 2% over current best) so smaller stage-2 heights win ties.
            if (cand_max_tiles * 100ULL < best_max_tiles * 98ULL) {
                best_max_tiles = cand_max_tiles;
                wave_slices = s;
            }
        }
        // Only adopt a wave-balancing split if it cuts worst-core work by at least 15% over the baseline.
        if (best_max_tiles * 100ULL <= base_max_tiles * 85ULL) {
            return wave_slices;
        }
    }

    return best_slices;
}

Tensor reduce(
    const Tensor& input_tensor,
    tt::tt_metal::ReduceOpMath reduce_math,
    tt::tt_metal::ReduceOpDim reduce_dim,
    float scaler,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<tt::tt_metal::DataType>& output_dtype,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    bool negate,
    bool fast_and_approximate_mode,
    const std::optional<tt::tt_metal::Layout>& output_layout) {
    // Only ttnn::sum / mean / max / min expose output_layout, and they convert after the call when the
    // selected path (e.g. the -MAX(-x) MIN fallback, which drops it) cannot emit it.
    TT_FATAL(
        !output_layout.has_value() || reduce_math == tt::tt_metal::ReduceOpMath::SUM ||
            reduce_math == tt::tt_metal::ReduceOpMath::AVG || reduce_math == tt::tt_metal::ReduceOpMath::MAX ||
            reduce_math == tt::tt_metal::ReduceOpMath::MIN,
        "output_layout is only supported for sum (SUM), mean (AVG), max (MAX) and min (MIN) reductions, got {}",
        reduce_math);

    auto parallelization_strategy = ttnn::prim::get_parallelization_strategy(input_tensor, reduce_dim);
    auto is_multicore_hw = parallelization_strategy == tt::tt_metal::ReduceOpParallelizationStrategy::MULTI_CORE_HW;
    const ttnn::PadValue pad_value = reduce_op_utils::get_tilize_pad_value(reduce_math, input_tensor.dtype());

    TT_FATAL(input_tensor.storage_type() == ttnn::StorageType::DEVICE, "Expected input tensor to be on device");
    TT_FATAL(
        input_tensor.device() != nullptr,
        "input_tensor.device() == nullptr, No device found, move input_tensor to device");

    // Due to hardware bug (#38306), HiFi4 + fp32_dest_acc_en can sometime produce incorrect results on Wormhole.
    // fp32_dest_acc_en defaults to True here, so always use HiFi3 as default on Wormhole B0.
    const auto arch = input_tensor.device()->arch();
    const auto is_wormhole = arch == tt::ARCH::WORMHOLE_B0;

    ttnn::DeviceComputeKernelConfig config = compute_kernel_config.value_or(ttnn::init_device_compute_kernel_config(
        arch,
        std::nullopt,
        is_wormhole ? tt::tt_metal::MathFidelity::HiFi3 : tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true));
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);

    // Dense row-major reduce: ROW_MAJOR input, no host tilize, 4D BF16/FLOAT32, interleaved. SUM/AVG/MAX/MIN,
    // except a W MAX on Quasar, whose reduce helper cannot reload the FPU MAX REDUCE_ROW accumulator.
    // Anything else falls back to tilize + tile-reduce.
    const bool both_interleaved =
        input_tensor.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
        output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
    const bool rm_base_eligible =
        input_tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR && input_tensor.logical_shape().rank() == 4 &&
        both_interleaved &&
        (input_tensor.dtype() == tt::tt_metal::DataType::BFLOAT16 ||
         input_tensor.dtype() == tt::tt_metal::DataType::FLOAT32) &&
        (reduce_math == tt::tt_metal::ReduceOpMath::AVG || reduce_math == tt::tt_metal::ReduceOpMath::SUM ||
         ((reduce_math == tt::tt_metal::ReduceOpMath::MAX || reduce_math == tt::tt_metal::ReduceOpMath::MIN) &&
          !negate &&
          !(arch == tt::ARCH::QUASAR && reduce_math == tt::tt_metal::ReduceOpMath::MAX &&
            reduce_dim == tt::tt_metal::ReduceOpDim::W)));

    // A padded ROW_MAJOR tensor keeps its dim-1 slices H_padded rows apart, but the dense RM readers
    // and the tilize into the tile path both step by H_logical, so every slice after the first lands
    // on pad rows. Only a single slice padded up to the tile height is readable; refuse the rest.
    // H alone, because H pad sits between pages: pad on W sits inside one, and the reader consumes
    // only W_logical bytes of it over an identity-filled slab (see reader_unary_reduce_rm.cpp).
    // Indexing is negative because reduce_impl normalizes every input to 4D before calling this.
    if (input_tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR) {
        const auto& logical = input_tensor.logical_shape();
        const auto& padded = input_tensor.padded_shape();
        const uint32_t tile_h = input_tensor.tensor_spec().tile().get_height();
        TT_FATAL(
            padded[-2] == logical[-2] ||
                (padded[-4] * padded[-3] == 1 && padded[-2] == tt::div_up(logical[-2], tile_h) * tile_h),
            "reduce: a ROW_MAJOR input padded on H is only supported when N and C fold to a single "
            "slice and the padding rounds H up to the tile height, got logical {} padded {}. Convert "
            "to TILE layout first, or drop the padding.",
            logical,
            padded);
    }

    // A TILE request must be explicit: std::nullopt means "whatever the selected path emits".
    // The RM H path can emit both layouts, so it stays eligible; the RM W path can emit only
    // ROW_MAJOR, so a TILE request sends it back to the tilize + tile-reduce path.
    const bool explicit_tile_request = output_layout == tt::tt_metal::Layout::TILE;
    const bool use_rm_dense_w =
        rm_base_eligible && reduce_dim == tt::tt_metal::ReduceOpDim::W && !explicit_tile_request;
    const bool use_rm_dense_h = rm_base_eligible && reduce_dim == tt::tt_metal::ReduceOpDim::H;
    const bool use_rm_dense = use_rm_dense_w || use_rm_dense_h;

    // Accurate fp32 SFPU path (the FPU truncates fp32 to tf32 on the way into SrcA/SrcB). Falls back
    // to the FPU without fp32_dest_acc_en or on Quasar (no SFPU reduce LLKs). The dense RM kernels
    // share the same SFPU fold via CT arg 6. negate=true marks the FPU's -MAX(-x) min lowering,
    // which has no SFPU fold, so MAX/MIN exclude it.
    const bool fp32_sfpu_capable =
        input_tensor.dtype() == tt::tt_metal::DataType::FLOAT32 && arch != tt::ARCH::QUASAR && config.fp32_dest_acc_en;
    const bool fp32_sfpu_eligible = fp32_sfpu_capable && !fast_and_approximate_mode;

    const bool use_sfpu_fp32_sum = fp32_sfpu_eligible && reduce_math == tt::tt_metal::ReduceOpMath::SUM;
    const bool use_sfpu_fp32_mean = fp32_sfpu_eligible && reduce_math == tt::tt_metal::ReduceOpMath::AVG;
    const bool use_sfpu_fp32_max = fp32_sfpu_eligible && reduce_math == tt::tt_metal::ReduceOpMath::MAX && !negate;
    // fast_and_approximate_mode selects the FPU, which has no MIN, so a FLOAT32 MIN takes the SFPU either way.
    // ttnn.min rejects the flag; it reaches here through ttnn.max with a negative scalar.
    const bool use_sfpu_fp32_min = fp32_sfpu_capable && reduce_math == tt::tt_metal::ReduceOpMath::MIN && !negate;

    // MIN selects rather than accumulates, and bf16 reaches SrcA untruncated, so this path does not
    // take the fp32 accuracy or fp32_dest_acc_en gates.
    const bool use_sfpu_bf16_min = input_tensor.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
                                   reduce_math == tt::tt_metal::ReduceOpMath::MIN && !negate;

    const bool use_sfpu_reduce =
        use_sfpu_fp32_sum || use_sfpu_fp32_mean || use_sfpu_fp32_max || use_sfpu_fp32_min || use_sfpu_bf16_min;

    // The FPU has no MIN primitive, so remaining MIN lowers to -MAX(-x) via the fused negate kernels:
    // bfloat8_b, and FLOAT32 without fp32_dest_acc_en or on Quasar. Other fp32 MIN and bf16 MIN drive
    // the LLK MIN reduce directly (like Int32/UInt32 MIN) and must skip that lowering.
    if (reduce_math == tt::tt_metal::ReduceOpMath::MIN && !ttnn::prim::is_int_reduce_dtype(input_tensor.dtype()) &&
        !use_sfpu_fp32_min && !use_sfpu_bf16_min) {
        TT_FATAL(
            !is_mx(input_tensor.dtype()),
            "ttnn.min is not supported for MX inputs: the -MAX(-x) lowering copies tiles back out of a bf16 scratch "
            "ring, which packs zeros for MX on Quasar (issue #62742)");
        return reduce_min(input_tensor, reduce_dim, scaler, output_mem_config, compute_kernel_config, sub_core_grids);
    }

    // Layout the dense RM path will be asked to produce; ROW_MAJOR unless TILE was requested.
    const auto rm_dense_out_layout =
        explicit_tile_request ? tt::tt_metal::Layout::TILE : tt::tt_metal::Layout::ROW_MAJOR;

    // High-level mean uses AVG with scaler (1/N). On the tiled path, GMPOOL AVG matches that intent. On the dense
    // row-major W/H path we tilize one logical row at a time from a narrow RM page; AVG applies an extra normalization
    // for full tile faces that does not match torch.mean together with partial-row tilize. Use SUM + the same scaler.
    // SUM, MAX and MIN pass through unchanged.
    // The accurate fp32 SFPU mean also lowers AVG to SUM: the SFPU folds tiles with a plain
    // add (add_binary_tile) and normalizes via the 1/N post-mul below, so it needs SUM semantics.
    tt::tt_metal::ReduceOpMath prim_reduce_math = reduce_math;
    if ((use_rm_dense || use_sfpu_fp32_mean) && reduce_math == tt::tt_metal::ReduceOpMath::AVG) {
        prim_reduce_math = tt::tt_metal::ReduceOpMath::SUM;
    }

    // Reduce only works with tile layout on the classic path; dense path keeps row-major input.
    Tensor prepared_input = input_tensor;
    if (!use_rm_dense) {
        auto padded_shape = ttnn::operations::data_movement::pad_to_tile_shape(input_tensor.padded_shape());
        prepared_input = ttnn::tilize_with_val_padding(
            input_tensor, padded_shape, pad_value, input_tensor.memory_config(), std::nullopt, true, sub_core_grids);
    }

    // These reductions have no SFPU REDUCE_SCALAR primitive, so HW must decompose into W-then-H.
    const bool use_two_step_hw_sfpu_reduce =
        (reduce_dim == tt::tt_metal::ReduceOpDim::HW) &&
        ((ttnn::prim::is_int_reduce_dtype(prepared_input.dtype()) &&
          (reduce_math == tt::tt_metal::ReduceOpMath::MAX || reduce_math == tt::tt_metal::ReduceOpMath::SUM ||
           reduce_math == tt::tt_metal::ReduceOpMath::MIN)) ||
         use_sfpu_reduce);
    const bool decomposes_hw = is_multicore_hw || use_two_step_hw_sfpu_reduce;

    // A decomposed HW reduce applies the scalar on its H half, so derive the mode for H.
    const auto scalar_reduce_dim = decomposes_hw ? tt::tt_metal::ReduceOpDim::H : reduce_dim;
    const auto scaler_mode =
        ttnn::prim::derive_scaler_mode(reduce_math, prepared_input.dtype(), scalar_reduce_dim, use_sfpu_reduce);
    const bool use_post_mul = scaler_mode == ttnn::prim::ScalerMode::PostMul;
    const float reduce_scaler = use_post_mul ? 1.0f : scaler;
    const float post_mul = use_post_mul ? scaler : 1.0f;

    // External-negate fallback for the H step when the fused-negate kernel's
    // CBs (reduce_h_neg.cpp uses Ht * lcm(Wt_g1, Wt_g2) tiles for both c_4 and
    // c_5) won't fit in L1.  Computes -reduce(MAX, H, -x) using the regular
    // reduce kernel.
    auto h_reduce_with_external_negate =
        [&](const Tensor& h_input, float h_scaler, float h_post_mul, tt::tt_metal::DataType h_out_dtype) {
            // Each neg inherits its input's memory config.  The final one must inherit h_out rather
            // than output_mem_config: only h_out's shard shape is recomputed for the reduced height.
            Tensor neg_input = ttnn::neg(h_input, std::nullopt, std::nullopt, sub_core_grids);
            Tensor h_out = ttnn::prim::reduce(
                neg_input,
                reduce_math,
                tt::tt_metal::ReduceOpDim::H,
                h_scaler,
                output_mem_config,
                h_out_dtype,
                config,
                sub_core_grids,
                /*negate=*/false,
                /*post_mul_scaler=*/h_post_mul,
                scaler_mode);
            return ttnn::neg(h_out, std::nullopt, std::nullopt, sub_core_grids);
        };

    if (decomposes_hw) {
        // Multi-core HW reduction: first reduce W, then reduce H on the result.
        // Keep the W intermediate in FP32 (only H packs the final dtype) to preserve accumulation
        // precision. Applies to SUM and AVG (mean), which both accumulate:
        // - FP32 input after an earlier NC-stage reduction with a BF16 or BF8_B final pack (chain path), or
        // - BF16 input on a pure H+W reduction (e.g. dim=[-2,-1] on 8D tensors).
        // MAX/MIN must not use this path: the MIN still lowered to -MAX(-x) (bfloat8_b, fast-mode
        // fp32) produces wrong results with an FP32 intermediate on the fused-negate W step (issue
        // #40854). They also gain no precision from FP32 since they select, not
        // accumulate.
        const auto out_final_dtype = output_dtype.value_or(input_tensor.dtype());
        const bool keep_w_fp32 =
            (reduce_math == tt::tt_metal::ReduceOpMath::SUM || reduce_math == tt::tt_metal::ReduceOpMath::AVG) &&
            ((output_dtype.has_value() &&
              (out_final_dtype == tt::tt_metal::DataType::BFLOAT16 ||
               out_final_dtype == tt::tt_metal::DataType::BFLOAT8_B) &&
              prepared_input.dtype() == tt::tt_metal::DataType::FLOAT32) ||
             (prepared_input.dtype() == tt::tt_metal::DataType::BFLOAT16 && config.fp32_dest_acc_en));
        const auto out_w_dtype = keep_w_fp32 ? tt::tt_metal::DataType::FLOAT32 : out_final_dtype;

        // The H step reads the W intermediate. An FP32 intermediate loses its extra precision in FPU since it
        // truncates FP32 to TF32 on the way into SrcA/SrcB. For BF16 inputs, the H step moves to the SFPU path
        // where mean is computed as a sum followed by a multiplication by scaler.
        const bool h_step_sfpu_fp32 =
            keep_w_fp32 && !use_sfpu_reduce && !fast_and_approximate_mode && arch != tt::ARCH::QUASAR;
        const bool h_use_sfpu_reduce = use_sfpu_reduce || h_step_sfpu_fp32;
        const auto h_reduce_math = h_step_sfpu_fp32 ? tt::tt_metal::ReduceOpMath::SUM : prim_reduce_math;
        const auto h_scaler_mode = h_step_sfpu_fp32 ? ttnn::prim::derive_scaler_mode(
                                                          reduce_math, out_w_dtype, tt::tt_metal::ReduceOpDim::H, true)
                                                    : scaler_mode;
        const bool h_use_post_mul = h_scaler_mode == ttnn::prim::ScalerMode::PostMul;
        const float h_reduce_scaler = h_use_post_mul ? 1.0f : scaler;
        const float h_post_mul = h_use_post_mul ? scaler : 1.0f;

        const Tensor output_tensor = ttnn::prim::reduce(
            prepared_input,
            prim_reduce_math,
            tt::tt_metal::ReduceOpDim::W,
            1.0f,
            output_mem_config,
            out_w_dtype,
            config,
            sub_core_grids,
            negate,
            /*post_mul_scaler=*/1.0f,
            /*scaler_mode=*/ttnn::prim::ScalerMode::None,
            /*row_major_w_dense_path=*/false,
            /*row_major_h_dense_path=*/false,
            /*use_sfpu_reduce=*/use_sfpu_reduce);

        if (negate && !ttnn::prim::h_reduce_negate_fits_in_l1(output_tensor, output_mem_config, sub_core_grids)) {
            return h_reduce_with_external_negate(output_tensor, reduce_scaler, post_mul, out_final_dtype);
        }

        return ttnn::prim::reduce(
            output_tensor,
            h_reduce_math,
            tt::tt_metal::ReduceOpDim::H,
            h_reduce_scaler,
            output_mem_config,
            out_final_dtype,
            config,
            sub_core_grids,
            negate,
            /*post_mul_scaler=*/h_post_mul,
            h_scaler_mode,
            /*row_major_w_dense_path=*/false,
            /*row_major_h_dense_path=*/false,
            /*use_sfpu_reduce=*/h_use_sfpu_reduce);
    }

    if (negate && reduce_dim == tt::tt_metal::ReduceOpDim::H &&
        !ttnn::prim::h_reduce_negate_fits_in_l1(prepared_input, output_mem_config, sub_core_grids)) {
        return h_reduce_with_external_negate(
            prepared_input, reduce_scaler, post_mul, output_dtype.value_or(input_tensor.dtype()));
    }

    // H-axis split: the un-split RM-H path uses only NC*Wt cores, so tall-H shapes starve the grid.
    // Stage 1 emits (N,C,S,W) partials (FP32 sums, or MAX/MIN in the input dtype); stage 2 collapses
    // the slice axis with the user scaler.
    if (use_rm_dense_h) {
        const auto& logical = input_tensor.logical_shape();
        const auto& padded = input_tensor.padded_shape();
        const uint32_t tile_h = input_tensor.tensor_spec().tile().get_height();
        const uint32_t tile_w = input_tensor.tensor_spec().tile().get_width();
        const uint32_t NC = logical[0] * logical[1];
        const uint32_t Wt = (padded[3] + tile_w - 1) / tile_w;
        const uint32_t Ht_rm = (logical[2] + tile_h - 1) / tile_h;
        const uint32_t col_groups = NC * Wt;  // cores the un-split path would use

        const auto grid = input_tensor.device()->compute_with_storage_grid_size();
        const uint32_t grid_cores = sub_core_grids.has_value() ? sub_core_grids->num_cores() : (grid.x * grid.y);

        const uint32_t num_h_slices =
            compute_h_slices(col_groups, Ht_rm, grid_cores, k_min_ht_for_split_rm, k_min_ht_per_slice_rm);

        if (num_h_slices >= 2) {
            // Stage 1 emits ROW_MAJOR partials; only stage 2 honors the requested layout.
            // A MAX/MIN partial is an exact input value, so it keeps the input dtype.
            const bool rm_selects =
                reduce_math == tt::tt_metal::ReduceOpMath::MAX || reduce_math == tt::tt_metal::ReduceOpMath::MIN;
            const auto rm_split_math = rm_selects ? reduce_math : tt::tt_metal::ReduceOpMath::SUM;
            const Tensor partials = ttnn::prim::reduce(
                prepared_input,
                rm_split_math,
                tt::tt_metal::ReduceOpDim::H,
                /*scaler=*/1.0f,
                output_mem_config,
                rm_selects ? input_tensor.dtype() : tt::tt_metal::DataType::FLOAT32,
                config,
                sub_core_grids,
                /*negate=*/false,
                /*post_mul_scaler=*/1.0f,
                /*scaler_mode=*/ttnn::prim::ScalerMode::None,
                /*row_major_w_dense_path=*/false,
                /*row_major_h_dense_path=*/true,
                /*use_sfpu_reduce=*/use_sfpu_reduce,
                /*num_h_slices=*/num_h_slices,
                /*output_layout=*/tt::tt_metal::Layout::ROW_MAJOR);

            return ttnn::prim::reduce(
                partials,
                rm_split_math,
                tt::tt_metal::ReduceOpDim::H,
                reduce_scaler,
                output_mem_config,
                output_dtype.value_or(input_tensor.dtype()),
                config,
                sub_core_grids,
                /*negate=*/false,
                /*post_mul_scaler=*/post_mul,
                scaler_mode,
                /*row_major_w_dense_path=*/false,
                /*row_major_h_dense_path=*/true,
                /*use_sfpu_reduce=*/use_sfpu_reduce,
                /*num_h_slices=*/1,
                /*output_layout=*/rm_dense_out_layout);
        }
    }

    // Same split for TILE input: un-split also parallelizes only over NC*Wt. Stage 1 keeps the
    // tiled reader/compute but emits ROW_MAJOR partials — a TILE partial would pack slices into one
    // page. Stage 2 is the RM dense H collapse.
    // !negate excludes MIN lowered to -MAX(-x): a split would need a negated stage-1 partial.
    const bool split_selects =
        reduce_math == tt::tt_metal::ReduceOpMath::MAX || reduce_math == tt::tt_metal::ReduceOpMath::MIN;
    const bool split_accumulates =
        reduce_math == tt::tt_metal::ReduceOpMath::AVG || reduce_math == tt::tt_metal::ReduceOpMath::SUM;
    if (prepared_input.layout() == tt::tt_metal::Layout::TILE && reduce_dim == tt::tt_metal::ReduceOpDim::H &&
        (split_accumulates || split_selects) && !negate && both_interleaved &&
        !prepared_input.shard_spec().has_value() && prepared_input.logical_shape().rank() == 4 &&
        (prepared_input.dtype() == tt::tt_metal::DataType::BFLOAT16 ||
         prepared_input.dtype() == tt::tt_metal::DataType::FLOAT32 ||
         // Block-float has no ROW_MAJOR form, and a MAX/MIN partial keeps the input dtype.
         (tt::tt_metal::is_block_float(prepared_input.dtype()) && split_accumulates))) {
        const auto& logical = prepared_input.logical_shape();
        const auto& padded = prepared_input.padded_shape();
        const uint32_t tile_h = prepared_input.tensor_spec().tile().get_height();
        const uint32_t tile_w = prepared_input.tensor_spec().tile().get_width();
        const uint32_t NC = logical[0] * logical[1];
        const uint32_t Wt = tt::div_up(padded[3], tile_w);
        // Padded H, matching the factory's Ht so the reader's ht >= Ht guard indexes real tiles.
        const uint32_t Ht = tt::div_up(padded[2], tile_h);
        const uint32_t col_groups = NC * Wt;  // cores the un-split path would use

        const auto grid = prepared_input.device()->compute_with_storage_grid_size();
        const uint32_t grid_cores = sub_core_grids.has_value() ? sub_core_grids->num_cores() : (grid.x * grid.y);

        const uint32_t min_ht_for_split =
            split_selects ? k_min_ht_for_split_tile_min_max : k_min_ht_for_split_tile_sum_mean;
        const uint32_t num_h_slices =
            compute_h_slices(col_groups, Ht, grid_cores, min_ht_for_split, k_min_ht_per_slice_tile);

        if (num_h_slices >= 2) {
            // Both stages run this op; AVG lowers to SUM with the scaler applied on stage 2.
            const auto split_math = split_selects ? reduce_math : tt::tt_metal::ReduceOpMath::SUM;
            // A MAX/MIN partial is an exact input value, so it keeps the input dtype.
            const auto partial_dtype = split_selects ? prepared_input.dtype() : tt::tt_metal::DataType::FLOAT32;

            // Stage 1: tiled H reduce, unit scaler, ROW_MAJOR partials.
            const Tensor partials = ttnn::prim::reduce(
                prepared_input,
                split_math,
                tt::tt_metal::ReduceOpDim::H,
                /*scaler=*/1.0f,
                output_mem_config,
                partial_dtype,
                config,
                sub_core_grids,
                /*negate=*/false,
                /*post_mul_scaler=*/1.0f,
                /*scaler_mode=*/ttnn::prim::ScalerMode::None,
                /*row_major_w_dense_path=*/false,
                /*row_major_h_dense_path=*/false,
                /*use_sfpu_reduce=*/use_sfpu_reduce,
                /*num_h_slices=*/num_h_slices,
                /*output_layout=*/tt::tt_metal::Layout::ROW_MAJOR);

            // FPU would round each partial to tf32, so stage 2 uses the SFPU when fp32_dest_acc_en is set.
            // Scaler vs post-mul follows the partial dtype: SFPU ignores the scaler CB.
            const bool s2_use_sfpu = !tt::tt_metal::is_block_float(input_tensor.dtype()) && arch != tt::ARCH::QUASAR &&
                                     config.fp32_dest_acc_en;
            const auto s2_scaler_mode =
                ttnn::prim::derive_scaler_mode(split_math, partials.dtype(), tt::tt_metal::ReduceOpDim::H, s2_use_sfpu);
            const bool s2_post_mul = s2_scaler_mode == ttnn::prim::ScalerMode::PostMul;
            const float s2_scaler = s2_post_mul ? 1.0f : scaler;
            const float s2_mul = s2_post_mul ? scaler : 1.0f;

            // Stage 2: collapse the slice axis. TILE in defaults to TILE out.
            return ttnn::prim::reduce(
                partials,
                split_math,
                tt::tt_metal::ReduceOpDim::H,
                s2_scaler,
                output_mem_config,
                output_dtype.value_or(input_tensor.dtype()),
                config,
                sub_core_grids,
                /*negate=*/false,
                /*post_mul_scaler=*/s2_mul,
                s2_scaler_mode,
                /*row_major_w_dense_path=*/false,
                /*row_major_h_dense_path=*/true,
                /*use_sfpu_reduce=*/s2_use_sfpu,
                /*num_h_slices=*/1,
                /*output_layout=*/output_layout == tt::tt_metal::Layout::ROW_MAJOR ? tt::tt_metal::Layout::ROW_MAJOR
                                                                                   : tt::tt_metal::Layout::TILE);
        }
    }

    return ttnn::prim::reduce(
        prepared_input,
        prim_reduce_math,
        reduce_dim,
        reduce_scaler,
        output_mem_config,
        output_dtype.value_or(input_tensor.dtype()),
        config,
        sub_core_grids,
        negate,
        /*post_mul_scaler=*/post_mul,
        scaler_mode,
        /*row_major_w_dense_path=*/use_rm_dense_w,
        /*row_major_h_dense_path=*/use_rm_dense_h,
        /*use_sfpu_reduce=*/use_sfpu_reduce,
        /*num_h_slices=*/1,
        /*output_layout=*/use_rm_dense ? rm_dense_out_layout : tt::tt_metal::Layout::TILE);
}

}  // namespace ttnn::operations::reduction::generic::detail
