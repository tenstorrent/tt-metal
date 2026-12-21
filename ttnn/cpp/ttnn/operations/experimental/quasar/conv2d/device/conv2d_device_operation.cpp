// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/device/conv2d_device_operation.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/conv2d_op_sharded_program_factory.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/conv2d_op_width_sharded_program_factory.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <utility>
#include <tt-metalium/utils/math.hpp>

#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>

#include <tt-metalium/utils/work_split.hpp>
#include "tt-metalium/vocabulary/shape.hpp"
#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/cb_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include "ttnn/operations/sliding_window/sliding_window.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::prim::qsr {

using ttnn::operations::conv::calculate_output_image_size;

Conv2dDeviceOperation::program_factory_t Conv2dDeviceOperation::select_program_factory(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    if (tensor_args.a.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
        // Use width sharded implementation
        return Conv2dWidthShardedProgramFactory{};
    }  // Use regular sharded implementation
    return Conv2dShardedProgramFactory{};
}

tt::tt_metal::TensorSpec Conv2dDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // OPTION B — PROGRAM A (tilize-only). When TT_METAL_QSR_CONV_SPLIT_PROGRAM is set on the height-sharded
    // path, the conv op runs only gather+tilize and OUTPUTS the tilized activations (Program B / matmul is
    // chained at the host level later). The output tensor is the per-core tilized activation shard:
    // [per_core_out_matrix_height_ntile*32 rows, FULL_K*32 cols], height-sharded TILE, where FULL_K = the whole
    // im2col contraction dim = in_ch*kh*kw/32 = act_block_w_ntiles * filter_h (act_block_w_ntiles is only ONE
    // window row = in_ch*kw/32; on Quasar full_inner_dim does NOT collapse K into act_block_w). This matches the
    // prepared weights' K-height [full_K, N] so Program B's plain matmul works, and matches the OUT DFB the
    // factory sizes for the split path (num_entries = M * full_K tiles).
    // Tilize-only detection MUST match the factory's split_program_tilize_only gate, which keys on the INPUT
    // activation's layout (a.memory_config().memory_layout() == HEIGHT_SHARDED, conv2d_op_sharded_program_
    // factory.cpp:331), NOT the op's OUTPUT memory_config. In the DRAM-sliced path the per-slice op's output
    // config is interleaved (the slice is slice_written to DRAM), so gating on args.memory_config here
    // mis-detected tilize-only and sized the output as the conv result [M,N] while the factory tilized
    // [M,full_K] -> the borrowed-OUT reserve_back(M*full_K) exceeded its M*N capacity (RBFAIL #48552). Key on
    // the INPUT, and emit the tilized-activation output as HEIGHT_SHARDED L1 on the input's grid (the tilized
    // act lives on the same cores as the gather, and feeds Program B's matmul).
    // [#48552 Stage2] Block-sharded convs ALSO run the tilize-only Program A and must emit the tilized
    // activation [M, full_K], NOT the normal conv result [M, N] (else Program B's matmul sees a_width = N =
    // 256 instead of full_K = 2304). The tilized activation needs FULL K per core (the matmul contracts full K
    // in one block), which means it stays HEIGHT_SHARDED [M, full_K] even for block-sharded convs -- the
    // block-sharding N-split lives only in Program B's weights [K, N/cols]. So emit the SAME height-sharded
    // tilized output regardless of the input's height/block layout.
    // [#48552 Stage2 REVERTED] Block-sharded convs process K in >1 block (in0_num_blocks_w=2 -> K/Cin split &
    // reduced across grid columns), so they CANNOT use the single-K-block split (which dodges the Quasar matmul
    // K-accumulate). The factory's split_program_tilize_only correctly refuses them; emitting the [M,full_K]
    // tilized shape here for block-sharded created a spec-vs-fused-Program-A mismatch -> TILE_COUNTERS. Keep
    // this HEIGHT_SHARDED-only; block-sharded falls back to the fused conv.
    // full_inner_dim is part of the gate because only a single-K-block conv runs Program A: it must match the
    // factory's split_program_tilize_only and conv2d.cpp's split_program_active, or the op returns the [M, full_K]
    // tilized width for a conv that ran fused (or Program B never runs).
    const auto& in_mem = tensor_args.a.memory_config();
    if (((std::getenv("TT_METAL_QSR_CONV_SPLIT_PROGRAM") != nullptr) ||
         (std::getenv("TT_METAL_QSR_CONV_UNPACK_TILIZE") != nullptr)) &&
        args.full_inner_dim && in_mem.is_sharded() && in_mem.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
        const uint32_t m_ntiles = args.parallelization_config.per_core_out_matrix_height_ntile;
        // FULL im2col K, in tiles = the PREPARED weights' K-height (b.padded_shape()[2] / TILE_HEIGHT). This is
        // EXACTLY what the factory uses for full_k_ntiles (weight_matrix_height / TILE_HEIGHT), so the output
        // tensor width and the factory OUT DFB always agree, on every arch and channel alignment. The old
        // `act_block_w_ntiles * filter_h` over-counted 4x on WH/BH (there act_block_w is ALREADY the full K),
        // sizing this tilized-activation output 4x too wide; and sliding_window_config.channels is 0 here.
        const uint32_t k_ntiles = tensor_args.b.padded_shape()[2] / tt::constants::TILE_HEIGHT;
        const uint32_t num_cores_nhw = args.parallelization_config.num_cores_nhw;
        const uint32_t padded_w = num_cores_nhw * m_ntiles * tt::constants::TILE_HEIGHT;
        const uint32_t padded_c = k_ntiles * tt::constants::TILE_WIDTH;
        ttnn::Shape tilized_shape({1, 1, padded_w, padded_c});
        // QSR OUT headroom REMOVED (red herring; see the fused branch below): the borrowed-output exact-fill it
        // guarded against doesn't actually stall (DFB reserve waits for free >= n; the last block has free == n),
        // and the +1 shard row broke the strict emulator sharded readback. Shard = exact M x full_K.
        std::array<uint32_t, 2> shard_shape = {
            m_ntiles * tt::constants::TILE_HEIGHT, k_ntiles * tt::constants::TILE_WIDTH};
        // [#48552 Stage2] For a BLOCK_SHARDED conv, Program B's 2D matmul requires in0 (this tilized activation)
        // on a SINGLE COLUMN of the grid (matmul_device_operation.cpp:1572 start.x==end.x); it then mcasts in0
        // across the N-split columns. in0 needs FULL K per core regardless, so place it HEIGHT_SHARDED on
        // column 0 with num_cores_nhw rows (= the M split), NOT the full 2D grid. Height-sharded convs keep
        // their existing grid.
        tt::tt_metal::CoreRangeSet shard_grid;
        if (in_mem.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED) {
            const auto bbox = in_mem.shard_spec().value().grid.bounding_box();
            shard_grid = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(
                bbox.start_coord, CoreCoord(bbox.start_coord.x, bbox.start_coord.y + num_cores_nhw - 1)));
        } else {
            shard_grid = in_mem.shard_spec().value().grid;
        }
        auto shard_spec = tt::tt_metal::ShardSpec{shard_grid, shard_shape, in_mem.shard_spec().value().orientation};
        auto mem_config =
            tt::tt_metal::MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard_spec);
        return tt::tt_metal::TensorSpec(
            tilized_shape,
            tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                args.dtype,
                tt::tt_metal::PageConfig(Layout::TILE),
                mem_config,
                tt::tt_metal::Alignment({tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH})));
    }

    const auto& input_tensor_a_shape = args.input_tensor_shape;
    uint32_t batch_size = input_tensor_a_shape[0];

    auto sliding_window_output_shape = args.sliding_window_config.get_output_shape();
    uint32_t conv_output_h = sliding_window_output_shape[1];
    uint32_t conv_output_w = sliding_window_output_shape[2];

    // Tiled output shape is padded shape. Padded to tile shape.
    auto shape_w = batch_size * conv_output_h * conv_output_w;
    auto shape_c = args.output_channels;
    auto padded_shape_w = args.parallelization_config.num_cores_nhw *
                          args.parallelization_config.per_core_out_matrix_height_ntile * tt::constants::TILE_HEIGHT;
    auto padded_shape_c = tt::round_up(args.output_channels, tt::constants::TILE_WIDTH);
    ttnn::Shape output_shape({1, 1, shape_w, shape_c});
    ttnn::Shape padded_output_shape({1, 1, padded_shape_w, padded_shape_c});

    auto output_layout = args.untilize_out ? Layout::ROW_MAJOR : Layout::TILE;
    if (args.memory_config.is_sharded()) {
        // QSR OUT headroom REMOVED (was a red herring): it added +1 tile-row per-core to the borrowed OUT shard
        // to dodge a presumed borrowed-output exact-fill stall. But the DFB credit math shows no such stall —
        // reserve_back waits for free >= n and the LAST block sees free == n (free = capacity - posted), so it
        // passes; WH/BH's identically-structured conv OUT needs no headroom for the same reason. The real stalls
        // were the DEST-dvalid race (fixed via set_up_dest_dvalid_per_thread) and the trailing unpacker pop. The
        // +1 shard row also broke the strict emulator sharded readback (per-core pad doesn't tile the logical
        // output when per_core_M is small -> tile_read_bytes 80 vs 81; masked on craq-sim). Shard = exact.
        std::array<uint32_t, 2> shard_shape = {
            args.parallelization_config.per_core_out_matrix_height_ntile * tt::constants::TILE_HEIGHT,
            args.parallelization_config.per_core_out_matrix_width_ntile * tt::constants::TILE_WIDTH};
        auto shard_grid = args.memory_config.shard_spec().value().grid;
        auto shard_spec =
            tt::tt_metal::ShardSpec{shard_grid, shard_shape, args.memory_config.shard_spec().value().orientation};
        auto mem_config = tt::tt_metal::MemoryConfig(
            args.memory_config.memory_layout(), args.memory_config.buffer_type(), shard_spec);
        return tt::tt_metal::TensorSpec(
            output_shape,
            tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                args.dtype,
                tt::tt_metal::PageConfig(output_layout),
                mem_config,
                tt::tt_metal::Alignment(
                    {tt::constants::TILE_HEIGHT,
                     tt::constants::TILE_WIDTH})  // Conv2D always outputs in tile multiples, even if output layout is
                                                  // Row Major.
                ));
    }
    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            args.dtype,
            tt::tt_metal::PageConfig(output_layout),
            args.memory_config,
            output_shape,
            padded_output_shape));
}

Tensor Conv2dDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.a.device());
}

void Conv2dDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.a;
    const auto& input_tensor_b = tensor_args.b;
    TT_FATAL(input_tensor_a.memory_config().is_sharded(), "Activation tensor should be sharded.");
    TT_FATAL(!input_tensor_b.memory_config().is_sharded(), "Weights tensor should not be sharded.");
    if (args.untilize_out) {
        TT_FATAL(
            (args.dtype == DataType::BFLOAT16) || (args.dtype == DataType::FLOAT32),
            "Untilize output requires BFLOAT16 or FLOAT32 data type but got {}",
            args.dtype);
    }
    // MX (OCP microscaling). The activation reaches this op row-major (halo output, BFLOAT16 / FLOAT32), the weights
    // and the bias are unpacked from MX to Float16_b, and an MX output is packed from Float16_b / Float32
    // intermediates (the factories retarget ACT_TILIZED / MATMUL_PARTIALS). MXFP4 weights are rejected: the matmul
    // unpacks MXFP4 as the 2x-packed src format, which needs both operands in MXFP4 (the activation never is) and an
    // mm_uninit before the partials reload / bias add / next tilize, which the conv kernel does not issue.
    TT_FATAL(
        input_tensor_b.dtype() != DataType::MXFP4,
        "Quasar conv2d does not support MXFP4 weights (the matmul's 2x-packed MXFP4 src format needs both operands in "
        "MXFP4 and the activation is {}); use another MX format or BFLOAT16 weights",
        input_tensor_a.dtype());
    TT_FATAL(
        !tensor_args.bias.has_value() || tensor_args.bias->dtype() != DataType::MXFP4,
        "Quasar conv2d does not support an MXFP4 bias; use another MX format or a BFLOAT16 bias");
    TT_FATAL(
        !tt::tt_metal::is_mx(args.dtype) || (std::getenv("TT_METAL_QSR_CONV_SPLIT_PROGRAM") == nullptr &&
                                             std::getenv("TT_METAL_QSR_CONV_UNPACK_TILIZE") == nullptr),
        "Quasar conv2d: the split-program paths do not support an MX output ({}): the first program emits the tilized "
        "activation in the output format",
        args.dtype);
    // OPTION B / Program A (TT_METAL_QSR_CONV_SPLIT_PROGRAM): the op output is the tilized activation
    // (width = act_block_w_ntiles = K), NOT the conv output (width = per_core_out_matrix_width_ntile = N),
    // so the N-width / out_subblock checks below do not apply. Skip them for the split-program path.
    if (args.memory_config.is_sharded() && std::getenv("TT_METAL_QSR_CONV_SPLIT_PROGRAM") == nullptr &&
        std::getenv("TT_METAL_QSR_CONV_UNPACK_TILIZE") == nullptr) {
        uint32_t per_core_out_matrix_width_ntiles = args.parallelization_config.per_core_out_matrix_width_ntile;
        uint32_t out_width_ntiles =
            compute_output_specs(args, tensor_args).padded_shape()[-1] / tt::constants::TILE_WIDTH;
        if (args.memory_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
            TT_FATAL(
                per_core_out_matrix_width_ntiles == out_width_ntiles,
                "Per-core output matrix width in tiles ({}) must equal output width in tiles ({}) for height sharded "
                "layout",
                per_core_out_matrix_width_ntiles,
                out_width_ntiles);
            TT_FATAL(
                args.block_config.out_subblock_w_ntiles == out_width_ntiles ||
                    args.block_config.out_subblock_h_ntiles == 1,
                "Error");
        } else if (args.memory_config.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED) {
            // For block sharded, out_width per core is shard width, and this is split along row
            // TODO: We should clean this up and relax constraints on out_subblock h and w
            if (args.memory_config.shard_spec().value().orientation == ShardOrientation::COL_MAJOR) {
                out_width_ntiles = tt::div_up(out_width_ntiles, args.parallelization_config.grid_size.y);
            } else {
                out_width_ntiles = tt::div_up(out_width_ntiles, args.parallelization_config.grid_size.x);
            }
            TT_FATAL(
                args.block_config.out_subblock_w_ntiles == out_width_ntiles ||
                    args.block_config.out_subblock_h_ntiles == 1,
                "Error");
        } else {
            TT_FATAL(
                args.block_config.out_subblock_w_ntiles == per_core_out_matrix_width_ntiles ||
                    args.block_config.out_subblock_h_ntiles == 1,
                "Error");
        }
    }
}

tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor> Conv2dDeviceOperation::create_op_performance_model(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output_tensor) {
    const auto& input_tensor_a_shape = args.input_tensor_shape;
    uint32_t batch_size = input_tensor_a_shape[0];
    uint32_t conv_activation_h = input_tensor_a_shape[1];
    uint32_t conv_activation_w = input_tensor_a_shape[2];
    uint32_t conv_activation_c = input_tensor_a_shape[3];
    uint32_t filter_h = (uint32_t)args.sliding_window_config.window_hw.first;   // filter_h
    uint32_t filter_w = (uint32_t)args.sliding_window_config.window_hw.second;  // filter_W
    uint32_t stride_h = (uint32_t)args.sliding_window_config.stride_hw.first;
    uint32_t stride_w = (uint32_t)args.sliding_window_config.stride_hw.second;
    uint32_t dilation_h = (uint32_t)args.sliding_window_config.dilation_hw.first;
    uint32_t dilation_w = (uint32_t)args.sliding_window_config.dilation_hw.second;

    const CoreCoord compute_grid = output_tensor.device()->compute_with_storage_grid_size();
    const int num_cores = compute_grid.x * compute_grid.y;
    // The Wormhole/Blackhole matrix engine performs 8x16 x 16x16 = 8x16 in a single cycle.
    // This is 2*8*16*16 = 4096 muladds in a single cycle.
    constexpr int tensix_mul_adds_per_cycle_lofi = 4096;

    // Calculate output dimensions: relevant for window/stride based OPs (conv, maxpool, downsample)
    auto [output_height, output_width] = calculate_output_image_size(
        {conv_activation_h, conv_activation_w},
        {filter_h, filter_w},
        {stride_h, stride_w},
        args.sliding_window_config.padding,
        {dilation_h, dilation_w});

    // Calculate number of mul/add operations
    // TODO: add bias modeling
    int64_t num_mul_adds_per_elem = conv_activation_c * filter_h * filter_w * 2;  // 1 multiply and 1 add per element
    int64_t num_mul_adds = num_mul_adds_per_elem * output_height * output_width * args.output_channels * batch_size;

    int ideal_dev_clock_cycles = std::ceil(
        ((float)num_mul_adds / (float)(num_cores * tensix_mul_adds_per_cycle_lofi)) *
        (float)tt::tt_metal::operation::OpPerformanceModel::fidelity_multiplier(
            get_math_fidelity(args.compute_kernel_config)));

    Tensors input_tensors = {tensor_args.a, tensor_args.b};
    if (tensor_args.bias.has_value()) {
        input_tensors.push_back(tensor_args.bias.value());
    }
    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        input_tensors, output_tensor, ideal_dev_clock_cycles);

#if 0
    log_info(tt::LogOp, "Conv2d PerfModel:");
    log_info(tt::LogOp, "\t Batch: {}", batch_size);
    log_info(tt::LogOp, "\t In (H, W, C): ({}, {}, {})", conv_activation_h, conv_activation_w, conv_activation_c);
    log_info(tt::LogOp, "\t Filter (H, W): ({}, {})", filter_h, filter_w);
    log_info(tt::LogOp, "\t Filter Stride (H, W): ({}, {})", stride_h, stride_w);
    log_info(tt::LogOp, "\t Pad (H, W): ({}, {})", pad_h, pad_w);
    log_info(tt::LogOp, "\t Out (H, W, C): ({}, {}, {})", output_height, output_width, this->output_channels);
    log_info(tt::LogOp, "\t ideal_dev_clock_cycles: {}", ideal_dev_clock_cycles);
#endif

    return result;
}

Tensor conv2d(
    const Tensor& a,
    const Tensor& b,
    const std::optional<const Tensor>& bias,
    const ttnn::operations::sliding_window::SlidingWindowConfig& sliding_window_config,
    uint32_t output_channels,
    uint32_t groups,
    bool untilize_out,
    const std::optional<ttnn::operations::unary::UnaryWithParam>& activation,
    const Conv2dParallelizationConfig& parallelization_config,
    const Conv2dBlockConfig& block_config,
    const tt::tt_metal::MemoryConfig& memory_config,
    tt::tt_metal::DataType dtype,
    std::array<std::uint32_t, 4> input_tensor_shape,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
    bool enable_act_double_buffer,
    bool enable_weights_double_buffer,
    bool full_inner_dim,
    bool enable_activation_reuse,
    bool config_tensors_in_dram,
    std::optional<bool> force_split_reader) {
    using OperationType = Conv2dDeviceOperation;

    TT_FATAL(b.layout() == Layout::TILE, "Weights should be in TILE layout.");

    auto operation_attributes = OperationType::operation_attributes_t{
        .sliding_window_config = sliding_window_config,
        .output_channels = output_channels,
        .groups = groups,
        .untilize_out = untilize_out,
        .has_bias = bias.has_value(),
        .activation = activation,
        .parallelization_config = parallelization_config,
        .block_config = block_config,
        .memory_config = memory_config,
        .dtype = dtype,
        .input_tensor_shape = input_tensor_shape,
        .compute_kernel_config = compute_kernel_config,
        .enable_act_double_buffer = enable_act_double_buffer,
        .enable_weights_double_buffer = enable_weights_double_buffer,
        .full_inner_dim = full_inner_dim,
        .enable_activation_reuse = enable_activation_reuse,
        .config_tensors_in_dram = config_tensors_in_dram,
        .force_split_reader = force_split_reader,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .a = a,
        .b = b,
        .bias = bias,
    };

    auto* device = a.device();

    operation_attributes.pre_op_l1_allocation_size_bytes =
        device->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes;

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim::qsr
