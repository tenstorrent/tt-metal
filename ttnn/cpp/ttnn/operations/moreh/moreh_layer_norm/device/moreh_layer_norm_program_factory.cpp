// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/moreh/moreh_layer_norm/device/moreh_layer_norm_tile_mean.hpp"
#include <algorithm>
#include <bit>
#include <string>
#include <vector>

#include "moreh_layer_norm_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::moreh::moreh_layer_norm {

inline uint32_t find_divisor_with_max_block_size(uint32_t val, uint32_t max_block_size) {
    uint32_t divisor{1};
    for (uint32_t current_divisor = max_block_size; current_divisor >= 1; current_divisor--) {
        if (val % current_divisor == 0) {
            divisor = current_divisor;
            break;
        }
    }
    return divisor;
}

ttnn::device_operation::ProgramArtifacts MorehLayerNormOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output_tensor) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input = tensor_args.input;
    const auto& gamma = tensor_args.gamma;
    const auto& beta = tensor_args.beta;

    const auto& mean_inp = tensor_args.mean;
    const auto& rstd_inp = tensor_args.rstd;

    const std::optional<const Tensor>& output = output_tensor.at(0);

    std::optional<Tensor> mean = std::nullopt;
    if (mean_inp.has_value()) {
        mean = output_tensor.at(1);
    }

    std::optional<Tensor> rstd = std::nullopt;
    if (rstd_inp.has_value()) {
        rstd = output_tensor.at(2);
    }

    auto normalized_dims = operation_attributes.normalized_dims;
    auto eps = operation_attributes.eps;

    auto compute_kernel_config =
        init_device_compute_kernel_config(input.device()->arch(), operation_attributes.compute_kernel_config);

    using namespace tt::constants;
    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    MeshDevice* device = input.device();

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto input_shape = input.padded_shape();
    const auto input_shape_without_padding = input.logical_shape();
    const auto input_rank = input_shape.rank();

    const bool is_lastdim_layer_norm = normalized_dims == 1;
    const bool is_groupnorm = false;

    auto num_inner = compute_inner(input_shape, normalized_dims);
    auto num_outer = compute_outer(input_shape, normalized_dims);

    const auto gamma_has_value = gamma.has_value();
    const auto beta_has_value = beta.has_value();
    const auto mean_has_value = mean.has_value();
    const auto rstd_has_value = rstd.has_value();

    const auto origin_H = input_shape_without_padding[-2];
    const auto origin_W = input_shape_without_padding[-1];

    uint32_t mean_rstd_height = 0;
    uint32_t mean_rstd_width = 0;

    if (mean_has_value || rstd_has_value) {
        const auto mean_rstd_shape_without_padding = mean_has_value ? mean->logical_shape() : rstd->logical_shape();
        mean_rstd_height = mean_rstd_shape_without_padding[-2];
        mean_rstd_width = mean_rstd_shape_without_padding[-1];
    }

    const bool do_mask_h = (origin_H % TILE_HEIGHT) != 0 && !is_lastdim_layer_norm;
    const auto mask_h = do_mask_h ? origin_H % TILE_HEIGHT : TILE_HEIGHT;

    const bool do_mask_w = (origin_W % TILE_WIDTH) != 0;
    const auto mask_w = do_mask_w ? origin_W % TILE_WIDTH : TILE_WIDTH;

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    auto grid = device->compute_with_storage_grid_size();
    const auto num_cores_y = grid.y;

    // core_group_2 works more.
    // If number of working cores is 108 and num_outer is 110,
    // core_group_2[(x=0, y=0), (x=0, y=1)] works for 2 rows. Others work for 1 row.
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_rows_per_core_group_1, num_rows_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(grid, num_outer);

    auto arch = input.device()->arch();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(arch, compute_kernel_config);

    // This could be inefficient.
    // If Wt is 65, the block_size will be 5. Then, the number of iteration is 13.
    // It can be 8 * 8 + 1, so the number of iterations is 9. It's more efficient.
    uint32_t MAX_BLOCK_SIZE = 4;
    if (fp32_dest_acc_en) {
        MAX_BLOCK_SIZE = 2;
    }
    const uint32_t block_size = find_divisor_with_max_block_size(num_inner, MAX_BLOCK_SIZE);

    ////////////////////////////////////////////////////////////////////////////
    //                         Resource names
    ////////////////////////////////////////////////////////////////////////////
    // Declared function-local: ttnn_op_moreh is a unity-build target, so an anonymous-namespace
    // constant here would merge with the same-named constant in every other moreh factory in the blob.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_G1{"compute_g1"};
    const KernelSpecName COMPUTE_G2{"compute_g2"};

    const DFBSpecName X{"x"};                    // input
    const DFBSpecName SCALER{"scaler"};          // scaler
    const DFBSpecName EPS{"eps"};                // epsilon
    const DFBSpecName GAMMA{"gamma"};            // gamma
    const DFBSpecName BETA{"beta"};              // beta
    const DFBSpecName MASK_H{"mask_h"};          // mask_h
    const DFBSpecName MASK_W{"mask_w"};          // mask_w
    const DFBSpecName SHIFT{"shift"};            // large algorithm only
    const DFBSpecName OUT{"out"};                // output
    const DFBSpecName MEAN{"mean"};              // mean
    const DFBSpecName RSTD{"rstd"};              // rstd
    const DFBSpecName EX{"ex"};                  // E[x]
    const DFBSpecName XMM{"xmm"};                // x - E[x]
    const DFBSpecName XMM2{"xmm2"};              // (x - E[x])^2
    const DFBSpecName XMM2SUM{"xmm2sum"};        // Sum[(x - E[x])^2]
    const DFBSpecName VAR{"var"};                // E[(x - E[x])^2] = Var[x]
    const DFBSpecName RECIP_STD{"recip_std"};    // 1.0/(sqrt(Var[x] + eps))
    const DFBSpecName GAMMA_BETA{"gamma_beta"};  // x * gamm + beta
    const DFBSpecName XSUM{"xsum"};              // Sum[x]
    const DFBSpecName ZERO{"zero"};              // zero tile

    const TensorParamName INPUT{"input"};
    const TensorParamName GAMMA_T{"gamma"};
    const TensorParamName BETA_T{"beta"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName MEAN_T{"mean"};
    const TensorParamName RSTD_T{"rstd"};

    ////////////////////////////////////////////////////////////////////////////
    //                         DataflowBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    uint32_t in0_t = num_inner;                                   // input
    const uint32_t in1_t = 1;                                     // scaler
    const uint32_t in2_t = 1;                                     // epsilon
    const uint32_t in3_t = gamma_has_value ? 2 * block_size : 0;  // gamma
    const uint32_t in4_t = beta_has_value ? 2 * block_size : 0;   // beta
    const uint32_t in5_t = do_mask_h ? 1 : 0;                     // mask_h
    const uint32_t in6_t = do_mask_w ? 1 : 0;                     // mask_w
    uint32_t in7_t = 0;

    const uint32_t out0_t = 2 * block_size;          // output
    const uint32_t out1_t = mean_has_value ? 1 : 0;  // mean
    const uint32_t out2_t = rstd_has_value ? 1 : 0;  // rstd

    const uint32_t im0_t = 1;                                                         // E[x]
    uint32_t im1_t = num_inner;                                                       // x - E[x]
    uint32_t im2_t = 1;                                                               // (x - E[x])^2
    const uint32_t im3_t = 1;                                                         // Sum[(x - E[x])^2]
    const uint32_t im4_t = 1;                                                         // E[(x - E[x])^2] = Var[x]
    const uint32_t im5_t = 1;                                                         // 1.0/(sqrt(Var[x] + eps))
    const uint32_t im6_t = (gamma_has_value || beta_has_value) ? 2 * block_size : 0;  // x * gamm + beta
    const uint32_t im7_t = 2;                                                         // Sum[x]
    const uint32_t im8_t = 1;

    const auto cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    const auto single_tile_size = tt::tile_size(cb_data_format);
    auto intermed_cb_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : cb_data_format;
    const auto intermed_single_tile_size = tt::tile_size(intermed_cb_format);

    const uint32_t dfb_usage =
        ((in0_t + in1_t + in2_t + in3_t + in4_t + in5_t + in6_t + out0_t + out1_t + out2_t) * single_tile_size) +
        ((im0_t + im1_t + im2_t + im3_t + im4_t + im5_t + im6_t + im7_t + im8_t) * intermed_single_tile_size);
    const uint32_t available_L1 =
        device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(HalMemType::L1);
    const bool use_large_algorithm = dfb_usage >= available_L1;

    if (use_large_algorithm) {
        log_info(tt::LogTest, "Large moreh_layer_norm algorithm is selected.");
        in0_t = 2 * block_size;
        im1_t = 2 * block_size;
        im2_t = 2 * block_size;
        in7_t = 1;
    } else {
        log_info(tt::LogTest, "Small moreh_layer_norm algorithm is selected.");
    }

    Group<DataflowBufferSpec> dfbs;

    auto push_dfb = [&](const DFBSpecName& name, uint32_t num_tiles, tt::DataFormat fmt) {
        if (num_tiles == 0) {
            // Preserve original behavior: skip zero-size buffers.
            return;
        }
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_size(fmt),
            .num_entries = num_tiles,
            .data_format_metadata = fmt,
        });
    };

    push_dfb(X, in0_t, cb_data_format);       // input
    push_dfb(SCALER, in1_t, cb_data_format);  // scaler
    push_dfb(EPS, in2_t, cb_data_format);     // epsilon
    push_dfb(GAMMA, in3_t, cb_data_format);   // gamma
    push_dfb(BETA, in4_t, cb_data_format);    // beta
    push_dfb(MASK_H, in5_t, cb_data_format);  // mask_h
    push_dfb(MASK_W, in6_t, cb_data_format);  // mask_w
    push_dfb(SHIFT, in7_t, cb_data_format);
    push_dfb(OUT, out0_t, cb_data_format);            // output
    push_dfb(MEAN, out1_t, cb_data_format);           // mean
    push_dfb(RSTD, out2_t, cb_data_format);           // rstd
    push_dfb(EX, im0_t, intermed_cb_format);          // E[x]
    push_dfb(XMM, im1_t, intermed_cb_format);         // x - E[x]
    push_dfb(XMM2, im2_t, intermed_cb_format);        // (x - E[x])^2
    push_dfb(XMM2SUM, im3_t, intermed_cb_format);     // Sum[(x - E[x])^2]
    push_dfb(VAR, im4_t, intermed_cb_format);         // E[(x - E[x])^2] = Var[x]
    push_dfb(RECIP_STD, im5_t, intermed_cb_format);   // 1.0/(sqrt(Var[x] + eps))
    push_dfb(GAMMA_BETA, im6_t, intermed_cb_format);  // y * gamm + beta
    push_dfb(XSUM, im7_t, intermed_cb_format);        // Sum[x]
    push_dfb(ZERO, im8_t, intermed_cb_format);        // zero tile

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // gamma / beta / mask_h / mask_w / mean / rstd each select whether a resource is bound, so they
    // reach the kernels as preprocessor defines: an unbound name does not exist in the generated header.
    KernelSpec::CompilerOptions::Defines reader_defines{};
    KernelSpec::CompilerOptions::Defines writer_defines{};
    KernelSpec::CompilerOptions::Defines compute_defines{
        {"REDUCE_OP", "PoolType::AVG"},
    };
    if (gamma_has_value) {
        reader_defines["GAMMA_HAS_VALUE"] = "1";
        compute_defines["GAMMA_HAS_VALUE"] = "1";
    }
    if (beta_has_value) {
        reader_defines["BETA_HAS_VALUE"] = "1";
        compute_defines["BETA_HAS_VALUE"] = "1";
    }
    if (do_mask_h) {
        reader_defines["DO_MASK_H"] = "1";
        compute_defines["DO_MASK_H"] = "1";
    }
    if (do_mask_w) {
        reader_defines["DO_MASK_W"] = "1";
        compute_defines["DO_MASK_W"] = "1";
    }
    if (mean_has_value) {
        writer_defines["MEAN_HAS_VALUE"] = "1";
        compute_defines["MEAN_HAS_VALUE"] = "1";
    }
    if (rstd_has_value) {
        writer_defines["RSTD_HAS_VALUE"] = "1";
        compute_defines["RSTD_HAS_VALUE"] = "1";
    }
    if (is_lastdim_layer_norm) {
        compute_defines["REDUCE_DIM"] = "ReduceDim::REDUCE_ROW";
    } else {
        compute_defines["REDUCE_DIM"] = "ReduceDim::REDUCE_SCALAR";
    }
    if (fp32_dest_acc_en) {
        reader_defines["FP32_DEST_ACC_EN"] = "1";
        compute_defines["FP32_DEST_ACC_EN"] = "1";
    }

    const auto* const reader_kernel_file =
        use_large_algorithm
            ? "ttnn/cpp/ttnn/operations/moreh/moreh_layer_norm/device/kernels/reader_moreh_layer_norm_large.cpp"
            : "ttnn/cpp/ttnn/operations/moreh/moreh_layer_norm/device/kernels/reader_moreh_layer_norm_small.cpp";
    const auto* const writer_kernel_file =
        "ttnn/cpp/ttnn/operations/moreh/moreh_layer_norm/device/kernels/writer_moreh_layer_norm.cpp";

    Group<DFBBinding> reader_dfb_bindings{
        DFBBinding{.dfb_spec_name = X, .accessor_name = "x", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = SCALER, .accessor_name = "scaler", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = EPS, .accessor_name = "eps", .endpoint_type = DFBEndpointType::PRODUCER},
    };
    Group<TensorBinding> reader_tensor_bindings{
        TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
    };
    if (gamma_has_value) {
        reader_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = GAMMA, .accessor_name = "gamma", .endpoint_type = DFBEndpointType::PRODUCER});
        reader_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = GAMMA_T, .accessor_name = "gamma"});
    }
    if (beta_has_value) {
        reader_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = BETA, .accessor_name = "beta", .endpoint_type = DFBEndpointType::PRODUCER});
        reader_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = BETA_T, .accessor_name = "beta"});
    }
    if (do_mask_h) {
        reader_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = MASK_H, .accessor_name = "mask_h", .endpoint_type = DFBEndpointType::PRODUCER});
    }
    if (do_mask_w) {
        reader_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = MASK_W, .accessor_name = "mask_w", .endpoint_type = DFBEndpointType::PRODUCER});
    }

    KernelSpec reader{
        .unique_id = READER,
        .source = reader_kernel_file,
        .compiler_options = {.defines = reader_defines},
        .dfb_bindings = reader_dfb_bindings,
        .tensor_bindings = reader_tensor_bindings,
        .compile_time_args = {{"block_size", block_size}},
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"num_rows_per_core", "num_inner", "tile_offset", "scaler", "eps", "mask_h", "mask_w"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    Group<DFBBinding> writer_dfb_bindings{
        DFBBinding{.dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER},
    };
    Group<TensorBinding> writer_tensor_bindings{
        TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
    };
    if (mean_has_value) {
        writer_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = MEAN, .accessor_name = "mean", .endpoint_type = DFBEndpointType::CONSUMER});
        writer_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = MEAN_T, .accessor_name = "mean"});
    }
    if (rstd_has_value) {
        writer_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = RSTD, .accessor_name = "rstd", .endpoint_type = DFBEndpointType::CONSUMER});
        writer_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = RSTD_T, .accessor_name = "rstd"});
    }

    KernelSpec writer{
        .unique_id = WRITER,
        .source = writer_kernel_file,
        .compiler_options = {.defines = writer_defines},
        .dfb_bindings = writer_dfb_bindings,
        .tensor_bindings = writer_tensor_bindings,
        .compile_time_args = {{"block_size", block_size}},
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"num_rows_per_core",
                     "num_inner",
                     "tile_offset",
                     "mean_rstd_height",
                     "mean_rstd_width",
                     "normalized_dims"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // The _metal2 forks: moreh_group_norm binds the legacy compute kernels by file path.
    const auto* const compute_kernel_file =
        use_large_algorithm
            ? "ttnn/cpp/ttnn/operations/moreh/moreh_layer_norm/device/kernels/moreh_layer_norm_large_kernel_metal2.cpp"
            : "ttnn/cpp/ttnn/operations/moreh/moreh_layer_norm/device/kernels/moreh_layer_norm_small_kernel_metal2.cpp";

    Group<DFBBinding> compute_dfb_bindings{
        DFBBinding{.dfb_spec_name = X, .accessor_name = "x", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = SCALER, .accessor_name = "scaler", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = EPS, .accessor_name = "eps", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER},
        // Compute-only intermediates: one toucher, so the compute kernel is bound as both endpoints.
        DFBBinding{.dfb_spec_name = EX, .accessor_name = "ex", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = EX, .accessor_name = "ex", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = XMM, .accessor_name = "xmm", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = XMM, .accessor_name = "xmm", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = XMM2, .accessor_name = "xmm2", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = XMM2, .accessor_name = "xmm2", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = XMM2SUM, .accessor_name = "xmm2sum", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = XMM2SUM, .accessor_name = "xmm2sum", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = VAR, .accessor_name = "var", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = VAR, .accessor_name = "var", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = RECIP_STD, .accessor_name = "recip_std", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = RECIP_STD, .accessor_name = "recip_std", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = XSUM, .accessor_name = "xsum", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = XSUM, .accessor_name = "xsum", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = ZERO, .accessor_name = "zero", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = ZERO, .accessor_name = "zero", .endpoint_type = DFBEndpointType::CONSUMER},
    };
    if (use_large_algorithm) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = SHIFT, .accessor_name = "shift", .endpoint_type = DFBEndpointType::PRODUCER});
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = SHIFT, .accessor_name = "shift", .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (gamma_has_value) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = GAMMA, .accessor_name = "gamma", .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (beta_has_value) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = BETA, .accessor_name = "beta", .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (do_mask_h) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = MASK_H, .accessor_name = "mask_h", .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (do_mask_w) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = MASK_W, .accessor_name = "mask_w", .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (mean_has_value) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = MEAN, .accessor_name = "mean", .endpoint_type = DFBEndpointType::PRODUCER});
    }
    if (rstd_has_value) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = RSTD, .accessor_name = "rstd", .endpoint_type = DFBEndpointType::PRODUCER});
    }
    if (gamma_has_value || beta_has_value) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = GAMMA_BETA, .accessor_name = "gamma_beta", .endpoint_type = DFBEndpointType::PRODUCER});
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = GAMMA_BETA, .accessor_name = "gamma_beta", .endpoint_type = DFBEndpointType::CONSUMER});
    }

    float scaler_f = 0.0f;
    if (normalized_dims == 1) {
        scaler_f = 1.0f / static_cast<float>(origin_W);
    } else {
        uint32_t reduce_size = 1;
        for (uint32_t i = input_rank - normalized_dims; i < input_rank; i++) {
            auto size = input_shape_without_padding[i];
            reduce_size *= size;
        }

        scaler_f = 1.0f / std::sqrt(static_cast<float>(reduce_size));
    }
    const uint32_t tile_mean_bits = tile_mean_factor_bits(scaler_f, is_lastdim_layer_norm, origin_H, origin_W);

    auto compute_hw = ttnn::to_compute_hardware_config(compute_kernel_config);
    // Metal 2.0 requires an explicit unpack mode for every Float32 buffer a compute kernel consumes
    // while the Dest register is 32-bit; the descriptor factory set no unpack_to_dest_mode at all, so
    // every entry here reproduces that default (unpack into SrcA/B).
    if (compute_hw.enable_32_bit_dest) {
        auto& modes = compute_hw.unpack_modes;
        for (const auto& dfb : dfbs) {
            const bool consumed_by_compute =
                std::any_of(compute_dfb_bindings.begin(), compute_dfb_bindings.end(), [&](const DFBBinding& binding) {
                    return binding.dfb_spec_name == dfb.unique_id && binding.endpoint_type == DFBEndpointType::CONSUMER;
                });
            if (consumed_by_compute && dfb.data_format_metadata == tt::DataFormat::Float32) {
                modes.emplace(dfb.unique_id, tt::tt_metal::UnpackMode::UnpackToSrc);
            }
        }
    }

    auto make_compute = [&](const KernelSpecName& unique_id, uint32_t num_rows_per_core) {
        return KernelSpec{
            .unique_id = unique_id,
            .source = compute_kernel_file,
            // Legacy ComputeConfig defaults opt_level to O3, Metal 2.0's type-agnostic
            // CompilerOptions to O2; state it so the compute kernels keep their level.
            .compiler_options = {.defines = compute_defines, .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings = compute_dfb_bindings,
            .compile_time_args =
                {
                    {"num_rows_per_core", num_rows_per_core},
                    {"origin_H", origin_H},
                    {"origin_W", origin_W},
                    {"num_inner", num_inner},
                    {"block_size", block_size},
                    {"gamma_has_value", static_cast<uint32_t>(gamma_has_value)},
                    {"beta_has_value", static_cast<uint32_t>(beta_has_value)},
                    {"mean_has_value", static_cast<uint32_t>(mean_has_value)},
                    {"rstd_has_value", static_cast<uint32_t>(rstd_has_value)},
                    {"is_lastdim_layernorm", static_cast<uint32_t>(is_lastdim_layer_norm)},
                    {"is_groupnorm", static_cast<uint32_t>(is_groupnorm)},
                    {"tile_mean_bits", tile_mean_bits},
                },
            .hw_config = compute_hw,
        };
    };

    const bool has_core_group_2 = !core_group_2.ranges().empty();

    Group<KernelSpec> kernels{reader, writer, make_compute(COMPUTE_G1, num_rows_per_core_group_1)};
    if (has_core_group_2) {
        kernels.push_back(make_compute(COMPUTE_G2, num_rows_per_core_group_2));
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Tensor parameters
    ////////////////////////////////////////////////////////////////////////////
    Group<TensorParameter> tensor_parameters{
        TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output->tensor_spec()},
    };
    if (gamma_has_value) {
        tensor_parameters.push_back(TensorParameter{.unique_id = GAMMA_T, .spec = gamma->tensor_spec()});
    }
    if (beta_has_value) {
        tensor_parameters.push_back(TensorParameter{.unique_id = BETA_T, .spec = beta->tensor_spec()});
    }
    if (mean_has_value) {
        tensor_parameters.push_back(TensorParameter{.unique_id = MEAN_T, .spec = mean->tensor_spec()});
    }
    if (rstd_has_value) {
        tensor_parameters.push_back(TensorParameter{.unique_id = RSTD_T, .spec = rstd->tensor_spec()});
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Work units
    ////////////////////////////////////////////////////////////////////////////
    Group<WorkUnitSpec> work_units{
        WorkUnitSpec{.name = "wu_g1", .kernels = {READER, WRITER, COMPUTE_G1}, .target_nodes = core_group_1},
    };
    if (has_core_group_2) {
        work_units.push_back(
            WorkUnitSpec{.name = "wu_g2", .kernels = {READER, WRITER, COMPUTE_G2}, .target_nodes = core_group_2});
    }

    ProgramSpec spec{
        .name = "moreh_layer_norm",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dfbs),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t scaler_u = std::bit_cast<uint32_t>(scaler_f);

    const uint32_t e_u = std::bit_cast<uint32_t>(eps);  // epsilon

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    for (uint32_t i = 0, tile_offset = 0; i < num_cores; ++i) {
        NodeCoord core = {i / num_cores_y, i % num_cores_y};

        uint32_t num_rows_per_core;
        if (core_group_1.contains(core)) {
            num_rows_per_core = num_rows_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_rows_per_core = num_rows_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges.");
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_rows_per_core", num_rows_per_core},
             {"num_inner", num_inner},
             {"tile_offset", tile_offset},
             {"scaler", scaler_u},
             {"eps", e_u},
             {"mask_h", mask_h},
             {"mask_w", mask_w}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_rows_per_core", num_rows_per_core},
             {"num_inner", num_inner},
             {"tile_offset", tile_offset},
             {"mean_rstd_height", mean_rstd_height},
             {"mean_rstd_width", mean_rstd_width},
             {"normalized_dims", normalized_dims}});

        tile_offset += num_rows_per_core * num_inner;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input.mesh_tensor()},
        {OUTPUT, output->mesh_tensor()},
    };
    if (gamma_has_value) {
        run_args.tensor_args.emplace(GAMMA_T, gamma->mesh_tensor());
    }
    if (beta_has_value) {
        run_args.tensor_args.emplace(BETA_T, beta->mesh_tensor());
    }
    if (mean_has_value) {
        run_args.tensor_args.emplace(MEAN_T, mean->mesh_tensor());
    }
    if (rstd_has_value) {
        run_args.tensor_args.emplace(RSTD_T, rstd->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::moreh::moreh_layer_norm
