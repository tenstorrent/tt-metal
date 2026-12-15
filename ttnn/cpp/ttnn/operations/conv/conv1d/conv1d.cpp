// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/conv/conv1d/conv1d.hpp"

#include <array>
#include <bit>
#include <tuple>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/conv/conv_types.hpp"
#include "ttnn/operations/conv/conv2d/conv2d.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

Conv1dResult conv1d(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_length,
    uint32_t kernel_size,
    uint32_t stride,
    std::variant<std::array<uint32_t, 2>, uint32_t> padding,
    uint32_t dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv1dConfig>& conv_config,
    const std::optional<const DeviceComputeKernelConfig>& compute_config,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv1dSliceConfig>& slice_config,
    bool return_output_dim,
    bool return_weights_and_bias) {
    // reshape input tensor to 4D, if it is not already
    const ttnn::Tensor& input_tensor_4d =
        (input_tensor.logical_shape().rank() < 4)
            ? ttnn::reshape(input_tensor, Shape({batch_size, 1, input_length, in_channels}))
            : input_tensor;

    // Reinterpret the 3D conv1d weight [out_channels, in_channels/groups, kernel_size] as 4D
    // [.., 1, kernel_size], matching the [N, 1, input_length, C] input reshape and the {1, kernel_size}
    // kernel. conv2d's weight prep does this for the L1 path, but the DRAM slicing auto-shard path reads
    // weight.logical_shape()[3] (the kernel width) before weights are prepared, so it must be 4D up front.
    const ttnn::Tensor& weight_tensor_4d = (weight_tensor.logical_shape().rank() == 3)
                                               ? ttnn::reshape(
                                                     weight_tensor,
                                                     Shape(
                                                         {weight_tensor.logical_shape()[0],
                                                          weight_tensor.logical_shape()[1],
                                                          1,
                                                          weight_tensor.logical_shape()[2]}))
                                               : weight_tensor;

    // padding for conv2d based on conv1d padding
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> conv2d_padding;
    if (std::holds_alternative<uint32_t>(padding)) {
        conv2d_padding = std::array<uint32_t, 2>{0, std::get<uint32_t>(padding)};
    } else {
        std::array<uint32_t, 2> padding_lr = std::get<std::array<uint32_t, 2>>(padding);

        conv2d_padding = std::array<uint32_t, 4>{
            0,              // up
            0,              // down
            padding_lr[0],  // left
            padding_lr[1]   // right
        };
    };

    // Conv1d reshapes the input to [N, 1, input_length, C], so the height dimension is always 1.
    // DRAM slicing is therefore only meaningful along the width dimension (DRAM_WIDTH, i.e. input_length);
    // DRAM_HEIGHT would produce a single degenerate slice. Reject it only when requested explicitly.
    if (slice_config.has_value()) {
        TT_FATAL(
            slice_config->slice_type != ttnn::prim::Conv2dSliceConfig::SliceType::DRAM_HEIGHT,
            "Conv1D does not support DRAM_HEIGHT slicing because the convolution height is always 1. "
            "Use DRAM_WIDTH slicing (slices along input_length) or L1_FULL.");
    }
    // When no slice config is provided, forward nullopt so conv2d auto-routes by input location:
    // inputs already in L1 stay in L1, while DRAM/host inputs are width-sliced through DRAM (height is
    // always 1, so the auto-selected slice type is always DRAM_WIDTH). This lets long sequences that
    // would otherwise overflow L1 stream through DRAM by default instead of forcing L1_FULL. The DRAM
    // slicing path auto-determines a shard layout when conv_config.shard_layout is unset, so
    // shard_layout=None / auto_shard callers continue to work.
    const std::optional<const ttnn::prim::Conv2dSliceConfig>& effective_slice_config = slice_config;

    auto [output_tensor, output_dimensions, weights_and_bias] =
        std::get<static_cast<int>(ConvResultType::OUTPUT_DIM_WEIGHTS_AND_BIAS)>(ttnn::conv2d(
            input_tensor_4d,
            weight_tensor_4d,
            device,
            in_channels,
            out_channels,
            batch_size,
            1,             // input_height
            input_length,  // input_width
            std::array<uint32_t, 2>{1, kernel_size},
            std::array<uint32_t, 2>{1, stride},
            conv2d_padding,
            std::array<uint32_t, 2>{1, dilation},
            groups,
            dtype,
            bias_tensor,
            conv_config,
            compute_config,
            memory_config,
            effective_slice_config,
            true,
            true));

    if (return_output_dim && return_weights_and_bias) {
        return Conv1dResult(std::tuple(output_tensor, std::get<1>(output_dimensions), weights_and_bias));
    }
    if (return_output_dim) {
        return Conv1dResult(std::tuple(output_tensor, std::get<1>(output_dimensions)));
    }
    if (return_weights_and_bias) {
        return Conv1dResult(std::tuple(output_tensor, weights_and_bias));
    }
    return Conv1dResult(output_tensor);
}

namespace fused_glu_dwconv1d_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct FusedGluDwConv1dParams {
    DataType output_dtype;
    MemoryConfig output_mem_config;
};

struct FusedGluDwConv1dInputs {
    Tensor a;
    Tensor b;
    Tensor row_mask;
    Tensor dw_w;
    Tensor dw_b;
    Tensor shift_mats;
};

struct FusedGluDwConv1dProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const FusedGluDwConv1dParams& operation_attributes,
        const FusedGluDwConv1dInputs& tensor_args,
        Tensor& output) {
        Program program{};

        const auto& a = tensor_args.a;
        const auto& b = tensor_args.b;
        const auto& row_mask = tensor_args.row_mask;
        const auto& dw_w = tensor_args.dw_w;
        const auto& dw_b = tensor_args.dw_b;

        IDevice* device = a.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& a_pad = a.padded_shape();
        const uint32_t Ht = a_pad[-2] / TILE_HEIGHT;
        const uint32_t Wt = a_pad[-1] / TILE_WIDTH;
        const uint32_t B = a.physical_volume() / (a_pad[-2] * a_pad[-1]);
        const uint32_t total_strips = B * Wt;

        auto [num_cores, all_cores, core_group_1, core_group_2, num_strips_1, num_strips_2] =
            split_work_to_cores(grid, total_strips);

        const tt::DataFormat in_df = datatype_to_dataformat_converter(a.dtype());
        const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
        const tt::DataFormat out_df = datatype_to_dataformat_converter(operation_attributes.output_dtype);

        auto make_cb = [&](uint32_t cb_idx, uint32_t n_tiles, tt::DataFormat df) {
            const uint32_t tb = tt::tile_size(df);
            CircularBufferConfig cfg =
                CircularBufferConfig(n_tiles * tb, {{cb_idx, df}}).set_page_size(cb_idx, tb);
            CreateCircularBuffer(program, all_cores, cfg);
        };

        const uint32_t rm_is_1d = (row_mask.layout() == Layout::ROW_MAJOR) ? 1u : 0u;
        const uint32_t rm_page_bytes = rm_is_1d ? row_mask.buffer()->page_size() : tt::tile_size(bf16_df);
        const uint32_t batch_t = (Ht >= 13) ? 7u : ((Ht >= 11) ? 6u : ((Ht >= 9) ? 5u : 4u));

        make_cb(tt::CBIndex::c_0, 2 * Ht, in_df);    // cb_a (2x double-buffered full strips, reader NOC0)
        make_cb(tt::CBIndex::c_1, 2 * Ht, in_df);    // cb_b (2x double-buffered full strips, writer NOC1)
        make_cb(tt::CBIndex::c_2, 2 * Ht, bf16_df);  // cb_rm (2x double-buffered full strips)
        make_cb(tt::CBIndex::c_3, 18, bf16_df);      // cb_w (2x9 double buffered)
        make_cb(tt::CBIndex::c_4, 2, bf16_df);       // cb_bias (double buffered)
        make_cb(tt::CBIndex::c_5, 1, bf16_df);                 // cb_zero (writer zero tile)
        make_cb(tt::CBIndex::c_6, 1, bf16_df);                 // cb_rm_scr (1D row_mask scratch on reader)
        make_cb(tt::CBIndex::c_7, 1, bf16_df);                 // cb_zero_r (reader zero tile)
        make_cb(tt::CBIndex::c_16, 2 * Ht, out_df);            // cb_out (2x double-buffered full strips)
        make_cb(tt::CBIndex::c_24, 2 * Ht, bf16_df);           // cb_gl (2x double-buffered full strips BF16)
        make_cb(tt::CBIndex::c_25, 2 * batch_t * 4, bf16_df);  // cb_sh0 (m=1,2 shifted taps from reader/NOC0)
        make_cb(tt::CBIndex::c_26, 2 * batch_t * 4, bf16_df);  // cb_sh1 (m=3,4 shifted taps from writer/NOC1)
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(128, {{tt::CBIndex::c_27, tt::DataFormat::UInt32}})
                .set_page_size(tt::CBIndex::c_27, 64));  // cb_gl_sync (2-entry TRISC -> reader)

        std::vector<uint32_t> reader_ct_args = {B, Ht, Wt, rm_is_1d, rm_page_bytes, batch_t};
        TensorAccessorArgs(*a.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*row_mask.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw_w.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw_b.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_glu_dwconv1d.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        std::vector<uint32_t> writer_ct_args = {B, Ht, Wt, batch_t};
        TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*b.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_glu_dwconv1d.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        std::vector<uint32_t> compute_ct_args = {B, Ht, batch_t};
        KernelHandle compute_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_glu_dwconv1d.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::LoFi,
                .fp32_dest_acc_en = false,
                .math_approx_mode = false,
                .compile_args = compute_ct_args});

        const uint32_t a_addr = a.buffer()->address();
        const uint32_t b_addr = b.buffer()->address();
        const uint32_t rm_addr = row_mask.buffer()->address();
        const uint32_t w_addr = dw_w.buffer()->address();
        const uint32_t bias_addr = dw_b.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t strip_offset = 0;
        for (const auto& core : cores) {
            const uint32_t n_strips = core_group_1.contains(core) ? num_strips_1 : num_strips_2;
            SetRuntimeArgs(
                program,
                reader_id,
                core,
                {a_addr, rm_addr, w_addr, bias_addr, strip_offset, n_strips});
            SetRuntimeArgs(program, compute_id, core, {strip_offset, n_strips});
            SetRuntimeArgs(program, writer_id, core, {out_addr, b_addr, strip_offset, n_strips});
            strip_offset += n_strips;
        }

        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id, .writer_kernel_id = writer_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const FusedGluDwConv1dParams& /*operation_attributes*/,
        const FusedGluDwConv1dInputs& tensor_args,
        Tensor& output) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        auto& reader_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& writer_rt = GetRuntimeArgs(program, vars.writer_kernel_id);

        const uint32_t a_addr = tensor_args.a.buffer()->address();
        const uint32_t b_addr = tensor_args.b.buffer()->address();
        const uint32_t rm_addr = tensor_args.row_mask.buffer()->address();
        const uint32_t w_addr = tensor_args.dw_w.buffer()->address();
        const uint32_t bias_addr = tensor_args.dw_b.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        for (const auto& core : vars.cores) {
            auto& r = reader_rt[core.x][core.y];
            r[0] = a_addr;
            r[1] = rm_addr;
            r[2] = w_addr;
            r[3] = bias_addr;

            auto& w = writer_rt[core.x][core.y];
            w[0] = out_addr;
            w[1] = b_addr;
        }
    }
};

struct FusedGluDwConv1dDeviceOperation {
    using operation_attributes_t = FusedGluDwConv1dParams;
    using tensor_args_t = FusedGluDwConv1dInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<FusedGluDwConv1dProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.a.layout() == Layout::TILE && tensor_args.b.layout() == Layout::TILE,
                 "fused_glu_dwconv1d_silu requires TILE layout for a and b");
        TT_FATAL((tensor_args.row_mask.layout() == Layout::TILE || tensor_args.row_mask.layout() == Layout::ROW_MAJOR) &&
                     tensor_args.dw_w.layout() == Layout::TILE && tensor_args.dw_b.layout() == Layout::TILE,
                 "fused_glu_dwconv1d_silu requires TILE dw_w/dw_b and TILE or ROW_MAJOR row_mask");
        TT_FATAL(tensor_args.a.dtype() == tensor_args.b.dtype() &&
                     (tensor_args.a.dtype() == DataType::BFLOAT16 || tensor_args.a.dtype() == DataType::BFLOAT8_B),
                 "fused_glu_dwconv1d_silu requires matching BFLOAT16 or BFLOAT8_B a and b");
        TT_FATAL(tensor_args.a.padded_shape() == tensor_args.b.padded_shape(),
                 "fused_glu_dwconv1d_silu requires a and b to have identical padded shapes");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const auto& a = tensor_args.a;
        return tt::tt_metal::TensorSpec(
            a.logical_shape(),
            TensorLayout::fromPaddedShape(
                operation_attributes.output_dtype,
                PageConfig(Layout::TILE),
                operation_attributes.output_mem_config,
                a.logical_shape(),
                a.padded_shape()));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.a.device());
    }
};

}  // namespace fused_glu_dwconv1d_detail

ttnn::Tensor fused_glu_dwconv1d_silu(
    const ttnn::Tensor& a,
    const ttnn::Tensor& b,
    const ttnn::Tensor& row_mask,
    const ttnn::Tensor& dw_w,
    const ttnn::Tensor& dw_b,
    const ttnn::Tensor& shift_mats,
    const std::optional<DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = fused_glu_dwconv1d_detail::FusedGluDwConv1dDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .output_dtype = output_dtype.value_or(a.dtype()),
            .output_mem_config = memory_config.value_or(a.memory_config())},
        Op::tensor_args_t{
            .a = a,
            .b = b,
            .row_mask = row_mask,
            .dw_w = dw_w,
            .dw_b = dw_b,
            .shift_mats = shift_mats});
}

namespace fused_subsampler_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct FusedSubsamplerParams {
    DataType output_dtype;
    MemoryConfig output_mem_config;
};

struct FusedSubsamplerInputs {
    Tensor mel;
    Tensor w0_b0;
    Tensor dw0_w;
    Tensor dw0_b;
    Tensor dw_shift_mats;
    Tensor sub_lens;
};

struct FusedSubsamplerProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const FusedSubsamplerParams& operation_attributes,
        const FusedSubsamplerInputs& tensor_args,
        Tensor& output) {
        Program program{};

        const auto& mel = tensor_args.mel;
        const auto& w0_b0 = tensor_args.w0_b0;
        const auto& dw0_w = tensor_args.dw0_w;
        const auto& dw0_b = tensor_args.dw0_b;
        const auto& dw_shift_mats = tensor_args.dw_shift_mats;
        const auto& sub_lens = tensor_args.sub_lens;

        IDevice* device = mel.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& mel_shape = mel.logical_shape();
        const uint32_t B = mel_shape[0];
        const uint32_t Hin = mel_shape[-2];
        const uint32_t H2 = Hin / 4;
        const uint32_t total_rows = B * H2;

        auto [num_cores, all_cores, core_group_1, core_group_2, num_rows_1, num_rows_2] =
            split_work_to_cores(grid, total_rows);

        const tt::DataFormat out_df = datatype_to_dataformat_converter(operation_attributes.output_dtype);

        auto make_cb = [&](uint32_t cb_idx, uint32_t n_tiles, tt::DataFormat cdf = tt::DataFormat::Float16_b) {
            const uint32_t tb = tt::tile_size(cdf);
            CircularBufferConfig cfg =
                CircularBufferConfig(n_tiles * tb, {{cb_idx, cdf}}).set_page_size(cb_idx, tb);
            CreateCircularBuffer(program, all_cores, cfg);
        };

        make_cb(tt::CBIndex::c_0, 4);            // cb_p (2 tiles x double buffered)
        make_cb(tt::CBIndex::c_1, 8);            // cb_w0
        make_cb(tt::CBIndex::c_2, 72);           // cb_dw0_w
        make_cb(tt::CBIndex::c_3, 8);            // cb_dw0_b
        make_cb(tt::CBIndex::c_4, 6);            // cb_shift
        make_cb(tt::CBIndex::c_5, 3);            // cb_scratch (reader mel rows + sub_lens up to B=64)
        make_cb(tt::CBIndex::c_6, 2);            // cb_zero (writer zero tile + sub_lens scratch up to B=64)
        make_cb(tt::CBIndex::c_16, 16, out_df);  // cb_out (double buffered 8 tiles, BF16 or BFP8!)
        make_cb(tt::CBIndex::c_24, 16);          // cb_r0
        make_cb(tt::CBIndex::c_25, 16);          // cb_r1
        make_cb(tt::CBIndex::c_26, 16);          // cb_r2
        make_cb(tt::CBIndex::c_27, 72);          // cb_sliced (9 taps x 8 ch tiles, full-width 8-DST-reg pass!)

        const uint32_t do_mcast = (num_cores == grid.x * grid.y && num_cores > 1) ? 1u : 0u;
        const uint32_t ready_sem_id = CreateSemaphore(program, all_cores, 0);
        const uint32_t valid_sem_id = CreateSemaphore(program, all_cores, 0);
        const CoreCoord phys_start = device->worker_core_from_logical_core({0, 0});
        const CoreCoord phys_end = device->worker_core_from_logical_core({grid.x - 1, grid.y - 1});
        const uint32_t mcast_x0 = static_cast<uint32_t>(std::min(phys_start.x, phys_end.x));
        const uint32_t mcast_y0 = static_cast<uint32_t>(std::min(phys_start.y, phys_end.y));
        const uint32_t mcast_x1 = static_cast<uint32_t>(std::max(phys_start.x, phys_end.x));
        const uint32_t mcast_y1 = static_cast<uint32_t>(std::max(phys_start.y, phys_end.y));
        const uint32_t mcast_num_dests = (num_cores > 1) ? (num_cores - 1) : 0u;
        const uint32_t sender_x = static_cast<uint32_t>(phys_start.x);
        const uint32_t sender_y = static_cast<uint32_t>(phys_start.y);

        std::vector<uint32_t> reader_ct_args = {
            B, Hin, H2, do_mcast, ready_sem_id, valid_sem_id, mcast_x0, mcast_y0, mcast_x1, mcast_y1, mcast_num_dests, sender_x, sender_y};
        TensorAccessorArgs(*mel.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*w0_b0.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw0_w.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw0_b.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw_shift_mats.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*sub_lens.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_subsampler_conv0_dw0.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        std::vector<uint32_t> writer_ct_args = {B, H2};
        TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*sub_lens.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_subsampler_conv0_dw0.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        std::vector<uint32_t> compute_ct_args = {H2};
        KernelHandle compute_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_subsampler_conv0_dw0.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::LoFi,
                .fp32_dest_acc_en = false,
                .math_approx_mode = true,
                .compile_args = compute_ct_args});

        const uint32_t mel_addr = mel.buffer()->address();
        const uint32_t w0_addr = w0_b0.buffer()->address();
        const uint32_t dw0_w_addr = dw0_w.buffer()->address();
        const uint32_t dw0_b_addr = dw0_b.buffer()->address();
        const uint32_t shift_addr = dw_shift_mats.buffer()->address();
        const uint32_t lens_addr = sub_lens.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t row_offset = 0;
        for (const auto& core : cores) {
            const uint32_t n_rows = core_group_1.contains(core) ? num_rows_1 : num_rows_2;
            const uint32_t is_sender = (core.x == 0 && core.y == 0) ? 1u : 0u;
            SetRuntimeArgs(
                program,
                reader_id,
                core,
                {mel_addr, w0_addr, dw0_w_addr, dw0_b_addr, shift_addr, lens_addr, row_offset, n_rows, is_sender});
            SetRuntimeArgs(program, compute_id, core, {row_offset, n_rows});
            SetRuntimeArgs(program, writer_id, core, {out_addr, lens_addr, row_offset, n_rows});
            row_offset += n_rows;
        }

        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id, .writer_kernel_id = writer_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const FusedSubsamplerParams& /*operation_attributes*/,
        const FusedSubsamplerInputs& tensor_args,
        Tensor& output) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        auto& reader_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& writer_rt = GetRuntimeArgs(program, vars.writer_kernel_id);

        const uint32_t mel_addr = tensor_args.mel.buffer()->address();
        const uint32_t w0_addr = tensor_args.w0_b0.buffer()->address();
        const uint32_t dw0_w_addr = tensor_args.dw0_w.buffer()->address();
        const uint32_t dw0_b_addr = tensor_args.dw0_b.buffer()->address();
        const uint32_t shift_addr = tensor_args.dw_shift_mats.buffer()->address();
        const uint32_t lens_addr = tensor_args.sub_lens.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        for (const auto& core : vars.cores) {
            auto& r = reader_rt[core.x][core.y];
            r[0] = mel_addr;
            r[1] = w0_addr;
            r[2] = dw0_w_addr;
            r[3] = dw0_b_addr;
            r[4] = shift_addr;
            r[5] = lens_addr;

            auto& w = writer_rt[core.x][core.y];
            w[0] = out_addr;
            w[1] = lens_addr;
        }
    }
};

struct FusedSubsamplerDeviceOperation {
    using operation_attributes_t = FusedSubsamplerParams;
    using tensor_args_t = FusedSubsamplerInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<FusedSubsamplerProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.mel.layout() == Layout::ROW_MAJOR && tensor_args.mel.dtype() == DataType::BFLOAT16,
                 "fused_subsampler_conv0_dw0 requires ROW_MAJOR BFLOAT16 mel");
        TT_FATAL(tensor_args.mel.logical_shape()[-1] == 128 && (tensor_args.mel.logical_shape()[-2] % 4 == 0),
                 "fused_subsampler_conv0_dw0 requires mel width 128 and height divisible by 4");
        TT_FATAL(tensor_args.mel.logical_shape()[0] <= 64,
                 "fused_subsampler_conv0_dw0 supports up to B=64 per chip");
        TT_FATAL(tensor_args.w0_b0.layout() == Layout::TILE && tensor_args.dw0_w.layout() == Layout::TILE &&
                     tensor_args.dw0_b.layout() == Layout::TILE && tensor_args.dw_shift_mats.layout() == Layout::TILE,
                 "fused_subsampler_conv0_dw0 requires TILE layout weights/shifts");
        TT_FATAL(tensor_args.sub_lens.layout() == Layout::ROW_MAJOR && tensor_args.sub_lens.dtype() == DataType::INT32,
                 "fused_subsampler_conv0_dw0 requires ROW_MAJOR INT32 sub_lens");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const auto& mel_shape = tensor_args.mel.logical_shape();
        const uint32_t B = mel_shape[0];
        const uint32_t H2 = mel_shape[-2] / 4;
        const Shape out_shape({B, H2, 32, 256});
        return tt::tt_metal::TensorSpec(
            out_shape,
            TensorLayout(operation_attributes.output_dtype, PageConfig(Layout::TILE), operation_attributes.output_mem_config));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.mel.device());
    }
};

}  // namespace fused_subsampler_detail

ttnn::Tensor fused_subsampler_conv0_dw0(
    const ttnn::Tensor& mel,
    const ttnn::Tensor& w0_b0,
    const ttnn::Tensor& dw0_w,
    const ttnn::Tensor& dw0_b,
    const ttnn::Tensor& dw_shift_mats,
    const ttnn::Tensor& sub_lens,
    const std::optional<DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = fused_subsampler_detail::FusedSubsamplerDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .output_dtype = output_dtype.value_or(DataType::BFLOAT16),
            .output_mem_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG)},
        Op::tensor_args_t{
            .mel = mel,
            .w0_b0 = w0_b0,
            .dw0_w = dw0_w,
            .dw0_b = dw0_b,
            .dw_shift_mats = dw_shift_mats,
            .sub_lens = sub_lens});
}

namespace fused_subsampler_dw1_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct FusedDw1Params {
    MemoryConfig output_mem_config;
};

struct FusedDw1Inputs {
    Tensor x_in;
    Tensor dw1_w;
    Tensor dw1_b;
    Tensor dw1_shift_mats;
    Tensor sub_lens;
};

struct FusedDw1ProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const FusedDw1Params& /*operation_attributes*/,
        const FusedDw1Inputs& tensor_args,
        Tensor& output) {
        Program program{};

        const auto& x_in = tensor_args.x_in;
        const auto& dw1_w = tensor_args.dw1_w;
        const auto& dw1_b = tensor_args.dw1_b;
        const auto& dw1_shift_mats = tensor_args.dw1_shift_mats;
        const auto& sub_lens = tensor_args.sub_lens;

        IDevice* device = x_in.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& in_shape = x_in.logical_shape();  // [B, H2=896, 32, 256]
        const uint32_t B = in_shape[0];
        const uint32_t H2 = in_shape[1];
        const uint32_t P_per_b = H2 / 4;  // 224 (= H3/2)
        const uint32_t total_pairs = B * P_per_b;

        auto [num_cores, all_cores, core_group_1, core_group_2, num_pairs_1, num_pairs_2] =
            split_work_to_cores(grid, total_pairs);

        const tt::DataFormat in_df = datatype_to_dataformat_converter(x_in.dtype());

        auto make_cb = [&](uint32_t cb_idx, uint32_t n_tiles, tt::DataFormat cdf = tt::DataFormat::Float16_b) {
            const uint32_t tb = tt::tile_size(cdf);
            CircularBufferConfig cfg =
                CircularBufferConfig(n_tiles * tb, {{cb_idx, cdf}}).set_page_size(cb_idx, tb);
            CreateCircularBuffer(program, all_cores, cfg);
        };

        make_cb(tt::CBIndex::c_0, 80, in_df);  // cb_in (double-buffered 2x40 tiles = 5 rows x 8 ct, BF16 or BFP8!)
        make_cb(tt::CBIndex::c_1, 72);         // cb_dw1_w
        make_cb(tt::CBIndex::c_2, 8);          // cb_dw1_b
        make_cb(tt::CBIndex::c_3, 6);          // cb_shift
        make_cb(tt::CBIndex::c_4, 2);          // cb_scratch (reader sub_lens up to B=64)
        make_cb(tt::CBIndex::c_5, 2);          // cb_zero (writer zero tile + sub_lens up to B=64)
        make_cb(tt::CBIndex::c_16, 16, in_df);  // cb_out (double-buffered 8 tiles, BF16 or BFP8 matching x_in!)
        make_cb(tt::CBIndex::c_24, 36);        // cb_sliced (9 taps x 4 ct)

        const uint32_t do_mcast = (num_cores == grid.x * grid.y && num_cores > 1) ? 1u : 0u;
        const uint32_t ready_sem_id = CreateSemaphore(program, all_cores, 0);
        const uint32_t valid_sem_id = CreateSemaphore(program, all_cores, 0);
        const CoreCoord phys_start = device->worker_core_from_logical_core({0, 0});
        const CoreCoord phys_end = device->worker_core_from_logical_core({grid.x - 1, grid.y - 1});
        const uint32_t mcast_x0 = static_cast<uint32_t>(std::min(phys_start.x, phys_end.x));
        const uint32_t mcast_y0 = static_cast<uint32_t>(std::min(phys_start.y, phys_end.y));
        const uint32_t mcast_x1 = static_cast<uint32_t>(std::max(phys_start.x, phys_end.x));
        const uint32_t mcast_y1 = static_cast<uint32_t>(std::max(phys_start.y, phys_end.y));
        const uint32_t mcast_num_dests = (num_cores > 1) ? (num_cores - 1) : 0u;
        const uint32_t sender_x = static_cast<uint32_t>(phys_start.x);
        const uint32_t sender_y = static_cast<uint32_t>(phys_start.y);

        std::vector<uint32_t> reader_ct_args = {
            B, H2, P_per_b, do_mcast, ready_sem_id, valid_sem_id, mcast_x0, mcast_y0, mcast_x1, mcast_y1, mcast_num_dests, sender_x, sender_y};
        TensorAccessorArgs(*x_in.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw1_w.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw1_b.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*dw1_shift_mats.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*sub_lens.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_subsampler_dw1.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        std::vector<uint32_t> writer_ct_args = {B, P_per_b};
        TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*sub_lens.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_subsampler_dw1.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        KernelHandle compute_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_subsampler_dw1.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::LoFi,
                .fp32_dest_acc_en = true,
                .math_approx_mode = true,
                .compile_args = {}});

        const uint32_t in_addr = x_in.buffer()->address();
        const uint32_t w_addr = dw1_w.buffer()->address();
        const uint32_t b_addr = dw1_b.buffer()->address();
        const uint32_t shift_addr = dw1_shift_mats.buffer()->address();
        const uint32_t lens_addr = sub_lens.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t pair_offset = 0;
        for (const auto& core : cores) {
            const uint32_t n_pairs = core_group_1.contains(core) ? num_pairs_1 : num_pairs_2;
            const uint32_t is_sender = (core.x == 0 && core.y == 0) ? 1u : 0u;
            SetRuntimeArgs(
                program, reader_id, core, {in_addr, w_addr, b_addr, shift_addr, lens_addr, pair_offset, n_pairs, is_sender});
            SetRuntimeArgs(program, compute_id, core, {n_pairs});
            SetRuntimeArgs(program, writer_id, core, {out_addr, lens_addr, pair_offset, n_pairs});
            pair_offset += n_pairs;
        }

        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id, .writer_kernel_id = writer_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const FusedDw1Params& /*operation_attributes*/,
        const FusedDw1Inputs& tensor_args,
        Tensor& output) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        auto& reader_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& writer_rt = GetRuntimeArgs(program, vars.writer_kernel_id);

        const uint32_t in_addr = tensor_args.x_in.buffer()->address();
        const uint32_t w_addr = tensor_args.dw1_w.buffer()->address();
        const uint32_t b_addr = tensor_args.dw1_b.buffer()->address();
        const uint32_t shift_addr = tensor_args.dw1_shift_mats.buffer()->address();
        const uint32_t lens_addr = tensor_args.sub_lens.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        for (const auto& core : vars.cores) {
            auto& r = reader_rt[core.x][core.y];
            r[0] = in_addr;
            r[1] = w_addr;
            r[2] = b_addr;
            r[3] = shift_addr;
            r[4] = lens_addr;

            auto& w = writer_rt[core.x][core.y];
            w[0] = out_addr;
            w[1] = lens_addr;
        }
    }
};

struct FusedDw1DeviceOperation {
    using operation_attributes_t = FusedDw1Params;
    using tensor_args_t = FusedDw1Inputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<FusedDw1ProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.x_in.layout() == Layout::TILE &&
                     (tensor_args.x_in.dtype() == DataType::BFLOAT16 || tensor_args.x_in.dtype() == DataType::BFLOAT8_B),
                 "fused_subsampler_dw1 requires TILE BFLOAT16 or BFLOAT8_B input");
        const auto& s = tensor_args.x_in.logical_shape();
        TT_FATAL(s.rank() == 4 && s[2] == 32 && s[3] == 256 && (s[1] % 4 == 0),
                 "fused_subsampler_dw1 requires shape [B, H2, 32, 256] with H2 % 4 == 0");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const auto& s = tensor_args.x_in.logical_shape();
        const uint32_t B = s[0];
        const uint32_t H3 = s[1] / 2;  // 448
        const Shape out_shape({B, 1, H3 * 16, 256});
        return tt::tt_metal::TensorSpec(
            out_shape, TensorLayout(tensor_args.x_in.dtype(), PageConfig(Layout::TILE), operation_attributes.output_mem_config));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.x_in.device());
    }
};

}  // namespace fused_subsampler_dw1_detail

ttnn::Tensor fused_subsampler_dw1(
    const ttnn::Tensor& x_in,
    const ttnn::Tensor& dw1_w,
    const ttnn::Tensor& dw1_b,
    const ttnn::Tensor& dw1_shift_mats,
    const ttnn::Tensor& sub_lens,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = fused_subsampler_dw1_detail::FusedDw1DeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.output_mem_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG)},
        Op::tensor_args_t{
            .x_in = x_in,
            .dw1_w = dw1_w,
            .dw1_b = dw1_b,
            .dw1_shift_mats = dw1_shift_mats,
            .sub_lens = sub_lens});
}

namespace fused_qkv_norm_rope_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct FusedQkvParams {
    uint32_t num_heads;
    float eps;
    DataType output_dtype;
    MemoryConfig output_mem_config;
};

struct FusedQkvInputs {
    Tensor qkv;
    Tensor q_norm_w;
    Tensor k_norm_w;
    Tensor cos;
    Tensor sin;
    Tensor trans_mat;
    std::optional<Tensor> k_in;
};

struct FusedQkvProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
        bool split_qk_mode{};
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const FusedQkvParams& operation_attributes,
        const FusedQkvInputs& tensor_args,
        std::vector<Tensor>& outputs) {
        Program program{};

        const auto& qkv = tensor_args.qkv;
        const auto& qn = tensor_args.q_norm_w;
        const auto& kn = tensor_args.k_norm_w;
        const auto& cos = tensor_args.cos;
        const auto& sin = tensor_args.sin;
        const auto& trans = tensor_args.trans_mat;
        const bool split_qk_mode = tensor_args.k_in.has_value();
        const auto& k_src = split_qk_mode ? tensor_args.k_in.value() : qkv;

        IDevice* device = qkv.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& s = qkv.padded_shape();
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t Ht = s[-2] / TILE_HEIGHT;
        const uint32_t hd = split_qk_mode ? s[-1] : ((s[-1] / 3) / H);
        const uint32_t hd_t = hd / TILE_WIDTH;
        const uint32_t B = split_qk_mode ? s[0] : (qkv.physical_volume() / (s[-2] * s[-1]));
        const uint32_t total_units = B * H * Ht;

        auto [num_cores, all_cores, core_group_1, core_group_2, num_units_1, num_units_2] =
            split_work_to_cores(grid, total_units);

        const tt::DataFormat in_df = datatype_to_dataformat_converter(qkv.dtype());
        const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
        const tt::DataFormat out_df = datatype_to_dataformat_converter(operation_attributes.output_dtype);
        const uint32_t bypass_v = (split_qk_mode || in_df == out_df) ? 1u : 0u;
        const uint32_t split_qk_flag = split_qk_mode ? 1u : 0u;

        auto make_cb = [&](uint32_t cb_idx, uint32_t n_tiles, tt::DataFormat df) {
            const uint32_t tb = tt::tile_size(df);
            CircularBufferConfig cfg =
                CircularBufferConfig(n_tiles * tb, {{cb_idx, df}}).set_page_size(cb_idx, tb);
            CreateCircularBuffer(program, all_cores, cfg);
        };

        make_cb(tt::CBIndex::c_0, split_qk_mode ? (2 * hd_t) : (4 * hd_t), in_df);  // cb_x (Q in split_qk, or Q+K)
        make_cb(tt::CBIndex::c_1, 2 * hd_t, in_df);    // cb_v / cb_k_in (K in split_qk, or V)
        make_cb(tt::CBIndex::c_2, hd_t, bf16_df);      // cb_qn
        make_cb(tt::CBIndex::c_3, hd_t, bf16_df);      // cb_kn
        make_cb(tt::CBIndex::c_4, 2 * hd_t, bf16_df);  // cb_cos (cached per ti!)
        make_cb(tt::CBIndex::c_5, 2 * hd_t, bf16_df);  // cb_sin (cached per ti!)
        make_cb(tt::CBIndex::c_6, 1, bf16_df);         // cb_trans
        make_cb(tt::CBIndex::c_7, 1, bf16_df);         // cb_ones
        make_cb(tt::CBIndex::c_16, 2 * hd_t, out_df);  // cb_qr
        make_cb(tt::CBIndex::c_17, 2 * hd_t, out_df);  // cb_kr
        if (bypass_v == 0) {
            make_cb(tt::CBIndex::c_18, 2 * hd_t, out_df);  // cb_v_out
        }
        make_cb(tt::CBIndex::c_24, 1, bf16_df);        // cb_sq
        make_cb(tt::CBIndex::c_25, 1, bf16_df);        // cb_inv
        make_cb(tt::CBIndex::c_26, hd_t, bf16_df);     // cb_norm
        make_cb(tt::CBIndex::c_27, hd_t, bf16_df);     // cb_rot

        std::vector<uint32_t> reader_ct_args = {B, H, Ht, hd_t, split_qk_flag};
        TensorAccessorArgs(*qkv.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*qn.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*kn.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*cos.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*sin.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*trans.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_qkv_split_norm_rope.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        std::vector<uint32_t> writer_ct_args = {B, H, Ht, hd_t, bypass_v, split_qk_flag};
        TensorAccessorArgs(*outputs[0].buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*outputs[1].buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*(split_qk_mode ? outputs[0].buffer() : outputs[2].buffer())).append_to(writer_ct_args);
        TensorAccessorArgs(*k_src.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_qkv_split_norm_rope.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        const float inv_hd = 1.0f / static_cast<float>(hd);
        std::vector<uint32_t> compute_ct_args = {
            B * H,
            hd_t,
            std::bit_cast<uint32_t>(inv_hd),
            std::bit_cast<uint32_t>(operation_attributes.eps),
            bypass_v,
            split_qk_flag,
        };
        KernelHandle compute_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_qkv_split_norm_rope.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi2,
                .fp32_dest_acc_en = true,
                .math_approx_mode = false,
                .compile_args = compute_ct_args});

        const uint32_t qkv_addr = qkv.buffer()->address();
        const uint32_t k_src_addr = k_src.buffer()->address();
        const uint32_t qn_addr = qn.buffer()->address();
        const uint32_t kn_addr = kn.buffer()->address();
        const uint32_t cos_addr = cos.buffer()->address();
        const uint32_t sin_addr = sin.buffer()->address();
        const uint32_t trans_addr = trans.buffer()->address();
        const uint32_t qr_addr = outputs[0].buffer()->address();
        const uint32_t kr_addr = outputs[1].buffer()->address();
        const uint32_t v_addr = split_qk_mode ? qr_addr : outputs[2].buffer()->address();

        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t unit_offset = 0;
        for (const auto& core : cores) {
            const uint32_t n_units = core_group_1.contains(core) ? num_units_1 : num_units_2;
            SetRuntimeArgs(
                program,
                reader_id,
                core,
                {qkv_addr, qn_addr, kn_addr, cos_addr, sin_addr, trans_addr, unit_offset, n_units});
            SetRuntimeArgs(program, compute_id, core, {unit_offset, n_units});
            SetRuntimeArgs(program, writer_id, core, {qr_addr, kr_addr, v_addr, k_src_addr, unit_offset, n_units});
            unit_offset += n_units;
        }

        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id,
             .writer_kernel_id = writer_id,
             .cores = std::move(cores),
             .split_qk_mode = split_qk_mode}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const FusedQkvParams& /*operation_attributes*/,
        const FusedQkvInputs& tensor_args,
        std::vector<Tensor>& outputs) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        auto& reader_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& writer_rt = GetRuntimeArgs(program, vars.writer_kernel_id);

        const uint32_t qkv_addr = tensor_args.qkv.buffer()->address();
        const uint32_t k_src_addr = vars.split_qk_mode ? tensor_args.k_in.value().buffer()->address() : qkv_addr;
        const uint32_t qn_addr = tensor_args.q_norm_w.buffer()->address();
        const uint32_t kn_addr = tensor_args.k_norm_w.buffer()->address();
        const uint32_t cos_addr = tensor_args.cos.buffer()->address();
        const uint32_t sin_addr = tensor_args.sin.buffer()->address();
        const uint32_t trans_addr = tensor_args.trans_mat.buffer()->address();
        const uint32_t qr_addr = outputs[0].buffer()->address();
        const uint32_t kr_addr = outputs[1].buffer()->address();
        const uint32_t v_addr = vars.split_qk_mode ? qr_addr : outputs[2].buffer()->address();

        for (const auto& core : vars.cores) {
            auto& r = reader_rt[core.x][core.y];
            r[0] = qkv_addr;
            r[1] = qn_addr;
            r[2] = kn_addr;
            r[3] = cos_addr;
            r[4] = sin_addr;
            r[5] = trans_addr;

            auto& w = writer_rt[core.x][core.y];
            w[0] = qr_addr;
            w[1] = kr_addr;
            w[2] = v_addr;
            w[3] = k_src_addr;
        }
    }
};

struct FusedQkvDeviceOperation {
    using operation_attributes_t = FusedQkvParams;
    using tensor_args_t = FusedQkvInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    using program_factory_t = std::variant<FusedQkvProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.qkv.layout() == Layout::TILE &&
                     (tensor_args.qkv.dtype() == DataType::BFLOAT16 || tensor_args.qkv.dtype() == DataType::BFLOAT8_B),
                 "fused_qkv_split_norm_rope requires TILE BFLOAT16 or BFLOAT8_B qkv");
        if (tensor_args.k_in.has_value()) {
            TT_FATAL(tensor_args.k_in.value().layout() == Layout::TILE &&
                         tensor_args.k_in.value().padded_shape() == tensor_args.qkv.padded_shape(),
                     "fused_qkv_split_norm_rope split-QK mode requires matching TILE k_in");
        } else {
            const auto& s = tensor_args.qkv.padded_shape();
            TT_FATAL(s[-1] % (3 * operation_attributes.num_heads * TILE_WIDTH) == 0,
                     "qkv width must be divisible by 3 * num_heads * 32");
        }
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const auto& qkv = tensor_args.qkv;
        const auto& s = qkv.logical_shape();
        if (tensor_args.k_in.has_value()) {
            tt::tt_metal::TensorSpec spec(
                s,
                TensorLayout(operation_attributes.output_dtype, PageConfig(Layout::TILE), operation_attributes.output_mem_config));
            return {spec, spec};
        }
        const uint32_t B = qkv.physical_volume() / (qkv.padded_shape()[-2] * qkv.padded_shape()[-1]);
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t Tp = s[-2];
        const uint32_t hd = (s[-1] / 3) / H;
        const Shape out_shape({B, H, Tp, hd});
        tt::tt_metal::TensorSpec spec(
            out_shape,
            TensorLayout(operation_attributes.output_dtype, PageConfig(Layout::TILE), operation_attributes.output_mem_config));
        return {spec, spec, spec};
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        auto specs = compute_output_specs(operation_attributes, tensor_args);
        auto* dev = tensor_args.qkv.device();
        if (specs.size() == 2) {
            return {create_device_tensor(specs[0], dev), create_device_tensor(specs[1], dev)};
        }
        return {create_device_tensor(specs[0], dev), create_device_tensor(specs[1], dev), create_device_tensor(specs[2], dev)};
    }
};

}  // namespace fused_qkv_norm_rope_detail

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> fused_qkv_split_norm_rope(
    const ttnn::Tensor& qkv,
    const ttnn::Tensor& q_norm_w,
    const ttnn::Tensor& k_norm_w,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    uint32_t num_heads,
    float eps,
    const std::optional<DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& k_in) {
    using Op = fused_qkv_norm_rope_detail::FusedQkvDeviceOperation;
    auto out = ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .num_heads = num_heads,
            .eps = eps,
            .output_dtype = output_dtype.value_or(qkv.dtype()),
            .output_mem_config = memory_config.value_or(qkv.memory_config())},
        Op::tensor_args_t{
            .qkv = qkv,
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .cos = cos,
            .sin = sin,
            .trans_mat = trans_mat,
            .k_in = k_in});
    if (out.size() == 2) {
        return {out[0], out[1], qkv};
    }
    return {out[0], out[1], out[2]};
}

namespace fused_rmsnorm_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct FusedRmsNormParams {
    float eps;
    DataType output_dtype;
    MemoryConfig output_mem_config;
};

struct FusedRmsNormInputs {
    Tensor x;
    Tensor weight;
};

struct FusedRmsNormProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const FusedRmsNormParams& operation_attributes,
        const FusedRmsNormInputs& tensor_args,
        Tensor& output) {
        Program program{};

        const auto& x = tensor_args.x;
        const auto& w = tensor_args.weight;
        IDevice* device = x.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& s = x.padded_shape();
        const uint32_t D = s[-1];
        const uint32_t Wt = D / TILE_WIDTH;
        const uint32_t total_rows = x.physical_volume() / (TILE_HEIGHT * D);
        const uint32_t chunk = (Wt % 8 == 0) ? 8u : ((Wt % 4 == 0) ? 4u : ((Wt % 2 == 0) ? 2u : 1u));

        auto [num_cores, all_cores, core_group_1, core_group_2, num_rows_1, num_rows_2] =
            split_work_to_cores(grid, total_rows);

        const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
        const tt::DataFormat out_df = datatype_to_dataformat_converter(operation_attributes.output_dtype);

        auto make_cb = [&](uint32_t cb_idx, uint32_t n_tiles, tt::DataFormat df) {
            const uint32_t tb = tt::tile_size(df);
            CircularBufferConfig cfg =
                CircularBufferConfig(n_tiles * tb, {{cb_idx, df}}).set_page_size(cb_idx, tb);
            CreateCircularBuffer(program, all_cores, cfg);
        };

        const auto x_df = datatype_to_dataformat_converter(x.dtype());
        make_cb(tt::CBIndex::c_0, 2 * Wt, x_df);         // cb_x (double-buffered full row, BF16 or BFP8)
        make_cb(tt::CBIndex::c_1, Wt, bf16_df);          // cb_w (cached once per core via NoC multicast!)
        make_cb(tt::CBIndex::c_2, 1, bf16_df);           // cb_ones
        make_cb(tt::CBIndex::c_16, 2 * chunk, out_df);   // cb_out (streamed in CHUNK bursts)
        make_cb(tt::CBIndex::c_24, 1, bf16_df);          // cb_sq
        make_cb(tt::CBIndex::c_25, 1, bf16_df);          // cb_inv

        const uint32_t do_mcast = (num_cores == grid.x * grid.y && num_cores > 1) ? 1u : 0u;
        const uint32_t ready_sem_id = CreateSemaphore(program, all_cores, 0);
        const uint32_t valid_sem_id = CreateSemaphore(program, all_cores, 0);
        const CoreCoord phys_start = device->worker_core_from_logical_core({0, 0});
        const CoreCoord phys_end = device->worker_core_from_logical_core({grid.x - 1, grid.y - 1});
        const uint32_t mcast_x0 = static_cast<uint32_t>(std::min(phys_start.x, phys_end.x));
        const uint32_t mcast_y0 = static_cast<uint32_t>(std::min(phys_start.y, phys_end.y));
        const uint32_t mcast_x1 = static_cast<uint32_t>(std::max(phys_start.x, phys_end.x));
        const uint32_t mcast_y1 = static_cast<uint32_t>(std::max(phys_start.y, phys_end.y));
        const uint32_t mcast_num_dests = (num_cores > 1) ? (num_cores - 1) : 0u;
        const uint32_t sender_x = static_cast<uint32_t>(phys_start.x);
        const uint32_t sender_y = static_cast<uint32_t>(phys_start.y);

        std::vector<uint32_t> reader_ct_args = {
            Wt,
            do_mcast,
            ready_sem_id,
            valid_sem_id,
            mcast_x0,
            mcast_y0,
            mcast_x1,
            mcast_y1,
            mcast_num_dests,
            sender_x,
            sender_y,
        };
        TensorAccessorArgs(*x.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*w.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_rmsnorm.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        std::vector<uint32_t> writer_ct_args = {Wt, chunk};
        TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_rmsnorm.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        const float inv_d = 1.0f / static_cast<float>(D);
        std::vector<uint32_t> compute_ct_args = {
            Wt,
            chunk,
            std::bit_cast<uint32_t>(inv_d),
            std::bit_cast<uint32_t>(operation_attributes.eps),
        };
        KernelHandle compute_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_rmsnorm.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi2,
                .fp32_dest_acc_en = true,
                .math_approx_mode = false,
                .compile_args = compute_ct_args});

        const uint32_t x_addr = x.buffer()->address();
        const uint32_t w_addr = w.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t row_offset = 0;
        for (const auto& core : cores) {
            const uint32_t n_rows = core_group_1.contains(core) ? num_rows_1 : num_rows_2;
            const uint32_t is_sender = (core.x == 0 && core.y == 0) ? 1u : 0u;
            SetRuntimeArgs(program, reader_id, core, {x_addr, w_addr, row_offset, n_rows, is_sender});
            SetRuntimeArgs(program, compute_id, core, {n_rows});
            SetRuntimeArgs(program, writer_id, core, {out_addr, row_offset, n_rows});
            row_offset += n_rows;
        }

        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id, .writer_kernel_id = writer_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const FusedRmsNormParams& /*operation_attributes*/,
        const FusedRmsNormInputs& tensor_args,
        Tensor& output) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        auto& reader_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& writer_rt = GetRuntimeArgs(program, vars.writer_kernel_id);

        const uint32_t x_addr = tensor_args.x.buffer()->address();
        const uint32_t w_addr = tensor_args.weight.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        for (const auto& core : vars.cores) {
            auto& r = reader_rt[core.x][core.y];
            r[0] = x_addr;
            r[1] = w_addr;

            auto& w = writer_rt[core.x][core.y];
            w[0] = out_addr;
        }
    }
};

struct FusedRmsNormDeviceOperation {
    using operation_attributes_t = FusedRmsNormParams;
    using tensor_args_t = FusedRmsNormInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<FusedRmsNormProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
        TT_FATAL(
            tensor_args.x.layout() == Layout::TILE &&
                (tensor_args.x.dtype() == DataType::BFLOAT16 || tensor_args.x.dtype() == DataType::BFLOAT8_B),
            "fused_rmsnorm requires TILE BFLOAT16 or BFLOAT8_B x");
        TT_FATAL(tensor_args.weight.layout() == Layout::TILE && tensor_args.weight.dtype() == DataType::BFLOAT16,
                 "fused_rmsnorm requires TILE BFLOAT16 weight");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const auto& x = tensor_args.x;
        return tt::tt_metal::TensorSpec(
            x.logical_shape(),
            TensorLayout::fromPaddedShape(
                operation_attributes.output_dtype,
                PageConfig(Layout::TILE),
                operation_attributes.output_mem_config,
                x.logical_shape(),
                x.padded_shape()));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.x.device());
    }
};

}  // namespace fused_rmsnorm_detail

ttnn::Tensor fused_rmsnorm(
    const ttnn::Tensor& x,
    const ttnn::Tensor& weight,
    float eps,
    const std::optional<DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = fused_rmsnorm_detail::FusedRmsNormDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .eps = eps,
            .output_dtype = output_dtype.value_or(DataType::BFLOAT8_B),
            .output_mem_config = memory_config.value_or(x.memory_config())},
        Op::tensor_args_t{.x = x, .weight = weight});
}

namespace fused_cross_kv_fill_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct FusedCrossKvFillParams {
    uint32_t num_heads;
    float eps;
    uint32_t blocks_per_chunk;
};

struct FusedCrossKvFillInputs {
    Tensor ckv;
    Tensor k_norm_w;
    Tensor bidx;
    Tensor k_pool;
    Tensor v_pool;
};

struct FusedCrossKvFillProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const FusedCrossKvFillParams& operation_attributes,
        const FusedCrossKvFillInputs& tensor_args,
        Tensor& /*output*/) {
        Program program{};

        const auto& ckv = tensor_args.ckv;
        const auto& kn = tensor_args.k_norm_w;
        const auto& bidx = tensor_args.bidx;
        const auto& k_pool = tensor_args.k_pool;
        const auto& v_pool = tensor_args.v_pool;

        IDevice* device = ckv.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& s = ckv.padded_shape();  // [B, 1, Tp, 2*H*hd]
        const uint32_t B = ckv.physical_volume() / (s[-2] * s[-1]);
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t Ht = s[-2] / TILE_HEIGHT;
        const uint32_t hd = (s[-1] / 2) / H;
        const uint32_t hd_t = hd / TILE_WIDTH;

        const auto& ps_shape = k_pool.padded_shape();  // [N_pool * nblks, H, blk_sz, hd]
        const uint32_t blk_tiles = ps_shape[-2] / TILE_HEIGHT;
        const uint32_t nblks =
            (operation_attributes.blocks_per_chunk > 0) ? operation_attributes.blocks_per_chunk : (Ht / blk_tiles);
        const uint32_t total_units = B * H * Ht;

        auto [num_cores, all_cores, core_group_1, core_group_2, num_units_1, num_units_2] =
            split_work_to_cores(grid, total_units);

        const tt::DataFormat in_df = datatype_to_dataformat_converter(ckv.dtype());
        const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
        const tt::DataFormat out_df = datatype_to_dataformat_converter(k_pool.dtype());
        const uint32_t bypass_v = (in_df == out_df) ? 1u : 0u;

        auto make_cb = [&](uint32_t cb_idx, uint32_t n_tiles, tt::DataFormat df) {
            const uint32_t tb = tt::tile_size(df);
            CircularBufferConfig cfg =
                CircularBufferConfig(n_tiles * tb, {{cb_idx, df}}).set_page_size(cb_idx, tb);
            CreateCircularBuffer(program, all_cores, cfg);
        };

        make_cb(tt::CBIndex::c_0, 2 * hd_t, in_df);    // cb_k
        make_cb(tt::CBIndex::c_1, 2 * hd_t, in_df);    // cb_v (input / bypass)
        make_cb(tt::CBIndex::c_2, hd_t, bf16_df);      // cb_kn
        make_cb(tt::CBIndex::c_3, 1, bf16_df);         // cb_ones
        make_cb(tt::CBIndex::c_4, 1, bf16_df);         // cb_bidx scratch (2048B >= 64*4)
        make_cb(tt::CBIndex::c_16, 2 * hd_t, out_df);  // cb_k_out
        if (bypass_v == 0) {
            make_cb(tt::CBIndex::c_17, 2 * hd_t, out_df);  // cb_v_out
        }
        make_cb(tt::CBIndex::c_24, 1, bf16_df);        // cb_sq
        make_cb(tt::CBIndex::c_25, 1, bf16_df);        // cb_inv

        std::vector<uint32_t> reader_ct_args = {H, Ht, hd_t};
        TensorAccessorArgs(*ckv.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*kn.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_cross_kv_fill.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        const uint32_t bidx_bytes = bidx.buffer()->page_size();
        std::vector<uint32_t> writer_ct_args = {B, H, Ht, hd_t, blk_tiles, nblks, bypass_v, bidx_bytes};
        TensorAccessorArgs(*k_pool.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*v_pool.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*bidx.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_cross_kv_fill.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        const float inv_hd = 1.0f / static_cast<float>(hd);
        std::vector<uint32_t> compute_ct_args = {
            hd_t,
            std::bit_cast<uint32_t>(inv_hd),
            std::bit_cast<uint32_t>(operation_attributes.eps),
            bypass_v,
        };
        KernelHandle compute_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_cross_kv_fill.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi2,
                .fp32_dest_acc_en = true,
                .math_approx_mode = false,
                .compile_args = compute_ct_args});

        const uint32_t ckv_addr = ckv.buffer()->address();
        const uint32_t kn_addr = kn.buffer()->address();
        const uint32_t k_pool_addr = k_pool.buffer()->address();
        const uint32_t v_pool_addr = v_pool.buffer()->address();
        const uint32_t bidx_addr = bidx.buffer()->address();

        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t unit_offset = 0;
        for (const auto& core : cores) {
            const uint32_t n_units = core_group_1.contains(core) ? num_units_1 : num_units_2;
            SetRuntimeArgs(program, reader_id, core, {ckv_addr, kn_addr, unit_offset, n_units});
            SetRuntimeArgs(program, compute_id, core, {n_units});
            SetRuntimeArgs(program, writer_id, core, {k_pool_addr, v_pool_addr, bidx_addr, unit_offset, n_units});
            unit_offset += n_units;
        }

        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id, .writer_kernel_id = writer_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const FusedCrossKvFillParams& /*operation_attributes*/,
        const FusedCrossKvFillInputs& tensor_args,
        Tensor& /*output*/) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        auto& reader_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& writer_rt = GetRuntimeArgs(program, vars.writer_kernel_id);

        const uint32_t ckv_addr = tensor_args.ckv.buffer()->address();
        const uint32_t kn_addr = tensor_args.k_norm_w.buffer()->address();
        const uint32_t k_pool_addr = tensor_args.k_pool.buffer()->address();
        const uint32_t v_pool_addr = tensor_args.v_pool.buffer()->address();
        const uint32_t bidx_addr = tensor_args.bidx.buffer()->address();

        for (const auto& core : vars.cores) {
            auto& r = reader_rt[core.x][core.y];
            r[0] = ckv_addr;
            r[1] = kn_addr;

            auto& w = writer_rt[core.x][core.y];
            w[0] = k_pool_addr;
            w[1] = v_pool_addr;
            w[2] = bidx_addr;
        }
    }
};

struct FusedCrossKvFillDeviceOperation {
    using operation_attributes_t = FusedCrossKvFillParams;
    using tensor_args_t = FusedCrossKvFillInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<FusedCrossKvFillProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.ckv.layout() == Layout::TILE &&
                     (tensor_args.ckv.dtype() == DataType::BFLOAT16 || tensor_args.ckv.dtype() == DataType::BFLOAT8_B),
                 "fused_cross_kv_norm_fill requires TILE BFLOAT16 or BFLOAT8_B ckv");
        TT_FATAL(tensor_args.k_pool.layout() == Layout::TILE && tensor_args.v_pool.layout() == Layout::TILE,
                 "fused_cross_kv_norm_fill requires TILE k_pool and v_pool");
        const auto& s = tensor_args.ckv.padded_shape();
        TT_FATAL(s[-1] % (2 * operation_attributes.num_heads * TILE_WIDTH) == 0,
                 "ckv width must be divisible by 2 * num_heads * 32");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
        return tensor_args.k_pool.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
        return tensor_args.k_pool;
    }
};

}  // namespace fused_cross_kv_fill_detail

ttnn::Tensor fused_cross_kv_norm_fill(
    const ttnn::Tensor& ckv,
    const ttnn::Tensor& k_norm_w,
    const ttnn::Tensor& bidx,
    const ttnn::Tensor& k_pool,
    const ttnn::Tensor& v_pool,
    uint32_t num_heads,
    float eps,
    uint32_t blocks_per_chunk) {
    using Op = fused_cross_kv_fill_detail::FusedCrossKvFillDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.num_heads = num_heads, .eps = eps, .blocks_per_chunk = blocks_per_chunk},
        Op::tensor_args_t{
            .ckv = ckv,
            .k_norm_w = k_norm_w,
            .bidx = bidx,
            .k_pool = k_pool,
            .v_pool = v_pool});
}

namespace fused_dec_ops_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

// ============================================================
// 1. fused_dec_concat_heads
// ============================================================
struct DecConcatParams {
    uint32_t num_heads;
    MemoryConfig output_mem_config;
};

struct DecConcatInputs {
    Tensor x;
};

struct DecConcatProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const DecConcatParams& operation_attributes,
        const DecConcatInputs& tensor_args,
        Tensor& output) {
        Program program{};
        const auto& x = tensor_args.x;
        IDevice* device = x.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& s = x.logical_shape();  // [1, B_dec, H, hd]
        const uint32_t B_dec = s[1];
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t hd = s[3];
        const uint32_t hd_t = hd / TILE_WIDTH;
        const uint32_t Mt = (B_dec + TILE_HEIGHT - 1) / TILE_HEIGHT;
        const uint32_t Wt = H * hd_t;
        const uint32_t total_tiles = Mt * Wt;

        auto [num_cores, all_cores, core_group_1, core_group_2, n1, n2] =
            split_work_to_cores(grid, total_tiles);

        const tt::DataFormat df = tt::DataFormat::Float16_b;
        const uint32_t tb = tt::tile_size(df);
        CircularBufferConfig cb_cfg =
            CircularBufferConfig(2 * tb, {{tt::CBIndex::c_0, df}}).set_page_size(tt::CBIndex::c_0, tb);
        CreateCircularBuffer(program, all_cores, cb_cfg);

        std::vector<uint32_t> ct_args = {B_dec, H, hd_t};
        TensorAccessorArgs(*x.buffer()).append_to(ct_args);
        TensorAccessorArgs(*output.buffer()).append_to(ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_dec_concat_heads.cpp",
            all_cores,
            ReaderDataMovementConfig(ct_args));

        const uint32_t in_addr = x.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();
        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t off = 0;
        for (const auto& core : cores) {
            const uint32_t nt = core_group_1.contains(core) ? n1 : n2;
            SetRuntimeArgs(program, reader_id, core, {in_addr, out_addr, off, nt});
            off += nt;
        }
        return cached_program_t{std::move(program), {.reader_kernel_id = reader_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const DecConcatParams& /*operation_attributes*/,
        const DecConcatInputs& tensor_args,
        Tensor& output) {
        auto& rt = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader_kernel_id);
        const uint32_t in_addr = tensor_args.x.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();
        for (const auto& core : cached_program.shared_variables.cores) {
            auto& r = rt[core.x][core.y];
            r[0] = in_addr;
            r[1] = out_addr;
        }
    }
};

struct DecConcatDeviceOperation {
    using operation_attributes_t = DecConcatParams;
    using tensor_args_t = DecConcatInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<DecConcatProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.x.layout() == Layout::TILE && tensor_args.x.dtype() == DataType::BFLOAT16,
                 "fused_dec_concat_heads requires TILE BFLOAT16 input");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const auto& s = tensor_args.x.logical_shape();
        const uint32_t B_dec = s[1];
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t hd = s[3];
        return tt::tt_metal::TensorSpec(
            Shape({1, 1, B_dec, H * hd}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), operation_attributes.output_mem_config));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.x.device());
    }
};

// ============================================================
// 2. fused_dec_tiled_argmax
// ============================================================
struct DecArgmaxParams {};

struct DecArgmaxInputs {
    Tensor logits;
    Tensor out_tok;
};

struct DecArgmaxProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const DecArgmaxParams& /*attrs*/,
        const DecArgmaxInputs& tensor_args,
        Tensor& /*output*/) {
        Program program{};
        const auto& logits = tensor_args.logits;
        const auto& out_tok = tensor_args.out_tok;
        IDevice* device = logits.device();
        const auto grid = device->compute_with_storage_grid_size();
        const uint32_t max_cores = grid.x * grid.y;

        const uint32_t B_dec = logits.logical_shape()[-2];
        const uint32_t Mt = logits.padded_shape()[-2] / TILE_HEIGHT;
        const uint32_t Wt = logits.padded_shape()[-1] / TILE_WIDTH;
        const uint32_t G = std::max(1u, std::min(Wt, max_cores / Mt));
        const uint32_t total_cores = Mt * G;

        auto all_cores = tt::tt_metal::num_cores_to_corerangeset(total_cores, grid, true);
        auto cores = corerange_to_cores(all_cores, total_cores, true);

        const tt::DataFormat df = tt::DataFormat::Float16_b;
        const tt::DataFormat f32_df = tt::DataFormat::Float32;
        const uint32_t tb = tt::tile_size(df);
        const uint32_t f32_tb = tt::tile_size(f32_df);
        constexpr uint32_t CHUNK = 4u;
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(2u * CHUNK * tb, {{tt::CBIndex::c_0, df}}).set_page_size(tt::CBIndex::c_0, tb));
        const uint32_t res_bytes = G * 256u;
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(res_bytes, {{tt::CBIndex::c_1, tt::DataFormat::UInt32}})
                .set_page_size(tt::CBIndex::c_1, res_bytes));
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(2u * CHUNK * tb, {{tt::CBIndex::c_2, df}}).set_page_size(tt::CBIndex::c_2, tb));
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(tb, {{tt::CBIndex::c_16, df}}).set_page_size(tt::CBIndex::c_16, tb));
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(f32_tb, {{tt::CBIndex::c_17, f32_df}}).set_page_size(tt::CBIndex::c_17, f32_tb));

        const uint32_t sem_id = CreateSemaphore(program, all_cores, 0);

        std::vector<uint32_t> reader_ct_args = {B_dec, Wt, G, sem_id};
        TensorAccessorArgs(*logits.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*out_tok.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_dec_tiled_argmax.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        std::vector<uint32_t> writer_ct_args = {Wt};
        TensorAccessorArgs(*logits.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_dec_tiled_argmax.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        KernelHandle compute_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_dec_tiled_argmax.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .math_approx_mode = false});

        const uint32_t logits_addr = logits.buffer()->address();
        const uint32_t out_addr = out_tok.buffer()->address();
        const uint32_t base_t = Wt / G;
        const uint32_t rem_t = Wt % G;

        for (uint32_t mt = 0; mt < Mt; ++mt) {
            const CoreCoord red_logical = cores[mt * G];
            const CoreCoord red_phys = device->worker_core_from_logical_core(red_logical);
            uint32_t t_cur = 0;
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t nt = base_t + (g < rem_t ? 1u : 0u);
                const uint32_t t_start = t_cur;
                const uint32_t t_mid = t_start + (nt + 1) / 2;
                const uint32_t t_end = t_start + nt;
                t_cur = t_end;
                const CoreCoord& core = cores[mt * G + g];
                SetRuntimeArgs(
                    program,
                    reader_id,
                    core,
                    {logits_addr,
                     out_addr,
                     mt,
                     g,
                     static_cast<uint32_t>(red_phys.x),
                     static_cast<uint32_t>(red_phys.y),
                     t_start,
                     t_mid,
                     t_end});
                SetRuntimeArgs(program, writer_id, core, {logits_addr, mt, t_mid, t_end});
                SetRuntimeArgs(program, compute_id, core, {t_start, t_mid, t_end});
            }
        }
        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id, .writer_kernel_id = writer_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const DecArgmaxParams& /*attrs*/,
        const DecArgmaxInputs& tensor_args,
        Tensor& /*output*/) {
        auto& r_rt = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader_kernel_id);
        auto& w_rt = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.writer_kernel_id);
        const uint32_t logits_addr = tensor_args.logits.buffer()->address();
        const uint32_t out_addr = tensor_args.out_tok.buffer()->address();
        for (const auto& core : cached_program.shared_variables.cores) {
            auto& r = r_rt[core.x][core.y];
            r[0] = logits_addr;
            r[1] = out_addr;
            w_rt[core.x][core.y][0] = logits_addr;
        }
    }
};

struct DecArgmaxDeviceOperation {
    using operation_attributes_t = DecArgmaxParams;
    using tensor_args_t = DecArgmaxInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<DecArgmaxProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.logits.layout() == Layout::TILE && tensor_args.logits.dtype() == DataType::BFLOAT16,
                 "fused_dec_tiled_argmax requires TILE BFLOAT16 logits");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        return tensor_args.out_tok.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        return tensor_args.out_tok;
    }
};

// ============================================================
// 3. fused_dec_self_qkv_norm_rope
// ============================================================
struct DecSelfQkvParams {
    uint32_t num_heads;
    uint32_t num_kv_heads;
    float eps;
    MemoryConfig q_mem;
    uint32_t blocks_per_user;
    bool update_kv_pool;
    bool has_slot_idx;
};

struct DecSelfQkvInputs {
    Tensor q_lin;
    Tensor k_lin;
    Tensor v_lin;
    Tensor q_norm_w;
    Tensor k_norm_w;
    Tensor pos_i32;
    Tensor cos_tab;
    Tensor sin_tab;
    Tensor trans_mat;
    std::optional<Tensor> k_pool;
    std::optional<Tensor> v_pool;
    std::optional<Tensor> slot_idx;
};

struct DecSelfQkvProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        CBHandle cb_q_out{};
        CBHandle cb_k_out{};
        CBHandle cb_v_out{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const DecSelfQkvParams& operation_attributes,
        const DecSelfQkvInputs& tensor_args,
        std::vector<Tensor>& outputs) {
        Program program{};
        const auto& q_lin = tensor_args.q_lin;
        const uint32_t B_dec = q_lin.logical_shape()[-2];
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t KV = operation_attributes.num_kv_heads;
        const bool is_fused_qkv = (q_lin.buffer() == tensor_args.k_lin.buffer() &&
                                   q_lin.buffer() == tensor_args.v_lin.buffer());
        const uint32_t hd = is_fused_qkv ? (q_lin.logical_shape()[-1] / (H + 2 * KV)) : (q_lin.logical_shape()[-1] / H);
        const uint32_t hd_t = hd / TILE_WIDTH;
        const uint32_t q_wt = is_fused_qkv ? ((H + 2 * KV) * hd_t) : (H * hd_t);
        const uint32_t q_off = 0;
        const uint32_t k_wt = is_fused_qkv ? ((H + 2 * KV) * hd_t) : (KV * hd_t);
        const uint32_t k_off = is_fused_qkv ? (H * hd_t) : 0;
        const uint32_t v_wt = is_fused_qkv ? ((H + 2 * KV) * hd_t) : (KV * hd_t);
        const uint32_t v_off = is_fused_qkv ? ((H + KV) * hd_t) : 0;

        const CoreRangeSet all_cores = operation_attributes.q_mem.shard_spec()->grid;
        const uint32_t n_cores = all_cores.num_cores();
        TT_FATAL(B_dec % n_cores == 0, "fused_dec_self_qkv_norm_rope: B_dec ({}) must be divisible by q_mem cores ({})", B_dec, n_cores);
        const uint32_t U = B_dec / n_cores;
        const uint32_t db = (U > 1u) ? 2u : 1u;
        auto cores = corerange_to_cores(all_cores, n_cores, true);

        const tt::DataFormat df = tt::DataFormat::Float16_b;
        const bool kv_is_bfp8 =
            (operation_attributes.update_kv_pool && tensor_args.k_pool->dtype() == DataType::BFLOAT8_B);
        const bool kv_is_bfp4 =
            (operation_attributes.update_kv_pool && tensor_args.k_pool->dtype() == DataType::BFLOAT4_B);
        const bool kv_is_bfp = kv_is_bfp8 || kv_is_bfp4;
        const tt::DataFormat kv_pool_df =
            kv_is_bfp4 ? tt::DataFormat::Bfp4_b : (kv_is_bfp8 ? tt::DataFormat::Bfp8_b : df);
        const uint32_t kv_bfp8_flag = kv_is_bfp4 ? 2u : (kv_is_bfp8 ? 1u : 0u);
        const uint32_t tb = tt::tile_size(df);
        auto make_cb = [&](uint32_t idx, uint32_t n, tt::DataFormat cdf = tt::DataFormat::Float16_b) {
            const uint32_t ctb = tt::tile_size(cdf);
            return CreateCircularBuffer(
                program, all_cores, CircularBufferConfig(n * ctb, {{idx, cdf}}).set_page_size(idx, ctb));
        };
        auto make_sharded_cb = [&](uint32_t idx, uint32_t n, const Tensor& t) {
            return CreateCircularBuffer(
                program,
                all_cores,
                CircularBufferConfig(n * tb, {{idx, df}})
                    .set_page_size(idx, tb)
                    .set_globally_allocated_address(*t.buffer()));
        };

        make_cb(tt::CBIndex::c_0, db * hd_t);              // cb_x (Q from BRISC)
        make_cb(tt::CBIndex::c_1, hd_t);                   // cb_qn
        make_cb(tt::CBIndex::c_2, 1);                      // cb_ones
        make_cb(tt::CBIndex::c_3, hd_t);                   // cb_kn
        make_cb(tt::CBIndex::c_4, db * hd_t);              // cb_cos
        make_cb(tt::CBIndex::c_5, db * hd_t);              // cb_sin
        make_cb(tt::CBIndex::c_6, 1);                      // cb_trans
        make_cb(tt::CBIndex::c_7, kv_is_bfp ? 5u : 3u);    // cb_scr (pos_stride + optional slot_stride + cos/sin + bfp exp)
        make_cb(tt::CBIndex::c_8, db * hd_t);              // cb_k_in (K from NCRISC)
        if (kv_is_bfp) {
            make_cb(tt::CBIndex::c_9, db * hd_t);          // cb_v_in (V BF16 from NCRISC -> TRISC packs BFP8/BFP4!)
        }
        CBHandle cb_q_out = make_sharded_cb(tt::CBIndex::c_16, U * hd_t, outputs[0]);
        CBHandle cb_k_out{};
        CBHandle cb_v_out{};
        if (operation_attributes.update_kv_pool) {
            cb_k_out = make_cb(tt::CBIndex::c_17, db * hd_t, kv_pool_df);
            cb_v_out = make_cb(tt::CBIndex::c_18, kv_is_bfp ? (db * hd_t) : hd_t, kv_pool_df);
        } else {
            cb_k_out = make_sharded_cb(tt::CBIndex::c_17, U * hd_t, outputs[1]);
            cb_v_out = make_sharded_cb(tt::CBIndex::c_18, U * hd_t, outputs[2]);
        }
        make_cb(tt::CBIndex::c_24, 1);        // cb_sq
        make_cb(tt::CBIndex::c_25, 1);        // cb_inv
        make_cb(tt::CBIndex::c_26, hd_t);     // cb_norm
        make_cb(tt::CBIndex::c_27, hd_t);     // cb_rot

        std::vector<uint32_t> reader_ct_args = {H, hd_t, q_wt, q_off, U};
        TensorAccessorArgs(*tensor_args.q_lin.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*tensor_args.q_norm_w.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_dec_qkv_norm_rope.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        const uint32_t pos_bytes = tensor_args.pos_i32.buffer()->page_size();
        const uint32_t update_flag = operation_attributes.update_kv_pool ? 1u : 0u;
        const uint32_t has_slot_flag = operation_attributes.has_slot_idx ? 1u : 0u;
        const uint32_t blk_tiles =
            operation_attributes.update_kv_pool ? (tensor_args.k_pool->padded_shape()[-2] / TILE_HEIGHT) : 0u;
        std::vector<uint32_t> writer_ct_args = {
            H, KV, hd_t, pos_bytes, k_wt, k_off, v_wt, v_off, update_flag, operation_attributes.blocks_per_user, blk_tiles, U, kv_bfp8_flag, has_slot_flag};
        TensorAccessorArgs(*tensor_args.k_lin.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*tensor_args.v_lin.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*tensor_args.k_norm_w.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*tensor_args.pos_i32.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*tensor_args.cos_tab.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*tensor_args.sin_tab.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*tensor_args.trans_mat.buffer()).append_to(writer_ct_args);
        if (operation_attributes.update_kv_pool) {
            TensorAccessorArgs(*tensor_args.k_pool->buffer()).append_to(writer_ct_args);
            TensorAccessorArgs(*tensor_args.v_pool->buffer()).append_to(writer_ct_args);
            if (operation_attributes.has_slot_idx) {
                TensorAccessorArgs(*tensor_args.slot_idx->buffer()).append_to(writer_ct_args);
            }
        }

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_dec_qkv_norm_rope.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        const float inv_hd = 1.0f / static_cast<float>(hd);
        std::vector<uint32_t> compute_ct_args = {
            1u,
            hd_t,
            std::bit_cast<uint32_t>(inv_hd),
            std::bit_cast<uint32_t>(operation_attributes.eps),
            U,
            kv_bfp8_flag,
        };
        CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_dec_qkv_norm_rope.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi2,
                .fp32_dest_acc_en = true,
                .math_approx_mode = false,
                .compile_args = compute_ct_args});

        const uint32_t q_addr = tensor_args.q_lin.buffer()->address();
        const uint32_t qn_addr = tensor_args.q_norm_w.buffer()->address();
        const uint32_t k_addr = tensor_args.k_lin.buffer()->address();
        const uint32_t v_addr = tensor_args.v_lin.buffer()->address();
        const uint32_t kn_addr = tensor_args.k_norm_w.buffer()->address();
        const uint32_t pos_addr = tensor_args.pos_i32.buffer()->address();
        const uint32_t cos_addr = tensor_args.cos_tab.buffer()->address();
        const uint32_t sin_addr = tensor_args.sin_tab.buffer()->address();
        const uint32_t trans_addr = tensor_args.trans_mat.buffer()->address();

        const uint32_t kpool_addr = operation_attributes.update_kv_pool ? tensor_args.k_pool->buffer()->address() : 0u;
        const uint32_t vpool_addr = operation_attributes.update_kv_pool ? tensor_args.v_pool->buffer()->address() : 0u;
        const uint32_t slot_addr =
            (operation_attributes.update_kv_pool && operation_attributes.has_slot_idx) ? tensor_args.slot_idx->buffer()->address() : 0u;
        for (uint32_t ci = 0; ci < n_cores; ++ci) {
            const uint32_t b_start = ci * U;
            SetRuntimeArgs(program, reader_id, cores[ci], {q_addr, qn_addr, b_start});
            if (operation_attributes.update_kv_pool) {
                SetRuntimeArgs(
                    program,
                    writer_id,
                    cores[ci],
                    {b_start, k_addr, v_addr, kn_addr, pos_addr, cos_addr, sin_addr, trans_addr, kpool_addr, vpool_addr, slot_addr});
            } else {
                SetRuntimeArgs(
                    program, writer_id, cores[ci], {b_start, k_addr, v_addr, kn_addr, pos_addr, cos_addr, sin_addr, trans_addr});
            }
        }

        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id,
             .writer_kernel_id = writer_id,
             .cb_q_out = cb_q_out,
             .cb_k_out = cb_k_out,
             .cb_v_out = cb_v_out,
             .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const DecSelfQkvParams& attrs,
        const DecSelfQkvInputs& tensor_args,
        std::vector<Tensor>& outputs) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        UpdateDynamicCircularBufferAddress(program, vars.cb_q_out, *outputs[0].buffer());
        if (!attrs.update_kv_pool) {
            UpdateDynamicCircularBufferAddress(program, vars.cb_k_out, *outputs[1].buffer());
            UpdateDynamicCircularBufferAddress(program, vars.cb_v_out, *outputs[2].buffer());
        }

        auto& r_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& w_rt = GetRuntimeArgs(program, vars.writer_kernel_id);
        const uint32_t q_addr = tensor_args.q_lin.buffer()->address();
        const uint32_t qn_addr = tensor_args.q_norm_w.buffer()->address();
        const uint32_t k_addr = tensor_args.k_lin.buffer()->address();
        const uint32_t v_addr = tensor_args.v_lin.buffer()->address();
        const uint32_t kn_addr = tensor_args.k_norm_w.buffer()->address();
        const uint32_t pos_addr = tensor_args.pos_i32.buffer()->address();
        const uint32_t cos_addr = tensor_args.cos_tab.buffer()->address();
        const uint32_t sin_addr = tensor_args.sin_tab.buffer()->address();
        const uint32_t trans_addr = tensor_args.trans_mat.buffer()->address();
        const uint32_t kpool_addr = attrs.update_kv_pool ? tensor_args.k_pool->buffer()->address() : 0u;
        const uint32_t vpool_addr = attrs.update_kv_pool ? tensor_args.v_pool->buffer()->address() : 0u;
        const uint32_t slot_addr = (attrs.update_kv_pool && attrs.has_slot_idx) ? tensor_args.slot_idx->buffer()->address() : 0u;
        for (const auto& core : vars.cores) {
            auto& r = r_rt[core.x][core.y];
            r[0] = q_addr;
            r[1] = qn_addr;
            auto& w = w_rt[core.x][core.y];
            w[1] = k_addr;
            w[2] = v_addr;
            w[3] = kn_addr;
            w[4] = pos_addr;
            w[5] = cos_addr;
            w[6] = sin_addr;
            w[7] = trans_addr;
            if (attrs.update_kv_pool) {
                w[8] = kpool_addr;
                w[9] = vpool_addr;
                w[10] = slot_addr;
            }
        }
    }
};

struct DecSelfQkvDeviceOperation {
    using operation_attributes_t = DecSelfQkvParams;
    using tensor_args_t = DecSelfQkvInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    using program_factory_t = std::variant<DecSelfQkvProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.q_lin.layout() == Layout::TILE && tensor_args.q_lin.dtype() == DataType::BFLOAT16,
                 "fused_dec_self_qkv_norm_rope requires TILE BFLOAT16 q_lin");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const uint32_t B_dec = tensor_args.q_lin.logical_shape()[-2];
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t KV = operation_attributes.num_kv_heads;
        const bool is_fused_qkv = (tensor_args.q_lin.buffer() == tensor_args.k_lin.buffer() &&
                                   tensor_args.q_lin.buffer() == tensor_args.v_lin.buffer());
        const uint32_t hd = is_fused_qkv
                                ? (tensor_args.q_lin.logical_shape()[-1] / (H + 2 * KV))
                                : (tensor_args.q_lin.logical_shape()[-1] / H);
        tt::tt_metal::TensorSpec q_spec(
            Shape({1, B_dec, H, hd}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), operation_attributes.q_mem));
        if (operation_attributes.update_kv_pool) {
            return {q_spec};
        }
        tt::tt_metal::TensorSpec kv_spec(
            Shape({1, B_dec, KV, hd}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), operation_attributes.q_mem));
        return {q_spec, kv_spec, kv_spec};
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        auto specs = compute_output_specs(operation_attributes, tensor_args);
        auto* dev = tensor_args.q_lin.device();
        if (operation_attributes.update_kv_pool) {
            return {create_device_tensor(specs[0], dev)};
        }
        return {create_device_tensor(specs[0], dev), create_device_tensor(specs[1], dev), create_device_tensor(specs[2], dev)};
    }
};

// ============================================================
// 4. fused_dec_cross_q_norm
// ============================================================
struct DecCrossQParams {
    uint32_t num_heads;
    float eps;
    MemoryConfig q_mem;
};

struct DecCrossQInputs {
    Tensor cq_lin;
    Tensor cq_norm_w;
};

struct DecCrossQProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        CBHandle cb_q_out{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const DecCrossQParams& operation_attributes,
        const DecCrossQInputs& tensor_args,
        Tensor& output) {
        Program program{};
        const auto& cq_lin = tensor_args.cq_lin;
        const uint32_t B_dec = cq_lin.logical_shape()[-2];
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t hd = cq_lin.logical_shape()[-1] / H;
        const uint32_t hd_t = hd / TILE_WIDTH;

        const CoreRangeSet all_cores = operation_attributes.q_mem.shard_spec()->grid;
        const uint32_t n_cores = all_cores.num_cores();
        TT_FATAL(B_dec % n_cores == 0, "fused_dec_cross_q_norm: B_dec ({}) must be divisible by q_mem cores ({})", B_dec, n_cores);
        const uint32_t U = B_dec / n_cores;
        const uint32_t db = (U > 1u) ? 2u : 1u;
        auto cores = corerange_to_cores(all_cores, n_cores, true);

        const tt::DataFormat df = tt::DataFormat::Float16_b;
        const uint32_t tb = tt::tile_size(df);
        auto make_cb = [&](uint32_t idx, uint32_t n) {
            return CreateCircularBuffer(
                program, all_cores, CircularBufferConfig(n * tb, {{idx, df}}).set_page_size(idx, tb));
        };

        make_cb(tt::CBIndex::c_0, db * hd_t);  // cb_x
        make_cb(tt::CBIndex::c_1, hd_t);       // cb_qn
        make_cb(tt::CBIndex::c_2, 1);          // cb_ones
        CBHandle cb_q_out = CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(U * hd_t * tb, {{tt::CBIndex::c_16, df}})
                .set_page_size(tt::CBIndex::c_16, tb)
                .set_globally_allocated_address(*output.buffer()));
        make_cb(tt::CBIndex::c_24, 1);    // cb_sq
        make_cb(tt::CBIndex::c_25, 1);    // cb_inv

        std::vector<uint32_t> reader_ct_args = {H, hd_t, H * hd_t, 0u, U};
        TensorAccessorArgs(*tensor_args.cq_lin.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*tensor_args.cq_norm_w.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_dec_qkv_norm_rope.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        const float inv_hd = 1.0f / static_cast<float>(hd);
        std::vector<uint32_t> compute_ct_args = {
            0u,
            hd_t,
            std::bit_cast<uint32_t>(inv_hd),
            std::bit_cast<uint32_t>(operation_attributes.eps),
            U,
            0u,
        };
        CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_dec_qkv_norm_rope.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi2,
                .fp32_dest_acc_en = true,
                .math_approx_mode = false,
                .compile_args = compute_ct_args});

        const uint32_t q_addr = tensor_args.cq_lin.buffer()->address();
        const uint32_t qn_addr = tensor_args.cq_norm_w.buffer()->address();
        for (uint32_t ci = 0; ci < n_cores; ++ci) {
            SetRuntimeArgs(program, reader_id, cores[ci], {q_addr, qn_addr, ci * U});
        }

        return cached_program_t{
            std::move(program), {.reader_kernel_id = reader_id, .cb_q_out = cb_q_out, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const DecCrossQParams& /*attrs*/,
        const DecCrossQInputs& tensor_args,
        Tensor& output) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        UpdateDynamicCircularBufferAddress(program, vars.cb_q_out, *output.buffer());

        auto& rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        const uint32_t q_addr = tensor_args.cq_lin.buffer()->address();
        const uint32_t qn_addr = tensor_args.cq_norm_w.buffer()->address();
        for (const auto& core : vars.cores) {
            auto& r = rt[core.x][core.y];
            r[0] = q_addr;
            r[1] = qn_addr;
        }
    }
};

struct DecCrossQDeviceOperation {
    using operation_attributes_t = DecCrossQParams;
    using tensor_args_t = DecCrossQInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<DecCrossQProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.cq_lin.layout() == Layout::TILE && tensor_args.cq_lin.dtype() == DataType::BFLOAT16,
                 "fused_dec_cross_q_norm requires TILE BFLOAT16 cq_lin");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        const uint32_t B_dec = tensor_args.cq_lin.logical_shape()[-2];
        const uint32_t H = operation_attributes.num_heads;
        const uint32_t hd = tensor_args.cq_lin.logical_shape()[-1] / H;
        return tt::tt_metal::TensorSpec(
            Shape({1, B_dec, H, hd}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), operation_attributes.q_mem));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.cq_lin.device());
    }
};

}  // namespace fused_dec_ops_detail

ttnn::Tensor fused_dec_concat_heads(
    const ttnn::Tensor& x,
    uint32_t num_heads,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = fused_dec_ops_detail::DecConcatDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .num_heads = num_heads,
            .output_mem_config = memory_config.value_or(x.memory_config())},
        Op::tensor_args_t{.x = x});
}

ttnn::Tensor fused_dec_tiled_argmax(
    const ttnn::Tensor& logits,
    const ttnn::Tensor& out_tok) {
    using Op = fused_dec_ops_detail::DecArgmaxDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{},
        Op::tensor_args_t{.logits = logits, .out_tok = out_tok});
}

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> fused_dec_self_qkv_norm_rope(
    const ttnn::Tensor& q_lin,
    const ttnn::Tensor& k_lin,
    const ttnn::Tensor& v_lin,
    const ttnn::Tensor& q_norm_w,
    const ttnn::Tensor& k_norm_w,
    const ttnn::Tensor& pos_i32,
    const ttnn::Tensor& cos_tab,
    const ttnn::Tensor& sin_tab,
    const ttnn::Tensor& trans_mat,
    const MemoryConfig& q_mem,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float eps,
    const std::optional<ttnn::Tensor>& k_pool,
    const std::optional<ttnn::Tensor>& v_pool,
    uint32_t blocks_per_user,
    const std::optional<ttnn::Tensor>& slot_idx) {
    using Op = fused_dec_ops_detail::DecSelfQkvDeviceOperation;
    const bool update_kv_pool = k_pool.has_value() && v_pool.has_value();
    const bool has_slot_idx = update_kv_pool && slot_idx.has_value();
    auto out = ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .eps = eps,
            .q_mem = q_mem,
            .blocks_per_user = blocks_per_user,
            .update_kv_pool = update_kv_pool,
            .has_slot_idx = has_slot_idx},
        Op::tensor_args_t{
            .q_lin = q_lin,
            .k_lin = k_lin,
            .v_lin = v_lin,
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .pos_i32 = pos_i32,
            .cos_tab = cos_tab,
            .sin_tab = sin_tab,
            .trans_mat = trans_mat,
            .k_pool = k_pool,
            .v_pool = v_pool,
            .slot_idx = slot_idx});
    if (update_kv_pool) {
        return {out[0], out[0], out[0]};
    }
    return {out[0], out[1], out[2]};
}

ttnn::Tensor fused_dec_cross_q_norm(
    const ttnn::Tensor& cq_lin,
    const ttnn::Tensor& cq_norm_w,
    const MemoryConfig& q_mem,
    uint32_t num_heads,
    float eps) {
    using Op = fused_dec_ops_detail::DecCrossQDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.num_heads = num_heads, .eps = eps, .q_mem = q_mem},
        Op::tensor_args_t{.cq_lin = cq_lin, .cq_norm_w = cq_norm_w});
}

namespace fused_sub_repack_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct SubRepackParams {
    uint32_t Tp;
    MemoryConfig output_mem_config;
};

struct SubRepackInputs {
    Tensor x;
    Tensor sub_lens;
};

struct SubRepackProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const SubRepackParams& attrs,
        const SubRepackInputs& tensor_args,
        Tensor& output) {
        Program program{};
        const auto& x = tensor_args.x;
        const auto& sub_lens = tensor_args.sub_lens;
        IDevice* device = x.device();
        const auto grid = device->compute_with_storage_grid_size();

        const auto& xs = x.padded_shape();  // [B, 1, Tp*16, 256]
        const uint32_t C = xs[-1];
        const uint32_t H_in = xs[-2];
        const uint32_t B = x.physical_volume() / (H_in * C);
        const uint32_t Tp = attrs.Tp;
        const uint32_t Ht = Tp / TILE_HEIGHT;
        const uint32_t Ct = C / TILE_WIDTH;
        const uint32_t F = H_in / Tp;
        const uint32_t total_units = B * Ht * Ct;

        auto [num_cores, all_cores, core_group_1, core_group_2, n1, n2] =
            split_work_to_cores(grid, total_units);

        const tt::DataFormat df = datatype_to_dataformat_converter(x.dtype());
        const uint32_t is_bfp8 = (x.dtype() == DataType::BFLOAT8_B) ? 1u : 0u;
        const uint32_t tb = tt::tile_size(df);
        const uint32_t lens_stride = sub_lens.buffer()->aligned_page_size();
        // BRISC CBs (c_0, c_1, c_2) and NCRISC CBs (c_3, c_4, c_5)
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(16 * tb, {{tt::CBIndex::c_0, df}}).set_page_size(tt::CBIndex::c_0, tb));
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(4 * tb, {{tt::CBIndex::c_1, df}}).set_page_size(tt::CBIndex::c_1, tb));
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(B * lens_stride, {{tt::CBIndex::c_2, tt::DataFormat::Int32}})
                .set_page_size(tt::CBIndex::c_2, lens_stride));
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(16 * tb, {{tt::CBIndex::c_3, df}}).set_page_size(tt::CBIndex::c_3, tb));
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(4 * tb, {{tt::CBIndex::c_4, df}}).set_page_size(tt::CBIndex::c_4, tb));
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(B * lens_stride, {{tt::CBIndex::c_5, tt::DataFormat::Int32}})
                .set_page_size(tt::CBIndex::c_5, lens_stride));

        std::vector<uint32_t> ct_args = {B, Ht, Ct, F, lens_stride, is_bfp8};
        TensorAccessorArgs(*x.buffer()).append_to(ct_args);
        TensorAccessorArgs(*sub_lens.buffer()).append_to(ct_args);
        TensorAccessorArgs(*output.buffer()).append_to(ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_subsampler_repack.cpp",
            all_cores,
            ReaderDataMovementConfig(ct_args));
        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_subsampler_repack.cpp",
            all_cores,
            WriterDataMovementConfig(ct_args));

        const uint32_t x_addr = x.buffer()->address();
        const uint32_t lens_addr = sub_lens.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();
        auto cores = corerange_to_cores(all_cores, num_cores, true);
        uint32_t u_off = 0;
        for (const auto& core : cores) {
            const uint32_t nu = core_group_1.contains(core) ? n1 : n2;
            const uint32_t nu0 = (nu + 1u) / 2u;
            const uint32_t nu1 = nu - nu0;
            SetRuntimeArgs(program, reader_id, core, {x_addr, lens_addr, out_addr, u_off, nu0});
            SetRuntimeArgs(program, writer_id, core, {x_addr, lens_addr, out_addr, u_off + nu0, nu1});
            u_off += nu;
        }
        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id, .writer_kernel_id = writer_id, .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const SubRepackParams& /*attrs*/,
        const SubRepackInputs& tensor_args,
        Tensor& output) {
        auto& r_rt = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.reader_kernel_id);
        auto& w_rt = GetRuntimeArgs(cached_program.program, cached_program.shared_variables.writer_kernel_id);
        const uint32_t x_addr = tensor_args.x.buffer()->address();
        const uint32_t lens_addr = tensor_args.sub_lens.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();
        for (const auto& core : cached_program.shared_variables.cores) {
            auto& r = r_rt[core.x][core.y];
            r[0] = x_addr;
            r[1] = lens_addr;
            r[2] = out_addr;
            auto& w = w_rt[core.x][core.y];
            w[0] = x_addr;
            w[1] = lens_addr;
            w[2] = out_addr;
        }
    }
};

struct SubRepackDeviceOperation {
    using operation_attributes_t = SubRepackParams;
    using tensor_args_t = SubRepackInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<SubRepackProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
        TT_FATAL(
            tensor_args.x.layout() == Layout::TILE &&
                (tensor_args.x.dtype() == DataType::BFLOAT16 || tensor_args.x.dtype() == DataType::BFLOAT8_B),
            "fused_subsampler_repack requires TILE BFLOAT16 or BFLOAT8_B x");
        const auto& xs = tensor_args.x.padded_shape();
        TT_FATAL(xs[-2] == attrs.Tp * 16, "fused_subsampler_repack expects H_in == Tp * 16");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
        const auto& xs = tensor_args.x.padded_shape();
        const uint32_t C = xs[-1];
        const uint32_t B = tensor_args.x.physical_volume() / (xs[-2] * C);
        return tt::tt_metal::TensorSpec(
            Shape({B, 1, attrs.Tp, 16 * C}),
            TensorLayout(tensor_args.x.dtype(), PageConfig(Layout::TILE), attrs.output_mem_config));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.x.device());
    }
};

}  // namespace fused_sub_repack_detail

ttnn::Tensor fused_subsampler_repack(
    const ttnn::Tensor& x,
    const ttnn::Tensor& sub_lens,
    uint32_t Tp,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = fused_sub_repack_detail::SubRepackDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.Tp = Tp, .output_mem_config = memory_config.value_or(x.memory_config())},
        Op::tensor_args_t{.x = x, .sub_lens = sub_lens});
}

namespace fused_dec_cross_sdpa_detail {

using namespace tt::constants;
using namespace tt::tt_metal;

struct DecCrossSdpaParams {
    uint32_t blocks_per_chunk;
    float scale;
    MemoryConfig output_mem_config;
};

struct DecCrossSdpaInputs {
    Tensor q;
    Tensor k_pool;
    Tensor v_pool;
    Tensor slot_idx;
    Tensor valid_pos;
};

struct DecCrossSdpaProgramFactory {
    struct shared_variables_t {
        KernelHandle reader_kernel_id{};
        KernelHandle writer_kernel_id{};
        CBHandle cb_q_handle{};
        std::vector<CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const DecCrossSdpaParams& attrs,
        const DecCrossSdpaInputs& tensor_args,
        Tensor& output) {
        Program program{};
        const auto& q = tensor_args.q;
        const auto& k_pool = tensor_args.k_pool;
        const auto& v_pool = tensor_args.v_pool;
        const auto& slot_idx = tensor_args.slot_idx;
        const auto& valid_pos = tensor_args.valid_pos;

        const auto& qs = q.logical_shape();  // [1, B_dec, H, hd]
        const uint32_t B_dec = qs[1];
        const uint32_t H = qs[2];
        const uint32_t KV = k_pool.logical_shape()[1];
        const uint32_t hd = qs[3];
        const uint32_t DHt = hd / TILE_WIDTH;
        const uint32_t blk_tiles = k_pool.padded_shape()[-2] / TILE_HEIGHT;
        const uint32_t max_tiles = attrs.blocks_per_chunk * blk_tiles;
        const uint32_t Sk = (KV == 4u) ? 4u : ((max_tiles == 14u) ? 14u : 4u);

        const auto shard_spec = q.shard_spec().value();
        const CoreRangeSet all_cores = shard_spec.grid;
        const uint32_t n_cores = all_cores.num_cores();
        TT_FATAL(B_dec % n_cores == 0, "fused_dec_cross_sdpa: B_dec ({}) must be divisible by q grid cores ({})", B_dec, n_cores);
        const uint32_t U = B_dec / n_cores;
        const uint32_t db = (U > 1u) ? 2u : 1u;
        const bool rm_orient = shard_spec.orientation == ShardOrientation::ROW_MAJOR;
        auto cores = corerange_to_cores(all_cores, n_cores, rm_orient);

        const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
        const tt::DataFormat kv_df = datatype_to_dataformat_converter(k_pool.dtype());
        const uint32_t bf16_tb = tt::tile_size(bf16_df);

        // c_0: locally-sharded Q (aliased directly to q's L1 buffer, U * DHt tiles!)
        CircularBufferConfig cb_q_cfg =
            CircularBufferConfig(U * DHt * bf16_tb, {{tt::CBIndex::c_0, bf16_df}})
                .set_page_size(tt::CBIndex::c_0, bf16_tb)
                .set_globally_allocated_address(*q.buffer());
        CBHandle cb_q_handle = CreateCircularBuffer(program, all_cores, cb_q_cfg);

        auto make_cb = [&](uint32_t cb_idx, uint32_t n_tiles, tt::DataFormat df) {
            const uint32_t tb = tt::tile_size(df);
            CreateCircularBuffer(
                program, all_cores, CircularBufferConfig(n_tiles * tb, {{cb_idx, df}}).set_page_size(cb_idx, tb));
        };

        const uint32_t vec_stride = ((B_dec * 4u) + 63u) & ~63u;
        const uint32_t scratch_bytes = 2u * vec_stride;
        const uint32_t writer_scratch_bytes = 2u * vec_stride + 64u;

        make_cb(tt::CBIndex::c_1, 2u * Sk * DHt, kv_df);     // cb_k (double-buffered KV tiles)
        make_cb(tt::CBIndex::c_2, 2u * Sk * DHt, kv_df);     // cb_v (double-buffered KV tiles)
        make_cb(tt::CBIndex::c_3, db * Sk, bf16_df);         // cb_mask (double-buffered for U>1)
        make_cb(tt::CBIndex::c_5, 1, bf16_df);               // cb_identity_scale (1 BF16 tile of 1.0f)
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(scratch_bytes, {{tt::CBIndex::c_6, tt::DataFormat::UInt32}})
                .set_page_size(tt::CBIndex::c_6, scratch_bytes));
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(writer_scratch_bytes, {{tt::CBIndex::c_7, tt::DataFormat::UInt32}})
                .set_page_size(tt::CBIndex::c_7, writer_scratch_bytes));
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(db * 64u, {{tt::CBIndex::c_15, tt::DataFormat::UInt32}})
                .set_page_size(tt::CBIndex::c_15, 64u));

        make_cb(tt::CBIndex::c_16, KV * DHt, bf16_df);       // cb_out_final (KV * 4 BF16 tiles)
        make_cb(tt::CBIndex::c_24, Sk, bf16_df);             // cb_qk_im
        make_cb(tt::CBIndex::c_25, DHt, bf16_df);            // cb_out_buf0
        make_cb(tt::CBIndex::c_26, DHt, bf16_df);            // cb_out_buf1
        make_cb(tt::CBIndex::c_27, 1, bf16_df);              // cb_max_1
        make_cb(tt::CBIndex::c_28, 1, bf16_df);              // cb_max_2
        make_cb(tt::CBIndex::c_29, 1, bf16_df);              // cb_sum_1
        make_cb(tt::CBIndex::c_30, 1, bf16_df);              // cb_sum_2
        make_cb(tt::CBIndex::c_31, 1, bf16_df);              // cb_exp_max_diff

        std::vector<uint32_t> reader_ct_args = {B_dec, H, KV, DHt, attrs.blocks_per_chunk, blk_tiles, Sk, U};
        TensorAccessorArgs(*k_pool.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*slot_idx.buffer()).append_to(reader_ct_args);
        TensorAccessorArgs(*valid_pos.buffer()).append_to(reader_ct_args);

        KernelHandle reader_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/reader_fused_dec_cross_sdpa.cpp",
            all_cores,
            ReaderDataMovementConfig(reader_ct_args));

        std::vector<uint32_t> writer_ct_args = {B_dec, H, KV, DHt, attrs.blocks_per_chunk, blk_tiles, Sk, U};
        TensorAccessorArgs(*v_pool.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*slot_idx.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*valid_pos.buffer()).append_to(writer_ct_args);
        TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);

        KernelHandle writer_id = CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/writer_fused_dec_cross_sdpa.cpp",
            all_cores,
            WriterDataMovementConfig(writer_ct_args));

        std::vector<uint32_t> compute_ct_args = {KV, DHt, Sk, std::bit_cast<uint32_t>(attrs.scale), U};
        CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/compute_fused_dec_cross_sdpa.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = (kv_df == tt::DataFormat::Bfp4_b) ? MathFidelity::LoFi : MathFidelity::HiFi2,
                .fp32_dest_acc_en = false,
                .math_approx_mode = true,
                .compile_args = compute_ct_args});

        const uint32_t k_addr = k_pool.buffer()->address();
        const uint32_t v_addr = v_pool.buffer()->address();
        const uint32_t slot_addr = slot_idx.buffer()->address();
        const uint32_t valid_addr = valid_pos.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        for (uint32_t ci = 0; ci < n_cores; ++ci) {
            const CoreCoord& core = cores[ci];
            const uint32_t b_start = ci * U;
            SetRuntimeArgs(program, reader_id, core, {k_addr, slot_addr, valid_addr, b_start});
            SetRuntimeArgs(program, writer_id, core, {v_addr, slot_addr, valid_addr, out_addr, b_start, ci});
        }
        return cached_program_t{
            std::move(program),
            {.reader_kernel_id = reader_id,
             .writer_kernel_id = writer_id,
             .cb_q_handle = cb_q_handle,
             .cores = std::move(cores)}};
    }

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const DecCrossSdpaParams& /*attrs*/,
        const DecCrossSdpaInputs& tensor_args,
        Tensor& output) {
        auto& program = cached_program.program;
        const auto& vars = cached_program.shared_variables;
        UpdateDynamicCircularBufferAddress(program, vars.cb_q_handle, *tensor_args.q.buffer());

        auto& r_rt = GetRuntimeArgs(program, vars.reader_kernel_id);
        auto& w_rt = GetRuntimeArgs(program, vars.writer_kernel_id);
        const uint32_t k_addr = tensor_args.k_pool.buffer()->address();
        const uint32_t v_addr = tensor_args.v_pool.buffer()->address();
        const uint32_t slot_addr = tensor_args.slot_idx.buffer()->address();
        const uint32_t valid_addr = tensor_args.valid_pos.buffer()->address();
        const uint32_t out_addr = output.buffer()->address();

        for (const auto& core : vars.cores) {
            auto& r = r_rt[core.x][core.y];
            r[0] = k_addr;
            r[1] = slot_addr;
            r[2] = valid_addr;
            auto& w = w_rt[core.x][core.y];
            w[0] = v_addr;
            w[1] = slot_addr;
            w[2] = valid_addr;
            w[3] = out_addr;
        }
    }
};

struct DecCrossSdpaDeviceOperation {
    using operation_attributes_t = DecCrossSdpaParams;
    using tensor_args_t = DecCrossSdpaInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<DecCrossSdpaProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        TT_FATAL(tensor_args.q.is_sharded() && tensor_args.q.layout() == Layout::TILE,
                 "fused_dec_cross_sdpa requires sharded TILE q");
        TT_FATAL(tensor_args.k_pool.layout() == Layout::TILE && tensor_args.v_pool.layout() == Layout::TILE,
                 "fused_dec_cross_sdpa requires TILE k_pool and v_pool");
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
        const auto& qs = tensor_args.q.logical_shape();  // [1, B_dec, H, hd]
        return tt::tt_metal::TensorSpec(
            Shape({1, 1, qs[1], qs[2] * qs[3]}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), attrs.output_mem_config));
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
        return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.q.device());
    }
};

}  // namespace fused_dec_cross_sdpa_detail

ttnn::Tensor fused_dec_cross_sdpa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k_pool,
    const ttnn::Tensor& v_pool,
    const ttnn::Tensor& slot_idx,
    const ttnn::Tensor& valid_pos,
    uint32_t blocks_per_chunk,
    float scale,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = fused_dec_cross_sdpa_detail::DecCrossSdpaDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .blocks_per_chunk = blocks_per_chunk,
            .scale = scale,
            .output_mem_config = memory_config.value_or(L1_MEMORY_CONFIG)},
        Op::tensor_args_t{
            .q = q,
            .k_pool = k_pool,
            .v_pool = v_pool,
            .slot_idx = slot_idx,
            .valid_pos = valid_pos});
}

}  // namespace ttnn
