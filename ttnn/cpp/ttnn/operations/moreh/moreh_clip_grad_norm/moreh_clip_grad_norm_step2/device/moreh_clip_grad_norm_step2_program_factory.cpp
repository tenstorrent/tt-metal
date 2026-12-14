// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <vector>

#include "moreh_clip_grad_norm_step2_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::moreh::moreh_clip_grad_norm_step2 {

using namespace tt::tt_metal;

std::tuple<uint32_t, float, bool> get_p_decimal_p_is_negative(float ord) {
    auto p = std::floor(ord);
    auto fractional_part = ord - p;
    const bool p_is_negative = p < 0.0f;
    uint32_t integer_part = static_cast<uint32_t>(std::abs(p));
    return std::make_tuple(integer_part, fractional_part, p_is_negative);
}

static constexpr const char* READER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
    "reader_moreh_clip_grad_norm_step2.cpp";
static constexpr const char* WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
    "writer_moreh_clip_grad_norm_step2.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
    "moreh_clip_grad_norm_step2_kernel.cpp";

ProgramDescriptor MorehClipGradNormStep2Operation::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& total_norm) {
    const auto& tmp_pow_sum = tensor_args.tmp_pow_sum;
    auto norm_type = operation_attributes.norm_type;

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    auto* device = tmp_pow_sum.device();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto num_tiles = tmp_pow_sum.physical_volume() / tt::constants::TILE_HW;

    auto [p, decimal, p_is_negative] = get_p_decimal_p_is_negative(1.0f / norm_type);
    const auto recip_p = std::bit_cast<uint32_t>(1.0f / norm_type);

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    CoreCoord single_core = {0, 0};
    CoreRangeSet core_set(CoreRange(single_core, single_core));

    ////////////////////////////////////////////////////////////////////////////
    //                         CircularBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t in0_t = 1;  // input(==tmp_pow_sum)
    const uint32_t in1_t = 1;  // decimal

    // x^p * exp(log(x) * decimal)
    const uint32_t out0_t = 1;  // output(==total_norm)

    const uint32_t im0_t = 1;  // Sum[tmp_pow_sum](==x)
    const uint32_t im1_t = 1;  // x^p
    const uint32_t im2_t = 1;  // log(x)
    const uint32_t im3_t = 1;  // exp(log(x) * decimal)

    // The reader copies tmp_pow_sum tiles as they are and the writer copies the result tile to total_norm, so those
    // CBs take the tensors' formats. With fp32 dest accumulation the kernel sums into an fp32 cb_x and takes the root
    // with the SFPU, so the norm is rounded to total_norm's dtype only when packed; the decimal, x^p, log and exp CBs
    // serve the bf16 dest path.
    const auto input_data_format = datatype_to_dataformat_converter(tmp_pow_sum.dtype());
    const auto output_data_format = datatype_to_dataformat_converter(total_norm.dtype());
    const auto intermed_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : output_data_format;

    ProgramDescriptor desc;

    auto add_cb = [&](tt::CBIndex buffer_index, uint32_t cb_tiles, tt::DataFormat data_format) {
        const uint32_t page_size = tile_size(data_format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = cb_tiles * page_size,
            .core_ranges = core_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = buffer_index, .data_format = data_format, .page_size = page_size}}},
        });
    };

    add_cb(tt::CBIndex::c_0, in0_t, input_data_format);      // input(==tmp_pow_sum)
    add_cb(tt::CBIndex::c_1, in1_t, intermed_data_format);   // decimal
    add_cb(tt::CBIndex::c_16, out0_t, output_data_format);   // output(==total_norm)
    add_cb(tt::CBIndex::c_24, im0_t, intermed_data_format);  // Sum[tmp_pow_sum](==x)
    add_cb(tt::CBIndex::c_25, im1_t, intermed_data_format);  // x^p
    add_cb(tt::CBIndex::c_26, im2_t, intermed_data_format);  // log(x)
    add_cb(tt::CBIndex::c_27, im3_t, intermed_data_format);  // exp(log(x) * decimal)

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelDescriptor::CompileTimeArgs reader_ct_args;
    TensorAccessorArgs(*tmp_pow_sum.buffer()).append_to(reader_ct_args);

    KernelDescriptor reader_desc;
    reader_desc.kernel_source = READER_KERNEL_PATH;
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = core_set;
    reader_desc.compile_time_args = std::move(reader_ct_args);
    reader_desc.config = ReaderConfigDescriptor{};

    KernelDescriptor::CompileTimeArgs writer_ct_args;
    TensorAccessorArgs(*total_norm.buffer()).append_to(writer_ct_args);

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = WRITER_KERNEL_PATH;
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = core_set;
    writer_desc.compile_time_args = std::move(writer_ct_args);
    writer_desc.config = WriterConfigDescriptor{};

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelDescriptor compute_desc;
    compute_desc.kernel_source = COMPUTE_KERNEL_PATH;
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = std::move(core_set);
    // Compute kernel reads num_tiles via runtime args; no compile-time args needed.
    if (fp32_dest_acc_en) {
        compute_desc.defines.emplace_back("FP32_DEST_ACC_EN", "1");
    }
    // With fp32 dest accumulation the kernel only copies c_0 and c_24 to dest, so they are unpacked straight to it
    // in fp32 instead of through a 19-bit source register.
    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (fp32_dest_acc_en) {
        unpack_to_dest_mode[tt::CBIndex::c_0] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[tt::CBIndex::c_24] = UnpackToDestMode::UnpackToDestFp32;
    }
    compute_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
        .math_approx_mode = math_approx_mode,
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    // reader
    reader_desc.emplace_runtime_args(
        single_core, {tmp_pow_sum.buffer(), static_cast<uint32_t>(num_tiles), std::bit_cast<uint32_t>(decimal)});

    // writer
    writer_desc.emplace_runtime_args(single_core, {total_norm.buffer()});

    // compute
    compute_desc.runtime_args.emplace_back(
        single_core,
        KernelDescriptor::CoreRuntimeArgs{
            static_cast<uint32_t>(num_tiles), p, static_cast<uint32_t>(p_is_negative), recip_p});

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));

    return desc;
}

}  // namespace ttnn::operations::moreh::moreh_clip_grad_norm_step2
