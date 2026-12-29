// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "../mhc_split_sinkhorn.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

// Both sides of the sublayer read one group of four streams per position.
// The incoming pre vector collapses them to one output. After the sublayer,
// combine them with its result using post and comb from mhc_split_sinkhorn.
struct MhcMixParams {
    bool pre;
};

struct MhcMixInputs {
    const Tensor& streams;
    const Tensor& coefficients;
    std::optional<Tensor> sublayer;
    std::optional<Tensor> comb;
};

struct MhcMixProgramFactory {
    using tensor_return_value_t = Tensor;
    static ProgramDescriptor create_descriptor(
        const MhcMixParams& params, const MhcMixInputs& inputs, Tensor& output, const std::optional<MeshCoordinate>&);
};

struct MhcMixDeviceOperation {
    using operation_attributes_t = MhcMixParams;
    using tensor_args_t = MhcMixInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<MhcMixProgramFactory>;

    static void validate_streams(const Tensor& streams) {
        const auto& s = streams.logical_shape();
        TT_FATAL(s.rank() == 4 && s[0] == 1 && s[1] == 1, "mHC streams must be [1,1,T,4*C]");
        TT_FATAL(
            s[-2] > 0 && s[-1] > 0 && s[-1] % (4 * tt::constants::TILE_WIDTH) == 0,
            "mHC needs nonempty rows and four tile-aligned streams");
        TT_FATAL(
            streams.storage_type() == StorageType::DEVICE && streams.is_allocated(),
            "mHC streams must be allocated on device");
    }

    static void validate_on_program_cache_miss(const MhcMixParams& params, const MhcMixInputs& in) {
        const auto& x = in.streams;
        const auto rows = x.logical_shape()[-2];
        const auto width = x.logical_shape()[-1];
        auto check = [&](const Tensor& t, uint32_t cols, DataType dtype) {
            TT_FATAL(
                t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.device() == x.device(),
                "mHC inputs must be allocated on the same device");
            TT_FATAL(
                t.dtype() == dtype && t.layout() == Layout::TILE && t.tensor_spec().tile() == Tile{} &&
                    !t.tensor_spec().tile().get_transpose_within_face() &&
                    !t.tensor_spec().tile().get_transpose_of_faces(),
                "mHC needs {} 32x32 tiles",
                dtype == DataType::FLOAT32 ? "FP32" : "BF16");
            TT_FATAL(t.memory_config() == ttnn::DRAM_MEMORY_CONFIG, "mHC requires interleaved DRAM");
            TT_FATAL(
                t.logical_shape() == Shape({1, 1, rows, cols}) &&
                    t.padded_shape() == Shape({1, 1, ((rows + 31) / 32) * 32, ((cols + 31) / 32) * 32}),
                "mHC expected [1,1,{},{}] with standard padding, got {}",
                rows,
                cols,
                t.logical_shape());
        };
        TT_FATAL(x.dtype() == DataType::FLOAT32 || x.dtype() == DataType::BFLOAT16, "mHC needs BF16 or FP32 streams");
        check(x, width, x.dtype());
        TT_FATAL(x.device()->arch() == tt::ARCH::BLACKHOLE, "mHC FP32 mixing requires Blackhole");
        check(in.coefficients, 4, DataType::FLOAT32);
        if (!params.pre) {
            check(*in.sublayer, width / 4, x.dtype());
            check(*in.comb, 16, DataType::FLOAT32);
        }
    }

    static TensorSpec compute_output_specs(const MhcMixParams& params, const MhcMixInputs& in) {
        validate_streams(in.streams);
        const auto& s = in.streams.logical_shape();
        return TensorSpec(
            Shape({1, 1, s[-2], params.pre ? s[-1] / 4 : s[-1]}),
            TensorLayout(in.streams.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }

    static Tensor create_output_tensors(const MhcMixParams& params, const MhcMixInputs& in) {
        return create_device_tensor(compute_output_specs(params, in), in.streams.device());
    }
};

ProgramDescriptor MhcMixProgramFactory::create_descriptor(
    const MhcMixParams& params, const MhcMixInputs& in, Tensor& output, const std::optional<MeshCoordinate>&) {
    constexpr uint32_t n = 4;
    const uint32_t pre = params.pre;
    const auto& x = in.streams;
    const auto grid = x.device()->compute_with_storage_grid_size();
    const uint32_t cols = x.logical_shape()[-1] / n / tt::constants::TILE_WIDTH;
    const uint32_t positions = x.padded_shape()[-2] / tt::constants::TILE_HEIGHT * cols;
    auto [count, cores, first, second, n_first, n_second] = split_work_to_cores(grid, positions);
    ProgramDescriptor desc;
    constexpr uint32_t streams = 0, sublayer = 1, raw = 2, expanded = 3, result = 16;
    const bool bf16 = x.dtype() == DataType::BFLOAT16;
    const auto storage = bf16 ? tt::DataFormat::Float16_b : tt::DataFormat::Float32;
    auto cb = [&](uint8_t index, uint32_t tiles, tt::DataFormat format) {
        const auto page = tt::tile_size(format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = tiles * page,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = index, .data_format = format, .page_size = page}}}});
    };
    cb(streams, 2 * n, storage);
    if (!pre) {
        cb(sublayer, 2, storage);
    }
    // Coefficients live for a full token-tile row. One set per core.
    cb(raw, pre ? 1 : 2, tt::DataFormat::Float32);
    cb(expanded, pre ? 1 : n + 1, tt::DataFormat::Float32);
    cb(result, pre ? 2 : 2 * n, storage);

    const std::string dir = "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/mhc_split_sinkhorn/device/kernels/";
    KernelDescriptor reader, writer, compute;
    for (auto* kernel : {&reader, &writer, &compute}) {
        kernel->source_type = KernelDescriptor::SourceType::FILE_PATH;
        kernel->core_ranges = cores;
    }
    reader.kernel_source = dir + "dataflow/reader_mhc_mix.cpp";
    reader.config = ReaderConfigDescriptor{};
    reader.compile_time_args = {streams, sublayer, raw, n, cols, pre};
    TensorAccessorArgs(x.mesh_tensor()).append_to(reader.compile_time_args);
    TensorAccessorArgs(in.coefficients.mesh_tensor()).append_to(reader.compile_time_args);
    writer.kernel_source = dir + "dataflow/writer_mhc_mix.cpp";
    writer.config = WriterConfigDescriptor{};
    writer.compile_time_args = {result, n, cols, pre};
    TensorAccessorArgs(output.mesh_tensor()).append_to(writer.compile_time_args);
    compute.kernel_source = dir + "compute/mhc_mix.cpp";
    compute.compile_time_args = {streams, sublayer, raw, expanded, result, n, cols, pre, static_cast<uint32_t>(bf16)};
    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (auto index : {streams, sublayer, raw, expanded}) {
        modes[index] = UnpackToDestMode::UnpackToDestFp32;
    }
    compute.config = ComputeConfigDescriptor{
        .fp32_dest_acc_en = true, .dst_full_sync_en = true, .unpack_to_dest_mode = std::move(modes)};
    for (uint32_t i = 0, start = 0; i < count; ++i) {
        CoreCoord core{i / grid.y, i % grid.y};
        const uint32_t length = first.contains(core) ? n_first : n_second;
        KernelDescriptor::RTArgList r, w, c;
        r.push_back(x.mesh_tensor());
        r.push_back(in.coefficients.mesh_tensor());
        r.push_back(start);
        r.push_back(length);
        if (!pre) {
            r.push_back(in.sublayer->mesh_tensor());
            r.push_back(in.comb->mesh_tensor());
        }
        w.push_back(output.mesh_tensor());
        w.push_back(start);
        w.push_back(length);
        c.push_back(start);
        c.push_back(length);
        reader.emplace_runtime_args(core, r);
        writer.emplace_runtime_args(core, w);
        compute.emplace_runtime_args(core, c);
        start += length;
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::operations::experimental::deepseek_prefill::mhc_split_sinkhorn {
using Mix = ttnn::experimental::prim::MhcMixDeviceOperation;

Tensor mhc_pre_mix(const Tensor& streams, const Tensor& pre) {
    Mix::validate_streams(streams);
    return device_operation::launch<Mix>(
        Mix::operation_attributes_t{true}, Mix::tensor_args_t{streams, pre, std::nullopt, std::nullopt});
}

Tensor mhc_post_mix(const Tensor& streams, const Tensor& sublayer, const Tensor& post, const Tensor& comb) {
    Mix::validate_streams(streams);
    return device_operation::launch<Mix>(
        Mix::operation_attributes_t{false}, Mix::tensor_args_t{streams, post, sublayer, comb});
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::mhc_split_sinkhorn
