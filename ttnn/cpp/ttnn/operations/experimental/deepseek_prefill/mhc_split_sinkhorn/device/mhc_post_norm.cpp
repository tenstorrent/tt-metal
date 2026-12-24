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
#include <bit>
#include <cmath>
#include "kernels/mhc_post_norm.hpp"

namespace ttnn::experimental::prim {
using namespace tt::tt_metal;

struct MhcPostNormParams {
    float norm_eps;
};
struct MhcPostNormInputs {
    const Tensor& streams;
    const Tensor& h;
    const Tensor& post;
    const std::optional<Tensor>& comb;
    const Tensor& next_pre;
    const Tensor& fn_t;
    const Tensor& norm_weight;
};
struct MhcPostNormFactory {
    using tensor_return_value_t = std::array<Tensor, 3>;
    static ProgramDescriptor create_descriptor(
        const MhcPostNormParams&,
        const MhcPostNormInputs&,
        tensor_return_value_t&,
        const std::optional<MeshCoordinate>&);
};

struct MhcPostNormDeviceOperation {
    using operation_attributes_t = MhcPostNormParams;
    using tensor_args_t = MhcPostNormInputs;
    using spec_return_value_t = std::array<TensorSpec, 3>;
    using tensor_return_value_t = MhcPostNormFactory::tensor_return_value_t;
    using program_factory_t = std::variant<MhcPostNormFactory>;

    static void validate_on_program_cache_miss(const MhcPostNormParams& params, const MhcPostNormInputs& in) {
        const auto& x = in.streams;
        TT_FATAL(
            std::isfinite(params.norm_eps) && params.norm_eps > 0, "mhc_post_norm requires finite positive norm_eps");
        TT_FATAL(x.logical_shape().rank() == 4, "mhc_post_norm requires streams [1,1,T,4*C]");
        const uint32_t rows = x.logical_shape()[2], width = x.logical_shape()[3] / 4;
        TT_FATAL(
            rows && width && rows % 32 == 0 && width % 32 == 0 && width <= 8192,
            "mhc_post_norm requires T and C positive multiples of 32, C <= 8192");
        auto check =
            [&](const Tensor& t, const char* name, uint32_t h, uint32_t w, DataType dtype = DataType::FLOAT32) {
                TT_FATAL(
                    t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.device() == x.device(),
                    "mhc_post_norm: {} must be allocated on the streams device",
                    name);
                TT_FATAL(
                    t.layout() == Layout::TILE && t.tensor_spec().tile() == Tile{} &&
                        !t.tensor_spec().tile().get_transpose_within_face() &&
                        !t.tensor_spec().tile().get_transpose_of_faces() && t.dtype() == dtype,
                    "mhc_post_norm: {} must use {} 32x32 TILE",
                    name,
                    dtype);
                TT_FATAL(
                    t.memory_config() == ttnn::DRAM_MEMORY_CONFIG, "mhc_post_norm: {} must be interleaved DRAM", name);
                TT_FATAL(
                    t.logical_shape() == Shape({1, 1, h, w}) &&
                        t.padded_shape() == Shape({1, 1, ((h + 31) / 32) * 32, ((w + 31) / 32) * 32}),
                    "mhc_post_norm: {} expected shape [1,1,{},{}] with standard padding",
                    name,
                    h,
                    w);
            };
        TT_FATAL(
            x.dtype() == DataType::FLOAT32 || x.dtype() == DataType::BFLOAT16,
            "mhc_post_norm expects FP32 or BF16 streams");
        check(x, "streams", rows, 4 * width, x.dtype());
        check(in.h, "h", rows, in.comb ? width : 5 * width, DataType::BFLOAT16);
        check(in.post, "post", rows, 4);
        if (in.comb) {
            check(*in.comb, "comb", rows, 16);
        }
        check(in.next_pre, "next_pre", rows, 4);
        check(in.fn_t, "fn_t", 4 * width, 24);
        check(
            in.norm_weight,
            "norm_weight",
            1,
            width,
            x.dtype() == DataType::BFLOAT16 ? DataType::FLOAT32 : DataType::BFLOAT16);
        TT_FATAL(x.device()->arch() == tt::ARCH::BLACKHOLE, "mhc_post_norm requires Blackhole");
    }

    static spec_return_value_t compute_output_specs(const MhcPostNormParams&, const MhcPostNormInputs& in) {
        TT_FATAL(
            in.streams.storage_type() == StorageType::DEVICE && in.streams.is_allocated() &&
                in.streams.logical_shape().rank() == 4,
            "mhc_post_norm requires allocated rank-four device streams");
        return {
            in.streams.tensor_spec(),
            TensorSpec(
                Shape({1, 1, in.streams.logical_shape()[2], in.streams.logical_shape()[3] / 4}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            TensorSpec(
                Shape({1, 1, in.streams.logical_shape()[2], 24}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG))};
    }
    static tensor_return_value_t create_output_tensors(const MhcPostNormParams& params, const MhcPostNormInputs& in) {
        const auto specs = compute_output_specs(params, in);
        auto* device = in.streams.device();
        return {
            create_device_tensor(specs[0], device),
            create_device_tensor(specs[1], device),
            create_device_tensor(specs[2], device)};
    }
};

ProgramDescriptor MhcPostNormFactory::create_descriptor(
    const MhcPostNormParams& params,
    const MhcPostNormInputs& in,
    tensor_return_value_t& outputs,
    const std::optional<MeshCoordinate>&) {
    using namespace mhcn;
    auto* device = in.streams.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t rows = in.h.logical_shape()[2] / 32;
    const uint32_t cols = in.streams.logical_shape()[3] / (n * 32);
    const bool engram = !in.comb;
    const uint32_t blocks = (cols + block_width - 1) / block_width;
    TT_FATAL(rows * blocks <= grid.x * grid.y, "mhc_post_norm needs one worker per 32 x 256 block");
    // For Flash, each width block owns one vertical segment. The five
    // token workers can multicast their disjoint slices of the same weights.
    auto column_core = [rows](uint32_t row, uint32_t block) {
        return CoreCoord{block % 10, (block / 10) * rows + row};
    };
    bool share = rows == 5 && cols == 160 && grid.x >= 10 && grid.y >= 10;
    for (uint32_t b = 0; share && b < blocks; ++b) {
        const auto first = device->worker_core_from_logical_core(column_core(0, b));
        for (uint32_t row = 1; row < rows; ++row) {
            const auto core = device->worker_core_from_logical_core(column_core(row, b));
            share &= core.x == first.x && core.y == first.y + row;
        }
    }
    const auto cores =
        share ? CoreRangeSet({CoreRange({0, 0}, {9, 9})}) : num_cores_to_corerangeset(rows * blocks, grid, true);
    auto workers = corerange_to_cores(cores, std::nullopt, true);
    if (share) {
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t b = 0; b < blocks; ++b) {
                workers[row * blocks + b] = column_core(row, b);
            }
        }
    }
    ProgramDescriptor desc;
    auto cb = [&](uint8_t id, uint32_t count, tt::DataFormat format = tt::DataFormat::Float32) {
        const auto page = tt::tile_size(format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = count * page,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = id, .data_format = format, .page_size = page}}}});
    };
    const bool bf16_streams = in.streams.dtype() == DataType::BFLOAT16;
    const auto stream_format = bf16_streams ? tt::DataFormat::Float16_b : tt::DataFormat::Float32;
    cb(streams, n * block_width, stream_format);
    cb(sublayer, block_width, tt::DataFormat::Float16_b);
    cb(raw, engram ? 2 : 3);
    cb(coefficients, engram ? 1 : 2 * cf);
    cb(pre, 1);
    cb(weight, n * block_width);
    cb(gamma_raw, 1);
    cb(norm_scale, 1);
    cb(squares, block_width);
    cb(collapsed, block_width, tt::DataFormat::Float16_b);
    cb(partial, 1);
    cb(gathered, blocks);
    cb(broadcast, 1);
    cb(inverse, 1);
    cb(updated, n * block_width, stream_format);
    cb(normalized, block_width, tt::DataFormat::Float16_b);
    cb(mixes, 1);
    for (uint32_t id : {partials_ready, inverse_ready}) {
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    }

    const std::string dir = "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/mhc_split_sinkhorn/device/kernels/";
    KernelDescriptor reader, writer, compute;
    for (auto* kd : {&reader, &writer, &compute}) {
        kd->source_type = KernelDescriptor::SourceType::FILE_PATH;
        kd->core_ranges = cores;
        kd->compile_time_args = {cols, blocks};
    }
    reader.named_compile_time_args =
        compute.named_compile_time_args = {{"engram", engram}, {"bf16_streams", bf16_streams}};
    reader.named_compile_time_args.emplace_back("weight_rows", share ? rows : 1);
    if (share) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = weights_ready, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    }
    reader.kernel_source = dir + "dataflow/reader_mhc_post_norm.cpp";
    reader.config = ReaderConfigDescriptor{};
    writer.kernel_source = dir + "dataflow/writer_mhc_post_norm.cpp";
    writer.config = WriterConfigDescriptor{};
    // The first two descriptors address FP32 and BF16 operands. Streams and gamma follow their own specs.
    for (auto* kd : {&reader, &writer}) {
        TensorAccessorArgs(in.fn_t.mesh_tensor()).append_to(kd->compile_time_args);
        TensorAccessorArgs(in.h.mesh_tensor()).append_to(kd->compile_time_args);
        TensorAccessorArgs(in.streams.mesh_tensor()).append_to(kd->compile_time_args);
    }
    TensorAccessorArgs(in.norm_weight.mesh_tensor()).append_to(reader.compile_time_args);
    compute.kernel_source = dir + "compute/mhc_post_norm.cpp";
    compute.compile_time_args.push_back(std::bit_cast<uint32_t>(params.norm_eps));
    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (auto id : {streams, sublayer, raw, coefficients, pre, squares, gathered, inverse, norm_scale}) {
        modes[id] = UnpackToDestMode::UnpackToDestFp32;
    }
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = bf16_streams ? MathFidelity::HiFi2 : MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = true,
        .unpack_to_dest_mode = std::move(modes),
        .math_approx_mode = false};

    for (uint32_t row = 0; row < rows; ++row) {
        // All workers send a single partial to the first worker of their tile row.
        // Only that root needs the whole peer list to return the row's inverse RMS.
        auto location = [&](uint32_t b) {
            const auto xy = device->worker_core_from_logical_core(workers[row * blocks + b]);
            return static_cast<uint32_t>((xy.x << 16) | xy.y);
        };
        for (uint32_t b = 0; b < blocks; ++b) {
            const auto& core = workers[row * blocks + b];
            const uint32_t count = std::min(block_width, cols - b * block_width);
            KernelDescriptor::RTArgList inputs;
            for (const auto* tensor : {&in.streams, &in.h, &in.post, &in.next_pre, &in.fn_t, &in.norm_weight}) {
                inputs.push_back(tensor->mesh_tensor());
            }
            inputs.push_back(row);
            inputs.push_back(b);
            inputs.push_back(count);
            if (in.comb) {
                inputs.push_back(in.comb->mesh_tensor());
            }
            if (share) {
                const auto first = device->worker_core_from_logical_core(column_core(0, b));
                inputs.push_back((first.x << 16) | first.y);
            }
            reader.emplace_runtime_args(core, inputs);
            KernelDescriptor::RTArgList args;
            for (const auto& output : outputs) {
                args.push_back(output.mesh_tensor());
            }
            args.push_back(row);
            args.push_back(b);
            args.push_back(count);
            args.push_back(location(0));
            if (!b) {
                for (uint32_t peer = 1; peer < blocks; ++peer) {
                    args.push_back(location(peer));
                }
            }
            writer.emplace_runtime_args(core, args);
            compute.emplace_runtime_args(core, {b, count});
        }
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}
}  // namespace ttnn::experimental::prim

namespace ttnn::operations::experimental::deepseek_prefill::mhc_split_sinkhorn {
std::array<Tensor, 3> mhc_post_norm(
    const Tensor& streams,
    const Tensor& h,
    const Tensor& post,
    const std::optional<Tensor>& comb,
    const Tensor& next_pre,
    const Tensor& fn_t,
    const Tensor& norm_weight,
    float norm_eps) {
    using Op = ttnn::experimental::prim::MhcPostNormDeviceOperation;
    return device_operation::launch<Op>(
        Op::operation_attributes_t{norm_eps}, Op::tensor_args_t{streams, h, post, comb, next_pre, fn_t, norm_weight});
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::mhc_split_sinkhorn
