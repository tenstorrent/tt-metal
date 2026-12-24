// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "engram_gate.hpp"
#include "device/kernels/plan.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <bit>
#include <cmath>

namespace ttnn::experimental::prim {
using namespace tt::tt_metal;

struct GateParams {
    float eps;
};
struct GateInputs {
    const Tensor& streams;
    const Tensor& projected;
    const Tensor& weight;
};
struct GateFactory {
    static ProgramDescriptor create_descriptor(
        const GateParams&, const GateInputs&, Tensor&, const std::optional<MeshCoordinate>&);
};

struct EngramGateDeviceOperation {
    using operation_attributes_t = GateParams;
    using tensor_args_t = GateInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GateFactory>;

    static void validate_on_program_cache_miss(const GateParams& args, const GateInputs& in) {
        TT_FATAL(std::isfinite(args.eps) && args.eps > 0, "engram_gate requires positive finite epsilon");
        auto check = [&](const Tensor& t, DataType dtype, uint32_t rows, uint32_t width) {
            TT_FATAL(
                t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.device() == in.streams.device(),
                "engram_gate requires allocated tensors on one device");
            const auto& tile = t.tensor_spec().tile();
            TT_FATAL(
                t.layout() == Layout::TILE && tile == Tile{} && !tile.get_transpose_of_faces() &&
                    !tile.get_transpose_within_face() && t.memory_config() == ttnn::DRAM_MEMORY_CONFIG,
                "engram_gate expects standard 32x32 tiles in interleaved DRAM");
            TT_FATAL(
                t.dtype() == dtype && t.logical_shape() == Shape({1, 1, rows, width}) &&
                    t.padded_shape() == t.logical_shape(),
                "engram_gate expects {} [1,1,{},{}]",
                dtype,
                rows,
                width);
        };
        TT_FATAL(
            in.streams.dtype() == DataType::BFLOAT16 || in.streams.dtype() == DataType::FLOAT32,
            "engram_gate expects BF16 or FP32 residual streams");
        check(in.streams, in.streams.dtype(), 160, 20480);
        check(in.projected, DataType::BFLOAT16, 160, 25600);
        check(in.weight, DataType::FLOAT32, 32, 20480);
        auto* device = in.streams.device();
        const auto grid = device->compute_with_storage_grid_size();
        TT_FATAL(
            device->arch() == tt::ARCH::BLACKHOLE && grid.x >= 10 && grid.y >= 10,
            "engram_gate requires a 10x10 Blackhole worker grid");
    }

    static TensorSpec compute_output_specs(const GateParams&, const GateInputs&) {
        return TensorSpec(
            Shape({1, 1, 160, 4}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }
    static Tensor create_output_tensors(const GateParams& args, const GateInputs& in) {
        return create_device_tensor(compute_output_specs(args, in), in.streams.device());
    }
};

ProgramDescriptor GateFactory::create_descriptor(
    const GateParams& args, const GateInputs& in, Tensor& out, const std::optional<MeshCoordinate>&) {
    using namespace ::engram;
    ProgramDescriptor desc;
    const CoreRangeSet cores({CoreRange({0, 0}, {9, 9})});
    auto cb = [&](uint8_t id, uint32_t count, tt::DataFormat format = tt::DataFormat::Float32) {
        const auto bytes = tt::tile_size(format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = count * bytes,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = id, .data_format = format, .page_size = bytes}}}});
    };
    cb(cb_h, block, datatype_to_dataformat_converter(in.streams.dtype()));
    cb(cb_k, block, tt::DataFormat::Float16_b);
    cb(cb_w, block);
    cb(cb_acc, 3);
    cb(cb_soa, 3);
    cb(cb_soa_out, 3);
    cb(cb_stage, 1);
    cb(cb_part, parts);
    cb(cb_fin, 1);
    desc.semaphores.push_back(
        SemaphoreDescriptor{.id = ready, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});

    const std::string dir = "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/engram_gate/device/kernels/";
    KernelDescriptor reader, writer, compute;
    for (auto* kd : {&reader, &writer, &compute}) {
        kd->source_type = KernelDescriptor::SourceType::FILE_PATH;
        kd->core_ranges = cores;
    }
    reader.kernel_source = dir + "reader.cpp";
    reader.config = ReaderConfigDescriptor{};
    for (const auto* t : {&in.streams, &in.projected, &in.weight}) {
        TensorAccessorArgs(t->mesh_tensor()).append_to(reader.compile_time_args);
    }
    reader.emplace_common_runtime_args({in.streams.mesh_tensor(), in.projected.mesh_tensor(), in.weight.mesh_tensor()});
    writer.kernel_source = dir + "writer.cpp";
    writer.config = WriterConfigDescriptor{};
    TensorAccessorArgs(out.mesh_tensor()).append_to(writer.compile_time_args);
    writer.emplace_common_runtime_args({out.mesh_tensor()});
    compute.kernel_source = dir + "compute.cpp";
    compute.compile_time_args = {std::bit_cast<uint32_t>(args.eps)};
    compute.named_compile_time_args = {{"bf16_streams", in.streams.dtype() == DataType::BFLOAT16}};
    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t id : {cb_h, cb_k, cb_w, cb_soa, cb_part}) {
        modes[id] = UnpackToDestMode::UnpackToDestFp32;
    }
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = true,
        .unpack_to_dest_mode = std::move(modes),
        .math_approx_mode = false};

    // Two worker rows own one token tile. Each stream is reduced over five disjoint 1024-channel spans.
    for (uint32_t row = 0; row < rows; ++row) {
        const auto root = in.streams.device()->worker_core_from_logical_core({0, 2 * row});
        for (uint32_t part = 0; part < parts; ++part) {
            CoreCoord worker{part % 10, 2 * row + part / 10};
            reader.emplace_runtime_args(worker, {row, part});
            writer.emplace_runtime_args(worker, {row, part, root.x, root.y});
            compute.emplace_runtime_args(worker, {part});
        }
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}
}  // namespace ttnn::experimental::prim

namespace ttnn::operations::experimental::deepseek_prefill::engram_gate {
Tensor engram_gate(const Tensor& streams, const Tensor& projected, const Tensor& weight, float eps) {
    using Op = ttnn::experimental::prim::EngramGateDeviceOperation;
    return device_operation::launch<Op>(Op::operation_attributes_t{eps}, Op::tensor_args_t{streams, projected, weight});
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::engram_gate
