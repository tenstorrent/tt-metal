// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flash_cache.hpp"
#include "ttnn/operations/common/shared_with_host/bfp4_row.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::experimental::deepseek_prefill {
namespace {
using namespace tt::tt_metal;

struct PackRowsInputs {
    const Tensor& values;
};

struct PackRowsParams {
    uint32_t rows;
};

struct PackRowsFactory {
    using tensor_return_value_t = Tensor;

    static ProgramDescriptor create_descriptor(
        const PackRowsParams& params, const PackRowsInputs& in, Tensor& out, const std::optional<MeshCoordinate>&) {
        // The two data movers handle alternating rows on separate NoCs. They
        // share no data, only a CB allocation with two disjoint scratch areas.
        const auto grid = in.values.device()->compute_with_storage_grid_size();
        auto [count, cores, first, second, n_first, n_second] = split_work_to_cores(grid, (params.rows + 1) / 2);
        constexpr uint32_t scratch = 2 * (bfp4_row::BF16_BYTES + bfp4_row::ROW_BYTES) + 64;
        ProgramDescriptor desc;
        desc.cbs.push_back(CBDescriptor{
            .total_size = scratch,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = 0, .data_format = tt::DataFormat::UInt32, .page_size = scratch}}}});
        for (uint32_t lane = 0; lane < 2; ++lane) {
            KernelDescriptor kernel;
            kernel.kernel_source =
                "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/flash_cache/device/kernels/dataflow/"
                "pack_flash_bfp4_rows.cpp";
            kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
            kernel.core_ranges = cores;
            if (lane == 0) {
                kernel.config = ReaderConfigDescriptor{};
            } else {
                kernel.config = WriterConfigDescriptor{};
            }
            kernel.compile_time_args = {lane};
            TensorAccessorArgs(in.values.mesh_tensor()).append_to(kernel.compile_time_args);
            TensorAccessorArgs(out.mesh_tensor()).append_to(kernel.compile_time_args);
            for (uint32_t i = 0, start = 0; i < count; ++i) {
                CoreCoord core{i / grid.y, i % grid.y};
                const uint32_t length = first.contains(core) ? n_first : n_second;
                KernelDescriptor::RTArgList args;
                args.push_back(in.values.mesh_tensor());
                args.push_back(out.mesh_tensor());
                args.push_back(start + lane);
                start += 2 * length;
                args.push_back(std::min(start, params.rows));
                kernel.emplace_runtime_args(core, args);
            }
            desc.kernels.push_back(std::move(kernel));
        }
        return desc;
    }
};

struct PackRowsOperation {
    using operation_attributes_t = PackRowsParams;
    using tensor_args_t = PackRowsInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<PackRowsFactory>;

    static void validate_on_program_cache_miss(const PackRowsParams& params, const PackRowsInputs& in) {
        const Tensor& x = in.values;
        TT_FATAL(x.storage_type() == StorageType::DEVICE && x.is_allocated(), "Expected allocated device input");
        TT_FATAL(
            x.dtype() == DataType::BFLOAT16 && x.layout() == Layout::ROW_MAJOR &&
                x.memory_config() == ttnn::DRAM_MEMORY_CONFIG,
            "Expected interleaved row-major BF16 in DRAM");
        TT_FATAL(
            params.rows > 0 && x.logical_shape() == Shape({1, 1, params.rows, bfp4_row::CHANNELS}) &&
                x.padded_shape() == x.logical_shape(),
            "Expected unpadded [1,1,n,512] input");
    }

    static TensorSpec compute_output_specs(const PackRowsParams& params, const PackRowsInputs&) {
        return TensorSpec(
            Shape({1, 1, params.rows, bfp4_row::ROW_BYTES}),
            TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    }

    static Tensor create_output_tensors(const PackRowsParams& params, const PackRowsInputs& in) {
        return create_device_tensor(compute_output_specs(params, in), in.values.device());
    }
};
}  // namespace

Tensor pack_flash_bfp4_rows(const Tensor& values) {
    TT_FATAL(values.logical_shape().rank() == 4, "Expected rank four [1,1,n,512] input");
    return ttnn::device_operation::launch<PackRowsOperation>(
        PackRowsParams{values.logical_shape()[-2]}, PackRowsInputs{values});
}
}  // namespace ttnn::operations::experimental::deepseek_prefill
