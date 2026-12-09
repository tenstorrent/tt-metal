// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_pool_program_factory.hpp"

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "kernels/aten_pool_args.hpp"

namespace ttnn::operations::aten_pool {

using namespace tt::tt_metal;

namespace {

constexpr const char* kAtenPoolKernelDir = "ttnn/cpp/ttnn/operations/aten_pool/device/kernels/";

std::string aten_pool_kernel_path(const char* name) { return std::string(kAtenPoolKernelDir) + name; }

std::vector<uint32_t> shared_ct_vector(const AtenPoolPlan& plan) {
    return std::vector<uint32_t>(plan.shared_ct_args.begin(), plan.shared_ct_args.end());
}

}  // namespace

PlanKey make_plan_key(const AtenPoolParams& attrs, const Tensor& input) {
    PlanKey key;
    const auto& shape = input.logical_shape();
    key.x_shape.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        key.x_shape.push_back(shape[static_cast<int32_t>(i)]);
    }
    key.dtype = input.dtype();
    key.mode = attrs.mode;
    key.kernel = attrs.kernel;
    key.stride = attrs.stride;
    key.padding = attrs.padding;
    key.dilation = attrs.dilation;
    key.output_size = attrs.output_size;
    key.ceil_mode = attrs.ceil_mode;
    key.count_include_pad = attrs.count_include_pad;
    key.divisor_override = attrs.divisor_override;
    key.return_indices = attrs.return_indices;
    key.out_in_dram = attrs.output_memory_config.buffer_type() == BufferType::DRAM;
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    key.grid_x = static_cast<uint32_t>(grid.x);
    key.grid_y = static_cast<uint32_t>(grid.y);
    const CoreCoord dram = device->dram_grid_size();
    key.dram_banks = static_cast<uint32_t>(dram.x * dram.y);
    return key;
}

ProgramDescriptor AtenPoolProgramFactory::create_descriptor(
    const AtenPoolParams& attrs, const AtenPoolInputs& tensor_args, std::vector<Tensor>& outputs) {
    namespace ap = ::aten_pool;
    TT_FATAL(
        ap::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_pool: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        ap::cb::MAX_ID,
        hal::get_num_dataflow_buffers());

    const Tensor& x = tensor_args.input;
    const Tensor& out = outputs.at(0);
    const Tensor* out_idx = attrs.return_indices ? &outputs.at(1) : nullptr;
    TT_FATAL(attrs.return_indices == (outputs.size() == 2), "aten_pool: indices output must match return_indices");

    const AtenPoolPlan& plan = solve_plan(make_plan_key(attrs, x));

    // The Python asserts: page sizes are the variant's tile bytes.
    const auto in_page_bytes = static_cast<uint32_t>(x.buffer()->page_size());
    const auto out_page_bytes = static_cast<uint32_t>(out.buffer()->page_size());
    TT_FATAL(
        in_page_bytes == plan.shared_ct_args[ap::shared_ct::IN_PAGE_BYTES],
        "aten_pool: x page size {} is not the expected {}",
        in_page_bytes,
        plan.shared_ct_args[ap::shared_ct::IN_PAGE_BYTES]);
    TT_FATAL(
        out_page_bytes == plan.shared_ct_args[ap::shared_ct::OUT_PAGE_BYTES],
        "aten_pool: output page size {} is not the expected {}",
        out_page_bytes,
        plan.shared_ct_args[ap::shared_ct::OUT_PAGE_BYTES]);

    // ---- work assignment (INTERLEAVE_UNITS): core k of N owns units k, k + N, ... ----
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    const auto [num_cores, all_cores, group_1, group_2, per_core_1, per_core_2] =
        split_work_to_cores(grid, plan.num_units, /*row_wise=*/true);

    ProgramDescriptor desc;
    for (const CbPlan& cb : plan.cbs) {
        CBDescriptor cbd{.total_size = cb.total_bytes, .core_ranges = all_cores};
        for (const CbFormat& f : cb.formats) {
            cbd.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(f.id),
                .data_format = datatype_to_dataformat_converter(f.format),
                .page_size = f.page_bytes,
            });
        }
        desc.cbs.push_back(std::move(cbd));
    }

    const std::vector<uint32_t> shared = shared_ct_vector(plan);

    KernelDescriptor reader;
    reader.kernel_source = aten_pool_kernel_path("aten_pool_reader.cpp");
    reader.core_ranges = all_cores;
    reader.compile_time_args = shared;
    TensorAccessorArgs(*x.buffer()).append_to(reader.compile_time_args);
    TensorAccessorArgs(*out.buffer()).append_to(reader.compile_time_args);
    {
        static_assert(
            ap::reader_common::X_ADDR == 0 && ap::reader_common::OUT_ADDR == 1 && ap::reader_common::UNIT_STRIDE == 2);
        KernelDescriptor::RTArgList common;
        common.push_back(x.buffer());
        common.push_back(out.buffer());
        common.push_back(num_cores);
        reader.emplace_common_runtime_args(common);
        TT_FATAL(reader.common_runtime_args.size() == ap::reader_common::COUNT, "aten_pool: reader common args");
    }
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = aten_pool_kernel_path("aten_pool_writer.cpp");
    writer.core_ranges = all_cores;
    writer.compile_time_args = shared;
    TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
    TensorAccessorArgs(out_idx != nullptr ? *out_idx->buffer() : *out.buffer()).append_to(writer.compile_time_args);
    {
        static_assert(
            ap::writer_common::OUT_ADDR == 0 && ap::writer_common::IDX_ADDR == 1 &&
            ap::writer_common::UNIT_STRIDE == 2);
        KernelDescriptor::RTArgList common;
        common.push_back(out.buffer());
        common.push_back(out_idx != nullptr ? out_idx->buffer() : static_cast<Buffer*>(nullptr));
        common.push_back(num_cores);
        writer.emplace_common_runtime_args(common);
        TT_FATAL(writer.common_runtime_args.size() == ap::writer_common::COUNT, "aten_pool: writer common args");
    }
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = aten_pool_kernel_path("aten_pool_compute.cpp");
    compute.core_ranges = all_cores;
    compute.compile_time_args = shared;
    compute.common_runtime_args.resize(ap::compute_common::COUNT);
    compute.common_runtime_args[ap::compute_common::UNIT_STRIDE] = num_cores;
    ComputeConfigDescriptor compute_config{.fp32_dest_acc_en = plan.dest_32bit, .math_approx_mode = false};
    if (plan.dest_32bit) {
        compute_config.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        for (const uint32_t id : plan.unpack_to_dest_fp32_cbs) {
            compute_config.unpack_to_dest_mode.at(id) = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    compute.config = compute_config;

    for (auto* kernel : {&reader, &writer, &compute}) {
        kernel->runtime_args.reserve(num_cores);
    }
    uint32_t assigned = 0;
    uint32_t owned = 0;
    for (const auto& [group, per_core] : {std::pair{group_1, per_core_1}, std::pair{group_2, per_core_2}}) {
        if (per_core == 0) {
            continue;
        }
        for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, /*row_wise=*/true)) {
            std::vector<uint32_t> args(ap::core_rt::COUNT);
            args[ap::core_rt::UNIT_START] = assigned;
            args[ap::core_rt::NUM_UNITS] = per_core;
            TT_FATAL(
                per_core == 0 || assigned + ((per_core - 1) * num_cores) < plan.num_units,
                "aten_pool: core {} owns a unit past {}",
                assigned,
                plan.num_units);
            reader.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs(args.begin(), args.end()));
            writer.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs(args.begin(), args.end()));
            compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs(args.begin(), args.end()));
            ++assigned;
            owned += per_core;
        }
    }
    TT_FATAL(
        owned == plan.num_units && assigned == num_cores,
        "aten_pool: work split {} units on {} cores, expected {} on {}",
        owned,
        assigned,
        plan.num_units,
        num_cores);

    desc.kernels.resize(ap::kernel_index::COUNT);
    desc.kernels[ap::kernel_index::READER] = std::move(reader);
    desc.kernels[ap::kernel_index::WRITER] = std::move(writer);
    desc.kernels[ap::kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenPoolProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const AtenPoolParams& /*attrs*/,
    const AtenPoolInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace ap = ::aten_pool;
    // The key pins every per-core slot (UNIT_START / NUM_UNITS), the common UNIT_STRIDE and every compile-time arg; a
    // hit writes only the four address slots.
    const uint32_t x_addr = tensor_args.input.buffer()->address();
    const uint32_t out_addr = outputs.at(0).buffer()->address();
    const uint32_t idx_addr = outputs.size() > 1 ? outputs[1].buffer()->address() : 0u;

    auto& reader = GetCommonRuntimeArgs(program, ap::kernel_index::READER);
    auto& writer = GetCommonRuntimeArgs(program, ap::kernel_index::WRITER);
    // The record of what the last call wrote is the program's own common args (every write lands there, so it is
    // never stale): a hit that repeats all four addresses (a steady loop) returns before the first write; any other
    // hit writes every address slot.
    if (reader[ap::reader_common::X_ADDR] == x_addr && reader[ap::reader_common::OUT_ADDR] == out_addr &&
        writer[ap::writer_common::OUT_ADDR] == out_addr && writer[ap::writer_common::IDX_ADDR] == idx_addr) {
        return;
    }
    reader[ap::reader_common::X_ADDR] = x_addr;
    reader[ap::reader_common::OUT_ADDR] = out_addr;
    writer[ap::writer_common::OUT_ADDR] = out_addr;
    writer[ap::writer_common::IDX_ADDR] = idx_addr;
}

}  // namespace ttnn::operations::aten_pool
