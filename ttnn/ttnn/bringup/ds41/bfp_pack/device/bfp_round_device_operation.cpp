// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.bringup.ds41.bfp_round: the program of bfp_pack/ckv_bfp4.py (round_program()), as a native device operation
// (DS.4).

#include "bfp_pack_device_operation.hpp"

#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::bringup::ds41::bfp_pack {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t kRoundReader = 0, kRoundWriter = 1;  // kernel order (the Python's: reader, writer, compute)

uint32_t tiles_of(const Tensor& x) { return static_cast<uint32_t>(x.padded_shape().volume() / 1024); }

uint32_t core_count(const BfpRoundParams& attrs, const Tensor& x) {
    return std::max(1u, std::min(tiles_of(x), attrs.grid_x * attrs.grid_y));
}

}  // namespace

BfpRoundDeviceOperation::program_factory_t BfpRoundDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return BfpRoundProgramFactory{};
}

void BfpRoundDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(
        attrs.dtype == DataType::BFLOAT4_B || attrs.dtype == DataType::BFLOAT8_B,
        "bfp_round: dtype must be bfloat4_b or bfloat8_b (got {})",
        attrs.dtype);
    TT_FATAL(
        t.x.dtype() == DataType::BFLOAT16 && t.x.layout() == Layout::TILE,
        "bfp_round: x bf16 TILE ({}, {})",
        t.x.dtype(),
        t.x.layout());
    validate_on_program_cache_hit(attrs, t);
}

void BfpRoundDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!t.out.has_value()) {
        TT_FATAL(attrs.page0 == 0, "bfp_round: row0 needs out");
        return;
    }
    const auto& out = *t.out;
    const uint32_t w = t.x.logical_shape()[-1];
    TT_FATAL(
        out.dtype() == attrs.dtype && out.layout() == Layout::TILE && out.logical_shape()[-1] == w,
        "bfp_round: out ({}, {})",
        out.dtype(),
        out.logical_shape());
    const uint64_t pages_x = t.x.padded_shape().volume() / 1024;
    const uint64_t pages_out = out.padded_shape().volume() / 1024;
    TT_FATAL(
        uint64_t{attrs.page0} + pages_x <= pages_out,
        "bfp_round: out pages [{}, +{}) of {}",
        attrs.page0,
        pages_x,
        pages_out);
}

ttsl::hash::hash_t BfpRoundDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // page0 and the addresses are runtime args
    auto h = tt::tt_metal::operation::hash_operation<BfpRoundDeviceOperation>(
        attrs.dtype, attrs.compact, attrs.grid_x, attrs.grid_y, attrs.memory_config, t.x.tensor_spec());
    if (t.out.has_value()) {
        h = ttsl::hash::hash_objects(h, t.out->tensor_spec());
    }
    return h;
}

BfpRoundDeviceOperation::spec_return_value_t BfpRoundDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.out.has_value()) {
        return t.out->tensor_spec();
    }
    return TensorSpec(t.x.logical_shape(), TensorLayout(attrs.dtype, PageConfig(Layout::TILE), attrs.memory_config));
}

BfpRoundDeviceOperation::tensor_return_value_t BfpRoundDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.out.has_value()) {
        return *t.out;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.x.device());
}

ProgramDescriptor BfpRoundProgramFactory::create_descriptor(
    const BfpRoundParams& attrs, const BfpRoundInputs& t, Tensor& output) {
    const uint32_t nt = tiles_of(t.x);
    const uint32_t ncores = core_count(attrs, t.x);  // every core (the SFPU round is the cost)
    const auto cores = row_major_cores(ncores, attrs.grid_x);
    const CoreRangeSet crs = core_set(cores, attrs.compact);
    const uint32_t per = nt / ncores, extra = nt % ncores;
    const uint32_t mbits = attrs.dtype == DataType::BFLOAT4_B ? 3 : 7;

    ProgramDescriptor desc;
    for (const auto& [idx, dt] : {std::pair{CB_IN, DataType::BFLOAT16}, std::pair{CB_ROWS, output.dtype()}}) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = tile_size(dt) * 2 * ROUND_BLOCK,
            .core_ranges = crs,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(idx),
                .data_format = datatype_to_dataformat_converter(dt),
                .page_size = tile_size(dt)}},
        });
    }
    KernelDescriptor::Defines common;
    if (attrs.compact) {
        common.emplace_back("CKV_COMMON_GX", std::to_string(attrs.grid_x));
    }

    KernelDescriptor reader;
    reader.core_ranges = crs;
    reader.config = ReaderConfigDescriptor{};
    if (!attrs.compact) {
        reader.kernel_source = STOCK_READER;
    } else {
        reader.kernel_source = kernel_path("ckv_bfp4_reader.cpp");
        reader.compile_time_args = {1u, 0u};
        reader.defines = common;
    }
    TensorAccessorArgs(*t.x.buffer()).append_to(reader.compile_time_args);

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("bfp_round_writer.cpp");
    writer.core_ranges = crs;
    writer.compile_time_args = {CB_ROWS, ROUND_BLOCK};
    TensorAccessorArgs(*output.buffer()).append_to(writer.compile_time_args);
    writer.defines = common;
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = kernel_path("bfp_round_compute.cpp");
    compute.core_ranges = crs;
    compute.compile_time_args = {CB_IN, CB_ROWS, ROUND_BLOCK};
    compute.defines = {{"CKV_MBITS", std::to_string(mbits)}, {"CKV_PACK_PRECISE", "1"}};
    compute.defines.insert(compute.defines.end(), common.begin(), common.end());
    compute.config = ComputeConfigDescriptor{
        .fp32_dest_acc_en = false,
        .dst_full_sync_en = true,
        .bfp8_pack_precise = true,
    };

    using ArgList = KernelDescriptor::RTArgList;
    if (attrs.compact) {  // every split from the common args (ckv_share.hpp), page0 a common arg
        ArgList rd;
        rd.push_back(t.x.buffer());
        rd.append({per, extra});
        reader.emplace_common_runtime_args(rd);
        compute.common_runtime_args = {per, extra};
        ArgList wr;
        wr.push_back(output.buffer());
        wr.append({per, extra, attrs.page0});
        writer.emplace_common_runtime_args(wr);
    } else {
        uint32_t t0 = 0;
        for (uint32_t i = 0; i < cores.size(); ++i) {
            const uint32_t n = per + (i < extra ? 1 : 0);
            ArgList rd;
            rd.push_back(t.x.buffer());
            rd.append({n, t0});
            reader.emplace_runtime_args(cores[i], rd);
            compute.runtime_args.emplace_back(cores[i], KernelDescriptor::CoreRuntimeArgs{n});
            ArgList wr;
            wr.push_back(output.buffer());
            wr.append({n, t0, attrs.page0});
            writer.emplace_runtime_args(cores[i], wr);
            t0 += n;
        }
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void BfpRoundProgramFactory::override_runtime_arguments(
    Program& program,
    const BfpRoundParams& attrs,
    const BfpRoundInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    const uint32_t x_addr = t.x.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    if (attrs.compact) {
        GetCommonRuntimeArgs(program, kRoundReader)[0] = x_addr;
        auto& wr = GetCommonRuntimeArgs(program, kRoundWriter);
        wr[0] = out_addr;
        wr[3] = attrs.page0;
        return;
    }
    for (const auto& core : row_major_cores(core_count(attrs, t.x), attrs.grid_x)) {
        GetRuntimeArgs(program, kRoundReader, core)[0] = x_addr;
        auto& wr = GetRuntimeArgs(program, kRoundWriter, core);
        wr[0] = out_addr;
        wr[3] = attrs.page0;
    }
}

}  // namespace ttnn::operations::bringup::ds41::bfp_pack

namespace ttnn::prim::bringup::ds41 {

Tensor bfp_round(
    const Tensor& x,
    const std::optional<Tensor>& out,
    const ttnn::operations::bringup::ds41::bfp_pack::BfpRoundParams& params) {
    using OperationType = ttnn::operations::bringup::ds41::bfp_pack::BfpRoundDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(params, OperationType::tensor_args_t{.x = x, .out = out});
}

}  // namespace ttnn::prim::bringup::ds41
