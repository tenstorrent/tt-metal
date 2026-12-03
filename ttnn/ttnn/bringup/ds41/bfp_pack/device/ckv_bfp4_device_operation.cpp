// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.bringup.ds41.ckv_bfp4: the program of bfp_pack/ckv_bfp4.py (program()), as a native device operation (DS.4).

#include "bfp_pack_device_operation.hpp"

#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::bringup::ds41::bfp_pack {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t kCkvReader = 0, kCkvWriter = 1;  // kernel order (the Python's: reader, writer, compute)

CBDescriptor cb(uint32_t idx, DataType dtype, uint32_t page, uint32_t pages, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = page * pages,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(idx),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page}},
    };
}

uint32_t record_bytes(DataType dtype) { return dtype == DataType::BFLOAT4_B ? ROW_BYTES : 64 + WIDTH; }
uint32_t magnitude_bits(DataType dtype) { return dtype == DataType::BFLOAT4_B ? 3 : 7; }

uint32_t total_rows(const CkvBfp4Inputs& t) {
    return static_cast<uint32_t>(t.ckv.logical_shape()[-2]) +
           (t.prefix.has_value() ? static_cast<uint32_t>(t.prefix->logical_shape()[-2]) : 0u);
}

}  // namespace

std::vector<CoreCoord> row_major_cores(uint32_t n, uint32_t gx) {
    std::vector<CoreCoord> cores;
    cores.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        cores.emplace_back(i % gx, i / gx);
    }
    return cores;
}

CoreRangeSet core_set(const std::vector<CoreCoord>& cores, bool compact) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    const CoreRangeSet crs(ranges);
    return compact ? crs.merge(crs) : crs;  // (merged: the same cores, a few ranges)
}

CkvBfp4DeviceOperation::program_factory_t CkvBfp4DeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return CkvBfp4ProgramFactory{};
}

void CkvBfp4DeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const uint32_t n = total_rows(t);
    const uint32_t rb = attrs.blocks ? BLOCK_BYTES : record_bytes(attrs.dtype);
    TT_FATAL(
        t.ckv.dtype() == DataType::BFLOAT16 && t.ckv.layout() == Layout::TILE,
        "ckv_bfp4: ckv bf16 TILE ({}, {})",
        t.ckv.dtype(),
        t.ckv.layout());
    TT_FATAL(t.ckv.logical_shape()[-1] == WIDTH && n % 32 == 0, "ckv_bfp4: ckv {}", t.ckv.logical_shape());
    if (t.prefix.has_value()) {
        TT_FATAL(!attrs.rounded, "ckv_bfp4: prefix: no rounded output");
        TT_FATAL(
            t.prefix->dtype() == DataType::BFLOAT16 && t.prefix->layout() == Layout::TILE &&
                t.prefix->logical_shape()[-1] == WIDTH && t.prefix->logical_shape()[-2] % 32 == 0,
            "ckv_bfp4: prefix {}",
            t.prefix->logical_shape());
    }
    TT_FATAL(
        t.rows.dtype() == DataType::UINT8 && t.rows.layout() == Layout::ROW_MAJOR && t.rows.logical_shape()[-1] == rb,
        "ckv_bfp4: rows ({}, {}, {})",
        t.rows.dtype(),
        t.rows.layout(),
        t.rows.logical_shape());
    validate_on_program_cache_hit(attrs, t);
}

void CkvBfp4DeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const uint64_t n = total_rows(t);
    const uint64_t cap = uint64_t{static_cast<uint32_t>(t.rows.logical_shape()[-2])} * (attrs.blocks ? 32u : 1u);
    TT_FATAL(uint64_t{attrs.row0} + n <= cap, "ckv_bfp4: rows [{}, {}) of {}", attrs.row0, attrs.row0 + n, cap);
    TT_FATAL(!attrs.blocks || attrs.row0 % 32 == 0, "ckv_bfp4: blocks: row0 {} a multiple of 32", attrs.row0);
}

ttsl::hash::hash_t CkvBfp4DeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // row0 and the addresses are runtime args; everything else (rows, grid, options, each tensor's accessor) the key
    auto h = tt::tt_metal::operation::hash_operation<CkvBfp4DeviceOperation>(
        attrs.dtype,
        attrs.blocks,
        attrs.rounded,
        attrs.compact,
        attrs.grid_x,
        attrs.grid_y,
        attrs.rounded_memory_config,
        t.ckv.tensor_spec(),
        t.rows.tensor_spec());
    if (t.prefix.has_value()) {
        h = ttsl::hash::hash_objects(h, t.prefix->tensor_spec());
    }
    return h;
}

CkvBfp4DeviceOperation::spec_return_value_t CkvBfp4DeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!attrs.rounded) {
        return t.rows.tensor_spec();
    }
    return TensorSpec(
        t.ckv.logical_shape(), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), attrs.rounded_memory_config));
}

CkvBfp4DeviceOperation::tensor_return_value_t CkvBfp4DeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!attrs.rounded) {
        return t.rows;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.ckv.device());
}

ProgramDescriptor CkvBfp4ProgramFactory::create_descriptor(
    const CkvBfp4Params& attrs, const CkvBfp4Inputs& t, Tensor& output) {
    const bool has_prefix = t.prefix.has_value();
    const uint32_t row_bytes = record_bytes(attrs.dtype);
    const uint32_t page_bytes = attrs.blocks ? BLOCK_BYTES : 32 * row_bytes;
    const uint32_t n = total_rows(t);
    const uint32_t bands = n / 32, tpb = WIDTH / 32;
    const uint32_t ncores = std::max(1u, std::min(bands, attrs.grid_x * attrs.grid_y));
    const auto cores = row_major_cores(ncores, attrs.grid_x);
    const CoreRangeSet crs = core_set(cores, attrs.compact);
    const uint32_t per = bands / ncores, extra = bands % ncores;
    Buffer* rows_buf = t.rows.buffer();
    Buffer* rounded_buf = attrs.rounded ? output.buffer() : nullptr;
    const uint32_t t_bf16 = tile_size(DataType::BFLOAT16);

    ProgramDescriptor desc;
    desc.cbs.push_back(cb(CB_IN, DataType::BFLOAT16, t_bf16, 2 * tpb, crs));
    desc.cbs.push_back(cb(CB_ROWS, attrs.dtype, page_bytes, 2, crs));
    KernelDescriptor::Defines defines;
    if (attrs.blocks) {
        defines.emplace_back("CKV_BLOCKS", "1");
    }
    KernelDescriptor::Defines block_defines;
    if (attrs.blocks) {
        block_defines.emplace_back("CKV_BLOCK_EXP2", std::to_string(BLOCK_EXP2));
        block_defines.emplace_back("CKV_BLOCK_DATA", std::to_string(BLOCK_DATA));
    }
    KernelDescriptor::Defines fmt_defines;
    if (attrs.dtype != DataType::BFLOAT4_B) {
        fmt_defines.emplace_back("CKV_MBITS", std::to_string(magnitude_bits(attrs.dtype)));
        fmt_defines.emplace_back("CKV_ROW_BYTES", std::to_string(row_bytes));
    }
    if (attrs.rounded) {
        desc.cbs.push_back(cb(CB_ROUNDED, DataType::BFLOAT16, t_bf16, 2 * tpb, crs));
        defines = {{"CKV_ROUNDED_OUT", "1"}};  // (the Python's: replaces CKV_BLOCKS)
    }
    KernelDescriptor::Defines common;
    if (attrs.compact) {
        common.emplace_back("CKV_COMMON_GX", std::to_string(attrs.grid_x));
    }

    // reader: the stock interleaved reader by default; the fork's for prefix (two sources) and compact (common args)
    KernelDescriptor reader;
    reader.core_ranges = crs;
    reader.config = ReaderConfigDescriptor{};
    if (!has_prefix && !attrs.compact) {
        reader.kernel_source = STOCK_READER;
        TensorAccessorArgs(*t.ckv.buffer()).append_to(reader.compile_time_args);
    } else {
        reader.kernel_source = kernel_path("ckv_bfp4_reader.cpp");
        const uint32_t split = has_prefix ? static_cast<uint32_t>(t.prefix->logical_shape()[-2]) / 32 * tpb : 0;
        reader.compile_time_args = {tpb, split};
        if (has_prefix) {
            TensorAccessorArgs(*t.prefix->buffer()).append_to(reader.compile_time_args);
            reader.defines.emplace_back("CKV_PREFIX", "1");
        }
        TensorAccessorArgs(*t.ckv.buffer()).append_to(reader.compile_time_args);
        reader.defines.insert(reader.defines.end(), common.begin(), common.end());
    }

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("ckv_bfp4_writer.cpp");
    writer.core_ranges = crs;
    writer.compile_time_args = {CB_ROWS, CB_ROUNDED, tpb, attrs.blocks ? BLOCK_BYTES : row_bytes};
    TensorAccessorArgs(*rows_buf).append_to(writer.compile_time_args);
    if (attrs.rounded) {
        TensorAccessorArgs(*rounded_buf).append_to(writer.compile_time_args);
    }
    writer.defines = defines;
    writer.defines.insert(writer.defines.end(), common.begin(), common.end());
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = kernel_path("ckv_bfp4_compute.cpp");
    compute.core_ranges = crs;
    compute.compile_time_args = {CB_IN, CB_ROWS, CB_ROUNDED};
    compute.defines = defines;
    compute.defines.insert(compute.defines.end(), block_defines.begin(), block_defines.end());
    compute.defines.insert(compute.defines.end(), fmt_defines.begin(), fmt_defines.end());
    compute.defines.insert(compute.defines.end(), common.begin(), common.end());
    compute.defines.emplace_back("CKV_PACK_PRECISE", "1");
    // full-sync DEST holds a band's 16 tiles; precise pack: the packer reads DEST as bf16
    compute.config = ComputeConfigDescriptor{
        .fp32_dest_acc_en = false,
        .dst_full_sync_en = true,
        .bfp8_pack_precise = true,
    };

    using ArgList = KernelDescriptor::RTArgList;
    auto sources = [&](ArgList& l) {
        if (has_prefix) {
            l.push_back(t.prefix->buffer());
        }
        l.push_back(t.ckv.buffer());
    };
    if (attrs.compact) {  // every split from the common args (ckv_share.hpp), row0 a common arg
        ArgList rd;
        sources(rd);
        rd.append({per, extra});
        reader.emplace_common_runtime_args(rd);
        compute.common_runtime_args = {per, extra};
        ArgList wr;
        wr.push_back(rows_buf);
        wr.append({per, extra, attrs.row0});
        if (attrs.rounded) {
            wr.push_back(rounded_buf);
        }
        writer.emplace_common_runtime_args(wr);
    } else {
        uint32_t b0 = 0;
        for (uint32_t i = 0; i < cores.size(); ++i) {
            const uint32_t nb = per + (i < extra ? 1 : 0);
            ArgList rd;
            sources(rd);
            rd.append({nb * tpb, b0 * tpb});
            reader.emplace_runtime_args(cores[i], rd);
            compute.runtime_args.emplace_back(cores[i], KernelDescriptor::CoreRuntimeArgs{nb});
            ArgList wr;
            wr.push_back(rows_buf);
            wr.append({b0, nb, attrs.row0});
            if (attrs.rounded) {
                wr.push_back(rounded_buf);
            }
            writer.emplace_runtime_args(cores[i], wr);
            b0 += nb;
        }
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void CkvBfp4ProgramFactory::override_runtime_arguments(
    Program& program,
    const CkvBfp4Params& attrs,
    const CkvBfp4Inputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // the key pins the structure; the addresses and row0 are rewritten (the writer's [rows, ., ., row0, rounded])
    const bool has_prefix = t.prefix.has_value();
    const uint32_t rows_addr = t.rows.buffer()->address();
    const uint32_t rounded_addr = attrs.rounded ? output.buffer()->address() : 0;
    auto patch = [&](RuntimeArgsData& rd, RuntimeArgsData& wr) {
        uint32_t j = 0;
        if (has_prefix) {
            rd[j++] = t.prefix->buffer()->address();
        }
        rd[j] = t.ckv.buffer()->address();
        wr[0] = rows_addr;
        wr[3] = attrs.row0;
        if (attrs.rounded) {
            wr[4] = rounded_addr;
        }
    };
    if (attrs.compact) {
        patch(GetCommonRuntimeArgs(program, kCkvReader), GetCommonRuntimeArgs(program, kCkvWriter));
        return;
    }
    const uint32_t bands = total_rows(t) / 32;
    const uint32_t ncores = std::max(1u, std::min(bands, attrs.grid_x * attrs.grid_y));
    for (const auto& core : row_major_cores(ncores, attrs.grid_x)) {
        patch(GetRuntimeArgs(program, kCkvReader, core), GetRuntimeArgs(program, kCkvWriter, core));
    }
}

}  // namespace ttnn::operations::bringup::ds41::bfp_pack

namespace ttnn::prim::bringup::ds41 {

Tensor ckv_bfp4(
    const Tensor& ckv,
    const Tensor& rows,
    const std::optional<Tensor>& prefix,
    const ttnn::operations::bringup::ds41::bfp_pack::CkvBfp4Params& params) {
    using OperationType = ttnn::operations::bringup::ds41::bfp_pack::CkvBfp4DeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.ckv = ckv, .rows = rows, .prefix = prefix});
}

}  // namespace ttnn::prim::bringup::ds41
