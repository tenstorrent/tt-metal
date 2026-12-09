// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat_program_factory.hpp"

#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "aten_cat_planner.hpp"
#include "kernels/aten_cat_args.hpp"

namespace ttnn::operations::aten_cat {

using namespace tt::tt_metal;

namespace {

constexpr const char* kAtenCatKernelDir = "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/";

std::string aten_cat_kernel_path(const char* name) { return std::string(kAtenCatKernelDir) + name; }

// One common-arg slot of the cached program: written only when the call's value differs from the one it holds, so a
// hit that repeats the last call's buffers and shapes writes nothing.
void refresh_slot(RuntimeArgsData& args, size_t slot, uint32_t value) {
    if (args[slot] != value) {
        args[slot] = value;
    }
}

}  // namespace

ProgramDescriptor AtenCatProgramFactory::create_descriptor(
    const AtenCatParams& attrs, const AtenCatInputs& tensor_args, Tensor& output) {
    const std::vector<Tensor>& inputs = tensor_args.inputs;
    TT_FATAL(!inputs.empty(), "aten_cat: no input has elements");
    const AtenCatPlan& plan = solve_aten_cat(inputs, attrs.dim, output.memory_config().buffer_type());
    TT_FATAL(
        plan.total_tiles == output.buffer()->num_pages(),
        "aten_cat: {} output pages planned, the output holds {}",
        plan.total_tiles,
        output.buffer()->num_pages());
    const CoreRangeSet core_set = aten_cat_core_set(plan);

    TT_FATAL(
        ::aten_cat::cb::STAGING_TILES < hal::get_num_dataflow_buffers(),
        "aten_cat: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        ::aten_cat::cb::STAGING_TILES,
        hal::get_num_dataflow_buffers());

    const bool tile_runs = plan.regime == ::aten_cat::regime::TILE_RUNS;
    const auto tile_bytes = static_cast<uint32_t>(output.buffer()->page_size());
    const uint32_t elem_bytes = output.element_size();
    const auto data_format = datatype_to_dataformat_converter(output.dtype());
    const TileDescriptor tile(output.tensor_spec().tile());

    ProgramDescriptor desc;
    desc.cbs.push_back(CBDescriptor{
        .total_size = ::aten_cat::CB_DEPTH_BLOCKS * ::aten_cat::BLOCK_TILES * tile_bytes,
        .core_ranges = core_set,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(::aten_cat::cb::OUTPUT_TILES),
            .data_format = data_format,
            .page_size = tile_bytes,
            .tile = tile,
        }},
    });
    if (!tile_runs) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = plan.staging_cb_tiles * tile_bytes,
            .core_ranges = core_set,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(::aten_cat::cb::STAGING_TILES),
                .data_format = data_format,
                .page_size = tile_bytes,
                .tile = tile,
            }},
        });
    }

    // ---- reader ----
    std::vector<uint32_t> reader_ct(::aten_cat::reader_ct::COUNT, 0u);
    reader_ct[::aten_cat::reader_ct::CB_OUTPUT_TILES] = ::aten_cat::cb::OUTPUT_TILES;
    reader_ct[::aten_cat::reader_ct::BLOCK_TILES] = ::aten_cat::BLOCK_TILES;
    reader_ct[::aten_cat::reader_ct::TILE_BYTES] = tile_bytes;
    reader_ct[::aten_cat::reader_ct::ELEM_BYTES] = elem_bytes;
    reader_ct[::aten_cat::reader_ct::MASK_PADDING] = plan.mask_padding ? 1u : 0u;
    reader_ct[::aten_cat::reader_ct::REGIME] = plan.regime;
    reader_ct[::aten_cat::reader_ct::CB_STAGING_TILES] = ::aten_cat::cb::STAGING_TILES;
    reader_ct[::aten_cat::reader_ct::STAGING_TILES] = plan.staging_tiles;
    reader_ct[::aten_cat::reader_ct::WRITER_ZEROS] = plan.writer_zeros ? 1u : 0u;
    reader_ct[::aten_cat::reader_ct::WRITER_SHARES] = plan.writer_shares ? 1u : 0u;
    reader_ct[::aten_cat::reader_ct::CB_DEPTH_BLOCKS] = ::aten_cat::CB_DEPTH_BLOCKS;
    reader_ct[::aten_cat::reader_ct::HANDSHAKE_TILES] = ::aten_cat::BLOCK_TILES;  // one push per block
    reader_ct[::aten_cat::reader_ct::READ_AHEAD] = 1u;                            // one read barrier per block
    reader_ct[::aten_cat::reader_ct::BANK_SPLIT] = plan.bank_split ? 1u : 0u;
    TensorAccessorArgs(*inputs.front().buffer()).append_to(reader_ct);  // one spec shared by all inputs

    // ---- writer ----
    std::vector<uint32_t> writer_ct(::aten_cat::writer_ct::COUNT, 0u);
    writer_ct[::aten_cat::writer_ct::CB_OUTPUT_TILES] = ::aten_cat::cb::OUTPUT_TILES;
    writer_ct[::aten_cat::writer_ct::BLOCK_TILES] = ::aten_cat::BLOCK_TILES;
    writer_ct[::aten_cat::writer_ct::TILE_BYTES] = tile_bytes;
    writer_ct[::aten_cat::writer_ct::ELEM_BYTES] = elem_bytes;
    writer_ct[::aten_cat::writer_ct::ZERO_PADDING] = plan.writer_zeros ? 1u : 0u;
    writer_ct[::aten_cat::writer_ct::WRITER_SHARES] = plan.writer_shares ? 1u : 0u;
    writer_ct[::aten_cat::writer_ct::HANDSHAKE_TILES] = ::aten_cat::BLOCK_TILES;
    writer_ct[::aten_cat::writer_ct::BANK_SPLIT] = plan.bank_split ? 1u : 0u;
    writer_ct[::aten_cat::writer_ct::BANK_NOCS] = 0u;  // the parked per-bank NoC choice is never selected
    writer_ct[::aten_cat::writer_ct::REGIME] = plan.regime;
    writer_ct[::aten_cat::writer_ct::CB_STAGING_TILES] = ::aten_cat::cb::STAGING_TILES;
    writer_ct[::aten_cat::writer_ct::STAGING_TILES] = plan.staging_tiles;
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*inputs.front().buffer()).append_to(writer_ct);

    // Common runtime args only: the reader's [geometry, core split, (bank classes,) per-input table], the writer's
    // [OUT_ADDR] followed by the reader's. Every address is a declared Buffer* binding.
    const std::vector<uint32_t>& values = plan.reader_values;
    std::vector<Buffer*> address_at(values.size(), nullptr);
    for (size_t k = 0; k < inputs.size(); ++k) {
        address_at[input_address_slot(plan, k)] = inputs[k].buffer();
    }
    KernelDescriptor::RTArgList reader_common;
    KernelDescriptor::RTArgList writer_common;
    reader_common.reserve(values.size());
    writer_common.reserve(::aten_cat::writer_arg::READER_BASE + values.size());
    writer_common.push_back(output.buffer());  // writer_arg::OUT_ADDR
    for (size_t slot = 0; slot < values.size(); ++slot) {
        if (address_at[slot] != nullptr) {
            reader_common.push_back(address_at[slot]);
            writer_common.push_back(address_at[slot]);
        } else {
            reader_common.push_back(values[slot]);
            writer_common.push_back(values[slot]);
        }
    }

    KernelDescriptor reader;
    reader.kernel_source = aten_cat_kernel_path("aten_cat_reader.cpp");
    reader.core_ranges = core_set;
    reader.compile_time_args = std::move(reader_ct);
    reader.emplace_common_runtime_args(reader_common);
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = aten_cat_kernel_path("aten_cat_writer.cpp");
    writer.core_ranges = core_set;
    writer.compile_time_args = std::move(writer_ct);
    writer.emplace_common_runtime_args(writer_common);
    writer.config = WriterConfigDescriptor{};

    TT_FATAL(
        writer.common_runtime_args.size() == ::aten_cat::writer_arg::READER_BASE + reader.common_runtime_args.size() &&
            writer.common_runtime_args.size() <= max_runtime_args,
        "aten_cat: {} writer common runtime args ({} reader) exceed {} or are out of sync with aten_cat_args.hpp",
        writer.common_runtime_args.size(),
        reader.common_runtime_args.size(),
        max_runtime_args);

    desc.kernels.resize(::aten_cat::kernel_index::COUNT);
    desc.kernels[::aten_cat::kernel_index::READER] = std::move(reader);
    desc.kernels[::aten_cat::kernel_index::WRITER] = std::move(writer);
    return desc;
}

void AtenCatProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenCatParams& attrs,
    const AtenCatInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key (AtenCatDeviceOperation::compute_program_hash) fixes the regime, the CT flags, the core set and the
    // number of inputs, so every slot below exists at the same index as on the miss. It leaves out the sizes along
    // dim and the other sizes (a decode step, one row longer, hits): their values are the plan's reader_values, which
    // the key's memoized solve of this call already holds (solve_aten_cat returns it, it does not re-plan), and every
    // address. Each slot is compared with what the program holds, which is exactly what the miss or the last
    // completed hit wrote, and written only when it differs: a hit that repeats the last one writes nothing.
    const std::vector<Tensor>& inputs = tensor_args.inputs;
    const AtenCatPlan& plan = solve_aten_cat(inputs, attrs.dim, output.memory_config().buffer_type());
    const std::vector<uint32_t>& values = plan.reader_values;

    auto& reader = GetCommonRuntimeArgs(program, ::aten_cat::kernel_index::READER);
    auto& writer = GetCommonRuntimeArgs(program, ::aten_cat::kernel_index::WRITER);
    TT_FATAL(
        reader.size() == values.size() && writer.size() == ::aten_cat::writer_arg::READER_BASE + values.size(),
        "aten_cat: the cached program holds {} / {} common runtime args, the call needs {} / {}",
        reader.size(),
        writer.size(),
        values.size(),
        ::aten_cat::writer_arg::READER_BASE + values.size());
    refresh_slot(writer, ::aten_cat::writer_arg::OUT_ADDR, static_cast<uint32_t>(output.buffer()->address()));
    // The plan's values, input k's address in its record's address slot (input_address_slot ascends with k).
    size_t k = 0;
    size_t address_slot = inputs.empty() ? values.size() : input_address_slot(plan, 0);
    for (size_t slot = 0; slot < values.size(); ++slot) {
        uint32_t value = values[slot];
        if (slot == address_slot) {
            value = static_cast<uint32_t>(inputs[k].buffer()->address());
            ++k;
            address_slot = k < inputs.size() ? input_address_slot(plan, k) : values.size();
        }
        refresh_slot(reader, slot, value);
        refresh_slot(writer, ::aten_cat::writer_arg::READER_BASE + slot, value);
    }
}

}  // namespace ttnn::operations::aten_cat
