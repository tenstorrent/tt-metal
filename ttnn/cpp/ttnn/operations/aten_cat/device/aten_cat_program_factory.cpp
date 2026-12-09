// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat_program_factory.hpp"

#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "aten_cat_planner.hpp"
#include "kernels/aten_cat_args.hpp"

namespace ttnn::operations::aten_cat {

using namespace tt::tt_metal;

namespace {

constexpr const char* kAtenCatKernelDir = "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/";
// Unique + common runtime args per core (tt_metal kernel_types.hpp), the Python's MAX_RUNTIME_ARGS.
constexpr size_t kAtenCatMaxRuntimeArgs = 341;

std::string aten_cat_kernel_path(const char* name) { return std::string(kAtenCatKernelDir) + name; }

// The reader's common args (aten_cat_args.hpp common_arg / tile_runs_arg / assemble_arg): the fixed geometry slots by
// name, then the per-input table with each input's address declared as a Buffer*.
KernelDescriptor::RTArgList reader_common_args(const AtenCatPlan& plan, const std::vector<Tensor>& inputs) {
    const bool tile_runs = plan.regime == ::aten_cat::regime::TILE_RUNS;
    const uint32_t fixed = tile_runs ? static_cast<uint32_t>(::aten_cat::tile_runs_arg::TABLE)
                                     : static_cast<uint32_t>(::aten_cat::assemble_arg::TABLE);
    std::vector<uint32_t> head(fixed, 0u);
    head[::aten_cat::common_arg::N_INPUTS] = static_cast<uint32_t>(inputs.size());
    head[::aten_cat::common_arg::HT] = plan.ht_count;
    head[::aten_cat::common_arg::WT] = plan.wt_count;
    head[::aten_cat::common_arg::VALID_ROWS_LAST] = plan.valid_rows_last;
    head[::aten_cat::common_arg::VALID_COLS_LAST] = plan.valid_cols_last;
    head[::aten_cat::common_arg::GRID_X] = plan.grid_x;
    head[::aten_cat::common_arg::BASE_TILES] = plan.base_tiles;
    head[::aten_cat::common_arg::EXTRA_TILES] = plan.extra_tiles;
    KernelDescriptor::RTArgList args;
    if (tile_runs) {
        TT_FATAL(plan.runs.size() == inputs.size(), "aten_cat: one run per input");
        head[::aten_cat::tile_runs_arg::RUN_OUT] = plan.run_out;
        head[::aten_cat::tile_runs_arg::BANKS] = plan.banks;
        for (uint32_t h = 0; h < ::aten_cat::MAX_BANK_CLASSES; ++h) {
            const BankClass& c = plan.classes[h];
            const uint32_t at = ::aten_cat::tile_runs_arg::CLASS + (h * ::aten_cat::CLASS_STRIDE);
            head[at + 0] = c.x0;
            head[at + 1] = c.cols;
            head[at + 2] = c.base;
            head[at + 3] = c.extra;
            head[at + 4] = c.mask;
            head[at + 5] = c.count;
        }
        args.reserve(fixed + (::aten_cat::TABLE_STRIDE * inputs.size()));
        args.append(head);
        for (size_t k = 0; k < inputs.size(); ++k) {
            args.push_back(inputs[k].buffer());
            args.push_back(plan.runs[k]);
        }
    } else {
        TT_FATAL(
            plan.along.size() == inputs.size() && plan.offs.size() == inputs.size(),
            "aten_cat: one (along, off) pair per input");
        head[::aten_cat::assemble_arg::OUT_ALONG_TILES] = plan.out_along_tiles;
        head[::aten_cat::assemble_arg::INNER] = plan.inner;
        head[::aten_cat::assemble_arg::TOTAL_ALONG] = plan.total_along;
        args.reserve(fixed + (::aten_cat::ASSEMBLE_TABLE_STRIDE * inputs.size()));
        args.append(head);
        for (size_t k = 0; k < inputs.size(); ++k) {
            args.push_back(inputs[k].buffer());
            args.push_back(plan.along[k]);
            args.push_back(plan.offs[k]);
        }
    }
    return args;
}

// tile_runs iff every input's size along dim is a whole number of tiles (an outer dim always is); a rank-1 input is
// viewed as (1, W). Fixed by the input specs in the cache key: a hit derives the table layout without re-planning.
bool is_tile_runs(const std::vector<Tensor>& inputs, uint32_t dim) {
    const uint32_t rank = inputs.front().logical_shape().rank();
    if (rank >= 2 && dim + 2 < rank) {
        return true;
    }
    for (const Tensor& t : inputs) {
        if (t.logical_shape()[static_cast<int32_t>(dim)] % tt::constants::TILE_WIDTH != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace

ProgramDescriptor AtenCatProgramFactory::create_descriptor(
    const AtenCatParams& attrs, const AtenCatInputs& tensor_args, Tensor& output) {
    const std::vector<Tensor>& inputs = tensor_args.inputs;
    TT_FATAL(!inputs.empty(), "aten_cat: no input has elements");
    const AtenCatPlan& plan = plan_aten_cat(inputs, attrs.dim, output);

    TT_FATAL(
        ::aten_cat::cb::STAGING_TILES < hal::get_num_dataflow_buffers(),
        "aten_cat: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        ::aten_cat::cb::STAGING_TILES,
        hal::get_num_dataflow_buffers());

    const bool tile_runs = plan.regime == ::aten_cat::regime::TILE_RUNS;
    const auto data_format = datatype_to_dataformat_converter(output.dtype());
    const TileDescriptor tile(output.tensor_spec().tile());

    ProgramDescriptor desc;
    desc.cbs.push_back(CBDescriptor{
        .total_size = ::aten_cat::CB_DEPTH_BLOCKS * ::aten_cat::BLOCK_TILES * plan.tile_bytes,
        .core_ranges = plan.core_set,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(::aten_cat::cb::OUTPUT_TILES),
            .data_format = data_format,
            .page_size = plan.tile_bytes,
            .tile = tile,
        }},
    });
    if (!tile_runs) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = plan.staging_cb_tiles * plan.tile_bytes,
            .core_ranges = plan.core_set,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(::aten_cat::cb::STAGING_TILES),
                .data_format = data_format,
                .page_size = plan.tile_bytes,
                .tile = tile,
            }},
        });
    }

    // Python asserts an assemble_h writer that shares stages in the output CB's second block.
    TT_FATAL(
        !(plan.writer_shares && plan.regime == ::aten_cat::regime::ASSEMBLE_H) || ::aten_cat::CB_DEPTH_BLOCKS >= 2,
        "aten_cat: assemble_h writer staging needs CB_DEPTH_BLOCKS >= 2");

    // ---- reader ----
    std::vector<uint32_t> reader_ct(::aten_cat::reader_ct::COUNT, 0u);
    reader_ct[::aten_cat::reader_ct::CB_OUTPUT_TILES] = ::aten_cat::cb::OUTPUT_TILES;
    reader_ct[::aten_cat::reader_ct::BLOCK_TILES] = ::aten_cat::BLOCK_TILES;
    reader_ct[::aten_cat::reader_ct::TILE_BYTES] = plan.tile_bytes;
    reader_ct[::aten_cat::reader_ct::ELEM_BYTES] = plan.elem_bytes;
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

    KernelDescriptor reader;
    reader.kernel_source = aten_cat_kernel_path("aten_cat_reader.cpp");
    reader.core_ranges = plan.core_set;
    reader.compile_time_args = std::move(reader_ct);
    reader.emplace_common_runtime_args(reader_common_args(plan, inputs));
    reader.config = ReaderConfigDescriptor{};
    TT_FATAL(
        reader.common_runtime_args.size() <= kAtenCatMaxRuntimeArgs,
        "aten_cat: {} reader common runtime args exceed {}",
        reader.common_runtime_args.size(),
        kAtenCatMaxRuntimeArgs);

    // ---- writer ----
    std::vector<uint32_t> writer_ct(::aten_cat::writer_ct::COUNT, 0u);
    writer_ct[::aten_cat::writer_ct::CB_OUTPUT_TILES] = ::aten_cat::cb::OUTPUT_TILES;
    writer_ct[::aten_cat::writer_ct::BLOCK_TILES] = ::aten_cat::BLOCK_TILES;
    writer_ct[::aten_cat::writer_ct::TILE_BYTES] = plan.tile_bytes;
    writer_ct[::aten_cat::writer_ct::ELEM_BYTES] = plan.elem_bytes;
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

    KernelDescriptor::RTArgList writer_common;
    writer_common.push_back(output.buffer());  // writer_arg::OUT_ADDR, then the reader's list at READER_BASE
    KernelDescriptor writer;
    writer.kernel_source = aten_cat_kernel_path("aten_cat_writer.cpp");
    writer.core_ranges = plan.core_set;
    writer.compile_time_args = std::move(writer_ct);
    writer.config = WriterConfigDescriptor{};
    {
        // [OUT_ADDR] + the reader's common args, every address a declared binding.
        const bool tr = tile_runs;
        writer_common.reserve(1 + reader.common_runtime_args.size());
        const uint32_t fixed = tr ? static_cast<uint32_t>(::aten_cat::tile_runs_arg::TABLE)
                                  : static_cast<uint32_t>(::aten_cat::assemble_arg::TABLE);
        const uint32_t stride = tr ? ::aten_cat::TABLE_STRIDE : ::aten_cat::ASSEMBLE_TABLE_STRIDE;
        for (uint32_t i = 0; i < fixed; ++i) {
            writer_common.push_back(static_cast<uint32_t>(reader.common_runtime_args[i]));
        }
        for (size_t k = 0; k < inputs.size(); ++k) {
            writer_common.push_back(inputs[k].buffer());
            for (uint32_t j = 1; j < stride; ++j) {
                writer_common.push_back(static_cast<uint32_t>(reader.common_runtime_args[fixed + (stride * k) + j]));
            }
        }
    }
    writer.emplace_common_runtime_args(writer_common);
    TT_FATAL(
        writer.common_runtime_args.size() <= kAtenCatMaxRuntimeArgs,
        "aten_cat: {} writer common runtime args exceed {}",
        writer.common_runtime_args.size(),
        kAtenCatMaxRuntimeArgs);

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
    // The key (dim, output memory config, every input spec) pins the regime, the geometry, the core split and every
    // non-address slot; only the table's addresses and the output address change. Each slot is written only when it
    // differs, so a steady loop writes nothing.
    const std::vector<Tensor>& inputs = tensor_args.inputs;
    const bool tile_runs = is_tile_runs(inputs, attrs.dim);
    const uint32_t table = tile_runs ? static_cast<uint32_t>(::aten_cat::tile_runs_arg::TABLE)
                                     : static_cast<uint32_t>(::aten_cat::assemble_arg::TABLE);
    const uint32_t stride = tile_runs ? ::aten_cat::TABLE_STRIDE : ::aten_cat::ASSEMBLE_TABLE_STRIDE;

    auto& reader = GetCommonRuntimeArgs(program, ::aten_cat::kernel_index::READER);
    auto& writer = GetCommonRuntimeArgs(program, ::aten_cat::kernel_index::WRITER);
    const uint32_t out_addr = output.buffer()->address();
    if (writer[::aten_cat::writer_arg::OUT_ADDR] != out_addr) {
        writer[::aten_cat::writer_arg::OUT_ADDR] = out_addr;
    }
    for (size_t k = 0; k < inputs.size(); ++k) {
        const uint32_t addr = inputs[k].buffer()->address();
        const size_t slot = table + (stride * k);
        if (reader[slot] != addr) {
            reader[slot] = addr;
        }
        if (writer[::aten_cat::writer_arg::READER_BASE + slot] != addr) {
            writer[::aten_cat::writer_arg::READER_BASE + slot] = addr;
        }
    }
}

}  // namespace ttnn::operations::aten_cat
