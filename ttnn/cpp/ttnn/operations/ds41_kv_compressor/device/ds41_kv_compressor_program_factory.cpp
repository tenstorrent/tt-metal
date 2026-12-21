// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds41_kv_compressor_program_factory.hpp"

#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "kernels/ds41_kv_compressor_args.hpp"

namespace ttnn::operations::ds41_kv_compressor {

using namespace tt::tt_metal;
namespace kargs = ::ds41_kv_compressor;

namespace {

constexpr const char* kKvcKernelDir = "ttnn/cpp/ttnn/operations/ds41_kv_compressor/device/kernels/";

std::string kvc_kernel_path(const char* name) { return std::string(kKvcKernelDir) + name; }

CBDescriptor kvc_cb(uint32_t index, DataType dtype, uint32_t page_size, uint32_t num_pages, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
        }},
    };
}

uint32_t take_semaphore(ProgramDescriptor& desc, const CoreCoord& core, const CoreRangeSet& cores) {
    const auto id = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
    TT_FATAL(id.has_value(), "ds41_kv_compressor: no free semaphore id on core {}", core);
    desc.semaphores.push_back(
        SemaphoreDescriptor{.id = *id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    return *id;
}

}  // namespace

ProgramDescriptor Ds41KvCompressorProgramFactory::create_descriptor(
    const Ds41KvCompressorParams& attrs, const Ds41KvCompressorInputs& t, Ds41KvCompressorOutputs& outputs) {
    Tensor& latent = std::get<0>(outputs);
    Tensor& records = std::get<1>(outputs);
    TT_FATAL(
        kargs::cb::WRITER_SCRATCH < hal::get_num_dataflow_buffers(),
        "ds41_kv_compressor: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        kargs::cb::WRITER_SCRATCH,
        hal::get_num_dataflow_buffers());

    const UnitGeometry g = unit_geometry(attrs.ratio);
    const uint32_t num_units = attrs.rows / kargs::UNIT_TOKENS;

    // Contiguous unit ranges over the first cores of the grid, row by row; the first num_units % cores get one
    // extra unit (the Python's split_units).
    const CoreCoord grid = t.p.device()->compute_with_storage_grid_size();
    const auto [num_cores, all_cores, group_1, group_2, units_1, units_2] =
        split_work_to_cores(grid, num_units, /*row_wise=*/true);
    TT_FATAL(num_cores > 0, "ds41_kv_compressor: no work units");
    TT_FATAL(
        units_1 <= kargs::P_DEPTH, "ds41_kv_compressor: the writer's gather share assumes <= P_DEPTH units per core");

    const CoreRangeSet core_set = all_cores.merge_ranges();
    std::vector<std::pair<CoreCoord, uint32_t>> core_units;
    core_units.reserve(num_cores);
    for (const auto& [group, units] : {std::pair{group_1, units_1}, std::pair{group_2, units_2}}) {
        for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, /*row_wise=*/true)) {
            core_units.emplace_back(core, units);
        }
    }

    const auto p_page = static_cast<uint32_t>(t.p.buffer()->page_size());
    const auto tab_page = static_cast<uint32_t>(t.cos.buffer()->page_size());
    const auto lat_page = static_cast<uint32_t>(latent.buffer()->page_size());
    const uint32_t rec_word_page = tile_size(DataType::UINT32);
    const uint32_t scratch_pages = 1 + tt::div_up(g.rows_per_unit * kargs::RECORD_BYTES, kargs::SCRATCH_PAGE) + 1;

    ProgramDescriptor desc;
    desc.cbs.push_back(kvc_cb(kargs::cb::P_CHUNKS, DataType::FLOAT32, p_page, kargs::P_DEPTH * g.tiles_in, core_set));
    desc.cbs.push_back(kvc_cb(
        kargs::cb::ROPE_TABLES, DataType::BFLOAT16, tab_page, kargs::P_DEPTH * kargs::ROPE_TABLE_TILES, core_set));
    desc.cbs.push_back(kvc_cb(kargs::cb::WEIGHT_TILES, DataType::BFLOAT16, tab_page, g.w_tiles, core_set));
    desc.cbs.push_back(
        kvc_cb(kargs::cb::LATENT_OUT, DataType::BFLOAT16, lat_page, kargs::OUT_DEPTH * g.x_tiles, core_set));
    desc.cbs.push_back(
        kvc_cb(kargs::cb::RECORD_WORDS, DataType::UINT32, rec_word_page, kargs::OUT_DEPTH * g.r_tiles, core_set));
    desc.cbs.push_back(
        kvc_cb(kargs::cb::WRITER_SCRATCH, DataType::UINT8, kargs::SCRATCH_PAGE, scratch_pages, core_set));

    const CoreCoord& first_core = core_units.front().first;
    const uint32_t sem_gather = take_semaphore(desc, first_core, core_set);
    const uint32_t sem_rec_ready = take_semaphore(desc, first_core, core_set);
    const uint32_t sem_rec_done = take_semaphore(desc, first_core, core_set);

    const uint32_t p_wt = t.p.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t brisc_cols = p_wt / 2;
    const uint32_t nc_rows = g.rows_per_unit / 2;

    // ---------------- reader ----------------
    std::vector<uint32_t> reader_ct(kargs::reader_ct::COUNT);
    reader_ct[kargs::reader_ct::RATIO] = attrs.ratio;
    reader_ct[kargs::reader_ct::CB_P_CHUNKS] = kargs::cb::P_CHUNKS;
    reader_ct[kargs::reader_ct::CB_ROPE_TABLES] = kargs::cb::ROPE_TABLES;
    reader_ct[kargs::reader_ct::TILES_IN] = g.tiles_in;
    reader_ct[kargs::reader_ct::P_WT] = p_wt;
    reader_ct[kargs::reader_ct::UNIT_TOKENS] = kargs::UNIT_TOKENS;
    reader_ct[kargs::reader_ct::NSPLIT] = kargs::NSPLIT;
    reader_ct[kargs::reader_ct::BRISC_COLS] = brisc_cols;
    reader_ct[kargs::reader_ct::SEM_GATHER] = sem_gather;
    reader_ct[kargs::reader_ct::CB_RECORD_WORDS] = kargs::cb::RECORD_WORDS;
    reader_ct[kargs::reader_ct::CB_WRITER_SCRATCH] = kargs::cb::WRITER_SCRATCH;
    reader_ct[kargs::reader_ct::R_TILES] = g.r_tiles;
    reader_ct[kargs::reader_ct::ROWS_PER_UNIT] = g.rows_per_unit;
    reader_ct[kargs::reader_ct::RECORD_BYTES] = kargs::RECORD_BYTES;
    reader_ct[kargs::reader_ct::NC_ROWS] = nc_rows;
    reader_ct[kargs::reader_ct::SEM_REC_READY] = sem_rec_ready;
    reader_ct[kargs::reader_ct::SEM_REC_DONE] = sem_rec_done;
    TensorAccessorArgs(*t.p.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.cos.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.sin.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*records.buffer()).append_to(reader_ct);

    KernelDescriptor reader;
    reader.kernel_source = kvc_kernel_path("ds41_kv_compressor_reader.cpp");
    reader.core_ranges = core_set;
    reader.compile_time_args = std::move(reader_ct);
    {
        // Pushed in the reader_common slot order: P_ADDR, COS_ADDR, SIN_ADDR, REC_ADDR, VALID.
        KernelDescriptor::RTArgList common;
        common.push_back(t.p.buffer());
        common.push_back(t.cos.buffer());
        common.push_back(t.sin.buffer());
        common.push_back(records.buffer());
        common.push_back(attrs.valid);
        reader.emplace_common_runtime_args(common);
        TT_FATAL(
            reader.common_runtime_args.size() == kargs::reader_common::COUNT,
            "ds41_kv_compressor: reader common args out of sync with ds41_kv_compressor_args.hpp");
    }
    reader.config = ReaderConfigDescriptor{};

    // ---------------- writer ----------------
    std::vector<uint32_t> writer_ct(kargs::writer_ct::COUNT);
    writer_ct[kargs::writer_ct::RATIO] = attrs.ratio;
    writer_ct[kargs::writer_ct::CB_WEIGHT_TILES] = kargs::cb::WEIGHT_TILES;
    writer_ct[kargs::writer_ct::CB_LATENT_OUT] = kargs::cb::LATENT_OUT;
    writer_ct[kargs::writer_ct::CB_RECORD_WORDS] = kargs::cb::RECORD_WORDS;
    writer_ct[kargs::writer_ct::CB_WRITER_SCRATCH] = kargs::cb::WRITER_SCRATCH;
    writer_ct[kargs::writer_ct::X_TILES] = g.x_tiles;
    writer_ct[kargs::writer_ct::R_TILES] = g.r_tiles;
    writer_ct[kargs::writer_ct::W_TILES] = g.w_tiles;
    writer_ct[kargs::writer_ct::ROWS_PER_UNIT] = g.rows_per_unit;
    writer_ct[kargs::writer_ct::RECORD_BYTES] = kargs::RECORD_BYTES;
    writer_ct[kargs::writer_ct::CB_P_CHUNKS] = kargs::cb::P_CHUNKS;
    writer_ct[kargs::writer_ct::TILES_IN] = g.tiles_in;
    writer_ct[kargs::writer_ct::P_WT] = p_wt;
    writer_ct[kargs::writer_ct::NSPLIT] = kargs::NSPLIT;
    writer_ct[kargs::writer_ct::BRISC_COLS] = brisc_cols;
    writer_ct[kargs::writer_ct::SEM_GATHER] = sem_gather;
    writer_ct[kargs::writer_ct::NC_ROWS] = nc_rows;
    writer_ct[kargs::writer_ct::SEM_REC_READY] = sem_rec_ready;
    writer_ct[kargs::writer_ct::SEM_REC_DONE] = sem_rec_done;
    writer_ct[kargs::writer_ct::OUT_DEPTH] = kargs::OUT_DEPTH;
    TensorAccessorArgs(*t.norm_weight.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*latent.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*records.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.p.buffer()).append_to(writer_ct);

    KernelDescriptor writer;
    writer.kernel_source = kvc_kernel_path("ds41_kv_compressor_writer.cpp");
    writer.core_ranges = core_set;
    writer.compile_time_args = std::move(writer_ct);
    {
        // Pushed in the writer_common slot order: W_ADDR, LAT_ADDR, REC_ADDR, VALID, P_ADDR.
        KernelDescriptor::RTArgList common;
        common.push_back(t.norm_weight.buffer());
        common.push_back(latent.buffer());
        common.push_back(records.buffer());
        common.push_back(attrs.valid);
        common.push_back(t.p.buffer());
        writer.emplace_common_runtime_args(common);
        TT_FATAL(
            writer.common_runtime_args.size() == kargs::writer_common::COUNT,
            "ds41_kv_compressor: writer common args out of sync with ds41_kv_compressor_args.hpp");
    }
    writer.config = WriterConfigDescriptor{};

    // ---------------- compute ----------------
    std::vector<uint32_t> compute_ct(kargs::compute_ct::COUNT);
    compute_ct[kargs::compute_ct::RATIO] = attrs.ratio;
    compute_ct[kargs::compute_ct::CB_P_CHUNKS] = kargs::cb::P_CHUNKS;
    compute_ct[kargs::compute_ct::CB_ROPE_TABLES] = kargs::cb::ROPE_TABLES;
    compute_ct[kargs::compute_ct::CB_WEIGHT_TILES] = kargs::cb::WEIGHT_TILES;
    compute_ct[kargs::compute_ct::CB_LATENT_OUT] = kargs::cb::LATENT_OUT;
    compute_ct[kargs::compute_ct::CB_RECORD_WORDS] = kargs::cb::RECORD_WORDS;
    compute_ct[kargs::compute_ct::TILES_IN] = g.tiles_in;
    compute_ct[kargs::compute_ct::X_TILES] = g.x_tiles;
    compute_ct[kargs::compute_ct::R_TILES] = g.r_tiles;
    compute_ct[kargs::compute_ct::W_TILES] = g.w_tiles;
    compute_ct[kargs::compute_ct::NSPLIT] = kargs::NSPLIT;

    KernelDescriptor compute;
    compute.kernel_source = kvc_kernel_path("ds41_kv_compressor_compute.cpp");
    compute.core_ranges = core_set;
    compute.compile_time_args = std::move(compute_ct);
    {
        std::vector<uint32_t> common(kargs::compute_common::COUNT);
        common[kargs::compute_common::EPS_BITS] = attrs.eps_bits;
        compute.common_runtime_args = std::move(common);
    }
    ComputeConfigDescriptor cfg{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = true,  // 8 fp32 DEST tiles: one unit lives in DEST at once
        .math_approx_mode = false,
    };
    // One mode per CB slot of any architecture (the host-side maximum); p reaches DEST as exact fp32.
    cfg.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    cfg.unpack_to_dest_mode[kargs::cb::P_CHUNKS] = UnpackToDestMode::UnpackToDestFp32;
    compute.config = cfg;

    // Per-core args: the unit range each core owns (fixed by ratio / rows in the key).
    reader.runtime_args.reserve(core_units.size());
    writer.runtime_args.reserve(core_units.size());
    compute.runtime_args.reserve(core_units.size());
    uint32_t first = 0;
    for (const auto& [core, count] : core_units) {
        KernelDescriptor::CoreRuntimeArgs r(kargs::reader_rt::COUNT);
        r[kargs::reader_rt::FIRST] = first;
        r[kargs::reader_rt::COUNT_UNITS] = count;
        reader.runtime_args.emplace_back(core, std::move(r));
        KernelDescriptor::CoreRuntimeArgs w(kargs::writer_rt::COUNT);
        w[kargs::writer_rt::FIRST] = first;
        w[kargs::writer_rt::COUNT_UNITS] = count;
        writer.runtime_args.emplace_back(core, std::move(w));
        KernelDescriptor::CoreRuntimeArgs c(kargs::compute_rt::COUNT);
        c[kargs::compute_rt::COUNT_UNITS] = count;
        compute.runtime_args.emplace_back(core, std::move(c));
        first += count;
    }

    desc.kernels.resize(kargs::kernel_index::COUNT);
    desc.kernels[kargs::kernel_index::READER] = std::move(reader);
    desc.kernels[kargs::kernel_index::WRITER] = std::move(writer);
    desc.kernels[kargs::kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void Ds41KvCompressorProgramFactory::override_runtime_arguments(
    Program& program,
    const Ds41KvCompressorParams& attrs,
    const Ds41KvCompressorInputs& t,
    Ds41KvCompressorOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins ratio, rows, math fidelity and the tensor specs, so every per-core arg (unit ranges) stays as
    // the miss wrote it. What varies per call is in the common args: every tensor address, plus valid and
    // eps_bits, which the key leaves out and this hook re-applies.
    const Tensor& latent = std::get<0>(outputs);
    const Tensor& records = std::get<1>(outputs);

    auto& reader = GetCommonRuntimeArgs(program, kargs::kernel_index::READER);
    reader[kargs::reader_common::P_ADDR] = t.p.buffer()->address();
    reader[kargs::reader_common::COS_ADDR] = t.cos.buffer()->address();
    reader[kargs::reader_common::SIN_ADDR] = t.sin.buffer()->address();
    reader[kargs::reader_common::REC_ADDR] = records.buffer()->address();
    reader[kargs::reader_common::VALID] = attrs.valid;

    auto& writer = GetCommonRuntimeArgs(program, kargs::kernel_index::WRITER);
    writer[kargs::writer_common::W_ADDR] = t.norm_weight.buffer()->address();
    writer[kargs::writer_common::LAT_ADDR] = latent.buffer()->address();
    writer[kargs::writer_common::REC_ADDR] = records.buffer()->address();
    writer[kargs::writer_common::VALID] = attrs.valid;
    writer[kargs::writer_common::P_ADDR] = t.p.buffer()->address();

    GetCommonRuntimeArgs(program, kargs::kernel_index::COMPUTE)[kargs::compute_common::EPS_BITS] = attrs.eps_bits;
}

}  // namespace ttnn::operations::ds41_kv_compressor
