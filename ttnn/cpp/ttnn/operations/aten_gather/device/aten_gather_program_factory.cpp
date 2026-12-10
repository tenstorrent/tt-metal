// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_gather_program_factory.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

#include "aten_gather_planner.hpp"
#include "kernels/aten_gather_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_gather {

using namespace tt::tt_metal;
namespace args = ::aten_gather;
namespace pl = planner;

namespace {

// Knobs of the descriptor builder (aten_gather_program_descriptor.py) that only the factory reads. The depths, batch
// sizes and slot counts below are tuning choices (units and pipeline reason on each), not hardware facts.
constexpr uint32_t kStagingPagesPerTile = (tt::constants::TILE_HEIGHT + pl::STAGING_ROWS - 1) / pl::STAGING_ROWS;
// cb_staging pages: the row reads of two output tiles in flight per core, capped by the transaction-id ring (one id
// per cb_ids page, per cb_staging page, and one for the reader's face-row moves).
constexpr uint32_t kStagingDepth = std::min(2 * kStagingPagesPerTile, pl::NOC_MAX_TRANSACTION_ID - pl::IDS_DEPTH - 1);
// Read mode (choice): ids of a tile row with > 16 valid rows as two 64-B face-row reads (1) instead of one span (0);
// the ids pages share the DRAM banks that serve x's spans, and the read phase is bound by those banks.
constexpr uint32_t kIdsSplitRead = 1;
// column-resident realization
// Batch (tiles per RISC): tiles whose ids are read / resolved per batch (the first batch under the column load).
constexpr uint32_t kColIdsBatch = 16;
// Buffering depth (output slots per RISC).
constexpr uint32_t kColOutDepth = 3;
// Chunk count: the root's column load in chunks, each multicast as soon as it lands.
constexpr uint32_t kColMcChunks = 4;
constexpr uint32_t kColMaxKeys = 1;  // one key per group
// tile_gather
// Buffering depth (cb_tiles pages, one staged source tile each): the reads of up to this many tiles are in flight per
// core behind their own transaction ids while the writer writes earlier pages.
constexpr uint32_t kTgDepth = 8;
// col_select
// Read-ahead (output tiles): tiles whose source reads are in flight while the reader copies the current one.
constexpr uint32_t kCsReadAhead = 1;
// Block size (distinct source tiles): a block of a core's output tiles of one tile row stages at most this many; a
// source staged for an earlier tile of the block is not re-read (one output tile may need 32 distinct tiles).
constexpr uint32_t kCsBlockSlots = 32;
// Ring of x tiles (tiles): the tiles not yet copied span at most kCsReadAhead + 1 blocks, + one block a slower picker
// may still read.
constexpr uint32_t kCsXSlots = (kCsReadAhead + 2) * kCsBlockSlots;
// Open-addressing table on the reader's stack (buckets): load <= 1/2.
constexpr uint32_t kCsDedupBuckets = 2 * kCsBlockSlots;
// Buffering depth (cb_out pages): the reader copies tile k + 1 while the writer writes tile k.
constexpr uint32_t kCsOutDepth = 2;
// One tile's plan page (cb_plan, bytes).
constexpr uint32_t kCsPlanBytes = 128;
// The stream-counter CBs' page (bytes): no data, their tiles_received registers are the counters.
constexpr uint32_t kSyncCbBytes = 16;
constexpr uint32_t kCsNumTrisc = 3;
constexpr uint32_t kCsWriterPicks = 1;
// Split points (cumulative, of a tile's 256 units): picker p copies units [cum[p - 1], cum[p]).
constexpr std::array<uint32_t, 5> kCsPickCum{51, 102, 154, 205, 256};
// gather (staged / direct)
// Buffering depth (cb_idx pages): index tiles k + 1, k + 2 on the wire while tile k is picked (one id each).
constexpr uint32_t kGaIdxDepth = 3;
// Buffering depth (cb_out pages): the RISCs pick tile k + 1 while tile k's write drains.
constexpr uint32_t kGaOutDepth = 2;
// The writer picks too: staged, its pick_rows range [cum[0], cum[1]); direct, face column 1.
constexpr uint32_t kGaWriterPicks = 1;
// Batch (elements of a face row picked per batch, a divisor of 16): index loads issued back to back, then the
// clamps and addresses, then the element loads, then the stores.
constexpr uint32_t kGaPickBatch = 16;
// Valid rows (<= 16) up to which an index tile is read as its two face-row runs instead of one span; 0 = always the
// span (measured flat, so parked at 0).
constexpr uint32_t kGaIdxFaceRowsMax = 0;
// Scratch slots per RISC (gather direct): tile k + 1's reads in flight while tile k is picked.
constexpr uint32_t kGaDirectSlots = 2;
constexpr uint32_t kGaNumTriscDone = 3;
const tt::tt_metal::CoreCoord kSharedRowRoot{0, 0};

using ArgVec = std::vector<std::variant<uint32_t, Buffer*>>;

std::string fx_kernel(const char* name) { return std::string(kKernelDir) + name; }

KernelDescriptor::RTArgList fx_list(const ArgVec& v) {
    KernelDescriptor::RTArgList list;
    for (const auto& a : v) {
        std::visit([&list](auto value) { list.push_back(value); }, a);
    }
    return list;
}

CBDescriptor fx_cb(const CoreRangeSet& cores, uint32_t id, uint32_t page_bytes, uint32_t depth, tt::DataFormat fmt) {
    return CBDescriptor{
        .total_size = depth * page_bytes,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id), .data_format = fmt, .page_size = page_bytes}},
    };
}

void fx_check_cb(uint32_t highest) {
    TT_FATAL(
        highest < hal::get_num_dataflow_buffers(),
        "aten_gather: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        highest,
        hal::get_num_dataflow_buffers());
}

uint32_t fx_alloc_sem(ProgramDescriptor& desc, const CoreRangeSet& cores) {
    const CoreCoord core = cores.ranges().front().start_coord;
    const auto id = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
    TT_FATAL(id.has_value(), "aten_gather: no free semaphore id on core {}", core);
    desc.semaphores.push_back(
        SemaphoreDescriptor{.id = *id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    return *id;
}

std::array<uint32_t, args::GEOMETRY_SHARED_WORDS> fx_geometry_shared(const pl::GatherGeometry& g) {
    std::array<uint32_t, args::GEOMETRY_SHARED_WORDS> w{};
    size_t i = 0;
    for (const uint32_t v :
         {g.inner,
          g.last,
          g.out_rows,
          g.out_row_tiles,
          g.out_col_tiles,
          g.x_col_tiles,
          g.stage_count,
          g.stage_stride,
          g.qt_tiles,
          g.t_tiles}) {
        w.at(i++) = v;
    }
    for (const uint32_t v : g.map_a) {
        w.at(i++) = v;
    }
    for (const uint32_t v : g.map_b) {
        w.at(i++) = v;
    }
    TT_FATAL(i == w.size(), "aten_gather: geometry words out of sync with gather_pick.hpp");
    return w;
}

// The Geometry's per-core head (core_first, core_num) at `at` of a core's list.
void fx_put_geometry_head(ArgVec& a, uint32_t at, const pl::CoreWork& work) {
    a.at(at) = work.first;
    a.at(at + 1) = work.count;
}

// The Geometry's shared words (inner .. map_b) at `at` of a kernel's common args.
void fx_put_geometry_shared(ArgVec& a, uint32_t at, const std::array<uint32_t, args::GEOMETRY_SHARED_WORDS>& shared) {
    for (size_t i = 0; i < shared.size(); ++i) {
        a.at(at + i) = shared[i];
    }
}

// A hit rewrites a slot only when the call's value differs from what the program holds.
void fx_set(RuntimeArgsData& a, uint32_t slot, uint32_t value) {
    if (a[slot] != value) {
        a[slot] = value;
    }
}

void fx_patch_common(Program& program, uint32_t kernel, std::initializer_list<std::pair<uint32_t, uint32_t>> slots) {
    auto& common = GetCommonRuntimeArgs(program, kernel);
    for (const auto& [slot, value] : slots) {
        fx_set(common, slot, value);
    }
}

// The plan a miss builds from. select_program_factory chose the factory with planner::choose_realization;
// the plan must take the same realization.
const pl::AtenGatherPlan& fx_plan(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, const Tensor& output, pl::Realization realization) {
    const auto& plan = pl::solve_plan(attrs, t.x, t.index, output);
    TT_FATAL(
        plan.realization == realization,
        "aten_gather: the plan's realization {} differs from the selected factory's {}",
        static_cast<uint32_t>(plan.realization),
        static_cast<uint32_t>(realization));
    return plan;
}

// ---------------------------------------------------------------------------------------------------------------
// row_gather, span realization
// ---------------------------------------------------------------------------------------------------------------

// The descriptor of both span factories; `split` is the selected factory's NoC read split, the plan's too.
ProgramDescriptor fx_row_gather_span(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output, bool split) {
    namespace rg = args::row_gather;
    const auto& plan = fx_plan(attrs, t, output, pl::Realization::RowGatherSpan);
    const auto& p = std::get<pl::RowGatherSpanPlan>(plan.detail);
    const auto& g = p.g;
    TT_FATAL(
        p.split_read_nocs == split,
        "aten_gather: the span plan's NoC read split ({}) differs from the selected factory's ({})",
        p.split_read_nocs,
        split);
    fx_check_cb(rg::cb::OUTPUT_TILES);
    const uint32_t direct = p.direct ? 1 : 0;
    const uint32_t sparse = p.sparse_write ? 1 : 0;

    ProgramDescriptor desc;
    desc.cbs.push_back(
        fx_cb(plan.rect, rg::cb::IDS, g.ids_span_bytes, pl::IDS_DEPTH, cb_dataformat_for(t.index.dtype())));
    if (sparse == 0) {
        desc.cbs.push_back(
            fx_cb(plan.rect, rg::cb::OUTPUT_TILES, g.tile_bytes, pl::OUT_DEPTH, cb_dataformat_for(output.dtype())));
    }
    if (direct == 0) {
        desc.cbs.push_back(
            fx_cb(plan.rect, rg::cb::STAGING, p.staging_page_bytes, kStagingDepth, cb_dataformat_for(t.x.dtype())));
    }

    std::vector<uint32_t> reader_ct(rg::reader_ct::COUNT);
    reader_ct[rg::reader_ct::CB_IDS] = rg::cb::IDS;
    reader_ct[rg::reader_ct::CB_STAGING] = rg::cb::STAGING;
    reader_ct[rg::reader_ct::IDS_DEPTH] = pl::IDS_DEPTH;
    reader_ct[rg::reader_ct::STAGING_DEPTH] = kStagingDepth;
    reader_ct[rg::reader_ct::STAGING_ROWS] = pl::STAGING_ROWS;
    reader_ct[rg::reader_ct::FACE_ROW_BYTES] = g.face_row_bytes;
    reader_ct[rg::reader_ct::FACE_BYTES] = g.face_bytes;
    reader_ct[rg::reader_ct::SPAN_BYTES] = g.span_bytes;
    reader_ct[rg::reader_ct::SLOT_BYTES] = g.slot_bytes;
    reader_ct[rg::reader_ct::HEADER_BYTES] = pl::HEADER_BYTES;
    reader_ct[rg::reader_ct::LANDING_ALIGN] = pl::LANDING_ALIGN_BYTES;
    reader_ct[rg::reader_ct::IDS_FACE_ROW_BYTES] = g.ids_face_row_bytes;
    reader_ct[rg::reader_ct::IDS_FACE_BYTES] = g.ids_face_bytes;
    reader_ct[rg::reader_ct::IDS_SPAN_BYTES] = g.ids_span_bytes;
    reader_ct[rg::reader_ct::X_PAGE_BYTES] = g.x_page_bytes;
    reader_ct[rg::reader_ct::INDEX_PAGE_BYTES] = g.index_page_bytes;
    reader_ct[rg::reader_ct::CB_OUTPUT_TILES] = rg::cb::OUTPUT_TILES;
    reader_ct[rg::reader_ct::READER_MOVE_ROWS] = p.reader_move_rows;
    reader_ct[rg::reader_ct::IDS_SPLIT_READ] = kIdsSplitRead;
    reader_ct[rg::reader_ct::LAST_COLS] = g.last_cols;
    reader_ct[rg::reader_ct::ELEM_BYTES] = g.elem_bytes;
    reader_ct[rg::reader_ct::DIRECT] = direct;
    reader_ct[rg::reader_ct::OUT_DEPTH] = pl::OUT_DEPTH;
    reader_ct[rg::reader_ct::TILE_BYTES] = g.tile_bytes;
    reader_ct[rg::reader_ct::IDS_KEY_BYTES] = g.ids_key_bytes;
    reader_ct[rg::reader_ct::SPARSE_WRITE] = sparse;
    TensorAccessorArgs(t.x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(t.index.buffer()).append_to(reader_ct);
    TensorAccessorArgs(output.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct(rg::writer_ct::COUNT);
    writer_ct[rg::writer_ct::CB_STAGING] = rg::cb::STAGING;
    writer_ct[rg::writer_ct::CB_OUTPUT_TILES] = rg::cb::OUTPUT_TILES;
    writer_ct[rg::writer_ct::OUT_DEPTH] = pl::OUT_DEPTH;
    writer_ct[rg::writer_ct::STAGING_ROWS] = pl::STAGING_ROWS;
    writer_ct[rg::writer_ct::FACE_ROW_BYTES] = g.face_row_bytes;
    writer_ct[rg::writer_ct::FACE_BYTES] = g.face_bytes;
    writer_ct[rg::writer_ct::SLOT_BYTES] = g.slot_bytes;
    writer_ct[rg::writer_ct::HEADER_BYTES] = pl::HEADER_BYTES;
    writer_ct[rg::writer_ct::TILE_BYTES] = g.tile_bytes;
    writer_ct[rg::writer_ct::READER_MOVE_ROWS] = p.reader_move_rows;
    writer_ct[rg::writer_ct::LAST_COLS] = g.last_cols;
    writer_ct[rg::writer_ct::ELEM_BYTES] = g.elem_bytes;
    writer_ct[rg::writer_ct::DIRECT] = direct;
    writer_ct[rg::writer_ct::SPARSE_WRITE] = sparse;
    TensorAccessorArgs(output.buffer()).append_to(writer_ct);

    ArgVec reader_common(rg::reader_common::COUNT, 0u);
    reader_common[rg::reader_common::X_ADDR] = t.x.buffer();
    reader_common[rg::reader_common::INDEX_ADDR] = t.index.buffer();
    reader_common[rg::reader_common::TABLE_ROWS] = g.table_rows;
    reader_common[rg::reader_common::TENSOR_ROWS] = g.tensor_rows;
    reader_common[rg::reader_common::TENSOR_ROW_TILES] = g.tensor_row_tiles;
    reader_common[rg::reader_common::TENSOR_COL_TILES] = g.tensor_col_tiles;
    reader_common[rg::reader_common::X_MATRIX_PAGES] = g.x_matrix_pages;
    reader_common[rg::reader_common::IDS_ROWS] = g.ids_rows;
    reader_common[rg::reader_common::IDS_B] = g.ids_b;
    reader_common[rg::reader_common::IDS_ROW_TILES] = g.ids_row_tiles;
    reader_common[rg::reader_common::IDS_COL_TILES] = g.ids_col_tiles;
    reader_common[rg::reader_common::IDS_KEYS] = uint32_t{0};  // IDS_BROADCAST is off in the source: no key broadcast
    reader_common[rg::reader_common::OUT_ADDR] = output.buffer();

    ArgVec writer_common(rg::writer_common::COUNT, 0u);
    writer_common[rg::writer_common::OUT_ADDR] = output.buffer();
    writer_common[rg::writer_common::TENSOR_ROWS] = g.tensor_rows;
    writer_common[rg::writer_common::TENSOR_ROW_TILES] = g.tensor_row_tiles;
    writer_common[rg::writer_common::TENSOR_COL_TILES] = g.tensor_col_tiles;

    // _reader_writer_kernels: west (or only) range reader NoC0 / writer NoC1, east range reader NoC1 / writer NoC0.
    std::vector<std::pair<const CoreRangeSet*, NOC>> groups{{&p.west, NOC::NOC_0}};
    if (p.split_read_nocs) {
        groups.emplace_back(&p.east, NOC::NOC_1);
    }
    for (const auto& [cores, reader_noc] : groups) {
        const NOC writer_noc = reader_noc == NOC::NOC_0 ? NOC::NOC_1 : NOC::NOC_0;
        KernelDescriptor reader;
        reader.kernel_source = fx_kernel("row_gather_reader.cpp");
        reader.core_ranges = *cores;
        reader.compile_time_args = reader_ct;
        reader.emplace_common_runtime_args(fx_list(reader_common));
        reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = reader_noc};
        KernelDescriptor writer;
        writer.kernel_source = fx_kernel("row_gather_writer.cpp");
        writer.core_ranges = *cores;
        writer.compile_time_args = writer_ct;
        writer.emplace_common_runtime_args(fx_list(writer_common));
        writer.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = writer_noc};
        for (const pl::CoreWork& w : plan.assignment) {
            if (!cores->contains(w.core)) {
                continue;
            }
            std::vector<uint32_t> r(rg::reader_rt::COUNT);
            r[rg::reader_rt::FIRST_TILE] = w.first;
            r[rg::reader_rt::NUM_TILES] = w.count;
            reader.runtime_args.emplace_back(w.core, r);
            std::vector<uint32_t> wr(rg::writer_rt::COUNT);
            wr[rg::writer_rt::FIRST_TILE] = w.first;
            wr[rg::writer_rt::NUM_TILES] = w.count;
            writer.runtime_args.emplace_back(w.core, wr);
        }
        // IDS_BROADCAST is off in the source: every reader takes the absent channel (ids_keys stays 0).
        ttnn::kernel_lib::host::attach_absent_mcast(reader, args::named::IDS_MCAST);
        desc.kernels.push_back(std::move(reader));
        desc.kernels.push_back(std::move(writer));
    }
    return desc;
}

// One reader / writer pair of the span realization: the tensor addresses are common args of both kernels.
void fx_patch_row_gather_span_pair(
    Program& program, uint32_t reader, uint32_t writer, uint32_t x_addr, uint32_t index_addr, uint32_t out_addr) {
    namespace rg = args::row_gather;
    fx_patch_common(
        program,
        reader,
        {{rg::reader_common::X_ADDR, x_addr},
         {rg::reader_common::INDEX_ADDR, index_addr},
         {rg::reader_common::OUT_ADDR, out_addr}});
    fx_patch_common(program, writer, {{rg::writer_common::OUT_ADDR, out_addr}});
}

}  // namespace

ProgramDescriptor RowGatherSpanProgramFactory::create_descriptor(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output) {
    return fx_row_gather_span(attrs, t, output, /*split=*/false);
}

void RowGatherSpanProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenGatherParams& /*attrs*/,
    const AtenGatherInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace rg = args::row_gather;
    // The key pins every geometry slot and the per-core ranges; only the tensor addresses are written here.
    fx_patch_row_gather_span_pair(
        program,
        rg::kernel::READER,
        rg::kernel::WRITER,
        t.x.buffer()->address(),
        t.index.buffer()->address(),
        output.buffer()->address());
}

ProgramDescriptor RowGatherSpanSplitProgramFactory::create_descriptor(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output) {
    return fx_row_gather_span(attrs, t, output, /*split=*/true);
}

void RowGatherSpanSplitProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenGatherParams& /*attrs*/,
    const AtenGatherInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace rg = args::row_gather;
    // As the unsplit form, for the west pair and the east pair.
    const uint32_t x_addr = t.x.buffer()->address();
    const uint32_t index_addr = t.index.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    fx_patch_row_gather_span_pair(program, rg::kernel::READER, rg::kernel::WRITER, x_addr, index_addr, out_addr);
    fx_patch_row_gather_span_pair(
        program, rg::kernel::READER_EAST, rg::kernel::WRITER_EAST, x_addr, index_addr, out_addr);
}

// ---------------------------------------------------------------------------------------------------------------
// row_gather, column-resident realization
// ---------------------------------------------------------------------------------------------------------------

ProgramDescriptor RowGatherColumnProgramFactory::create_descriptor(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output) {
    namespace rc = args::row_gather_column;
    const auto& plan = fx_plan(attrs, t, output, pl::Realization::RowGatherColumn);
    const auto& p = std::get<pl::RowGatherColumnPlan>(plan.detail);
    const auto& g = p.g;
    const CoreRangeSet& rect = plan.rect;
    fx_check_cb(rc::cb::SRC);
    TT_FATAL(
        g.col_bytes <= pl::COL_BUDGET_BYTES && g.x_tile_rows <= pl::NOC_MAX_TRANSACTION_ID_COUNT,
        "aten_gather: the resident column does not fit");

    ProgramDescriptor desc;
    const uint32_t ids_slot = 2 * g.ids_face_row_bytes;
    desc.cbs.push_back(fx_cb(rect, rc::cb::IDS, ids_slot, (4 * kColIdsBatch) + 1, cb_dataformat_for(t.index.dtype())));
    desc.cbs.push_back(
        fx_cb(rect, rc::cb::TABLE, g.x_page_bytes, kColMaxKeys * g.x_tile_rows, cb_dataformat_for(t.x.dtype())));
    desc.cbs.push_back(fx_cb(rect, rc::cb::OUT, g.tile_bytes, 2 * kColOutDepth, cb_dataformat_for(output.dtype())));
    desc.cbs.push_back(fx_cb(
        rect, rc::cb::SRC, tt::constants::TILE_HEIGHT * sizeof(uint32_t), 2 * kColIdsBatch, tt::DataFormat::UInt32));
    const uint32_t sem_col = fx_alloc_sem(desc, rect);

    auto ct_args = [&](bool loader) {
        std::vector<uint32_t> a(rc::ct::COUNT);
        a[rc::ct::LOADER] = loader ? 1 : 0;
        a[rc::ct::CB_IDS] = rc::cb::IDS;
        a[rc::ct::CB_COL] = rc::cb::TABLE;
        a[rc::ct::CB_OUT] = rc::cb::OUT;
        a[rc::ct::CB_SRC] = rc::cb::SRC;
        a[rc::ct::RES_BATCH] = kColIdsBatch;
        a[rc::ct::OUT_DEPTH] = kColOutDepth;
        a[rc::ct::FACE_ROW_BYTES] = g.face_row_bytes;
        a[rc::ct::FACE_BYTES] = g.face_bytes;
        a[rc::ct::ELEM_BYTES] = g.elem_bytes;
        a[rc::ct::LAST_COLS] = g.last_cols;
        a[rc::ct::X_PAGE_BYTES] = g.x_page_bytes;
        a[rc::ct::TILE_BYTES] = g.tile_bytes;
        a[rc::ct::IDS_FACE_ROW_BYTES] = g.ids_face_row_bytes;
        a[rc::ct::IDS_FACE_BYTES] = g.ids_face_bytes;
        a[rc::ct::INDEX_PAGE_BYTES] = g.index_page_bytes;
        a[rc::ct::MAX_KEYS] = kColMaxKeys;
        a[rc::ct::MC_CHUNKS] = kColMcChunks;
        TensorAccessorArgs(t.x.buffer()).append_to(a);
        TensorAccessorArgs(t.index.buffer()).append_to(a);
        TensorAccessorArgs(output.buffer()).append_to(a);
        return a;
    };

    KernelDescriptor reader;
    reader.kernel_source = fx_kernel("row_gather_column.cpp");
    reader.core_ranges = rect;
    reader.compile_time_args = ct_args(true);
    reader.config = ReaderConfigDescriptor{};
    KernelDescriptor writer;
    writer.kernel_source = fx_kernel("row_gather_column.cpp");
    writer.core_ranges = rect;
    writer.compile_time_args = ct_args(false);
    writer.config = WriterConfigDescriptor{};

    // The values every core shares are one common-arg row of each kernel (the same row on both).
    ArgVec shared_args(rc::common::COUNT, 0u);
    shared_args[rc::common::X_ADDR] = t.x.buffer();
    shared_args[rc::common::INDEX_ADDR] = t.index.buffer();
    shared_args[rc::common::OUT_ADDR] = output.buffer();
    shared_args[rc::common::TABLE_ROWS] = g.table_rows;
    shared_args[rc::common::TENSOR_ROWS] = g.tensor_rows;
    shared_args[rc::common::TENSOR_ROW_TILES] = g.tensor_row_tiles;
    shared_args[rc::common::TENSOR_COL_TILES] = g.tensor_col_tiles;
    shared_args[rc::common::X_MATRIX_PAGES] = g.x_matrix_pages;
    shared_args[rc::common::IDS_ROWS] = g.ids_rows;
    shared_args[rc::common::IDS_B] = g.ids_b;
    shared_args[rc::common::IDS_ROW_TILES] = g.ids_row_tiles;
    shared_args[rc::common::IDS_COL_TILES] = g.ids_col_tiles;
    shared_args[rc::common::X_TILE_ROWS] = g.x_tile_rows;
    shared_args[rc::common::UNITS_PER_KEY] = g.units_per_key;
    shared_args[rc::common::MPK] = g.mpk;
    shared_args[rc::common::SEM_ID] = sem_col;
    // one mc_row per multicast group, from MC_ROWS; each core of a group gets its row's slot
    for (const auto& row : p.mc_rows) {
        shared_args.insert(shared_args.end(), row.begin(), row.end());
    }
    reader.emplace_common_runtime_args(fx_list(shared_args));
    writer.emplace_common_runtime_args(fx_list(shared_args));

    for (const auto& c : p.cores) {
        ArgVec a(rc::rt::COUNT, 0u);
        a[rc::rt::FIRST_UNIT] = c.work.first;
        a[rc::rt::NUM_UNITS] = c.work.count;
        a[rc::rt::SHARE_ROLE] = c.share_role;
        if (c.share_role != 0) {
            TT_FATAL(c.mc_group < p.mc_rows.size(), "aten_gather: a group member without its multicast row");
            a[rc::rt::MC_ROW] = rc::common::MC_ROWS + (c.mc_group * rc::mc_row::WORDS);
        }
        // the BRISC takes local units [0, nb), the NCRISC [nb, n)
        a[rc::rt::MY_FIRST] = c.brisc_units;
        a[rc::rt::MY_N] = c.work.count - c.brisc_units;
        reader.emplace_runtime_args(c.work.core, a);
        a[rc::rt::MY_FIRST] = 0u;
        a[rc::rt::MY_N] = c.brisc_units;
        writer.emplace_runtime_args(c.work.core, a);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

void RowGatherColumnProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenGatherParams& /*attrs*/,
    const AtenGatherInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace rc = args::row_gather_column;
    // The addresses are common args of both kernels; the key pins every other slot.
    const uint32_t x_addr = t.x.buffer()->address();
    const uint32_t index_addr = t.index.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    for (const uint32_t kernel : {uint32_t{rc::kernel::READER}, uint32_t{rc::kernel::WRITER}}) {
        fx_patch_common(
            program,
            kernel,
            {{rc::common::X_ADDR, x_addr}, {rc::common::INDEX_ADDR, index_addr}, {rc::common::OUT_ADDR, out_addr}});
    }
}

// ---------------------------------------------------------------------------------------------------------------
// tile_gather
// ---------------------------------------------------------------------------------------------------------------

ProgramDescriptor TileGatherProgramFactory::create_descriptor(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output) {
    namespace tg = args::tile_gather;
    const auto& plan = fx_plan(attrs, t, output, pl::Realization::TileGather);
    const auto& p = std::get<pl::TileGatherPlan>(plan.detail);
    const CoreRangeSet& rect = plan.rect;
    fx_check_cb(tg::cb::TILES);
    TT_FATAL(p.tile_bytes == p.x_page_bytes, "aten_gather: whole x tiles are output tiles");
    const uint32_t page_bytes = pl::TG_HEADER_BYTES + p.tile_bytes;
    TT_FATAL(page_bytes % pl::LANDING_ALIGN_BYTES == 0, "aten_gather: tile_gather pages must stay aligned");

    ProgramDescriptor desc;
    desc.cbs.push_back(fx_cb(rect, tg::cb::IDS, p.ids_span_bytes, pl::IDS_DEPTH, cb_dataformat_for(t.index.dtype())));
    desc.cbs.push_back(fx_cb(rect, tg::cb::TILES, page_bytes, kTgDepth, cb_dataformat_for(t.x.dtype())));

    KernelDescriptor reader;
    reader.kernel_source = fx_kernel("tile_gather_reader.cpp");
    reader.core_ranges = rect;
    reader.compile_time_args.resize(tg::reader_ct::COUNT);
    auto& rct = reader.compile_time_args;
    rct[tg::reader_ct::CB_IDS] = tg::cb::IDS;
    rct[tg::reader_ct::CB_TILES] = tg::cb::TILES;
    rct[tg::reader_ct::IDS_DEPTH] = pl::IDS_DEPTH;
    rct[tg::reader_ct::TILES_DEPTH] = kTgDepth;
    rct[tg::reader_ct::HEADER_BYTES] = pl::TG_HEADER_BYTES;
    rct[tg::reader_ct::TILE_BYTES] = p.tile_bytes;
    rct[tg::reader_ct::IDS_FACE_ROW_BYTES] = p.ids_face_row_bytes;
    rct[tg::reader_ct::IDS_FACE_BYTES] = p.ids_face_bytes;
    rct[tg::reader_ct::IDS_SPAN_BYTES] = p.ids_span_bytes;
    rct[tg::reader_ct::X_PAGE_BYTES] = p.x_page_bytes;
    rct[tg::reader_ct::INDEX_PAGE_BYTES] = p.index_page_bytes;
    TensorAccessorArgs(t.x.buffer()).append_to(rct);
    TensorAccessorArgs(t.index.buffer()).append_to(rct);
    ArgVec rc(tg::reader_common::COUNT, 0u);
    rc[tg::reader_common::X_ADDR] = t.x.buffer();
    rc[tg::reader_common::INDEX_ADDR] = t.index.buffer();
    rc[tg::reader_common::SRC_DIM] = p.src_dim;
    rc[tg::reader_common::NUM_IDS] = p.num_ids;
    rc[tg::reader_common::QT_TILES] = p.qt_tiles;
    reader.emplace_common_runtime_args(fx_list(rc));
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = fx_kernel("tile_gather_writer.cpp");
    writer.core_ranges = rect;
    writer.compile_time_args.resize(tg::writer_ct::COUNT);
    auto& wct = writer.compile_time_args;
    wct[tg::writer_ct::CB_TILES] = tg::cb::TILES;
    wct[tg::writer_ct::HEADER_BYTES] = pl::TG_HEADER_BYTES;
    wct[tg::writer_ct::TILE_BYTES] = p.tile_bytes;
    wct[tg::writer_ct::PARTIAL] = p.partial;
    wct[tg::writer_ct::ELEM_BYTES] = p.elem_bytes;
    TensorAccessorArgs(output.buffer()).append_to(wct);
    ArgVec wc(tg::writer_common::COUNT, 0u);
    wc[tg::writer_common::OUT_ADDR] = output.buffer();
    wc[tg::writer_common::QT_TILES] = p.qt_tiles;
    wc[tg::writer_common::TILES_PER_MATRIX] = p.tiles_per_matrix;
    wc[tg::writer_common::MAT_COL_TILES] = p.mat_col_tiles;
    wc[tg::writer_common::LAST_ROWS] = p.last_rows;
    wc[tg::writer_common::LAST_COLS] = p.last_cols;
    writer.emplace_common_runtime_args(fx_list(wc));
    writer.config = WriterConfigDescriptor{};

    for (const pl::CoreWork& w : plan.assignment) {
        std::vector<uint32_t> r(tg::reader_rt::COUNT);
        r[tg::reader_rt::FIRST_TILE] = w.first;
        r[tg::reader_rt::NUM_TILES] = w.count;
        reader.runtime_args.emplace_back(w.core, r);
        std::vector<uint32_t> wr(tg::writer_rt::COUNT);
        wr[tg::writer_rt::NUM_TILES] = w.count;
        writer.runtime_args.emplace_back(w.core, wr);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

void TileGatherProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenGatherParams& /*attrs*/,
    const AtenGatherInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace tg = args::tile_gather;
    // The key pins the geometry and the ranges; the addresses are common args.
    fx_patch_common(
        program,
        tg::kernel::READER,
        {{tg::reader_common::X_ADDR, t.x.buffer()->address()},
         {tg::reader_common::INDEX_ADDR, t.index.buffer()->address()}});
    fx_patch_common(program, tg::kernel::WRITER, {{tg::writer_common::OUT_ADDR, output.buffer()->address()}});
}

// ---------------------------------------------------------------------------------------------------------------
// col_select
// ---------------------------------------------------------------------------------------------------------------

ProgramDescriptor ColSelectProgramFactory::create_descriptor(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output) {
    namespace cs = args::col_select;
    const auto& plan = fx_plan(attrs, t, output, pl::Realization::ColSelect);
    const auto& p = std::get<pl::ColSelectPlan>(plan.detail);
    const CoreRangeSet& rect = plan.rect;
    const bool row = p.stage_mode == cs::stage::ROW;
    fx_check_cb(cs::cb::SLICE);
    const tt::DataFormat idx_fmt = cb_dataformat_for(t.index.dtype());
    const uint32_t out_last_cols =
        p.num_ids - ((p.num_ids - 1) / tt::constants::TILE_WIDTH * tt::constants::TILE_WIDTH);

    ProgramDescriptor desc;
    desc.cbs.push_back(fx_cb(rect, cs::cb::IDS, p.ids_span_bytes, pl::IDS_DEPTH, idx_fmt));
    if (row) {
        desc.cbs.push_back(
            fx_cb(rect, cs::cb::X_SLOTS, p.row_bytes, args::CS_STAGE_DEPTH, cb_dataformat_for(t.x.dtype())));
    } else {
        desc.cbs.push_back(fx_cb(rect, cs::cb::X_SLOTS, p.tile_bytes, kCsXSlots, cb_dataformat_for(t.x.dtype())));
    }
    desc.cbs.push_back(fx_cb(rect, cs::cb::OUT, p.tile_bytes, kCsOutDepth, cb_dataformat_for(output.dtype())));
    desc.cbs.push_back(fx_cb(rect, cs::cb::PLAN, kCsPlanBytes, kCsOutDepth, idx_fmt));
    desc.cbs.push_back(fx_cb(rect, cs::cb::READY, kSyncCbBytes, 1, idx_fmt));
    for (uint32_t d = 0; d < 4; ++d) {
        desc.cbs.push_back(fx_cb(rect, cs::cb::DONE0 + d, kSyncCbBytes, 1, idx_fmt));
    }
    uint32_t sem0 = 0;
    if (row) {
        desc.cbs.push_back(fx_cb(rect, cs::cb::SLICE, kSyncCbBytes, 1, idx_fmt));
        sem0 = fx_alloc_sem(desc, rect);
        for (uint32_t s = 1; s < args::CS_STAGE_DEPTH; ++s) {
            TT_FATAL(
                fx_alloc_sem(desc, rect) == sem0 + s, "aten_gather: col_select slot semaphores must be consecutive");
        }
    }
    const uint32_t row_bytes = row ? p.row_bytes : 0;

    KernelDescriptor reader;
    reader.kernel_source = fx_kernel("col_select_reader.cpp");
    reader.core_ranges = rect;
    reader.compile_time_args.resize(cs::reader_ct::COUNT);
    auto& rct = reader.compile_time_args;
    rct[cs::reader_ct::CB_IDS] = cs::cb::IDS;
    rct[cs::reader_ct::CB_X_SLOTS] = cs::cb::X_SLOTS;
    rct[cs::reader_ct::CB_OUT] = cs::cb::OUT;
    rct[cs::reader_ct::IDS_DEPTH] = pl::IDS_DEPTH;
    rct[cs::reader_ct::X_SLOTS] = row ? args::CS_STAGE_DEPTH : kCsXSlots;
    rct[cs::reader_ct::BLOCK_SLOTS] = kCsBlockSlots;
    rct[cs::reader_ct::READ_AHEAD] = kCsReadAhead;
    rct[cs::reader_ct::ELEM_BYTES] = p.elem_bytes;
    rct[cs::reader_ct::FACE_ROW_BYTES] = p.face_row_bytes;
    rct[cs::reader_ct::FACE_BYTES] = p.face_bytes;
    rct[cs::reader_ct::TILE_BYTES] = p.tile_bytes;
    rct[cs::reader_ct::IDS_FACE_ROW_BYTES] = p.ids_face_row_bytes;
    rct[cs::reader_ct::IDS_FACE_BYTES] = p.ids_face_bytes;
    rct[cs::reader_ct::IDS_SPAN_BYTES] = p.ids_span_bytes;
    rct[cs::reader_ct::X_PAGE_BYTES] = p.x_page_bytes;
    rct[cs::reader_ct::INDEX_PAGE_BYTES] = p.index_page_bytes;
    rct[cs::reader_ct::DEDUP_BUCKETS] = kCsDedupBuckets;
    rct[cs::reader_ct::STAGE_MODE] = p.stage_mode;
    rct[cs::reader_ct::CB_PLAN] = cs::cb::PLAN;
    rct[cs::reader_ct::PLAN_DEPTH] = kCsOutDepth;
    rct[cs::reader_ct::NUM_TRISC] = kCsNumTrisc;
    rct[cs::reader_ct::WRITER_PICKS] = kCsWriterPicks;
    rct[cs::reader_ct::CUM1] = kCsPickCum[0];
    rct[cs::reader_ct::CB_READY] = cs::cb::READY;
    rct[cs::reader_ct::CB_DONE0] = cs::cb::DONE0;
    rct[cs::reader_ct::CB_SLICE] = cs::cb::SLICE;
    rct[cs::reader_ct::SEM0] = sem0;
    rct[cs::reader_ct::ROW_BYTES] = row_bytes;
    rct[cs::reader_ct::RSPLIT] = p.rsplit;
    TensorAccessorArgs(t.x.buffer()).append_to(rct);
    TensorAccessorArgs(t.index.buffer()).append_to(rct);
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = fx_kernel("col_select_writer.cpp");
    writer.core_ranges = rect;
    writer.compile_time_args.resize(cs::writer_ct::COUNT);
    auto& wct = writer.compile_time_args;
    wct[cs::writer_ct::CB_OUT] = cs::cb::OUT;
    wct[cs::writer_ct::FACE_ROW_BYTES] = p.face_row_bytes;
    wct[cs::writer_ct::FACE_BYTES] = p.face_bytes;
    wct[cs::writer_ct::TILE_BYTES] = p.tile_bytes;
    wct[cs::writer_ct::LAST_COLS] = out_last_cols;
    wct[cs::writer_ct::ELEM_BYTES] = p.elem_bytes;
    wct[cs::writer_ct::CB_PLAN] = cs::cb::PLAN;
    wct[cs::writer_ct::PLAN_DEPTH] = kCsOutDepth;
    wct[cs::writer_ct::NUM_TRISC] = kCsNumTrisc;
    wct[cs::writer_ct::WRITER_PICKS] = kCsWriterPicks;
    wct[cs::writer_ct::CUM1] = kCsPickCum[0];
    wct[cs::writer_ct::CUM2] = kCsPickCum[1];
    wct[cs::writer_ct::CB_READY] = cs::cb::READY;
    wct[cs::writer_ct::CB_DONE0] = cs::cb::DONE0;
    wct[cs::writer_ct::STAGE_MODE] = p.stage_mode;
    wct[cs::writer_ct::CB_STAGE] = cs::cb::X_SLOTS;
    wct[cs::writer_ct::STAGE_DEPTH] = row ? args::CS_STAGE_DEPTH : 0;
    wct[cs::writer_ct::ROW_BYTES] = row_bytes;
    wct[cs::writer_ct::CB_SLICE] = cs::cb::SLICE;
    wct[cs::writer_ct::SEM0] = sem0;
    wct[cs::writer_ct::RSPLIT] = p.rsplit;
    TensorAccessorArgs(output.buffer()).append_to(wct);
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor trisc;
    trisc.kernel_source = fx_kernel("col_select_trisc.cpp");
    trisc.core_ranges = rect;
    trisc.compile_time_args.resize(cs::trisc_ct::COUNT);
    auto& tct = trisc.compile_time_args;
    tct[cs::trisc_ct::CB_OUT] = cs::cb::OUT;
    tct[cs::trisc_ct::CB_PLAN] = cs::cb::PLAN;
    tct[cs::trisc_ct::PLAN_DEPTH] = kCsOutDepth;
    tct[cs::trisc_ct::OUT_DEPTH] = kCsOutDepth;
    tct[cs::trisc_ct::ELEM_BYTES] = p.elem_bytes;
    tct[cs::trisc_ct::FACE_ROW_BYTES] = p.face_row_bytes;
    tct[cs::trisc_ct::FACE_BYTES] = p.face_bytes;
    tct[cs::trisc_ct::TILE_BYTES] = p.tile_bytes;
    tct[cs::trisc_ct::CB_READY] = cs::cb::READY;
    tct[cs::trisc_ct::CB_DONE0] = cs::cb::DONE0;
    tct[cs::trisc_ct::CUM2] = kCsPickCum[1];
    tct[cs::trisc_ct::CUM3] = kCsPickCum[2];
    tct[cs::trisc_ct::CUM4] = kCsPickCum[3];
    tct[cs::trisc_ct::CUM5] = kCsPickCum[4];
    tct[cs::trisc_ct::RSPLIT] = p.rsplit;
    trisc.config = ComputeConfigDescriptor{};

    ArgVec rc(cs::reader_common::COUNT, 0u);
    rc[cs::reader_common::X_ADDR] = t.x.buffer();
    rc[cs::reader_common::INDEX_ADDR] = t.index.buffer();
    rc[cs::reader_common::X_COLS] = p.x_cols;
    rc[cs::reader_common::X_COL_TILES] = p.x_col_tiles;
    rc[cs::reader_common::TENSOR_ROWS] = p.tensor_rows;
    rc[cs::reader_common::TENSOR_ROW_TILES] = p.tensor_row_tiles;
    rc[cs::reader_common::OUT_COL_TILES] = p.out_col_tiles;
    rc[cs::reader_common::NUM_IDS] = p.num_ids;
    ArgVec wc(cs::writer_common::COUNT, 0u);
    wc[cs::writer_common::OUT_ADDR] = output.buffer();
    wc[cs::writer_common::TENSOR_ROWS] = p.tensor_rows;
    wc[cs::writer_common::TENSOR_ROW_TILES] = p.tensor_row_tiles;
    wc[cs::writer_common::OUT_COL_TILES] = p.out_col_tiles;
    wc[cs::writer_common::NUM_IDS] = p.num_ids;
    if (row) {
        for (const uint32_t xy : p.noc_table) {
            rc.emplace_back(xy);
            wc.emplace_back(xy);
        }
    }
    reader.emplace_common_runtime_args(fx_list(rc));
    writer.emplace_common_runtime_args(fx_list(wc));
    std::vector<uint32_t> tc(cs::trisc_common::COUNT);
    tc[cs::trisc_common::TENSOR_ROWS] = p.tensor_rows;
    tc[cs::trisc_common::TENSOR_ROW_TILES] = p.tensor_row_tiles;
    tc[cs::trisc_common::OUT_COL_TILES] = p.out_col_tiles;
    tc[cs::trisc_common::NUM_IDS] = p.num_ids;
    trisc.common_runtime_args = tc;

    for (size_t k = 0; k < plan.assignment.size(); ++k) {
        const pl::CoreWork& w = plan.assignment[k];
        std::vector<uint32_t> r(cs::reader_rt::COUNT);
        r[cs::reader_rt::FIRST_TILE] = w.first;
        r[cs::reader_rt::NUM_TILES] = w.count;
        r[cs::reader_rt::ME] = static_cast<uint32_t>(k);
        std::vector<uint32_t> wr(cs::writer_rt::COUNT);
        wr[cs::writer_rt::FIRST_TILE] = w.first;
        wr[cs::writer_rt::NUM_TILES] = w.count;
        wr[cs::writer_rt::ME] = static_cast<uint32_t>(k);
        if (row) {
            TT_FATAL(
                p.blocks.at(k).size() == args::CS_STAGE_DEPTH * args::CS_BLOCK_WORDS,
                "aten_gather: col_select block words out of sync with col_select_share.hpp");
            r.insert(r.end(), p.blocks[k].begin(), p.blocks[k].end());
            wr.insert(wr.end(), p.blocks[k].begin(), p.blocks[k].end());
        }
        reader.runtime_args.emplace_back(w.core, r);
        writer.runtime_args.emplace_back(w.core, wr);
        std::vector<uint32_t> tr(cs::trisc_rt::COUNT);
        tr[cs::trisc_rt::FIRST_TILE] = w.first;
        tr[cs::trisc_rt::NUM_TILES] = w.count;
        trisc.runtime_args.emplace_back(w.core, tr);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(trisc));
    return desc;
}

void ColSelectProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenGatherParams& /*attrs*/,
    const AtenGatherInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace cs = args::col_select;
    // The key pins the geometry, the NoC table and the blocks; the addresses are common args.
    fx_patch_common(
        program,
        cs::kernel::READER,
        {{cs::reader_common::X_ADDR, t.x.buffer()->address()},
         {cs::reader_common::INDEX_ADDR, t.index.buffer()->address()}});
    fx_patch_common(program, cs::kernel::WRITER, {{cs::writer_common::OUT_ADDR, output.buffer()->address()}});
}

// ---------------------------------------------------------------------------------------------------------------
// gather, staged realization
// ---------------------------------------------------------------------------------------------------------------

ProgramDescriptor GatherStagedProgramFactory::create_descriptor(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output) {
    namespace gs = args::gather_staged;
    const auto& plan = fx_plan(attrs, t, output, pl::Realization::GatherStaged);
    const auto& p = std::get<pl::GatherStagedPlan>(plan.detail);
    const auto& g = p.g;
    const CoreRangeSet& rect = plan.rect;
    fx_check_cb(gs::cb::DONE0 + kGaNumTriscDone - 1);
    const tt::DataFormat idx_fmt = cb_dataformat_for(t.index.dtype());
    const bool shared_row = !p.slices.empty();

    ProgramDescriptor desc;
    desc.cbs.push_back(fx_cb(rect, gs::cb::IDX, p.index_page_bytes, kGaIdxDepth, idx_fmt));
    desc.cbs.push_back(fx_cb(rect, gs::cb::STAGE, p.stage_page_bytes, p.stage_depth, cb_dataformat_for(t.x.dtype())));
    desc.cbs.push_back(fx_cb(rect, gs::cb::OUT, p.tile_bytes, kGaOutDepth, cb_dataformat_for(output.dtype())));
    if (p.num_trisc != 0) {
        desc.cbs.push_back(fx_cb(rect, gs::cb::READY, kSyncCbBytes, 1, idx_fmt));
        for (uint32_t d = 0; d < kGaNumTriscDone; ++d) {
            desc.cbs.push_back(fx_cb(rect, gs::cb::DONE0 + d, kSyncCbBytes, 1, idx_fmt));
        }
    }

    // semaphores, in the source's order: the root's slice counter, the padding gate, the group share's
    // slot counters and slice-landed flags; the stage_mcast channel takes the next free ids.
    const uint32_t gather_sem = shared_row ? fx_alloc_sem(desc, rect) : 0;
    const uint32_t gate_sem = p.sparse != 0 ? fx_alloc_sem(desc, rect) : 0;
    uint32_t gs_sem0 = 0;
    uint32_t gs_landed0 = 0;
    if (p.gs_on) {
        gs_sem0 = fx_alloc_sem(desc, rect);
        TT_FATAL(fx_alloc_sem(desc, rect) == gs_sem0 + 1, "aten_gather: slot counters must be consecutive");
        gs_landed0 = fx_alloc_sem(desc, rect);
        TT_FATAL(fx_alloc_sem(desc, rect) == gs_landed0 + 1, "aten_gather: landed flags must be consecutive");
    }

    KernelDescriptor reader;
    reader.kernel_source = fx_kernel("gather_reader.cpp");
    reader.core_ranges = rect;
    reader.compile_time_args.resize(gs::reader_ct::COUNT);
    auto& rct = reader.compile_time_args;
    rct[gs::reader_ct::REGIME] = g.regime;
    rct[gs::reader_ct::CB_IDX] = gs::cb::IDX;
    rct[gs::reader_ct::CB_STAGE] = gs::cb::STAGE;
    rct[gs::reader_ct::CB_OUT] = gs::cb::OUT;
    rct[gs::reader_ct::IDX_DEPTH] = kGaIdxDepth;
    rct[gs::reader_ct::STAGE_DEPTH] = p.stage_depth;
    rct[gs::reader_ct::WRITER_PICKS] = kGaWriterPicks;
    rct[gs::reader_ct::ELEM_BYTES] = p.elem_bytes;
    rct[gs::reader_ct::FACE_ROW_BYTES] = p.face_row_bytes;
    rct[gs::reader_ct::FACE_BYTES] = p.face_bytes;
    rct[gs::reader_ct::TILE_BYTES] = p.tile_bytes;
    rct[gs::reader_ct::IDS_FACE_ROW_BYTES] = p.ids_face_row_bytes;
    rct[gs::reader_ct::IDS_FACE_BYTES] = p.ids_face_bytes;
    rct[gs::reader_ct::IDX_PAGE_BYTES] = p.index_page_bytes;
    rct[gs::reader_ct::STAGE_PAGE_BYTES] = p.stage_page_bytes;
    rct[gs::reader_ct::LANDING_ALIGN] = pl::LANDING_ALIGN_BYTES;
    rct[gs::reader_ct::COMPACT] = g.compact;
    rct[gs::reader_ct::MAX_READS_PER_TRID] = pl::NOC_MAX_TRANSACTION_ID_COUNT;
    rct[gs::reader_ct::X_PAGE_BYTES] = p.x_page_bytes;
    rct[gs::reader_ct::INDEX_PAGE_BYTES] = p.index_page_bytes;
    rct[gs::reader_ct::PICK_BATCH] = kGaPickBatch;
    rct[gs::reader_ct::LAST_COLS] = g.last_cols;
    rct[gs::reader_ct::GATHER_SEM_ID] = gather_sem;
    rct[gs::reader_ct::IDX_FACE_ROWS_MAX] = kGaIdxFaceRowsMax;
    rct[gs::reader_ct::PAD_GATE] = p.sparse;
    rct[gs::reader_ct::GATE_SEM_ID] = gate_sem;
    rct[gs::reader_ct::CUM1] = p.cum[0];
    rct[gs::reader_ct::NUM_TRISC] = p.num_trisc;
    rct[gs::reader_ct::CB_READY] = gs::cb::READY;
    TensorAccessorArgs(t.x.buffer()).append_to(rct);
    TensorAccessorArgs(t.index.buffer()).append_to(rct);
    const KernelDescriptor::NamedCompileTimeArgs named{
        {args::named::GS_SHARE, p.gs_on ? 1U : 0U},
        {args::named::GS_SEM0, gs_sem0},
        {args::named::GS_LANDED0, gs_landed0},
        {args::named::BANDS, p.bands},
        {args::named::BAND_ROWS, p.band_rows}};
    reader.named_compile_time_args = named;
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = fx_kernel("gather_writer.cpp");
    writer.core_ranges = rect;
    writer.compile_time_args.resize(gs::writer_ct::COUNT);
    auto& wct = writer.compile_time_args;
    wct[gs::writer_ct::REGIME] = g.regime;
    wct[gs::writer_ct::CB_IDX] = gs::cb::IDX;
    wct[gs::writer_ct::CB_STAGE] = gs::cb::STAGE;
    wct[gs::writer_ct::CB_OUT] = gs::cb::OUT;
    wct[gs::writer_ct::WRITER_PICKS] = kGaWriterPicks;
    wct[gs::writer_ct::ELEM_BYTES] = p.elem_bytes;
    wct[gs::writer_ct::FACE_ROW_BYTES] = p.face_row_bytes;
    wct[gs::writer_ct::FACE_BYTES] = p.face_bytes;
    wct[gs::writer_ct::TILE_BYTES] = p.tile_bytes;
    wct[gs::writer_ct::IDS_FACE_ROW_BYTES] = p.ids_face_row_bytes;
    wct[gs::writer_ct::IDS_FACE_BYTES] = p.ids_face_bytes;
    wct[gs::writer_ct::LANDING_ALIGN] = pl::LANDING_ALIGN_BYTES;
    wct[gs::writer_ct::COMPACT] = g.compact;
    wct[gs::writer_ct::PICK_BATCH] = kGaPickBatch;
    wct[gs::writer_ct::LAST_COLS] = g.last_cols;
    wct[gs::writer_ct::SPARSE_WRITES] = p.sparse;
    wct[gs::writer_ct::OUT_DEPTH] = kGaOutDepth;
    wct[gs::writer_ct::GATE_SEM_ID] = gate_sem;
    wct[gs::writer_ct::CUM1] = p.cum[0];
    wct[gs::writer_ct::CUM2] = p.cum[1];
    wct[gs::writer_ct::NUM_TRISC] = p.num_trisc;
    wct[gs::writer_ct::CB_DONE0] = gs::cb::DONE0;
    TensorAccessorArgs(output.buffer()).append_to(wct);
    writer.named_compile_time_args = named;
    writer.named_compile_time_args.emplace_back(args::named::GS_STAGE_PAGE_BYTES, p.stage_page_bytes);
    writer.config = WriterConfigDescriptor{};

    const auto shared = fx_geometry_shared(g);
    ArgVec rc(gs::reader_common::COUNT, 0u);
    rc[gs::reader_common::X_ADDR] = t.x.buffer();
    rc[gs::reader_common::INDEX_ADDR] = t.index.buffer();
    rc[gs::reader_common::ROOT_X] = static_cast<uint32_t>(p.root_noc.x);
    rc[gs::reader_common::ROOT_Y] = static_cast<uint32_t>(p.root_noc.y);
    fx_put_geometry_shared(rc, gs::reader_common::GEOMETRY_SHARED, shared);
    ArgVec wc(gs::writer_common::COUNT, 0u);
    wc[gs::writer_common::OUT_ADDR] = output.buffer();
    fx_put_geometry_shared(wc, gs::writer_common::GEOMETRY_SHARED, shared);
    if (p.gs_on) {
        for (const uint32_t xy : p.noc_table) {
            rc.emplace_back(xy);
            wc.emplace_back(xy);
        }
    }
    reader.emplace_common_runtime_args(fx_list(rc));
    writer.emplace_common_runtime_args(fx_list(wc));

    const uint32_t num_cores = static_cast<uint32_t>(plan.assignment.size());
    for (uint32_t k = 0; k < num_cores; ++k) {
        const pl::CoreWork& w = plan.assignment[k];
        ArgVec r(gs::reader_rt::COUNT, 0u);
        fx_put_geometry_head(r, gs::reader_rt::GEOMETRY, w);
        if (shared_row) {
            r[gs::reader_rt::SLICE_FIRST] = p.slices.at(k)[0];
            r[gs::reader_rt::SLICE_UNITS] = p.slices.at(k)[1];
        }
        r[gs::reader_rt::GATHERED] = shared_row && w.core == kSharedRowRoot ? num_cores - 1 : 0u;
        ArgVec wr(gs::writer_rt::COUNT, 0u);
        fx_put_geometry_head(wr, gs::writer_rt::GEOMETRY, w);
        if (p.gs_on) {
            TT_FATAL(
                p.gs_blocks.at(k).size() == args::GS_BLOCKS * args::GS_BLOCK_WORDS,
                "aten_gather: group-share block words out of sync with gather_group_share.hpp");
            r.emplace_back(k);
            wr.emplace_back(k);
            for (const uint32_t v : p.gs_blocks[k]) {
                r.emplace_back(v);
                wr.emplace_back(v);
            }
        }
        reader.emplace_runtime_args(w.core, r);
        writer.emplace_runtime_args(w.core, wr);
    }

    if (shared_row) {
        // the row multicast from the root to the rectangle, on the reader's NoC0
        const CoreRange box = rect.ranges().front();
        const auto gx = static_cast<uint32_t>(box.end_coord.x + 1);
        const auto gy = static_cast<uint32_t>(box.end_coord.y + 1);
        const ttnn::kernel_lib::host::Mcast stage_mcast(
            *t.x.device(),
            ttnn::kernel_lib::host::McastConfig{.noc = NOC::NOC_0, .handshake = false},
            rect,
            gx * gy,
            ttnn::kernel_lib::host::McastFixedSenderConfig{
                .sender_index = static_cast<uint32_t>((kSharedRowRoot.y * gx) + kSharedRowRoot.x)});
        const std::array<std::reference_wrapper<KernelDescriptor>, 1> targets{std::ref(reader)};
        const CoreCoord first_core = box.start_coord;
        const auto first_sem = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
        TT_FATAL(first_sem.has_value(), "aten_gather: no free semaphore id for the stage multicast");
        stage_mcast.attach(desc, args::named::STAGE_MCAST, targets, *first_sem);
    } else {
        ttnn::kernel_lib::host::attach_absent_mcast(reader, args::named::STAGE_MCAST);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));

    if (p.num_trisc != 0) {
        KernelDescriptor trisc;
        trisc.kernel_source = fx_kernel("gather_trisc.cpp");
        trisc.core_ranges = rect;
        trisc.compile_time_args.resize(gs::trisc_ct::COUNT);
        auto& tct = trisc.compile_time_args;
        tct[gs::trisc_ct::REGIME] = g.regime;
        tct[gs::trisc_ct::CB_IDX] = gs::cb::IDX;
        tct[gs::trisc_ct::CB_STAGE] = gs::cb::STAGE;
        tct[gs::trisc_ct::CB_OUT] = gs::cb::OUT;
        tct[gs::trisc_ct::IDX_DEPTH] = kGaIdxDepth;
        tct[gs::trisc_ct::STAGE_DEPTH] = p.stage_depth;
        tct[gs::trisc_ct::OUT_DEPTH] = kGaOutDepth;
        tct[gs::trisc_ct::ELEM_BYTES] = p.elem_bytes;
        tct[gs::trisc_ct::FACE_ROW_BYTES] = p.face_row_bytes;
        tct[gs::trisc_ct::FACE_BYTES] = p.face_bytes;
        tct[gs::trisc_ct::TILE_BYTES] = p.tile_bytes;
        tct[gs::trisc_ct::IDS_FACE_ROW_BYTES] = p.ids_face_row_bytes;
        tct[gs::trisc_ct::IDS_FACE_BYTES] = p.ids_face_bytes;
        tct[gs::trisc_ct::IDX_PAGE_BYTES] = p.index_page_bytes;
        tct[gs::trisc_ct::STAGE_PAGE_BYTES] = p.stage_page_bytes;
        tct[gs::trisc_ct::LANDING_ALIGN] = pl::LANDING_ALIGN_BYTES;
        tct[gs::trisc_ct::COMPACT] = g.compact;
        tct[gs::trisc_ct::PICK_BATCH] = kGaPickBatch;
        tct[gs::trisc_ct::LAST_COLS] = g.last_cols;
        tct[gs::trisc_ct::CB_READY] = gs::cb::READY;
        tct[gs::trisc_ct::CB_DONE0] = gs::cb::DONE0;
        tct[gs::trisc_ct::CUM2] = p.cum[1];
        tct[gs::trisc_ct::CUM3] = p.cum[2];
        tct[gs::trisc_ct::CUM4] = p.cum[3];
        tct[gs::trisc_ct::CUM5] = p.cum[4];
        tct[gs::trisc_ct::BANDS] = p.bands;
        tct[gs::trisc_ct::BAND_ROWS] = p.band_rows;
        trisc.common_runtime_args.assign(shared.begin(), shared.end());
        for (const pl::CoreWork& w : plan.assignment) {
            std::vector<uint32_t> tr(gs::trisc_rt::COUNT);
            tr[gs::trisc_rt::CORE_FIRST] = w.first;
            tr[gs::trisc_rt::CORE_NUM] = w.count;
            trisc.runtime_args.emplace_back(w.core, tr);
        }
        trisc.config = ComputeConfigDescriptor{};
        desc.kernels.push_back(std::move(trisc));
    }
    return desc;
}

void GatherStagedProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenGatherParams& /*attrs*/,
    const AtenGatherInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace gs = args::gather_staged;
    // The key pins the geometry, the slices, the groups and the NoC table; the addresses are common args.
    fx_patch_common(
        program,
        gs::kernel::READER,
        {{gs::reader_common::X_ADDR, t.x.buffer()->address()},
         {gs::reader_common::INDEX_ADDR, t.index.buffer()->address()}});
    fx_patch_common(program, gs::kernel::WRITER, {{gs::writer_common::OUT_ADDR, output.buffer()->address()}});
}

// ---------------------------------------------------------------------------------------------------------------
// gather_cols, direct realization
// ---------------------------------------------------------------------------------------------------------------

ProgramDescriptor GatherDirectProgramFactory::create_descriptor(
    const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output) {
    namespace gd = args::gather_direct;
    const auto& plan = fx_plan(attrs, t, output, pl::Realization::GatherDirect);
    const auto& p = std::get<pl::GatherDirectPlan>(plan.detail);
    const auto& g = p.g;
    const CoreRangeSet& rect = plan.rect;
    fx_check_cb(gd::cb::OUT);

    ProgramDescriptor desc;
    desc.cbs.push_back(fx_cb(rect, gd::cb::IDX, p.index_page_bytes, kGaIdxDepth, cb_dataformat_for(t.index.dtype())));
    desc.cbs.push_back(fx_cb(rect, gd::cb::SCRATCH, p.slot_bytes, 2 * kGaDirectSlots, cb_dataformat_for(t.x.dtype())));
    desc.cbs.push_back(fx_cb(rect, gd::cb::OUT, p.tile_bytes, kGaOutDepth, cb_dataformat_for(output.dtype())));

    KernelDescriptor reader;
    reader.kernel_source = fx_kernel("gather_direct_reader.cpp");
    reader.core_ranges = rect;
    reader.compile_time_args.resize(gd::reader_ct::COUNT);
    auto& rct = reader.compile_time_args;
    rct[gd::reader_ct::CB_IDX] = gd::cb::IDX;
    rct[gd::reader_ct::CB_SCRATCH] = gd::cb::SCRATCH;
    rct[gd::reader_ct::CB_OUT] = gd::cb::OUT;
    rct[gd::reader_ct::IDX_DEPTH] = kGaIdxDepth;
    rct[gd::reader_ct::WRITER_PICKS] = kGaWriterPicks;
    rct[gd::reader_ct::ELEM_BYTES] = p.elem_bytes;
    rct[gd::reader_ct::FACE_ROW_BYTES] = p.face_row_bytes;
    rct[gd::reader_ct::FACE_BYTES] = p.face_bytes;
    rct[gd::reader_ct::TILE_BYTES] = p.tile_bytes;
    rct[gd::reader_ct::IDS_FACE_ROW_BYTES] = p.ids_face_row_bytes;
    rct[gd::reader_ct::IDS_FACE_BYTES] = p.ids_face_bytes;
    rct[gd::reader_ct::IDX_PAGE_BYTES] = p.index_page_bytes;
    rct[gd::reader_ct::X_PAGE_BYTES] = p.x_page_bytes;
    rct[gd::reader_ct::INDEX_PAGE_BYTES] = p.index_page_bytes;
    rct[gd::reader_ct::LAST_COLS] = g.last_cols;
    rct[gd::reader_ct::SLOT_ELEMS] = p.slot_elems;
    rct[gd::reader_ct::SLOT_BYTES] = p.slot_bytes;
    rct[gd::reader_ct::MAX_READS_PER_TRID] = pl::NOC_MAX_TRANSACTION_ID_COUNT;
    rct[gd::reader_ct::IDX_FACE_ROWS_MAX] = kGaIdxFaceRowsMax;
    TensorAccessorArgs(t.x.buffer()).append_to(rct);
    TensorAccessorArgs(t.index.buffer()).append_to(rct);
    const auto shared = fx_geometry_shared(g);
    ArgVec rc(gd::reader_common::COUNT, 0u);
    rc[gd::reader_common::X_ADDR] = t.x.buffer();
    rc[gd::reader_common::INDEX_ADDR] = t.index.buffer();
    fx_put_geometry_shared(rc, gd::reader_common::GEOMETRY_SHARED, shared);
    reader.emplace_common_runtime_args(fx_list(rc));
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = fx_kernel("gather_direct_writer.cpp");
    writer.core_ranges = rect;
    writer.compile_time_args.resize(gd::writer_ct::COUNT);
    auto& wct = writer.compile_time_args;
    wct[gd::writer_ct::CB_IDX] = gd::cb::IDX;
    wct[gd::writer_ct::CB_SCRATCH] = gd::cb::SCRATCH;
    wct[gd::writer_ct::CB_OUT] = gd::cb::OUT;
    wct[gd::writer_ct::IDX_DEPTH] = kGaIdxDepth;
    wct[gd::writer_ct::WRITER_PICKS] = kGaWriterPicks;
    wct[gd::writer_ct::ELEM_BYTES] = p.elem_bytes;
    wct[gd::writer_ct::FACE_ROW_BYTES] = p.face_row_bytes;
    wct[gd::writer_ct::FACE_BYTES] = p.face_bytes;
    wct[gd::writer_ct::TILE_BYTES] = p.tile_bytes;
    wct[gd::writer_ct::IDS_FACE_ROW_BYTES] = p.ids_face_row_bytes;
    wct[gd::writer_ct::IDS_FACE_BYTES] = p.ids_face_bytes;
    wct[gd::writer_ct::IDX_PAGE_BYTES] = p.index_page_bytes;
    wct[gd::writer_ct::X_PAGE_BYTES] = p.x_page_bytes;
    wct[gd::writer_ct::LAST_COLS] = g.last_cols;
    wct[gd::writer_ct::SLOT_ELEMS] = p.slot_elems;
    wct[gd::writer_ct::SLOT_BYTES] = p.slot_bytes;
    wct[gd::writer_ct::MAX_READS_PER_TRID] = pl::NOC_MAX_TRANSACTION_ID_COUNT;
    wct[gd::writer_ct::SPARSE_WRITES] = p.sparse;
    wct[gd::writer_ct::OUT_DEPTH] = kGaOutDepth;
    TensorAccessorArgs(output.buffer()).append_to(wct);
    TensorAccessorArgs(t.x.buffer()).append_to(wct);
    ArgVec wc(gd::writer_common::COUNT, 0u);
    wc[gd::writer_common::OUT_ADDR] = output.buffer();
    wc[gd::writer_common::X_ADDR] = t.x.buffer();
    fx_put_geometry_shared(wc, gd::writer_common::GEOMETRY_SHARED, shared);
    writer.emplace_common_runtime_args(fx_list(wc));
    writer.config = WriterConfigDescriptor{};

    for (const pl::CoreWork& w : plan.assignment) {
        ArgVec r(gd::reader_rt::COUNT, 0u);
        fx_put_geometry_head(r, gd::reader_rt::GEOMETRY, w);
        reader.emplace_runtime_args(w.core, r);
        ArgVec wr(gd::writer_rt::COUNT, 0u);
        fx_put_geometry_head(wr, gd::writer_rt::GEOMETRY, w);
        writer.emplace_runtime_args(w.core, wr);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

void GatherDirectProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenGatherParams& /*attrs*/,
    const AtenGatherInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    namespace gd = args::gather_direct;
    // The key pins the geometry and the ranges; the addresses are common args.
    const uint32_t x_addr = t.x.buffer()->address();
    fx_patch_common(
        program,
        gd::kernel::READER,
        {{gd::reader_common::X_ADDR, x_addr}, {gd::reader_common::INDEX_ADDR, t.index.buffer()->address()}});
    fx_patch_common(
        program,
        gd::kernel::WRITER,
        {{gd::writer_common::OUT_ADDR, output.buffer()->address()}, {gd::writer_common::X_ADDR, x_addr}});
}

}  // namespace ttnn::operations::aten_gather
