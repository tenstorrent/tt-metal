// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_sort_program_factory.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "aten_sort_planner.hpp"
#include "kernels/aten_sort_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_sort {

using namespace tt::tt_metal;
namespace args = ::aten_sort_args;

namespace {

constexpr const char* kAtenSortKernelDir = "ttnn/cpp/ttnn/operations/aten_sort/device/kernels/";

std::string aten_sort_kernel(const char* name) { return std::string(kAtenSortKernelDir) + name; }

// The kernels' -D macros, by name. Host only: the kernels test the macros themselves, so the args header they include
// must not declare an identifier spelled like one (it would expand to the macro's value).
namespace define {
constexpr const char* FACE_SPLIT = "FACE_SPLIT";
constexpr const char* FS_PERIOD = "FS_PERIOD";
constexpr const char* FS_LAST_VALID = "FS_LAST_VALID";
constexpr const char* FS_DOWN = "FS_DOWN";
constexpr const char* LS_CB_LIN = "LS_CB_LIN";
constexpr const char* LS_CHECKIN_OFF = "LS_CHECKIN_OFF";
constexpr const char* LS_SEM_PULLED = "LS_SEM_PULLED";
constexpr const char* DENSE_ROW = "DENSE_ROW";  // compute and the long writer on dense_row programs
constexpr const char* TK_WALK = "TK_WALK";
constexpr const char* TK_COLLECTOR_CORE = "TK_COLLECTOR_CORE";
constexpr const char* TK_CO_OFF = "TK_CO_OFF";
}  // namespace define

constexpr tt::DataFormat kWordFormat = tt::DataFormat::Int32;
constexpr tt::DataFormat kHalfFormat = tt::DataFormat::UInt16;

CBDescriptor aten_sort_cb(
    uint32_t index,
    uint32_t num_pages,
    uint32_t page_bytes,
    const CoreRangeSet& cores,
    tt::DataFormat format = kWordFormat,
    std::optional<uint32_t> alias = std::nullopt) {
    CBDescriptor cb{.total_size = num_pages * page_bytes, .core_ranges = cores};
    cb.format_descriptors.push_back(CBFormatDescriptor{
        .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page_bytes});
    if (alias.has_value()) {
        cb.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(*alias), .data_format = format, .page_size = page_bytes});
    }
    return cb;
}

plan::PlanInputs aten_sort_plan_inputs(const AtenSortParams& attrs, const Tensor& input) {
    plan::PlanInputs in;
    const auto& shape = input.logical_shape();
    for (uint32_t i = 0; i < shape.rank(); ++i) {
        in.shape.push_back(static_cast<uint32_t>(shape[static_cast<int32_t>(i)]));
    }
    in.dim = attrs.dim;
    in.k = attrs.k;
    in.is_topk = attrs.is_topk;
    in.dtype = input.dtype();
    in.grid = input.device()->compute_with_storage_grid_size();
    return in;
}

// The first num_cores of the grid in row-major order, their merged CoreRangeSet and NoC x | y << 16 words.
struct LongCores {
    std::vector<CoreCoord> logical;
    CoreRangeSet all;
    std::vector<uint32_t> noc_xy;
};

LongCores aten_sort_long_cores(IDevice* device, const CoreCoord& grid, uint32_t num_cores) {
    LongCores out;
    out.all = num_cores_to_corerangeset(num_cores, grid, /*row_wise=*/true);
    out.logical.reserve(num_cores);
    out.noc_xy.reserve(num_cores);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord core(i % grid.x, i / grid.x);
        out.logical.push_back(core);
        const CoreCoord v = device->worker_core_from_logical_core(core);
        out.noc_xy.push_back(static_cast<uint32_t>(v.x) | (static_cast<uint32_t>(v.y) << 16));
    }
    return out;
}

uint32_t aten_sort_take_semaphore(ProgramDescriptor& desc, const CoreRangeSet& cores) {
    const CoreCoord first = cores.ranges().front().start_coord;
    const auto id = desc.find_available_semaphore_id(first, tt::CoreType::WORKER);
    TT_FATAL(id.has_value(), "aten_sort: no free semaphore id");
    desc.semaphores.push_back(SemaphoreDescriptor{.id = *id, .core_ranges = cores, .initial_value = 0});
    return *id;
}

uint32_t aten_sort_zero_split(uint32_t i, uint32_t zero_units, uint32_t num_cores) {
    return static_cast<uint32_t>((static_cast<uint64_t>(i) * zero_units) / num_cores);
}

std::vector<uint32_t> aten_sort_dim_kind_compute(std::vector<uint32_t> ct, const plan::Geometry& g) {
    ct[args::compute_ct::DIM_KIND] = static_cast<uint32_t>(g.dim_kind);
    ct[args::compute_ct::MATRIX_TILE_COLS] = g.matrix_tile_cols;
    ct[args::compute_ct::LAST_TILE_COLS] = g.last_tile_cols;
    ct[args::compute_ct::CB_SPLIT_LAND_KEYS] = args::cb::SPLIT_LAND_KEYS;
    ct[args::compute_ct::CB_SPLIT_LAND_POS] = args::cb::SPLIT_LAND_POS;
    ct[args::compute_ct::CB_SPLIT_SYNC] = args::cb::SPLIT_SYNC;
    return ct;
}

// ---------------------------------------------------------------------------------------------------
// Short regimes and long_merge_split
// ---------------------------------------------------------------------------------------------------
ProgramDescriptor aten_sort_short_descriptor(
    const AtenSortParams& attrs, const plan::Plan& p, const Tensor& x, Tensor& values, Tensor& indices) {
    const auto& g = p.geom;
    const auto& sp = p.short_plan;
    auto* device = x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t tile_bytes = tt::tile_size(kWordFormat);
    const tt::DataFormat x_format = sp.io16 ? kHalfFormat : kWordFormat;
    const uint32_t x_cb_bytes = tt::tile_size(x_format);
    const uint32_t x_page_bytes = tt::tile_size(datatype_to_dataformat_converter(x.dtype()));
    const bool split = g.regime == plan::Regime::LongMergeSplit;
    const bool is_select = g.regime == plan::Regime::TopkSelect;

    struct Assignment {
        CoreCoord core;
        uint32_t first_unit, core_units, unit_step, tile_base;
        std::vector<uint32_t> partners;
    };
    std::vector<Assignment> assignment;
    CoreRangeSet all_cores;
    if (split) {
        const auto& sg = p.split;
        const LongCores lc = aten_sort_long_cores(device, grid, sg.group * sg.num_groups);
        all_cores = lc.all;
        for (uint32_t i = 0; i < lc.logical.size(); ++i) {
            const uint32_t grp = i / sg.group;
            const uint32_t rank = i % sg.group;
            const uint32_t rounds = (g.units - grp + sg.num_groups - 1) / sg.num_groups;
            std::vector<uint32_t> partners;
            partners.reserve(sg.partner_bits);
            for (uint32_t b = 0; b < sg.partner_bits; ++b) {
                partners.push_back(lc.noc_xy[(grp * sg.group) + (rank ^ (1u << b))]);
            }
            assignment.push_back({lc.logical[i], grp, rounds, sg.num_groups, rank * sp.local_tiles, partners});
        }
    } else {
        const auto [num_cores, cores, group_1, group_2, rows_1, rows_2] =
            split_work_to_cores(grid, sp.work_units, /*row_wise=*/true);
        all_cores = cores;
        uint32_t start = 0;
        for (const auto& [group, rows] : {std::pair{group_1, rows_1}, std::pair{group_2, rows_2}}) {
            if (rows == 0) {
                continue;
            }
            for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, /*row_wise=*/true)) {
                assignment.push_back({core, start, rows, 1, 0, {}});
                start += rows;
            }
        }
        TT_FATAL(start == sp.work_units, "aten_sort: work split covers {} of {} units", start, sp.work_units);
    }
    const uint32_t local_tiles = sp.local_tiles;
    const uint32_t block_tiles = sp.block_tile_rows * local_tiles;

    ProgramDescriptor desc;
    desc.cbs.push_back(aten_sort_cb(args::cb::X_TILES, sp.x_push_tiles * sp.x_depth, x_cb_bytes, all_cores, x_format));
    desc.cbs.push_back(
        aten_sort_cb(args::cb::VALUES_OUT, plan::SLAB_TILES * plan::OUT_DEPTH_SLABS, x_cb_bytes, all_cores, x_format));
    desc.cbs.push_back(
        aten_sort_cb(args::cb::INDICES_OUT, plan::SLAB_TILES * plan::OUT_DEPTH_SLABS, tile_bytes, all_cores));
    desc.cbs.push_back(
        aten_sort_cb(args::cb::NAN_FETCH, plan::NAN_FETCH_SLOTS + 1, plan::NAN_FETCH_ROW_BYTES, all_cores));
    if (sp.gen_pos_base) {
        desc.cbs.push_back(aten_sort_cb(args::cb::POS_BASE, 1, tile_bytes, all_cores));
    }
    if (g.resident) {
        desc.cbs.push_back(aten_sort_cb(
            args::cb::WORK_KEYS_A, block_tiles, tile_bytes, all_cores, kWordFormat, args::cb::WORK_KEYS_B));
        desc.cbs.push_back(
            aten_sort_cb(args::cb::WORK_POS_A, block_tiles, tile_bytes, all_cores, kWordFormat, args::cb::WORK_POS_B));
    }
    uint32_t sem_partner_base = 0;
    if (split) {
        desc.cbs.push_back(aten_sort_cb(args::cb::SPLIT_LAND_KEYS, local_tiles, tile_bytes, all_cores));
        desc.cbs.push_back(aten_sort_cb(args::cb::SPLIT_LAND_POS, local_tiles, tile_bytes, all_cores));
        desc.cbs.push_back(aten_sort_cb(args::cb::SPLIT_SYNC, 1, plan::CTRL_PAGE_BYTES, all_cores));
        for (uint32_t b = 0; b < p.split.partner_bits; ++b) {
            const uint32_t id = aten_sort_take_semaphore(desc, all_cores);
            if (b == 0) {
                sem_partner_base = id;
            }
            TT_FATAL(id == sem_partner_base + b, "aten_sort: partner semaphores must be consecutive");
        }
    }

    namespace rct = args::reader_ct;
    std::vector<uint32_t> reader_ct(rct::COUNT, 0u);
    reader_ct[rct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    reader_ct[rct::LINE_TILES_PADDED] = local_tiles;
    reader_ct[rct::CB_X_TILES] = args::cb::X_TILES;
    reader_ct[rct::CB_POS_BASE] = args::cb::POS_BASE;
    reader_ct[rct::X_PUSH_TILES] = sp.x_push_tiles;
    reader_ct[rct::GEN_POS_BASE] = sp.gen_pos_base ? 1u : 0u;
    reader_ct[rct::UNIT_STRIDE] = g.unit_stride;
    reader_ct[rct::SPLIT] = split ? 1u : 0u;
    reader_ct[rct::LOG2_LINE] = g.log2_line;
    reader_ct[rct::CB_LAND_KEYS] = args::cb::SPLIT_LAND_KEYS;
    reader_ct[rct::CB_LAND_POS] = args::cb::SPLIT_LAND_POS;
    reader_ct[rct::CB_SYNC] = args::cb::SPLIT_SYNC;
    reader_ct[rct::CB_WORK_KEYS] = args::cb::WORK_KEYS_A;
    reader_ct[rct::CB_WORK_POS] = args::cb::WORK_POS_A;
    reader_ct[rct::SEM_PARTNER_BASE] = sem_partner_base;
    reader_ct[rct::SPLIT_TOPK_TILES] = split ? p.split.topk_tiles : 0u;
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);

    namespace wct = args::writer_ct;
    std::vector<uint32_t> writer_ct(wct::COUNT, 0u);
    writer_ct[wct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    writer_ct[wct::OUT_N] = g.out_n;
    writer_ct[wct::DESCENDING] = attrs.descending ? 1u : 0u;
    writer_ct[wct::MATRIX_ROWS] = g.matrix_rows;
    writer_ct[wct::MATRIX_TILE_ROWS] = g.matrix_tile_rows;
    writer_ct[wct::NAN_FETCH_SLOTS] = plan::NAN_FETCH_SLOTS;
    writer_ct[wct::CB_VALUES_OUT] = args::cb::VALUES_OUT;
    writer_ct[wct::CB_INDICES_OUT] = args::cb::INDICES_OUT;
    writer_ct[wct::CB_NAN_FETCH] = args::cb::NAN_FETCH;
    writer_ct[wct::SLAB_TILES] = plan::SLAB_TILES;
    writer_ct[wct::DIM_KIND] = static_cast<uint32_t>(g.dim_kind);
    writer_ct[wct::UNIT_STRIDE] = g.unit_stride;
    writer_ct[wct::MATRIX_TILE_COLS] = g.matrix_tile_cols;
    writer_ct[wct::LAST_TILE_COLS] = g.last_tile_cols;
    writer_ct[wct::LOCAL_TILES] = local_tiles;
    writer_ct[wct::SPLIT] = split ? 1u : 0u;
    writer_ct[wct::VALUE_KIND] = p.value_kind;
    writer_ct[wct::X_PAGE_BYTES] = x_page_bytes;
    TensorAccessorArgs(*values.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*indices.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*x.buffer()).append_to(writer_ct);

    namespace cct = args::compute_ct;
    std::vector<uint32_t> compute_ct(cct::COUNT, 0u);
    compute_ct[cct::LINE_N] = g.n;
    compute_ct[cct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    compute_ct[cct::LINE_TILES_PADDED] = local_tiles;
    compute_ct[cct::LOG2_LINE] = g.log2_line;
    compute_ct[cct::BLOCK_TILE_ROWS] = sp.block_tile_rows;
    compute_ct[cct::DESCENDING] = attrs.descending ? 1u : 0u;
    compute_ct[cct::CB_X_TILES] = args::cb::X_TILES;
    compute_ct[cct::CB_POS_BASE] = args::cb::POS_BASE;
    compute_ct[cct::CB_WORK_KEYS_A] = args::cb::WORK_KEYS_A;
    compute_ct[cct::CB_WORK_KEYS_B] = args::cb::WORK_KEYS_B;
    compute_ct[cct::CB_WORK_POS_A] = args::cb::WORK_POS_A;
    compute_ct[cct::CB_WORK_POS_B] = args::cb::WORK_POS_B;
    compute_ct[cct::CB_VALUES_OUT] = args::cb::VALUES_OUT;
    compute_ct[cct::CB_INDICES_OUT] = args::cb::INDICES_OUT;
    compute_ct[cct::SLAB_TILES] = plan::SLAB_TILES;
    compute_ct[cct::OUT_N] = g.out_n;
    compute_ct[cct::IS_TOPK] = g.is_topk ? 1u : 0u;
    compute_ct[cct::TOPK_SELECT] = is_select ? 1u : 0u;
    compute_ct[cct::SEL_CHUNK_TILES] = sp.x_push_tiles;
    compute_ct[cct::LONG_TOPK] = 0u;
    compute_ct = aten_sort_dim_kind_compute(std::move(compute_ct), g);
    compute_ct[cct::SPLIT] = split ? 1u : 0u;
    compute_ct[cct::SPLIT_TOPK_TILES] = split ? p.split.topk_tiles : 0u;
    compute_ct[cct::VALUE_KIND] = p.value_kind;
    compute_ct[cct::IO16] = sp.io16 ? 1u : 0u;

    KernelDescriptor::Defines defines;
    if (is_select) {
        const bool down = g.dim_kind == plan::DimKind::SecondLast;
        const uint32_t period = down ? g.matrix_tile_cols : g.matrix_tile_rows;
        const uint32_t last_valid =
            down ? g.last_tile_cols : g.matrix_rows - (tt::constants::TILE_HEIGHT * (g.matrix_tile_rows - 1));
        defines.emplace_back(define::FACE_SPLIT, "1");
        defines.emplace_back(define::FS_PERIOD, std::to_string(period));
        defines.emplace_back(define::FS_LAST_VALID, std::to_string(last_valid));
        if (down) {
            defines.emplace_back(define::FS_DOWN, "1");
        }
    }

    KernelDescriptor reader{
        .kernel_source = aten_sort_kernel("aten_sort_reader.cpp"),
        .core_ranges = all_cores,
        .compile_time_args = std::move(reader_ct),
        .defines = defines,
        .config = ReaderConfigDescriptor{}};
    reader.emplace_common_runtime_args({x.buffer()});
    KernelDescriptor writer{
        .kernel_source = aten_sort_kernel("aten_sort_writer.cpp"),
        .core_ranges = all_cores,
        .compile_time_args = std::move(writer_ct),
        .defines = defines,
        .config = WriterConfigDescriptor{}};
    writer.emplace_common_runtime_args({values.buffer(), indices.buffer(), x.buffer()});
    KernelDescriptor compute{
        .kernel_source = aten_sort_kernel("aten_sort_compute.cpp"),
        .core_ranges = all_cores,
        .compile_time_args = std::move(compute_ct),
        .defines = defines,
        .config = ComputeConfigDescriptor{.fp32_dest_acc_en = true, .dst_full_sync_en = is_select}};
    TT_FATAL(
        reader.common_runtime_args.size() == args::reader_common::COUNT &&
            writer.common_runtime_args.size() == args::writer_common::COUNT,
        "aten_sort: common args out of sync with aten_sort_args.hpp");

    for (const auto& a : assignment) {
        std::vector<uint32_t> r(args::reader_rt::PARTNERS, 0u);
        r[args::reader_rt::FIRST_UNIT] = a.first_unit;
        r[args::reader_rt::CORE_UNITS] = a.core_units;
        r[args::reader_rt::UNIT_STEP] = a.unit_step;
        r[args::reader_rt::TILE_BASE] = a.tile_base;
        r.insert(r.end(), a.partners.begin(), a.partners.end());
        reader.runtime_args.emplace_back(a.core, std::move(r));
        std::vector<uint32_t> w(args::writer_rt::COUNT, 0u);
        w[args::writer_rt::FIRST_UNIT] = a.first_unit;
        w[args::writer_rt::CORE_UNITS] = a.core_units;
        w[args::writer_rt::UNIT_STEP] = a.unit_step;
        w[args::writer_rt::TILE_BASE] = a.tile_base;
        writer.runtime_args.emplace_back(a.core, std::move(w));
        std::vector<uint32_t> c(args::compute_rt::COUNT, 0u);
        c[args::compute_rt::CORE_UNITS] = a.core_units;
        c[args::compute_rt::FIRST_UNIT] = a.first_unit;
        c[args::compute_rt::UNIT_STEP] = a.unit_step;
        c[args::compute_rt::TILE_BASE] = a.tile_base;
        compute.runtime_args.emplace_back(a.core, std::move(c));
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

// ---------------------------------------------------------------------------------------------------
// long_line_sort
// ---------------------------------------------------------------------------------------------------
ProgramDescriptor aten_sort_long_sort_descriptor(
    const AtenSortParams& attrs, const plan::Plan& p, const Tensor& x, Tensor& values, Tensor& indices) {
    const auto& g = p.geom;
    const auto& lg = p.long_sort;
    auto* device = x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t tile_bytes = tt::tile_size(kWordFormat);
    const uint32_t group = lg.group;
    const uint32_t num_groups = lg.num_groups;
    const uint32_t num_cores = group * num_groups;
    const LongCores lc = aten_sort_long_cores(device, grid, num_cores);
    const CoreRangeSet& all = lc.all;
    const uint32_t ctrl = plan::CTRL_PAGE_BYTES;
    const uint32_t out_line_tiles = tt::div_up(g.out_n, tt::constants::TILE_WIDTH);
    const uint32_t zero_gate = lg.zero_units > 0 ? 1u : 0u;

    ProgramDescriptor desc;
    namespace cb = args::cb;
    desc.cbs.push_back(aten_sort_cb(cb::X_TILES, plan::SLAB_TILES * plan::IN_DEPTH_SLABS, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::WORK_KEYS_A, lg.work_cap, tile_bytes, all, kWordFormat, cb::WORK_KEYS_B));
    desc.cbs.push_back(aten_sort_cb(cb::WORK_POS_A, lg.work_cap, tile_bytes, all, kWordFormat, cb::WORK_POS_B));
    desc.cbs.push_back(aten_sort_cb(cb::RUN_KEYS, 2 * lg.block_a, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::RUN_POS, 2 * lg.block_a, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::LAND_KEYS, lg.land_cap, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::LAND_POS, lg.land_cap, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::SAMP_KEYS, lg.block_s, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::SAMP_POS, lg.block_s, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::SAMP_SORTED_KEYS, lg.block_s, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::SAMP_SORTED_POS, lg.block_s, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::CTRL, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::SENTINEL, 2, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::VALUES_OUT, lg.land_cap, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::INDICES_OUT, lg.land_cap, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::NAN_FETCH, plan::NAN_FETCH_SLOTS + 1, plan::NAN_FETCH_ROW_BYTES, all));
    desc.cbs.push_back(aten_sort_cb(cb::WCTRL, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::SCRATCH, 1, lg.scratch_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::HALF_GO, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::HALF_DONE, plan::SLAB_TILES, ctrl, all));
    if (lg.sorters == 2) {
        desc.cbs.push_back(aten_sort_cb(cb::POOL, 1, 2 * 2 * lg.block_s * tile_bytes, all));
    }
    desc.cbs.push_back(aten_sort_cb(cb::TASK, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::TASK_DONE, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::ZERO_GO, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::RUN_LIN, 4 * lg.block_a, tile_bytes, all));
    uint64_t l1_bytes = 0;
    for (const CBDescriptor& c : desc.cbs) {
        l1_bytes += c.total_size;
    }
    if (l1_bytes > plan::LONG_L1_BUDGET_BYTES) {
        throw std::invalid_argument(fmt::format(
            "aten_sort: a line of {} elements needs {} B of L1 per core on {} cores (budget {} B)",
            g.n,
            l1_bytes,
            group,
            plan::LONG_L1_BUDGET_BYTES));
    }

    std::array<uint32_t, args::sem::LONG_SORT_COUNT> sems{};
    for (uint32_t s = 0; s < args::sem::LONG_SORT_COUNT; ++s) {
        sems[s] = aten_sort_take_semaphore(desc, all);
    }
    const auto mcast_first = desc.find_available_semaphore_id(lc.logical.front(), tt::CoreType::WORKER);
    TT_FATAL(mcast_first.has_value(), "aten_sort: no free semaphore id for the multicast");

    const uint32_t descending = attrs.descending ? 1u : 0u;
    namespace rct = args::long_reader_ct;
    std::vector<uint32_t> reader_ct(rct::COUNT, 0u);
    reader_ct[rct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    reader_ct[rct::LINE_N] = g.n;
    reader_ct[rct::MATRIX_ROWS] = g.matrix_rows;
    reader_ct[rct::MATRIX_TILE_ROWS] = g.matrix_tile_rows;
    reader_ct[rct::DESCENDING] = descending;
    reader_ct[rct::GROUP_SIZE] = group;
    reader_ct[rct::SAMPLES] = lg.samples;
    reader_ct[rct::T_A] = lg.block_a;
    reader_ct[rct::T_S] = lg.block_s;
    reader_ct[rct::LAND_CAP] = lg.land_cap;
    reader_ct[rct::CB_X_TILES] = cb::X_TILES;
    reader_ct[rct::CB_RUN_KEYS] = cb::RUN_KEYS;
    reader_ct[rct::CB_RUN_POS] = cb::RUN_POS;
    reader_ct[rct::CB_LAND_KEYS] = cb::LAND_KEYS;
    reader_ct[rct::CB_LAND_POS] = cb::LAND_POS;
    reader_ct[rct::CB_SAMP_KEYS] = cb::SAMP_KEYS;
    reader_ct[rct::CB_SAMP_POS] = cb::SAMP_POS;
    reader_ct[rct::CB_SAMP_SORTED_KEYS] = cb::SAMP_SORTED_KEYS;
    reader_ct[rct::CB_SAMP_SORTED_POS] = cb::SAMP_SORTED_POS;
    reader_ct[rct::CB_CTRL] = cb::CTRL;
    reader_ct[rct::CB_WCTRL] = cb::WCTRL;
    reader_ct[rct::CB_SENTINEL] = cb::SENTINEL;
    reader_ct[rct::CB_SCRATCH] = cb::SCRATCH;
    reader_ct[rct::TABLE_OFF] = lg.table_off;
    reader_ct[rct::TABLE_STRIDE] = lg.table_stride;
    reader_ct[rct::SPLIT_OFF] = lg.split_off;
    reader_ct[rct::SPLIT_STRIDE] = lg.split_stride;
    reader_ct[rct::STAGE_OFF] = lg.stage_off;
    reader_ct[rct::SEM_SAMPLES] = sems[args::sem::SAMPLES];
    reader_ct[rct::SEM_TABLE] = sems[args::sem::TABLE];
    reader_ct[rct::VALUE_KIND] = p.value_kind;
    reader_ct[rct::SPLIT_READS] = 1u;
    reader_ct[rct::CB_HALF_GO] = cb::HALF_GO;
    reader_ct[rct::CB_HALF_DONE] = cb::HALF_DONE;
    reader_ct[rct::POOL_SORTERS] = lg.sorters;
    reader_ct[rct::HALF] = lg.half;
    reader_ct[rct::CB_POOL] = cb::POOL;
    reader_ct[rct::SEM_POOL] = sems[args::sem::POOL];
    reader_ct[rct::SEM_SPLITTERS] = sems[args::sem::SPLITTERS];
    reader_ct[rct::WRITER_ASSIST] = 1u;
    reader_ct[rct::CB_TASK] = cb::TASK;
    reader_ct[rct::CB_TASK_DONE] = cb::TASK_DONE;
    reader_ct[rct::PLAN_OFF] = lg.plan_off;
    reader_ct[rct::ZERO_GATE] = zero_gate;
    reader_ct[rct::CB_ZERO_GO] = cb::ZERO_GO;
    reader_ct[rct::SEM_LOADED] = sems[args::sem::LOADED];
    reader_ct[rct::GATE_OFF] = lg.gate_off;
    reader_ct[rct::PULL_OFF] = lg.pull_off;
    reader_ct[rct::ZERO_OFF] = lg.zero_off;
    reader_ct[rct::OUT_LINE_TILES] = out_line_tiles;
    reader_ct[rct::INDEX_ROWS] = 0u;
    reader_ct[rct::CB_WTASK] = cb::WTASK;
    reader_ct[rct::CB_WTASK_DONE] = cb::WTASK_DONE;
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*values.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*indices.buffer()).append_to(reader_ct);

    namespace wct = args::long_writer_ct;
    std::vector<uint32_t> writer_ct(wct::COUNT, 0u);
    writer_ct[wct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    writer_ct[wct::LINE_N] = g.n;
    writer_ct[wct::MATRIX_ROWS] = g.matrix_rows;
    writer_ct[wct::MATRIX_TILE_ROWS] = g.matrix_tile_rows;
    writer_ct[wct::DESCENDING] = descending;
    writer_ct[wct::GROUP_SIZE] = group;
    writer_ct[wct::NAN_FETCH_SLOTS] = plan::NAN_FETCH_SLOTS;
    writer_ct[wct::LAND_CAP] = lg.land_cap;
    writer_ct[wct::CB_VALUES_OUT] = cb::VALUES_OUT;
    writer_ct[wct::CB_INDICES_OUT] = cb::INDICES_OUT;
    writer_ct[wct::CB_NAN_FETCH] = cb::NAN_FETCH;
    writer_ct[wct::CB_WCTRL] = cb::WCTRL;
    writer_ct[wct::CB_SCRATCH] = cb::SCRATCH;
    writer_ct[wct::INBOX_OFF] = lg.inbox_off;
    writer_ct[wct::ZERO_OFF] = lg.zero_off;
    writer_ct[wct::SEM_TAIL] = sems[args::sem::TAIL];
    writer_ct[wct::OUT_N] = g.out_n;
    writer_ct[wct::VALUE_KIND] = p.value_kind;
    writer_ct[wct::SPLIT_READS] = 1u;
    writer_ct[wct::CB_HALF_GO] = cb::HALF_GO;
    writer_ct[wct::CB_HALF_DONE] = cb::HALF_DONE;
    writer_ct[wct::T_A] = lg.block_a;
    writer_ct[wct::WRITER_ASSIST] = 1u;
    writer_ct[wct::CB_TASK] = cb::TASK;
    writer_ct[wct::CB_TASK_DONE] = cb::TASK_DONE;
    writer_ct[wct::ZERO_GATE] = zero_gate;
    writer_ct[wct::CB_ZERO_GO] = cb::ZERO_GO;
    writer_ct[wct::ZFRONT_OFF] = lg.gate_off + 16;  // the zero-row frontier words (ZFRONT; ZBACK 16 B later)
    writer_ct[wct::INDEX_ROWS] = 0u;
    writer_ct[wct::CB_WTASK] = cb::WTASK;
    writer_ct[wct::CB_WTASK_DONE] = cb::WTASK_DONE;
    writer_ct[wct::PULL_OFF] = lg.pull_off;
    TensorAccessorArgs(*values.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*indices.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*x.buffer()).append_to(writer_ct);

    namespace cct = args::compute_ct;
    std::vector<uint32_t> compute_ct(cct::COUNT, 0u);
    compute_ct[cct::LINE_N] = g.n;
    compute_ct[cct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    compute_ct[cct::LINE_TILES_PADDED] = g.line_tiles_padded;
    compute_ct[cct::LOG2_LINE] = g.log2_line;
    compute_ct[cct::BLOCK_TILE_ROWS] = 1u;
    compute_ct[cct::DESCENDING] = descending;
    compute_ct[cct::CB_X_TILES] = cb::X_TILES;
    compute_ct[cct::CB_POS_BASE] = cb::X_TILES;
    compute_ct[cct::CB_WORK_KEYS_A] = cb::WORK_KEYS_A;
    compute_ct[cct::CB_WORK_KEYS_B] = cb::WORK_KEYS_B;
    compute_ct[cct::CB_WORK_POS_A] = cb::WORK_POS_A;
    compute_ct[cct::CB_WORK_POS_B] = cb::WORK_POS_B;
    compute_ct[cct::CB_VALUES_OUT] = cb::VALUES_OUT;
    compute_ct[cct::CB_INDICES_OUT] = cb::INDICES_OUT;
    compute_ct[cct::SLAB_TILES] = plan::SLAB_TILES;
    compute_ct[cct::OUT_N] = g.out_n;
    compute_ct[cct::IS_TOPK] = 0u;
    compute_ct[cct::IS_LONG] = 1u;
    compute_ct[cct::LONG_T_A] = lg.block_a;
    compute_ct[cct::LONG_T_S] = lg.block_s;
    compute_ct[cct::WORK_CAP] = lg.work_cap;
    compute_ct[cct::LAND_CAP] = lg.land_cap;
    compute_ct[cct::CB_RUN_KEYS] = cb::RUN_KEYS;
    compute_ct[cct::CB_RUN_POS] = cb::RUN_POS;
    compute_ct[cct::CB_LAND_KEYS] = cb::LAND_KEYS;
    compute_ct[cct::CB_LAND_POS] = cb::LAND_POS;
    compute_ct[cct::CB_SAMP_KEYS] = cb::SAMP_KEYS;
    compute_ct[cct::CB_SAMP_POS] = cb::SAMP_POS;
    compute_ct[cct::CB_SAMP_SORTED_KEYS] = cb::SAMP_SORTED_KEYS;
    compute_ct[cct::CB_SAMP_SORTED_POS] = cb::SAMP_SORTED_POS;
    compute_ct[cct::CB_CTRL] = cb::CTRL;
    compute_ct[cct::CB_SENTINEL] = cb::SENTINEL;
    compute_ct[cct::TOPK_SELECT] = 0u;
    compute_ct[cct::SEL_CHUNK_TILES] = 1u;
    compute_ct[cct::LONG_TOPK] = 0u;
    compute_ct = aten_sort_dim_kind_compute(std::move(compute_ct), g);
    compute_ct[cct::SPLIT] = 0u;
    compute_ct[cct::SPLIT_TOPK_TILES] = 0u;
    compute_ct[cct::VALUE_KIND] = p.value_kind;
    compute_ct[cct::IO16] = 0u;

    const KernelDescriptor::Defines long_defines{
        {define::LS_CB_LIN, std::to_string(cb::RUN_LIN)},
        {define::LS_CHECKIN_OFF, std::to_string(lg.checkin_off)},
        {define::LS_SEM_PULLED, std::to_string(sems[args::sem::PULLED])},
    };
    KernelDescriptor reader{
        .kernel_source = aten_sort_kernel("aten_sort_long_reader.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(reader_ct),
        .defines = long_defines,
        .config = ReaderConfigDescriptor{}};
    reader.emplace_common_runtime_args({x.buffer(), num_groups, values.buffer(), indices.buffer()});
    // the groups' rows of NoC words (long_reader_common::PEERS): consecutive cores, so group g's row is noc_xy's
    // [g * group, (g + 1) * group)
    reader.common_runtime_args.insert(reader.common_runtime_args.end(), lc.noc_xy.begin(), lc.noc_xy.end());
    KernelDescriptor writer{
        .kernel_source = aten_sort_kernel("aten_sort_long_writer.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(writer_ct),
        .defines = long_defines,
        .config = WriterConfigDescriptor{}};
    writer.emplace_common_runtime_args({values.buffer(), indices.buffer(), x.buffer(), num_groups});
    KernelDescriptor compute{
        .kernel_source = aten_sort_kernel("aten_sort_compute.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(compute_ct),
        .config = ComputeConfigDescriptor{.fp32_dest_acc_en = true, .dst_full_sync_en = false}};
    TT_FATAL(
        reader.common_runtime_args.size() == args::long_reader_common::PEERS + num_cores &&
            writer.common_runtime_args.size() == args::long_writer_common::COUNT,
        "aten_sort: common args out of sync with aten_sort_args.hpp");

    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = lc.logical[i];
        const uint32_t grp = i / group;
        const uint32_t rank = i % group;
        const uint32_t rounds = (lg.lines - grp + num_groups - 1) / num_groups;
        const uint32_t t0 = lg.starts[rank];
        const uint32_t t1 = lg.starts[rank + 1];
        const uint32_t z0 = aten_sort_zero_split(i, lg.zero_units, num_cores);
        const uint32_t z1 = aten_sort_zero_split(i + 1, lg.zero_units, num_cores);
        std::vector<uint32_t> r(args::long_reader_rt::COUNT, 0u);
        r[args::long_reader_rt::RANK] = rank;
        r[args::long_reader_rt::ROUNDS] = rounds;
        r[args::long_reader_rt::FIRST_LINE] = grp;
        r[args::long_reader_rt::T0] = t0;
        r[args::long_reader_rt::T1] = t1;
        r[args::long_reader_rt::ZERO_BEGIN] = z0;
        r[args::long_reader_rt::ZERO_END] = z1;
        reader.runtime_args.emplace_back(core, std::move(r));
        std::vector<uint32_t> w(args::long_writer_rt::COUNT, 0u);
        w[args::long_writer_rt::RANK] = rank;
        w[args::long_writer_rt::ROUNDS] = rounds;
        w[args::long_writer_rt::ZERO_BEGIN] = z0;
        w[args::long_writer_rt::ZERO_END] = z1;
        w[args::long_writer_rt::RIGHT_XY] = rank + 1 < group ? lc.noc_xy[i + 1] : 0u;
        w[args::long_writer_rt::FIRST_LINE] = grp;
        w[args::long_writer_rt::T0] = t0;
        w[args::long_writer_rt::T1] = t1;
        writer.runtime_args.emplace_back(core, std::move(w));
        const bool sorts = rank == 0 || (lg.sorters == 2 && rank == lg.half);
        std::vector<uint32_t> c(args::compute_long_rt::COUNT, 0u);
        c[args::compute_long_rt::ROUNDS] = rounds;
        c[args::compute_long_rt::SORTS] = sorts ? 1u : 0u;
        c[args::compute_long_rt::TILE_POS2] = 2 * tt::constants::TILE_WIDTH * t0;
        c[args::compute_long_rt::POS2_END] = 2 * std::min(tt::constants::TILE_WIDTH * t1, g.n);
        compute.runtime_args.emplace_back(core, std::move(c));
    }

    // Coordinator (rank 0) -> its group: the splitters, then the count table, every round.
    const ttnn::kernel_lib::host::Mcast mcast(
        *device,
        ttnn::kernel_lib::host::McastConfig{},
        all,
        group,
        ttnn::kernel_lib::host::McastFixedSenderConfig{.sender_index = 0},
        ttnn::kernel_lib::host::McastCoreOrder::RowMajor);
    const std::array kernels{std::ref(reader)};
    mcast.attach(desc, "mcast", kernels, *mcast_first);

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

// ---------------------------------------------------------------------------------------------------
// dense_row
// ---------------------------------------------------------------------------------------------------
ProgramDescriptor aten_sort_dense_row_descriptor(
    const AtenSortParams& attrs, const plan::Plan& p, const Tensor& x, Tensor& values, Tensor& indices) {
    const auto& g = p.geom;
    const auto& dr = p.dense_row;
    auto* device = x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t tile_bytes = tt::tile_size(kWordFormat);
    const uint32_t num_cores = dr.num_cores;
    const LongCores lc = aten_sort_long_cores(device, grid, num_cores);
    const CoreRangeSet& all = lc.all;
    const uint32_t block = plan::SLAB_TILES;
    const uint32_t ctrl = plan::CTRL_PAGE_BYTES;
    namespace cb = args::cb;

    ProgramDescriptor desc;
    desc.cbs.push_back(aten_sort_cb(cb::X_TILES, plan::SLAB_TILES * plan::IN_DEPTH_SLABS, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::WORK_KEYS_A, block, tile_bytes, all, kWordFormat, cb::WORK_KEYS_B));
    desc.cbs.push_back(aten_sort_cb(cb::WORK_POS_A, block, tile_bytes, all, kWordFormat, cb::WORK_POS_B));
    desc.cbs.push_back(aten_sort_cb(cb::SENTINEL, 2, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::VALUES_OUT, 2 * block, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::INDICES_OUT, 2 * block, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::NAN_FETCH, plan::NAN_FETCH_SLOTS + 1, plan::NAN_FETCH_ROW_BYTES, all));
    desc.cbs.push_back(aten_sort_cb(cb::WCTRL, 2, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::SCRATCH, 1, dr.scratch_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::HALF_GO, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::HALF_DONE, plan::SLAB_TILES, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::WTASK, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::WTASK_DONE, 1, ctrl, all));
    const uint32_t sem_tail = aten_sort_take_semaphore(desc, all);

    namespace rct = args::dense_reader_ct;
    std::vector<uint32_t> reader_ct(rct::COUNT, 0u);
    reader_ct[rct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    reader_ct[rct::LINE_N] = g.n;
    reader_ct[rct::MATRIX_ROWS] = g.matrix_rows;
    reader_ct[rct::MATRIX_TILE_ROWS] = g.matrix_tile_rows;
    reader_ct[rct::T_A] = block;
    reader_ct[rct::CB_X_TILES] = cb::X_TILES;
    reader_ct[rct::CB_WCTRL] = cb::WCTRL;
    reader_ct[rct::VALUE_KIND] = p.value_kind;
    reader_ct[rct::SPLIT_READS] = 1u;
    reader_ct[rct::CB_HALF_GO] = cb::HALF_GO;
    reader_ct[rct::CB_HALF_DONE] = cb::HALF_DONE;
    reader_ct[rct::INDEX_ROWS] = 1u;
    reader_ct[rct::CB_WTASK] = cb::WTASK;
    reader_ct[rct::CB_WTASK_DONE] = cb::WTASK_DONE;
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*indices.buffer()).append_to(reader_ct);

    namespace wct = args::long_writer_ct;
    std::vector<uint32_t> writer_ct(wct::COUNT, 0u);
    writer_ct[wct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    writer_ct[wct::LINE_N] = g.n;
    writer_ct[wct::MATRIX_ROWS] = g.matrix_rows;
    writer_ct[wct::MATRIX_TILE_ROWS] = g.matrix_tile_rows;
    writer_ct[wct::DESCENDING] = attrs.descending ? 1u : 0u;
    writer_ct[wct::GROUP_SIZE] = 1u;
    writer_ct[wct::NAN_FETCH_SLOTS] = plan::NAN_FETCH_SLOTS;
    writer_ct[wct::LAND_CAP] = block;
    writer_ct[wct::CB_VALUES_OUT] = cb::VALUES_OUT;
    writer_ct[wct::CB_INDICES_OUT] = cb::INDICES_OUT;
    writer_ct[wct::CB_NAN_FETCH] = cb::NAN_FETCH;
    writer_ct[wct::CB_WCTRL] = cb::WCTRL;
    writer_ct[wct::CB_SCRATCH] = cb::SCRATCH;
    writer_ct[wct::INBOX_OFF] = dr.inbox_off;
    writer_ct[wct::ZERO_OFF] = dr.zero_off;
    writer_ct[wct::SEM_TAIL] = sem_tail;
    writer_ct[wct::OUT_N] = g.out_n;
    writer_ct[wct::VALUE_KIND] = p.value_kind;
    writer_ct[wct::SPLIT_READS] = 1u;
    writer_ct[wct::CB_HALF_GO] = cb::HALF_GO;
    writer_ct[wct::CB_HALF_DONE] = cb::HALF_DONE;
    writer_ct[wct::T_A] = block;
    writer_ct[wct::WRITER_ASSIST] = 0u;
    writer_ct[wct::CB_TASK] = cb::TASK;
    writer_ct[wct::CB_TASK_DONE] = cb::TASK_DONE;
    writer_ct[wct::ZERO_GATE] = 0u;
    writer_ct[wct::CB_ZERO_GO] = cb::ZERO_GO;
    writer_ct[wct::ZFRONT_OFF] = dr.zfront_off;
    writer_ct[wct::INDEX_ROWS] = 1u;
    writer_ct[wct::CB_WTASK] = cb::WTASK;
    writer_ct[wct::CB_WTASK_DONE] = cb::WTASK_DONE;
    writer_ct[wct::PULL_OFF] = dr.pull_off;
    TensorAccessorArgs(*values.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*indices.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*x.buffer()).append_to(writer_ct);

    namespace cct = args::compute_ct;
    std::vector<uint32_t> compute_ct(cct::COUNT, 0u);
    compute_ct[cct::LINE_N] = g.n;
    compute_ct[cct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    compute_ct[cct::LINE_TILES_PADDED] = g.line_tiles_padded;
    compute_ct[cct::LOG2_LINE] = g.log2_line;
    compute_ct[cct::BLOCK_TILE_ROWS] = 1u;
    compute_ct[cct::DESCENDING] = attrs.descending ? 1u : 0u;
    compute_ct[cct::CB_X_TILES] = cb::X_TILES;
    compute_ct[cct::CB_POS_BASE] = cb::X_TILES;
    compute_ct[cct::CB_WORK_KEYS_A] = cb::WORK_KEYS_A;
    compute_ct[cct::CB_WORK_KEYS_B] = cb::WORK_KEYS_B;
    compute_ct[cct::CB_WORK_POS_A] = cb::WORK_POS_A;
    compute_ct[cct::CB_WORK_POS_B] = cb::WORK_POS_B;
    compute_ct[cct::CB_VALUES_OUT] = cb::VALUES_OUT;
    compute_ct[cct::CB_INDICES_OUT] = cb::INDICES_OUT;
    compute_ct[cct::SLAB_TILES] = plan::SLAB_TILES;
    compute_ct[cct::OUT_N] = g.out_n;
    compute_ct[cct::IS_TOPK] = 0u;
    compute_ct[cct::IS_LONG] = 1u;
    compute_ct[cct::LONG_T_A] = block;
    compute_ct[cct::LONG_T_S] = block;
    compute_ct[cct::WORK_CAP] = block;
    compute_ct[cct::LAND_CAP] = block;
    compute_ct[cct::CB_RUN_KEYS] = cb::RUN_KEYS;
    compute_ct[cct::CB_RUN_POS] = cb::RUN_POS;
    compute_ct[cct::CB_LAND_KEYS] = cb::LAND_KEYS;
    compute_ct[cct::CB_LAND_POS] = cb::LAND_POS;
    compute_ct[cct::CB_SAMP_KEYS] = cb::SAMP_KEYS;
    compute_ct[cct::CB_SAMP_POS] = cb::SAMP_POS;
    compute_ct[cct::CB_SAMP_SORTED_KEYS] = cb::SAMP_SORTED_KEYS;
    compute_ct[cct::CB_SAMP_SORTED_POS] = cb::SAMP_SORTED_POS;
    compute_ct[cct::CB_CTRL] = cb::CTRL;
    compute_ct[cct::CB_SENTINEL] = cb::SENTINEL;
    compute_ct[cct::TOPK_SELECT] = 0u;
    compute_ct[cct::SEL_CHUNK_TILES] = 1u;
    compute_ct[cct::LONG_TOPK] = 0u;
    compute_ct = aten_sort_dim_kind_compute(std::move(compute_ct), g);
    compute_ct[cct::SPLIT] = 0u;
    compute_ct[cct::SPLIT_TOPK_TILES] = 0u;
    compute_ct[cct::VALUE_KIND] = p.value_kind;
    compute_ct[cct::IO16] = 0u;

    KernelDescriptor reader{
        .kernel_source = aten_sort_kernel("aten_sort_dense_row_reader.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(reader_ct),
        .config = ReaderConfigDescriptor{}};
    reader.emplace_common_runtime_args({x.buffer(), num_cores, indices.buffer()});
    KernelDescriptor writer{
        .kernel_source = aten_sort_kernel("aten_sort_long_writer.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(writer_ct),
        .defines =
            {{define::LS_CB_LIN, std::to_string(cb::RUN_LIN)},
             {define::LS_CHECKIN_OFF, std::to_string(dr.checkin_off)},
             {define::DENSE_ROW, "1"}},
        .config = WriterConfigDescriptor{}};
    writer.emplace_common_runtime_args({values.buffer(), indices.buffer(), x.buffer(), num_cores, g.tensor_line_tiles});
    KernelDescriptor compute{
        .kernel_source = aten_sort_kernel("aten_sort_compute.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(compute_ct),
        .defines = {{define::DENSE_ROW, "1"}},
        .config = ComputeConfigDescriptor{.fp32_dest_acc_en = true, .dst_full_sync_en = false}};
    compute.common_runtime_args.assign(args::compute_dense_common::COUNT, 0u);
    compute.common_runtime_args[args::compute_dense_common::POS2_END] = 2 * g.n;
    TT_FATAL(
        reader.common_runtime_args.size() == args::dense_reader_common::COUNT &&
            writer.common_runtime_args.size() == args::dense_writer_common::COUNT,
        "aten_sort: common args out of sync with aten_sort_args.hpp");

    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = lc.logical[i];
        const uint32_t rounds = (dr.lines - i + num_cores - 1) / num_cores;
        std::vector<uint32_t> r(args::dense_reader_rt::COUNT, 0u);
        r[args::dense_reader_rt::ROUNDS] = rounds;
        r[args::dense_reader_rt::FIRST_LINE] = i;
        reader.runtime_args.emplace_back(core, std::move(r));
        std::vector<uint32_t> w(args::dense_writer_rt::COUNT, 0u);
        w[args::dense_writer_rt::RANK] = 0u;
        w[args::dense_writer_rt::ROUNDS] = rounds;
        w[args::dense_writer_rt::ZERO_BEGIN] = aten_sort_zero_split(i, dr.zero_units, num_cores);
        w[args::dense_writer_rt::ZERO_END] = aten_sort_zero_split(i + 1, dr.zero_units, num_cores);
        w[args::dense_writer_rt::RIGHT_XY] = 0u;
        w[args::dense_writer_rt::FIRST_LINE] = i;
        w[args::dense_writer_rt::T0] = 0u;
        writer.runtime_args.emplace_back(core, std::move(w));
        std::vector<uint32_t> c(args::compute_dense_rt::COUNT, 0u);
        c[args::compute_dense_rt::ROUNDS] = rounds;
        compute.runtime_args.emplace_back(core, std::move(c));
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

// ---------------------------------------------------------------------------------------------------
// long_line_topk
// ---------------------------------------------------------------------------------------------------
ProgramDescriptor aten_sort_long_topk_descriptor(
    const AtenSortParams& attrs, const plan::Plan& p, const Tensor& x, Tensor& values, Tensor& indices) {
    const auto& g = p.geom;
    const auto& lt = p.long_topk;
    auto* device = x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t tile_bytes = tt::tile_size(kWordFormat);
    const uint32_t group = lt.group;
    const uint32_t cpg = lt.cores_per_group;
    const uint32_t num_groups = lt.num_groups;
    const uint32_t num_cores = cpg * num_groups;
    const bool dedc = lt.dedicated_collector;
    const LongCores lc = aten_sort_long_cores(device, grid, num_cores);
    const CoreRangeSet& all = lc.all;
    const uint32_t ctrl = plan::CTRL_PAGE_BYTES;
    namespace cb = args::cb;

    ProgramDescriptor desc;
    desc.cbs.push_back(aten_sort_cb(cb::X_TILES, plan::SLAB_TILES * plan::IN_DEPTH_SLABS, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::RUN_KEYS, plan::SLAB_TILES * plan::RUN_DEPTH_SLABS, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::RUN_POS, plan::SLAB_TILES * plan::RUN_DEPTH_SLABS, tile_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::NAN_FETCH, plan::NAN_FETCH_SLOTS + 1, plan::NAN_FETCH_ROW_BYTES, all));
    desc.cbs.push_back(aten_sort_cb(cb::SCRATCH, 1, lt.scratch_bytes, all));
    desc.cbs.push_back(aten_sort_cb(cb::HALF_GO, 1, ctrl, all));
    desc.cbs.push_back(aten_sort_cb(cb::HALF_DONE, plan::SLAB_TILES, ctrl, all));
    const uint32_t sem_free = aten_sort_take_semaphore(desc, all);
    const uint32_t descending = attrs.descending ? 1u : 0u;

    namespace rct = args::topk_reader_ct;
    std::vector<uint32_t> reader_ct(rct::COUNT, 0u);
    reader_ct[rct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    reader_ct[rct::LINE_N] = g.n;
    reader_ct[rct::MATRIX_ROWS] = g.matrix_rows;
    reader_ct[rct::MATRIX_TILE_ROWS] = g.matrix_tile_rows;
    reader_ct[rct::DESCENDING] = descending;
    reader_ct[rct::GROUP_SIZE] = group;
    reader_ct[rct::OUT_N] = g.out_n;
    reader_ct[rct::RUN_STRIDE] = lt.run_stride;
    reader_ct[rct::CB_X_TILES] = cb::X_TILES;
    reader_ct[rct::CB_RUN_KEYS] = cb::RUN_KEYS;
    reader_ct[rct::CB_RUN_POS] = cb::RUN_POS;
    reader_ct[rct::CB_SCRATCH] = cb::SCRATCH;
    reader_ct[rct::LAND_OFF] = lt.land_off;
    reader_ct[rct::STAGE_OFF] = lt.stage_off;
    reader_ct[rct::TAGS_OFF] = lt.tags_off;
    reader_ct[rct::TICKETS_OFF] = lt.tickets_off;
    reader_ct[rct::RET_OFF] = lt.ret_off;
    reader_ct[rct::SEM_FREE] = sem_free;
    reader_ct[rct::SPLIT_READS] = 1u;
    reader_ct[rct::CB_HALF_GO] = cb::HALF_GO;
    reader_ct[rct::CB_HALF_DONE] = cb::HALF_DONE;
    reader_ct[rct::VALUE_KIND] = p.value_kind;
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);

    namespace wct = args::topk_writer_ct;
    std::vector<uint32_t> writer_ct(wct::COUNT, 0u);
    writer_ct[wct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    writer_ct[wct::LINE_N] = g.n;
    writer_ct[wct::MATRIX_ROWS] = g.matrix_rows;
    writer_ct[wct::MATRIX_TILE_ROWS] = g.matrix_tile_rows;
    writer_ct[wct::DESCENDING] = descending;
    writer_ct[wct::GROUP_SIZE] = group;
    writer_ct[wct::OUT_N] = g.out_n;
    writer_ct[wct::RUN_STRIDE] = lt.run_stride;
    writer_ct[wct::NAN_FETCH_SLOTS] = plan::NAN_FETCH_SLOTS;
    writer_ct[wct::CB_NAN_FETCH] = cb::NAN_FETCH;
    writer_ct[wct::CB_SCRATCH] = cb::SCRATCH;
    writer_ct[wct::LAND_OFF] = lt.land_off;
    writer_ct[wct::TAGS_OFF] = lt.tags_off;
    writer_ct[wct::TICKETS_OFF] = lt.tickets_off;
    writer_ct[wct::OUT_OFF] = lt.out_off;
    writer_ct[wct::ZERO_OFF] = lt.zero_off;
    writer_ct[wct::SEM_FREE] = sem_free;
    writer_ct[wct::SPLIT_READS] = 1u;
    writer_ct[wct::CB_HALF_GO] = cb::HALF_GO;
    writer_ct[wct::CB_HALF_DONE] = cb::HALF_DONE;
    writer_ct[wct::VALUE_KIND] = p.value_kind;
    TensorAccessorArgs(*values.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*indices.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*x.buffer()).append_to(writer_ct);

    namespace cct = args::compute_ct;
    std::vector<uint32_t> compute_ct(cct::COUNT, 0u);
    compute_ct[cct::LINE_N] = g.n;
    compute_ct[cct::TENSOR_LINE_TILES] = g.tensor_line_tiles;
    compute_ct[cct::LINE_TILES_PADDED] = g.line_tiles_padded;
    compute_ct[cct::LOG2_LINE] = g.log2_line;
    compute_ct[cct::BLOCK_TILE_ROWS] = 1u;
    compute_ct[cct::DESCENDING] = descending;
    compute_ct[cct::CB_X_TILES] = cb::X_TILES;
    compute_ct[cct::CB_POS_BASE] = cb::X_TILES;
    compute_ct[cct::CB_WORK_KEYS_A] = cb::WORK_KEYS_A;
    compute_ct[cct::CB_WORK_KEYS_B] = cb::WORK_KEYS_B;
    compute_ct[cct::CB_WORK_POS_A] = cb::WORK_POS_A;
    compute_ct[cct::CB_WORK_POS_B] = cb::WORK_POS_B;
    compute_ct[cct::CB_VALUES_OUT] = cb::RUN_KEYS;
    compute_ct[cct::CB_INDICES_OUT] = cb::RUN_POS;
    compute_ct[cct::SLAB_TILES] = plan::SLAB_TILES;
    compute_ct[cct::OUT_N] = g.out_n;
    compute_ct[cct::IS_TOPK] = 1u;
    compute_ct[cct::IS_LONG] = 1u;
    compute_ct[cct::LONG_T_A] = plan::SLAB_TILES;
    compute_ct[cct::LONG_T_S] = plan::SLAB_TILES;
    compute_ct[cct::WORK_CAP] = plan::SLAB_TILES;
    compute_ct[cct::LAND_CAP] = plan::SLAB_TILES;
    compute_ct[cct::CB_RUN_KEYS] = cb::RUN_KEYS;
    compute_ct[cct::CB_RUN_POS] = cb::RUN_POS;
    compute_ct[cct::CB_LAND_KEYS] = cb::RUN_KEYS;
    compute_ct[cct::CB_LAND_POS] = cb::RUN_POS;
    compute_ct[cct::CB_SAMP_KEYS] = cb::RUN_KEYS;
    compute_ct[cct::CB_SAMP_POS] = cb::RUN_POS;
    compute_ct[cct::CB_SAMP_SORTED_KEYS] = cb::RUN_KEYS;
    compute_ct[cct::CB_SAMP_SORTED_POS] = cb::RUN_POS;
    compute_ct[cct::CB_CTRL] = cb::RUN_KEYS;
    compute_ct[cct::CB_SENTINEL] = cb::RUN_KEYS;
    compute_ct[cct::TOPK_SELECT] = 0u;
    compute_ct[cct::SEL_CHUNK_TILES] = 1u;
    compute_ct[cct::LONG_TOPK] = 1u;
    compute_ct = aten_sort_dim_kind_compute(std::move(compute_ct), g);
    compute_ct[cct::SPLIT] = 0u;
    compute_ct[cct::SPLIT_TOPK_TILES] = 0u;
    compute_ct[cct::VALUE_KIND] = p.value_kind;
    compute_ct[cct::IO16] = 0u;

    KernelDescriptor::Defines defines;
    if (lt.walk) {
        defines.emplace_back(define::TK_WALK, "1");
    }
    if (dedc) {
        defines.emplace_back(define::TK_COLLECTOR_CORE, "1");
        defines.emplace_back(define::TK_CO_OFF, std::to_string(lt.co_off));
    }
    KernelDescriptor reader{
        .kernel_source = aten_sort_kernel("aten_sort_long_topk_reader.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(reader_ct),
        .defines = defines,
        .config = ReaderConfigDescriptor{}};
    reader.emplace_common_runtime_args({x.buffer(), num_groups});
    KernelDescriptor writer{
        .kernel_source = aten_sort_kernel("aten_sort_long_topk_writer.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(writer_ct),
        .defines = defines,
        .config = WriterConfigDescriptor{}};
    writer.emplace_common_runtime_args({values.buffer(), indices.buffer(), x.buffer(), num_groups});
    // Per group (group g's cores are noc_xy's [g * cpg, (g + 1) * cpg), rank 0 its collector): the collector's NoC
    // word (topk_reader_common::COORDS) and the row of its workers' (topk_writer_common::PEERS; a dedicated collector
    // is not a worker).
    const uint32_t first_worker = dedc ? 1u : 0u;
    reader.common_runtime_args.reserve(reader.common_runtime_args.size() + num_groups);
    writer.common_runtime_args.reserve(writer.common_runtime_args.size() + (size_t{num_groups} * group));
    for (uint32_t grp = 0; grp < num_groups; ++grp) {
        const auto row = lc.noc_xy.begin() + (grp * cpg);
        reader.common_runtime_args.push_back(*row);
        writer.common_runtime_args.insert(writer.common_runtime_args.end(), row + first_worker, row + cpg);
    }
    KernelDescriptor compute{
        .kernel_source = aten_sort_kernel("aten_sort_compute.cpp"),
        .core_ranges = all,
        .compile_time_args = std::move(compute_ct),
        .defines = defines,
        .config = ComputeConfigDescriptor{.fp32_dest_acc_en = true, .dst_full_sync_en = false}};
    TT_FATAL(
        reader.common_runtime_args.size() == args::topk_reader_common::COORDS + num_groups &&
            writer.common_runtime_args.size() == args::topk_writer_common::PEERS + (num_groups * group),
        "aten_sort: common args out of sync with aten_sort_args.hpp");

    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = lc.logical[i];
        const uint32_t grp = i / cpg;
        const uint32_t rank = i % cpg;
        const uint32_t rounds = (lt.lines - grp + num_groups - 1) / num_groups;
        uint32_t t0 = 0;
        uint32_t t1 = 0;
        uint32_t slabs = 0;
        if (dedc) {
            if (rank != 0) {
                t0 = lt.starts[rank - 1];
                t1 = lt.starts[rank];
                slabs = lt.slabs[rank - 1];
            }
        } else {
            t0 = lt.starts[rank];
            t1 = lt.starts[rank + 1];
            slabs = lt.slabs[rank];
        }
        std::vector<uint32_t> r(args::topk_reader_rt::COUNT, 0u);
        r[args::topk_reader_rt::RANK] = rank;
        r[args::topk_reader_rt::ROUNDS] = rounds;
        r[args::topk_reader_rt::FIRST_LINE] = grp;
        r[args::topk_reader_rt::T0] = t0;
        r[args::topk_reader_rt::T1] = t1;
        reader.runtime_args.emplace_back(core, std::move(r));
        std::vector<uint32_t> w(args::topk_writer_rt::COUNT, 0u);
        w[args::topk_writer_rt::RANK] = rank;
        w[args::topk_writer_rt::ROUNDS] = rounds;
        w[args::topk_writer_rt::FIRST_LINE] = grp;
        w[args::topk_writer_rt::ZERO_BEGIN] = aten_sort_zero_split(i, lt.zero_units, num_cores);
        w[args::topk_writer_rt::ZERO_END] = aten_sort_zero_split(i + 1, lt.zero_units, num_cores);
        w[args::topk_writer_rt::T0] = t0;
        w[args::topk_writer_rt::T1] = t1;
        writer.runtime_args.emplace_back(core, std::move(w));
        std::vector<uint32_t> c(args::compute_topk_rt::COUNT, 0u);
        c[args::compute_topk_rt::ROUNDS] = rounds;
        c[args::compute_topk_rt::COLLECTOR] = rank == 0 ? 1u : 0u;
        c[args::compute_topk_rt::TILE_POS2] = 2 * tt::constants::TILE_WIDTH * t0;
        c[args::compute_topk_rt::POS2_END] = 2 * std::min(tt::constants::TILE_WIDTH * t1, g.n);
        c[args::compute_topk_rt::SLABS] = slabs;
        compute.runtime_args.emplace_back(core, std::move(c));
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void aten_sort_write_if_changed(RuntimeArgsData& data, uint32_t slot, uint32_t value) {
    if (data[slot] != value) {
        data[slot] = value;
    }
}

}  // namespace

ProgramDescriptor AtenSortProgramFactory::create_descriptor(
    const AtenSortParams& attrs, const AtenSortInputs& tensors, AtenSortOutputs& outputs) {
    TT_FATAL(
        args::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_sort: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::cb::MAX_ID,
        hal::get_num_dataflow_buffers());
    const Tensor& x = tensors.input;
    Tensor& values = outputs.at(0);
    Tensor& indices = outputs.at(1);
    const uint32_t tile_bytes = tt::tile_size(kWordFormat);
    const uint32_t x_page_bytes = tt::tile_size(datatype_to_dataformat_converter(x.dtype()));
    TT_FATAL(
        static_cast<uint32_t>(x.buffer()->page_size()) == x_page_bytes &&
            static_cast<uint32_t>(values.buffer()->page_size()) == x_page_bytes,
        "aten_sort: x / values page size must be one tile of x's dtype");
    TT_FATAL(
        static_cast<uint32_t>(indices.buffer()->page_size()) == tile_bytes,
        "aten_sort: indices page size must be one int32 tile");

    const plan::Plan& p = plan::solve_plan(aten_sort_plan_inputs(attrs, x));
    switch (p.geom.regime) {
        case plan::Regime::DenseRow: return aten_sort_dense_row_descriptor(attrs, p, x, values, indices);
        case plan::Regime::LongLineSort: return aten_sort_long_sort_descriptor(attrs, p, x, values, indices);
        case plan::Regime::LongLineTopk: return aten_sort_long_topk_descriptor(attrs, p, x, values, indices);
        default: return aten_sort_short_descriptor(attrs, p, x, values, indices);
    }
}

void AtenSortProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenSortParams& attrs,
    const AtenSortInputs& tensors,
    AtenSortOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key (shapes, dim, k, order, dtype, memory config) pins every per-core slot and the common scalars
    // (line strides, T1, POS2_END); a hit writes only the tensor address slots, and only those that moved.
    const uint32_t x_addr = tensors.input.buffer()->address();
    const uint32_t v_addr = outputs.at(0).buffer()->address();
    const uint32_t i_addr = outputs.at(1).buffer()->address();
    const plan::Plan& p = plan::solve_plan(aten_sort_plan_inputs(attrs, tensors.input));
    auto& reader = GetCommonRuntimeArgs(program, args::kernel::READER);
    auto& writer = GetCommonRuntimeArgs(program, args::kernel::WRITER);
    switch (p.geom.regime) {
        case plan::Regime::LongLineSort:
            aten_sort_write_if_changed(reader, args::long_reader_common::X_ADDR, x_addr);
            aten_sort_write_if_changed(reader, args::long_reader_common::VALUES_ADDR, v_addr);
            aten_sort_write_if_changed(reader, args::long_reader_common::INDICES_ADDR, i_addr);
            aten_sort_write_if_changed(writer, args::long_writer_common::VALUES_ADDR, v_addr);
            aten_sort_write_if_changed(writer, args::long_writer_common::INDICES_ADDR, i_addr);
            aten_sort_write_if_changed(writer, args::long_writer_common::X_ADDR, x_addr);
            break;
        case plan::Regime::DenseRow:
            aten_sort_write_if_changed(reader, args::dense_reader_common::X_ADDR, x_addr);
            aten_sort_write_if_changed(reader, args::dense_reader_common::INDICES_ADDR, i_addr);
            aten_sort_write_if_changed(writer, args::dense_writer_common::VALUES_ADDR, v_addr);
            aten_sort_write_if_changed(writer, args::dense_writer_common::INDICES_ADDR, i_addr);
            aten_sort_write_if_changed(writer, args::dense_writer_common::X_ADDR, x_addr);
            break;
        case plan::Regime::LongLineTopk:
            aten_sort_write_if_changed(reader, args::topk_reader_common::X_ADDR, x_addr);
            aten_sort_write_if_changed(writer, args::topk_writer_common::VALUES_ADDR, v_addr);
            aten_sort_write_if_changed(writer, args::topk_writer_common::INDICES_ADDR, i_addr);
            aten_sort_write_if_changed(writer, args::topk_writer_common::X_ADDR, x_addr);
            break;
        default:
            aten_sort_write_if_changed(reader, args::reader_common::X_ADDR, x_addr);
            aten_sort_write_if_changed(writer, args::writer_common::VALUES_ADDR, v_addr);
            aten_sort_write_if_changed(writer, args::writer_common::INDICES_ADDR, i_addr);
            aten_sort_write_if_changed(writer, args::writer_common::X_ADDR, x_addr);
            break;
    }
}

}  // namespace ttnn::operations::aten_sort
