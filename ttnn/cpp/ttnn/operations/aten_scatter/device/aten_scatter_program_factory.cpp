// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_scatter_program_factory.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

#include "aten_scatter_planner.hpp"
#include "kernels/aten_scatter_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_scatter {

using namespace tt::tt_metal;
namespace sa = ::aten_scatter;
namespace mh = ttnn::kernel_lib::host;

namespace {

constexpr const char* kAtenScatterKernelDir = "ttnn/cpp/ttnn/operations/aten_scatter/device/kernels/";

std::string pf_kernel_path(const char* name) { return std::string(kAtenScatterKernelDir) + name; }

uint32_t pf_rank(const Tensor& t) { return static_cast<uint32_t>(t.logical_shape().rank()); }

std::vector<uint32_t> pf_shape(const Tensor& t) {
    const auto& s = t.logical_shape();
    std::vector<uint32_t> out(s.rank());
    for (size_t i = 0; i < s.rank(); ++i) {
        out[i] = s[static_cast<int32_t>(i)];
    }
    return out;
}

planner::DtypeGeometry pf_geometry(const Tensor& x, const Tensor& index) {
    constexpr uint32_t faces_per_tile =
        tt::constants::TILE_HW / (tt::constants::FACE_HEIGHT * tt::constants::FACE_WIDTH);
    planner::DtypeGeometry g{};
    g.tile_bytes = static_cast<uint32_t>(x.buffer()->page_size());
    g.face_bytes = g.tile_bytes / faces_per_tile;
    g.face_row_bytes = g.face_bytes / tt::constants::FACE_HEIGHT;
    g.index_tile_bytes = static_cast<uint32_t>(index.buffer()->page_size());
    g.index_face_bytes = g.index_tile_bytes / faces_per_tile;
    g.index_face_row_bytes = g.index_face_bytes / tt::constants::FACE_HEIGHT;
    g.index_slot_bytes = 2 * g.index_face_row_bytes;
    return g;
}

uint32_t pf_elem_kind(DataType dtype) {
    if (dtype == DataType::FLOAT32) {
        return sa::elem_kind::F32;
    }
    if (dtype == DataType::INT32) {
        return sa::elem_kind::I32;
    }
    return sa::elem_kind::BF16;
}

CoreRangeSet pf_rect(uint32_t w, uint32_t h) {
    return CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(w - 1, h - 1)));
}

CBDescriptor pf_cb(uint32_t id, uint32_t total, uint32_t page, tt::DataFormat fmt, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = total,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id), .data_format = fmt, .page_size = page}},
    };
}

CBDescriptor pf_tile_cb(uint32_t id, uint32_t total, uint32_t page, const Tensor& x, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = total,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id),
            .data_format = cb_dataformat_for(x.dtype()),
            .page_size = page,
            .tile = TileDescriptor(x.tensor_spec().tile())}},
    };
}

// The program semaphores the kernels address by fixed id 0 .. count - 1, all on the rectangle.
void pf_add_semaphores(ProgramDescriptor& desc, const CoreRangeSet& cores, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        const auto id = desc.find_available_semaphore_id(CoreCoord(0, 0), tt::CoreType::WORKER);
        TT_FATAL(id.has_value() && *id == i, "aten_scatter: semaphore id {} is not free", i);
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = *id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    }
}

Buffer* pf_src_buffer(const AtenScatterInputs& t) { return t.src.has_value() ? t.src->buffer() : nullptr; }

// The rows writer's common args (index_copy_rows::common_arg order).
void pf_push_rows_common(
    KernelDescriptor::RTArgList& l,
    const planner::SrcTilePlan& p,
    const AtenScatterParams& a,
    const AtenScatterInputs& t,
    Buffer* x) {
    l.push_back(t.index.buffer());
    l.push_back(pf_src_buffer(t));
    l.push_back(x);
    l.append(
        {p.n,
         p.H,
         p.Ht_x,
         p.Ht_s,
         p.Wt,
         p.block_src_tiles,
         p.index_pages,
         a.value_bits,
         p.Wv,
         planner::ROWS_SPLIT_MIN_WRITES});
}

void pf_set_core_args(KernelDescriptor& k, const planner::GridSplit& split) {
    k.runtime_args.reserve(split.num_cores());
    for (uint32_t i = 0; i < split.num_cores(); ++i) {
        const auto u = planner::core_units(split, i);
        k.emplace_runtime_args(CoreCoord(i % split.w, i / split.w), {u.begin, u.count});
    }
}

void pf_check_cb_ids() {
    TT_FATAL(
        sa::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_scatter: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        sa::cb::MAX_ID,
        hal::get_num_dataflow_buffers());
}

ProgramDescriptor pf_src_tile_descriptor(
    const planner::SrcTilePlan& p,
    bool rows,
    const planner::DtypeGeometry& g,
    const AtenScatterParams& a,
    const AtenScatterInputs& t,
    Tensor& x) {
    const CoreRangeSet cores = pf_rect(p.split.w, p.split.h);
    ProgramDescriptor desc;
    desc.cbs.push_back(pf_tile_cb(sa::cb::SRC_BLOCK, p.src_cb_bytes, g.tile_bytes, x, cores));
    desc.cbs.push_back(pf_cb(
        sa::cb::INDEX_ENTRIES, p.index_pages * g.index_slot_bytes, g.index_slot_bytes, tt::DataFormat::Int32, cores));
    if (p.split_writes) {
        for (const uint32_t id : {sa::cb::INDEX_READY, sa::cb::INDEX_FREE}) {
            desc.cbs.push_back(pf_cb(id, sa::SIGNAL_PAGE_BYTES, sa::SIGNAL_PAGE_BYTES, tt::DataFormat::Int32, cores));
        }
    }

    KernelDescriptor writer;
    writer.kernel_source = pf_kernel_path(rows ? "index_copy_rows_writer.cpp" : "index_copy_outer_writer.cpp");
    writer.core_ranges = cores;
    std::vector<uint32_t> wct(sa::src_writer_ct::COUNT);
    wct[sa::src_writer_ct::CB_SRC_BLOCK] = sa::cb::SRC_BLOCK;
    wct[sa::src_writer_ct::CB_INDEX_ENTRIES] = sa::cb::INDEX_ENTRIES;
    wct[sa::src_writer_ct::TILE_BYTES] = g.tile_bytes;
    wct[sa::src_writer_ct::FACE_BYTES] = g.face_bytes;
    wct[sa::src_writer_ct::FACE_ROW_BYTES] = g.face_row_bytes;
    wct[sa::src_writer_ct::INDEX_TILE_BYTES] = g.index_tile_bytes;
    wct[sa::src_writer_ct::INDEX_FACE_BYTES] = g.index_face_bytes;
    wct[sa::src_writer_ct::INDEX_FACE_ROW_BYTES] = g.index_face_row_bytes;
    wct[sa::src_writer_ct::SRC_IS_VALUE] = a.src_is_value ? 1u : 0u;
    wct[sa::src_writer_ct::PARTIAL] = p.partial ? 1u : 0u;
    TensorAccessorArgs(t.index.buffer()).append_to(wct);
    TensorAccessorArgs(x.buffer()).append_to(wct);
    if (rows) {
        std::array<uint32_t, sa::rows_writer_tail::COUNT> tail{};
        tail[sa::rows_writer_tail::SHARE] = p.split_writes ? 1u : 0u;  // index_copy_rows::Share::first
        tail[sa::rows_writer_tail::CB_INDEX_READY] = sa::cb::INDEX_READY;
        tail[sa::rows_writer_tail::CB_INDEX_FREE] = sa::cb::INDEX_FREE;
        wct.insert(wct.end(), tail.begin(), tail.end());
    }
    writer.compile_time_args = std::move(wct);
    KernelDescriptor::RTArgList wcommon;
    if (rows) {
        pf_push_rows_common(wcommon, p, a, t, x.buffer());
    } else {
        wcommon.push_back(t.index.buffer());
        wcommon.push_back(x.buffer());
        wcommon.append({p.n, p.D, p.slice_tiles, p.block_src_tiles, a.value_bits, p.Ht, p.Wt, p.Hv, p.Wv});
    }
    writer.emplace_common_runtime_args(wcommon);
    TT_FATAL(
        writer.common_runtime_args.size() == (rows ? sa::ROWS_WRITER_COMMON_COUNT : sa::OUTER_WRITER_COMMON_COUNT),
        "aten_scatter: writer common args out of sync with aten_scatter_args.hpp");
    writer.config = WriterConfigDescriptor{};
    pf_set_core_args(writer, p.split);

    if (a.src_is_value) {
        desc.kernels.push_back(std::move(writer));
        return desc;
    }

    KernelDescriptor reader;
    reader.kernel_source = pf_kernel_path("index_copy_rows_reader.cpp");
    reader.core_ranges = cores;
    std::vector<uint32_t> rct(sa::src_reader_ct::COUNT);
    rct[sa::src_reader_ct::CB_SRC_BLOCK] = sa::cb::SRC_BLOCK;
    rct[sa::src_reader_ct::TILE_BYTES] = g.tile_bytes;
    rct[sa::src_reader_ct::FACE_BYTES] = g.face_bytes;
    rct[sa::src_reader_ct::FACE_ROW_BYTES] = g.face_row_bytes;
    rct[sa::src_reader_ct::WHOLE_TILES] = p.whole_tiles ? 1u : 0u;
    rct[sa::src_reader_ct::PARTIAL] = p.partial ? 1u : 0u;
    TensorAccessorArgs(pf_src_buffer(t)).append_to(rct);
    std::array<uint32_t, sa::reader_tail::COUNT> rtail{};
    rtail[sa::reader_tail::SPLIT_WRITES] = p.split_writes ? 1u : 0u;
    rtail[sa::reader_tail::CB_INDEX_ENTRIES] = sa::cb::INDEX_ENTRIES;
    rtail[sa::reader_tail::CB_INDEX_READY] = sa::cb::INDEX_READY;
    rtail[sa::reader_tail::CB_INDEX_FREE] = sa::cb::INDEX_FREE;
    rtail[sa::reader_tail::INDEX_FACE_BYTES] = g.index_face_bytes;
    rtail[sa::reader_tail::INDEX_FACE_ROW_BYTES] = g.index_face_row_bytes;
    rct.insert(rct.end(), rtail.begin(), rtail.end());
    TensorAccessorArgs(x.buffer()).append_to(rct);
    reader.compile_time_args = std::move(rct);
    KernelDescriptor::RTArgList rcommon;
    rcommon.push_back(pf_src_buffer(t));
    rcommon.append({p.src_rows, p.src_tile_rows, p.src_tile_cols, p.block_src_tiles, p.src_cols_valid});
    if (p.split_writes) {
        pf_push_rows_common(rcommon, p, a, t, x.buffer());
    }
    reader.emplace_common_runtime_args(rcommon);
    TT_FATAL(
        reader.common_runtime_args.size() ==
            index_copy_rows::reader_arg::count + (p.split_writes ? sa::ROWS_WRITER_COMMON_COUNT : 0u),
        "aten_scatter: reader common args out of sync with aten_scatter_args.hpp");
    reader.config = ReaderConfigDescriptor{};
    pf_set_core_args(reader, p.split);

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

ProgramDescriptor pf_cols_descriptor(
    const planner::ColsPlan& p,
    const planner::DtypeGeometry& g,
    const AtenScatterParams& a,
    const AtenScatterInputs& t,
    Tensor& x) {
    const CoreRangeSet cores = pf_rect(p.split.w, p.split.h);
    ProgramDescriptor desc;
    desc.cbs.push_back(pf_tile_cb(sa::cb::SRC_BLOCK, p.src_cb_bytes, p.slot_bytes, x, cores));
    desc.cbs.push_back(pf_cb(
        sa::cb::INDEX_ENTRIES,
        p.block_src_cols * g.index_slot_bytes,
        g.index_slot_bytes,
        tt::DataFormat::Int32,
        cores));
    desc.cbs.push_back(pf_tile_cb(sa::cb::X_PIECES, p.x_slots * p.slot_bytes, p.slot_bytes, x, cores));
    desc.cbs.push_back(pf_cb(sa::cb::COLS_PLAN, p.plan_bytes, p.plan_bytes, tt::DataFormat::Int32, cores));
    for (const uint32_t id : {sa::cb::X_READY, sa::cb::PLACED}) {
        desc.cbs.push_back(pf_cb(id, sa::SIGNAL_PAGE_BYTES, sa::SIGNAL_PAGE_BYTES, tt::DataFormat::Int32, cores));
    }

    KernelDescriptor::RTArgList common;
    common.push_back(t.index.buffer());
    common.push_back(pf_src_buffer(t));
    common.push_back(x.buffer());
    common.append(
        {p.W,
         p.H,
         p.Ht,
         p.Wt_x,
         p.Nt,
         p.unit_rows,
         p.units_per_matrix,
         p.row_units,
         p.group_cols,
         p.block_src_cols,
         p.x_slots,
         a.value_bits,
         p.n});

    KernelDescriptor reader;
    reader.kernel_source = pf_kernel_path("index_copy_cols_reader.cpp");
    reader.core_ranges = cores;
    std::vector<uint32_t> rct(sa::cols_reader_ct::COUNT);
    rct[sa::cols_reader_ct::CB_SRC_PIECES] = sa::cb::SRC_BLOCK;
    rct[sa::cols_reader_ct::FACE_BYTES] = g.face_bytes;
    rct[sa::cols_reader_ct::FACE_ROW_BYTES] = g.face_row_bytes;
    rct[sa::cols_reader_ct::TILE_BYTES] = g.tile_bytes;
    rct[sa::cols_reader_ct::CB_X_PIECES] = sa::cb::X_PIECES;
    rct[sa::cols_reader_ct::CB_COLS_PLAN] = sa::cb::COLS_PLAN;
    rct[sa::cols_reader_ct::CB_X_READY] = sa::cb::X_READY;
    rct[sa::cols_reader_ct::CB_PLACED] = sa::cb::PLACED;
    rct[sa::cols_reader_ct::SRC_IS_VALUE] = a.src_is_value ? 1u : 0u;
    TensorAccessorArgs(a.src_is_value ? x.buffer() : pf_src_buffer(t)).append_to(rct);
    reader.compile_time_args = std::move(rct);
    reader.emplace_common_runtime_args(common);
    reader.config = ReaderConfigDescriptor{};
    pf_set_core_args(reader, p.split);

    KernelDescriptor writer;
    writer.kernel_source = pf_kernel_path("index_copy_cols_writer.cpp");
    writer.core_ranges = cores;
    std::vector<uint32_t> wct(sa::cols_writer_ct::COUNT);
    wct[sa::cols_writer_ct::CB_SRC_PIECES] = sa::cb::SRC_BLOCK;
    wct[sa::cols_writer_ct::CB_INDEX_ENTRIES] = sa::cb::INDEX_ENTRIES;
    wct[sa::cols_writer_ct::CB_X_PIECES] = sa::cb::X_PIECES;
    wct[sa::cols_writer_ct::CB_COLS_PLAN] = sa::cb::COLS_PLAN;
    wct[sa::cols_writer_ct::FACE_BYTES] = g.face_bytes;
    wct[sa::cols_writer_ct::FACE_ROW_BYTES] = g.face_row_bytes;
    wct[sa::cols_writer_ct::TILE_BYTES] = g.tile_bytes;
    wct[sa::cols_writer_ct::INDEX_TILE_BYTES] = g.index_tile_bytes;
    wct[sa::cols_writer_ct::INDEX_FACE_BYTES] = g.index_face_bytes;
    wct[sa::cols_writer_ct::INDEX_FACE_ROW_BYTES] = g.index_face_row_bytes;
    wct[sa::cols_writer_ct::CB_X_READY] = sa::cb::X_READY;
    wct[sa::cols_writer_ct::CB_PLACED] = sa::cb::PLACED;
    wct[sa::cols_writer_ct::SRC_IS_VALUE] = a.src_is_value ? 1u : 0u;
    TensorAccessorArgs(t.index.buffer()).append_to(wct);
    TensorAccessorArgs(x.buffer()).append_to(wct);
    writer.compile_time_args = std::move(wct);
    writer.emplace_common_runtime_args(common);
    writer.config = WriterConfigDescriptor{};
    pf_set_core_args(writer, p.split);

    TT_FATAL(
        reader.common_runtime_args.size() == sa::COLS_COMMON_COUNT,
        "aten_scatter: cols common args out of sync with aten_scatter_args.hpp");
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

ProgramDescriptor pf_reduce_descriptor(
    const planner::IndexReducePlan& p,
    const planner::DtypeGeometry& g,
    const AtenScatterParams& a,
    const AtenScatterInputs& t,
    Tensor& x) {
    const CoreRangeSet cores = pf_rect(p.split.w, p.split.h);
    ProgramDescriptor desc;
    constexpr std::array ids = {
        sa::cb::IR_ENTRIES, sa::cb::IR_BUCKETS, sa::cb::IR_UNITS, sa::cb::IR_STAGE, sa::cb::IR_SYNC};
    for (const uint32_t id : ids) {
        const uint32_t bytes = 2 * p.region_bytes[id];
        desc.cbs.push_back(pf_cb(id, bytes, bytes, tt::DataFormat::UInt32, cores));
    }

    KernelDescriptor::RTArgList common;
    common.push_back(t.index.buffer());
    common.push_back(pf_src_buffer(t));
    common.push_back(x.buffer());
    common.append(
        {a.value_bits,
         p.n,
         p.D,
         p.H,
         p.Ht,
         p.Wt,
         p.inner,
         p.src_Ht,
         p.src_Wt,
         p.key_shift,
         p.num_keys,
         p.entry_block,
         p.unit_block,
         p.stage_pieces,
         p.rlog,
         p.Wv});

    auto ct_args = [&](uint32_t role) {
        std::vector<uint32_t> ct(sa::ir_ct::ACCESSORS);
        ct[sa::ir_ct::DIM_KIND] = static_cast<uint32_t>(p.kind);
        ct[sa::ir_ct::SRC_IS_VALUE] = a.src_is_value ? 1u : 0u;
        ct[sa::ir_ct::ELEM] = pf_elem_kind(x.dtype());
        ct[sa::ir_ct::OP] = static_cast<uint32_t>(a.reduce);
        ct[sa::ir_ct::INCLUDE_SELF] = a.include_self ? 1u : 0u;
        ct[sa::ir_ct::ROLE] = role;
        ct[sa::ir_ct::TILE_BYTES] = g.tile_bytes;
        ct[sa::ir_ct::FACE_BYTES] = g.face_bytes;
        ct[sa::ir_ct::FACE_ROW_BYTES] = g.face_row_bytes;
        ct[sa::ir_ct::INDEX_TILE_BYTES] = g.index_tile_bytes;
        ct[sa::ir_ct::INDEX_FACE_BYTES] = g.index_face_bytes;
        ct[sa::ir_ct::INDEX_FACE_ROW_BYTES] = g.index_face_row_bytes;
        ct[sa::ir_ct::CB_ENTRIES] = sa::cb::IR_ENTRIES;
        ct[sa::ir_ct::CB_BUCKETS] = sa::cb::IR_BUCKETS;
        ct[sa::ir_ct::CB_UNITS] = sa::cb::IR_UNITS;
        ct[sa::ir_ct::CB_STAGE] = sa::cb::IR_STAGE;
        ct[sa::ir_ct::PARTIAL_COLS] = p.partial_cols ? 1u : 0u;
        ct[sa::ir_ct::STAGE_BUFS] = p.stage_bufs;
        ct[sa::ir_ct::CB_SYNC] = sa::cb::IR_SYNC;
        ct[sa::ir_ct::SEQ_LEN] = planner::REDUCE_OWNER_SEQ_LEN;
        // the helpers' sequence is unused: role 0's
        ct[sa::ir_ct::SEQ] = planner::REDUCE_OWNER_SEQ_WORD[role < sa::IR_ROLE_HELPERS ? role : 0];
        TensorAccessorArgs(t.index.buffer()).append_to(ct);
        TensorAccessorArgs(a.src_is_value ? x.buffer() : pf_src_buffer(t)).append_to(ct);
        TensorAccessorArgs(x.buffer()).append_to(ct);
        return ct;
    };

    KernelDescriptor role0;
    role0.kernel_source = pf_kernel_path("index_reduce.cpp");
    role0.core_ranges = cores;
    role0.compile_time_args = ct_args(0);
    if (p.index_mcast) {
        role0.defines = {{"INDEX_MCAST", "1"}};
    }
    role0.emplace_common_runtime_args(common);
    role0.config = ReaderConfigDescriptor{};
    pf_set_core_args(role0, p.split);

    KernelDescriptor role1;
    role1.kernel_source = pf_kernel_path("index_reduce.cpp");
    role1.core_ranges = cores;
    role1.compile_time_args = ct_args(1);
    role1.emplace_common_runtime_args(common);
    role1.config = WriterConfigDescriptor{};
    pf_set_core_args(role1, p.split);

    KernelDescriptor helper;
    helper.kernel_source = pf_kernel_path("index_reduce_helper.cpp");
    helper.core_ranges = cores;
    helper.compile_time_args = ct_args(sa::IR_ROLE_HELPERS);
    helper.emplace_common_runtime_args(common);
    helper.config = ComputeConfigDescriptor{};
    pf_set_core_args(helper, p.split);

    TT_FATAL(
        role0.common_runtime_args.size() == sa::IR_COMMON_COUNT,
        "aten_scatter: reduce common args out of sync with aten_scatter_args.hpp");

    pf_add_semaphores(desc, cores, sa::IR_SEMS);
    if (p.index_mcast) {
        // no handshake: a one-shot write into this launch's own entry array
        const mh::Mcast channel(
            *x.device(),
            mh::McastConfig{.noc = NOC::NOC_0, .handshake = false},
            cores,
            p.split.num_cores(),
            mh::McastFixedSenderConfig{.sender_index = 0});
        const std::array kernels{std::ref(role0)};
        channel.attach(desc, "imc", kernels, sa::IR_SEMS);
    }
    desc.kernels.push_back(std::move(role0));
    desc.kernels.push_back(std::move(role1));
    desc.kernels.push_back(std::move(helper));
    return desc;
}

ProgramDescriptor pf_scatter_descriptor(
    const planner::ScatterPlan& p,
    const planner::DtypeGeometry& g,
    const AtenScatterParams& a,
    const AtenScatterInputs& t,
    Tensor& x) {
    const CoreRangeSet cores = pf_rect(p.w, p.h);
    ProgramDescriptor desc;
    for (uint32_t id = 0; id < p.cb_bytes.size(); ++id) {
        if (id == sa::cb::SC_SYNC_TO_WRITER || id == sa::cb::SC_SYNC_TO_READER) {
            desc.cbs.push_back(pf_cb(
                id, sa::SC_SIGNAL_PAGES * sa::SIGNAL_PAGE_BYTES, sa::SIGNAL_PAGE_BYTES, tt::DataFormat::UInt32, cores));
        } else {
            desc.cbs.push_back(pf_cb(id, p.cb_bytes[id], p.cb_bytes[id], tt::DataFormat::UInt32, cores));
        }
    }

    // Every slot by its scatter_route_layout.hpp name: the three buffers lead (bound by position), then the scalars
    // and the lead table, then the rectangle's NoC coordinates from core_xy on.
    namespace ca = ::scatter_route::common_arg;
    static_assert(
        ca::index_addr == 0 && ca::src_addr == 1 && ca::x_addr == 2 && ca::value_bits == 3,
        "aten_scatter: the scatter common args lead with the three buffer addresses");
    std::vector<uint32_t> scalars(ca::core_xy);
    scalars[ca::value_bits] = a.value_bits;
    scalars[ca::H_i] = p.H_i;
    scalars[ca::Ht_i] = p.Ht_i;
    scalars[ca::Wt_i] = p.Wt_i;
    scalars[ca::Ht_s] = p.Ht_s;
    scalars[ca::Wt_s] = p.Wt_s;
    scalars[ca::H_x] = p.H_x;
    scalars[ca::Ht_x] = p.Ht_x;
    scalars[ca::Wt_x] = p.Wt_x;
    scalars[ca::D] = p.D;
    scalars[ca::dstride_tiles] = p.dstride_tiles;
    scalars[ca::x_units] = p.x_units;
    scalars[ca::owner_tiles] = p.owner_tiles;
    scalars[ca::owner_magic] = p.owner_magic;
    scalars[ca::num_owners] = p.num_owners;
    scalars[ca::rounds] = p.rounds;
    scalars[ca::num_cores] = p.num_cores;
    scalars[ca::num_senders] = p.num_senders;
    scalars[ca::block_tiles] = p.block_tiles;
    scalars[ca::idx_slot_bytes] = p.idx_slot_bytes;
    scalars[ca::src_slot_bytes] = p.src_slot_bytes;
    scalars[ca::recv_records] = p.recv_records;
    scalars[ca::rect_w] = p.w;
    scalars[ca::n_lead] = p.n_lead;
    scalars[ca::Wv_i] = p.Wv_i;
    std::copy(p.lead.begin(), p.lead.end(), scalars.begin() + ca::lead);
    scalars[ca::read_group_tiles] = std::max(1u, planner::SCATTER_READ_GROUP_TILES);
    scalars[ca::read_groups_ahead] = p.read_groups_ahead;
    scalars[ca::slice_unit_rows] = p.slice_unit_rows;
    scalars[ca::region_records] = p.region_records;
    scalars[ca::recv_regions] = p.recv_regions;
    scalars[ca::spill_records] = p.spill_records;

    IDevice* device = x.device();
    KernelDescriptor::RTArgList common;
    common.reserve(ca::core_xy + p.w + p.h);
    common.push_back(t.index.buffer());
    common.push_back(pf_src_buffer(t));
    common.push_back(x.buffer());
    for (uint32_t slot = ca::value_bits; slot < ca::core_xy; ++slot) {
        common.push_back(scalars[slot]);
    }
    for (uint32_t cx = 0; cx < p.w; ++cx) {
        common.push_back(static_cast<uint32_t>(device->worker_core_from_logical_core(CoreCoord(cx, 0)).x));
    }
    for (uint32_t cy = 0; cy < p.h; ++cy) {
        common.push_back(static_cast<uint32_t>(device->worker_core_from_logical_core(CoreCoord(0, cy)).y));
    }

    namespace sct = ::scatter_route::ct;
    auto ct_args = [&](uint32_t half) {
        std::vector<uint32_t> ct(sct::accessors);
        ct[sct::dim_kind] = static_cast<uint32_t>(p.kind);
        ct[sct::src_is_value] = a.src_is_value ? 1u : 0u;
        ct[sct::tile_bytes] = g.tile_bytes;
        ct[sct::face_bytes] = g.face_bytes;
        ct[sct::face_row_bytes] = g.face_row_bytes;
        ct[sct::index_tile_bytes] = g.index_tile_bytes;
        ct[sct::index_face_bytes] = g.index_face_bytes;
        ct[sct::index_face_row_bytes] = g.index_face_row_bytes;
        ct[sct::half] = half;
        ct[sct::dense] = p.dense ? 1u : 0u;
        ct[sct::cb_index_block] = sa::cb::SC_INDEX_BLOCK;
        ct[sct::cb_src_block] = sa::cb::SC_SRC_BLOCK;
        ct[sct::compact] = p.compact ? 1u : 0u;
        ct[sct::cb_buckets] = sa::cb::SC_BUCKETS;
        ct[sct::cb_table] = sa::cb::SC_TABLE;
        ct[sct::cb_counts] = sa::cb::SC_COUNTS;
        ct[sct::cb_sync_to_writer] = sa::cb::SC_SYNC_TO_WRITER;
        ct[sct::cb_sync_to_reader] = sa::cb::SC_SYNC_TO_READER;
        ct[sct::cb_owner_image] = sa::cb::SC_IMAGE;
        ct[sct::cb_owner_hdr] = sa::cb::SC_HDR;
        ct[sct::cb_owner_recv] = sa::cb::SC_RECV;
        ct[sct::cb_owner_bitmap] = sa::cb::SC_BITMAP;
        ct[sct::reduce_op] = static_cast<uint32_t>(a.reduce);
        ct[sct::include_self] = a.include_self ? 1u : 0u;
        ct[sct::elem] = pf_elem_kind(x.dtype());
        ct[sct::cb_owner_reduce] = sa::cb::SC_REDUCE;
        ct[sct::owner_unit_log2] = p.unit_log2;
        ct[sct::partial_cols] = p.partial_cols ? 1u : 0u;
        ct[sct::routers] = p.routers;
        ct[sct::appliers] = p.appliers;
        ct[sct::apply_dm_parts] = std::max(1u, planner::SCATTER_APPLY_DM_PARTS);
        ct[sct::fixed] = p.fixed ? 1u : 0u;
        TensorAccessorArgs(t.index.buffer()).append_to(ct);
        TensorAccessorArgs(a.src_is_value ? x.buffer() : pf_src_buffer(t)).append_to(ct);
        TensorAccessorArgs(x.buffer()).append_to(ct);
        return ct;
    };
    const planner::GridSplit senders{
        .w = p.w,
        .h = p.h,
        .total_units = p.index_tiles,
        .max_units_per_core = tt::div_up(p.index_tiles, p.num_cores)};
    auto set_core_args = [&](KernelDescriptor& k) {
        namespace cra = ::scatter_route::core_arg;
        k.runtime_args.reserve(p.num_cores);
        for (uint32_t i = 0; i < p.num_cores; ++i) {
            const auto u = planner::core_units(senders, i);
            std::vector<uint32_t> args(cra::count);
            args[cra::core_index] = i;
            args[cra::s_begin] = u.begin;
            args[cra::s_count] = u.count;
            k.runtime_args.emplace_back(CoreCoord(i % p.w, i / p.w), std::move(args));
        }
    };
    const bool has_router = p.triscs > 0;

    KernelDescriptor reader;
    reader.kernel_source = pf_kernel_path("scatter_route_reader.cpp");
    reader.core_ranges = cores;
    reader.compile_time_args = ct_args(0);
    KernelDescriptor::RTArgList reader_common = common;
    std::vector<uint32_t> tail(sa::sc_reader_tail::COUNT);
    tail[sa::sc_reader_tail::HAS_ROUTER] = has_router ? 1u : 0u;
    reader_common.append(tail);
    reader.emplace_common_runtime_args(reader_common);
    reader.config = ReaderConfigDescriptor{};
    set_core_args(reader);

    KernelDescriptor writer;
    writer.kernel_source = pf_kernel_path("scatter_route_writer.cpp");
    writer.core_ranges = cores;
    writer.compile_time_args = ct_args(1);
    writer.emplace_common_runtime_args(common);
    writer.config = WriterConfigDescriptor{};
    set_core_args(writer);

    TT_FATAL(
        writer.common_runtime_args.size() == ca::core_xy + p.w + p.h,
        "aten_scatter: scatter common args out of sync with scatter_route_layout.hpp");

    pf_add_semaphores(desc, cores, ::scatter_route::ROUTER_SEMS);
    // the one global barrier: core 0 gathers every core's ready and multicasts the go flag (writer, NoC1)
    const mh::Mcast barrier(
        *x.device(),
        mh::McastConfig{.noc = NOC::NOC_1},
        cores,
        p.num_cores,
        mh::McastFixedSenderConfig{.sender_index = 0});
    const std::array kernels{std::ref(writer)};
    barrier.attach(desc, "mcast", kernels, ::scatter_route::ROUTER_SEMS);

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    if (has_router) {
        KernelDescriptor router;
        router.kernel_source = pf_kernel_path("scatter_route_router.cpp");
        router.core_ranges = cores;
        router.compile_time_args = ct_args(::scatter_route::DM_ROUTERS);
        router.emplace_common_runtime_args(common);
        router.config = ComputeConfigDescriptor{};
        set_core_args(router);
        desc.kernels.push_back(std::move(router));
    }
    return desc;
}

// The slots a cache hit writes: up to three kernels' four common-arg slots (index, src and x addresses, value_bits).
constexpr size_t kMaxHitWrites = 12;

// A hit's writes, applied only when they change something. The program's own common args record what the last
// completed hit (or the miss) wrote, and the compare covers every slot the hit writes: a hit that repeats the last
// one writes nothing, any other writes every slot.
class HitPatch {
public:
    void add(RuntimeArgsData& args, uint32_t slot, uint32_t value) {
        TT_FATAL(count_ < writes_.size(), "aten_scatter: more than {} hit writes", kMaxHitWrites);
        writes_[count_++] = Write{.args = &args, .slot = slot, .value = value};
    }

    void apply() const {
        const auto writes = std::span(writes_).first(count_);
        if (std::ranges::all_of(writes, [](const Write& w) { return (*w.args)[w.slot] == w.value; })) {
            return;
        }
        for (const Write& w : writes) {
            (*w.args)[w.slot] = w.value;
        }
    }

private:
    struct Write {
        RuntimeArgsData* args = nullptr;
        uint32_t slot = 0;
        uint32_t value = 0;
    };
    std::array<Write, kMaxHitWrites> writes_{};
    size_t count_ = 0;
};

}  // namespace

ProgramDescriptor AtenScatterProgramFactory::create_descriptor(
    const AtenScatterParams& attrs, const AtenScatterInputs& tensors, Tensor& output) {
    pf_check_cb_ids();
    const Tensor& x = tensors.x;
    const uint32_t rank = pf_rank(x);
    const planner::PlanInputs inputs{
        .variant = planner::variant_of(attrs, rank),
        .reduce = attrs.reduce,
        .src_is_value = attrs.src_is_value,
        .dim = attrs.dim,
        .x_shape = pf_shape(x),
        .index_shape = pf_shape(tensors.index),
        .src_shape = tensors.src.has_value() ? pf_shape(*tensors.src) : std::vector<uint32_t>{},
        .geo = pf_geometry(x, tensors.index),
        .grid = x.device()->compute_with_storage_grid_size(),
    };
    const planner::Plan plan = planner::plan_aten_scatter(inputs);
    const planner::DtypeGeometry& g = inputs.geo;
    // `output` is x itself (the op writes x in place): every x slot takes its buffer.
    switch (inputs.variant) {
        case planner::Variant::ROWS:
            return pf_src_tile_descriptor(std::get<planner::SrcTilePlan>(plan), true, g, attrs, tensors, output);
        case planner::Variant::OUTER:
            return pf_src_tile_descriptor(std::get<planner::SrcTilePlan>(plan), false, g, attrs, tensors, output);
        case planner::Variant::COLS:
            return pf_cols_descriptor(std::get<planner::ColsPlan>(plan), g, attrs, tensors, output);
        case planner::Variant::INDEX_REDUCE:
            return pf_reduce_descriptor(std::get<planner::IndexReducePlan>(plan), g, attrs, tensors, output);
        case planner::Variant::SCATTER:
            return pf_scatter_descriptor(std::get<planner::ScatterPlan>(plan), g, attrs, tensors, output);
    }
    TT_THROW("aten_scatter: unknown variant");
}

void AtenScatterProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenScatterParams& attrs,
    const AtenScatterInputs& tensors,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins every shape scalar, CB size and per-core arg; a hit rewrites only the tensor addresses (index, src,
    // x) and value_bits, which the key leaves out. Absent src: 0, as create_descriptor wrote it. The writes are
    // collected first and applied only when they differ from what the program holds (HitPatch).
    const Buffer* src_buffer = tensors.src.has_value() ? tensors.src->buffer() : nullptr;
    const uint32_t index_addr = tensors.index.buffer()->address();
    const uint32_t src_addr = src_buffer != nullptr ? src_buffer->address() : 0u;
    const uint32_t x_addr = output.buffer()->address();
    const uint32_t bits = attrs.value_bits;
    HitPatch patch;

    switch (planner::variant_of(attrs, pf_rank(tensors.x))) {
        case planner::Variant::ROWS: {
            namespace ca = index_copy_rows::common_arg;
            auto write_rows = [&](RuntimeArgsData& args, uint32_t base) {
                patch.add(args, base + ca::index_addr, index_addr);
                patch.add(args, base + ca::src_addr, src_addr);
                patch.add(args, base + ca::x_addr, x_addr);
                patch.add(args, base + ca::value_bits, bits);
            };
            if (attrs.src_is_value) {
                write_rows(GetCommonRuntimeArgs(program, sa::kernel_index::VALUE_WRITER), 0);
                break;
            }
            auto& reader = GetCommonRuntimeArgs(program, sa::kernel_index::READER);
            patch.add(reader, index_copy_rows::reader_arg::src_addr, src_addr);
            if (reader.size() > index_copy_rows::reader_arg::count) {  // split writes: the writer's copy
                write_rows(reader, index_copy_rows::reader_arg::count);
            }
            write_rows(GetCommonRuntimeArgs(program, sa::kernel_index::WRITER), 0);
            break;
        }
        case planner::Variant::OUTER: {
            namespace oa = index_copy_rows::outer_arg;
            auto& writer = GetCommonRuntimeArgs(
                program, attrs.src_is_value ? sa::kernel_index::VALUE_WRITER : sa::kernel_index::WRITER);
            patch.add(writer, oa::index_addr, index_addr);
            patch.add(writer, oa::x_addr, x_addr);
            patch.add(writer, oa::value_bits, bits);
            if (!attrs.src_is_value) {
                patch.add(
                    GetCommonRuntimeArgs(program, sa::kernel_index::READER),
                    index_copy_rows::reader_arg::src_addr,
                    src_addr);
            }
            break;
        }
        case planner::Variant::COLS: {
            namespace ca = index_copy_cols::common_arg;
            for (const uint32_t k : {sa::kernel_index::READER, sa::kernel_index::WRITER}) {
                auto& args = GetCommonRuntimeArgs(program, k);
                patch.add(args, ca::index_addr, index_addr);
                patch.add(args, ca::src_addr, src_addr);
                patch.add(args, ca::x_addr, x_addr);
                patch.add(args, ca::value_bits, bits);
            }
            break;
        }
        case planner::Variant::INDEX_REDUCE: {
            namespace ca = index_reduce::common_arg;
            for (const uint32_t k :
                 {sa::kernel_index::IR_ROLE0, sa::kernel_index::IR_ROLE1, sa::kernel_index::IR_HELPER}) {
                auto& args = GetCommonRuntimeArgs(program, k);
                patch.add(args, ca::index_addr, index_addr);
                patch.add(args, ca::src_addr, src_addr);
                patch.add(args, ca::x_addr, x_addr);
                patch.add(args, ca::value_bits, bits);
            }
            break;
        }
        case planner::Variant::SCATTER: {
            namespace ca = ::scatter_route::common_arg;
            auto write_sc = [&](RuntimeArgsData& args) {
                patch.add(args, ca::index_addr, index_addr);
                patch.add(args, ca::src_addr, src_addr);
                patch.add(args, ca::x_addr, x_addr);
                patch.add(args, ca::value_bits, bits);
            };
            auto& reader = GetCommonRuntimeArgs(program, sa::kernel_index::SC_READER);
            write_sc(reader);
            write_sc(GetCommonRuntimeArgs(program, sa::kernel_index::SC_WRITER));
            const size_t has_router_slot = reader.size() - sa::sc_reader_tail::COUNT + sa::sc_reader_tail::HAS_ROUTER;
            if (reader[has_router_slot] != 0) {
                write_sc(GetCommonRuntimeArgs(program, sa::kernel_index::SC_ROUTER));
            }
            break;
        }
    }
    patch.apply();
}

}  // namespace ttnn::operations::aten_scatter
