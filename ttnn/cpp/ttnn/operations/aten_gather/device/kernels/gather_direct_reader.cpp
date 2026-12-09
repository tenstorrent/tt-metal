// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_gather / gather_cols — READER (NCRISC, NoC0) of the DIRECT realization (Perf 1; gather_direct.hpp): no
// stage_row_block. Per output tile k of this core (streamed, two scratch slots):
//   fetch_index_block  the index tile's valid face rows into a cb_idx page, idx_depth tiles ahead (as the op's reader);
//   issue_direct_tile  once tile k + 1's index landed (pushed to the writer at once): one 16-B read per valid element
//   of
//                      output face column 0 (columns 0..15; both face columns when writer_picks = 0) into scratch slot
//                      (k + 1) % 2, one trid per slot — tile k + 1's reads are on the wire while tile k is picked;
//   pick_direct_tile   tile k's slot drained: RISC copies into the cb_out page; push (the writer picks faces 1 / 3 from
//                      its own reads into the same page, then writes).
// Bypassed: the op's stage_row_block (the whole x tile row staged once per block) — the lever: a block that picks few
// elements of a wide row reads only those elements (topk_sampling: 20 reads instead of 9496 face-row reads).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "gather_common.hpp"
#include "gather_direct.hpp"

#include <type_traits>

#include "aten_gather_args.hpp"

using namespace gather;

void kernel_main() {
    namespace ct = ::aten_gather::gather_direct::reader_ct;
    namespace common = ::aten_gather::gather_direct::reader_common;
    namespace rt = ::aten_gather::gather_direct::reader_rt;
    // ---- compile-time args ----
    constexpr uint32_t cb_idx = get_compile_time_arg_val(ct::CB_IDX);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(ct::CB_SCRATCH);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t idx_depth = get_compile_time_arg_val(ct::IDX_DEPTH);
    constexpr bool writer_picks = get_compile_time_arg_val(ct::WRITER_PICKS) != 0;
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t idx_page_bytes = get_compile_time_arg_val(ct::IDX_PAGE_BYTES);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(ct::INDEX_PAGE_BYTES);
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);
    constexpr uint32_t slot_elems = get_compile_time_arg_val(ct::SLOT_ELEMS);  // elements of one scratch slot
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(ct::SLOT_BYTES);
    constexpr uint32_t max_reads_per_trid = get_compile_time_arg_val(ct::MAX_READS_PER_TRID);
    constexpr uint32_t idx_face_rows_max = get_compile_time_arg_val(ct::IDX_FACE_ROWS_MAX);
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto index_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t SLOTS = 2;  // scratch slots per RISC: tile k + 1's reads in flight while tile k is picked

    static_assert(elem_bytes == 2 || elem_bytes == 4, "2- or 4-byte elements");
    static_assert(face_row_bytes == FACE_WIDTH * elem_bytes && face_bytes == FACE_HEIGHT * face_row_bytes);
    static_assert(tile_bytes == 4 * face_bytes && idx_page_bytes <= NOC_MAX_BURST_SIZE);
    static_assert(idx_depth >= 2 && idx_depth + SLOTS <= NOC_MAX_TRANSACTION_ID, "one trid per cb_idx page and slot");
    static_assert(max_reads_per_trid >= 1 && max_reads_per_trid <= NOC_MAX_TRANSACTION_ID_COUNT);
    static_assert(slot_bytes % gather_direct::LANE == 0 && gather_direct::LANE % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);
    static_assert(slot_bytes >= slot_elems * (gather_direct::LANE + sizeof(uint32_t)));
    static_assert(ids_face_row_bytes == FACE_WIDTH * sizeof(int32_t));
    static_assert(idx_face_rows_max <= FACE_HEIGHT);

    // ---- runtime args ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t index_addr = get_common_arg_val<uint32_t>(common::INDEX_ADDR);
    const Geometry g = Geometry::load_split(rt::GEOMETRY, common::GEOMETRY_SHARED);
    if (g.core_num == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const Noc noc;  // NoC0
    const uint32_t n = g.core_num;

    // ---- fetch_index_block: sliding window of idx_depth cb_idx pages, trids 1..idx_depth (the op's) ----
    const uint32_t idx_base = get_write_ptr(cb_idx);
    uint32_t idx_issued = 0;
    uint32_t idx_pushed = 0;
    auto issue_idx = [&]() {
        const uint32_t ahead = idx_issued - idx_pushed;
        cb_reserve_back(cb_idx, ahead + 1);
        const uint32_t slot = idx_issued % idx_depth;
        const uint32_t u = g.core_first + idx_issued;
        const uint32_t key = u / g.inner;
        const uint32_t i = u - key * g.inner;
        const uint32_t vr = valid_rows(g, tile_row<REGIME_COLS>(g, key, i));
        const uint64_t src = index_acc.get_noc_addr(out_page<REGIME_COLS>(g, key, i));
        const uint32_t dst = idx_base + slot * idx_page_bytes;
        dataflow_kernel_lib::set_read_trid(noc, slot + 1);
        if (vr <= idx_face_rows_max) {
            noc_async_read<idx_page_bytes>(src, dst, vr * ids_face_row_bytes);
            noc_async_read<idx_page_bytes>(src + ids_face_bytes, dst + ids_face_bytes, vr * ids_face_row_bytes);
        } else {
            const uint32_t bytes = vr <= FACE_HEIGHT ? ids_face_bytes + vr * ids_face_row_bytes
                                                     : 3 * ids_face_bytes + (vr - FACE_HEIGHT) * ids_face_row_bytes;
            noc_async_read<idx_page_bytes>(src, dst, bytes);
        }
        ++idx_issued;
    };
    auto land_idx = [&](uint32_t k) {  // tile k's index landed: push it (the writer reads its faces' entries)
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, k % idx_depth + 1);
        cb_push_back(cb_idx, 1);
        ++idx_pushed;
    };

    // ---- issue_direct_tile / pick_direct_tile: scratch slots of this RISC, trids idx_depth + 1 .. + SLOTS ----
    const uint32_t scratch = get_write_ptr(cb_scratch);  // this RISC's SLOTS slots (the writer's follow them)
    constexpr uint32_t fc1 = writer_picks ? 1 : 2;
    constexpr bool bank_src = decltype(x_args)::is_dram && !decltype(x_args)::is_sharded;
    using Src = std::
        conditional_t<bank_src, gather_direct::DramBankSrc<x_page_bytes>, gather_direct::AccessorSrc<decltype(x_acc)>>;
    Src src_of(x_acc);
    gather_direct::TileWalk<last_cols> walk{g};
    auto issue_tile = [&](uint32_t k, const gather_direct::TileGeo& t) {
        const uint32_t trid = idx_depth + 1 + k % SLOTS;
        dataflow_kernel_lib::set_read_trid(noc, trid);
        gather_direct::issue_direct_tile<
            elem_bytes,
            face_row_bytes,
            face_bytes,
            ids_face_row_bytes,
            ids_face_bytes,
            last_cols,
            slot_elems,
            max_reads_per_trid>(
            src_of,
            noc,
            trid,
            t.first,
            idx_base + (k % idx_depth) * idx_page_bytes,
            scratch + (k % SLOTS) * slot_bytes,
            t.vr,
            t.vc,
            0,
            fc1,
            g.last);
    };

    // ---- schedule ----
    gather_direct::TileGeo cur;
    {
        MaybeDeviceZoneScope("gd_idx_prologue");  // the index window's first reads; tile 0's geometry meanwhile
        for (uint32_t k = 0; k < idx_depth && k < n; ++k) {
            issue_idx();
        }
        if constexpr (bank_src) {
            src_of.init(x_acc);
        }
        cur = walk(0);
    }
    {
        MaybeDeviceZoneScope("gd_idx_land0");  // tile 0's index lands (one DRAM round trip on the critical path)
        land_idx(0);
    }
    {
        MaybeDeviceZoneScope("gd_issue0");  // tile 0's element reads issue
        issue_tile(0, cur);
    }
    for (uint32_t k = 0; k < n; ++k) {
        gather_direct::TileGeo next{};
        {
            MaybeDeviceZoneScope("gd_issue");  // top up the index window; tile k + 1's index lands, its reads issue
            while (idx_issued < n && idx_issued < k + idx_depth) {
                issue_idx();
            }
            if (k + 1 < n) {
                next = walk(k + 1);
                land_idx(k + 1);
                issue_tile(k + 1, next);
            }
        }
        {
            MaybeDeviceZoneScope("gd_wait");  // tile k's element reads land (and the cb_out slot is free)
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, idx_depth + 1 + k % SLOTS);
            cb_reserve_back(cb_out, 1);
        }
        gather_direct::pick_direct_tile<elem_bytes, face_row_bytes, face_bytes, last_cols, slot_elems>(
            scratch + (k % SLOTS) * slot_bytes, get_write_ptr(cb_out), cur.vr, cur.vc, 0, fc1);
        cb_push_back(cb_out, 1);
        cur = next;
    }
    noc_async_read_barrier();
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
}
