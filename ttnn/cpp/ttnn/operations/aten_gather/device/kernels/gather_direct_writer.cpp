// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_gather / gather_cols — WRITER (BRISC, NoC1) of the DIRECT realization (Perf 1; gather_direct.hpp).
// Per output tile k (two scratch slots of its own, after the reader's two):
//   - (sparse writes) the padding rows of this core's tiles go to DRAM from one zeroed source while the index is not
//     yet in (the op's padding stream, phase A keyed on cb_idx instead of cb_stage);
//   - tile k + 1's index pushed: issue its reads of output face column 1 (columns 16..31) into slot (k + 1) % 2 on
//     NoC1 (both RISCs issue element reads: the issue rate doubles);
//   - tile k's slot drained: pick face column 1 into the cb_out front page, pop the index page, wait for the reader's
//     push (face column 0), write the tile (valid rows only with sparse writes), flush, pop.
// Without writer_picks the writer only zeroes / writes (the reader reads and picks both face columns).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "gather_common.hpp"
#include "gather_direct.hpp"

#include <type_traits>

#include "aten_gather_args.hpp"

using namespace gather;

void kernel_main() {
    namespace ct = ::aten_gather::gather_direct::writer_ct;
    namespace common = ::aten_gather::gather_direct::writer_common;
    namespace rt = ::aten_gather::gather_direct::writer_rt;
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
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);
    constexpr uint32_t slot_elems = get_compile_time_arg_val(ct::SLOT_ELEMS);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(ct::SLOT_BYTES);
    constexpr uint32_t max_reads_per_trid = get_compile_time_arg_val(ct::MAX_READS_PER_TRID);
    constexpr bool sparse_writes = get_compile_time_arg_val(ct::SPARSE_WRITES) != 0;
    constexpr uint32_t out_depth = get_compile_time_arg_val(ct::OUT_DEPTH);  // cb_out pages
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto x_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t SLOTS = 2;
    constexpr uint32_t TRID0 = 1;  // NoC1 carries no other tagged reads: trids 1 .. SLOTS

    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE, "one packet per output tile");
    static_assert(SLOTS <= NOC_MAX_TRANSACTION_ID);

    // ---- runtime args ----
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const Geometry g = Geometry::load_split(rt::GEOMETRY, common::GEOMETRY_SHARED);
    if (g.core_num == 0) {
        return;
    }

    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    const Noc noc;  // NoC1
    const uint32_t n = g.core_num;
    const uint32_t idx_base = get_read_ptr(cb_idx);  // page k of cb_idx is at idx_base + (k % idx_depth) * page
    const uint32_t scratch = get_write_ptr(cb_scratch) + SLOTS * slot_bytes;  // after the reader's slots

    // ---- sparse writes (Perf 1 I3 form): every cb_out page's padding rows are zeroed once, so a tile's valid rows
    // leave as ONE span [0, kept) = face 0 whole + face 1 rows < vr (the picks never write rows >= vr) and its padding
    // as ONE write [kept, tile_bytes) from page 0 (faces 2 / 3 and face 1 rows >= vr: never picked) — 1 + 1 writes per
    // tile instead of 2 + 2 (the staged writer's form: gather_writer.cpp) ----
    [[maybe_unused]] const uint32_t vr_all = valid_rows(g, 0);
    [[maybe_unused]] const uint32_t kept = face_bytes + vr_all * face_row_bytes;
    [[maybe_unused]] const uint32_t zero_src = get_read_ptr(cb_out);
    [[maybe_unused]] uint32_t padded = 0;
    auto write_padding = [&]() {
        const uint32_t u = g.core_first + padded++;
        const uint32_t key = u / g.inner;
        const uint32_t page = out_page<REGIME_COLS>(g, key, u - key * g.inner);
        noc_async_write<tile_bytes>(zero_src + kept, out_acc.get_noc_addr(page, kept), tile_bytes - kept);
    };
    if constexpr (sparse_writes) {
        MaybeDeviceZoneScope("gd_w_zero_src");
        for (uint32_t p = 0; p < out_depth; ++p) {
            row_gather::zero_padding_rows<face_row_bytes, face_bytes>(noc, zero_src + p * tile_bytes, vr_all);
        }
        noc.write_zeros_l1_barrier();
    }
    auto pad_while_waiting = [&](uint32_t pages) {
        if constexpr (sparse_writes) {
            while (padded < n && !cb_pages_available_at_front(cb_idx, pages)) {
                write_padding();
            }
        }
    };

    constexpr bool bank_src = decltype(x_args)::is_dram && !decltype(x_args)::is_sharded;
    using Src = std::
        conditional_t<bank_src, gather_direct::DramBankSrc<x_page_bytes>, gather_direct::AccessorSrc<decltype(x_acc)>>;
    Src src_of(x_acc);
    gather_direct::TileWalk<last_cols> walk{g};
    auto issue_tile = [&](uint32_t k, const gather_direct::TileGeo& t) {
        if constexpr (writer_picks) {
            const uint32_t trid = TRID0 + k % SLOTS;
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
                1,
                2,
                g.last);
            dataflow_kernel_lib::set_read_trid(noc, 0);  // NoC zero writes (reads of the zeros) stay untagged
        }
    };

    gather_direct::TileGeo cur;
    {
        MaybeDeviceZoneScope("gd_w_first");  // padding while tile 0's index is in flight, then its reads
        if constexpr (bank_src && writer_picks) {
            src_of.init(x_acc);
        }
        cur = walk(0);
        pad_while_waiting(1);
        cb_wait_front(cb_idx, 1);
        invalidate_l1_cache();  // the index tile was written by the NoC
        issue_tile(0, cur);
    }
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t u = g.core_first + k;
        const uint32_t key = u / g.inner;
        const uint32_t i = u - key * g.inner;
        const uint32_t vr = cur.vr;
        const uint32_t page = get_read_ptr(cb_out);  // this tile's page: the reader fills face column 0
        gather_direct::TileGeo next{};
        {
            MaybeDeviceZoneScope("gd_w_issue");  // tile k + 1's index lands, its face column 1 reads issue
            if (!sparse_writes && vr < TILE_HEIGHT) {
                row_gather::zero_padding_rows<face_row_bytes, face_bytes>(noc, page, vr);
            }
            if (k + 1 < n) {
                next = walk(k + 1);
                pad_while_waiting(2);
                cb_wait_front(cb_idx, 2);
                invalidate_l1_cache();
                issue_tile(k + 1, next);
            }
        }
        if constexpr (writer_picks) {
            MaybeDeviceZoneScope("gd_w_wait");  // tile k's reads land (the trid barrier invalidates the L1 cache)
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, TRID0 + k % SLOTS);
        }
        if constexpr (writer_picks) {
            gather_direct::pick_direct_tile<elem_bytes, face_row_bytes, face_bytes, last_cols, slot_elems>(
                scratch + (k % SLOTS) * slot_bytes, page, vr, cur.vc, 1, 2);
        }
        cur = next;
        cb_pop_front(cb_idx, 1);
        cb_wait_front(cb_out, 1);  // the reader's face column is in
        if constexpr (sparse_writes) {
            noc_async_write<tile_bytes>(page, out_acc.get_noc_addr(out_page<REGIME_COLS>(g, key, i)), kept);
            if (padded < n) {
                write_padding();
            }
        } else {
            if (vr < TILE_HEIGHT) {
                noc.write_zeros_l1_barrier();
            }
            noc_async_write<tile_bytes>(page, out_acc.get_noc_addr(out_page<REGIME_COLS>(g, key, i)), tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    MaybeDeviceZoneScope("gd_w_drain");
    if constexpr (sparse_writes) {
        while (padded < n) {
            write_padding();
        }
    }
    noc_async_write_barrier();
}
