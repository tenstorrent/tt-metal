// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_gather / tile_gather — READER (NCRISC, NoC0): index_select along an outer dim, whole tiles move.
//
// x viewed as (P, A, Q, tiles of one matrix), the indexed dim A in the middle; the output as (P, n, Q, tiles). With
// qt = q * tiles_per_matrix + t and QT = Q * tiles_per_matrix:
//     output page (p * n + k) * QT + qt   is   x page (p * A + clamp(index[k])) * QT + qt.
// Work unit: one output tile, flattened with the index position k INNERMOST, u = (p * QT + qt) * n + k, so a core's
// contiguous range walks the index entries of one tile position before moving on, and repeated entries (repeat_kv's
// [0, 0, 1, 1, ...], a beam picked twice) land in the same block.
//
// Block (segment) = this core's units of one (p, qt) inside one index tile: k in [k0, k1), k1 - k0 <= 32.
//   fetch_ids_block   the index tile k0 / 32 (64 B: face 0 row 0, or the 1088-B span to face 1 row 0) into a
//                     reader-private cb_ids slot with its own transaction id; slots are tagged with the index tile
//                     they hold, so a tile already resident is never re-read, and the next block's tile is
//                     requested while this block's tile reads are in flight.
//   group_block       clamp each entry to [0, A - 1] and group equal entries (dedup table): one group per distinct
//                     source matrix, with a bit mask of the block's positions it fills. Cached by (k0, k1): every
//                     block with the same index range (the same groups) reuses it.
//   stage_tiles_block per group one cb_tiles page: a 64-B header {mask, output page of k0} + the source tile, read
//                     whole (one 2-KiB request) with the page's transaction id; pages retire in a sliding window of
//                     tiles_depth (the writer writes page j while the reads of the later pages are in flight).
// Each distinct source tile of a block is read once and written by the writer to every output position that repeats
// it (bit-exact: bytes only move over the NoC).
//
// Helpers: dataflow_kernel_lib::set_read_trid / async_read_barrier_with_trid tag and retire the reads; the reads are
// raw noc_async_read through the TensorAccessors (a whole-tile read whose destination page is data-dependent — no
// kernel_lib helper expresses it).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "row_gather_common.hpp"
#include "aten_gather_args.hpp"

using namespace row_gather;

void kernel_main() {
    namespace ct = ::aten_gather::tile_gather::reader_ct;
    namespace common = ::aten_gather::tile_gather::reader_common;
    namespace rt = ::aten_gather::tile_gather::reader_rt;
    // ---- compile-time args ----
    constexpr uint32_t cb_ids = get_compile_time_arg_val(ct::CB_IDS);
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(ct::CB_TILES);
    constexpr uint32_t ids_depth = get_compile_time_arg_val(ct::IDS_DEPTH);      // cb_ids slots (knob)
    constexpr uint32_t tiles_depth = get_compile_time_arg_val(ct::TILES_DEPTH);  // cb_tiles pages (knob)
    constexpr uint32_t header_bytes = get_compile_time_arg_val(ct::HEADER_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);  // one x tile (= one output tile)
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t ids_span_bytes = get_compile_time_arg_val(ct::IDS_SPAN_BYTES);  // also the cb_ids slot size
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(ct::INDEX_PAGE_BYTES);
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto index_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr uint32_t page_bytes = header_bytes + tile_bytes;
    constexpr uint32_t ids_per_face_row = ids_face_row_bytes / sizeof(int32_t);
    constexpr uint32_t ids_face_elems = ids_face_bytes / sizeof(int32_t);
    constexpr uint32_t NO_TILE = 0xFFFFFFFF;

    static_assert(ids_depth >= 1 && tiles_depth >= 1);
    static_assert(ids_depth + tiles_depth <= NOC_MAX_TRANSACTION_ID, "trid ring exceeds the NoC id range");
    static_assert(header_bytes >= 2 * sizeof(uint32_t) && header_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);
    static_assert(page_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0, "tile landing slots must stay aligned");
    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE && ids_span_bytes <= NOC_MAX_BURST_SIZE, "one packet per read");
    static_assert(ids_per_face_row == FACE_WIDTH);

    // ---- runtime args ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t index_addr = get_common_arg_val<uint32_t>(common::INDEX_ADDR);
    const uint32_t src_dim = get_common_arg_val<uint32_t>(common::SRC_DIM);    // A = x.size(d): the clamp bound
    const uint32_t num_ids = get_common_arg_val<uint32_t>(common::NUM_IDS);    // n = index entries
    const uint32_t qt_tiles = get_common_arg_val<uint32_t>(common::QT_TILES);  // QT = Q * tiles per matrix
    const uint32_t core_first_tile = get_arg_val<uint32_t>(rt::FIRST_TILE);
    const uint32_t core_num_tiles = get_arg_val<uint32_t>(rt::NUM_TILES);

    if (core_num_tiles == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const Noc noc;  // NoC0

    const uint32_t end = core_first_tile + core_num_tiles;
    const int32_t last_src = static_cast<int32_t>(src_dim) - 1;

    struct Block {
        uint32_t p, qt, k0, len;
    };
    auto block_at = [&](uint32_t u) {
        const uint32_t pqt = u / num_ids;
        Block b;
        b.k0 = u - pqt * num_ids;
        b.p = pqt / qt_tiles;
        b.qt = pqt - b.p * qt_tiles;
        const uint32_t tile_end = (b.k0 / TILE_WIDTH + 1) * TILE_WIDTH;
        uint32_t k1 = num_ids < tile_end ? num_ids : tile_end;
        if (k1 - b.k0 > end - u) {
            k1 = b.k0 + (end - u);
        }
        b.len = k1 - b.k0;
        return b;
    };

    // ---- fetch_ids_block: a tagged ring of ids_depth slots ----
    const uint32_t ids_base = get_write_ptr(cb_ids);  // reader-private
    uint32_t slot_tile[ids_depth];
    bool slot_pending[ids_depth];
    for (uint32_t s = 0; s < ids_depth; ++s) {
        slot_tile[s] = NO_TILE;
        slot_pending[s] = false;
    }
    uint32_t victim = 0;
    auto request_ids = [&](uint32_t tile) -> uint32_t {
        for (uint32_t s = 0; s < ids_depth; ++s) {
            if (slot_tile[s] == tile) {
                return s;
            }
        }
        const uint32_t s = victim;
        victim = victim + 1 == ids_depth ? 0 : victim + 1;
        if (slot_pending[s]) {  // never re-target a slot whose read is still landing
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, s + 1);
        }
        // every valid entry of the tile: face 0 row 0, plus face 1 row 0 when more than 16 entries are valid
        const uint32_t valid = num_ids - tile * TILE_WIDTH;
        const uint32_t bytes = valid <= ids_per_face_row ? ids_face_row_bytes : ids_span_bytes;
        dataflow_kernel_lib::set_read_trid(noc, s + 1);
        noc_async_read<ids_span_bytes>(index_acc.get_noc_addr(tile, 0), ids_base + s * ids_span_bytes, bytes);
        slot_tile[s] = tile;
        slot_pending[s] = true;
        return s;
    };

    // ---- group_block: equal entries of the block share one staged tile ----
    uint32_t group_src[TILE_WIDTH];   // source matrix (clamped entry) of each group
    uint32_t group_mask[TILE_WIDTH];  // block positions (bit i = k0 + i) the group fills
    uint32_t num_groups = 0;
    uint32_t cached_k0 = NO_TILE, cached_len = 0;
    DedupTable<2 * TILE_WIDTH> table;
    auto group_block = [&](const Block& b) {
        if (b.k0 == cached_k0 && b.len == cached_len) {
            return;
        }
        const uint32_t s = request_ids(b.k0 / TILE_WIDTH);
        if (slot_pending[s]) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, s + 1);  // also invalidates the L1 cache
            slot_pending[s] = false;
        }
        volatile tt_l1_ptr int32_t* ids = reinterpret_cast<volatile tt_l1_ptr int32_t*>(ids_base + s * ids_span_bytes);
        table.clear();
        num_groups = 0;
        for (uint32_t i = 0; i < b.len; ++i) {
            const uint32_t t = (b.k0 + i) & (TILE_WIDTH - 1);
            const uint32_t e = t < ids_per_face_row ? t : ids_face_elems + (t - ids_per_face_row);
            const uint32_t src = clamp_entry(ids[e], last_src);
            uint32_t g;
            if (!table.find_or_insert(src, num_groups, g)) {
                group_src[g] = src;
                group_mask[g] = 0;
                ++num_groups;
            }
            group_mask[g] |= 1u << i;
        }
        cached_k0 = b.k0;
        cached_len = b.len;
    };

    // ---- stage_tiles_block: sliding window of tiles_depth pages, one trid per page (as row_gather) ----
    const uint32_t tiles_base = get_write_ptr(cb_tiles);
    const uint32_t tiles_end = tiles_base + tiles_depth * page_bytes;
    uint32_t k = 0;  // pages issued
    auto page_trid = [](uint32_t kk) { return ids_depth + (kk % tiles_depth) + 1; };
    auto retire_page = [&](uint32_t kk) {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, page_trid(kk));
        cb_push_back(cb_tiles, 1);
    };
    auto stage_tiles_block = [&](const Block& b) {
        const uint32_t out_base = (b.p * num_ids + b.k0) * qt_tiles + b.qt;  // output page of position k0
        const uint32_t src_base = b.p * src_dim * qt_tiles + b.qt;
        for (uint32_t g = 0; g < num_groups; ++g, ++k) {
            if (k >= tiles_depth) {
                retire_page(k - tiles_depth);
            }
            const uint32_t in_flight = k < tiles_depth ? k : tiles_depth - 1;
            cb_reserve_back(cb_tiles, in_flight + 1);
            uint32_t page = get_write_ptr(cb_tiles) + in_flight * page_bytes;
            if (page >= tiles_end) {
                page -= tiles_depth * page_bytes;
            }
            volatile tt_l1_ptr uint32_t* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
            header[0] = group_mask[g];  // RISC stores into bytes disjoint from the tile read below
            header[1] = out_base;
            dataflow_kernel_lib::set_read_trid(noc, page_trid(k));
            noc_async_read<tile_bytes>(
                x_acc.get_noc_addr(src_base + group_src[g] * qt_tiles), page + header_bytes, tile_bytes);
        }
    };

    // ---- schedule ----
    for (uint32_t u = core_first_tile; u < end;) {
        const Block b = block_at(u);
        {
            MaybeDeviceZoneScope("tg_group");  // the block's ids land (dependent round trip) + dedup into groups
            group_block(b);
        }
        MaybeDeviceZoneScope("tg_stage");  // next ids prefetch + the block's tile reads (reserve / retire waits)
        u += b.len;
        if (u < end) {  // the next block's ids tile is requested while this block's tile reads are in flight
            const Block next = block_at(u);
            if (next.k0 != cached_k0 || next.len != cached_len) {
                request_ids(next.k0 / TILE_WIDTH);
            }
        }
        stage_tiles_block(b);
    }

    MaybeDeviceZoneScope("tg_drain");  // the last pages land
    const uint32_t to_drain = k < tiles_depth ? k : tiles_depth;
    for (uint32_t d = 0; d < to_drain; ++d) {
        retire_page(k - to_drain + d);
    }
    noc_async_read_barrier();                    // includes any prefetched ids slot never consumed
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
}
