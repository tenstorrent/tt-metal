// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_commit PAGES (T-2026-12-24): the per-round commit of a W-row verify round (adv = rows each lane advanced =
// 1 .. W) for EVERY GDN layer and EVERY lane in ONE program, over the PER-PAGE tensors the serial / rows-scan round
// already owns (``GdnShard.enable_vk``: ``ring`` A B C, ``wk`` W1 .. W_W, ``snaps`` S1 .. S(W-1), ``state``).
//
// Why it exists: the rows-scan round (``QWEN4_GDN_ROWS_SCAN=1``) writes the same per-page roles / snapshots the serial
// ``mixer_vk`` path does, so it cannot use K-B1's stacked ``GdnCommitWide`` (whose ``ring_stack`` + dense slab are
// K-A's chunk layout); it fell back to ``GdnShard.commit_vk``, a ``where`` chain of 3 k + k stock programs PER LAYER
// (measured on silicon: 4.07 ms per round at W = 4, 9.36 ms at W = 8, against 0.42 / 0.58 ms for one program).
// This program is the same arithmetic as the shipped ``commit.cpp`` generalised from "advanced 1 or 2" to adv 1 .. W,
// with one address word per role page (no stack, no stride) - so the scan keeps writing exactly what it writes today.
//
// Data movement only: no compute kernel, no semaphores, no mailboxes, no multicast, no CB credits (the CBs are plain
// L1 scratch: reserve_back once, never pushed).  Every unit reads and writes pages no other unit touches.
//
// One source, two kernels (-DCOMMIT_ROLE):
//   0 = ring  (BRISC): per (layer, tile page p of the 64 of a role page): read page p of the roles seq[1 .. W + 2]
//       (= B, C, W1 .. W_W; seq[0] = A is a destination only) from each role's OWN tensor, then for every lane with
//       n = min(word, W) >= 2 patch the lane's two 32 B face rows IN PLACE in this order
//           P[1] <- P[n],  P[2] <- P[n + 1],  P[3] <- P[n + 2]
//       (every source index is strictly greater than its destination and the destinations are patched ascending, so
//       each source row is intact when it is read); n = 1 (and an idle lane, word 0) moves nothing: B, C, W1 already
//       are the new history.  Write P[1], P[2], P[3] to page p of seq[0], seq[1], seq[2].  New history (A', B', C') =
//       (seq[n], seq[n + 1], seq[n + 2]).
//   1 = state (NCRISC): per (layer, lane with 1 <= n < W, head) copy the 64 KB item S_n -> state (the lane did not
//       accept every row: its state goes back to the snapshot after n rows; n == W keeps the live S_W).
//
// `table` (uint32 row-major, one page, DRAM): words 0 .. 31 = per lane `adv` (0 = idle lane: no state copy, and its
// ring takes the plain shift of adv = 1; the kernel clamps a word to W); then per layer: the W + 3 role addresses
// seq[0 .. W + 2], the W - 1 snapshot addresses S1 .. S(W-1) and the state address = 2 W + 3 words.  Words 0 .. 31 are
// rewritten by the host every round, the addresses are constant, so the program (and its trace) bakes only the table's
// address.
//
// Compile-time args: 0 rows (lanes), 1 layers, 2 cores, 3 state chunk bytes, 4 max state units per core, 5 heads, 6
// tile pages per role, 7 W, then TensorAccessorArgs of: the ring roles A B C W1 (L1: ``GdnShard.__init__``'s ``aux``),
// the write roles W2 .. W_W (DRAM: ``enable_vk``'s ``wk``), state (the head-major sharded state; the snapshots have the
// same layout), table.  TWO role accessors, not one: the ring and the ``wk`` pages are DIFFERENT layouts in the model.
// Runtime args: 0 core index (0 .. cores - 1), 1 table address.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef COMMIT_ROLE
#error "gdn_commit pages needs -DCOMMIT_ROLE (0 = ring, 1 = state)"
#endif

namespace {
// own table copy per RISC (two RISCs sharing one CB would share its write pointer)
constexpr uint32_t cb_table = COMMIT_ROLE, cb_ring = 2, cb_state = 3;
constexpr uint32_t lane_words = 32, table_hdr = lane_words;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_bytes = 512, half_row_bytes = 32;
constexpr uint32_t item_tiles = 16, item_bytes = item_tiles * fp32_tile_bytes;
constexpr uint32_t max_lanes = 32, max_w = 8;

// byte offset of (lane, half) in a bf16 32x32 tile: faces are 16x16, row-major inside the face, faces ordered (rows
// 0-15: left, right; rows 16-31: left, right)
constexpr uint32_t row_offset(uint32_t lane, uint32_t half) {
    return ((lane >> 4) * 2 + half) * face_bytes + (lane & 15) * half_row_bytes;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t layers = get_compile_time_arg_val(1);
    constexpr uint32_t cores = get_compile_time_arg_val(2);
    [[maybe_unused]] constexpr uint32_t state_chunk = get_compile_time_arg_val(3);
    [[maybe_unused]] constexpr uint32_t max_units = get_compile_time_arg_val(4);
    [[maybe_unused]] constexpr uint32_t heads = get_compile_time_arg_val(5);
    constexpr uint32_t pages = get_compile_time_arg_val(6);
    constexpr uint32_t W = get_compile_time_arg_val(7);
    constexpr auto ring_args = TensorAccessorArgs<8>();
    constexpr auto wk_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    // the layer's table block: roles seq[0 .. W + 2], snapshots S1 .. S(W - 1), the live state
    constexpr uint32_t layer_words = 2 * W + 3;
    constexpr uint32_t w_seq = 0, w_snap = W + 3, w_state = 2 * W + 2;
    static_assert(rows >= 1 && rows <= max_lanes, "one tile of lanes");
    static_assert(W >= 2 && W <= max_w, "W rows per user");
    static_assert(
        state_chunk != 0 && state_chunk % fp32_tile_bytes == 0 && item_bytes % state_chunk == 0,
        "whole tiles, whole items");
    [[maybe_unused]] constexpr uint32_t chunks_per_item = item_bytes / state_chunk;
    [[maybe_unused]] constexpr uint32_t tiles_per_chunk = state_chunk / fp32_tile_bytes;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const auto table = TensorAccessor(table_args, table_addr);
    const Noc noc;

    // the lane words and the buffer addresses of every layer into this RISC's own scratch (read only)
    CircularBuffer table_cb(cb_table);
    table_cb.reserve_back(1);
    const uint32_t table_l1 = table_cb.get_write_ptr();
    noc.async_read(
        table, CoreLocalMem<uint32_t>(table_l1), table.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<volatile uint32_t> tw(table_l1);
    auto layer_word = [&](uint32_t layer, uint32_t which) { return tw[table_hdr + layer_words * layer + which]; };
    // the kernel's view of a lane word: min(word, W)  (0 = idle; a garbage word can only select the full accept)
    auto lane_adv = [&](uint32_t lane) {
        const uint32_t word = tw[lane];
        return word < W ? word : W;
    };

#if COMMIT_ROLE == 0
    // ---------------------------------------------------------------------------------------------- ring roles
    uint32_t adv_lane[max_lanes], adv_n[max_lanes];
    uint32_t n_adv = 0;
    for (uint32_t lane = 0; lane < rows; ++lane) {
        const uint32_t n = lane_adv(lane);
        if (n >= 2) {  // n == 1: the plain shift, nothing to patch; n == 0: idle
            adv_lane[n_adv] = lane;
            adv_n[n_adv++] = n;
        }
    }
    // two sets of W + 2 pages (roles seq[1 .. W + 2]): set k & 1 is worked on while the next unit's reads land in the
    // other
    constexpr uint32_t set_pages = W + 2;
    CircularBuffer ring_cb(cb_ring);
    ring_cb.reserve_back(2 * set_pages);
    const uint32_t ring_l1 = ring_cb.get_write_ptr();
    const uint32_t units =
        layers * pages;  // unit u = (layer u / pages, page u % pages), core c serves u = c, c + cores

    // page of role seq[s] (s = 1 .. W + 2) of set `set` in L1
    auto page_l1 = [&](uint32_t set, uint32_t s) { return ring_l1 + (set * set_pages + (s - 1)) * bf16_tile_bytes; };
    // one role page from its OWN tensor: seq[1 .. 3] = B, C, W1 (ring layout), seq[4 .. W + 2] = W2 .. W_W (wk layout)
    auto read_role = [&](uint32_t layer, uint32_t s, uint32_t page, uint32_t dst) {
        if (s <= 3) {
            const auto role = TensorAccessor(ring_args, layer_word(layer, w_seq + s));
            noc.async_read(role, CoreLocalMem<uint32_t>(dst), bf16_tile_bytes, {.page_id = page}, {.offset_bytes = 0});
        } else {
            const auto role = TensorAccessor(wk_args, layer_word(layer, w_seq + s));
            noc.async_read(role, CoreLocalMem<uint32_t>(dst), bf16_tile_bytes, {.page_id = page}, {.offset_bytes = 0});
        }
    };
    auto issue_reads = [&](uint32_t u, uint32_t set) {
        const uint32_t layer = u / pages, page = u % pages;
        for (uint32_t s = 1; s <= set_pages; ++s) {  // one read per role page, from that role's own tensor
            read_role(layer, s, page, page_l1(set, s));
        }
    };
    // dst[lane] = src[lane] (both 32 B face rows of the lane in the tile pages at dst / src)
    auto copy_lane = [&](uint32_t dst_page, uint32_t src_page, uint32_t lane) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t offset = row_offset(lane, half);
            CoreLocalMem<volatile uint32_t> dst(dst_page + offset), src(src_page + offset);
            for (uint32_t w = 0; w < half_row_bytes / 4; ++w) {
                dst[w] = src[w];
            }
        }
    };

    if (core < units) {
        issue_reads(core, 0);
    }
    uint32_t k = 0;
    for (uint32_t u = core; u < units; u += cores, ++k) {
        const uint32_t set = k & 1;
        const uint32_t layer = u / pages, page = u % pages;
        noc.async_read_barrier();  // this unit's W + 2 pages landed (the only reads in flight)
        invalidate_l1_cache();
        noc.async_write_barrier();  // the previous unit's writes left the other set: free for the next reads
        if (u + cores < units) {
            issue_reads(u + cores, set ^ 1);
        }
        // in place, per lane in this order (each source is still intact when it is used): P1 <- P[n], P2 <- P[n + 1],
        // P3 <- P[n + 2]
        for (uint32_t i = 0; i < n_adv; ++i) {
            const uint32_t n = adv_n[i], lane = adv_lane[i];
            copy_lane(page_l1(set, 1), page_l1(set, n), lane);
            copy_lane(page_l1(set, 2), page_l1(set, n + 1), lane);
            copy_lane(page_l1(set, 3), page_l1(set, n + 2), lane);
        }
        for (uint32_t d = 0; d < 3; ++d) {  // P1 -> A (seq[0]), P2 -> B (seq[1]), P3 -> C (seq[2])
            const auto role = TensorAccessor(ring_args, layer_word(layer, w_seq + d));
            noc.async_write(
                CoreLocalMem<uint32_t>(page_l1(set, d + 1)),
                role,
                bf16_tile_bytes,
                {.offset_bytes = 0},
                {.page_id = page});
        }
    }
    noc.async_write_barrier();
#else
    // ---------------------------------------------------------------------------------------------- state roles
    uint32_t copy_lane_id[max_lanes];
    uint32_t n_copy = 0;
    for (uint32_t lane = 0; lane < rows; ++lane) {
        const uint32_t n = lane_adv(lane);
        if (n >= 1 && n < W) {  // adv == W keeps the live S_W, adv == 0 is idle
            copy_lane_id[n_copy++] = lane;
        }
    }
    // this core's units, packed (layer << 16 | lane << 8 | head): the i-th (layer, copying lane, head) in layer-major,
    // lane, head-inner order goes to core i % cores
    uint32_t mine[max_units];
    uint32_t n_mine = 0;
    {
        uint32_t i = 0;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            for (uint32_t r = 0; r < n_copy; ++r) {
                for (uint32_t head = 0; head < heads; ++head) {
                    if (i == core && n_mine < max_units) {
                        mine[n_mine++] = (layer << 16) | (copy_lane_id[r] << 8) | head;
                    }
                    if (++i == cores) {
                        i = 0;
                    }
                }
            }
        }
    }
    // a stream of state chunks over this core's units, two chunk buffers: chunk j is written while chunk j + 1 is read
    CircularBuffer state_cb(cb_state);
    state_cb.reserve_back(2);
    const uint32_t state_l1 = state_cb.get_write_ptr();
    const uint32_t total = n_mine * chunks_per_item;
    auto layer_of = [&](uint32_t j) { return mine[j / chunks_per_item] >> 16; };
    auto lane_of = [&](uint32_t j) { return (mine[j / chunks_per_item] >> 8) & 0xff; };
    auto head_of = [&](uint32_t j) { return mine[j / chunks_per_item] & 0xff; };
    // first tile page of the chunk in the head-major item of the snapshot S_n / of the state (one head per bank, items
    // contiguous; the two share the layout)
    auto item_page = [&](uint32_t j) {
        return (head_of(j) * rows + lane_of(j)) * item_tiles + (j % chunks_per_item) * tiles_per_chunk;
    };
    auto issue_read = [&](uint32_t j, uint32_t buffer) {
        const uint32_t n = lane_adv(lane_of(j));  // 1 .. W - 1
        const auto snap = TensorAccessor(state_args, layer_word(layer_of(j), w_snap + n - 1));
        for (uint32_t t = 0; t < tiles_per_chunk; ++t) {  // sharded head-major: one page per tile
            noc.async_read(
                snap,
                CoreLocalMem<uint32_t>(state_l1 + buffer * state_chunk + t * fp32_tile_bytes),
                fp32_tile_bytes,
                {.page_id = item_page(j) + t},
                {.offset_bytes = 0});
        }
    };
    auto issue_write = [&](uint32_t j, uint32_t buffer) {
        const auto state = TensorAccessor(state_args, layer_word(layer_of(j), w_state));
        noc.async_write(
            CoreLocalMem<uint32_t>(state_l1 + buffer * state_chunk),
            state,
            state_chunk,
            {.offset_bytes = 0},
            {.page_id = item_page(j)});
    };
    if (total > 0) {
        issue_read(0, 0);
    }
    for (uint32_t j = 0; j < total; ++j) {
        noc.async_read_barrier();   // chunk j landed (the only read in flight)
        noc.async_write_barrier();  // chunk j - 1 left the other buffer
        if (j + 1 < total) {
            issue_read(j + 1, (j + 1) & 1);
        }
        issue_write(j, j & 1);
    }
    noc.async_write_barrier();
#endif
}
