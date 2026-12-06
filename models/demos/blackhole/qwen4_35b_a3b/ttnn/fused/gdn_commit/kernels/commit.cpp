// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_commit (b2-gdn, F-GDN / F-MTP): the per-round commit of the naive per-user-advance MTP round (V2) for EVERY GDN
// layer and EVERY lane in ONE program.  It replaces, per layer, three in-place `ttnn.where` over the conv ring and one
// `ttnn.where` over the recurrent state.
//
// Data movement only: no compute kernel, no semaphores, no mailboxes, no multicast, no circular-buffer credits (the CBs
// are plain L1 scratch: reserve_back once, never pushed).  Every unit reads and writes pages that no other unit
// touches, so there is nothing to synchronise between cores or RISCs; the only ordering is the in-order command queue
// (the program starts after the round's last op).
//
// One source, two kernels (-DCOMMIT_ROLE):
//   0 = ring  (BRISC):  per (layer, tile page p of the 64 of a ring tensor):  read page p of b, c, w1, w2 (the ring
//   roles of the layer),
//       then for every lane with `flag != 0` (the lane advanced 2: roles (a, b, c) <- (c, w1, w2); the others (b, c,
//       w1)):
//           a' = b with the lane's two 32 B face rows taken from c,  b' = c with them from w1,  c' = w1 with them from
//           w2
//       and write a', b', c' to page p of a, b, c.  (bit-exact selects: the same result as the where chain, per row of
//       the tile.)
//   1 = state (NCRISC): per (layer, lane with flag == 0, head): copy the 64 KB item snap -> state (the lane was
//   rejected: its state goes
//       back to the snapshot S1 taken after the x row).  Accepted lanes keep S2 (nothing moves).
//
// `table` (uint32 row-major, one page, DRAM): words 0..31 = flag per lane (nonzero = the lane advanced 2); then 8 words
// per layer:
//   a, b, c, w1, w2, snap, state buffer addresses (the 8th unused).  Rewritten by the host every round (the flags); the
//   addresses are constant (the buffers are persistent), so the program itself (and its trace) bakes only the table's
//   address.
//
// Compile-time args: 0 rows, 1 layers, 2 cores, 3 state chunk bytes, 4 max state units per core, 5 heads, 6 tile pages
// per ring tensor,
//   then TensorAccessorArgs of: ring tensors (a, b, c, w1 share one layout), w2, state (= snap's layout), table.
// Runtime args: 0 core index (0..cores-1), 1 table address.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef COMMIT_ROLE
#error "gdn_commit needs -DCOMMIT_ROLE (0 = ring, 1 = state)"
#endif

namespace {
// own table copy per RISC (two RISCs sharing one CB would share its write pointer)
constexpr uint32_t cb_table = COMMIT_ROLE, cb_ring = 2, cb_state = 3;
constexpr uint32_t lane_words = 32, layer_words = 8, table_hdr = lane_words;
enum : uint32_t { w_a = 0, w_b = 1, w_c = 2, w_w1 = 3, w_w2 = 4, w_snap = 5, w_state = 6 };
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_bytes = 512, half_row_bytes = 32;
constexpr uint32_t item_tiles = 16, item_bytes = item_tiles * fp32_tile_bytes;
constexpr uint32_t max_lanes = 32;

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
    [[maybe_unused]] constexpr uint32_t pages = get_compile_time_arg_val(6);
    constexpr auto ring_args = TensorAccessorArgs<7>();
    constexpr auto w2_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    static_assert(rows >= 1 && rows <= max_lanes, "one tile of lanes");
    static_assert(
        state_chunk != 0 && state_chunk % fp32_tile_bytes == 0 && item_bytes % state_chunk == 0,
        "whole tiles, whole items");
    [[maybe_unused]] constexpr uint32_t chunks_per_item = item_bytes / state_chunk;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const auto table = TensorAccessor(table_args, table_addr);
    const Noc noc;

    // the flags and the buffer addresses of every layer into this RISC's own scratch (read only)
    CircularBuffer table_cb(cb_table);
    table_cb.reserve_back(1);
    const uint32_t table_l1 = table_cb.get_write_ptr();
    noc.async_read(
        table, CoreLocalMem<uint32_t>(table_l1), table.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<volatile uint32_t> tw(table_l1);
    auto layer_word = [&](uint32_t layer, uint32_t which) { return tw[table_hdr + layer_words * layer + which]; };

#if COMMIT_ROLE == 0
    // ---------------------------------------------------------------------------------------------- ring roles
    uint32_t adv[max_lanes];
    uint32_t n_adv = 0;
    for (uint32_t lane = 0; lane < rows; ++lane) {
        if (tw[lane] != 0) {
            adv[n_adv++] = lane;
        }
    }
    // two sets of four pages (b, c, w1, w2): set k & 1 is worked on while the next unit's reads land in the other
    CircularBuffer ring_cb(cb_ring);
    ring_cb.reserve_back(8);
    const uint32_t ring_l1 = ring_cb.get_write_ptr();
    const uint32_t units =
        layers * pages;  // unit u = (layer u / pages, page u % pages), core c serves u = c, c + cores, ...

    auto issue_reads = [&](uint32_t u, uint32_t set) {
        const uint32_t layer = u / pages, page = u % pages;
        const uint32_t base = ring_l1 + set * 4 * bf16_tile_bytes;
        const auto rb = TensorAccessor(ring_args, layer_word(layer, w_b));
        const auto rc = TensorAccessor(ring_args, layer_word(layer, w_c));
        const auto rw1 = TensorAccessor(ring_args, layer_word(layer, w_w1));
        const auto rw2 = TensorAccessor(w2_args, layer_word(layer, w_w2));
        noc.async_read(rb, CoreLocalMem<uint32_t>(base), bf16_tile_bytes, {.page_id = page}, {.offset_bytes = 0});
        noc.async_read(
            rc,
            CoreLocalMem<uint32_t>(base + bf16_tile_bytes),
            bf16_tile_bytes,
            {.page_id = page},
            {.offset_bytes = 0});
        noc.async_read(
            rw1,
            CoreLocalMem<uint32_t>(base + 2 * bf16_tile_bytes),
            bf16_tile_bytes,
            {.page_id = page},
            {.offset_bytes = 0});
        noc.async_read(
            rw2,
            CoreLocalMem<uint32_t>(base + 3 * bf16_tile_bytes),
            bf16_tile_bytes,
            {.page_id = page},
            {.offset_bytes = 0});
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
        const uint32_t base = ring_l1 + set * 4 * bf16_tile_bytes;
        const uint32_t pb = base, pc = base + bf16_tile_bytes, pw1 = base + 2 * bf16_tile_bytes,
                       pw2 = base + 3 * bf16_tile_bytes;
        noc.async_read_barrier();  // this unit's four pages landed (the only reads in flight)
        invalidate_l1_cache();
        noc.async_write_barrier();  // the previous unit's writes left the other set: free for the next reads
        if (u + cores < units) {
            issue_reads(u + cores, set ^ 1);
        }
        // in place, per lane in this order (each source is still intact when it is used): a' = b <- c, b' = c <- w1, c'
        // = w1 <- w2
        for (uint32_t i = 0; i < n_adv; ++i) {
            copy_lane(pb, pc, adv[i]);
            copy_lane(pc, pw1, adv[i]);
            copy_lane(pw1, pw2, adv[i]);
        }
        const auto ra = TensorAccessor(ring_args, layer_word(layer, w_a));
        const auto rb = TensorAccessor(ring_args, layer_word(layer, w_b));
        const auto rc = TensorAccessor(ring_args, layer_word(layer, w_c));
        noc.async_write(CoreLocalMem<uint32_t>(pb), ra, bf16_tile_bytes, {.offset_bytes = 0}, {.page_id = page});
        noc.async_write(CoreLocalMem<uint32_t>(pc), rb, bf16_tile_bytes, {.offset_bytes = 0}, {.page_id = page});
        noc.async_write(CoreLocalMem<uint32_t>(pw1), rc, bf16_tile_bytes, {.offset_bytes = 0}, {.page_id = page});
    }
    noc.async_write_barrier();
#else
    // ---------------------------------------------------------------------------------------------- state roles
    uint32_t rejected[max_lanes];
    uint32_t n_rej = 0;
    for (uint32_t lane = 0; lane < rows; ++lane) {
        if (tw[lane] == 0) {
            rejected[n_rej++] = lane;
        }
    }
    // this core's units, packed (layer << 16 | lane << 8 | head): the k-th rejected (layer, lane, head) in layer-major,
    // lane, head-inner order goes to core k % cores (the heads rotate over the DRAM banks: one head per bank)
    uint32_t mine[max_units];
    uint32_t n_mine = 0;
    {
        uint32_t k = 0;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            for (uint32_t r = 0; r < n_rej; ++r) {
                for (uint32_t head = 0; head < heads; ++head) {
                    if (k == core && n_mine < max_units) {
                        mine[n_mine++] = (layer << 16) | (rejected[r] << 8) | head;
                    }
                    if (++k == cores) {
                        k = 0;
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
    auto page_of = [&](uint32_t j) {
        const uint32_t unit = mine[j / chunks_per_item];
        const uint32_t lane = (unit >> 8) & 0xff, head = unit & 0xff;
        return (head * rows + lane) * item_tiles + (j % chunks_per_item) * (state_chunk / fp32_tile_bytes);
    };
    auto layer_of = [&](uint32_t j) { return mine[j / chunks_per_item] >> 16; };
    auto issue_read = [&](uint32_t j, uint32_t buffer) {
        const auto snap = TensorAccessor(state_args, layer_word(layer_of(j), w_snap));
        noc.async_read(
            snap,
            CoreLocalMem<uint32_t>(state_l1 + buffer * state_chunk),
            state_chunk,
            {.page_id = page_of(j)},
            {.offset_bytes = 0});
    };
    auto issue_write = [&](uint32_t j, uint32_t buffer) {
        const auto state = TensorAccessor(state_args, layer_word(layer_of(j), w_state));
        noc.async_write(
            CoreLocalMem<uint32_t>(state_l1 + buffer * state_chunk),
            state,
            state_chunk,
            {.offset_bytes = 0},
            {.page_id = page_of(j)});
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
