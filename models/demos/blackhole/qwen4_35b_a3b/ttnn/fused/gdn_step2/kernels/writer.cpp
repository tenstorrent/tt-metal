// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_step2 writer (BRISC): the serial 2-row GDN step (WP1, b2-gdn/WP1_DESIGN.md).  Derived from
// gdn_step/kernels/writer.cpp.
//
// Per (lane, head) item:
//   * the head tiles of S0 are read from state slot sel[lane] (all items right away, ahead of the compute:
//   STATE_IN_WRITER);
//   * S1 (row A's new state; 16 tiles, the first 16 - OUT_SPLIT here) goes to slot sel[lane] (in place over S0), S2
//   (row B's) to
//     slot 1 - sel[lane]; the OUT_SPLIT tail tiles are written by the reader RISC (NoC 1);
//   * the read-outs o of both tokens (4 bf16 tiles each, only the item's lane row valid) are merged row by row into
//   cb_om / cb_om2
//     for the compute's gated norms, and the gated outputs of all the core's lanes go to outA / outB.
// `sel` (uint32 row-major, one page) is only READ, into this RISC's own scratch (cb_selw).
//
// Compile-time args: 0 rows; then TensorAccessorArgs of state, outA, outB, sel.
// Runtime args: 0 state, 1 outA, 2 outB, 3 sel addresses, then items, then (lane, head) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef GDN_STATE_SPLIT_TILES
#define GDN_STATE_SPLIT_TILES 0
#endif
#ifndef GDN_OUT_SPLIT_TILES
#define GDN_OUT_SPLIT_TILES 0
#endif
// GDN_S2_IN_S0 (footprint mode): S2 is packed into the S0 pages of the same item (cb_snew2 / cb_outs2 are views of the
// S0 allocation), so the S0 slot is free again only after the compute has finished the item AND this RISC has written
// S2 out: the prefetch of the item GDN_DEPTH_IN ahead is then issued from the item loop, after the item's S2 drain
// (GDN_DEPTH_IN < items is possible).
#ifndef GDN_S2_IN_S0
#define GDN_S2_IN_S0 0
#endif
#ifndef GDN_DEPTH_IN
#define GDN_DEPTH_IN 3
#endif
#ifndef GDN_OUTG_SHARED
#define GDN_OUTG_SHARED 0
#endif
#ifndef GDN_STATE_CHUNK
#error "gdn_step2 writer needs -DGDN_STATE_CHUNK"
#endif
#ifndef GDN_VALUE_HEADS
#error "gdn_step2 writer needs -DGDN_VALUE_HEADS"
#endif

namespace {
constexpr uint32_t cb_state = 7, cb_outs = 25, cb_outg = 26, cb_osend = 30, cb_om = 31;
constexpr uint32_t cb_outs2 = 37, cb_osend2 = 50, cb_om2 = 51, cb_selw = 54;
// footprint mode: one gated-output buffer for both tokens (the compute pushes B's after this RISC popped A's)
constexpr uint32_t cb_outg2 = GDN_OUTG_SHARED ? cb_outg : 52;
constexpr uint32_t state_chunk = GDN_STATE_CHUNK;
constexpr uint32_t value_heads = GDN_VALUE_HEADS, head_tiles = 4, head_state_tiles = 16;
constexpr uint32_t state_read_tiles = head_state_tiles - GDN_STATE_SPLIT_TILES;
constexpr uint32_t state_write_tiles = head_state_tiles - GDN_OUT_SPLIT_TILES;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_bytes = 512, half_row_bytes = 32;
static_assert(
    state_chunk != 0 && state_chunk % fp32_tile_bytes == 0, "chunked state: a chunk is a whole number of tiles");
static_assert(
    (state_read_tiles * fp32_tile_bytes) % state_chunk == 0 && (state_write_tiles * fp32_tile_bytes) % state_chunk == 0,
    "");

// the state item's first tile page: (head, slot, lane) of the [HEADS, 2 * rows, ...] head-major state, 16 tiles per
// item
constexpr uint32_t item_page(uint32_t lane, uint32_t head, uint32_t slot, uint32_t rows) {
    return (head * 2 * rows + slot * rows + lane) * head_state_tiles;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto state_args = TensorAccessorArgs<1>();
    constexpr auto out_a_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto out_b_args = TensorAccessorArgs<out_a_args.next_compile_time_args_offset()>();
    constexpr auto sel_args = TensorAccessorArgs<out_b_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sel_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    // the (lane, head) pairs start here; the item loops read them by index, never through the moving `arg` (audit 2,
    // W1)
    const uint32_t items_arg0 = arg;
    const auto state = TensorAccessor(state_args, state_addr);
    const auto out_a = TensorAccessor(out_a_args, out_a_addr);
    const auto out_b = TensorAccessor(out_b_args, out_b_addr);
    const auto sel_tensor = TensorAccessor(sel_args, sel_addr);
    const Noc noc;

    // this RISC's own copy of the per-lane slot select (read only; the reader RISC reads its own)
    uint32_t sel_l1;
    {
        CircularBuffer selcb(cb_selw);
        selcb.reserve_back(1);
        sel_l1 = selcb.get_write_ptr();
        noc.async_read(
            sel_tensor,
            CoreLocalMem<uint32_t>(sel_l1),
            sel_tensor.get_aligned_page_size(),
            {.page_id = 0},
            {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
    }
    const CoreLocalMem<volatile uint32_t> sel_words(sel_l1);

    // Stream the items' S0 head tiles in right away (the compute pops them in order): the DRAM reads overlap the conv
    // and the earlier items' recurrence instead of waiting for them.  Slot = sel[lane].  In footprint mode only
    // GDN_DEPTH_IN items fit (the rest follow from the item loop below).
    auto prefetch_state = [&](uint32_t item) {
        const uint32_t lane = get_arg_val<uint32_t>(items_arg0 + 2 * item);
        const uint32_t head = get_arg_val<uint32_t>(items_arg0 + 2 * item + 1);
        const uint32_t slot =
            sel_words[lane] & 1u;  // the slot domain is {0, 1}: an unmasked word would address another head's pages
        CircularBuffer cb(cb_state);
        cb.reserve_back(state_read_tiles);
        for (uint32_t c = 0; c < state_read_tiles * fp32_tile_bytes / state_chunk; ++c) {
            noc.async_read(
                state,
                cb,
                state_chunk,
                {.page_id = item_page(lane, head, slot, rows) + c * (state_chunk / fp32_tile_bytes)},
                {.offset_bytes = c * state_chunk});
        }
        noc.async_read_barrier();
        cb.push_back(state_read_tiles);
    };
    const uint32_t ahead = (GDN_S2_IN_S0 && items > GDN_DEPTH_IN) ? GDN_DEPTH_IN : items;
    for (uint32_t item = 0; item < ahead; ++item) {
        prefetch_state(item);
    }

    // The items' read-outs o (4 bf16 tiles each per token, only the item's lane row valid) are merged row by row into
    // one set of tiles per token (cb_om, cb_om2) for the gated norms, which the compute then runs once per core and
    // token for all lanes.
    CircularBuffer om(cb_om), om2(cb_om2);
    om.reserve_back(head_tiles);
    om2.reserve_back(head_tiles);
    const uint32_t om_l1 = om.get_write_ptr(), om2_l1 = om2.get_write_ptr();

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(items_arg0 + 2 * item);
        const uint32_t head = get_arg_val<uint32_t>(items_arg0 + 2 * item + 1);
        const uint32_t slot =
            sel_words[lane] & 1u;  // the slot domain is {0, 1}: an unmasked word would address another head's pages

        for (uint32_t stage = 0; stage < 2; ++stage) {
            // the new state of this stage first (the compute hands it over right after packing it: S1 = row A's, S2 =
            // row B's)
            CircularBuffer outs(stage ? cb_outs2 : cb_outs);
            outs.wait_front(state_write_tiles);
            const uint32_t dst_slot = stage ? 1 - slot : slot;
            for (uint32_t c = 0; c < state_write_tiles * fp32_tile_bytes / state_chunk; ++c) {
                noc.async_write(
                    outs,
                    state,
                    state_chunk,
                    {.offset_bytes = c * state_chunk},
                    {.page_id = item_page(lane, head, dst_slot, rows) + c * (state_chunk / fp32_tile_bytes)});
            }
            // then this stage's token's read-out row of the lane (merged into the core's tile set)
            CircularBuffer osend(stage ? cb_osend2 : cb_osend);
            osend.wait_front(head_tiles);
            {
                const uint32_t send_l1 = osend.get_read_ptr();
                const uint32_t dst_l1 = stage ? om2_l1 : om_l1;
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                for (uint32_t c = 0; c < head_tiles; ++c) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t offset = c * bf16_tile_bytes + row_offset + half * face_bytes;
                        CoreLocalMem<volatile uint32_t> src(send_l1 + offset), dst(dst_l1 + offset);
                        for (uint32_t w = 0; w < half_row_bytes / 4; ++w) {
                            dst[w] = src[w];
                        }
                    }
                }
            }
            osend.pop_front(head_tiles);
            noc.async_write_barrier();
            outs.pop_front(state_write_tiles);
        }
        if (item + 1 == items) {
            om.push_back(head_tiles);
            om2.push_back(head_tiles);
        }
        if constexpr (GDN_S2_IN_S0) {
            // S2 of this item is written out (barrier and pop above); the compute pops the item's S0 pages after its
            // last read of S2, so this reserve waits for exactly that
            if (item + GDN_DEPTH_IN < items) {
                prefetch_state(item + GDN_DEPTH_IN);
            }
        }
    }
    // the gated outputs of all the core's lanes, row A then row B (one gated norm per core and token)
    for (uint32_t token = 0; token < 2; ++token) {
        CircularBuffer outg(token ? cb_outg2 : cb_outg);
        outg.wait_front(head_tiles);
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(items_arg0 + 2 * item);
            const uint32_t head = get_arg_val<uint32_t>(items_arg0 + 2 * item + 1);
            for (uint32_t c = 0; c < head_tiles; ++c) {
                const uint32_t page = head * head_tiles + c;
                const uint32_t tile_offset = c * bf16_tile_bytes;
                // the lane's tile row: its left 16 columns at row_offset, the right 16 one face further
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                for (uint32_t half = 0; half < 2; ++half) {
                    if (token == 0) {
                        noc.async_write(
                            outg,
                            out_a,
                            half_row_bytes,
                            {.offset_bytes = tile_offset + row_offset + half * face_bytes},
                            {.page_id = page, .offset_bytes = row_offset + half * face_bytes});
                    } else {
                        noc.async_write(
                            outg,
                            out_b,
                            half_row_bytes,
                            {.offset_bytes = tile_offset + row_offset + half * face_bytes},
                            {.page_id = page, .offset_bytes = row_offset + half * face_bytes});
                    }
                }
            }
        }
        noc.async_write_barrier();
        outg.pop_front(head_tiles);
    }
}
