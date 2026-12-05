// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_step2 reader (NCRISC): the serial 2-row GDN step (WP1, b2-gdn/WP1_DESIGN.md).  Derived from
// gdn_step/kernels/reader.cpp (the P3 configuration only: conv ahead, early l2, row-0 taps, chunked head-major state).
//
// Per core: one head, `items` lanes.  Row A = the committed token (projection projA), row B = the draft (projB).
//   * once per core (item 0): the head's conv inputs of row A (projA tile, the three canonical ring slots R0..R2, the
//   four taps),
//     then row B's projection tiles (cb_p2; its conv window [R1, R2, A, B] reuses the slots and taps in L1), the staged
//     copies of both q/k/v rows (SA <- projA, SB <- projB: whole tile pages, one core per tile, exactly the gdn_step
//     "newest slot" write), the a/b rows of both tokens' own lanes, dt_bias / -exp(A), the z rows of both tokens, the
//     norm weights;
//   * per item: decay/beta of row A and of row B (full tiles from the compute's all-lane gate tiles), the lane mask,
//   the tail
//     (SPLIT) tiles of the item's state S0 from state slot sel[lane] (all items at once, at item 0);
//   * the tail (OUT_SPLIT) tiles of S1 (slot sel[lane]) and S2 (slot 1 - sel[lane]) as the compute hands them over.
// The ring and `sel` are NOT written here: sel / ring fix-up are separate ops after the verify.  `sel` (uint32
// row-major, one page of >= rows words) is only READ, into this RISC's own scratch (cb_selr), before anything else.
//
// Compile-time args: 0 rows; then TensorAccessorArgs of projA, projB, R0, R1, R2, tap0..tap3, dtna, norm, state, SA,
// SB, sel. Runtime args: 0 projA, 1 projB, 2-4 R0..R2, 5-8 taps, 9 dtna, 10 norm, 11 state, 12 SA, 13 SB, 14 sel
// addresses, 15 ring page base (tile pages of R0..R2, SA, SB are offset by this: layer slice of a stacked ring), 16
// items, 17 write_flags, then (lane, head) pairs. Tile ids: q 4(h/g)+c, k K0+4(h/g)+c, v V0+4h+c, z Z0+4h+c, a A, b
// A+1, as in gdn_step.  State item (head, slot, lane) at tile ((head * 2 * rows + slot * rows + lane) * 16): the state
// tensor is [HEADS, 2 * rows, 128, 128] head-major, two slots.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_stateb = 20;
constexpr uint32_t cb_mask = 8, cb_scaler = 9, cb_beta = 18, cb_decay = 19, cb_gall = 29;
constexpr uint32_t cb_outsb = 33, cb_outs2b = 39;
constexpr uint32_t cb_p2 = 40, cb_z2 = 45, cb_ab2 = 46, cb_gall2 = 47, cb_decay2 = 48, cb_beta2 = 49, cb_selr = 53;
#if !defined(GDN_VALUE_HEADS) || !defined(GDN_QK_HEADS)
#error "gdn_step2 reader needs -DGDN_VALUE_HEADS and -DGDN_QK_HEADS"
#endif
#if !defined(GDN_STATE_CHUNK) || !defined(GDN_CONV_AHEAD)
#error "gdn_step2 reader needs -DGDN_STATE_CHUNK and -DGDN_CONV_AHEAD (>= 1)"
#endif
#ifndef GDN_STATE_SPLIT_TILES
#define GDN_STATE_SPLIT_TILES 0
#endif
#ifndef GDN_OUT_SPLIT_TILES
#define GDN_OUT_SPLIT_TILES 0
#endif
constexpr uint32_t value_heads = GDN_VALUE_HEADS, qk_heads = GDN_QK_HEADS, head_tiles = 4, qkv_tiles = 12,
                   head_state_tiles = 16;
static_assert(value_heads % qk_heads == 0, "value heads must be a multiple of the q/k heads");
static_assert(GDN_CONV_AHEAD >= 1 && GDN_CONV_AHEAD <= 4, "conv ahead 1..4");
constexpr uint32_t gqa = value_heads / qk_heads;
constexpr uint32_t k_tile0 = qk_heads * head_tiles, v_tile0 = 2 * k_tile0, z_tile0 = v_tile0 + value_heads * head_tiles,
                   a_tile = z_tile0 + value_heads * head_tiles, b_tile = a_tile + 1;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_elements = 256, face_bytes = 512,
                   half_row_bytes = 32;
constexpr uint32_t state_chunk = GDN_STATE_CHUNK;
constexpr uint32_t split_tiles = GDN_STATE_SPLIT_TILES, out_split = GDN_OUT_SPLIT_TILES;
static_assert(
    state_chunk != 0 && state_chunk % fp32_tile_bytes == 0,
    "chunked state: a chunk is a whole number of tiles (the page arithmetic divides by the tile)");
static_assert(
    (split_tiles * fp32_tile_bytes) % state_chunk == 0 && (out_split * fp32_tile_bytes) % state_chunk == 0, "");
constexpr NocOptions conv_opts = NocOptions::TXN_ID;

// the state item's first tile page: (head, slot, lane) of the [HEADS, 2 * rows, ...] head-major state, 16 tiles per
// item
constexpr uint32_t item_page(uint32_t lane, uint32_t head, uint32_t slot, uint32_t rows) {
    return (head * 2 * rows + slot * rows + lane) * head_state_tiles;
}

constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * face_elements + (row & 15) * 16 + (col & 15);
}

// Reserves `count` pages of `cb` and reads page page_ids[t] of `tensor` into page t; the caller barriers and pushes.
template <typename Accessor>
void read_pages(uint32_t cb_id, const Accessor& tensor, const uint32_t* page_ids, uint32_t count, uint32_t page_bytes) {
    const Noc noc;
    CircularBuffer cb(cb_id);
    cb.reserve_back(count);
    for (uint32_t t = 0; t < count; ++t) {
        noc.async_read(
            tensor, cb, tensor.get_aligned_page_size(), {.page_id = page_ids[t]}, {.offset_bytes = t * page_bytes});
    }
}

void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    CoreLocalMem<volatile uint32_t> dst(l1_addr);
    for (uint32_t k = 0; k < words; ++k) {
        dst[k] = value;
    }
}

// The L1 bases of the head's conv inputs: P, S and T reserved for the whole kernel (12 tiles; 3 x 12; 4 x 12).
struct ConvInputs {
    uint32_t projected;  // cb_p: the 12 projection q/k/v tiles of row A
    uint32_t slots;      // cb_s: the three canonical ring slots per tile, tile-major
    uint32_t taps;       // cb_t: four taps per tile, tile-major
};

// Issues (without a barrier) tile `tile`'s conv input group: page `page` of projA, page `ring_base + page` of the three
// ring slots, page `page` of the four taps (row 0 of each tap tile only, two 32 B reads).
template <
    typename Projected,
    typename Slot0,
    typename Slot1,
    typename Slot2,
    typename Tap0,
    typename Tap1,
    typename Tap2,
    typename Tap3>
void read_conv_group(
    uint32_t page,
    uint32_t ring_page,
    uint32_t tile,
    const ConvInputs& conv_l1,
    const Projected& projected,
    const Slot0& slot0,
    const Slot1& slot1,
    const Slot2& slot2,
    const Tap0& tap0,
    const Tap1& tap1,
    const Tap2& tap2,
    const Tap3& tap3,
    uint32_t trid) {
    const Noc noc;
    const CoreLocalMem<uint32_t> projected_l1(conv_l1.projected), slots_l1(conv_l1.slots), taps_l1(conv_l1.taps);
    noc.async_read<conv_opts>(
        projected,
        projected_l1,
        projected.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = tile * bf16_tile_bytes},
        {.trid = trid});
    noc.async_read<conv_opts>(
        slot0,
        slots_l1,
        slot0.get_aligned_page_size(),
        {.page_id = ring_page},
        {.offset_bytes = (3 * tile + 0) * bf16_tile_bytes},
        {.trid = trid});
    noc.async_read<conv_opts>(
        slot1,
        slots_l1,
        slot1.get_aligned_page_size(),
        {.page_id = ring_page},
        {.offset_bytes = (3 * tile + 1) * bf16_tile_bytes},
        {.trid = trid});
    noc.async_read<conv_opts>(
        slot2,
        slots_l1,
        slot2.get_aligned_page_size(),
        {.page_id = ring_page},
        {.offset_bytes = (3 * tile + 2) * bf16_tile_bytes},
        {.trid = trid});
    const auto issue_row = [&](const auto& tap, uint32_t index) {
        for (uint32_t face = 0; face < 2; ++face) {
            noc.async_read<conv_opts>(
                tap,
                taps_l1,
                half_row_bytes,
                {.page_id = page, .offset_bytes = face * face_bytes},
                {.offset_bytes = (4 * tile + index) * bf16_tile_bytes + face * face_bytes},
                {.trid = trid});
        }
    };
    issue_row(tap0, 0);
    issue_row(tap1, 1);
    issue_row(tap2, 2);
    issue_row(tap3, 3);
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t projected_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t projected_b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap3_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t dtna_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t norm_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t stage_a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t stage_b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sel_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ring_base = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    // bit 0: this core writes its head's v tiles into the staging rows, bit 1: also the q/k tiles (one core per tile)
    const uint32_t write_flags = get_arg_val<uint32_t>(arg++);

    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto projected_args = TensorAccessorArgs<1>();
    constexpr auto projected_b_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto slot0_args = TensorAccessorArgs<projected_b_args.next_compile_time_args_offset()>();
    constexpr auto slot1_args = TensorAccessorArgs<slot0_args.next_compile_time_args_offset()>();
    constexpr auto slot2_args = TensorAccessorArgs<slot1_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<slot2_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto stage_a_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto stage_b_args = TensorAccessorArgs<stage_a_args.next_compile_time_args_offset()>();
    constexpr auto sel_args = TensorAccessorArgs<stage_b_args.next_compile_time_args_offset()>();

    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto projected_b = TensorAccessor(projected_b_args, projected_b_addr);
    const auto slot0 = TensorAccessor(slot0_args, slot0_addr);
    const auto slot1 = TensorAccessor(slot1_args, slot1_addr);
    const auto slot2 = TensorAccessor(slot2_args, slot2_addr);
    const auto tap0 = TensorAccessor(tap0_args, tap0_addr);
    const auto tap1 = TensorAccessor(tap1_args, tap1_addr);
    const auto tap2 = TensorAccessor(tap2_args, tap2_addr);
    const auto tap3 = TensorAccessor(tap3_args, tap3_addr);
    const auto dtna = TensorAccessor(dtna_args, dtna_addr);
    const auto norm = TensorAccessor(norm_args, norm_addr);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto stage_a = TensorAccessor(stage_a_args, stage_a_addr);
    const auto stage_b = TensorAccessor(stage_b_args, stage_b_addr);
    const auto sel_tensor = TensorAccessor(sel_args, sel_addr);

    const Noc noc;
    const uint32_t arg_items0 = arg;  // the (lane, head) pairs

    // this RISC's own copy of the per-lane slot select (read only; the writer RISC reads its own): the state slot S0
    // comes from
    uint32_t sel_l1;
    {
        CircularBuffer selcb(cb_selr);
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

    // reduce scalers (fp32, whole tiles): 1.0 for sums, 1/128 for means; pushed while the first conv groups are in
    // flight
    auto push_scalers = [&]() {
        CircularBuffer(cb_scaler).reserve_back(2);
        const uint32_t scaler_l1 = CircularBuffer(cb_scaler).get_write_ptr();
        fill_words(scaler_l1, fp32_tile_bytes / 4, 0x3F800000u);
        fill_words(scaler_l1 + fp32_tile_bytes, fp32_tile_bytes / 4, 0x3C000000u);
        CircularBuffer(cb_scaler).push_back(2);
    };
    // a/b of every lane (both tokens) and the head's dt_bias / -exp(A) tiles, once per core: the compute turns them
    // into the decay and beta of all lanes at once per token (cb_gall / cb_gall2); the item loop copies the item's lane
    // out of them.
    auto read_gate_inputs = [&]() {
        const uint32_t core_head = items ? get_arg_val<uint32_t>(arg_items0 + 1) : 0;
        // a and b: only the rows (32 B, columns 0-15 hold the heads) of this core's lanes; the other rows are zero
        for (uint32_t token = 0; token < 2; ++token) {
            CircularBuffer ab(token ? cb_ab2 : cb_ab);
            ab.reserve_back(2);
            const uint32_t ab_l1 = ab.get_write_ptr();
            fill_words(ab_l1, 2 * bf16_tile_bytes / 4, 0);
            for (uint32_t i = 0; i < items; ++i) {
                const uint32_t lane = get_arg_val<uint32_t>(arg_items0 + 2 * i);
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                for (uint32_t tile = 0; tile < 2; ++tile) {
                    if (token == 0) {
                        noc.async_read(
                            projected,
                            CoreLocalMem<uint32_t>(ab_l1),
                            half_row_bytes,
                            {.page_id = a_tile + tile, .offset_bytes = row_offset},
                            {.offset_bytes = tile * bf16_tile_bytes + row_offset});
                    } else {
                        noc.async_read(
                            projected_b,
                            CoreLocalMem<uint32_t>(ab_l1),
                            half_row_bytes,
                            {.page_id = a_tile + tile, .offset_bytes = row_offset},
                            {.offset_bytes = tile * bf16_tile_bytes + row_offset});
                    }
                }
            }
        }
        const uint32_t dtna_pages[2] = {core_head, value_heads + core_head};
        read_pages(cb_dtna, dtna, dtna_pages, 2, fp32_tile_bytes);
        noc.async_read_barrier();
        CircularBuffer(cb_ab).push_back(2);
        CircularBuffer(cb_ab2).push_back(2);
        CircularBuffer(cb_dtna).push_back(2);  // popped once, after the gates of both tokens
    };

    // the tail tiles of item `j`'s new states: S1 -> slot sel, S2 -> slot 1 - sel, in the order the compute hands them
    // over
    auto drain_tails = [&](uint32_t j) {
        if constexpr (out_split) {
            const uint32_t lane = get_arg_val<uint32_t>(arg_items0 + 2 * j);
            const uint32_t head = get_arg_val<uint32_t>(arg_items0 + 2 * j + 1);
            const uint32_t slot =
                sel_words[lane] & 1u;  // the slot domain is {0, 1}: an unmasked word would address another head's pages
            constexpr uint32_t first = head_state_tiles - out_split;
            for (uint32_t stage = 0; stage < 2; ++stage) {
                CircularBuffer outsb(stage ? cb_outs2b : cb_outsb);
                outsb.wait_front(out_split);
                const uint32_t dst_slot = stage ? 1 - slot : slot;
                for (uint32_t c = 0; c < out_split * fp32_tile_bytes / state_chunk; ++c) {
                    noc.async_write(
                        outsb,
                        state,
                        state_chunk,
                        {.offset_bytes = c * state_chunk},
                        {.page_id =
                             item_page(lane, head, dst_slot, rows) + first + c * (state_chunk / fp32_tile_bytes)});
                }
                noc.async_write_barrier();
                outsb.pop_front(out_split);
            }
        }
    };

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t qk_head = head / gqa;

        uint32_t qkv_pages[qkv_tiles];
        for (uint32_t c = 0; c < head_tiles; ++c) {
            qkv_pages[c] = qk_head * head_tiles + c;
            qkv_pages[head_tiles + c] = k_tile0 + qk_head * head_tiles + c;
            qkv_pages[2 * head_tiles + c] = v_tile0 + head * head_tiles + c;
        }
        // The core's items share one head, so the head's conv inputs are read once (first item) and the compute keeps
        // the conv'd q/k/v tiles of both tokens for all its lanes (see compute.cpp).
        if (item == 0) {
            // The conv inputs go out per output tile t (P[t], the three slots' tile t at cb_s 3t.., the four taps' tile
            // t at cb_t 4t..) with GDN_CONV_AHEAD groups in flight (transaction ids), so the conv starts after one
            // group.  The L1 bases are taken once: the per-tile pushes below move the CBs' write pointers.
            CircularBuffer(cb_p).reserve_back(qkv_tiles);
            CircularBuffer(cb_s).reserve_back(3 * qkv_tiles);
            CircularBuffer(cb_t).reserve_back(4 * qkv_tiles);
            const ConvInputs conv_l1 = {
                .projected = CircularBuffer(cb_p).get_write_ptr(),
                .slots = CircularBuffer(cb_s).get_write_ptr(),
                .taps = CircularBuffer(cb_t).get_write_ptr()};
            for (uint32_t g = 0; g < GDN_CONV_AHEAD; ++g) {
                read_conv_group(
                    qkv_pages[g],
                    ring_base + qkv_pages[g],
                    g,
                    conv_l1,
                    projected,
                    slot0,
                    slot1,
                    slot2,
                    tap0,
                    tap1,
                    tap2,
                    tap3,
                    1 + g);
            }
            push_scalers();  // while the first groups are in flight
            for (uint32_t t = 0; t < qkv_tiles; ++t) {
                // group t's reads (trid 1 + t % AHEAD) landed; its trid is free for group t + AHEAD
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + t % GDN_CONV_AHEAD});
                if (t + GDN_CONV_AHEAD < qkv_tiles) {
                    read_conv_group(
                        qkv_pages[t + GDN_CONV_AHEAD],
                        ring_base + qkv_pages[t + GDN_CONV_AHEAD],
                        t + GDN_CONV_AHEAD,
                        conv_l1,
                        projected,
                        slot0,
                        slot1,
                        slot2,
                        tap0,
                        tap1,
                        tap2,
                        tap3,
                        1 + t % GDN_CONV_AHEAD);
                }
                if (write_flags & (t < 2 * head_tiles ? 2u : 1u)) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(conv_l1.projected),
                        stage_a,
                        stage_a.get_aligned_page_size(),
                        {.offset_bytes = t * bf16_tile_bytes},
                        {.page_id = ring_base + qkv_pages[t]});
                }
                CircularBuffer(cb_p).push_back(1);
                CircularBuffer(cb_s).push_back(3);
                CircularBuffer(cb_t).push_back(4);
            }
            noc_async_read_set_trid(0, noc_index);  // the tag is sticky: later reads are untagged again

            // row B's projection tiles (its conv window [R1, R2, A, B] takes R1, R2, A and the taps from the groups
            // above)
            {
                CircularBuffer(cb_p2).reserve_back(qkv_tiles);
                const uint32_t p2_l1 = CircularBuffer(cb_p2).get_write_ptr();
                for (uint32_t t = 0; t < qkv_tiles; ++t) {
                    noc.async_read(
                        projected_b,
                        CoreLocalMem<uint32_t>(p2_l1),
                        projected_b.get_aligned_page_size(),
                        {.page_id = qkv_pages[t]},
                        {.offset_bytes = t * bf16_tile_bytes});
                }
                noc.async_read_barrier();
                for (uint32_t t = 0; t < qkv_tiles; ++t) {
                    if (write_flags & (t < 2 * head_tiles ? 2u : 1u)) {
                        noc.async_write(
                            CoreLocalMem<uint32_t>(p2_l1),
                            stage_b,
                            stage_b.get_aligned_page_size(),
                            {.offset_bytes = t * bf16_tile_bytes},
                            {.page_id = ring_base + qkv_pages[t]});
                    }
                }
                CircularBuffer(cb_p2).push_back(qkv_tiles);
            }
            read_gate_inputs();
            if constexpr (split_tiles) {
                // every item's tail tiles of S0 at once (they all fit: items <= DEPTH_IN, nothing else waits on them),
                // so the compute finds them next to the writer RISC's part; slot = sel[lane]
                constexpr uint32_t first = head_state_tiles - split_tiles;
                const uint32_t base = CircularBuffer(cb_stateb).get_write_ptr();
                CircularBuffer(cb_stateb).reserve_back(items * split_tiles);
                for (uint32_t i = 0; i < items; ++i) {
                    const uint32_t item_lane = get_arg_val<uint32_t>(arg_items0 + 2 * i);
                    const uint32_t item_head = get_arg_val<uint32_t>(arg_items0 + 2 * i + 1);
                    const uint32_t slot = sel_words[item_lane] & 1u;
                    for (uint32_t c = 0; c < split_tiles * fp32_tile_bytes / state_chunk; ++c) {
                        noc.async_read(
                            state,
                            CoreLocalMem<uint32_t>(base + i * split_tiles * fp32_tile_bytes),
                            state_chunk,
                            {.page_id = item_page(item_lane, item_head, slot, rows) + first +
                                        c * (state_chunk / fp32_tile_bytes)},
                            {.offset_bytes = c * state_chunk});
                    }
                }
                noc.async_read_barrier();
                CircularBuffer(cb_stateb).push_back(items * split_tiles);
            }
        }

        {
            // the item's decay and beta of both tokens: element (lane, head) of the compute's all-lane gate tiles -> a
            // full tile each
            CircularBuffer gall(cb_gall), gall2(cb_gall2);
            if (item == 0) {
                gall.wait_front(2);
                gall2.wait_front(2);
            }
            for (uint32_t token = 0; token < 2; ++token) {
                const uint32_t gall_l1 = token ? gall2.get_read_ptr() : gall.get_read_ptr();
                CoreLocalMem<volatile uint32_t> decay_elements(gall_l1), beta_elements(gall_l1 + fp32_tile_bytes);
                const uint32_t lane_element = face_element(lane, head);
                const uint32_t decay_bits = decay_elements[lane_element], beta_bits = beta_elements[lane_element];
                CircularBuffer decay(token ? cb_decay2 : cb_decay), beta(token ? cb_beta2 : cb_beta);
                decay.reserve_back(1);
                fill_words(decay.get_write_ptr(), fp32_tile_bytes / 4, decay_bits);
                decay.push_back(1);
                beta.reserve_back(1);
                fill_words(beta.get_write_ptr(), fp32_tile_bytes / 4, beta_bits);
                beta.push_back(1);
            }
            if (item + 1 == items) {
                gall.pop_front(2);
                gall2.pop_front(2);
            }
        }

        CircularBuffer(cb_mask).reserve_back(1);
        {
            const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
            fill_words(mask_l1, bf16_tile_bytes / 4, 0);
            CoreLocalMem<volatile uint16_t> elements(mask_l1);
            const uint32_t left = face_element(lane, 0);
            for (uint32_t c = 0; c < 16; ++c) {
                elements[left + c] = 0x3F80;
                elements[left + face_elements + c] = 0x3F80;
            }
        }
        CircularBuffer(cb_mask).push_back(1);

        if (item == 0) {
            // z of both tokens: the rows of this core's lanes only (the gated norm runs once per core and token for all
            // of them)
            uint32_t z_pages[head_tiles];
            for (uint32_t c = 0; c < head_tiles; ++c) {
                z_pages[c] = z_tile0 + head * head_tiles + c;
            }
            for (uint32_t token = 0; token < 2; ++token) {
                CircularBuffer z(token ? cb_z2 : cb_z);
                z.reserve_back(head_tiles);
                const uint32_t z_l1 = z.get_write_ptr();
                for (uint32_t i = 0; i < items; ++i) {
                    const uint32_t z_lane = get_arg_val<uint32_t>(arg_items0 + 2 * i);
                    const uint32_t row_offset = ((z_lane >> 4) * 2) * face_bytes + (z_lane & 15) * half_row_bytes;
                    for (uint32_t c = 0; c < head_tiles; ++c) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            if (token == 0) {
                                noc.async_read(
                                    projected,
                                    CoreLocalMem<uint32_t>(z_l1),
                                    half_row_bytes,
                                    {.page_id = z_pages[c], .offset_bytes = row_offset + half * face_bytes},
                                    {.offset_bytes = c * bf16_tile_bytes + row_offset + half * face_bytes});
                            } else {
                                noc.async_read(
                                    projected_b,
                                    CoreLocalMem<uint32_t>(z_l1),
                                    half_row_bytes,
                                    {.page_id = z_pages[c], .offset_bytes = row_offset + half * face_bytes},
                                    {.offset_bytes = c * bf16_tile_bytes + row_offset + half * face_bytes});
                            }
                        }
                    }
                }
            }
            // the norm weights (needed by the gated norms at the very end only)
            const uint32_t norm_pages[head_tiles] = {0, 1, 2, 3};
            read_pages(cb_w, norm, norm_pages, head_tiles, bf16_tile_bytes);
            noc.async_read_barrier();
            CircularBuffer(cb_z).push_back(head_tiles);
            CircularBuffer(cb_z2).push_back(head_tiles);
            CircularBuffer(cb_w).push_back(head_tiles);
        }

        // the previous item's tail tiles, after this item's scalars are queued for the compute (see WP1_DESIGN.md,
        // deadlock section)
        if (item > 0) {
            drain_tails(item - 1);
        }
    }
    if (items > 0) {
        drain_tails(items - 1);
    }
    noc.async_write_barrier();
}
