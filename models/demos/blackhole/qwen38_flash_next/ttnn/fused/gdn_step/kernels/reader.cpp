// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head, block) item: first the inputs that do not depend on this token's projection (the older ring slots,
// row 0 of the taps, dt_bias / neg_exp_A, the state slice), then (after in_ready inside a fused program) the a/b tiles
// and the conv inputs (the projection's tiles, the three older conv ring slots' tiles, row 0 of the four
// taps' tiles; tile-major: cb_s holds tile t's three slots at 3t.., cb_t its four taps at 4t..) of the item's own q/k
// tile (share_qk; if any) or of all eight q/k tiles, then of its v block; the item's z block, its state tiles (key-row
// tile major) and the lane's row mask; writes its conv tiles' projection pages into the newest ring slot
// (gdn_step.writes_newest). Tile ids: q 4(h/3)+c,
// k 16+4(h/3)+c, v 32+4h+c, z 80+4h+c, a 128, b 129 (one tile row of the [1,1,rows,4160] projection); state
// ((lane*12+h)*16 + 4kt + block*block_tiles + c).
// Compile-time args: 0 rows, 1 block_tiles (state column tiles per item: 4 whole head, 1 one of four blocks),
// 2 share_qk; then TensorAccessorArgs of projected, slot0, slot1, slot2, tap0..tap3, dtna, norm, state, newest.
// Runtime args: 0 projected, 1-3 slots, 4-7 taps, 8 dtna, 9 norm, 10 state, 11 newest addresses, 12 items, then per
// item (lane, head, block, own q/k tile 0..7 or 8 = none).  Named compile-time arg in_ready_semaphore: inside a fused
// half program, the program semaphore that reaches 1 when the projection is complete (0xFF: none, the standalone
// program); ready_semaphore / ready_x / ready_y: +1 there at start (the half program's multicast handshake; 0xFF:
// none).

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "scalar_math.h"
#include "unit_stamps.h"

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_gs = 18;
constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
constexpr uint32_t value_heads = 12, head_tiles = 4, head_state_tiles = 16;
constexpr uint32_t share_qk = get_compile_time_arg_val(2);
// slice_state: the state is in the SFPU slice order (gdn_sfpu_rows.to_sfpu_layout), item (lane, head, block) = four
// contiguous 4 KB pages from ((lane * 12 + head) * 4 + block) * 4
constexpr uint32_t slice_state = get_named_compile_time_arg_val("slice_state");
// slice_state == 2 (row tail): z and the norm weight's item columns go to cb_zw in SFPU lane order (fp32, page 0 = z,
// page 1 = w; lane (rho, e) = column 8 rho + e at word 16 rho + 2 e); cb_z / cb_w are then only this kernel's landing
// area (never pushed)
constexpr bool row_tail = slice_state == 2;
constexpr uint32_t cb_zw = 17;
constexpr uint32_t max_conv_tiles = share_qk ? 1 + block_tiles : 2 * head_tiles + block_tiles;
constexpr uint32_t no_qk_tile = 8;
constexpr uint32_t block_state_tiles = head_tiles * block_tiles;  // state tiles per item
constexpr uint32_t k_tile0 = 16, v_tile0 = 32, z_tile0 = 80, a_tile = 128, b_tile = 129;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_elements = 256, face_bytes = 512;
// Row 0 of a tap tile: the head of faces 0 and 1, read at the DRAM alignment.
constexpr uint32_t tap_row_bytes = 64;
static_assert(block_tiles == head_tiles || block_tiles == 1, "a whole head or one of four column blocks");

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

// Row 0 of tap page `page` (the conv broadcasts it); the tile's other rows are never read.
template <typename Accessor>
void read_tap_row(const Accessor& tap, uint32_t page, uint32_t l1_tile) {
    const Noc noc;
    for (uint32_t face = 0; face < 2; ++face) {
        noc.async_read(
            tap,
            CoreLocalMem<uint32_t>(l1_tile + face * face_bytes),
            tap_row_bytes,
            {.page_id = page, .offset_bytes = face * face_bytes},
            {});
    }
}

// The L1 bases of an item's conv inputs: P, S and T reserved for the whole item.
struct ConvInputs {
    uint32_t projected;  // cb_p: the projection q/k/v tiles
    uint32_t slots;      // cb_s: three older ring slots per tile, tile-major
    uint32_t taps;       // cb_t: four taps per tile, tile-major
};

// Issues (without a barrier) tile `tile`'s ring inputs: page `page` of the three older ring slots and row 0 of the
// four taps. They do not depend on this token's projection, so they go out before the projection is complete.
template <typename Slot0, typename Slot1, typename Slot2, typename Tap0, typename Tap1, typename Tap2, typename Tap3>
void read_ring_group(
    uint32_t page,
    uint32_t tile,
    const ConvInputs& conv_l1,
    const Slot0& slot0,
    const Slot1& slot1,
    const Slot2& slot2,
    const Tap0& tap0,
    const Tap1& tap1,
    const Tap2& tap2,
    const Tap3& tap3) {
    const Noc noc;
    const CoreLocalMem<uint32_t> slots_l1(conv_l1.slots);
    noc.async_read(
        slot0,
        slots_l1,
        slot0.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (3 * tile + 0) * bf16_tile_bytes});
    noc.async_read(
        slot1,
        slots_l1,
        slot1.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (3 * tile + 1) * bf16_tile_bytes});
    noc.async_read(
        slot2,
        slots_l1,
        slot2.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (3 * tile + 2) * bf16_tile_bytes});
    const uint32_t taps_l1_tile = conv_l1.taps + 4 * tile * bf16_tile_bytes;
    read_tap_row(tap0, page, taps_l1_tile + 0 * bf16_tile_bytes);
    read_tap_row(tap1, page, taps_l1_tile + 1 * bf16_tile_bytes);
    read_tap_row(tap2, page, taps_l1_tile + 2 * bf16_tile_bytes);
    read_tap_row(tap3, page, taps_l1_tile + 3 * bf16_tile_bytes);
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t projected_addr = get_arg_val<uint32_t>(arg++);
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
    const uint32_t newest_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);

    constexpr auto projected_args = TensorAccessorArgs<3>();
    constexpr auto slot0_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto slot1_args = TensorAccessorArgs<slot0_args.next_compile_time_args_offset()>();
    constexpr auto slot2_args = TensorAccessorArgs<slot1_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<slot2_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto newest_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

    const auto projected = TensorAccessor(projected_args, projected_addr);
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
    const auto newest = TensorAccessor(newest_args, newest_addr);

    const Noc noc;
    // stamps: start, inputs issued, projection ready, projection landed, gates pushed
    unit_stamps::Marks st;
    st.mark();
    constexpr uint32_t ready_semaphore = get_named_compile_time_arg_val("ready_semaphore");
    if constexpr (ready_semaphore != 0xFF) {
#if defined(HALFPROG_READY_STARTED)
        const uint32_t ready_addr = HALFPROG_READY_STARTED;  // the half program's global started count
#else
        const uint32_t ready_addr = get_semaphore(ready_semaphore);
#endif
        noc_semaphore_inc(
            get_noc_addr(
                get_named_compile_time_arg_val("ready_x"), get_named_compile_time_arg_val("ready_y"), ready_addr),
            1);
    }

    // the norm weight lands with the first item's gate inputs (one barrier)
    const uint32_t norm_pages[head_tiles] = {0, 1, 2, 3};
    read_pages(cb_w, norm, norm_pages, head_tiles, bf16_tile_bytes);

    constexpr uint32_t in_ready_semaphore = get_named_compile_time_arg_val("in_ready_semaphore");

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t block = get_arg_val<uint32_t>(arg++);
        const uint32_t own_qk = get_arg_val<uint32_t>(arg++);
        const uint32_t qk_head = head / 3;

        uint32_t conv_pages[max_conv_tiles];
        bool newest_tile[max_conv_tiles];
        uint32_t conv_tiles = 0;
        if constexpr (share_qk) {
            if (own_qk != no_qk_tile) {
                conv_pages[conv_tiles] =
                    (own_qk < head_tiles ? 0 : k_tile0 - head_tiles) + qk_head * head_tiles + own_qk;
                newest_tile[conv_tiles++] = lane == 0;
            }
        } else {
            for (uint32_t c = 0; c < head_tiles; ++c) {
                // q tile c by the key head's first value head, k tile c by its second, each by the block holding column
                // c
                const bool owner = lane == 0 && c / block_tiles == block;
                conv_pages[c] = qk_head * head_tiles + c;
                conv_pages[head_tiles + c] = k_tile0 + qk_head * head_tiles + c;
                newest_tile[c] = owner && head % 3 == 0;
                newest_tile[head_tiles + c] = owner && head % 3 == 1;
            }
            conv_tiles = 2 * head_tiles;
        }
        for (uint32_t c = 0; c < block_tiles; ++c) {
            conv_pages[conv_tiles] = v_tile0 + head * head_tiles + block * block_tiles + c;
            newest_tile[conv_tiles++] = lane == 0;
        }
        noc.async_write_barrier();  // the previous item's newest-slot writes have left the cb_p slot

        // inputs that do not depend on this token's projection: the ring slots, the taps, the gate constants and the
        // state slice; inside a fused half program they land while the projection runs
        CircularBuffer(cb_p).reserve_back(conv_tiles);
        CircularBuffer(cb_s).reserve_back(3 * conv_tiles);
        CircularBuffer(cb_t).reserve_back(4 * conv_tiles);
        const ConvInputs conv_l1 = {
            .projected = CircularBuffer(cb_p).get_write_ptr(),
            .slots = CircularBuffer(cb_s).get_write_ptr(),
            .taps = CircularBuffer(cb_t).get_write_ptr()};
        for (uint32_t t = 0; t < conv_tiles; ++t) {
            read_ring_group(conv_pages[t], t, conv_l1, slot0, slot1, slot2, tap0, tap1, tap2, tap3);
        }
        const uint32_t dtna_pages[2] = {head, value_heads + head};
        read_pages(cb_dtna, dtna, dtna_pages, 2, fp32_tile_bytes);
        uint32_t state_pages[block_state_tiles];
        for (uint32_t kt = 0; kt < head_tiles; ++kt) {
            for (uint32_t c = 0; c < block_tiles; ++c) {
                state_pages[kt * block_tiles + c] =
                    slice_state
                        ? ((lane * value_heads + head) * head_tiles + block) * head_tiles + kt
                        : (lane * value_heads + head) * head_state_tiles + kt * head_tiles + block * block_tiles + c;
            }
        }
        read_pages(cb_state, state, state_pages, block_state_tiles, fp32_tile_bytes);

        st.mark();
        if constexpr (in_ready_semaphore != 0xFF) {
            if (item == 0) {
                DeviceZoneScopedN("gdn-wait-proj");
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(in_ready_semaphore)), 1);
            }
        }
        st.mark();
        // this token's projection: a/b, the conv tiles' projection pages, the z block
        const uint32_t ab_pages[2] = {a_tile, b_tile};
        read_pages(cb_ab, projected, ab_pages, 2, bf16_tile_bytes);
        for (uint32_t t = 0; t < conv_tiles; ++t) {
            noc.async_read(
                projected,
                CoreLocalMem<uint32_t>(conv_l1.projected),
                projected.get_aligned_page_size(),
                {.page_id = conv_pages[t]},
                {.offset_bytes = t * bf16_tile_bytes});
        }
        uint32_t z_pages[block_tiles];
        for (uint32_t c = 0; c < block_tiles; ++c) {
            z_pages[c] = z_tile0 + head * head_tiles + block * block_tiles + c;
        }
        read_pages(cb_z, projected, z_pages, block_tiles, bf16_tile_bytes);
        {
            DeviceZoneScopedN("gdn-rd-conv");
            noc.async_read_barrier();
        }
        st.mark();
        if constexpr (row_tail) {
            CircularBuffer(cb_zw).reserve_back(2);
            CoreLocalMem<volatile uint32_t> zw(CircularBuffer(cb_zw).get_write_ptr());
            CoreLocalMem<volatile uint16_t> z_elements(CircularBuffer(cb_z).get_write_ptr());
            CoreLocalMem<volatile uint16_t> w_elements(CircularBuffer(cb_w).get_write_ptr() + block * bf16_tile_bytes);
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t word = 16 * (c >> 3) + 2 * (c & 7), element = face_element(0, c);
                zw[word] = uint32_t(z_elements[element]) << 16;
                zw[fp32_tile_bytes / 4 + word] = uint32_t(w_elements[element]) << 16;
            }
        }
        if (item == 0 && !row_tail) {
            CircularBuffer(cb_w).push_back(head_tiles);
        }
        CircularBuffer(cb_p).push_back(conv_tiles);
        CircularBuffer(cb_s).push_back(3 * conv_tiles);
        CircularBuffer(cb_t).push_back(4 * conv_tiles);
        if constexpr (row_tail) {
            CircularBuffer(cb_zw).push_back(2);
        } else {
            CircularBuffer(cb_z).push_back(block_tiles);
        }
        CircularBuffer(cb_state).push_back(block_state_tiles);
        for (uint32_t t = 0; t < conv_tiles; ++t) {
            if (newest_tile[t]) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(conv_l1.projected),
                    newest,
                    newest.get_aligned_page_size(),
                    {.offset_bytes = t * bf16_tile_bytes},
                    {.page_id = conv_pages[t]});
            }
        }
        {
            // the head's gates as two fp32 scalars (soft float: after the conv inputs are pushed, so the conv runs
            // meanwhile): beta = bf16(sigmoid(b)), decay = exp(neg_exp_A softplus(a + dt))
            const uint32_t ab_l1 = CircularBuffer(cb_ab).get_write_ptr();
            const uint32_t dtna_l1 = CircularBuffer(cb_dtna).get_write_ptr();
            CoreLocalMem<volatile uint16_t> a_elements(ab_l1);
            CoreLocalMem<volatile uint16_t> b_elements(ab_l1 + bf16_tile_bytes);
            const uint32_t lane_element = face_element(lane, head);
            const float a = gdn_scalar::from_bf16(a_elements[lane_element]);
            const float b = gdn_scalar::from_bf16(b_elements[lane_element]);
            const float dt = gdn_scalar::from_bits(CoreLocalMem<volatile uint32_t>(dtna_l1)[0]);
            const float neg_exp_a =
                gdn_scalar::from_bits(CoreLocalMem<volatile uint32_t>(dtna_l1 + fp32_tile_bytes)[0]);
            CircularBuffer(cb_gs).reserve_back(1);
            CoreLocalMem<volatile uint32_t> gates(CircularBuffer(cb_gs).get_write_ptr());
            if constexpr (row_tail) {
                // the raw inputs: the compute's SFPU takes the gates (soft float here cost several µs on the chain)
                gates[0] = a_elements[lane_element];
                gates[1] = b_elements[lane_element];
                gates[2] = CoreLocalMem<volatile uint32_t>(dtna_l1)[0];
                gates[3] = CoreLocalMem<volatile uint32_t>(dtna_l1 + fp32_tile_bytes)[0];
                if constexpr (get_named_compile_time_arg_val("soft_gates") != 0) {  // debug: the soft-float gates too
                    gates[4] = gdn_scalar::to_bits(gdn_scalar::round_bf16(gdn_scalar::sigmoid(b)));
                    gates[5] = gdn_scalar::to_bits(gdn_scalar::exp(neg_exp_a * gdn_scalar::softplus(a + dt)));
                }
            } else {
                gates[0] = gdn_scalar::to_bits(gdn_scalar::round_bf16(gdn_scalar::sigmoid(b)));
                gates[1] = gdn_scalar::to_bits(gdn_scalar::exp(neg_exp_a * gdn_scalar::softplus(a + dt)));
            }
            st.mark();
            st.leave();
            CircularBuffer(cb_gs).push_back(1);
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
    }
    if constexpr (row_tail) {
        // the row tail's new state drains here (the reader is idle by then), off the writer's chain to the gated row
        constexpr uint32_t cb_outs = 25;
        uint32_t arg2 = 13;  // the item quads again
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(arg2++);
            const uint32_t head = get_arg_val<uint32_t>(arg2++);
            const uint32_t block = get_arg_val<uint32_t>(arg2++);
            arg2++;
            CircularBuffer(cb_outs).wait_front(block_state_tiles);
            for (uint32_t kt = 0; kt < head_tiles; ++kt) {
                noc.async_write(
                    CircularBuffer(cb_outs),
                    state,
                    state.get_aligned_page_size(),
                    {.offset_bytes = kt * fp32_tile_bytes},
                    {.page_id = ((lane * value_heads + head) * head_tiles + block) * head_tiles + kt});
            }
            noc.async_write_barrier();
            CircularBuffer(cb_outs).pop_front(block_state_tiles);
        }
    }
    // A core with no items still issued the norm read above. Its responses must land before the kernel ends: the
    // next kernel on this core snapshots the NoC read counter at its start and would wait forever for them.
    noc.async_read_barrier();
    noc.async_write_barrier();
}
