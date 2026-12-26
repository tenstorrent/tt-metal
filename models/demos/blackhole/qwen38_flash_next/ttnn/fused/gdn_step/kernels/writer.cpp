// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head, block) item: with share_qk, the item's own q/k tile (if
// any) to its position of the key head's assembled q/k tiles (cb_qk, the same L1 address on every core) here and on
// the key head's eleven other cores, then cb_qk is pushed once all eight have landed (q/k semaphore); the item's new
// state tiles to the lane's state; the item's o tiles into the head's
// assembled o tiles (cb_orows, the same L1 address on every core) here and, with block_tiles = 1, on the head's three
// peer cores, synchronized by a semaphore, so each core runs the gated norm on identical tiles; then the item's gated
// tiles to the output (whole tiles when rows == 1, else only the lane's row of each tile).
// Compile-time args: 0 rows, 1 block_tiles (4 whole head, 1 one of four blocks), 2 share_qk; then TensorAccessorArgs
// of state and out.  Runtime args: 0 state, 1 out addresses, 2 items, then per item (lane, head, block, own q/k tile
// 0..7 or 8), the o peers' (noc x, noc y) and, with share_qk, the key head's eleven other cores' (noc x, noc y).
// Runtime args after the out address: the started and call-count global semaphore addresses (share_qk).
// Named compile-time args: o_semaphore / qk_semaphore (the two exchange counters); post_semaphore / post_x / post_y:
// inside a fused half program, +1 on that semaphore of core (post_x, post_y) after the last output write (0xFF: none).

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "scalar_math.h"
#include "unit_stamps.h"
#include "../../kernels/started.h"

namespace {
constexpr uint32_t cb_scaler = 9, cb_qk = 11, cb_part = 13, cb_opart = 15, cb_recv = 16, cb_qs = 19, cb_outs = 25;
constexpr uint32_t cb_outg = 26, cb_rs = 27, cb_orows = 29, cb_qkown = 30, cb_obf = 31;
// cb_recv (never pushed: a landing area at the same address on every unit core): 16 B slots, q/k partials at
// slot t (0..7), o partials at slot o_slot0 + block
constexpr uint32_t slot_bytes = 16, o_slot0 = 16;
constexpr uint32_t eps_bits = 0x358637BD;  // 1e-6f: l2 norm eps and RMS_NORM_EPS
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
constexpr uint32_t value_heads = 12, head_tiles = 4, head_state_tiles = 16;
constexpr uint32_t block_state_tiles = head_tiles * block_tiles;
constexpr uint32_t peers = head_tiles / block_tiles - 1;  // 0 for the whole-head item, 3 for one column block of four
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_bytes = 512, half_row_bytes = 32;
constexpr uint32_t share_qk = get_compile_time_arg_val(2);
constexpr uint32_t qk_tiles = 8, qk_group = 12, no_qk_tile = 8;
constexpr uint32_t slice_state = get_named_compile_time_arg_val("slice_state");  // state pages as the reader's
// slice_state == 2 (row tail): no o tiles to the peers (each item's gated norm needs only its own columns and the
// head's four o partial sums); o's partial = the sum of rows 0..3 of the compute's lane-order row sums; the gated row
// arrives in lane order (bf16) and goes to the output as row 0 of the item's tile (two 32 B halves)
constexpr bool row_tail = slice_state == 2;
// gated_box (row tail, one row; 0: none): the gated row goes packed (64 B per tile) to this L1 address on the post core
// (the fused half's RS core, which casts it from there) instead of to `out`
constexpr uint32_t gated_box = get_named_compile_time_arg_val("gated_box");
static_assert(gated_box == 0 || (row_tail && rows == 1), "the packed gated row is the row tail's, one row");
static_assert(block_tiles == head_tiles || block_tiles == 1, "a whole head or one of four column blocks");
}  // namespace

void kernel_main() {
    constexpr auto state_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    // the key head's other cores raise `started` once their kernels run: only then may this core write into their
    // CBs (a core may still be in the previous program, whose CBs share these addresses); kernels/started.h
    const uint32_t started_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t calls_addr = get_arg_val<uint32_t>(arg++);
    const fused_started::Started peers_started{started_addr, calls_addr};
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    // stamps: start, peers started, own q/k sent, q/k assembled, o ready, o partials in, gated ready, gated written
    unit_stamps::Marks st;
    st.mark();
    Semaphore<> exchange(get_named_compile_time_arg_val("o_semaphore"));
    Semaphore<> qk_arrivals(get_named_compile_time_arg_val("qk_semaphore"));
    const uint32_t recv = CircularBuffer(cb_recv).get_write_ptr();
    {
        // the reduce scaler (fp32, whole tile): 1.0 for the per-row sums of squares
        CircularBuffer(cb_scaler).reserve_back(1);
        CoreLocalMem<volatile uint32_t> words(CircularBuffer(cb_scaler).get_write_ptr());
        for (uint32_t k = 0; k < fp32_tile_bytes / 4; ++k) {
            words[k] = 0x3F800000u;
        }
        CircularBuffer(cb_scaler).push_back(1);
    }

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t block = get_arg_val<uint32_t>(arg++);
        const uint32_t own_qk = get_arg_val<uint32_t>(arg++);
        uint32_t peer_x[head_tiles], peer_y[head_tiles];
        for (uint32_t p = 0; p < peers; ++p) {
            peer_x[p] = get_arg_val<uint32_t>(arg++);
            peer_y[p] = get_arg_val<uint32_t>(arg++);
        }

        if constexpr (share_qk) {
            uint32_t group_x[qk_group - 1], group_y[qk_group - 1];
            for (uint32_t p = 0; p < qk_group - 1; ++p) {
                group_x[p] = get_arg_val<uint32_t>(arg++);
                group_y[p] = get_arg_val<uint32_t>(arg++);
            }
            for (uint32_t p = 0; p < qk_group - 1; ++p) {
                peers_started.raise(group_x[p], group_y[p]);
            }
            {
                DeviceZoneScopedN("gdn-wr-peers-ready");
                peers_started.begin_and_wait(qk_group - 1);
            }
            st.mark();
            CircularBuffer(cb_qk).reserve_back(qk_tiles);
            if (own_qk != no_qk_tile) {
                const uint32_t slot = CircularBuffer(cb_qk).get_write_ptr() + own_qk * bf16_tile_bytes;
                {
                    DeviceZoneScopedN("gdn-wr-wait-qk");
                    CircularBuffer(cb_qkown).wait_front(1);
                }
                const CoreLocalMem<uint32_t> tile(CircularBuffer(cb_qkown).get_read_ptr());
                // the tile's per-row sum of squares for the lane's row, from the compute, rides with the tile
                CircularBuffer(cb_part).wait_front(1);
                const uint32_t part = CircularBuffer(cb_part).get_read_ptr();
                CoreLocalMem<volatile uint32_t> part_words(part);
                part_words[0] = part_words[gdn_scalar::face_element(lane, 0)];
                const uint32_t part_slot = recv + own_qk * slot_bytes;
                noc.async_write(
                    tile,
                    UnicastEndpoint{},
                    bf16_tile_bytes,
                    {},
                    {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = slot});
                noc.async_write(
                    CoreLocalMem<uint32_t>(part),
                    UnicastEndpoint{},
                    slot_bytes,
                    {},
                    {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = part_slot});
                for (uint32_t p = 0; p < qk_group - 1; ++p) {
                    noc.async_write(
                        tile,
                        UnicastEndpoint{},
                        bf16_tile_bytes,
                        {},
                        {.noc_x = group_x[p], .noc_y = group_y[p], .addr = slot});
                    noc.async_write(
                        CoreLocalMem<uint32_t>(part),
                        UnicastEndpoint{},
                        slot_bytes,
                        {},
                        {.noc_x = group_x[p], .noc_y = group_y[p], .addr = part_slot});
                }
                noc.async_write_barrier();
                CircularBuffer(cb_qkown).pop_front(1);
                CircularBuffer(cb_part).pop_front(1);
                qk_arrivals.up(noc, my_x[noc_index], my_y[noc_index], 1);
                for (uint32_t p = 0; p < qk_group - 1; ++p) {
                    qk_arrivals.up(noc, group_x[p], group_y[p], 1);
                }
            }
            st.mark();
            {
                DeviceZoneScopedN("gdn-wr-xchg-qk");
                qk_arrivals.wait_min(qk_tiles);
            }
            qk_arrivals.set(0);
        } else {
            // the compute convolved all eight q/k tiles into cb_qkown: into cb_qk here; its q and k sums -> slots 0, 4
            st.mark();
            CircularBuffer(cb_qk).reserve_back(qk_tiles);
            CircularBuffer(cb_qkown).wait_front(qk_tiles);
            st.mark();
            CircularBuffer(cb_part).wait_front(qk_tiles);
            noc.async_write(
                CoreLocalMem<uint32_t>(CircularBuffer(cb_qkown).get_read_ptr()),
                UnicastEndpoint{},
                qk_tiles * bf16_tile_bytes,
                {},
                {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = CircularBuffer(cb_qk).get_write_ptr()});
            CoreLocalMem<volatile uint32_t> part_words(CircularBuffer(cb_part).get_read_ptr());
            CoreLocalMem<volatile uint32_t> slots(recv);
            for (uint32_t t = 0; t < qk_tiles; ++t) {
                slots[t * slot_bytes / 4] = part_words[t * fp32_tile_bytes / 4 + gdn_scalar::face_element(lane, 0)];
            }
            noc.async_write_barrier();
            CircularBuffer(cb_qkown).pop_front(qk_tiles);
            CircularBuffer(cb_part).pop_front(qk_tiles);
        }
        st.mark();
        {
            // the lane's reciprocal q and k norms from the eight per-tile sums in tile order: rk, rq * 128^-0.5
            DeviceZoneScopedN("gdn-wr-qk-norms");
            CoreLocalMem<volatile uint32_t> slots(recv);
            float sq = 0.0f, sk = 0.0f;
            for (uint32_t t = 0; t < head_tiles; ++t) {
                sq += gdn_scalar::from_bits(slots[t * slot_bytes / 4]);
                sk += gdn_scalar::from_bits(slots[(head_tiles + t) * slot_bytes / 4]);
            }
            const float eps = gdn_scalar::from_bits(eps_bits);
            CircularBuffer(cb_qs).reserve_back(1);
            CoreLocalMem<volatile uint32_t> norms(CircularBuffer(cb_qs).get_write_ptr());
            if constexpr (row_tail) {
                // the plain sums: the compute takes the rsqrts on the SFPU
                norms[0] = gdn_scalar::to_bits(sk);
                norms[1] = gdn_scalar::to_bits(sq);
            } else {
                norms[0] = gdn_scalar::to_bits(gdn_scalar::rsqrt(sk + eps));
                norms[1] = gdn_scalar::to_bits(gdn_scalar::rsqrt(sq + eps) * 0.08838834764f);
            }
            CircularBuffer(cb_qs).push_back(1);
        }
        CircularBuffer(cb_qk).push_back(qk_tiles);

        // the item's o tiles to its slot of cb_orows here and on the peers, then the exchange count
        if constexpr (!row_tail) {
            CircularBuffer(cb_orows).reserve_back(head_tiles);
        }
        const uint32_t own_tiles = CircularBuffer(cb_orows).get_write_ptr() + block * block_tiles * bf16_tile_bytes;
        {
            DeviceZoneScopedN("gdn-wr-wait-o");
            if constexpr (!row_tail) {
                CircularBuffer(cb_obf).wait_front(block_tiles);
            }
            CircularBuffer(cb_opart).wait_front(block_tiles);
        }
        st.mark();
        const CoreLocalMem<uint32_t> o_tiles(CircularBuffer(cb_obf).get_read_ptr());
        // one o partial per column tile, into slot o_slot0 + column (here and on the peers)
        for (uint32_t j = 0; j < block_tiles; ++j) {
            const uint32_t opart = CircularBuffer(cb_opart).get_read_ptr() + j * fp32_tile_bytes;
            CoreLocalMem<volatile uint32_t> opart_words(opart);
            if constexpr (row_tail) {
                float sum = 0.0f;
                for (uint32_t r = 0; r < 4; ++r) {
                    sum += gdn_scalar::from_bits(opart_words[gdn_scalar::face_element(r, 0)]);
                }
                opart_words[0] = gdn_scalar::to_bits(sum);
            } else {
                opart_words[0] = opart_words[gdn_scalar::face_element(lane, 0)];
            }
            const uint32_t o_slot = recv + (o_slot0 + block * block_tiles + j) * slot_bytes;
            noc.async_write(
                CoreLocalMem<uint32_t>(opart),
                UnicastEndpoint{},
                slot_bytes,
                {},
                {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = o_slot});
            for (uint32_t p = 0; p < peers; ++p) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(opart),
                    UnicastEndpoint{},
                    slot_bytes,
                    {},
                    {.noc_x = peer_x[p], .noc_y = peer_y[p], .addr = o_slot});
            }
        }
        if constexpr (!row_tail) {
            noc.async_write(
                o_tiles,
                UnicastEndpoint{},
                block_tiles * bf16_tile_bytes,
                {},
                {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = own_tiles});
            for (uint32_t p = 0; p < peers; ++p) {
                noc.async_write(
                    o_tiles,
                    UnicastEndpoint{},
                    block_tiles * bf16_tile_bytes,
                    {},
                    {.noc_x = peer_x[p], .noc_y = peer_y[p], .addr = own_tiles});
            }
        }
        noc.async_write_barrier();
        if constexpr (!row_tail) {
            CircularBuffer(cb_obf).pop_front(block_tiles);
        }
        CircularBuffer(cb_opart).pop_front(block_tiles);
        for (uint32_t p = 0; p < peers; ++p) {
            exchange.up(noc, peer_x[p], peer_y[p], 1);
        }

        // the new state drains while the peers' tiles arrive and the gated norm runs (row tail: after the rs, off the
        // chain to the gated row)
        auto drain_state = [&]() {
            CircularBuffer(cb_outs).wait_front(block_state_tiles);
            for (uint32_t kt = 0; kt < head_tiles; ++kt) {
                for (uint32_t c = 0; c < block_tiles; ++c) {
                    noc.async_write(
                        CircularBuffer(cb_outs),
                        state,
                        state.get_aligned_page_size(),
                        {.offset_bytes = (kt * block_tiles + c) * fp32_tile_bytes},
                        {.page_id = slice_state ? ((lane * value_heads + head) * head_tiles + block) * head_tiles + kt
                                                : (lane * value_heads + head) * head_state_tiles + kt * head_tiles +
                                                      block * block_tiles + c});
                }
            }
        };
        if constexpr (!row_tail) {
            drain_state();
        }
        if constexpr (peers > 0) {
            DeviceZoneScopedN("gdn-wr-xchg-wait");
            exchange.wait_min(peers);
            exchange.set(0);
        }
        st.mark();
        {
            // the gated norm's reciprocal RMS over the head's 128 o values of the lane's row: the blocks' sums in order
            CoreLocalMem<volatile uint32_t> slots(recv);
            float sum = 0.0f;
            for (uint32_t c = 0; c < head_tiles; ++c) {
                sum += gdn_scalar::from_bits(slots[(o_slot0 + c) * slot_bytes / 4]);
            }
            const float mean = sum * (1.0f / 128.0f);
            CircularBuffer(cb_rs).reserve_back(1);
            CoreLocalMem<volatile uint32_t> rs_words(CircularBuffer(cb_rs).get_write_ptr());
            // row tail: the plain sum (the compute takes the rsqrt on the SFPU)
            rs_words[0] = row_tail ? gdn_scalar::to_bits(sum)
                                   : gdn_scalar::to_bits(gdn_scalar::rsqrt(mean + gdn_scalar::from_bits(eps_bits)));
            CircularBuffer(cb_rs).push_back(1);
        }
        if constexpr (!row_tail) {
            CircularBuffer(cb_orows).push_back(head_tiles);
        }
        if constexpr (!row_tail) {
            DeviceZoneScopedN("gdn-wr-state");
            noc.async_write_barrier();  // the state tiles have left cb_outs
            CircularBuffer(cb_outs).pop_front(block_state_tiles);
        }

        {
            DeviceZoneScopedN("gdn-wr-wait-g");
            CircularBuffer(cb_outg).wait_front(block_tiles);
        }
        st.mark();
        if constexpr (row_tail) {
            // lane order -> row 0 in column order (cb_obf: this kernel's scratch in the row-tail form), two halves
            const uint32_t row_l1 = CircularBuffer(cb_obf).get_read_ptr();
            CoreLocalMem<volatile uint16_t> row(row_l1);
            CoreLocalMem<volatile uint16_t> lanes(CircularBuffer(cb_outg).get_read_ptr());
            for (uint32_t c = 0; c < 32; ++c) {
                row[(c >> 4) * (face_bytes / 2) + (c & 15)] = lanes[16 * (c >> 3) + 2 * (c & 7)];
            }
            const uint32_t page = head * head_tiles + block;
            if constexpr (gated_box != 0) {
                constexpr uint32_t box_x = get_named_compile_time_arg_val("post_x");
                constexpr uint32_t box_y = get_named_compile_time_arg_val("post_y");
                const uint32_t box = gated_box + page * 2 * half_row_bytes;
                noc.async_write(
                    CoreLocalMem<uint32_t>(row_l1),
                    UnicastEndpoint{},
                    half_row_bytes,
                    {},
                    {.noc_x = box_x, .noc_y = box_y, .addr = box});
                noc.async_write(
                    CoreLocalMem<uint32_t>(row_l1 + face_bytes),
                    UnicastEndpoint{},
                    half_row_bytes,
                    {},
                    {.noc_x = box_x, .noc_y = box_y, .addr = box + half_row_bytes});
            } else {
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                noc.async_write(
                    CircularBuffer(cb_obf),
                    out,
                    half_row_bytes,
                    {.offset_bytes = 0},
                    {.page_id = page, .offset_bytes = row_offset});
                noc.async_write(
                    CircularBuffer(cb_obf),
                    out,
                    half_row_bytes,
                    {.offset_bytes = face_bytes},
                    {.page_id = page, .offset_bytes = row_offset + face_bytes});
            }
        }
        for (uint32_t c = 0; c < (row_tail ? 0 : block_tiles); ++c) {
            const uint32_t page = head * head_tiles + block * block_tiles + c;
            const uint32_t tile_offset = c * bf16_tile_bytes;
            if constexpr (rows == 1) {
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    out.get_aligned_page_size(),
                    {.offset_bytes = tile_offset},
                    {.page_id = page});
            } else {
                // the lane's tile row: its left 16 columns at row_offset, the right 16 one face further
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset},
                    {.page_id = page, .offset_bytes = row_offset});
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset + face_bytes},
                    {.page_id = page, .offset_bytes = row_offset + face_bytes});
            }
        }
        noc.async_write_barrier();
        st.mark();
        CircularBuffer(cb_outg).pop_front(block_tiles);
    }
    constexpr uint32_t post_semaphore = get_named_compile_time_arg_val("post_semaphore");
    if constexpr (post_semaphore != 0xFF) {
        noc_semaphore_inc(
            get_noc_addr(
                get_named_compile_time_arg_val("post_x"),
                get_named_compile_time_arg_val("post_y"),
                get_semaphore(post_semaphore)),
            1);
        noc_async_atomic_barrier();
    }
    if (unit_stamps::on && items > 0) {
        st.flush(get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg + 1));  // stamps address, this core's row
    }
}
