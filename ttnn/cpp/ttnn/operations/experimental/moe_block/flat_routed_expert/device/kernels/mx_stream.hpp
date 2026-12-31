// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LAB: MXFP4 weights decoded on the fly (mx_decode.hpp). The raw ring (CB 1, 576 B a tile) holds units of 8 tiles; the
// PACK thread turns them into bfp8 tiles (stored transposed: [N, K]) in the decoded ring (CB 20), which the matmul
// reads.
//
// A step is one DEST acquisition. While MATH runs step s + 1 in one half of DEST, PACK, done with step s's output,
// decodes in the other half and releases it afterwards; UNPACK brings the raw units into that half between its matmul
// calls and in every wait. How many units go with each step follows from the schedule alone, so both threads count
// alike.
#pragma once
#ifndef MX_RING
#define MX_RING "mx_ring_tiles"
#endif
#include "api/debug/kernel_profiler.hpp"
#include "mx_decode.hpp"
namespace mx {
constexpr uint32_t dec_ring_tiles = get_named_compile_time_arg_val(MX_RING);  // 0: off
constexpr bool on = dec_ring_tiles != 0;
constexpr uint32_t raw_cb = tt::CBIndex::c_1, dec_cb = tt::CBIndex::c_20, dec_pack_cb = tt::CBIndex::c_21;
constexpr uint32_t batch_tiles = 8;

// A load of `Tiles` tiles is Tiles / 8 batches.
template <uint32_t Tiles>
struct Load {
    static constexpr uint32_t batches = Tiles / batch_tiles;
    static_assert(Tiles % batch_tiles == 0);
    static uint32_t tiles(uint32_t b) { return b * batch_tiles; }
    // Batches decoded before step (load e of `loads`, its step j of m) ends: all of load e, and of the next load a
    // share a step, as far as the ring has room (load e's tiles leave it in e's last step).
    static uint32_t target(uint32_t loads, uint32_t e, uint32_t j, uint32_t m) {
        uint32_t t = batches * (e + 1) + batches * j / m;
        const uint32_t room = Tiles * (e + (j + 1 == m ? 1 : 0)) + dec_ring_tiles;
        while (tiles(t) > room) {
            --t;
        }
        const uint32_t all = batches * loads;
        return t < all ? t : all;
    }
};

// The schedule page, read straight from L1 by each thread: read_tile_value goes through a mailbox four words deep, and
// PACK, waiting in a decode for UNPACK's batch, does not empty it.
const volatile uint32_t tt_l1_ptr* page = nullptr;
inline void open_page(uint32_t cb) {
    page = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_tile_address(cb, 0));
    invalidate_l1_cache();
    if constexpr (prof) {
        lap_last = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
}

uint32_t step = 0;     // steps begun
uint32_t fetched = 0;  // UNPACK: batches of the steps begun
#ifdef TRISC_UNPACK
uint32_t left = 0, half_row = 0, area = 0;
inline uint32_t available(uint32_t cb) {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb)))) -
        static_cast<uint16_t>(get_local_cb_interface(cb).tiles_acked));
}
template <class L>
inline void serve() {
    if (left != 0 && ckernel::semaphore_read(sem_free) != 0 && available(raw_cb) >= batch_tiles) {
        ckernel::semaphore_get(sem_free);
        raw_to_dest(
            get_local_cb_interface(raw_cb).fifo_rd_ptr,
            half_row + code_area(area),
            unpack_src_format[dec_cb],
            unpack_dst_format[dec_cb],
            1);
        llk_pop_tiles(raw_cb, batch_tiles);
        area = area == 2 ? 0 : area + 1;
        --left;
    }
}
template <class L>
inline void wait_front(uint32_t cb, uint32_t tiles) {
    lap(0);
    while (available(cb) < tiles) {
        serve<L>();
    }
    lap(cb == dec_cb ? 1 : 2);
}
#endif
// UNPACK, before step's matmul: `upto` = target() of this step
FORCE_INLINE void begin_step(uint32_t upto) {
#ifdef TRISC_UNPACK
    half_row = (step & 1) * 256;
    area = 0;
    left = upto - fetched;
    fetched = upto;
    ++step;
#endif
}
template <class L>
FORCE_INLINE void end_step() {
#ifdef TRISC_UNPACK
    lap(0);
    while (left != 0) {
        serve<L>();
    }
    lap(3);
#endif
}
#ifdef TRISC_PACK
uint32_t decoded = 0;
// PACK, holding DEST, its own output packed (the packer set up for dec_pack_cb): the batches of the next step
template <class L>
inline void decode_upto(uint32_t upto) {
    if (decoded == upto) {
        return;
    }
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
    decode_begin();
    lap(4, true);  // PACK: own output packed
    decode_units(dec_cb, upto - decoded);
    decoded = upto;
}
#endif
inline void report() {
    if constexpr (prof) {
        for (uint32_t i = 0; i < 6; ++i) {
            DeviceTimestampedData("MXLAP", (static_cast<uint64_t>(i) << 32) | lap_t[i]);
        }
    }
}
}  // namespace mx
