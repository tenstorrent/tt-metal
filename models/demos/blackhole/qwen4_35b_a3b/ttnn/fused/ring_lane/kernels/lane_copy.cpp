// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ring_lane: copy ONE LANE of the draft rings <-> a prefix-cache record tensor, as ONE data-movement program (K-E phase
// 2: the draft ring as a record carry, DFLASH2_PLAN 2.4).
//   rings : NR = 2 L tensors [B, 1, RS, 128] TILE bf16 (index 2 l + (0 K | 1 V)); lane LANE's tiles are the contiguous
//   pages [LANE * TT, (LANE + 1) * TT) of each, TT = RS / 32 * HT rec   : [NR, 1, RS, 128] TILE bf16, the record: ring
//   ri is the pages [ri * TT, (ri + 1) * TT)
// MODE 0 (snapshot): ring -> rec; MODE 1 (restore): rec -> ring.  A unit = TPU consecutive tiles of one ring: read them
// all into L1, then write them all (units never overlap: no cross-core step). Compile-time args: 0 MODE, 1 TPU, 2 TT, 3
// LANE, 4 NR, then TensorAccessorArgs of ring, rec.  Runtime args: 0 rec address, 1 first unit, 2 unit count (the core
// loops over its units), 3 .. 3 + NR - 1 the ring addresses.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t TPU = get_compile_time_arg_val(1);
    constexpr uint32_t TT = get_compile_time_arg_val(2);
    constexpr uint32_t LANE = get_compile_time_arg_val(3);
    constexpr uint32_t NR = get_compile_time_arg_val(4);
    constexpr auto ring_args = TensorAccessorArgs<5>();
    constexpr auto rec_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();
    static_assert(TT % TPU == 0, "whole units");
    constexpr uint32_t UPR = TT / TPU, tile_bytes = 2048, l1_align = 64;

    const auto rec = TensorAccessor(rec_args, get_arg_val<uint32_t>(0));
    const uint32_t unit0 = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    const Noc noc;

    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);
    for (uint32_t unit = unit0; unit < unit0 + count; ++unit) {
        const uint32_t ri = unit / UPR, t0 = (unit % UPR) * TPU;
        const auto ring = TensorAccessor(ring_args, get_arg_val<uint32_t>(3 + ri));
        for (uint32_t i = 0; i < TPU; ++i) {
            if (MODE == 0) {
                noc.async_read(
                    ring,
                    CoreLocalMem<uint32_t>(base + i * tile_bytes),
                    tile_bytes,
                    {.page_id = LANE * TT + t0 + i, .offset_bytes = 0},
                    {.offset_bytes = 0});
            } else {
                noc.async_read(
                    rec,
                    CoreLocalMem<uint32_t>(base + i * tile_bytes),
                    tile_bytes,
                    {.page_id = ri * TT + t0 + i, .offset_bytes = 0},
                    {.offset_bytes = 0});
            }
        }
        noc.async_read_barrier();
        for (uint32_t i = 0; i < TPU; ++i) {
            if (MODE == 0) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(base + i * tile_bytes),
                    rec,
                    tile_bytes,
                    {.offset_bytes = 0},
                    {.page_id = ri * TT + t0 + i, .offset_bytes = 0});
            } else {
                noc.async_write(
                    CoreLocalMem<uint32_t>(base + i * tile_bytes),
                    ring,
                    tile_bytes,
                    {.offset_bytes = 0},
                    {.page_id = LANE * TT + t0 + i, .offset_bytes = 0});
            }
        }
        noc.async_write_barrier();
    }
}
