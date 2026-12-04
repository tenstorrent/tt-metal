// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_select writer. Per unit (head h, W tile row it): the threshold tile for compute, thr[r, :] = threshold of
// query block r, then the unit's mask rows from compute's row-major pages (MC column tiles each, global order).
//
// Threshold, from the KT sorted tiles (cb_fin, row j of tile p = position 32 p + j, column r = query block r). Top-k:
// position k - 1. Top-p: the first position whose running sum (cb_cum) reaches the target (row 31 of cb_tgt).
//
// Mask: row r goes to the F rows q = F (32 it + r) + f of block_mask [1, H, NBP64, NBG64] below NBP64; a row past the
// device's real query blocks is written as zeros.
//
// Named compile-time args: as the compute kernel. Compile-time args: TensorAccessorArgs of block_mask and request.
// Common runtime args: 0 block_mask address, 1 request address.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_req = 3, cb_zero = 4, cb_mask = 16, cb_fin = 19, cb_thr = 20, cb_cum = 21, cb_tgt = 22;
// Request words: k - 1 (top-k), then the device's real 64-token query blocks.
constexpr uint32_t REQ_BYTES = 64, REQ_VALUE = 0, REQ_QUERY = 1;
constexpr uint32_t TILE_WORDS = 1024;
// Clears the sign, so -0 compares as 0.
constexpr uint32_t MAGNITUDE = 0x7fffffff;

// Word index of (r, c) in a 32x32 fp32 tile (four 16x16 faces in row-major face order).
inline uint32_t tile_word(uint32_t r, uint32_t c) {
    const uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return face * 256 + (r & 15) * 16 + (c & 15);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t NBPT = get_named_compile_time_arg_val("NBPT");
    constexpr uint32_t NBPT64 = get_named_compile_time_arg_val("NBPT64");
    constexpr uint32_t NBGT64 = get_named_compile_time_arg_val("NBGT64");
    constexpr uint32_t F = get_named_compile_time_arg_val("F");
    constexpr uint32_t KT = get_named_compile_time_arg_val("KT");
    constexpr uint32_t MC = get_named_compile_time_arg_val("MC");
    constexpr uint32_t NX = get_named_compile_time_arg_val("NX");
    constexpr uint32_t UNITS = get_named_compile_time_arg_val("UNITS");
    constexpr uint32_t NCORES = get_named_compile_time_arg_val("NCORES");
    constexpr bool TOP_P = get_named_compile_time_arg_val("TOP_P") == 1;
    constexpr auto mask_args = TensorAccessorArgs<0>();
    constexpr auto req_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = MC * 32 * 4;
    constexpr uint32_t NBP64 = NBPT64 * 32;

    const uint32_t ci = static_cast<uint32_t>(get_absolute_logical_y()) * NX + get_absolute_logical_x();
    const uint32_t unit_start = ci * UNITS / NCORES;
    const uint32_t unit_count = (ci + 1) * UNITS / NCORES - unit_start;
    if (unit_count == 0) {
        return;
    }
    const auto mask = TensorAccessor(mask_args, get_common_arg_val<uint32_t>(0));
    const auto request = TensorAccessor(req_args, get_common_arg_val<uint32_t>(1));

    Noc noc;
    CircularBuffer creq(cb_req), czero(cb_zero), cm(cb_mask), cfin(cb_fin), cthr(cb_thr), ccum(cb_cum), ctgt(cb_tgt);
    creq.reserve_back(1);
    noc.async_read(request, creq, REQ_BYTES, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    CoreLocalMem<volatile uint32_t> req(creq.get_write_ptr());
    [[maybe_unused]] const uint32_t kth = req[REQ_VALUE];
    const uint32_t real_rows = req[REQ_QUERY];
    czero.reserve_back(1);
    const uint32_t zero_row = czero.get_write_ptr();
    CoreLocalMem<volatile uint32_t> zero(zero_row);
    for (uint32_t i = 0; i < ROW_BYTES / 4; ++i) {
        zero[i] = 0;
    }

    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t h = u / NBPT, it = u % NBPT;
        if constexpr (TOP_P) {
            cfin.wait_front(KT);
            ccum.wait_front(KT);
            ctgt.wait_front(1);
            cthr.reserve_back(1);
            CoreLocalMem<volatile uint32_t> fin(cfin.get_read_ptr());
            CoreLocalMem<volatile uint32_t> cum(ccum.get_read_ptr());
            CoreLocalMem<volatile uint32_t> tgt(ctgt.get_read_ptr());
            CoreLocalMem<volatile uint32_t> thr(cthr.get_write_ptr());
            // Running sums never decrease: the tile is found on its last row, the position by bisection. No target
            // reached: the last position. Weights are not negative, so fp32 bit patterns compare as integers.
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t target = tgt[tile_word(31, r)] & MAGNITUDE;
                auto reached = [&](uint32_t p, uint32_t j) {
                    return (cum[p * TILE_WORDS + tile_word(j, r)] & MAGNITUDE) >= target;
                };
                uint32_t p = 0;
                while (p + 1 < KT && !reached(p, 31)) {
                    ++p;
                }
                uint32_t lo = 0, hi = 31;
                while (lo < hi) {
                    const uint32_t mid = (lo + hi) / 2;
                    if (reached(p, mid)) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                const uint32_t value = fin[p * TILE_WORDS + tile_word(lo, r)];
                for (uint32_t c = 0; c < 32; ++c) {
                    thr[tile_word(r, c)] = value;
                }
            }
            cthr.push_back(1);
            ctgt.pop_front(1);
            ccum.pop_front(KT);
            cfin.pop_front(KT);
        } else {
            for (uint32_t p = 0; p < KT; ++p) {
                cfin.wait_front(1);
                if (p == kth / 32) {
                    cthr.reserve_back(1);
                    CoreLocalMem<volatile uint32_t> fin(cfin.get_read_ptr());
                    CoreLocalMem<volatile uint32_t> thr(cthr.get_write_ptr());
                    for (uint32_t r = 0; r < 32; ++r) {
                        const uint32_t value = fin[tile_word(kth % 32, r)];
                        for (uint32_t c = 0; c < 32; ++c) {
                            thr[tile_word(r, c)] = value;
                        }
                    }
                    cthr.push_back(1);
                }
                cfin.pop_front(1);
            }
        }
        for (uint32_t chunk = 0; chunk < NBGT64 / MC; ++chunk) {
            cm.wait_front(1);
            const uint32_t base = cm.get_read_ptr();
            for (uint32_t r = 0; r < 32; ++r) {
                for (uint32_t f = 0; f < F; ++f) {
                    const uint32_t q = (it * 32 + r) * F + f;
                    if (q < NBP64) {
                        noc.async_write(
                            CoreLocalMem<uint32_t>(q < real_rows ? base + r * ROW_BYTES : zero_row),
                            mask,
                            ROW_BYTES,
                            {},
                            {.page_id = h * NBP64 + q, .offset_bytes = chunk * ROW_BYTES});
                    }
                }
            }
            noc.async_write_barrier();
            cm.pop_front(1);
        }
    }
}
