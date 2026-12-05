// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 s23 MoE ring (moe_ring.py), gate (a sender core's other RISC). Polls three things, in order each, and turns them
// into READY counts multicast to every core of the program (two rectangles and itself):
//   X: hop k = 1 .. S - 1 has arrived when the slots X(0, k - 1, l) and X(1, k - 1, l) of every link are set (both
//      token halves) -> MR_READY_X += 1 (expert readers: hop k; senders: forward the hop's halves);
//   A, per direction d: part (k, pp) (k = 0 .. S - 1, pp < RC) when A(d, k, pp, l) of every link are set -> READY_A[d]
//      += 1 (combine readers: the previous device's sum; parts of k = S - 1 are this device's final output, counted
//      only so the program ends after they landed);
//   Y: hop k's counter (slot word YW + k, one increment per expert core) reaches NE -> MR_YREADY += 1.
// The slots live in a persistent L1 buffer on this core (a peer may write before this program starts) and are cleared
// once counted (each is set once per call).
// Compile-time args: 0 cores in rectangle A, 1 in B, 2 in C (0: none).
// Common runtime args: 0 slot base, 1-4 rectangle A noc x0, y0, x1, y1, 5-8 rectangle B, 9-12 C, 13-14 own noc x, y,
// 15 stamp tensor.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NA_ = get_compile_time_arg_val(0);
    constexpr uint32_t NB_ = get_compile_time_arg_val(1);
    constexpr uint32_t NC_ = get_compile_time_arg_val(2);  // third rectangle (split senders: the sender cores)
    constexpr uint32_t S = MR_S, L = MR_L, RC = MR_RC, NE = MR_NE;
    constexpr uint32_t XW = 2 * S * L;
#ifndef MR_MLAST
#define MR_MLAST 0
#endif
    constexpr uint32_t NAPS = S * RC;                         // parts per direction (slot stride)
    constexpr uint32_t NAP = (S - (MR_MLAST ? 1 : 0)) * RC;  // (MR_MLAST: the last step is not sent)
    const uint32_t slot_base = get_common_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_base);
    // per-hop y counters after the A slots (sized for 32 parts per direction): one increment per expert core and hop
    constexpr uint32_t YW = XW + 2 * 32 * L;
    auto rect = [&](uint32_t base, uint32_t addr) {
        const uint32_t x0 = get_common_arg_val<uint32_t>(base), y0 = get_common_arg_val<uint32_t>(base + 1);
        const uint32_t x1 = get_common_arg_val<uint32_t>(base + 2), y1 = get_common_arg_val<uint32_t>(base + 3);
        return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr) : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    };
    const uint32_t own_x = get_common_arg_val<uint32_t>(13), own_y = get_common_arg_val<uint32_t>(14);
    auto bump = [&](uint32_t sem) {
        const uint32_t addr = get_semaphore(sem);
        if constexpr (NA_ > 0) {
            noc_semaphore_inc_multicast(rect(1, addr), 1, NA_);
        }
        if constexpr (NB_ > 0) {
            noc_semaphore_inc_multicast(rect(5, addr), 1, NB_);
        }
        if constexpr (NC_ > 0) {
            noc_semaphore_inc_multicast(rect(9, addr), 1, NC_);
        }
        noc_semaphore_inc(get_noc_addr(own_x, own_y, addr), 1);
        noc_async_atomic_barrier();
    };
    auto all_set = [&](uint32_t base) {
        for (uint32_t l = 0; l < L; ++l) {
            if (slots[base + l] < 1) {
                return false;
            }
        }
        return true;
    };
    auto clear = [&](uint32_t base) {
        for (uint32_t l = 0; l < L; ++l) {
            slots[base + l] = 0;
        }
    };

#ifndef MR_STAMP
#define MR_STAMP 0
#endif
    // MR_STAMP (timeline tests): wall-clock stamps (get_timestamp_32b) of the events into a 128-word page of the
    // stamp tensor (common arg 11): 0 start, 1 .. S - 1 X hop k arrived, 8 + k Y of hop k written, 16 + i forward
    // part i arrived, 48 + i backward part i, 127 end
#if MR_STAMP
    cb_reserve_back(2, 1);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    for (uint32_t i = 0; i < 128; ++i) {
        st[i] = 0;
    }
    st[0] = get_timestamp_32b();
#define MR_ST(i) st[(i)] = get_timestamp_32b()
#else
#define MR_ST(i)
#endif
    uint32_t kx = 1, ky = 0;
    uint32_t ka[2] = {0, 0};
    while (kx < S || ky < S || ka[0] < NAP || ka[1] < NAP) {
        invalidate_l1_cache();
        if (kx < S) {
            const uint32_t b0 = (0 * S + kx - 1) * L, b1 = (1 * S + kx - 1) * L;
            if (all_set(b0) && all_set(b1)) {
                MR_ST(kx);
                clear(b0);
                clear(b1);
                bump(MR_READY_X);
                ++kx;
            }
        }
        for (uint32_t d = 0; d < 2; ++d) {
            if (ka[d] < NAP) {
                const uint32_t b = XW + (d * NAPS + ka[d]) * L;
                if (all_set(b)) {
                    MR_ST(16 + 32 * d + ka[d]);
                    clear(b);
                    bump(MR_READY_A + d);
                    ++ka[d];
                }
            }
        }
        if (ky < S && slots[YW + ky] >= NE) {  // every expert core wrote hop ky's y
            slots[YW + ky] = 0;
            MR_ST(8 + ky);
            bump(MR_YREADY);
            ++ky;
        }
    }
#if MR_STAMP
    MR_ST(127);
    const uint32_t st_addr = get_common_arg_val<uint32_t>(15);
    const uint64_t dst = get_noc_addr_from_bank_id<true>(0, st_addr);  // page 0 of a one-page DRAM tensor (bank 0)
    noc_async_write(reinterpret_cast<uint32_t>(st), dst, 512);
    noc_async_write_barrier();
#endif
}
