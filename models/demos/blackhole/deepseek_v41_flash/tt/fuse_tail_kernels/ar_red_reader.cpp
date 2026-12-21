// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// All-reduce reducer core, NCRISC: reads this chip's own chunk of the owned slice into slot c of the receive CB (a
// persistent L1 tensor), waits for the other 7 chips' chunks (global semaphore incremented by the fabric packets) and
// releases the compute kernel.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(0);
    constexpr uint32_t Q = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NS = get_compile_time_arg_val(3);  // sources (8)
    constexpr uint32_t IN_L1 = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OWN =
        get_compile_time_arg_val(5);  // this chip's own chunk (not part of the receive CB: 7 remote slots)
    constexpr uint32_t NR = NS - 1;   // remote sources (7)
    constexpr uint32_t TILEB = get_compile_time_arg_val(6);  // compact tile bytes: 512 (8 rows) or 1024 (16 rows)
    constexpr auto in_args = TensorAccessorArgs<7>();
    constexpr uint32_t PIECE = 256;
    // CB pages per chunk: one compact tile per column tile, or three 8-row tiny tiles per column tile at 24 rows
    constexpr uint32_t NPG = TILEB == 1536 ? 3 * Q : Q;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gsem = get_common_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t p = get_arg_val<uint32_t>(1);
    const auto in_acc = TensorAccessor(in_args, in_addr, 2048);
    auto src_addr = [&](uint32_t t, uint32_t off) -> uint64_t {
        if constexpr (IN_L1) {
            const uint32_t cx = get_arg_val<uint32_t>(2 + 2 * c), cy = get_arg_val<uint32_t>(3 + 2 * c);
            return get_noc_addr(cx, cy, in_addr + t * 2048 + off);
        } else {
            return in_acc.get_noc_addr(c * NT + t, off);
        }
    };

    cb_reserve_back(
        CB_RECV,
        NR * NPG);  // the persistent receive tensor: one slot per REMOTE chip (slot = c' if c' < c else c' - 1)
    cb_reserve_back(CB_OWN, NPG);  // a plain circular buffer of this program for the own chunk
    const uint32_t base = get_write_ptr(CB_OWN);
#ifdef KFT_TAR_N
    {
        // DSV41_KF_TAIL_TAILAR: the partial is written by the MoE tail inside this program (the expand cores'
        // prologue): read it once all KFT_TAR_N producers have signalled
        DeviceZoneScopedN("R_TARW");
        volatile tt_l1_ptr uint32_t* ks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KFT_TAR_SEM));
        noc_semaphore_wait_min(ks, KFT_TAR_N);
        noc_semaphore_set(ks, 0);
    }
#endif
#ifdef FZT_TAR2_N
    {
        // DSV41_FZTAIL_TAR2: the MoE tail cores write the own chunk's Q tiles straight into CB_OWN (see
        // fzt_tail_writer.cpp)
        DeviceZoneScopedN("R_T2W");
        volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FZT_TAR2_SEM));
        noc_semaphore_wait_min(ts, Q);
        noc_semaphore_set(ts, 0);
    }
    (void)base;
    (void)src_addr;
#else
    for (uint32_t i = 0; i < Q; ++i) {
        if constexpr (TILEB == 512) {
            noc_async_read(src_addr(p * Q + i, 0), base + i * TILEB, PIECE);
            noc_async_read(src_addr(p * Q + i, 512), base + i * TILEB + PIECE, PIECE);
        } else if constexpr (TILEB == 1536) {
            // 24 rows: three 8-row tiny tiles (as ar_comm.cpp)
            for (uint32_t k = 0; k < 6; ++k) {
                const uint32_t so = (k >> 1) == 2 ? 1024 + (k & 1) * 512 : (k & 1) * 512 + (k >> 1) * PIECE;
                noc_async_read(src_addr(p * Q + i, so), base + i * TILEB + k * PIECE, PIECE);
            }
        } else {
            noc_async_read(src_addr(p * Q + i, 0), base + i * TILEB, TILEB);
        }
    }
    noc_async_read_barrier();
#endif
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem);
    {
        DeviceZoneScopedN("R_WAIT");
        noc_semaphore_wait_min(sem, NS - 1);
    }
    noc_semaphore_set(sem, 0);
    cb_push_back(CB_OWN, NPG);
    cb_push_back(CB_RECV, NR * NPG);
}
