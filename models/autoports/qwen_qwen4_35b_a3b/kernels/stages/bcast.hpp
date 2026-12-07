// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage: x broadcast to the reader cores (a producer core, BRISC). The x tiles ([TR, 32] bf16, K / 32 of them)
// are taken from a DRAM tensor (standalone / tests) or from this core's own L1 buffer once IN_SEM reaches IN_TARGET
// (a previous stage's output landed there), multicast to the readers' x landing buffer (same L1 address on every core
// of the reader rectangles), then the x epoch semaphore is set to EPOCH on every core of the rectangles.
// C: FROM_DRAM, IN_SEM, IN_TARGET, XTB (x tile bytes), KT, VAL_SEM (a local semaphore used as the epoch word),
// X_SEM, EPOCH, NRECT, STAGE_CB / SP (FROM_DRAM: the 2-slot staging CB, pages per slot), CT (FROM_DRAM:
// TensorAccessorArgs offset), RT. runtime args at RT: landing address, local buffer address, DRAM tensor address
// (FROM_DRAM), then per rectangle (x0, y0, x1, y1, cores) in NoC coordinates.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void xfeed() {
    const uint32_t land = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t buf = get_arg_val<uint32_t>(C::RT + 1);
    constexpr uint32_t R0 = C::RT + 3;
    auto mcast = [&](uint32_t src, uint32_t off, uint32_t bytes) {
        for (uint32_t r = 0; r < C::NRECT; ++r) {
            const uint64_t dst = qmk::mcast_addr(
                get_arg_val<uint32_t>(R0 + 5 * r),
                get_arg_val<uint32_t>(R0 + 5 * r + 1),
                get_arg_val<uint32_t>(R0 + 5 * r + 2),
                get_arg_val<uint32_t>(R0 + 5 * r + 3),
                land + off);
            if constexpr (C::MSAFE) {  // QMK_MCAST_SAFE: qmk::mcast_write_safe (decode-hang fix candidate)
                qmk::mcast_write_safe(src, dst, bytes, get_arg_val<uint32_t>(R0 + 5 * r + 4));
            } else {
                noc_async_write_multicast(src, dst, bytes, get_arg_val<uint32_t>(R0 + 5 * r + 4));
            }
        }
    };
    if constexpr (C::FROM_DRAM) {
        // staged through a 2-slot CB of SP pages per slot (address only, no push/pop): read piece p+1 while piece p
        // is multicast
        const uint32_t stage = get_write_ptr(C::STAGE_CB);
        constexpr auto xargs = TensorAccessorArgs<C::CT>();
        const auto xt = TensorAccessor(xargs, get_arg_val<uint32_t>(C::RT + 2), C::XTB);
        for (uint32_t k0 = 0, p = 0; k0 < C::KT; k0 += C::SP, ++p) {
            const uint32_t n = C::KT - k0 < C::SP ? C::KT - k0 : C::SP;
            const uint32_t slot = stage + (p & 1) * C::SP * C::XTB;
            if (p >= 2) {
                noc_async_writes_flushed();  // piece p - 2 left this slot
            }
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(k0 + k, xt, slot + k * C::XTB);
            }
            noc_async_read_barrier();
            mcast(slot, k0 * C::XTB, n * C::XTB);
        }
    } else {
        qmk::sem_wait_ge(C::IN_SEM, C::IN_TARGET);
        mcast(buf, 0, C::KT * C::XTB);
    }
    noc_async_write_barrier();
    volatile tt_l1_ptr uint32_t* val = qmk::sem_ptr(C::VAL_SEM);
    *val = C::EPOCH;
    for (uint32_t r = 0; r < C::NRECT; ++r) {
        const uint64_t dst = qmk::mcast_addr(
            get_arg_val<uint32_t>(R0 + 5 * r),
            get_arg_val<uint32_t>(R0 + 5 * r + 1),
            get_arg_val<uint32_t>(R0 + 5 * r + 2),
            get_arg_val<uint32_t>(R0 + 5 * r + 3),
            get_semaphore(C::X_SEM));
        if constexpr (C::MSAFE) {
            qmk::mcast_sem_set_safe(get_semaphore(C::VAL_SEM), dst, get_arg_val<uint32_t>(R0 + 5 * r + 4));
        } else {
            noc_semaphore_set_multicast(get_semaphore(C::VAL_SEM), dst, get_arg_val<uint32_t>(R0 + 5 * r + 4));
        }
    }
    noc_async_write_barrier();
    qmk::mark(C::MARK);
}
#endif
