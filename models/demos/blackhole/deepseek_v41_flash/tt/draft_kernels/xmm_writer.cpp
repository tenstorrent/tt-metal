// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact skinny matmul (DSV41_XMM), in0 distribution + output (BRISC). in0 (KT bf16 tiles, 32 rows) is resident on every
// core: each of the S sender cores reads its page range from DRAM into its own in0 buffer and multicasts it once to the
// same address on every other core of the rectangle, then multicasts its "valid" semaphore (same NoC and VC as the
// data, so it lands after it). Every core waits for the S semaphores (idle cores too, so no multicast is in flight
// when they finish). Active cores then write their output tiles: OUT_RM = 0 as tiles (pages n of the output),
// OUT_RM = 1 as fp32 row-major rows 0 .. M - 1 (page = row, 128 B per tile column).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t S = get_compile_time_arg_val(4);    // sender cores (semaphores 0 .. S-1)
    constexpr uint32_t NC = get_compile_time_arg_val(5);   // cores in the multicast rectangle
    constexpr uint32_t OTB = get_compile_time_arg_val(6);  // output tile bytes
    constexpr uint32_t OUT_RM = get_compile_time_arg_val(7);
    constexpr uint32_t M = get_compile_time_arg_val(8);    // rows written in row-major mode
    constexpr uint32_t RMB = get_compile_time_arg_val(9);  // row-major page bytes
    constexpr auto x_args = TensorAccessorArgs<10>();
    constexpr auto o_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t XTB = 2048;  // bf16 tile

    const uint32_t sender = get_arg_val<uint32_t>(0);  // sender index + 1, 0 = not a sender
    const uint32_t p0 = get_arg_val<uint32_t>(1);
    const uint32_t np = get_arg_val<uint32_t>(2);
    const uint32_t mx0 = get_arg_val<uint32_t>(3), my0 = get_arg_val<uint32_t>(4);
    const uint32_t mx1 = get_arg_val<uint32_t>(5), my1 = get_arg_val<uint32_t>(6);
    const uint32_t n0 = get_arg_val<uint32_t>(7);
    const uint32_t nvalid = get_arg_val<uint32_t>(8);

    const auto mcast = [&](uint32_t addr) {
        return noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, addr)
                              : get_noc_multicast_addr(mx1, my1, mx0, my0, addr);
    };
    experimental::CB cbx(cb_in0), cbo(cb_out);
    cbx.reserve_back(KT);
    const uint32_t xbase = cbx.get_write_ptr();
    if (sender) {
#ifdef FZ_WAIT
        // tt/fzd.py chain: x is the output of the producer program part on other cores of this program; each of its
        // FZ_WAIT_N active cores counts here after its tiles are readable (written, then read back on its NoC)
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FZ_WAIT_SEM)), FZ_WAIT_N);
#endif
        const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), XTB);
        for (uint32_t p = p0; p < p0 + np; ++p) {
            noc_async_read(x_acc.get_noc_addr(p), xbase + p * XTB, XTB);
        }
        noc_async_read_barrier();
        if constexpr (NC > 1) {
            noc_async_write_multicast(xbase + p0 * XTB, mcast(xbase + p0 * XTB), np * XTB, NC - 1);
        }
        const uint32_t sem = get_semaphore(sender - 1);
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
        *sp = 1;
        if constexpr (NC > 1) {
            noc_semaphore_set_multicast(sem, mcast(sem), NC - 1);
        }
        noc_async_write_barrier();
    }
    for (uint32_t s = 0; s < S; ++s) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(s)), 1);
    }
    if (nvalid == 0) {
        return;
    }
    cbx.push_back(KT);

    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1), OUT_RM ? RMB : OTB);
    cbo.wait_front(NT);
    const uint32_t ob = cbo.get_read_ptr();
    if constexpr (OUT_RM) {
        // fp32 tile faces: row r < 16 in faces 0 / 1, r >= 16 in faces 2 / 3; 16 floats (64 B) per face row
        for (uint32_t j = 0; j < nvalid; ++j) {
            const uint32_t t = ob + j * OTB;
            for (uint32_t r = 0; r < M; ++r) {
                const uint32_t f = t + ((r >> 4) << 11) + ((r & 15) << 6);
                const uint64_t d = o_acc.get_noc_addr(r, (n0 + j) * 128);
                noc_async_write(f, d, 64);
                noc_async_write(f + 1024, d + 64, 64);
            }
        }
    } else {
        for (uint32_t j = 0; j < nvalid; ++j) {
            noc_async_write(ob + j * OTB, o_acc.get_noc_addr(n0 + j), OTB);
        }
    }
    noc_async_write_barrier();
#ifdef FZ_SIG
    // tt/fzd.py chain: count this core's tiles on the consumer's sender cores. A write barrier alone does not make the
    // DRAM writes visible to readers on the other NoC; reading them back on this NoC does (the same bytes into the same
    // L1).
    static_assert(!OUT_RM, "chain producers write tiles");
    for (uint32_t j = 0; j < nvalid; ++j) {
        noc_async_read(o_acc.get_noc_addr(n0 + j), ob + j * OTB, OTB);
    }
    noc_async_read_barrier();
    {
        const uint32_t nsig = get_arg_val<uint32_t>(9);
        for (uint32_t i = 0; i < nsig; ++i) {
            const uint32_t tx = get_arg_val<uint32_t>(10 + 2 * i), ty = get_arg_val<uint32_t>(11 + 2 * i);
            noc_semaphore_inc(get_noc_addr(tx, ty, get_semaphore(FZ_SIG_SEM)), 1);
        }
        noc_async_atomic_barrier();
    }
#endif
    cbo.pop_front(NT);
}
