// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Tests: what a core's registers hold between two programs, all five RISCs, to one page of a row-major DRAM tensor (12288 B). Args: base of
// the first CB, tensor address, page. Words: 0 config [2 states + dual window][224], [3 threads][68] | 880 GPRs [3][64] | 1072 CSR 0x7c0
// [BRISC, NCRISC, TRISC 0-2] | 1080 NoC command buffers [2][4][24] | 1272 NoC configuration [2][16] | 2048 SFPU: LREG 11-15, 10 (1.0: the
// enabled lanes), 32 words each, as they lie in DEST
#include <cstdint>
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#ifdef TRISC_UNPACK
#include "ckernel_debug.h"
#endif
constexpr uint32_t ME = 2 + COMPILE_FOR_TRISC;
#else
#include "api/dataflow/dataflow_api.h"
#ifdef COMPILE_FOR_BRISC
constexpr uint32_t ME = 0;
#else
constexpr uint32_t ME = 1;
#endif
#endif
constexpr uint32_t DONE = 1320;
void kernel_main() {
    auto* const w = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0));
    uint32_t csr;
    asm volatile("csrr %0, 0x7c0" : "=r"(csr));
    const auto await = [&](uint32_t r) {
        while (w[DONE + r] != 0x600D) {
            asm volatile("fence");
        }
    };
    if (ME == 0) {  // everyone waits for this: the words may hold a run's before
        for (uint32_t r = 0; r < 5; ++r) {
            w[DONE + r] = 0;
        }
        w[DONE + 8] = get_arg_val<uint32_t>(3);
    }
    while (w[DONE + 8] != get_arg_val<uint32_t>(3)) {
        asm volatile("fence");
    }
    w[1072 + ME] = csr;
#ifdef COMPILE_FOR_TRISC
    ckernel::tensix_sync();
    for (uint32_t i = 0; i < 64; ++i) {
        w[880 + 64 * COMPILE_FOR_TRISC + i] = reinterpret_cast<volatile uint32_t*>(REGFILE_BASE)[i];
    }
#ifdef TRISC_UNPACK
    for (uint32_t i = 0; i < 876; ++i) {
        w[i] = ckernel::dbg_read_cfgreg(ckernel::dbg_cfgreg::HW_CFG_0, i);
    }
#endif
    w[DONE + ME] = 0x600D;
    for (uint32_t r = 2; r < 5; ++r) {
        await(r);
    }
    compute_kernel_hw_startup(1, 1, 1);
    tile_regs_acquire();
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        [] {
#define ONE(L, AT)                  \
    TTI_SFPMOV(0, L, p_sfpu::LREG0, 0); \
    TTI_SFPNOP;                     \
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, AT);
            ONE(11, 0) ONE(12, 2) ONE(13, 4) ONE(14, 6) ONE(15, 8) ONE(10, 10)
        },
        0, VectorMode::None);
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 1);
    tile_regs_release();
    cb_push_back(1, 1);
#else
#ifdef COMPILE_FOR_BRISC
    for (uint32_t n = 0; n < 2; ++n) {
        for (uint32_t b = 0; b < 4; ++b) {
            for (uint32_t i = 0; i < 24; ++i) {
                w[1080 + 96 * n + 24 * b + i] = *reinterpret_cast<volatile uint32_t*>(NOC_REGS_START_ADDR + NOC_CMD_BUF_INSTANCE_OFFSET(n, b) + 4 * i);
            }
        }
        for (uint32_t i = 0; i < 16; ++i) {
            w[1272 + 16 * n + i] = *reinterpret_cast<volatile uint32_t*>(NOC_CFG(i) + (n << NOC_INSTANCE_OFFSET_BIT));
        }
    }
    w[DONE + ME] = 0x600D;
#else
    await(0);
    cb_wait_front(1, 1);
    invalidate_l1_cache();
    const auto* t = reinterpret_cast<volatile uint32_t*>(get_read_ptr(1));
    for (uint32_t i = 0; i < 1024; ++i) {
        w[2048 + i] = t[i];
    }
    w[DONE + ME] = 0x600D;
    const auto a = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(1), 12288);
    noc_async_write(reinterpret_cast<uint32_t>(w), a.get_noc_addr(get_arg_val<uint32_t>(2)), 8192);
    noc_async_write(reinterpret_cast<uint32_t>(w) + 8192, a.get_noc_addr(get_arg_val<uint32_t>(2)) + 8192, 4096);
    noc_async_write_barrier();
#endif
#endif
}
