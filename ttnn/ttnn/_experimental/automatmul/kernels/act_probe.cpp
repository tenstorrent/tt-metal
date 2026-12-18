// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul measurement kernel (not used by the op): pack-thread cycles per output tile of the fused activation
// epilogue, as compute.cpp / mm2d_compute.cpp run it (fp32 Dst, amm_act.h). One core: 8 input tiles are copied to Dst
// once, then the pack thread runs R passes over the 8 Dst tiles and times them with the RISC wall clock (AICLK cycles),
// fenced by tensix_sync() so the count covers the SFPU / packer work, not just its issue. The cycle count goes to word
// 0 (low) / 1 (high) of the single output page; the host differences two R.
// Compile-time arg 0: R (AMM_PROBE_RT: runtime arg 0 instead). Without AMM_PROBE_PACK: the SFPU only (amm_act
// wait_dst_apply / swiglu_wait_dst; no activation define: the empty-pass baseline). AMM_PROBE_PACK: the epilogue with
// its bf16 packs (amm_act::epi_pack; no activation define: the packs only) into cb 17 (8 bf16
// tiles, packed out of order to fixed slots, never pushed; the host declares it).
// Defines: AMM_SFPU_ACT / AMM_ACT_P0..2 / AMM_ACT_FAST / AMM_ACT_HALF / AMM_ACT_ROWS as compute.cpp, or
// AMM_SWIGLU (+ the same switches): the SwiGLU pass over the 8 tiles as 4 gate / up pairs (cycles per pass / 8 = cycles
// per computed tile, the unit of _hw.ACT_CYC["SWIGLU"]).
// AMM_MATH_ACT (NAT12; defines from hw::unary_act_defines): tt-metal's SFPU op on the MATH thread as mm2d_compute /
// compute.cpp run it (amm_epi.h): after the 8 tiles are copied to Dst, the math thread times R passes of
// AMM_MATH_EPI(AMM_PROBE_NT) (default 8 tiles; the op's init per pass, as the kernels run it per final subblock), fenced
// by tensix_sync(), and hands the count to the pack thread through the TRISC mailboxes (the pack thread writes it).
// AMM_PROBE_MMI = w: + mm2d_compute's matmul re-init after the epilogue (matmul_block_init, row_mop_init(w)).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#if defined(AMM_SFPU_ACT) || defined(AMM_SWIGLU)
#include "amm_act.h"
#endif
#include "amm_epi.h"
#ifndef AMM_PROBE_NT
#define AMM_PROBE_NT 8
#endif
#ifdef AMM_PROBE_MMI
#include "api/compute/matmul.h"
#include "mm_fast.h"
#endif

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_pk = 17;
#ifdef AMM_PROBE_RT
    const uint32_t R = get_arg_val<uint32_t>(0);  // one binary for both pass counts
#else
    constexpr uint32_t R = get_compile_time_arg_val(0);
#endif
#ifdef AMM_PROBE_PACK
    constexpr uint32_t MODE = 1;
#else
    constexpr uint32_t MODE = 0;
#endif
#ifdef AMM_SFPU_ACT
    amm_act::init();
#endif
    compute_kernel_hw_startup(cb_in, cb_out);
#ifdef AMM_SWIGLU
    amm_act::swiglu_init();
#endif
    copy_init(cb_in);
    cb_wait_front(cb_in, 8);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 8; ++i) {
        copy_tile(cb_in, i, i);
    }
#ifdef AMM_MATH_ACT
#ifdef TRISC_MATH
    ckernel::tensix_sync();
    const uint64_t tm0 = ckernel::read_wall_clock();
#endif
    for (uint32_t r = 0; r < R; ++r) {
        AMM_MATH_EPI(AMM_PROBE_NT);  // (the op's init, then NT tiles: amm_epi.h)
#ifdef AMM_PROBE_MMI
        // + the matmul's re-init after the epilogue, as mm2d_compute between final subblocks (matmul_block_init and
        // the row MOP of an AMM_PROBE_MMI-wide subblock)
        matmul_block_init(cb_in, cb_in, 0, AMM_PROBE_MMI, 1, 1);
        MATH((amm::row_mop_init<MATH_FIDELITY, true>(AMM_PROBE_MMI)));
#endif
    }
#ifdef TRISC_MATH
    ckernel::tensix_sync();
    const uint64_t dtm = ckernel::read_wall_clock() - tm0;
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, static_cast<uint32_t>(dtm));
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, static_cast<uint32_t>(dtm >> 32));
#endif
#endif
    tile_regs_commit();
    cb_reserve_back(cb_out, 1);
    if constexpr (MODE == 1) {
        cb_reserve_back(cb_pk, 8);
        pack_reconfig_data_format(cb_pk);
    }
    tile_regs_wait();
#ifdef TRISC_PACK
    ckernel::tensix_sync();
    const uint64_t t0 = ckernel::read_wall_clock();
#endif
    for (uint32_t r = 0; r < R; ++r) {
        if constexpr (MODE == 1) {
#if defined(AMM_SWIGLU)
            amm_act::epi_pack<2, true>(8, cb_pk);
#elif defined(AMM_SFPU_ACT)
            amm_act::epi_pack<1, true>(8, cb_pk);
#else
            for (uint32_t i = 0; i < 8; ++i) {
                pack_tile<true>(i, cb_pk, i);
            }
#endif
        } else {
#if defined(AMM_SWIGLU)
            AMM_WAIT_DST_SWIGLU(8);
#elif defined(AMM_SFPU_ACT)
            AMM_WAIT_DST_ACT(8);
#else
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
        }
    }
#ifdef TRISC_PACK
    ckernel::tensix_sync();
#ifdef AMM_MATH_ACT
    (void)t0;
    const uint32_t mlo = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
    const uint32_t mhi = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
    const uint64_t dt = (uint64_t(mhi) << 32) | mlo;
#else
    const uint64_t dt = ckernel::read_wall_clock() - t0;
#endif
    volatile uint32_t* res = reinterpret_cast<volatile uint32_t*>(get_local_cb_interface(cb_out).fifo_wr_ptr << 4);
    res[0] = static_cast<uint32_t>(dt);
    res[1] = static_cast<uint32_t>(dt >> 32);
#endif
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_in, 8);
}
