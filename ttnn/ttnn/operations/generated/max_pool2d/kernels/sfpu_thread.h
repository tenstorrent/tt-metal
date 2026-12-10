// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d strided_h with the folds on the NEO's SFPU thread (SFPU_THREAD defined): TRISC3 (compiled with
// TRISC_ISOLATE_SFPU) runs every SFPU fold, so the FPU copies DEST section n + 1 while the SFPU folds section n. Every
// DEST section is handed math (the operand copies, MOVA2D) -> SFPU thread (the N-operand fold, the guard's -inf) ->
// pack, on two Tensix semaphores of their own beside MATH_PACK:
//
//   MATH_PACK (1)   math posts at its commit, pack gets at release; math waits for it below its max (2 sections):
//                   the count of sections in flight, which alone keeps math off a bank the SFPU or the packer holds
//   MATH_SFPU (5)   math posts at its commit (after the FPU drained), the SFPU thread waits for it to be non-zero
//                   before its folds and gets it after them
//   SFPU_PACK (6)   the SFPU thread posts after its folds (after the SFPU drained), pack waits for it to be non-zero
//                   in place of MATH_PACK and gets it at release
//
// Math and the packer flip their DEST section base per section. The SFPU thread keeps its base on bank 0 and addresses
// the open bank by its own offset (no config write, which measured faster than the base flipped per section), except
// on a 16-bit DEST, whose second half starts at row 512, past the SFPU load / store address the simulator takes
// (UnsupportedFunctionality: tensix_sfpstore dest_reg_addr=512): there it flips its base. Math's commit waits for the
// FPU only:
// the library's commit (llk_math_dest_section_done) also waits for the SFPU, which here runs the previous section's
// folds for the other thread, and would serialize the two again. The SFPU thread's fold starts without
// _llk_math_eltwise_sfpu_start_'s STALLWAIT on the FPU for the same reason (MATH_SFPU already orders the section's
// copies before its folds). Half-sync DEST only (the host selects this handshake only there).
//
// HELPER BYPASS: raw LLK instead of tile_regs_acquire / commit / wait / release and the library's SFPU calls. The
// compute API has no SFPU thread at all (MATH(...) / PACK(...) / UNPACK(...) emit nothing on TRISC3, the DEST handshake
// is math -> pack only), so neither a three-stage DEST handshake nor an SFPU call issued from TRISC3 is expressible
// with it. Measured faster on ResNet-50's stem pool (batch 16) than the folds on the math thread (tile_regs_* +
// fold_max_n_tile).
//
// HELPER BYPASS: the SFPU thread's section end is not the drain + post pair that llk_math_dest_section_done-style
// handoff implies. On a 32-bit DEST the SFPU_PACK post of section n is deferred to section n + 1's first SFPU op
// (behind its first row pair, which the SFPU runs in order after n's last store), unless the RISC reads MATH_SFPU as
// zero at n + 1's wait (ckernel::semaphore_read: math has not handed n + 1 over yet), when it is posted at once behind
// the drain, so a packer never waits on math. The last section's post comes behind a drain after the loops
// (st_sfpu_finish_). A whole face's SETRWC face step is skipped when no partial face follows (the dest counter is on
// the next face already). No compute-API call expresses a deferred semaphore post, a RISC-side semaphore read or a
// skipped face step. Measured a little faster on ResNet-50's stem pool (batch 16), and no slower on small images.
// Every per-NEO flag is thread_local: a plain global in a Quasar TRISC kernel is one L1 word for the cluster's four
// NEOs.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"

#ifdef TRISC_ISOLATE_SFPU
#define SFPU_T(...) __VA_ARGS__
#include "ckernel_sfpu.h"
#include "llk_sync.h"
#include "llk_math_eltwise_binary_sfpu_max_min.h"
#else
#define SFPU_T(...)
#endif

constexpr std::uint32_t ST_SEM_MATH_SFPU = 5;  // free on Quasar: the LLK names 1, 3, 4 and 7
constexpr std::uint32_t ST_SEM_SFPU_PACK = 6;
constexpr std::uint32_t ST_SEM_MAX = 2;  // two DEST sections (half sync)
#ifdef TRISC_ISOLATE_SFPU
constexpr bool ST_BANK_BY_OFFSET = DST_ACCUM_MODE;  // a 32-bit DEST's halves are 256 rows: both within the address
#endif

#ifdef TRISC_MATH
// Once, before the first section: the semaphore this thread posts.
inline void st_math_init() { _llk_sync_init_(ST_SEM_MATH_SFPU, ST_SEM_MAX, 0); }

// tile_regs_commit for the SFPU-thread handshake: hand the section to the SFPU thread (and count it in flight for the
// packer's release), then flip this thread's section base. Every wait is on the FPU alone. Both posts behind one drain
// of the FPU (ttsim takes neither a STALLWAIT on SYNC | CFG nor a SEMPOST of two semaphores at once).
inline void st_math_commit() {
    static_assert(DST_SYNC_MODE == DstSync::SyncHalf, "SFPU_THREAD: half-sync DEST");
    TTI_STALLWAIT(ckernel::p_stall::STALL_SYNC, 0, 0, ckernel::p_stall::MATH);
    TTI_SEMPOST(0, ckernel::trisc::semaphore::t6_sem(ckernel::trisc::semaphore::MATH_PACK));
    TTI_SEMPOST(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_MATH_SFPU));
    _llk_sync_advance_dest_section_<ckernel::TRISC_ID, DST_ACCUM_MODE, ckernel::p_stall::MATH>();
}
#endif

#ifdef TRISC_PACK
// tile_regs_wait: the SFPU thread's folds, not math's copies, make a section ready to pack.
inline void st_pack_wait() {
    TTI_SEMWAIT(ckernel::p_stall::STALL_TDMA, ckernel::p_stall::STALL_ON_ZERO, 0,
                ckernel::trisc::semaphore::t6_sem(ST_SEM_SFPU_PACK));
}
// tile_regs_release (llk_pack_dest_section_done -> _llk_pack_dest_semaphore_section_done_, half sync) with SFPU_PACK's
// count taken beside MATH_PACK's, behind the library's one drain of the packer.
inline void st_pack_release() {
    static_assert(DST_SYNC_MODE == DstSync::SyncHalf, "SFPU_THREAD: half-sync DEST");
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::NOTHING, ckernel::p_stall::NOTHING,
                  ckernel::p_stall::PACK);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TT_ZEROACC(ckernel::p_zeroacc::CLR_HALF, DST_ACCUM_MODE, 0, ckernel::ADDR_MOD_7,
               ckernel::trisc::dest_register_offset != 0);
    TTI_SEMGET(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_SFPU_PACK));
    TTI_SEMGET(0, ckernel::trisc::semaphore::t6_sem(ckernel::trisc::semaphore::MATH_PACK));
    ckernel::trisc::_update_dest_register_offset_<DST_ACCUM_MODE>();
    ckernel::trisc::_set_packer_dest_registers_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
}
#endif

#ifdef TRISC_ISOLATE_SFPU
namespace ckernel::sfpu {

// The SFPU thread's setup: its semaphore, the SFPU config and addressing (ADDR_MOD_7 loads, ADDR_MOD_6 stores with
// dest.incr = 2, binary_max_tile_init's), and its section base on bank 0.
// The SFPU_PACK post of section n is not issued behind a drain of the SFPU at the end
// of n, but by the next SFPU op (section n + 1's fold or fill) behind its first SFPU instructions, which the SFPU runs
// in order after n's last store; math's count is taken at the start of the section, right behind the SEMWAIT. A 16-bit
// DEST (the base flipped by a config write, which needs the SFPU idle) keeps the drain.
inline thread_local bool st_post_pending_ = false;  // per NEO: a plain global is one L1 word for all four NEOs
// The pending post of the previous section, issued by the op that follows it on the SFPU.
inline void st_post_flush_() {
    if (st_post_pending_) {
        TTI_SEMPOST(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_SFPU_PACK));
        st_post_pending_ = false;
    }
}
// After the SFPU thread's last section: its post, behind a drain.
inline void st_sfpu_finish_() {
    if (st_post_pending_) {
        TTI_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::WAIT_SFPU);
        TTI_SEMPOST(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_SFPU_PACK));
        st_post_pending_ = false;
    }
}

// The bank offset is the firmware's thread_local, kept from the program before: math (_llk_math_pack_sync_init_) and
// pack (llk_pack_dest_init) zero theirs at init, and so does this thread. Without it a call whose NEO
// ran an odd number of DEST sections left this thread on bank 1 for the next call, whose math and packer start on bank
// 0 (the second dispatch of a 2x2 stride-1 pool died with `dest_row_bank: row=512`; the first was exact).
inline void st_sfpu_init_() {
    ckernel::trisc::_reset_dest_register_offset_();
    st_post_pending_ = false;
    _llk_sync_init_(ST_SEM_SFPU_PACK, ST_SEM_MAX, 0);
    llk_math_eltwise_binary_sfpu_binary_max_min_init();
    ckernel::trisc::_set_dest_section_base_<ckernel::TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());
}

// Before a section's folds: hold this thread's SFPU instructions until math handed the section over.
inline void st_sfpu_wait_() {
    // The previous section's post is left behind this section's first row pair only when math has handed
    // this section over already (the SEMWAIT below then passes at once); otherwise it is issued now, behind a drain, so
    // the packer does not wait for math's next section. Read at the last moment on the RISC: math's count only rises
    // outside this thread (this thread took its count for the previous section already), so a non-zero read is final.
    if (ST_BANK_BY_OFFSET && st_post_pending_ && ckernel::semaphore_read(ST_SEM_MATH_SFPU) == 0) {
        TTI_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::WAIT_SFPU);
        TTI_SEMPOST(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_SFPU_PACK));
        st_post_pending_ = false;
    }
    TTI_SEMWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::STALL_ON_ZERO, 0,
                ckernel::trisc::semaphore::t6_sem(ST_SEM_MATH_SFPU));
    if constexpr (ST_BANK_BY_OFFSET) {
        TTI_SEMGET(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_MATH_SFPU));
    }
}

// After a section's folds: hand it to the packer once the SFPU drained, take math's count, move to the other bank.
inline void st_sfpu_done_() {
    static_assert(DST_SYNC_MODE == DstSync::SyncHalf, "SFPU_THREAD: half-sync DEST");
    if constexpr (ST_BANK_BY_OFFSET) {
        st_post_pending_ = true;
        ckernel::trisc::_update_dest_register_offset_<DST_ACCUM_MODE>();
        return;
    }
    TTI_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::WAIT_SFPU);
    TTI_SEMPOST(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_SFPU_PACK));
    TTI_SEMGET(0, ckernel::trisc::semaphore::t6_sem(ST_SEM_MATH_SFPU));
    if constexpr (ST_BANK_BY_OFFSET) {
        ckernel::trisc::_update_dest_register_offset_<DST_ACCUM_MODE>();
    } else {
        _llk_sync_advance_dest_section_<ckernel::TRISC_ID, DST_ACCUM_MODE, p_stall::WAIT_SFPU>();
    }
}

// The open section's bank, as a DEST row offset of the SFPU's loads and stores (0 where the base itself flips).
inline std::uint32_t st_bank_() {
    if constexpr (ST_BANK_BY_OFFSET) {
        return ckernel::trisc::_get_dest_buffer_base_();
    }
    return 0;
}

constexpr std::uint32_t ST_SWAP_IMM12_FP32 = 0x1;  // SFPSWAP imm12 bit 0: compare as fp32 (sfpu_max_fold.h)

// fold_max_tile_ (sfpu_max_fold.h) on the SFPU thread: the same instructions, without _llk_math_eltwise_sfpu_start_
// (its section-base write and its STALLWAIT on the FPU), each load and store offset by the open bank.
template <std::uint32_t N>
inline void st_fold_max_tile_(const std::uint32_t (&in)[N], const std::uint32_t out, const std::uint32_t rows) {
    static_assert(N >= 2 && N <= 4, "LREG0..3 hold the operands");
    constexpr std::uint32_t LEN = 2 * N;
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
    const std::uint32_t bank = st_bank_();
    TTI_REPLAY(0, LEN, 0, 0, 0, 1);  // record the next LEN instructions
    TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, bank + in[0] * tile_stride);
#pragma GCC unroll 4
    for (std::uint32_t j = 1; j < N; ++j) {
        TT_SFPLOAD(j, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, bank + in[j] * tile_stride);
        TT_SFPSWAP(ST_SWAP_IMM12_FP32, j, j - 1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    }
    TT_SFPSTORE(N - 1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0, bank + out * tile_stride);
    // The tile's first row pair, then the previous section's post (behind its SFPU instructions), then the rest.
    TTI_REPLAY(0, LEN, 0, 0, 0, 0);
    st_post_flush_();
    if (rows >= 32) {
        // The whole tile: no face steps, the dest counter is on the next face after a face's row pairs.
#pragma GCC unroll 7
        for (std::uint32_t d = 1; d < SFPU_ITERATIONS; ++d) {
            TTI_REPLAY(0, LEN, 0, 0, 0, 0);
        }
#pragma GCC unroll 0
        for (std::uint32_t face = 1; face < 4; ++face) {
#pragma GCC unroll 8
            for (std::uint32_t d = 0; d < SFPU_ITERATIONS; ++d) {
                TTI_REPLAY(0, LEN, 0, 0, 0, 0);
            }
        }
    } else {
        const std::uint32_t top = rows >= 16 ? SFPU_ITERATIONS : 2 * ((rows + 3) / 4);
        const std::uint32_t bottom = rows <= 16 ? 0 : 2 * ((rows - 13) / 4);
        std::uint32_t d0 = 1;  // face 0's first row pair is replayed above (top >= 2 for every rows >= 1)
#pragma GCC unroll 0
        for (std::uint32_t face = 0; face < 4; ++face) {
            const std::uint32_t iterations = face < 2 ? top : bottom;
            if (iterations == 0) {
                break;
            }
#pragma GCC unroll 0
            for (std::uint32_t d = d0; d < iterations; ++d) {
                TTI_REPLAY(0, LEN, 0, 0, 0, 0);
            }
            d0 = 0;
            // A whole face leaves the dest counter on the next face, but the face step is relative to the carriage-return
            // register, which only the step moves: a step skipped before a step taken sends the later one back a face (a
            // 17..28-row fold refolded face 1 in place of face 3). So the steps are skipped only when no partial face
            // follows: rows <= 16 (faces 2-3 absent) or rows >= 29 (every face whole).
            if (iterations != SFPU_ITERATIONS || (bottom != 0 && bottom != SFPU_ITERATIONS)) {
                _llk_math_eltwise_sfpu_inc_dst_face_addr_();
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// vsh_fill_neg_inf_tile_ (vsh_direct.h) on the SFPU thread, without the FPU stall.
inline void st_fill_neg_inf_tile_(const std::uint32_t out) {
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0xFF80);
#pragma GCC unroll 0
    for (std::uint32_t face = 0; face < 4; ++face) {
#pragma GCC unroll 8
        for (std::uint32_t d = 0; d < SFPU_ITERATIONS; ++d) {
            TT_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0, st_bank_() + out * tile_stride);
        }
        if (face == 0) {
            st_post_flush_();  // the previous section's post behind this op's first SFPU instructions
        }
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
#endif

// acc = max(acc, first, ..., first + n - 1) on the SFPU thread (n = 1..3).
ALWI void st_fold_max_n_tile(uint32_t acc, uint32_t first, uint32_t n, uint32_t rows) {
    SFPU_T((n == 1   ? ckernel::sfpu::st_fold_max_tile_<2>({acc, first}, acc, rows)
            : n == 2 ? ckernel::sfpu::st_fold_max_tile_<3>({acc, first, first + 1}, acc, rows)
                     : ckernel::sfpu::st_fold_max_tile_<4>({acc, first, first + 1, first + 2}, acc, rows)));
}
ALWI void st_fill_neg_inf_tile(uint32_t out) { SFPU_T((ckernel::sfpu::st_fill_neg_inf_tile_(out))); }
// After the SFPU thread's last section: the post it still owes the packer.
ALWI void st_sfpu_finish() { SFPU_T((ckernel::sfpu::st_sfpu_finish_())); }
