// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/experimental/reg_api.h"

namespace pf::retained {
#ifdef TRISC_MATH
#ifdef PAIR_STREAM
// The rest of the attention kernel clears DST on PACK. Switch ownership
// only after prior packs have retired, keeping the current half selected.
ALWI void drain() {
    tensix_sync();
    while (semaphore_read(semaphore::MATH_PACK) > 0) {
    }
}

ALWI void stop() {
    drain();
    _llk_math_clear_dest_section_<DstSync::SyncFull, DST_ACCUM_MODE>();
    tensix_sync();
}
#endif

ALWI void clear_scores() {
    static_assert(DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf);
    // Destination section flips leave the base of the acquired half
    // selected. Blackhole CLR_16 takes a bank-relative face, not a row.
    // Leave the upper eight faces (mix and threshold) valid.
#pragma GCC unroll 8
    for (uint32_t face = 0; face < 8; ++face) {
        TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, face);
    }
    TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
}
#endif

ALWI void start(uint32_t source, uint32_t bounds, uint32_t lane) {
    configure(source, IQ, LOGITS);
    copy_init(WEIGHTS);
    // Visit both halves even if the preceding run had odd length.
    // Wait for each one's previous pack, replace all its metadata, and
    // release it without a payload. There is no circular-buffer advance.
    for (uint32_t half = 0; half < 2; ++half) {
        tile_regs_acquire_math_clear();
        copy_tile(WEIGHTS, lane, 2);
        copy_tile(bounds, lane, 3);
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release_math_clear();
    }
    matmul_init(IQ, source, 1);
}

ALWI void acquire() {
    tile_regs_acquire();
    MATH((clear_scores()));
}

ALWI void finish_pair() {
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64>, 0, VectorMode::RC_custom)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32>, 1, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, LOGITS);
    pack_tile(1, LOGITS);
    tile_regs_release_math_clear();
}
}  // namespace pf::retained
