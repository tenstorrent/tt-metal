// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention, the TRISC3 form (scaled_dot_product_attention_compute_t3.cpp): the exponential on
// the NEO's fourth thread (TRISC3, ISOLATE_SFPU) through the SrcS pipeline (UNP_S -> SrcS -> SFPU -> PACK1 -> L1),
// and the synchronization it needs. On TRISC3 a DataflowBuffer is an id only (dataflow_buffer.h,
// DFB_IS_COMPUTE_MATH), so nothing of the ring protocol reaches it. Each hand-off counts groups of score tiles (the
// kernel's group_end; at most 15 outstanding, a semaphore's maximum, at which a post would stall its thread):
//
//   SEM_S_READY (pack -> TRISC3)   the pack thread posts once a group's S - m is in L1 (STALLWAIT PACK0 + SEMPOST);
//                                  TRISC3 polls it on the RISC and takes it (SEMGET).
//   SEM_P_READY (TRISC3 -> unpack) TRISC3 posts once the group's P is in L1 (STALLWAIT PACK1 + SEMPOST); the unpack
//                                  thread SEMWAITs on it before the group's first PV unpack and takes it after the
//                                  last.
//   SFPU ownership (math <-> TRISC3) the SFPU is one unit per NEO and its lane state is shared by the two threads that
//                                  drive it (the simulator aborts on a math-thread SFPCONFIG issued while TRISC3's exp
//                                  has lanes disabled). TRISC3 owns it; the math thread borrows it around each of its
//                                  own SFPU groups: sfpu_acquire() posts SEM_SFPU_REQ and SEMWAITs (SFPU class) on
//                                  SEM_SFPU_GRANT; TRISC3 polls the request between two of its tiles (and while it
//                                  waits), posts the grant once its own SFPU work has drained and waits for the math
//                                  thread's sfpu_release() (STALLWAIT SFPU + SEMGET) to bring it back to 0. TRISC3
//                                  knows how many requests the math thread makes (the same closed form) and serves them
//                                  all before it ends. (The mailbox's not-empty status, the natural request channel, is
//                                  not modelled by the simulator: tensix_mailbox_rd32 offset 0x4 is unsupported.)
//   ring addresses                 TRISC3 learns the L1 address of its NEO's first entry of a ring from the unpack
//                                  thread's mailbox (DataflowBuffer::get_tile_address, made by all four threads).
// No thread of the NEO may take a blocking DataflowBuffer::wait_front while TRISC3 runs: its RISC poll of the SYNC
// busy bit (wait_sync_idle) does not return until the SrcS pipeline pauses (one wait a score tile would hold the
// subtract to one tile an exponential). The kernel waits in the unpack stream instead (front::wait_stream).
//
// Semaphores 5, 6, 2 and 0 are free: tt-metal's Quasar LLK uses 1, 3, 4 and 7 (ckernel_trisc_common.h).

#pragma once

#include <cstdint>

#if defined(TRISC_ISOLATE_SFPU) || defined(TRISC_PACK) || defined(TRISC_UNPACK) || defined(TRISC_MATH)
#include "llk_sync.h"
#endif

namespace srcs_sync {

constexpr uint8_t SEM_S_READY = 5;
constexpr uint8_t SEM_P_READY = 6;
constexpr uint8_t SEM_SFPU_GRANT = 2;
constexpr uint8_t SEM_SFPU_REQ = 0;
constexpr uint32_t SEM_ROWS_MAX = 15;

// --- math thread ---------------------------------------------------------------------------------------------
// Once, before the first sfpu_acquire(): the grant starts at 0 with Max 1, the request at 0. The SEMINITs are the math
// thread's own, so no wait of the grant is pending when they land, and they precede its first request post.
inline void sfpu_math_init() {
#if defined(TRISC_MATH)
    _llk_sync_init_(SEM_SFPU_GRANT, 1, 0);
    _llk_sync_init_(SEM_SFPU_REQ, SEM_ROWS_MAX, 0);
#endif
}
inline void sfpu_acquire() {
#if defined(TRISC_MATH)
    _llk_sync_post_(SEM_SFPU_REQ);
    _llk_sync_wait_<ckernel::p_stall::STALL_SFPU, ckernel::p_stall::STALL_ON_ZERO>(SEM_SFPU_GRANT);
#endif
}
inline void sfpu_release() {
#if defined(TRISC_MATH)
    _llk_sync_get_<ckernel::p_stall::SFPU1>(SEM_SFPU_GRANT);
#endif
}

// --- pack thread ---------------------------------------------------------------------------------------------
inline void pack_init_s_ready() {
#if defined(TRISC_PACK)
    _llk_sync_init_(SEM_S_READY, SEM_ROWS_MAX, 0);
#endif
}
inline void pack_post_s_ready() {
#if defined(TRISC_PACK)
    _llk_sync_post_<ckernel::p_stall::PACK0>(SEM_S_READY);
#endif
}

// --- unpack thread -------------------------------------------------------------------------------------------
inline void unpack_wait_p_ready() {
#if defined(TRISC_UNPACK)
    _llk_sync_wait_<ckernel::p_stall::STALL_UNPACK, ckernel::p_stall::STALL_ON_ZERO>(SEM_P_READY);
#endif
}
inline void unpack_take_p_ready() {
#if defined(TRISC_UNPACK)
    _llk_sync_get_<ckernel::p_stall::UNPACK0, ckernel::p_stall::UNPACK1>(SEM_P_READY);
#endif
}

// --- TRISC3 --------------------------------------------------------------------------------------------------
#if defined(TRISC_ISOLATE_SFPU)
struct Owner {
    uint32_t served = 0;

    // Serve the math thread's pending requests; between two of TRISC3's tiles or while it waits.
    inline void serve() {
        while (ckernel::semaphore_read(SEM_SFPU_REQ) != 0) {
            _llk_sync_get_(SEM_SFPU_REQ);
            _llk_sync_post_<ckernel::p_stall::SFPU1>(SEM_SFPU_GRANT);  // after TRISC3's own SFPU work drained
            ckernel::wait_sync_idle();                                  // both have landed before the polls
            while (ckernel::semaphore_read(SEM_SFPU_GRANT) != 0) {
            }
            ++served;
        }
    }
    inline void wait_s_ready() {
        while (ckernel::semaphore_read(SEM_S_READY) == 0) {
            serve();
        }
        _llk_sync_get_(SEM_S_READY);
    }
    inline void post_p_ready() {
        _llk_sync_post_<ckernel::p_stall::PACK1>(SEM_P_READY);
        ckernel::wait_sync_idle();  // the S_READY get has retired before the next poll
    }
    // All the math thread's `requests` have been served.
    inline void finish(uint32_t requests) {
        while (served < requests) {
            serve();
        }
    }
};

inline void trisc3_init() { _llk_sync_init_(SEM_P_READY, SEM_ROWS_MAX, 0); }
#endif

}  // namespace srcs_sync
