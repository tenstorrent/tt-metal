// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "experimental/llk_ozaki_sync.h"
#include "llk_defs.h"
#include "sanitizer/api.h"
#ifdef TRISC_PACK
#include "llk_pack_common_api.h"
#include "sfpu/experimental/ckernel_sfpu_ozaki.h"
#endif

namespace ckernel {

inline constexpr std::uint32_t kOzakiSlicePipeSem = semaphore::UNPACK_MATH_DONE;
// NOTE: `kOzakiSliceUnpackSem` and `kOzakiPackGeluSem` intentionally alias `semaphore::PACK_DONE`
// with different max values (15 vs 1) and protocols. They are mutually exclusive:
//   - Callers using pack-thread GELU overlap (`llk_math_ozaki_pack_gelu_pipe_init`) MUST initialize
//     the slice pipe with `USE_PACK_UNPACK_SEM = false` and MUST NOT call
//     `llk_unpack_ozaki_slice_pipe_acquire` or `llk_pack_ozaki_slice_pipe_signal_unpack`.
//   - Callers initializing `llk_math_ozaki_slice_pipe_init<true>()` MUST NOT use the pack-GELU pipe.
inline constexpr std::uint32_t kOzakiSliceUnpackSem = semaphore::PACK_DONE;
inline constexpr std::uint32_t kOzakiPackGeluSem = semaphore::PACK_DONE;

#ifdef TRISC_MATH

template <bool is_fp32_dest_acc_en>
inline void llk_math_ozaki_clear_dest_half(const std::uint32_t half) {
    static_assert(DST_SYNC_MODE == DstSync::SyncFull, "llk_math_ozaki_clear_dest_half requires DstSync::SyncFull");
    SAN_HOOK(unsupported());
    _llk_math_ozaki_clear_dest_half_<is_fp32_dest_acc_en>(half);
}

inline void llk_math_ozaki_wait_sfpu() { _llk_math_ozaki_wait_sfpu_(); }

inline void llk_math_ozaki_wait_sfpu_cfg() { _llk_math_ozaki_wait_sfpu_cfg_(); }

// Mutually exclusive with `llk_math_ozaki_pack_gelu_pipe_init` when `USE_PACK_UNPACK_SEM == true`
// because both initialize and operate on `semaphore::PACK_DONE`.
template <bool USE_PACK_UNPACK_SEM>
inline void llk_math_ozaki_slice_pipe_init() {
    _llk_ozaki_sem_init_<kOzakiSlicePipeSem>(2 /*max_val*/);
    if constexpr (USE_PACK_UNPACK_SEM) {
        _llk_ozaki_sem_init_<kOzakiSliceUnpackSem>(15 /*max_val*/);
    }
}

inline void llk_math_ozaki_slice_pipe_wait() { _llk_math_ozaki_sem_wait_not_full_<kOzakiSlicePipeSem>(); }

template <bool WAIT_SFPU>
inline void llk_math_ozaki_slice_pipe_post() {
    _llk_math_ozaki_sem_post_<kOzakiSlicePipeSem, WAIT_SFPU>();
}

// Mutually exclusive with `llk_math_ozaki_slice_pipe_init<true>()` because both initialize and
// operate on `semaphore::PACK_DONE`. Safe to combine with `llk_math_ozaki_slice_pipe_init<false>()`.
inline void llk_math_ozaki_pack_gelu_pipe_init() { _llk_ozaki_sem_init_<kOzakiPackGeluSem>(1 /*max_val*/); }

inline void llk_math_ozaki_pack_gelu_pipe_wait() { _llk_math_ozaki_sem_wait_not_full_<kOzakiPackGeluSem>(); }

inline void llk_math_ozaki_pack_gelu_pipe_post() { _llk_math_ozaki_sem_post_<kOzakiPackGeluSem, true /*WAIT_SFPU*/>(); }

#endif  // TRISC_MATH

#ifdef TRISC_UNPACK

inline void llk_unpack_ozaki_slice_pipe_acquire() { _llk_unpack_ozaki_sem_acquire_<kOzakiSliceUnpackSem>(); }

#endif  // TRISC_UNPACK

#ifdef TRISC_PACK

template <bool is_fp32_dest_acc_en>
inline void llk_pack_ozaki_dest_section_done_preserve() {
    static_assert(
        DST_SYNC_MODE == DstSync::SyncFull,
        "llk_pack_ozaki_dest_section_done_preserve requires DstSync::SyncFull");
    SAN_HOOK(unsupported());
    _llk_pack_dest_section_done_<DST_SYNC_MODE, is_fp32_dest_acc_en, false /*clear_dest*/>();
}

inline void llk_pack_ozaki_wait_sfpu() { _llk_pack_ozaki_wait_sfpu_tdma_(); }

inline void llk_pack_ozaki_slice_pipe_wait() { _llk_pack_ozaki_sem_wait_tdma_<kOzakiSlicePipeSem>(); }

inline void llk_pack_ozaki_slice_pipe_signal_unpack() { _llk_pack_ozaki_sem_post_<kOzakiSliceUnpackSem>(); }

inline void llk_pack_ozaki_slice_pipe_release() { _llk_pack_ozaki_sem_get_<kOzakiSlicePipeSem>(); }

inline void llk_pack_ozaki_gelu_begin() {
    SAN_HOOK(unsupported());
    sfpu::_ozaki_pack_gelu_begin_();
}

inline void llk_pack_ozaki_gelu_tile(const std::uint32_t tile_idx) {
    SAN_HOOK(unsupported());
    sfpu::_ozaki_pack_gelu_tile_(tile_idx);
}

inline void llk_pack_ozaki_gelu_end() {
    SAN_HOOK(unsupported());
    sfpu::_ozaki_pack_gelu_end_();
}

inline void llk_pack_ozaki_gelu_pipe_wait() { _llk_pack_ozaki_sem_wait_sfpu_<kOzakiPackGeluSem>(); }

inline void llk_pack_ozaki_gelu_pipe_release() { _llk_pack_ozaki_sem_get_<kOzakiPackGeluSem>(); }

#endif  // TRISC_PACK

}  // namespace ckernel
