// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute-API layer for exact-FP32 Ozaki matmul and weight slicing (Blackhole only).
// The SFPU and Tensix synchronization primitives live in:
//   - `tt_llk_blackhole/common/inc/sfpu/experimental/ckernel_sfpu_ozaki.h`
//   - `tt_llk_blackhole/llk_lib/experimental/llk_ozaki_sync.h`
//   - `llk_api/experimental/llk_sfpu/llk_math_ozaki.h`
//   - `llk_api/experimental/llk_ozaki_api.h`

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"

#if defined(ARCH_BLACKHOLE)
#include "experimental/llk_ozaki_api.h"
#if defined(TRISC_MATH)
#include "experimental/llk_sfpu/llk_math_ozaki.h"
#endif
#endif

namespace ckernel {

enum class OzakiBinop : std::uint32_t {
    SUB = 0u,
    ADD = 1u,
    MUL = 2u,
};

#if defined(ARCH_BLACKHOLE)

// Reset SFPU configuration register before Ozaki SFPU operations.
// Relies on the ADDR_MOD_6/7 invariants established by compute_kernel_hw_startup.
ALWI void ozaki_sfpu_init() { MATH((llk_math_ozaki_sfpu_init())); }

// Program the Blackhole SFPLOADMACRO (or DISABLE_SFPLOADMACRO fallback) binary tile op.
// Ordering contract: `ozaki_binop_cfg` must be followed by `ozaki_binop_load_replay` before any
// `ozaki_binop_tile_fast` call (required for identical semantics under `DISABLE_SFPLOADMACRO`,
// where the selected op is recorded directly into the replay buffer).
ALWI void ozaki_binop_cfg(const OzakiBinop op) { MATH((llk_math_ozaki_binop_cfg(static_cast<std::uint32_t>(op)))); }

// Execute the configured binary op across all 32 vectors of two FP32 DEST tiles separated by
// `TILE_STRIDE` tiles (`REVERSE == false`: DEST[base] op= DEST[base + TILE_STRIDE];
// `REVERSE == true`: DEST[base + TILE_STRIDE] op= DEST[base]).
// Note: overwrites the preloaded replay buffer; call `ozaki_binop_load_replay` again before
// resuming `ozaki_binop_tile_fast`.
template <int TILE_STRIDE, bool REVERSE = false>
ALWI void ozaki_binop_tile(const std::uint32_t base_dst_index) {
    MATH((llk_math_ozaki_binop_d<TILE_STRIDE, REVERSE>(base_dst_index)));
}

// Preload the binary-op replay buffer once before a loop of `ozaki_binop_tile_fast` calls.
// Must be called after `ozaki_binop_cfg` (and after any `ozaki_binop_tile` call) before calling
// `ozaki_binop_tile_fast`.
template <int TILE_STRIDE, bool REVERSE = false>
ALWI void ozaki_binop_load_replay() {
    MATH((llk_math_ozaki_binop_load_replay<TILE_STRIDE, REVERSE>()));
}

// Execute the preloaded binary-op replay buffer across all 32 vectors of one FP32 DEST tile.
// Requires `ozaki_binop_cfg` followed by `ozaki_binop_load_replay` (with no intervening
// `ozaki_binop_tile` or `ozaki_binop_cfg`).
ALWI void ozaki_binop_tile_fast(const std::uint32_t base_dst_index) {
    MATH((llk_math_ozaki_binop_d_fast(base_dst_index)));
}

// Compute per-column max(|x|) across all 32 rows of DEST[0] and broadcast back to all 32 rows.
ALWI void ozaki_colmax_abs_bcast_dst0() { MATH((llk_math_ozaki_colmax_abs_bcast_dst0())); }

// Compute exact power-of-two inv_scale (DEST[1]) and scale (DEST[2]) from column maxes in DEST[0].
ALWI void ozaki_pow2_col_scale_from_dst0() { MATH((llk_math_ozaki_pow2_col_scale_from_dst0())); }

// Slice FP32 weight tile DEST[0] into `NUM_SLICES` fixed-point `BITS_PER_SLICE`-bit slices with
// power-of-two per-column scales folded in (slices 0..NUM_SLICES-2 -> DEST[3..], final -> DEST[0]).
template <int NUM_SLICES, int BITS_PER_SLICE>
ALWI void ozaki_slice_b_pow2_tile() {
    MATH((llk_math_ozaki_slice_b_pow2_tile<NUM_SLICES, BITS_PER_SLICE>()));
}

// Apply exact-FP32 two-phase minimax polynomial GELU in place on FP32 DEST tile `dst_index`.
ALWI void ozaki_gelu3_tile(const std::uint32_t dst_index) { MATH((llk_math_ozaki_gelu3_tile(dst_index))); }

// Release the current DEST section from PACK without clearing DEST (used when subsequent slices
// or rows preserve data in DEST). Enforces `DST_SYNC_MODE == DstSync::SyncFull` via `static_assert`.
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void ozaki_tile_regs_release_preserve_dest() {
    PACK((llk_pack_ozaki_dest_section_done_preserve<is_fp32_dest_acc_en>()));
}

// Clear one half (0 -> DEST[0..3], 1 -> DEST[4..7] in FP32 DEST mode) from MATH while preserving
// the opposite half. Enforces `DST_SYNC_MODE == DstSync::SyncFull` via `static_assert`.
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void ozaki_clear_dest_half(const std::uint32_t half) {
    MATH((llk_math_ozaki_clear_dest_half<is_fp32_dest_acc_en>(half)));
}

// Wait for in-flight SFPU operations to drain before MATH / CFG / PACK-TDMA instructions.
ALWI void ozaki_math_wait_sfpu() { MATH((llk_math_ozaki_wait_sfpu())); }
ALWI void ozaki_math_wait_sfpu_cfg() { MATH((llk_math_ozaki_wait_sfpu_cfg())); }
ALWI void ozaki_pack_wait_sfpu() { PACK((llk_pack_ozaki_wait_sfpu())); }

// Phase-1 A-slicing 2-half DEST ping-pong synchronization across MATH, PACK, and UNPACK.
// Note: when `USE_PACK_UNPACK_SEM == true`, this initializes `semaphore::PACK_DONE` for the
// PACK -> UNPACK L1 handoff (`ozaki_slice_pipe_pack_signal_unpack` / `ozaki_slice_pipe_unpack_acquire`)
// and is mutually exclusive with `ozaki_pack_gelu_pipe_init()` (which also uses `semaphore::PACK_DONE`).
// Kernels enabling pack-thread GELU overlap must pass `USE_PACK_UNPACK_SEM = false`.
template <bool USE_PACK_UNPACK_SEM>
ALWI void ozaki_slice_pipe_init() {
    MATH((llk_math_ozaki_slice_pipe_init<USE_PACK_UNPACK_SEM>()));
}

ALWI void ozaki_slice_pipe_math_wait() { MATH((llk_math_ozaki_slice_pipe_wait())); }

template <bool WAIT_SFPU = false>
ALWI void ozaki_slice_pipe_math_post() {
    MATH((llk_math_ozaki_slice_pipe_post<WAIT_SFPU>()));
}

ALWI void ozaki_slice_pipe_unpack_acquire() { UNPACK((llk_unpack_ozaki_slice_pipe_acquire())); }

ALWI void ozaki_slice_pipe_pack_wait() { PACK((llk_pack_ozaki_slice_pipe_wait())); }
ALWI void ozaki_slice_pipe_pack_signal_unpack() { PACK((llk_pack_ozaki_slice_pipe_signal_unpack())); }
ALWI void ozaki_slice_pipe_pack_release() { PACK((llk_pack_ozaki_slice_pipe_release())); }

// Pack-thread GELU overlap synchronization and SFPU GELU execution (USE_LINOVL mode).
// Note: uses `semaphore::PACK_DONE` and is mutually exclusive with `ozaki_slice_pipe_init<true>()`
// (and `ozaki_slice_pipe_unpack_acquire` / `ozaki_slice_pipe_pack_signal_unpack`). Safe to combine
// with `ozaki_slice_pipe_init<false>()`.
ALWI void ozaki_pack_gelu_pipe_init() {
    MATH((llk_math_ozaki_pack_gelu_pipe_init()));
    PACK((llk_pack_ozaki_gelu_begin()));
}

ALWI void ozaki_pack_gelu_pipe_math_wait() { MATH((llk_math_ozaki_pack_gelu_pipe_wait())); }
ALWI void ozaki_pack_gelu_pipe_math_post() { MATH((llk_math_ozaki_pack_gelu_pipe_post())); }

ALWI void ozaki_pack_gelu_pipe_pack_wait() { PACK((llk_pack_ozaki_gelu_pipe_wait())); }
ALWI void ozaki_pack_gelu_tile(const std::uint32_t tile_idx) { PACK((llk_pack_ozaki_gelu_tile(tile_idx))); }
ALWI void ozaki_pack_gelu_pipe_pack_release() { PACK((llk_pack_ozaki_gelu_pipe_release())); }
ALWI void ozaki_pack_gelu_end() { PACK((llk_pack_ozaki_gelu_end())); }

#endif  // ARCH_BLACKHOLE

}  // namespace ckernel
