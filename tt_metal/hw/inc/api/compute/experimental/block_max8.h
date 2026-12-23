// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if !defined(ARCH_BLACKHOLE) && !defined(ARCH_WORMHOLE)
#error "experimental/block_max8.h is supported on Blackhole and Wormhole only"
#else

#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "experimental/llk_sfpu/llk_math_block_max8.h"
#ifdef ARCH_BLACKHOLE
#include "experimental/llk_math_block_max8_fpu_api.h"
#endif
#endif
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
#include "experimental/llk_unpack_block_max8_fpu_api.h"
#endif

namespace ckernel {

/**
 * @brief Initialize BF16 group-of-eight max pooling on the math thread.
 *
 * Call before block_max8. The SFPU reads DST directly and needs no unpack
 * operation. The caller owns DST acquire/commit/wait/release and CB publication.
 */
ALWI void block_max8_init() { MATH((llk_math_block_max8_init<DST_ACCUM_MODE>())); }

/**
 * @brief Replace one DST tile with 128 contiguous block maxima in place.
 *
 * The input is a logical 32x32 BF16 tile. Each group of eight consecutive scores
 * produces one maximum. Invalid scores are masked to negative infinity before
 * pooling. The first eight physical DST rows contain the result; the original
 * scores and the rest of the tile are not preserved. Pack using the existing
 * row-pack compute API configured for eight rows.
 * Use BF16 DST with SyncHalf or SyncFull throughout the call; runtime FP32
 * accumulation is unsupported. Values outside the documented
 * argument ranges are unsupported; release builds do not validate or clamp them.
 * @param dst_index Runtime tile index in the acquired BF16 DST (0 through 7 with SyncHalf, 0 through 15 with SyncFull).
 * @param valid_scores Valid row-major prefix length, from zero through 1024; defaults to the full tile.
 */
ALWI void block_max8(uint32_t dst_index, uint32_t valid_scores = TILE_R_DIM * TILE_C_DIM) {
    MATH((llk_math_block_max8<DST_ACCUM_MODE>(dst_index, valid_scores)));
}

// The FPU (GMPOOL) variant is Blackhole only.
#ifdef ARCH_BLACKHOLE
/**
 * @brief Initialize the FPU (GMPOOL) variant of block_max8 on the math thread.
 *
 * Call before block_max8_fpu. Same requirements as block_max8_init.
 */
ALWI void block_max8_fpu_init() { MATH((llk_math_block_max8_fpu_init<DST_ACCUM_MODE>())); }

/**
 * @brief FPU (GMPOOL) variant of block_max8, with the same arguments and result layout.
 *
 * Unlike block_max8, this also runs on the unpack thread: it queues SrcA cleared to
 * negative infinity and SrcB cleared to 1.0, which this call consumes on the math
 * thread. The math thread must consume any earlier unpacked operand first, as
 * copy_tile does. A block whose maximum is -0.0 or a denormal returns +0.0, because
 * GMPOOL flushes inputs with a zero exponent.
 * Use BF16 DST with SyncHalf or SyncFull throughout the call; runtime FP32
 * accumulation is unsupported. Values outside the documented
 * argument ranges are unsupported; release builds do not validate or clamp them.
 * @param dst_index Runtime tile index in the acquired BF16 DST (0 through 7 with SyncHalf, 0 through 15 with SyncFull).
 * @param valid_scores Valid row-major prefix length, from zero through 1024; defaults to the full tile.
 */
ALWI void block_max8_fpu(uint32_t dst_index, uint32_t valid_scores = TILE_R_DIM * TILE_C_DIM) {
    UNPACK((llk_unpack_block_max8_fpu()));
    MATH((llk_math_block_max8_fpu<DST_ACCUM_MODE>(dst_index, valid_scores)));
}

/**
 * @brief Out-of-place FPU (GMPOOL) block max: pool DST tile dst_index into tile dst_index + 1 and keep the source tile.
 *
 * All 1024 scores are pooled, with no valid-score mask. Each group of eight
 * consecutive physical lanes produces one maximum. Block h of physical face row i
 * in face g lands in lane i of physical row 16g + 4h of tile dst_index + 1, so a
 * full-tile pack puts it at element 256g + 64h + i. The other rows of tile
 * dst_index + 1 are overwritten with scratch values. Like block_max8_fpu, this
 * also runs on the unpack thread, and the math thread must consume any earlier
 * unpacked operand first. A block whose maximum is -0.0 or a denormal returns +0.0.
 * No init call is needed.
 * Use BF16 DST with SyncHalf or SyncFull throughout the call; runtime FP32
 * accumulation is unsupported. Values outside the documented
 * argument ranges are unsupported; release builds do not validate or clamp them.
 * @param dst_index Runtime source tile index in the acquired BF16 DST (0 through 6 with SyncHalf, 0 through 14 with
 *        SyncFull).
 */
ALWI void block_max8_fpu_out_of_place(uint32_t dst_index) {
    UNPACK((llk_unpack_block_max8_fpu()));
    MATH((llk_math_block_max8_fpu_out_of_place<DST_ACCUM_MODE>(dst_index)));
}
#endif  // ARCH_BLACKHOLE

}  // namespace ckernel

#endif
