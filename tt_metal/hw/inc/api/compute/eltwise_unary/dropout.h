// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_dropout.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#ifndef ARCH_QUASAR
#include "ckernel_sfpu_rand_keyed.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs element-wise dropout on each element of a of a tile in DST register at index tile_index.
 * That is each element may be zeroed out based on a given probability or it may be scaled by a given
 * scale factor. The DST register buffer must be in acquired state via *acquire_dst* call. This
 * call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index      | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | probability     | A non-negative integer value representing dropout probability              | uint32_t | 0 to INT_MAX (float_probability * (double) INT_MAX)   | True     |
 * | scale_factor    | uint bitwise representation of 32 bit floating point scale factor          | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void dropout_tile(uint32_t idst, uint32_t probability, uint32_t scale_factor) {
#ifdef ARCH_BLACKHOLE
    // One call walks the 32 rows of the tile: the scale and the probability are loaded once per tile, not per face.
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_dropout,
        (APPROX, 32 /* ITERATIONS */),
        idst,
        VectorMode::None,
        probability,
        scale_factor));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_dropout, (APPROX), idst, VectorMode::RC, probability, scale_factor));
#endif
}

/**
 * This init should be called once in kernel
 */
ALWI void dropout_kernel_init(uint32_t seed = 0) {
    MATH(SFPU_UNARY_INIT_FN_ARGS(dropout, sfpu::dropout_init, (APPROX), seed));
}

// clang-format off
/**
 * Counter-based variant of dropout_tile: zeroes each element of the tile in DST register at index
 * idst, or scales it by scale_factor, based on a draw that is a pure function of (seed, tile_index,
 * position in the tile). The mask does not depend on which core computes the tile or on the SFPU
 * PRNG state, so re-running with the same seed and tile indices rebuilds it exactly, and Wormhole and
 * Blackhole give identical masks. An element is dropped when the top 31 bits of its draw, as an
 * integer, are below probability; probability INT_MAX (p = 1) or above drops every element.
 * rand_keyed_tile with the same seed and tile_index rounds that integer to FP32 before scaling it, so
 * its value is below probability / 2^31 for the same elements except those whose draw rounds across
 * probability. Call
 * dropout_keyed_tile_init() once before the first call. Every 32-bit tile_index gives a distinct
 * mask. On Quasar this waits for the thread's earlier Tensix work, reseeds the SFPU PRNG per tile and
 * calls dropout_tile, so masks are deterministic per tile but differ from Wormhole and Blackhole;
 * each tile there pays that drain and the reseed's settle time. On Wormhole, this operation records
 * replay slots 0-15 and programs LREG12-LREG14; callers sharing that state with other SFPU operations
 * must re-run their inits after it. On Wormhole and Blackhole it relies on the ADDR_MOD_6 (dest incr 2)
 * invariant and on the SFPU control register state that dropout_keyed_tile_init leaves: after an
 * init that changes it, such as topk_tile_init, run dropout_keyed_tile_init (or any generic SFPU
 * *_tile_init) again before dropout_keyed_tile.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking
 * and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | seed            | Seed of the stream                                                         | uint32_t | Any value                                             | True     |
 * | tile_index      | Index of the tile within the stream                                        | uint32_t | Any value                                             | True     |
 * | probability     | A non-negative integer value representing dropout probability              | uint32_t | 0 to INT_MAX (float_probability * (double) INT_MAX)   | True     |
 * | scale_factor    | uint bitwise representation of 32 bit floating point scale factor          | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void dropout_keyed_tile(
    uint32_t idst, uint32_t seed, uint32_t tile_index, uint32_t probability, uint32_t scale_factor) {
#ifdef ARCH_QUASAR
    constexpr uint32_t stream_seed_multiplier = 0x9E3779B9U;
    // The seed is a RISC write to config: wait for the previous tile's SFPU work so it can't draw from it.
    MATH(tensix_sync());
    dropout_kernel_init(seed + tile_index * stream_seed_multiplier);
    dropout_tile(idst, probability < 0x7FFFFFFFu ? probability : 0x7FFFFFFFu, scale_factor);
#else
    MATH(uint32_t face_index = tile_index * 4);
    // The kernels drop on the sign of draw31 - threshold, and draw31 can be INT_MAX, so p = 1 takes 2^31.
    MATH(const uint32_t threshold = probability < 0x7FFFFFFFu ? probability : 0x80000000u);
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        dropout_keyed,
        (APPROX),
        idst,
        VectorMode::RC,
        threshold,
        scale_factor,
        sfpu::keyed_rand_tile_key(seed, tile_index),
        face_index));
#endif
}

/**
 * Initializes the SFPU for dropout_keyed_tile. Unlike dropout_kernel_init it takes no seed and does
 * not touch the SFPU PRNG.
 */
ALWI void dropout_keyed_tile_init() {
#ifndef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(dropout));
#endif
}

}  // namespace ckernel
