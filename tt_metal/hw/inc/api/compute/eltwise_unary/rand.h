// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_instr_params.h"
#include "ckernel_sfpu_rand.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#ifndef ARCH_QUASAR
#include "ckernel_sfpu_rand_keyed.h"
#endif
#endif

namespace ckernel {
// clang-format off
/**
 * Performs element-wise rand on each element of a of a tile in DST register at index tile_index.
 * That is each element is overwritten with a randomly generated float.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * This operation records replay slots 0-15 when scale is finite and at least
 * 2^-95, and slots 0-16 otherwise (on Quasar: slots 0-15 on silicon, 0-26 on
 * ttsim). Callers sharing the replay buffer with other SFPU operations must
 * reinitialize it as needed.
 * On Wormhole, this operation also programs LREG12 and LREG13. Callers must
 * restore those programmable constants before another SFPU operation relies on them.
 * On Wormhole and Blackhole, this operation relies on the ADDR_MOD_6 (dest incr 2)
 * invariant, so a rand_tile with no rand_tile_init in the same kernel
 * (keeping the PRNG stream seeded by an earlier rand_tile_init or a host-set seed) is
 * valid only while the SFPU control register still holds the state the generic SFPU
 * init leaves (control register cleared). An init that changes SFPU control state
 * (e.g. topk_tile_init, which enables index tracking) must be followed by a clear before
 * rand_tile, and the caller has to issue it: any generic SFPU *_tile_init clears it, or
 * _init_sfpu_config_reg() directly; the topk ops themselves leave index tracking on at
 * exit. rand_tile_init also clears it, but reseeds the RNG stream, so it is not the
 * tool for the seedless case above.
 * On Quasar under ttsim (no PRNG model), rand_tile_init also stores the seed in
 * math-thread GPRs, which a later rand_tile with no rand_tile_init continues from.
 * On Blackhole with a 16-bit Dest the draws are stored as BF16, so a Float16
 * tile needs fp32_dest_acc_en.
 *
 * Return value: None
 *
 * | Argument       | Description                                                   | Type     | Valid Range                                           | Required  |
 * |----------------|---------------------------------------------------------------|----------|-------------------------------------------------------|-----------|
 * | tile_index     | The index of the tile in the DST register buffer              | uint32_t | Must be less than the size of the DST register buffer | True      |
 * | from           | FP32 bit pattern for the inclusive lower bound                | uint32_t | Any supported FP32 value                              | True      |
 * | scale          | FP32 bit pattern producing [from, from + scale], inclusively  | uint32_t | Must be non-negative; zero produces a constant tile   | True      |
 */
// clang-format on
ALWI void rand_tile(uint32_t idst, uint32_t from, uint32_t scale) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, rand, (APPROX), idst, VectorMode::RC, from, scale));
}

/**
 * Initializes the random generator with seed + stream_id * 0x9E3779B9 modulo
 * 2^32. Distinct stream IDs domain-separate related deterministic work ranges;
 * stream_id=0 leaves the seed unchanged.
 */
ALWI void rand_tile_init(uint32_t seed = 0, uint32_t stream_id = 0) {
    constexpr uint32_t stream_seed_multiplier = 0x9E3779B9U;
    MATH(SFPU_UNARY_INIT_FN_ARGS(unused, sfpu::rand_init, (APPROX), seed + stream_id * stream_seed_multiplier));
}

#ifdef ARCH_QUASAR
namespace detail {
// The Quasar keyed fallback's per-tile seed. The PRNG seeds lane l with seed + l * 0x9E3779B9, so a seed linear in
// the tile index (seed + tile_index * 0x9E3779B9) would give adjacent tiles 63 of their 64 lane states in common,
// shifted by one lane. fmix32 makes neighbouring tiles' seeds unrelated.
inline uint32_t keyed_fallback_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6BU;
    h ^= h >> 13;
    h *= 0xC2B2AE35U;
    h ^= h >> 16;
    return h;
}
inline uint32_t keyed_fallback_tile_seed(uint32_t seed, uint32_t tile_index) {
    return keyed_fallback_fmix32(seed + keyed_fallback_fmix32(tile_index));
}
}  // namespace detail
#endif

// clang-format off
/**
 * Counter-based variant of rand_tile: overwrites each element of the tile in DST register at index
 * idst with a value in [from, from + scale] that is a pure function of (seed, tile_index, position
 * in the tile). The result does not depend on which core computes the tile or on the SFPU PRNG
 * state, and Wormhole and Blackhole give identical values. Give every tile of a
 * stream its own tile_index (for example its index in the tensor); every 32-bit index gives distinct
 * values. Call rand_keyed_tile_init() once before the first call. No seeding or wait is needed.
 * On Quasar this waits for the thread's earlier Tensix work, reseeds the RNG (the SFPU
 * PRNG on silicon, the counter-based hash stream under ttsim) with a seed mixed
 * from (seed, tile_index) and calls rand_tile, so values are deterministic per tile but
 * differ from Wormhole and Blackhole. Each Quasar tile pays that drain and the reseed.
 * On Wormhole, this operation records replay slots 0-15 and programs LREG12-LREG14; callers sharing
 * that state with other SFPU operations must re-run their inits after it. On Wormhole and Blackhole it
 * relies on the ADDR_MOD_6 (dest incr 2) invariant and on the SFPU control register state that
 * rand_keyed_tile_init leaves (control register cleared): after an init that changes it, such as
 * topk_tile_init, which enables index tracking, run rand_keyed_tile_init (or any generic SFPU
 * *_tile_init) again before rand_keyed_tile.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                   | Type     | Valid Range                                           | Required  |
 * |----------------|---------------------------------------------------------------|----------|-------------------------------------------------------|-----------|
 * | idst           | The index of the tile in the DST register buffer              | uint32_t | Must be less than the size of the DST register buffer | True      |
 * | seed           | Seed of the stream                                            | uint32_t | Any value                                             | True      |
 * | tile_index     | Index of the tile within the stream                           | uint32_t | Any value                                             | True      |
 * | from           | FP32 bit pattern for the inclusive lower bound                | uint32_t | Any supported FP32 value                              | True      |
 * | scale          | FP32 bit pattern producing [from, from + scale], inclusively  | uint32_t | Must be non-negative; zero produces a constant tile   | True      |
 */
// clang-format on
ALWI void rand_keyed_tile(uint32_t idst, uint32_t seed, uint32_t tile_index, uint32_t from, uint32_t scale) {
#ifdef ARCH_QUASAR
    // The seed must be in place before the next draw: wait for the previous tile's SFPU work.
    MATH(tensix_sync());
#if defined(TT_METAL_TTSIM)
    // The hash's per-tile key must not replace the persistent GPR seed that rand_tile_init would write.
    MATH(SFPU_UNARY_INIT_FN_ARGS(
        unused, sfpu::rand_stream_init, (APPROX), detail::keyed_fallback_tile_seed(seed, tile_index)));
#else
    rand_tile_init(detail::keyed_fallback_tile_seed(seed, tile_index));
#endif
    rand_tile(idst, from, scale);
#else
    MATH(uint32_t face_index = tile_index * 4);
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        rand_keyed,
        (APPROX),
        idst,
        VectorMode::RC,
        from,
        scale,
        sfpu::keyed_rand_tile_key(seed, tile_index),
        face_index));
#endif
}

/**
 * Initializes the SFPU for rand_keyed_tile. Unlike rand_tile_init it takes no seed and does not
 * touch the RNG state.
 */
ALWI void rand_keyed_tile_init() {
#ifndef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(unused));
#endif
}

}  // namespace ckernel
