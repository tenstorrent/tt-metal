// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SFPU side of the sampler: the statistics of stats.hpp from logits, and their combination over parts. All tiles are
// FP32 in DST. A tile is 32 vectors: vectors 2g and 2g + 1 hold the even and odd columns of four lines of a left face,
// vectors 2g + 8 and 2g + 9 those of the right face next to it.
#pragma once

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "stats.hpp"

// Tiles of DST. Scanning: the statistics so far at PEAK..TAIL and a chunk of logits after them. Merging: the slots of
// each statistic at PEAK..TAIL and the merged blocks after them.
constexpr uint32_t DST_LOGITS = sampler::NUM_STATS;
constexpr uint32_t DST_MERGED = sampler::NUM_STATS;
constexpr uint32_t CHUNK = 4;  // fills the 8 FP32 tiles of DST

#ifdef TRISC_MATH
#include <utility>

#include "ckernel_sfpu_exp.h"
#include "experimental/llk_sfpu/ckernel_sfpu_row_common.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

constexpr int vec(uint32_t tile) { return static_cast<int>(tile) * 32; }

constexpr int V_PEAK = vec(sampler::PEAK), V_ID = vec(sampler::ID), V_COUNT = vec(sampler::COUNT),
              V_TAIL = vec(sampler::TAIL), V_LOGITS = vec(DST_LOGITS), V_MERGED = vec(DST_MERGED);

sfpi_inline sfpi::vFloat at(int vector) { return sfpi::dst_reg[vector]; }

// exp(x) for x <= 0. Below -87 it returns exp(-87) = 1.6e-38 instead of less: nothing, next to a sum of at least 1.
sfpi_inline sfpi::vFloat exp_nonpositive(sfpi::vFloat x) {
    return _sfpu_exp_fp32_accurate_</*unsafe=*/true>(sfpi::max(x, sfpi::vFloat(-87.0f)));
}

// No logits seen yet. While scanning, all elements of a row hold the same peak, and the count, the tail and the
// ordinal of the first tile with the peak (valid where the count is not 0) are per element.
inline void sampler_clear() {
#pragma GCC unroll 8
    for (int i = 0; i < 32; ++i) {
        sfpi::dst_reg[V_PEAK] = -3.0e38f;
        sfpi::dst_reg[V_COUNT] = 0.0f;
        sfpi::dst_reg[V_TAIL] = 0.0f;
        sfpi::dst_reg++;
    }
}

template <typename F>
sfpi_inline void for_each_four_lines(F&& f) {
#pragma GCC unroll 0
    for (int face_pair = 0; face_pair < 2; ++face_pair) {
#pragma GCC unroll 0
        for (int g = 0; g < 4; ++g) {
            f();
            sfpi::dst_reg += 2;
        }
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            sfpi::dst_reg += 2;  // over the right face; the step is a 4-bit immediate
        }
    }
}

// Raise the peaks to the maxima of a chunk of logits. Where a peak rises, everything counted so far goes to the tail,
// in units of the new peak.
inline void sampler_raise_peaks() {
    for_each_four_lines([] {
        sfpi::vFloat peak = at(V_LOGITS);
#pragma GCC unroll 16
        for (int i = 1; i < 16; ++i) {
            peak = sfpi::max(peak, at(V_LOGITS + i / 4 * 32 + i % 4 / 2 * 8 + i % 2));
        }
        const sfpi::vFloat before = at(V_PEAK);
        peak = sfpi::max(row_common::subvec_max(peak), before);
        const sfpi::vFloat below = before - peak;
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            sfpi::dst_reg[V_PEAK + i / 2 * 8 + i % 2] = peak;
        }
        const sfpi::vFloat scale = exp_nonpositive(below);
        v_if(below != 0.0f) {
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                const int o = i / 2 * 8 + i % 2;
                sfpi::dst_reg[V_TAIL + o] = (at(V_TAIL + o) + at(V_COUNT + o)) * scale;
                sfpi::dst_reg[V_COUNT + o] = 0.0f;
            }
        }
        v_endif;
    });
}

// Count or exponentiate tile T of the chunk. Tiles come in rising order.
template <uint32_t T>
inline void sampler_add(const uint32_t ordinal_bits) {
#pragma GCC unroll 4
    for (int i = 0; i < 32; ++i) {
        const sfpi::vFloat below = at(vec(DST_LOGITS + T)) - at(V_PEAK);
        const sfpi::vFloat e = exp_nonpositive(below);
        v_if(below == 0.0f) {
            const sfpi::vFloat count = at(V_COUNT);
            sfpi::dst_reg[V_COUNT] = count + 1.0f;
            v_if(count == 0.0f) { sfpi::dst_reg[V_ID] = Converter::as_float(ordinal_bits); }
            v_endif;
        }
        v_else { sfpi::dst_reg[V_TAIL] = at(V_TAIL) + e; }
        v_endif;
        sfpi::dst_reg++;
    }
}

template <int V>
sfpi_inline void row_sum() {
    sfpi::vFloat v = at(V) + at(V + 1);
    v += at(V + 8) + at(V + 9);
    sfpi::dst_reg[V] = row_common::subvec_sum(v);
}

// Column 0 of the count and tail tiles: sums over the row. Of the id tile: the lowest id of the row's peaks.
inline void sampler_rows() {
    for_each_four_lines([] {
        // Negated, because the lane rotation comes with a maximum. Token ids are far below 1e7.
        sfpi::vFloat lowest = -1.0e7f;
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            const int o = i / 2 * 8 + i % 2;
            sfpi::vFloat v = at(V_ID + o) * -32.0f - static_cast<float>(i / 2 * 16 + i % 2);
            v_if(at(V_COUNT + o) == 0.0f) { v = -1.0e7f; }
            v_endif;
            lowest = sfpi::max(lowest, v);
        }
        // vConstTileId is twice the lane, so its low bits are the lane's even column.
        const sfpi::vInt column = sfpi::vConstTileId & 15;
        lowest -= sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(column), sfpi::RoundMode::Nearest);
        sfpi::dst_reg[V_ID] = -row_common::subvec_max(lowest);
        row_sum<V_COUNT>();
        row_sum<V_TAIL>();
    });
}

template <int P, int ID_STEP>
sfpi_inline void merge_part() {
    const sfpi::vFloat below = at(V_PEAK + 2 * P) - at(V_MERGED + 2 * sampler::PEAK);
    const sfpi::vFloat scale = exp_nonpositive(below);  // exactly 1 at 0
    sfpi::vFloat rest = at(V_TAIL + 2 * P);
    v_if(below == 0.0f) {
        sfpi::dst_reg[V_MERGED + 2 * sampler::ID] = at(V_ID + 2 * P) + static_cast<float>(P * ID_STEP);
        sfpi::dst_reg[V_MERGED + 2 * sampler::COUNT] =
            at(V_MERGED + 2 * sampler::COUNT) + at(V_COUNT + 2 * P);
    }
    v_else { rest = rest + at(V_COUNT + 2 * P); }
    v_endif;
    sfpi::dst_reg[V_MERGED + 2 * sampler::TAIL] = rest * scale + at(V_MERGED + 2 * sampler::TAIL);
}

template <int PARTS, int ID_STEP, int... Ps>
sfpi_inline void merge_parts(std::integer_sequence<int, Ps...>) {
    sfpi::vFloat best = at(V_PEAK);
    ((best = sfpi::max(best, at(V_PEAK + 2 * Ps))), ...);
    sfpi::dst_reg[V_MERGED + 2 * sampler::PEAK] = best;
    sfpi::dst_reg[V_MERGED + 2 * sampler::COUNT] = 0.0f;
    sfpi::dst_reg[V_MERGED + 2 * sampler::TAIL] = 0.0f;
    // From the last part to the first: the lowest id of equal peaks stays.
    (merge_part<PARTS - 1 - Ps, ID_STEP>(), ...);
}

// The statistics of PARTS consecutive parts as one. Ids of part p are ID_STEP * p further on than they say.
template <int PARTS, int ID_STEP>
inline void sampler_merge() {
    merge_parts<PARTS, ID_STEP>(std::make_integer_sequence<int, PARTS>{});
}

// The peak's softmax probability, 1 / (count + tail), in place of the merged peak.
inline void sampler_probability() {
    const sfpi::vFloat total =
        at(V_MERGED + 2 * sampler::COUNT) + at(V_MERGED + 2 * sampler::TAIL);
    sfpi::vFloat y = sfpi::approx_recip(total);
    y = y * (2.0f - total * y);
    y = y * (1.0f - total * y) + y;
    sfpi::dst_reg[V_MERGED + 2 * sampler::PEAK] = y;
}

}  // namespace ckernel::sfpu
#endif

#define SAMPLER_SFPU(FN, ...)                    \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(      \
        DST_SYNC_MODE, DST_ACCUM_MODE, FN, 0, VectorMode::RC_custom, ##__VA_ARGS__)))

// Merge the PARTS parts in CB_SLOTS into CB_MERGED; with PROBABILITY, the peak's block gets the peak's probability.
template <int PARTS, int ID_STEP, bool PROBABILITY>
void merge_slots() {
    using namespace sampler;
    cb_wait_front(CB_SLOTS, NUM_STATS);
    tile_regs_acquire();
    for (uint32_t s = 0; s < NUM_STATS; ++s) {
        copy_tile(CB_SLOTS, s, s);
    }
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, sampler_merge, (PARTS, ID_STEP), 0, VectorMode::RC_custom)));
    if constexpr (PROBABILITY) {
        SAMPLER_SFPU(sampler_probability);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_MERGED, 1);
    pack_tile(DST_MERGED, CB_MERGED);
    cb_push_back(CB_MERGED, 1);
    tile_regs_release();
    cb_pop_front(CB_SLOTS, NUM_STATS);
}
