// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#ifndef RADIX_HOST
#include "api/dataflow/dataflow_api.h"
#define LOCAL volatile tt_l1_ptr
#else
#define LOCAL
#endif

namespace radix {
using u32 = uint32_t;
using u64 = uint64_t;
using u16 = uint16_t;
constexpr u32 invalid = 0xffffffffu;
constexpr u64 one = 1ull << 44;

// Word offsets in the 64-byte row written by _full_vocab_sampling._controls.
// Each worker appends the two shared exponent tables after its row in L1.
namespace control {
constexpr u32 top_k = 0;
constexpr u32 top_p_bits = 1;
constexpr u32 inverse_temperature = 2;
constexpr u32 min_p_bound = 3;
constexpr u32 seed = 4;
constexpr u32 counter = 5;
constexpr u32 multiplier_high = 6;
constexpr u32 inactive = 7;
constexpr u32 multiplier_low = 8;
constexpr u32 exponent_bias = 9;
constexpr u32 bound_residual = 10;
constexpr u32 bound_scale = 11;
constexpr u32 min_p_q24 = 12;
constexpr u32 invalid_score = 13;
constexpr u32 row_words = 16;
constexpr u32 exp_high = row_words;
constexpr u32 exp_low = exp_high + 256;
constexpr u32 workspace_bytes = (exp_low + 256) * sizeof(u32);
}  // namespace control

// Map BF16 to ordered unsigned keys, canonicalizing signed zero.
inline u32 key(u32 b) {
    if (b == 0x8000) {
        b = 0;
    }
    return b ^ ((b & 0x8000) ? 0xffffu : 0x8000u);
}

inline float as_float(u32 b) {
    float f;
    __builtin_memcpy(&f, &b, sizeof(f));
    return f;
}

inline float score(u32 k) { return as_float((k ^ ((k & 0x8000) ? 0x8000u : 0xffffu)) << 16); }

// Multiply a Q44 sum by a Q32 fraction without overflowing a 64-bit product.
inline u64 fraction(u64 sum, u32 f) { return (sum >> 32) * f + ((static_cast<u64>(static_cast<u32>(sum)) * f) >> 32); }

// Index the last unit needed to reach top-p in a nonempty distribution.
// ceil(total*p)-1 = (total*significand-1) >> shift. Keep the full
// 64-by-24-bit product until after subtracting one. Rounding p to Q32
// first would collapse distinct small FP32 cutoffs. With fewer than 2^19 tokens
// the Q44 total is below 2^63, so p below 2^-63 needs only the first unit.
inline u64 nucleus_index(u64 total, u32 p_bits) {
    const u32 exponent = p_bits >> 23;
    if (exponent < 64) {
        return 0;
    }
    const u32 shift = 150 - exponent;
    const u32 significand = (p_bits & 0x7fffff) | 0x800000;
    const u64 low = static_cast<u64>(static_cast<u32>(total)) * significand;
    const u64 high = (total >> 32) * significand + (low >> 32) - (static_cast<u32>(low) == 0);
    if (shift >= 32) {
        return high >> (shift - 32);
    }
    return (high << (32 - shift)) | (static_cast<u32>(low - 1) >> shift);
}

// Each 16-token face row begins on the same 64-byte alignment as the DRAM read.
inline u32 at(LOCAL u16* row, u32 i) { return row[(i / 16) * 32 + i % 16]; }

// Return the number of copies whose combined weight is <= x.
inline u32 copies(u64 x, u64 w, u32 count) {
    u32 result = 0;
    for (u32 bit = 1u << 18; bit; bit >>= 1) {
        const u32 q = result | bit;
        if (q <= count && w * q <= x) {
            result = q;
        }
    }
    return result;
}

// Callers canonicalize negative zero before using this branchless transform.
inline u32 count_key(u32 raw) { return raw ^ (((0u - (raw >> 15)) & 0xffffu) | 0x8000u); }

// Convert a Q40 gap in log2 units to a Q44 weight. Keep the product of
// the two Q31 factors at Q44 precision until the final power-of-two shift.
inline u64 from_gap(u64 y, LOCAL u32* cfg) {
    if (y >= (46ull << 40)) {
        return 0;
    }
    const u32 shift = y >> 40;
    const u64 hi = cfg[control::exp_high + ((y >> 32) & 255)];
    const u64 lo = cfg[control::exp_low + ((y >> 24) & 255)];
    u64 frac = (hi * lo + (1u << 17)) >> 18;
    // 45426 = round(ln(2) * 65536). The remaining exponent is < 2^-16.
    const u32 decay = (((y & 0xffffffu) * 45426u) + (1u << 23)) >> 24;
    frac -= (((frac >> 16) * decay) + 32768u) >> 16;
    return (frac + ((1ull << shift) >> 1)) >> shift;
}

// Multiply the 8-bit BF16 significand by the 40-bit significand of
// log2(e)/T. Shift to Q40 before subtracting the two scaled logits.
// Only the large-score path needs a left shift. adjusted limits it to seven bits.
template <bool allow_left_shift = false>
inline u64 scaled(u32 key, u64 mult, u32 bias) {
    const u32 raw = key ^ ((key & 0x8000) ? 0x8000u : 0xffffu);
    const u32 e = (raw >> 7) & 255u;
    const u32 shift = bias - (e ? e : 1u);
    const u32 m = (raw & 127u) | (e ? 128u : 0u);
    u64 value = shift >= 48 ? 0 : (m * mult) >> shift;
    if constexpr (allow_left_shift) {
        if (e >= bias) {
            value = (m * mult) << (e - bias);
        }
    }
    return raw & 0x8000 ? (0ull - value) : value;
}

// Only used near the min-p boundary or outside the integer fast path.
// TwoSum recovers the rounding residual when the leading FP32 values tie.
inline bool admitted(u32 s, u32 best, LOCAL u32* cfg) {
    if (cfg[control::min_p_bound] == 0xff800000) {
        return true;
    }
    if ((cfg[control::min_p_bound] & 0x7fffffff) == 0) {
        return false;
    }
    const float scale = as_float(cfg[control::bound_scale]);
    const float scaled_best = score(best) * scale;
    const float negated_score = -score(s) * scale;
    const float gap = scaled_best + negated_score;
    const float bound = as_float(cfg[control::min_p_bound]);
    if (gap != bound) {
        return gap < bound;
    }
    const float z = gap - scaled_best;
    const float residual = (scaled_best - (gap - z)) + (negated_score - z);
    return residual <= as_float(cfg[control::bound_residual]);
}

inline u64 adjusted(u32 s, u32 best, LOCAL u32* cfg) {
    if (s == best) {
        return one;
    }
    // Avoid scalar floating-point emulation for ordinary scores. Fall back
    // for extreme magnitudes and near the min-p cutoff.
    const u32 bias = cfg[control::exponent_bias];
    const u32 low_exp = ((s & 0x8000) ? s : (s ^ 0xffffu)) >> 7 & 255;
    const u32 high_exp = ((best & 0x8000) ? best : (best ^ 0xffffu)) >> 7 & 255;
    const u64 mult = (static_cast<u64>(cfg[control::multiplier_high]) << 32) | cfg[control::multiplier_low];
    if (low_exp < bias && high_exp < bias) {
        const u64 gap = scaled(best, mult, bias) - scaled(s, mult, bias);
        if (cfg[control::min_p_bound] != 0xff800000) {
            // Compare in Q24 with a guard for rounding of the min-p control.
            const u32 bound = cfg[control::min_p_q24];
            const u32 coarse_gap = gap >> 16;
            if (coarse_gap > bound + 2 || (coarse_gap + 2 >= bound && !admitted(s, best, cfg))) {
                return 0;
            }
        }
        return from_gap(gap, cfg);
    }
    // At exponent bias + 8 the smallest gap to a distinct BF16 score is
    // half a significand step. Even with the smallest multiplier (0.5),
    // this is 0.5 * 2^8 * 0.5 = 64 log2 units. from_gap returns zero at 46.
    // Below this limit each 48-bit product needs at most seven extra bits.
    if (low_exp >= bias + 8 || high_exp >= bias + 8 || !admitted(s, best, cfg)) {
        return 0;
    }
    // Preserve Q40 even when a common offset makes both scores large.
    const u64 gap = scaled<true>(best, mult, bias) - scaled<true>(s, mult, bias);
    return from_gap(gap, cfg);
}
}  // namespace radix
