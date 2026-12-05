// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// f32_incremental_encode bake-off — g6_arange writer with selectable float32 encode variant.
// Everything except make_values is identical to the op's writer (store_issue, slot reuse,
// drain barrier). Variant chosen by the ENCODE_VARIANT define:
//   0 BASELINE   op's encode_float32(int64) per element, volatile stores (the op today).
//   1 FAST32     per-core: if every value of the core's range has |v| < 2^24, int32 counter +
//                32-bit clz encode (exact, no rounding); else BASELINE loop.
//   2 INCR_UNIT  per 32-element unit: if the unit's first and last value share sign and
//                exponent and are exactly representable, bits advance linearly
//                (bits += delta) -> 1 add + 1 store per element; else per-element encode.
//   3 INCR_BLOCK like 2 but first tries the whole block (up to 256 units) as one linear run,
//                then per unit, then per element.
// No helper is bypassed (the op has no compute/LLK helper for this; it is pure RISC-V integer
// code). Plain (non-volatile) stores + a compiler barrier before the NoC writes that read them.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef ENCODE_VARIANT
#define ENCODE_VARIANT 0
#endif

namespace {

constexpr uint32_t STORE_TILE = 0;
constexpr uint32_t ENCODE_FLOAT32 = 0;

// One round-to-nearest-even int64 -> binary32 (integer-only; +0.0 for 0). == the op's.
inline uint32_t encode_float32(int64_t v) {
    if (v == 0) {
        return 0u;
    }
    const uint32_t sign = v < 0 ? 1u : 0u;
    uint64_t m = sign ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    int32_t e = 63 - __builtin_clzll(m);
    uint32_t mant;
    if (e <= 23) {
        mant = (uint32_t)(m << (23 - e));
    } else {
        const uint32_t sh = (uint32_t)(e - 23);
        uint64_t mm = m >> sh;
        const uint64_t rem = m & ((((uint64_t)1) << sh) - 1);
        const uint64_t half = ((uint64_t)1) << (sh - 1);
        if (rem > half || (rem == half && (mm & 1))) {
            mm += 1;
        }
        if (mm == (((uint64_t)1) << 24)) {
            mm >>= 1;
            e += 1;
        }
        mant = (uint32_t)mm;
    }
    return (sign << 31) | ((uint32_t)(e + 127) << 23) | (mant & 0x7FFFFFu);
}

// Exact int32 -> binary32 for |x| < 2^24 (no rounding needed).
inline uint32_t encode_float32_small(int32_t x) {
    if (x == 0) {
        return 0u;
    }
    const uint32_t sign = x < 0 ? 1u : 0u;
    const uint32_t m = sign ? (uint32_t)0 - (uint32_t)x : (uint32_t)x;
    const int32_t e = 31 - __builtin_clz(m);
    return (sign << 31) | ((uint32_t)(e + 127) << 23) | ((m << (23 - e)) & 0x7FFFFFu);
}

inline uint32_t clz64(uint64_t m) {
    const uint32_t hi = (uint32_t)(m >> 32);
    return hi ? (uint32_t)__builtin_clz(hi) : 32u + (uint32_t)__builtin_clz((uint32_t)m);
}

// Linear-run test for the monotone run [va .. vb] (va first, vb last, >= 2 values) of an
// arithmetic progression with step `step` (|step| = astep, ctz(astep) = tz_step).
// True iff every value in the run is nonzero, has the same sign and the same binary exponent
// and is exactly representable in binary32; then float bits of value k are
// bits0 + k*delta (mod 2^32) exactly. Exactness of all values follows from va and step both
// being multiples of the band's ulp 2^(e-23).
inline bool linear_run(
    int64_t va, int64_t vb, uint64_t astep, uint32_t tz_step, bool step_neg, uint32_t& bits0, uint32_t& delta) {
    if (va == 0 || vb == 0 || ((va ^ vb) < 0)) {
        return false;
    }
    const bool neg = va < 0;
    const uint64_t ma = neg ? (uint64_t)0 - (uint64_t)va : (uint64_t)va;
    const uint64_t mb = neg ? (uint64_t)0 - (uint64_t)vb : (uint64_t)vb;
    const uint32_t e = 63u - clz64(ma);
    if ((ma ^ mb) >= ma || (ma ^ mb) >= mb) {  // different top bit -> exponent crossing
        return false;
    }
    uint32_t mant, dm;
    if (e <= 23) {
        mant = (uint32_t)ma << (23 - e);   // ma < 2^24
        dm = (uint32_t)astep << (23 - e);  // 31*astep < 2^e  ->  dm < 2^23
    } else {
        const uint32_t sh = e - 23;
        if (tz_step < sh || (ma & ((((uint64_t)1) << sh) - 1)) != 0) {
            return false;  // some value needs rounding -> general path
        }
        mant = (uint32_t)(ma >> sh);
        dm = (uint32_t)(astep >> sh);
    }
    bits0 = ((uint32_t)neg << 31) | ((e + 127u) << 23) | (mant & 0x7FFFFFu);
    // magnitude grows when value and step have the same sign
    delta = (neg == step_neg) ? dm : (uint32_t)0 - dm;
    return true;
}

template <uint32_t N>
inline void fill_linear_fixed(uint32_t* w, uint32_t b, uint32_t d) {
#pragma GCC unroll 32
    for (uint32_t k = 0; k < N; ++k) {
        w[k] = b;
        b += d;
    }
}

inline void fill_linear(uint32_t* w, uint32_t n, uint32_t b, uint32_t d) {
    // n is a multiple of 32 (whole units)
    for (uint32_t k = 0; k < n; k += 32) {
        fill_linear_fixed<32>(w + k, b, d);
        b += d << 5;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_value_staging = get_compile_time_arg_val(0);
    constexpr uint32_t unit_elems = get_compile_time_arg_val(1);
    constexpr uint32_t block_units = get_compile_time_arg_val(2);
    constexpr uint32_t staging_depth = get_compile_time_arg_val(3);
    constexpr uint32_t store_mapping = get_compile_time_arg_val(4);
    constexpr uint32_t value_encoding = get_compile_time_arg_val(5);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(7);
    constexpr auto out_args = TensorAccessorArgs<8>();
    static_assert(elem_bytes == sizeof(uint32_t), "staging words are 32-bit");
    static_assert(unit_elems == 32, "fill_linear_fixed assumes 32-element units");

    constexpr uint32_t faces_per_tile = 4;
    constexpr uint32_t unit_bytes = unit_elems * elem_bytes;
    constexpr uint32_t half_unit_bytes = unit_bytes / 2;
    constexpr uint32_t slot_bytes = block_units * unit_bytes;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint64_t start = ((uint64_t)get_common_arg_val<uint32_t>(2) << 32) | get_common_arg_val<uint32_t>(1);
    const uint64_t step = ((uint64_t)get_common_arg_val<uint32_t>(4) << 32) | get_common_arg_val<uint32_t>(3);
    const uint32_t num_elems = get_common_arg_val<uint32_t>(5);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t units_this_core = get_arg_val<uint32_t>(1);

    const uint32_t page_bytes = store_mapping == STORE_TILE ? face_bytes * faces_per_tile : num_elems * elem_bytes;
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    const uint32_t staging_base = get_write_ptr(cb_value_staging);
    const uint32_t num_blocks = (units_this_core + block_units - 1) / block_units;

    uint64_t v = start + (uint64_t)first_unit * (uint64_t)unit_elems * step;

#if ENCODE_VARIANT == 1
    // per-core qualification: core's first and last value both inside (-2^24, 2^24)
    const int64_t core_last = (int64_t)(v + (uint64_t)(units_this_core * unit_elems - 1) * step);
    constexpr int64_t LIM = (int64_t)1 << 24;
    const bool small_core = (int64_t)v > -LIM && (int64_t)v < LIM && core_last > -LIM && core_last < LIM;
#elif ENCODE_VARIANT >= 2
    const bool step_neg = (int64_t)step < 0;
    const uint64_t astep = step_neg ? (uint64_t)0 - step : step;
    const uint32_t tz_step = (uint32_t)__builtin_ctzll(astep);
    const uint64_t step_unit_last = (uint64_t)(unit_elems - 1) * step;
    const uint64_t step_unit = (uint64_t)unit_elems * step;
#endif

    uint32_t unit0 = first_unit;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t this_units = (units_this_core - block * block_units) < block_units
                                        ? (units_this_core - block * block_units)
                                        : block_units;
        const uint32_t slot_addr = staging_base + (block % staging_depth) * slot_bytes;
        const uint32_t block_elems = this_units * unit_elems;

        // ---- make_values_block ----
        if (block >= staging_depth) {
            noc_async_writes_flushed();
        }
        if constexpr (value_encoding != ENCODE_FLOAT32) {
            volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
            for (uint32_t k = 0; k < block_elems; ++k) {
                words[k] = (uint32_t)v;
                v += step;
            }
        } else {
#if ENCODE_VARIANT == 0
            volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
            for (uint32_t k = 0; k < block_elems; ++k) {
                words[k] = encode_float32((int64_t)v);
                v += step;
            }
#elif ENCODE_VARIANT == 1
            uint32_t* words = reinterpret_cast<uint32_t*>(slot_addr);
            if (small_core) {
                int32_t x = (int32_t)(uint32_t)v;
                const int32_t s32 = (int32_t)(uint32_t)step;
#pragma GCC unroll 8
                for (uint32_t k = 0; k < block_elems; ++k) {
                    words[k] = encode_float32_small(x);
                    x += s32;
                }
                v += (uint64_t)block_elems * step;
            } else {
                for (uint32_t k = 0; k < block_elems; ++k) {
                    words[k] = encode_float32((int64_t)v);
                    v += step;
                }
            }
#else
            uint32_t* words = reinterpret_cast<uint32_t*>(slot_addr);
            uint32_t b0, d;
#if ENCODE_VARIANT == 3
            const uint64_t v_block_last = v + (uint64_t)(block_elems - 1) * step;
            if (linear_run((int64_t)v, (int64_t)v_block_last, astep, tz_step, step_neg, b0, d)) {
                fill_linear(words, block_elems, b0, d);
                v = v_block_last + step;
            } else
#endif
            {
                for (uint32_t j = 0; j < this_units; ++j) {
                    uint32_t* w = words + j * unit_elems;
                    if (linear_run((int64_t)v, (int64_t)(v + step_unit_last), astep, tz_step, step_neg, b0, d)) {
                        fill_linear_fixed<32>(w, b0, d);
                        v += step_unit;
                    } else {
                        for (uint32_t k = 0; k < unit_elems; ++k) {
                            w[k] = encode_float32((int64_t)v);
                            v += step;
                        }
                    }
                }
            }
#endif
            asm volatile("" ::: "memory");  // plain stores land before the NoC reads the slot
        }

        // ---- store_block ----
        if constexpr (store_mapping == STORE_TILE) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = slot_addr + j * unit_bytes;
                const uint32_t page = unit0 + j;
                noc_async_write(src, out.get_noc_addr(page, 0), half_unit_bytes);
                noc_async_write(src + half_unit_bytes, out.get_noc_addr(page, face_bytes), half_unit_bytes);
            }
        } else {
            const uint32_t elems_left = num_elems - unit0 * unit_elems;
            const uint32_t run_elems = block_elems < elems_left ? block_elems : elems_left;
            noc_async_write(slot_addr, out.get_noc_addr(0, unit0 * unit_bytes), run_elems * elem_bytes);
        }
        unit0 += this_units;
    }

    noc_async_write_barrier();
}
