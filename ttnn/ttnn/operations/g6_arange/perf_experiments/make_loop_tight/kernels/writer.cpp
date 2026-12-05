// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// make_loop_tight bench kernel: the g6_arange writer with the value-generation loop
// (make_values) selectable by LOOP_V. Everything else (blocking, store schedule, zones) is the
// op's. MAKE_ONLY=1 removes store_block + the flush/barrier (make-only ablation).
//
// No helper is bypassed (the op's loop is plain C++ stores into raw L1 scratch already).
// Mechanism: the uint32 values are the low 32 bits of the int64 ramp, and the low 32 bits of
// (a + b) depend only on the low 32 bits of a and b, so a 32-bit running value with wrapping
// adds is bit-identical to (uint32_t)(int64 ramp). Removing volatile + unrolling lets the
// in-order BRISC issue ~1 sw + ~1 add per element instead of a 64-bit add-with-carry chain,
// a volatile store and a loop counter compare per element.
//
// LOOP_V:
//   0  baseline: op code (int64 v, volatile 32-bit store, one element per iteration)
//   1  uint32 v, volatile store, one element per iteration
//   2  uint32 v, plain (non-volatile) pointer, one element per iteration
//   3  uint32, plain pointer, unroll 8, single running value (x += step chain)
//   4  uint32, plain pointer, unroll 8, 8 independent lanes (each += 8*step)
//   5  uint32, plain pointer, unroll 16, 16 independent lanes
//   6  uint32, plain pointer, one 32-element unit per iteration (fully unrolled, chain)
//   7  uint32, plain pointer, #pragma GCC unroll 8 on the simple loop (compiler unroll)
//   9  uint32, one unit per iteration, 4-store groups pinned in address order (asm)
//  10  floor: no make at all (ablation floor; output garbage)
//  11  uint32, two units (64 elements) per iteration, chain
//   8  float32 path: op encode in the variant-4 skeleton (8 lanes of int64, plain stores)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef LOOP_V
#define LOOP_V 0
#endif
#ifndef MAKE_ONLY
#define MAKE_ONLY 0
#endif

namespace {

constexpr uint32_t STORE_TILE = 0;
constexpr uint32_t ENCODE_FLOAT32 = 0;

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

// Compiler-only ordering point: the plain L1 stores must be emitted before the NoC command
// (an MMIO write) that makes the NoC read the slot. The baby RISC-V stores to L1 are in
// order with respect to its later MMIO writes (same as the op's volatile stores rely on).
inline void l1_stores_before_noc() { asm volatile("" ::: "memory"); }

// block_elems is always a multiple of 32 (whole units).
template <uint32_t V>
inline void make_u32(uint32_t slot_addr, uint32_t block_elems, uint32_t& x, uint32_t step) {
    if constexpr (V == 1) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
        for (uint32_t k = 0; k < block_elems; ++k) {
            p[k] = x;
            x += step;
        }
    } else if constexpr (V == 2) {
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
#pragma GCC unroll 1
        for (uint32_t k = 0; k < block_elems; ++k) {
            p[k] = x;
            x += step;
        }
    } else if constexpr (V == 3) {
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
        uint32_t* const end = p + block_elems;
#pragma GCC unroll 1
        for (; p != end; p += 8) {
            p[0] = x;
            x += step;
            p[1] = x;
            x += step;
            p[2] = x;
            x += step;
            p[3] = x;
            x += step;
            p[4] = x;
            x += step;
            p[5] = x;
            x += step;
            p[6] = x;
            x += step;
            p[7] = x;
            x += step;
        }
    } else if constexpr (V == 4) {
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
        uint32_t* const end = p + block_elems;
        const uint32_t s8 = step * 8;
        uint32_t a0 = x, a1 = x + step, a2 = x + 2 * step, a3 = x + 3 * step;
        uint32_t a4 = x + 4 * step, a5 = x + 5 * step, a6 = x + 6 * step, a7 = x + 7 * step;
#pragma GCC unroll 1
        for (; p != end; p += 8) {
            p[0] = a0;
            p[1] = a1;
            p[2] = a2;
            p[3] = a3;
            p[4] = a4;
            p[5] = a5;
            p[6] = a6;
            p[7] = a7;
            a0 += s8;
            a1 += s8;
            a2 += s8;
            a3 += s8;
            a4 += s8;
            a5 += s8;
            a6 += s8;
            a7 += s8;
        }
        x = a0;
    } else if constexpr (V == 5) {
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
        uint32_t* const end = p + block_elems;
        const uint32_t s16 = step * 16;
        uint32_t a[16];
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 16; ++i) {
            a[i] = x + i * step;
        }
#pragma GCC unroll 1
        for (; p != end; p += 16) {
#pragma GCC unroll 16
            for (uint32_t i = 0; i < 16; ++i) {
                p[i] = a[i];
                a[i] += s16;
            }
        }
        x = a[0];
    } else if constexpr (V == 6) {
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
        uint32_t* const end = p + block_elems;
#pragma GCC unroll 1
        for (; p != end; p += 32) {
#pragma GCC unroll 32
            for (uint32_t i = 0; i < 32; ++i) {
                p[i] = x;
                x += step;
            }
        }
    } else if constexpr (V == 7) {
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
#pragma GCC unroll 8
        for (uint32_t k = 0; k < block_elems; ++k) {
            p[k] = x;
            x += step;
        }
    } else if constexpr (V == 9) {
        // one unit per iteration, stores issued as 8 back-to-back groups of 4 in address order
        // (one 16-B L1 word per group), pinned with asm so the compiler cannot reorder them.
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
        uint32_t* const end = p + block_elems;
#pragma GCC unroll 1
        for (; p != end; p += 32) {
#pragma GCC unroll 8
            for (uint32_t g = 0; g < 32; g += 4) {
                const uint32_t a = x, b = x + step, c = b + step, d = c + step;
                x = d + step;
                asm volatile("sw %0, 0(%4)\n\tsw %1, 4(%4)\n\tsw %2, 8(%4)\n\tsw %3, 12(%4)"
                             :
                             : "r"(a), "r"(b), "r"(c), "r"(d), "r"(p + g)
                             : "memory");
            }
        }
    } else if constexpr (V == 10) {
        // floor: no value generation at all (make-only ablation floor)
        (void)slot_addr;
        (void)block_elems;
        (void)step;
    } else if constexpr (V == 11) {
        uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
        uint32_t* const end = p + block_elems;
        if ((block_elems & 63) != 0) {  // odd unit count: one 32-element unit first
#pragma GCC unroll 32
            for (uint32_t i = 0; i < 32; ++i) {
                p[i] = x;
                x += step;
            }
            p += 32;
        }
#pragma GCC unroll 1
        for (; p != end; p += 64) {
#pragma GCC unroll 64
            for (uint32_t i = 0; i < 64; ++i) {
                p[i] = x;
                x += step;
            }
        }
    }
    l1_stores_before_noc();
}

// Float path in the variant-4 skeleton: 8 int64 lanes, plain stores.
inline void make_f32_lanes(uint32_t slot_addr, uint32_t block_elems, uint64_t& v, uint64_t step) {
    uint32_t* p = reinterpret_cast<uint32_t*>(slot_addr);
    uint32_t* const end = p + block_elems;
    const uint64_t s8 = step * 8;
    uint64_t a[8];
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        a[i] = v + i * step;
    }
#pragma GCC unroll 1
    for (; p != end; p += 8) {
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            p[i] = encode_float32((int64_t)a[i]);
            a[i] += s8;
        }
    }
    v = a[0];
    l1_stores_before_noc();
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
    static_assert(unit_elems == 32, "loops assume whole 32-element units");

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
    uint32_t x = (uint32_t)v;  // uint32 running value (low 32 bits of v)
    const uint32_t step32 = (uint32_t)step;

    uint32_t unit0 = first_unit;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t this_units = (units_this_core - block * block_units) < block_units
                                        ? (units_this_core - block * block_units)
                                        : block_units;
        const uint32_t slot_addr = staging_base + (block % staging_depth) * slot_bytes;
        const uint32_t block_elems = this_units * unit_elems;

#if !MAKE_ONLY
        if (block >= staging_depth) {
            DeviceZoneScopedN("slot_flush_wait");
            noc_async_writes_flushed();
        }
#endif
        {
            DeviceZoneScopedN("make_values");
            if constexpr (value_encoding == ENCODE_FLOAT32) {
#if LOOP_V == 8
                make_f32_lanes(slot_addr, block_elems, v, step);
#else
                volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
                for (uint32_t k = 0; k < block_elems; ++k) {
                    words[k] = encode_float32((int64_t)v);
                    v += step;
                }
#endif
            } else {
#if LOOP_V == 0 || LOOP_V == 8
                volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
                for (uint32_t k = 0; k < block_elems; ++k) {
                    words[k] = (uint32_t)v;
                    v += step;
                }
#else
                make_u32<LOOP_V>(slot_addr, block_elems, x, step32);
#endif
            }
        }

#if !MAKE_ONLY
        {
            DeviceZoneScopedN("store_issue");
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
        }
#endif
        unit0 += this_units;
    }

#if !MAKE_ONLY
    {
        DeviceZoneScopedN("drain_writes");
        noc_async_write_barrier();
    }
#endif
}
