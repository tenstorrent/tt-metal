// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_arange — the op's only kernel (BRISC / NoC1). No reader, no compute kernel
// (op_design.md: R-ENGINE rejected — no per-element iota primitive in the compute API;
// kernel_lib fill_l1_range writes one constant, not a ramp). Values are made by plain
// 32-bit stores into cb_value_staging (raw L1 scratch, same-thread producer/consumer, no
// CB handshake) and stored with async NoC writes; one barrier at the end.
//
// Schedule per core:
//   for block: make_values_block (int64 ramp -> dtype bits into slot block % depth)
//              store_block       (TILE: two 64-B face-row writes per unit; RM: one run per block)
//   drain_writes (noc_async_write_barrier)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STORE_TILE = 0;
constexpr uint32_t ENCODE_FLOAT32 = 0;

// One round-to-nearest-even int64 -> binary32 (integer-only; +0.0 for 0).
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

    constexpr uint32_t faces_per_tile = 4;  // 32x32 tile = four 16x16 faces
    constexpr uint32_t unit_bytes = unit_elems * elem_bytes;
    constexpr uint32_t half_unit_bytes = unit_bytes / 2;  // one face row (16 elements)
    constexpr uint32_t slot_bytes = block_units * unit_bytes;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint64_t start = ((uint64_t)get_common_arg_val<uint32_t>(2) << 32) | get_common_arg_val<uint32_t>(1);
    const uint64_t step = ((uint64_t)get_common_arg_val<uint32_t>(4) << 32) | get_common_arg_val<uint32_t>(3);
    const uint32_t num_elems = get_common_arg_val<uint32_t>(5);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t units_this_core = get_arg_val<uint32_t>(1);

    // Output page size: TILE = one tile; RM = the whole row (one page).
    const uint32_t page_bytes = store_mapping == STORE_TILE ? face_bytes * faces_per_tile : num_elems * elem_bytes;
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    const uint32_t staging_base = get_write_ptr(cb_value_staging);
    const uint32_t num_blocks = (units_this_core + block_units - 1) / block_units;

    // int64 running value (wrapping uint64 arithmetic == two's-complement int64).
    uint64_t v = start + (uint64_t)first_unit * (uint64_t)unit_elems * step;

    uint32_t unit0 = first_unit;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t this_units = (units_this_core - block * block_units) < block_units
                                        ? (units_this_core - block * block_units)
                                        : block_units;
        const uint32_t slot_addr = staging_base + (block % staging_depth) * slot_bytes;

        const uint32_t block_elems = this_units * unit_elems;

        // ---- make_values_block ----
        if (block >= staging_depth) {
            DeviceZoneScopedN("slot_flush_wait");
            noc_async_writes_flushed();  // slot's previous writes have left L1
        }
        {
            DeviceZoneScopedN("make_values");
            volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
            for (uint32_t k = 0; k < block_elems; ++k) {
                if constexpr (value_encoding == ENCODE_FLOAT32) {
                    words[k] = encode_float32((int64_t)v);
                } else {
                    words[k] = (uint32_t)v;
                }
                v += step;
            }
        }

        // ---- store_block ----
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
        unit0 += this_units;
    }

    // ---- drain_writes ----
    {
        DeviceZoneScopedN("drain_writes");
        noc_async_write_barrier();
    }
}
