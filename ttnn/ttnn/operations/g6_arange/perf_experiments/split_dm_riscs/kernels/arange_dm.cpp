// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// split_dm_riscs bench kernel — the g6_arange writer (committed version, no DeviceZones), made
// runnable on EITHER data-movement RISC. The same source is instantiated twice per core:
//   BRISC  (WriterConfigDescriptor, NoC1) with staging_slot_base = 0
//   NCRISC (ReaderConfigDescriptor, NoC0) with staging_slot_base = staging_depth
// so each RISC owns disjoint staging slots of the one CB (no CB handshake, no sharing).
// Each RISC is handed its own (first_unit, units, unit_stride) by the host:
//   unit_stride == 1 : a contiguous unit range (identical loop to the op's writer)
//   unit_stride == 2 : every other unit (interleaved split, TILE only)
// No helper is bypassed (the op's writer already uses raw dataflow API).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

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
    constexpr uint32_t staging_slot_base = get_compile_time_arg_val(8);
    constexpr uint32_t unit_stride = get_compile_time_arg_val(9);
    constexpr auto out_args = TensorAccessorArgs<10>();
    static_assert(elem_bytes == sizeof(uint32_t), "staging words are 32-bit");
    static_assert(unit_stride == 1 || store_mapping == STORE_TILE, "strided split is TILE only");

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

    const uint32_t staging_base = get_write_ptr(cb_value_staging) + staging_slot_base * slot_bytes;
    const uint32_t num_blocks = (units_this_core + block_units - 1) / block_units;

    uint64_t v = start + (uint64_t)first_unit * (uint64_t)unit_elems * step;
    // value jump from the end of one owned unit to the start of the next (stride 2 skips one unit)
    const uint64_t skip = (uint64_t)(unit_stride - 1) * (uint64_t)unit_elems * step;

    uint32_t unit0 = first_unit;  // page of the block's first unit
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t this_units = (units_this_core - block * block_units) < block_units
                                        ? (units_this_core - block * block_units)
                                        : block_units;
        const uint32_t slot_addr = staging_base + (block % staging_depth) * slot_bytes;
        const uint32_t block_elems = this_units * unit_elems;

        if (block >= staging_depth) {
            noc_async_writes_flushed();
        }
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
        if constexpr (unit_stride == 1) {
            for (uint32_t k = 0; k < block_elems; ++k) {
                if constexpr (value_encoding == ENCODE_FLOAT32) {
                    words[k] = encode_float32((int64_t)v);
                } else {
                    words[k] = (uint32_t)v;
                }
                v += step;
            }
        } else {
            uint32_t k = 0;
            for (uint32_t j = 0; j < this_units; ++j) {
                for (uint32_t e = 0; e < unit_elems; ++e, ++k) {
                    if constexpr (value_encoding == ENCODE_FLOAT32) {
                        words[k] = encode_float32((int64_t)v);
                    } else {
                        words[k] = (uint32_t)v;
                    }
                    v += step;
                }
                v += skip;
            }
        }

        if constexpr (store_mapping == STORE_TILE) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = slot_addr + j * unit_bytes;
                const uint32_t page = unit0 + j * unit_stride;
                noc_async_write(src, out.get_noc_addr(page, 0), half_unit_bytes);
                noc_async_write(src + half_unit_bytes, out.get_noc_addr(page, face_bytes), half_unit_bytes);
            }
        } else {
            const uint32_t elems_left = num_elems - unit0 * unit_elems;
            const uint32_t run_elems = block_elems < elems_left ? block_elems : elems_left;
            noc_async_write(slot_addr, out.get_noc_addr(0, unit0 * unit_bytes), run_elems * elem_bytes);
        }
        unit0 += this_units * unit_stride;
    }

    noc_async_write_barrier();
}
