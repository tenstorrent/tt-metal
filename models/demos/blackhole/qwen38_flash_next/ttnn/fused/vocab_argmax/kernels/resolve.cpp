// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// vocab_argmax resolve, one core: per row the first device with the largest value; its id over the whole vocabulary as
// an fp32 lane. Compile-time args: 0 rows, 1 devices, 2 output lanes, then TensorAccessorArgs gathered, output.
// Runtime args: 0 gathered, 1 output addresses, 2 the other lanes' integer, 3.. the devices' first ids.
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

constexpr uint32_t rows = get_compile_time_arg_val(0), devices = get_compile_time_arg_val(1);
constexpr uint32_t lanes = get_compile_time_arg_val(2), cb_page = 3, entry_words = 16;

// fp32 bits in the order of their values.
FORCE_INLINE uint32_t rank_of(uint32_t bits) { return bits >> 31 ? ~bits : bits | 0x80000000u; }
// The fp32 bits of an integer below 2^24 in magnitude.
FORCE_INLINE uint32_t fp32_of(int32_t value) {
    if (value == 0) {
        return 0;
    }
    uint32_t magnitude = value < 0 ? -value : value, exponent = 127 + 23;
    while (!(magnitude & 0x800000)) {
        magnitude <<= 1;
        --exponent;
    }
    return (value < 0 ? 0x80000000u : 0) | (exponent << 23) | (magnitude & 0x7FFFFF);
}

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(in_args, get_arg_val<uint32_t>(0));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    constexpr uint32_t page = devices * entry_words * 4;
    const uint32_t base = get_write_ptr(cb_page), stage = base + rows * page;
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read(in.get_noc_addr(r), base + r * page, page);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    const uint32_t fill = fp32_of(static_cast<int32_t>(get_arg_val<uint32_t>(2)));
    for (uint32_t r = 0; r < lanes; ++r) {
        if (r >= rows) {
            row[r] = fill;
            continue;
        }
        const uint32_t* entries = reinterpret_cast<const uint32_t*>(base + r * page);
        uint32_t best = 0;
        for (uint32_t d = 1; d < devices; ++d) {
            if (rank_of(entries[d * entry_words]) > rank_of(entries[best * entry_words])) {
                best = d;
            }
        }
        row[r] = fp32_of(entries[best * entry_words + 1] + get_arg_val<uint32_t>(3 + best));
    }
    settle(stage + (lanes - 1) * 4);
    noc_async_write(stage, out.get_noc_addr(0), lanes * 4);
    noc_async_write_barrier();
}
