// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/operations/common/shared_with_host/bfp4_row.hpp"
#include <algorithm>

namespace {
// A normal BF16 significand is (128 + fraction) / 128. In units of
// 2^(shared-2) we shift it by 5 + the exponent gap. Gaps >= 4 always
// round to zero. Resolve exact halves toward even before saturation.
inline uint32_t nibble(uint32_t bits, uint32_t shared) {
    const uint32_t exponent = (bits >> 7) & 255;
    if (exponent == 0 || shared - exponent >= 4) {
        return 0;
    }
    const uint32_t significand = 128 | (bits & 127);
    const uint32_t shift = 5 + shared - exponent;
    const uint32_t bias = (1u << (shift - 1)) - 1 + ((significand >> shift) & 1);
    const uint32_t magnitude = std::min<uint32_t>(7, (significand + bias) >> shift);
    return magnitude == 0 ? 0 : magnitude | ((bits >> 12) & 8);
}

inline void pack_row(uint32_t src, uint32_t dst) {
    using namespace bfp4_row;
    auto* values = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    for (uint32_t group = 0; group < EXP_BYTES; ++group) {
        uint32_t peak = 0;
        for (uint32_t j = 0; j < GROUP_SIZE; ++j) {
            peak = std::max<uint32_t>(peak, values[GROUP_SIZE * group + j] & 0x7fff);
        }
        const uint32_t shared = peak >> 7;
        record[group] = shared;
        record[group + EXP_BYTES] = shared;
        for (uint32_t j = 0; j < GROUP_BYTES; ++j) {
            const uint32_t index = GROUP_SIZE * group + 2 * j;
            const auto lo = nibble(values[index], shared);
            const auto hi = nibble(values[index + 1], shared);
            record[DATA_OFFSET + GROUP_BYTES * group + j] = lo | (hi << 4);
        }
    }
}
}  // namespace

void kernel_main() {
    using namespace bfp4_row;
    constexpr uint32_t lane = get_compile_time_arg_val(0);
    constexpr auto in_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(in_args, get_arg_val<uint32_t>(0), BF16_BYTES);
    const auto output = TensorAccessor(out_args, get_arg_val<uint32_t>(1), ROW_BYTES);
    const uint32_t src = ((get_write_ptr(0) + 63) & ~63u) + lane * (BF16_BYTES + ROW_BYTES);
    const uint32_t dst = src + BF16_BYTES;
    const uint32_t end = get_arg_val<uint32_t>(3);
    for (uint32_t row = get_arg_val<uint32_t>(2); row < end; row += 2) {
        noc_async_read(input.get_noc_addr(row), src, BF16_BYTES);
        noc_async_read_barrier();
        pack_row(src, dst);
        noc_async_write(dst, output.get_noc_addr(row), ROW_BYTES);
        noc_async_write_barrier();
    }
}
