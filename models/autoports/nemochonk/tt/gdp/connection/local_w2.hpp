// SPDX-License-Identifier: Apache-2.0
#pragma once

// CB4 has 16 receive slots per helper, each containing four rank-ordered
// BF16 rows. All helpers and both senders allocate CB4 at the same address.
// Common arguments are the rank followed by the 32 helper coordinates.
inline uint32_t local_w2_base() { return get_write_ptr(4) + get_common_arg_val<uint32_t>(0) * 6144; }

inline uint64_t local_w2_row(uint32_t base, uint32_t row) {
    const auto xy = get_common_arg_val<uint32_t>(1 + row % 32);
    return get_noc_addr(xy >> 16, xy & 65535, base + (row / 32 % 16) * 4 * 6144);
}
