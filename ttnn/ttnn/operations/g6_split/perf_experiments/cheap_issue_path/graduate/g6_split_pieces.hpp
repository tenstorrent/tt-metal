// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split — piece table + output accessor groups, shared by the permute writer and the
// gather kernel (one source of truth for how the host lays the table out).
//
// Piece table (common runtime args from CRTA on, CT parameters from CTA on):
//   CT  [CTA+0] K, [CTA+1] table_mode, [CTA+2] len_reg, [CTA+3] len_last,
//       [CTA+4] grp_reg, [CTA+5] grp_last, [CTA+6] apsz_reg, [CTA+7] apsz_last
//   CRTA[0..K-1]  piece base addresses (patched on every call)
//   table_mode 0 (compact: pieces 0..K-2 share len/group/aligned page size): nothing more
//   table_mode 1 (full): CRTA[K+k] = len_k | group_k << 28, CRTA[2K+k] = aligned page size_k
// `len` is in the unit the kernel works in (pages along the split dim for the permute
// writer, elements for the gather kernel).
//
// Accessor groups: pieces whose TensorAccessorArgs differ only in the aligned page size share
// a group; the host always emits PIECE_ACC_GROUPS arg sets (unused ones duplicate group 0), so
// every TensorAccessorArgs below is well formed. The aligned page size is passed explicitly.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PIECE_ACC_GROUPS = 4;
constexpr uint32_t PIECE_TABLE_CT_ARGS = 8;

template <uint32_t CTA, uint32_t CRTA>
struct PieceTable {
    static constexpr uint32_t K = get_compile_time_arg_val(CTA + 0);
    static constexpr uint32_t mode = get_compile_time_arg_val(CTA + 1);
    static constexpr uint32_t len_reg = get_compile_time_arg_val(CTA + 2);
    static constexpr uint32_t len_last = get_compile_time_arg_val(CTA + 3);
    static constexpr uint32_t grp_reg = get_compile_time_arg_val(CTA + 4);
    static constexpr uint32_t grp_last = get_compile_time_arg_val(CTA + 5);
    static constexpr uint32_t apsz_reg = get_compile_time_arg_val(CTA + 6);
    static constexpr uint32_t apsz_last = get_compile_time_arg_val(CTA + 7);

    static uint32_t addr(uint32_t k) { return get_common_arg_val<uint32_t>(CRTA + k); }
    static uint32_t len(uint32_t k) {
        if constexpr (mode == 0) {
            return (k + 1 < K) ? len_reg : len_last;
        } else {
            return get_common_arg_val<uint32_t>(CRTA + K + k) & 0x0FFFFFFFu;
        }
    }
    static uint32_t group(uint32_t k) {
        if constexpr (mode == 0) {
            return (k + 1 < K) ? grp_reg : grp_last;
        } else {
            return get_common_arg_val<uint32_t>(CRTA + K + k) >> 28;
        }
    }
    static uint32_t apsz(uint32_t k) {
        if constexpr (mode == 0) {
            return (k + 1 < K) ? apsz_reg : apsz_last;
        } else {
            return get_common_arg_val<uint32_t>(CRTA + 2 * K + k);
        }
    }
};

// Call f(accessor) with the TensorAccessor of group g (base addr, aligned page size apsz).
// NUM_GROUPS == 1 compiles to a direct call.
template <uint32_t NUM_GROUPS, typename A0, typename A1, typename A2, typename A3, typename F>
FORCE_INLINE void with_piece_accessor(
    const A0& a0, const A1& a1, const A2& a2, const A3& a3, uint32_t g, uint32_t addr, uint32_t apsz, F&& f) {
    if constexpr (NUM_GROUPS == 1) {
        f(TensorAccessor(a0, addr, apsz));
    } else {
        switch (g) {
            case 0: f(TensorAccessor(a0, addr, apsz)); break;
            case 1: f(TensorAccessor(a1, addr, apsz)); break;
            case 2: f(TensorAccessor(a2, addr, apsz)); break;
            default: f(TensorAccessor(a3, addr, apsz)); break;
        }
    }
}
