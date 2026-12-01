// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#include "ttnn/operations/eltwise/binary_ng/device/kernels/dataflow/fill_tile_utils.hpp"

#ifdef ARCH_QUASAR
// The shared row-broadcast fills replicate row 0 with small NoC reads from this core to itself,
// which the Quasar simulator rejects. On Quasar the ternary readers replicate the row with plain
// stores instead: row 0 of faces 0 and 1 into their rows 1-15, then faces 0 and 1 into faces 2
// and 3. The host picks the fill by name per dtype (FILL_TILE_WITH_FIRST_ROW*), so the two NoC
// fills are renamed to these versions below.
namespace ternary_quasar {

template <uint32_t kRowBytes, uint32_t kFaceBytes>
FORCE_INLINE void fill_tile_with_first_row_by_stores(uint32_t l1_write_ptr) {
    constexpr uint32_t kRowWords = kRowBytes / sizeof(uint32_t);
    constexpr uint32_t kFaceWords = kFaceBytes / sizeof(uint32_t);
    auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_write_ptr);
    for (uint32_t face = 0; face < 2; ++face) {
        volatile tt_l1_ptr uint32_t* f = ptr + face * kFaceWords;
        for (uint32_t i = 0; i < kRowWords; ++i) {
            const uint32_t v = f[i];
            for (uint32_t row = 1; row < kFaceWords / kRowWords; ++row) {
                f[row * kRowWords + i] = v;
            }
        }
    }
    for (uint32_t i = 0; i < 2 * kFaceWords; ++i) {
        ptr[2 * kFaceWords + i] = ptr[i];
    }
}

// 16-bit elements: 32 B rows, 512 B faces.
FORCE_INLINE void fill_tile_with_first_row_bfloat16(uint32_t l1_write_ptr) {
    fill_tile_with_first_row_by_stores<32, 512>(l1_write_ptr);
}

// 32-bit elements: 64 B rows, 1024 B faces.
FORCE_INLINE void fill_tile_with_first_row(uint32_t l1_write_ptr) {
    fill_tile_with_first_row_by_stores<64, 1024>(l1_write_ptr);
}

}  // namespace ternary_quasar

#define fill_tile_with_first_row_bfloat16 ternary_quasar::fill_tile_with_first_row_bfloat16
#define fill_tile_with_first_row ternary_quasar::fill_tile_with_first_row
#endif
