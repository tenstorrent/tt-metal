// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of key_mask (attn role, -PPLX): for unit u = b * St + j it reads key_bias tile (b, j) (fp32
// [B, 1, 1, S] TILE: row 0 holds the bias) and builds a bf16 tile whose 32 rows all equal that row (faces 0/2
// take face 0's row 0, faces 1/3 face 1's row 0; bf16 = upper half of the fp32 word: exact for 0 and -1e9).
// Compile-time args: TensorAccessorArgs(key_bias)
// Runtime args: bias_addr, count, start

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t b_addr = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    constexpr auto b_args = TensorAccessorArgs<0>();

    Noc noc;
    CircularBuffer cb_tile(tt::CBIndex::c_0);  // bf16 broadcast tile -> compute
    CircularBuffer cb_raw(tt::CBIndex::c_1);   // fp32 key_bias tile (scratch)
    const uint32_t raw_bytes = get_tile_size(tt::CBIndex::c_1);
    const auto kb = TensorAccessor(b_args, b_addr);

    cb_raw.reserve_back(1);
    volatile tt_l1_ptr uint32_t* raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_raw.get_write_ptr());
    for (uint32_t u = start; u < start + count; ++u) {
        noc.async_read(kb, cb_raw, raw_bytes, {.page_id = u}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cb_tile.reserve_back(1);
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_tile.get_write_ptr());
        uint32_t packed[2][8];
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t src = half * 256;  // face 0 / face 1, row 0 (fp32 words)
            for (uint32_t c = 0; c < 8; ++c) {
                packed[half][c] = (raw[src + 2 * c] >> 16) | (raw[src + 2 * c + 1] & 0xFFFF0000u);
            }
        }
        for (uint32_t face = 0; face < 4; ++face) {
            const uint32_t* p = packed[face & 1];
            volatile tt_l1_ptr uint32_t* f = out + face * 128;  // 256 bf16 per face = 128 words
            for (uint32_t r = 0; r < 16; ++r) {
                for (uint32_t c = 0; c < 8; ++c) {
                    f[r * 8 + c] = p[c];
                }
            }
        }
        cb_tile.push_back(1);
    }
}
