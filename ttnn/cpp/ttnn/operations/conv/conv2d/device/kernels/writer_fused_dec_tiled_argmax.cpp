// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder Tiled Argmax NCRISC helper (v3 - Streams [t_mid, t_end) on NOC1 in CHUNK=4 bursts to TRISC!):
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t mt = get_arg_val<uint32_t>(1);
    const uint32_t t_mid = get_arg_val<uint32_t>(2);
    const uint32_t t_end = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr auto logits_args = TensorAccessorArgs<1>();

    constexpr uint32_t CHUNK = 4u;
    constexpr uint32_t cb_id_in1 = tt::CBIndex::c_2;  // 2*CHUNK BF16 tiles (NCRISC -> TRISC)

    const uint32_t tile_bytes = get_tile_size(cb_id_in1);
    const auto s_logits = TensorAccessor(logits_args, logits_addr);
    CircularBuffer cb_in1(cb_id_in1);

    const uint32_t n1 = t_end - t_mid;
    const uint32_t row_tile_base = mt * Wt + t_mid;
    for (uint32_t i = 0; i < n1; i += CHUNK) {
        const uint32_t cnt = (i + CHUNK <= n1) ? CHUNK : (n1 - i);
        cb_in1.reserve_back(cnt);
        const uint32_t dst = cb_in1.get_write_ptr();
        for (uint32_t j = 0; j < cnt; ++j) {
            noc_async_read(s_logits.get_noc_addr(row_tile_base + i + j), dst + j * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        cb_in1.push_back(cnt);
    }
}
