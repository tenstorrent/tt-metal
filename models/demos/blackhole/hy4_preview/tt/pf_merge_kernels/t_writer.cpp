// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// hy4opt: tilize + scale writer: core h writes, per token tile-row r, the 16 tiles of cb_o to pages (h * NR + r) * 16 + j of the TILE output. CT: 0 cb_o, 1 NR, accessor dst. Common: addr dst. RT: h.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_o = get_compile_time_arg_val(0);
    constexpr uint32_t NR = get_compile_time_arg_val(1);
    constexpr auto d_args = TensorAccessorArgs<2>();
    const uint32_t h = get_arg_val<uint32_t>(0);
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0), 2048);
    Noc noc;
    experimental::CB co(cb_o);
    for (uint32_t r = 0; r < NR; ++r) {
        co.wait_front(16);
        for (uint32_t j = 0; j < 16; ++j) {
            noc.async_write(co, d_acc, 2048, {.offset_bytes = j * 2048}, {.page_id = (h * NR + r) * 16 + j, .offset_bytes = 0});
        }
        noc.async_write_barrier();
        co.pop_front(16);
    }
}
