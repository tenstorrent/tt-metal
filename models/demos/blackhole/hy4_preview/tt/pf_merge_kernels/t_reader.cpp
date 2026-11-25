// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// hy4opt: tilize + per-token scale (sparse-attention partials o [H, n, 512] ROW_MAJOR bf16 x s [H, n/32 tiles] TILE bf16 -> [H, n, 512] TILE), reader.
// Core h = head h: for each token tile-row r (NR of them) reads the 32 RM rows (1024 B pages h * n + r * 32 + i) into cb_in (16 tile-pages = one tile-row block) and the scale tile
// page h * NR + r into cb_s. CT: 0 cb_in, 1 cb_s, 2 NR, 3 n, accessors src, s. Common: addr src, addr s. RT: h.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_s = get_compile_time_arg_val(1);
    constexpr uint32_t NR = get_compile_time_arg_val(2);
    constexpr uint32_t NTOK = get_compile_time_arg_val(3);
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto s_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const uint32_t h = get_arg_val<uint32_t>(0);
    const auto src_acc = TensorAccessor(src_args, get_common_arg_val<uint32_t>(0), 1024);
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(1), 2048);
    Noc noc;
    experimental::CB cin(cb_in), cs(cb_s);
    for (uint32_t r = 0; r < NR; ++r) {
        cin.reserve_back(16);
        cs.reserve_back(1);
        for (uint32_t i = 0; i < 32; ++i) {
            noc.async_read(
                src_acc, cin, 1024, {.page_id = h * NTOK + r * 32 + i, .offset_bytes = 0}, {.offset_bytes = i * 1024});
        }
        noc.async_read(s_acc, cs, 2048, {.page_id = h * NR + r, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cin.push_back(16);
        cs.push_back(1);
    }
}
