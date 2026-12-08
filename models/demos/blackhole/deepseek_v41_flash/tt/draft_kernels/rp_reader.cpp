// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter router front (DSV41_DRAFT_ROUTER_PRE), reader (NCRISC): the gate-logits tile t, and tile c of the [1,1,1,E] zero and bias rows with
// row 0 copied into every row (binary_ng's ROW_B broadcast reader does the same before its add).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include <ttnn/operations/eltwise/binary_ng/device/kernels/dataflow/fill_tile_utils.hpp>

void kernel_main() {
    constexpr uint32_t cb_l = get_compile_time_arg_val(0);
    constexpr uint32_t cb_z = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr auto l_args = TensorAccessorArgs<3>();
    constexpr auto z_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();

    const uint32_t t = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto l_acc = TensorAccessor(l_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto z_acc = TensorAccessor(z_args, get_common_arg_val<uint32_t>(1), 4096);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2), 4096);
    experimental::CB cl(cb_l), cz(cb_z), cbb(cb_b);
    cl.reserve_back(1);
    cz.reserve_back(1);
    cbb.reserve_back(1);
    noc.async_read(l_acc, cl, 4096, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(z_acc, cz, 4096, {.page_id = c, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(b_acc, cbb, 4096, {.page_id = c, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    fill_tile_with_first_row(cz.get_write_ptr());
    fill_tile_with_first_row(cbb.get_write_ptr());
    cl.push_back(1);
    cz.push_back(1);
    cbb.push_back(1);
}
