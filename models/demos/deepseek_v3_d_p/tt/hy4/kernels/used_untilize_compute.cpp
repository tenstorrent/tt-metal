// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize of the rows in use (tt/hy4/shared_experts.py), compute: the stock untilize of `tiles_per_row`-wide tile
// rows (ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp, as untilize/device/kernels/compute/untilize.cpp calls it),
// with the number of tile rows taken from the page the reader pushes before any tile. The page is read on the
// unpack thread and handed to the math and pack threads through the mailbox (the routed-expert op's way of handing
// a device-read count to its three threads: unified_routed_expert_ffn/device/kernels/compute/fused_swiglu.cpp).
//
// compile-time args: [cb_in, cb_out, cb_param, tiles_per_row]

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_param = get_compile_time_arg_val(2);
    constexpr uint32_t tiles_per_row = get_compile_time_arg_val(3);

    compute_kernel_hw_startup(cb_in, cb_out);

    CircularBuffer param_cb(cb_param);
    param_cb.wait_front(1);  // pushed once by the reader, before its first tile; never popped

    uint32_t tile_rows = 0;
    UNPACK(({
        const uint32_t param_l1 = get_local_cb_interface(cb_param).fifo_rd_ptr << 4;
        tile_rows = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(param_l1);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, tile_rows);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, tile_rows);
    }));
    MATH(tile_rows = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(tile_rows = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)

    if (tile_rows == 0) {
        return;
    }
    compute_kernel_lib::untilize<
        tiles_per_row,
        cb_in,
        cb_out,
        compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(tile_rows);
}
