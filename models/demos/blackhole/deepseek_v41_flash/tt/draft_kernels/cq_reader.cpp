// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter confidence quantization (DSV41_DRAFT_CONFQ), reader (NCRISC): tile 0 of the confidence logits, and a tile of the fp32 scalar that
// ttnn.multiply's scalar path fills its operand tile with.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t SCALAR = get_compile_time_arg_val(2);  // fp32 bits
    constexpr auto c_args = TensorAccessorArgs<3>();
    Noc noc;
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), 4096);
    experimental::CB ci(cb_in), cs(cb_sc);
    ci.reserve_back(1);
    cs.reserve_back(1);
    noc.async_read(c_acc, ci, 4096, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs.get_write_ptr());
    for (uint32_t i = 0; i < 1024; ++i) {
        s[i] = SCALAR;
    }
    noc.async_read_barrier();
    ci.push_back(1);
    cs.push_back(1);
}
