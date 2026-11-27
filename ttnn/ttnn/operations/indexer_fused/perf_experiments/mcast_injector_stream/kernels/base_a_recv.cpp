// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A cell on the Mcast helper channel "kw": the op's A reader pass 1 / pass 2 loops (hidden band + wk, band + wp).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t wk_blk = get_compile_time_arg_val(5);
    constexpr uint32_t cb_wp = get_compile_time_arg_val(6);
    constexpr uint32_t wp_blk = get_compile_time_arg_val(7);
    constexpr uint32_t nkb = get_compile_time_arg_val(8);
    constexpr uint32_t cb_hidden = get_compile_time_arg_val(9);
    constexpr uint32_t kb_a = get_compile_time_arg_val(10);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(11);
    constexpr uint32_t hidden_tile_bytes = get_compile_time_arg_val(12);
    constexpr bool HIDDEN = get_compile_time_arg_val(13) != 0;
    constexpr auto hidden_args = TensorAccessorArgs<14>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("kw_ct_offset"), get_named_compile_time_arg_val("kw_rt_offset")>();

    const uint32_t r0 = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const auto hidden = TensorAccessor(hidden_args, get_common_arg_val<uint32_t>(0), hidden_tile_bytes);

    Noc noc;
    auto pipe = mc.receiver(noc);
    uint32_t round = 0;
    for (uint32_t kb = 0; kb < nkb; ++kb, ++round) {
        cb_reserve_back(cb_hidden, kb_a);
        if constexpr (HIDDEN) {
            const uint32_t dst = get_write_ptr(cb_hidden);
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t kk = 0; kk < kb_a; ++kk) {
                    noc_async_read_tile((r0 + i) * Kt_a + kb * kb_a + kk, hidden, dst + kk * hidden_tile_bytes);
                }
            }
        }
        cb_reserve_back(cb_wk, wk_blk);
        pipe.receive(round);
        cb_push_back(cb_wk, wk_blk);
        noc_async_read_barrier();
        cb_push_back(cb_hidden, kb_a);
    }
    for (uint32_t kb = 0; kb < nkb; ++kb, ++round) {
        cb_reserve_back(cb_hidden, kb_a);
        cb_push_back(cb_hidden, kb_a);
        cb_reserve_back(cb_wp, wp_blk);
        pipe.receive(round);
        cb_push_back(cb_wp, wp_blk);
    }
}
