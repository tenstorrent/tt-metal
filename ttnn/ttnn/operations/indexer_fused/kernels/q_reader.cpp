// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q reader: per K-block, this core's kb_q x C block of wq_b from DRAM (one barrier per block) and the multicast
// Rb x kb_q block of qr (receive credit only: the injector wrote it). rope_hadamard: then the multicast rotation,
// trans_matrix and cos / sin row chunks (credit only).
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
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wqb_block = get_compile_time_arg_val(1);
    constexpr uint32_t Rb = get_compile_time_arg_val(2);
    constexpr uint32_t kb_q = get_compile_time_arg_val(3);
    constexpr uint32_t C = get_compile_time_arg_val(4);
    constexpr uint32_t Kt_q = get_compile_time_arg_val(5);
    constexpr uint32_t Nq_t = get_compile_time_arg_val(6);
    constexpr uint32_t wqb_tile_bytes = get_compile_time_arg_val(7);
    constexpr bool rope = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(9);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(10);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(11);
    constexpr uint32_t rope_rows = get_compile_time_arg_val(12);
    constexpr auto wqb_args = TensorAccessorArgs<13>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("qr_ct_offset"), get_named_compile_time_arg_val("qr_rt_offset")>();
    constexpr uint32_t num_k_blocks = Kt_q / kb_q;

    const uint32_t wqb_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const auto wqb = TensorAccessor(wqb_args, wqb_addr, wqb_tile_bytes);

    Noc noc;
    auto pipe = mc.receiver(noc);
    DeviceZoneScopedN("q_rd");
    for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
        cb_reserve_back(cb_wqb_block, kb_q * C);
        const uint32_t wdst = get_write_ptr(cb_wqb_block);
        for (uint32_t kk = 0; kk < kb_q; ++kk) {
            for (uint32_t j = 0; j < C; ++j) {
                noc_async_read_tile((kb * kb_q + kk) * Nq_t + n0 + j, wqb, wdst + (kk * C + j) * wqb_tile_bytes);
            }
        }
        cb_reserve_back(cb_qr_block, Rb * kb_q);
        pipe.receive(kb);
        cb_push_back(cb_qr_block, Rb * kb_q);
        noc_async_read_barrier();
        cb_push_back(cb_wqb_block, kb_q * C);
    }
    if constexpr (rope) {
        uint32_t round = num_k_blocks;
        auto receive_const = [&](uint32_t cb, uint32_t n) {
            cb_reserve_back(cb, n);
            pipe.receive(round++);
            cb_push_back(cb, n);
        };
        receive_const(cb_rot, 16);
        receive_const(cb_trans, 1);
        for (uint32_t c = 0; c < Rb / rope_rows; ++c) {
            receive_const(cb_rope_cs, 4 * rope_rows);
        }
    }
}
