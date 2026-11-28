// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q reader: per K-block the multicast Rb x kb_q block of qr (receive credit only: a sender wrote it) and, unless the
// Q writer streams it (wqb_on_writer), this core's kb_q x C block of wq_b from DRAM. rope_hadamard: then the
// multicast rotation, trans_matrix and cos / sin row chunks (credit only).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "indexer_fused_q.hpp"
#define INDEXER_FUSED_Q_SPLIT_DATAFLOW
#include "indexer_fused_q_split.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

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
    constexpr bool wqb_on_writer = get_compile_time_arg_val(13) != 0;
    constexpr uint32_t wqb_read_ahead = get_compile_time_arg_val(14);
    constexpr uint32_t col_stride = get_compile_time_arg_val(15);
    constexpr auto wqb_args = TensorAccessorArgs<16>();
    constexpr uint32_t split_base = wqb_args.next_compile_time_args_offset();
    constexpr uint32_t cb_q_out2 = get_compile_time_arg_val(split_base);
    constexpr uint32_t noc0_num = get_compile_time_arg_val(split_base + 1);
    constexpr uint32_t noc0_den = get_compile_time_arg_val(split_base + 2);
    constexpr uint32_t sb_h = get_compile_time_arg_val(split_base + 3);
    constexpr uint32_t q_tile_bytes = get_compile_time_arg_val(split_base + 4);
    constexpr auto q_args = TensorAccessorArgs<split_base + 5>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("qr_ct_offset"), get_named_compile_time_arg_val("qr_rt_offset")>();
    constexpr uint32_t num_k_blocks = Kt_q / kb_q;

    const uint32_t wqb_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const auto wqb = TensorAccessor(wqb_args, wqb_addr, wqb_tile_bytes);

#ifdef IF_ABL_Q
    return;
#endif
    Noc noc;
    auto pipe = mc.receiver(noc);
    MaybeDeviceZoneScope("q_rd");
    if constexpr (wqb_on_writer) {
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            cb_reserve_back(cb_qr_block, Rb * kb_q);
            pipe.receive(kb);
            cb_push_back(cb_qr_block, Rb * kb_q);
        }
    } else if constexpr (wqb_read_ahead > 1) {
        // wqb_read_ahead wq_b blocks in flight; each qr round is acked before (not after) the wq_b barrier
        indexer_fused::WqbStream<
            cb_wqb_block,
            kb_q,
            C,
            Nq_t,
            num_k_blocks,
            wqb_tile_bytes,
            wqb_read_ahead,
            col_stride,
            decltype(wqb)>
            wq(wqb, n0);
        wq.prime();
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            cb_reserve_back(cb_qr_block, Rb * kb_q);
            pipe.receive(kb);
            cb_push_back(cb_qr_block, Rb * kb_q);
            wq.refill();
            wq.land(kb);
            wq.refill();
        }
        wq.finish();
    } else {
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            cb_reserve_back(cb_wqb_block, kb_q * C);
#ifndef IF_ABL_WQB
            indexer_fused::issue_wqb_block<kb_q, C, Nq_t, wqb_tile_bytes, col_stride>(
                wqb, n0, kb, get_write_ptr(cb_wqb_block));
#endif
            cb_reserve_back(cb_qr_block, Rb * kb_q);
#ifndef IF_ABL_QR
            pipe.receive(kb);
#endif
            cb_push_back(cb_qr_block, Rb * kb_q);
            noc_async_read_barrier();
            cb_push_back(cb_wqb_block, kb_q * C);
        }
    }
    if constexpr (!rope) {
        // this core's NoC0 share of the q writes (indexer_fused_q_split.hpp)
        const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(1), q_tile_bytes);
        indexer_fused::write_q_share<Rb, C, sb_h, noc0_num, noc0_den, true, col_stride, q_tile_bytes>(cb_q_out2, q, n0);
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
