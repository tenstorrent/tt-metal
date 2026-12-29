// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q reader: per K-block the multicast Rb x kb_q block of qr (receive credit only: a sender wrote it) and this core's
// kb_q x C block of wq_b from DRAM. rope_hadamard: then the multicast rotation, trans_matrix and cos / sin row chunks
// (credit only).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "indexer_fused_args.hpp"
#include "indexer_fused_q.hpp"
#include "indexer_fused_roles.hpp"
#include <api/debug/kernel_profiler.hpp>

using namespace dataflow_kernel_lib;

void kernel_main() {
    namespace ct = indexer_fused::q_reader_ct;
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(ct::CB_QR_BLOCK);
    constexpr uint32_t cb_wqb_block = get_compile_time_arg_val(ct::CB_WQB_BLOCK);
    constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
    constexpr uint32_t kb_q = get_compile_time_arg_val(ct::KB_Q);
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t Kt_q = get_compile_time_arg_val(ct::KT_Q);
    constexpr uint32_t Nq_t = get_compile_time_arg_val(ct::NQ_T);
    constexpr uint32_t wqb_tile_bytes = get_compile_time_arg_val(ct::WQB_TILE_BYTES);
    constexpr bool rope = get_compile_time_arg_val(ct::ROPE) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(ct::CB_ROPE_CS);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(ct::CB_ROT);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(ct::CB_TRANS);
    constexpr uint32_t rope_rows = get_compile_time_arg_val(ct::ROPE_ROWS);
    constexpr uint32_t col_stride = get_compile_time_arg_val(ct::COL_STRIDE);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
    constexpr auto wqb_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("qr_ct_offset"), get_named_compile_time_arg_val("qr_rt_offset")>();
    constexpr uint32_t num_k_blocks = Kt_q / kb_q;
    constexpr uint32_t Rbp = Rb / row_blocks;
    constexpr uint32_t ncs = rope ? Rbp / rope_rows : 0;

    const uint32_t wqb_addr = get_common_arg_val<uint32_t>(indexer_fused::q_reader_common::WQB_ADDR);
    const uint32_t n0 = get_arg_val<uint32_t>(indexer_fused::q_core_rt::N0);
    const auto wqb = TensorAccessor(wqb_args, wqb_addr, wqb_tile_bytes);

    Noc noc;
    auto pipe = mc.receiver(noc);
    DeviceZoneScopedN("q_rd");
    // Per row block: qr K-blocks (multicast) with this core's wq_b columns (re-read every block), then rope_hadamard's
    // cos / sin chunks; the rotation and trans_matrix after block 0's K-blocks.
    for (uint32_t b = 0; b < row_blocks; ++b) {
        if constexpr (get_compile_time_arg_val(ct::SSMAX)) {
            // Read only this core's columns, in the same order as the SSMax coefficients.
            // Both factors and projected queries are BF16 tiles interleaved in DRAM.
            const auto q = TensorAccessor(
                wqb_args,
                get_common_arg_val<uint32_t>(indexer_fused::q_reader_common::PROJECTED_Q_ADDR),
                wqb_tile_bytes);
            constexpr auto cb = indexer_fused::cb::PROJECTED_Q;
            cb_reserve_back(cb, Rbp * C);
            indexer_fused::issue_wqb_block<Rbp, C, Nq_t, wqb_tile_bytes, col_stride>(q, n0, b, get_write_ptr(cb));
            noc_async_read_barrier();
            cb_push_back(cb, Rbp * C);
        }
        const uint32_t base = indexer_fused::qr_block_base(b, num_k_blocks, ncs, rope);
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            cb_reserve_back(cb_wqb_block, kb_q * C);
            indexer_fused::issue_wqb_block<kb_q, C, Nq_t, wqb_tile_bytes, col_stride>(
                wqb, n0, kb, get_write_ptr(cb_wqb_block));
            cb_reserve_back(cb_qr_block, Rbp * kb_q);
            pipe.receive(base + kb);
            cb_push_back(cb_qr_block, Rbp * kb_q);
            noc_async_read_barrier();
            cb_push_back(cb_wqb_block, kb_q * C);
        }
        if constexpr (rope) {
            auto receive_const = [&](uint32_t cb, uint32_t n, uint32_t round) {
                cb_reserve_back(cb, n);
                pipe.receive(round);
                cb_push_back(cb, n);
            };
            if (b == 0) {
                receive_const(cb_rot, indexer_fused::kRopeTiles, num_k_blocks);
                receive_const(cb_trans, 1, num_k_blocks + 1);
            }
            for (uint32_t c = 0; c < ncs; ++c) {
                receive_const(
                    cb_rope_cs,
                    indexer_fused::kRopeCsTiles * rope_rows,
                    indexer_fused::qr_cs_round(b, c, num_k_blocks, ncs, rope));
            }
        }
    }
}
