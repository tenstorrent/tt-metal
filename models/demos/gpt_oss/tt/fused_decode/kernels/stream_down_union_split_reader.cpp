// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Union-of-experts down weight streamer (NCRISC, NOC0) for the exact top-1 expert layers (GPT_OSS_DECODE_SPLIT_RANKS)
// in the fused verify MoE: the balanced down layout of the split streams (experts/weights.py
// load_decode_down_bal_split): per bank, expert-major, this bank's columns, each column segment
// [BFP4 part][BFP2 part][rounded BFP4 part] (part4 / part2 / part4 bytes, K tiles trimmed to the unpadded
// intermediate). Union slot e is exact when bit e of the router's mask (word 31 of the union buffer) is set. Per
// column of this core: an exact expert's BFP4 part -> one cb_w page, its BFP2 part -> one cb_w2 page; another
// expert's rounded part -> one cb_w page. The compute (stream_down_union_compute.cpp UNION_SPLIT) accumulates the
// compressed custom_mm of every column over the union. MOE_PRED: as stream_gate_up_union_split_reader.cpp.
//
// runtime args: [w_addr, union_addr, bank_id, vc, reader_offset_bytes, ..., ncols (D_NCOLS_ARG)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#ifdef MOE_PRED
#include "moe_order.hpp"
#endif

void kernel_main() {
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t uni_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t vc = get_arg_val<uint32_t>(3);
    const uint32_t reader_offset = get_arg_val<uint32_t>(4);
    const uint32_t ncols = get_arg_val<uint32_t>(D_NCOLS_ARG);  // this core's columns (balanced layout)

    constexpr uint32_t cb_w4 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(2);
    constexpr uint32_t expert_stride = get_compile_time_arg_val(3);
    constexpr uint32_t part4 = get_compile_time_arg_val(4);
    constexpr uint32_t part2 = get_compile_time_arg_val(5);
    constexpr uint32_t page4 = get_compile_time_arg_val(6);
    constexpr uint32_t page2 = get_compile_time_arg_val(7);
    constexpr uint32_t seg_bytes = get_compile_time_arg_val(8);  // part4 + part2 + part4
    constexpr auto uni_args = TensorAccessorArgs<9>();
    static_assert(part4 % page4 == 0 && part2 % page2 == 0, "pages must divide the parts");
    static_assert(page4 <= NOC_MAX_BURST_SIZE && page2 <= NOC_MAX_BURST_SIZE, "one page must fit one NOC packet");
    constexpr uint32_t round_skip = part4 + part2;

#ifdef MOE_PRED
    // runtime args 5..7: hub (router) noc x, y, this layer's prediction address
    constexpr uint32_t P = MOE_PRED;
    uint32_t pred[P];
    cb_reserve_back(cb_idx, 1);
    moe_order::read_pred<P>(
        get_arg_val<uint32_t>(5),
        get_arg_val<uint32_t>(6),
        get_arg_val<uint32_t>(7),
        get_write_ptr(cb_idx) + 128,
        MOE_PRED_SEM,
        pred);
    cb_reserve_back(MOE_PRED_CB, P * ncols);
    cb_reserve_back(MOE_PRED_CB2, P * ncols);
    {
        // prediction k (bit 16: exact): its exact BFP4 + BFP2 parts, or its rounded part (no BFP2 page filled)
        const uint32_t pre4 = get_write_ptr(MOE_PRED_CB), pre2 = get_write_ptr(MOE_PRED_CB2);
        for (uint32_t k = 0; k < P; ++k) {
            const bool ex = (pred[k] >> 16) & 1;
            const uint32_t b = w_addr + (pred[k] & 0xFFFF) * expert_stride + reader_offset;
            for (uint32_t c = 0; c < ncols; ++c) {
                const uint32_t i = k * ncols + c;
                const uint32_t src = b + c * seg_bytes;
                if (ex) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, src), pre4 + i * part4, part4);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, src + part4), pre2 + i * part2, part2);
                } else {
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, src + round_skip), pre4 + i * part4, part4);
                }
            }
        }
    }
#endif
#ifndef MOE_NO_ROUTER
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
#endif
    cb_reserve_back(cb_idx, 1);
    const uint32_t idx_l1 = get_write_ptr(cb_idx);
    const auto s_uni = TensorAccessor(uni_args, uni_addr, 128);
    noc_async_read(s_uni.get_noc_addr(0), idx_l1, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint16_t* uni = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1);
    const uint32_t num_sel = uni[0];
    const uint32_t xmask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1)[31];
    uint32_t order[32];
    uint32_t e0 = 0;  // first union slot (in `order`) streamed from DRAM
#ifdef MOE_PRED
    {
        uint32_t kept_pred[P];
        e0 = moe_order::make_order_split<P>(pred, uni, order, kept_pred, xmask);
        noc_async_read_barrier();              // the prefetch
        cb_push_back(MOE_PRED_CB, P * ncols);  // compute takes the kept ones, skips the others
        cb_push_back(MOE_PRED_CB2, P * ncols);
    }
#else
    for (uint32_t e = 0; e < num_sel; ++e) {
        order[e] = e;
    }
#endif

    const uint64_t w_base = get_noc_addr_from_bank_id<true>(bank_id, w_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);

    constexpr uint32_t num_buffers = 3;
    constexpr uint32_t extra_in_flight = 1;
    cb_reserve_back(cb_w4, extra_in_flight + 1);
    cb_reserve_back(cb_w2, extra_in_flight + 1);
    uint32_t w4 = get_write_ptr(cb_w4);
    uint32_t w2 = get_write_ptr(cb_w2);
    const uint32_t base4 = w4, end4 = w4 + num_buffers * part4;
    const uint32_t base2 = w2, end2 = w2 + num_buffers * part2;
    uint32_t free_blocks = num_buffers;
    uint32_t trid = 1;
    uint32_t trid_to_wait = 1;
    bool has2[num_buffers + 1];
    uint32_t issued = 0;

    for (uint32_t e = e0; e < num_sel; ++e) {
        const bool exact = (xmask >> order[e]) & 1;
        const uint32_t base = static_cast<uint32_t>(uni[1 + order[e]]) * expert_stride + reader_offset;
        for (uint32_t c = 0; c < ncols; ++c) {
            noc_async_read_set_trid(trid);
            has2[trid] = exact;
            uint32_t src = base + c * seg_bytes + (exact ? 0 : round_skip);
            noc_async_read_one_packet_set_state<true>(w_base, page4, vc);
            for (uint32_t p = 0; p < part4 / page4; ++p) {
                noc_async_read_one_packet_with_state_with_trid(w_base, src, w4, trid);
                src += page4;
                w4 += page4;
            }
            if (exact) {
                noc_async_read_one_packet_set_state<true>(w_base, page2, vc);
                for (uint32_t p = 0; p < part2 / page2; ++p) {
                    noc_async_read_one_packet_with_state_with_trid(w_base, src, w2, trid);
                    src += page2;
                    w2 += page2;
                }
            }
            ++issued;
            if (free_blocks == num_buffers - extra_in_flight) {
                noc_async_read_barrier_with_trid(trid_to_wait);
                cb_push_back(cb_w4, 1);
                if (has2[trid_to_wait]) {
                    cb_push_back(cb_w2, 1);
                }
                trid_to_wait = trid_to_wait == num_buffers ? 1 : trid_to_wait + 1;
                cb_reserve_back(cb_w4, extra_in_flight + 1);
                cb_reserve_back(cb_w2, extra_in_flight + 1);
            } else {
                free_blocks -= 1;
            }
            trid = trid == num_buffers ? 1 : trid + 1;
            if (w4 >= end4) {
                w4 = base4;
            }
            if (w2 >= end2) {
                w2 = base2;
            }
        }
    }
    const uint32_t pending = issued < extra_in_flight ? issued : extra_in_flight;
    for (uint32_t i = 0; i < pending; ++i) {
        noc_async_read_barrier_with_trid(trid_to_wait);
        cb_push_back(cb_w4, 1);
        if (has2[trid_to_wait]) {
            cb_push_back(cb_w2, 1);
        }
        trid_to_wait = trid_to_wait == num_buffers ? 1 : trid_to_wait + 1;
    }
#ifdef MOE_PRED
    noc_async_atomic_barrier();  // read_pred's notification to the hub
#endif
}
