// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Union-of-experts gate|up weight streamer (NCRISC, NOC0) for the exact top-1 expert layers of the release settings
// (GPT_OSS_DECODE_SPLIT_RANKS, fused_decode/mxfp4_split.py) in the fused verify MoE (dflash/moe_fused.py,
// fused_decode/union.py ExpertGateUpUnion with split=True). Each column segment in DRAM is [BFP4 part][BFP2 part]
// [rounded BFP4 part] (part4 / part2 / part4 bytes), laid out like the BFP4 streams (stream_gate_up_union_reader.cpp).
// Union slot e is exact when bit e of the router's exact-expert mask (word 31 of the union buffer, MOE_EXACT_TOP1) is
// set: some row routes to it as its top-1 expert. Per column: an exact expert's BFP4 part -> one cb_w page and its
// BFP2 part -> one cb_w2 page; another expert's rounded BFP4 part -> one cb_w page (no cb_w2 page). The compute
// (stream_gate_up_union_compute.cpp UNION_SPLIT) runs the compressed custom_mm on them. MOE_PRED: the P predicted
// experts are prefetched before the union is known, a page per column: the exact parts (BFP4 -> MOE_PRED_CB, BFP2 ->
// MOE_PRED_CB2) of a prediction the router flags as exact, else the rounded part (-> MOE_PRED_CB); a prediction is
// kept when its exactness matches (moe_order::make_order_split), else it is streamed.
//
// runtime args: [w_addr, union_addr, bank_id, vc, reader_offset_bytes]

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

    constexpr uint32_t cb_w4 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(2);
    constexpr uint32_t cols = get_compile_time_arg_val(3);  // this core's columns of one expert (2 x pairs)
    constexpr uint32_t expert_stride = get_compile_time_arg_val(4);
    constexpr uint32_t part4 = get_compile_time_arg_val(5);
    constexpr uint32_t part2 = get_compile_time_arg_val(6);
    constexpr uint32_t page4 = get_compile_time_arg_val(7);
    constexpr uint32_t page2 = get_compile_time_arg_val(8);
    constexpr uint32_t seg_bytes = get_compile_time_arg_val(9);  // part4 + part2 + part4
    constexpr auto uni_args = TensorAccessorArgs<10>();
    (void)page4;
    (void)page2;  // (the parts are read in NOC_MAX_BURST_SIZE packets + a tail)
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
    cb_reserve_back(MOE_PRED_CB, P * cols);
    cb_reserve_back(MOE_PRED_CB2, P * cols);
    {
        // prediction k (bit 16: exact): its exact BFP4 + BFP2 parts, or its rounded part (no BFP2 page filled)
        const uint32_t pre4 = get_write_ptr(MOE_PRED_CB), pre2 = get_write_ptr(MOE_PRED_CB2);
        for (uint32_t k = 0; k < P; ++k) {
            const bool ex = (pred[k] >> 16) & 1;
            const uint32_t b = w_addr + (pred[k] & 0xFFFF) * expert_stride + reader_offset;
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t i = k * cols + c;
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
    // fused MoE program (dflash/moe_fused.py): the router's union is written (program semaphore 1)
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
        noc_async_read_barrier();             // the prefetch
        cb_push_back(MOE_PRED_CB, P * cols);  // compute takes the kept ones, skips the others
        cb_push_back(MOE_PRED_CB2, P * cols);
    }
#else
    for (uint32_t e = 0; e < num_sel; ++e) {
        order[e] = e;
    }
#endif

    const uint64_t w_base = get_noc_addr_from_bank_id<true>(bank_id, w_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);

    // Triple-buffered columns in each CB, one extra column in flight (transaction ids 1..3).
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
    // one part (contiguous in DRAM and in its CB page) in packets of the NOC's largest size, then a tail (as
    // stream_gate_up_union_reader.cpp: fewer, larger packets than a size dividing the part)
    auto read_part = [&](uint32_t src, uint32_t dst, const uint32_t bytes) __attribute__((always_inline)) {
        const uint32_t pkt = NOC_MAX_BURST_SIZE < bytes ? NOC_MAX_BURST_SIZE : bytes;
        const uint32_t full = bytes / pkt;
        const uint32_t tail = bytes - full * pkt;
        noc_async_read_one_packet_set_state<true>(w_base, pkt, vc);
        for (uint32_t p = 0; p < full; ++p) {
            noc_async_read_one_packet_with_state_with_trid(w_base, src, dst, trid);
            src += pkt;
            dst += pkt;
        }
        if (tail > 0) {
            noc_async_read_one_packet_set_state<true>(w_base, tail, vc);
            noc_async_read_one_packet_with_state_with_trid(w_base, src, dst, trid);
        }
    };
    bool has2[num_buffers + 1];  // per transaction id: whether its column filled a cb_w2 page
    uint32_t issued = 0;

    for (uint32_t e = e0; e < num_sel; ++e) {
        const bool exact = (xmask >> order[e]) & 1;
        const uint32_t base = static_cast<uint32_t>(uni[1 + order[e]]) * expert_stride + reader_offset;
        for (uint32_t c = 0; c < cols; ++c) {
            noc_async_read_set_trid(trid);
            has2[trid] = exact;
            uint32_t src = base + c * seg_bytes + (exact ? 0 : round_skip);
            read_part(src, w4, part4);
            src += part4;
            w4 += part4;
            if (exact) {
                read_part(src, w2, part2);
                w2 += part2;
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
