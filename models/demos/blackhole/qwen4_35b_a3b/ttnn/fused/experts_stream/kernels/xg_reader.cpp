// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert gate|up weight streamer (NCRISC, NOC0), B2-EXPERTS P2a.  Pattern of gpt_oss fused_decode
// stream_gate_up_reader.cpp (per-bank column-major BFP4 weights, one contiguous byte range per (expert, reader),
// trid-pipelined reads) with a DATA-DEPENDENT expert count: the ids page is [A, local expert 0 .. A-1, ...] (uint16);
// A is handed to the compute kernel through cb_meta (read_tile_value).
//
// defines: COMPUTE_ONLY (no DRAM reads: the CB is only pushed), the weights are then whatever the CB holds.
// runtime args: [w_addr, idx_addr, bank_id, vc, reader_offset_bytes]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#ifdef XS_ROUTE_DEV
#include "xs_route.h"
#endif
#ifdef RG_BLOCKS
#include "rg_mc.h"  // K-M: 32 live rows = RG_BLOCKS row blocks, one core each; one reader per group streams, the rest receive by multicast
#endif

#ifndef NBLK
#define NBLK \
    1  // K2a-2: row blocks of ROWS rows each (ROWS = 8, NBLK = 2: 16 live rows); one block = the original single short
       // tile
#endif

#ifdef RG_BLOCKS
constexpr uint32_t kTot = RG_BLOCKS;  // total row blocks of the group's rows (the route covers ROWS * kTot rows)
#ifdef COMPUTE_ONLY
#error "RG_BLOCKS: no COMPUTE_ONLY"
#endif
#define RG_SEND(t) rg_mc::send(grp, rg_base, cb_base + ((t) - 1) * col_bytes, col_bytes)
#else
constexpr uint32_t kTot = NBLK;
#define RG_SEND(t)
#endif

void kernel_main() {
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t vc = get_arg_val<uint32_t>(3);
    const uint32_t reader_offset = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t kt = get_compile_time_arg_val(3);
    constexpr uint32_t cols = get_compile_time_arg_val(4);
    constexpr uint32_t expert_stride = get_compile_time_arg_val(5);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t idx_page_bytes = get_compile_time_arg_val(8);
    constexpr auto idx_args = TensorAccessorArgs<9>();

    constexpr uint32_t col_bytes = kt * tile_bytes;
    constexpr uint32_t pages_per_col = col_bytes / page_bytes;
    static_assert(pages_per_col * page_bytes == col_bytes, "page size must divide the column");

    cb_reserve_back(cb_idx, 1);
    const uint32_t idx_l1 = get_write_ptr(cb_idx);
#ifdef XS_ROUTE_DEV  // K2a R-A1: decode the active ids on device from moe_front's idx / scores shards (xs_route.h);
                     // extra runtime args [drain_x, drain_y, local_lo, scores_addr] after the 5 above
    xs_route::issue<ROWS * kTot>(
        idx_l1, get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), idx_addr, get_arg_val<uint32_t>(8));
    noc_async_read_barrier();
    xs_route::decode<ROWS * kTot, XS_E_LOCAL>(idx_l1, get_arg_val<uint32_t>(7));
#else
    const auto s_idx = TensorAccessor(idx_args, idx_addr, idx_page_bytes);
    noc_async_read(s_idx.get_noc_addr(0), idx_l1, idx_page_bytes);
    noc_async_read_barrier();
#endif
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1);
#ifdef XS_MAX_ACTIVE  // audit E5: the readers, writers and (through cb_meta) compute all see the same clamped count
    const uint32_t num_sel = ids[0] > XS_MAX_ACTIVE ? XS_MAX_ACTIVE : ids[0];
#else
    const uint32_t num_sel = ids[0];
#endif

    cb_reserve_back(cb_meta, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = num_sel;
    cb_push_back(cb_meta, 1);

#ifdef RG_BLOCKS
    constexpr uint32_t rg_base = 5
#ifdef XS_ROUTE_DEV
                                 + 4
#endif
        ;
    rg_mc::Group grp = rg_mc::make(rg_base);
    if (!grp.sender) {  // receiver: no DRAM read, every chunk of the sender lands in the same slot of this core's cb_w
        const uint32_t total = num_sel * cols;
        for (uint32_t q = 0; q < total; ++q) {
            cb_reserve_back(cb_w, kt);
            rg_mc::grant(grp);
            rg_mc::wait_chunk(grp);
            cb_push_back(cb_w, kt);
        }
        noc_async_atomic_barrier();
        return;
    }
#endif

#ifndef XG_BUFS
#define XG_BUFS \
    3  // NBLK > 1: 4 (the compute keeps a (gate, up) column pair, 2 blocks, resident for all NBLK row blocks)
#endif
    constexpr uint32_t num_buffers = XG_BUFS;
    constexpr uint32_t extra_in_flight = 1;
#ifdef COMPUTE_ONLY
    for (uint32_t i = 0; i < num_sel * cols; ++i) {
        cb_reserve_back(cb_w, kt);
        cb_push_back(cb_w, kt);
    }
#else
    const uint64_t w_base = get_noc_addr_from_bank_id<true>(bank_id, w_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(w_base, page_bytes, vc);

    // Triple-buffered columns, one extra column in flight (transaction ids 1..3).
    cb_reserve_back(cb_w, kt * (extra_in_flight + 1));
    uint32_t l1_write = get_write_ptr(cb_w);
    const uint32_t cb_base = l1_write;
    const uint32_t cb_end = cb_base + num_buffers * col_bytes;
    uint32_t free_blocks = num_buffers;
    uint32_t trid = 1;
    uint32_t trid_to_wait = 1;

    for (uint32_t e = 0; e < num_sel; ++e) {
#ifdef XS_E_LOCAL  // audit 2 E4: an id outside the local experts reads expert 0 (valid memory); the gate|up writer
                   // zeroes that slot's scale
        uint32_t eid = ids[1 + e];
        if (eid >= XS_E_LOCAL) {
            eid = 0;
        }
        uint32_t src = eid * expert_stride + reader_offset;
#else
        uint32_t src = static_cast<uint32_t>(ids[1 + e]) * expert_stride + reader_offset;
#endif
        for (uint32_t c = 0; c < cols; ++c) {
            noc_async_read_set_trid(trid);
            for (uint32_t p = 0; p < pages_per_col; ++p) {
                noc_async_read_one_packet_with_state_with_trid(w_base, src, l1_write, trid);
                src += page_bytes;
                l1_write += page_bytes;
            }
            if (free_blocks == num_buffers - extra_in_flight) {
                noc_async_read_barrier_with_trid(trid_to_wait);
                RG_SEND(trid_to_wait);
                cb_push_back(cb_w, kt);
                trid_to_wait = trid_to_wait == num_buffers ? 1 : trid_to_wait + 1;
                cb_reserve_back(cb_w, kt * (extra_in_flight + 1));
            } else {
                free_blocks -= 1;
            }
            trid = trid == num_buffers ? 1 : trid + 1;
            if (l1_write >= cb_end) {
                l1_write = cb_base;
            }
        }
    }
    for (uint32_t i = 0; i < extra_in_flight; ++i) {
        noc_async_read_barrier_with_trid(trid_to_wait);
        RG_SEND(trid_to_wait);
        cb_push_back(cb_w, kt);
        trid_to_wait = trid_to_wait == num_buffers ? 1 : trid_to_wait + 1;
    }
#ifdef RG_BLOCKS
    noc_async_write_barrier();  // audit: the last multicast (acks by 3 receivers) must be complete before the kernel
                                // ends (FW issues no barrier)
#endif
#endif
}
