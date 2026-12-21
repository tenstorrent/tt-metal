// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer (BRISC, NoC1): the A feed, store_block and the arrival credits.
//
// A feed (load_act_block): cb_act holds this core's whole A row-block (block_m x Kt bf16 tiles, resident). In slot 0
// each K-block is read from DRAM by the grid row's column-0 core and multicast across the row (ttnn.Mcast "a", NoC1,
// so it never shares a NoC with the W multicast); every later slot reuses the data in place: the CB holds exactly
// block_m x Kt tiles, so once the compute has popped a slot's blocks the same bytes are pushed again as credits.
// The sender multicasts each K-block as soon as it landed, then issues the next block's reads (Perf 2, feed_issue: in
// slot 0 A and W share the DRAM, and A one block ahead leaves W its share; the issue loop no longer sits between a
// block's arrival and its multicast). The multicast returns once issued (SourceL1Guard::CallerManaged): cb_act holds
// every K-block, so no source is ever rewritten. Addresses: pages NUM_DRAM_BANKS apart sit one aligned page apart in
// the same bank (TensorAccessor contiguity contract), so each row's first NB tile addresses give every later one.
// The next slot's credits are pushed as soon as this slot's item is out of the compute (all its A blocks popped).
// The first K-block goes as s0_split units (Perf 2, slot0_shape: unit-major inside the block, [unit][row][kb / s0_split],
// so a unit is contiguous and the compute starts on it); every later block whole ([row][kb]).
//
// Per slot, per tile-row (Perf 2, row_handoff: the compute pushes cb_item one tile-row at a time):
//   1. the arrivals the row's combine needs (RELAY: the relay row, OWN: the fwd + bwd rows) have landed in this core's
//      recv L1 tensor (written by a neighbour chip's port over the fabric), then push the row's cb_recv credits (the
//      data is already in place: zero-copy CB on the tensor). Arrivals are counted per incoming port STREAM: one
//      counter per (neighbour, link), on this chip's port core facing that neighbour (A: from p-1, B: from p+1), that
//      the sender increments by the number of its stream's entries (tile-rows) completed so far; it is monotonic over
//      calls, so this call's entry k has landed once it reaches calls * entries_per_call + k (`calls`: this core's
//      own persistent call count). Polled with a 4-byte NoC read (raw: no helper waits on a semaphore that lives on
//      another core; Perf 2 measured stream counters 113.19 us vs per-core row counters 122.66 us, full op fastest).
//   2. the row has landed in cb_item: START / RELAY -> write its L1 address into its port's flag word (one port entry
//      per tile-row); OWN -> write the row to the output tensor (this core's block of the chip's own stripe), without
//      popping (rows are addressed from cb_item's base: every slot pushes block_m rows into a ring of 2 x block_m).
//   Rows handed to a port are popped, in order, once the port's `freed` count covers them (polled in every wait).
// At the end this core's call count is incremented (the stream counters' per-call base).
// Every custom wait is bounded (MRS_WAIT_LIMIT polls; after one timed-out wait every later one gives up at once): a
// protocol fault leaves wrong data, not a hang.
//
// MRS_DEBUG_PARTIAL: every slot's item goes to the output tensor (the full partial A @ W, Mt x Nt), no ports.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
// Stage zones (permanent): compiled in when the host sets MRS_ZONES=1 (per-stage breakdown runs). Off by default:
// at this granularity (per K-block, per item) they overflow the device profiler's per-RISC buffer under the
// perf_measure protocol (600 calls per read), which then drops programs.
#if defined(MRS_ZONES)
#if __has_include("ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp")
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#endif
#ifndef MaybeDeviceZoneScope
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#else
#define MaybeDeviceZoneScope(name)
#endif

// ~1 s of polling: far above any legitimate wait. Sticky: after one timed-out wait (a protocol fault) every later
// wait of this kernel gives up after a few polls, so a fault costs one timeout, not one per wait.
static uint32_t MRS_WAIT_LIMIT = 1u << 26;

FORCE_INLINE void wait_at_least(uint32_t addr, uint32_t value) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    uint32_t polls = 0;
    do {
        invalidate_l1_cache();
    } while (*p < value && ++polls < MRS_WAIT_LIMIT);
    if (*p < value) {
        MRS_WAIT_LIMIT = 64;
    }
}

void kernel_main() {
    constexpr uint32_t cb_item = get_compile_time_arg_val(0);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(1);
    constexpr uint32_t block_m = get_compile_time_arg_val(2);
    constexpr uint32_t block_n = get_compile_time_arg_val(3);
    constexpr uint32_t num_slots = get_compile_time_arg_val(4);
    constexpr uint32_t out_page = get_compile_time_arg_val(5);
    constexpr uint32_t out_width_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t cb_act = get_compile_time_arg_val(7);
    constexpr uint32_t tensor_k_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t kb = get_compile_time_arg_val(9);
    constexpr uint32_t act_page = get_compile_time_arg_val(10);
    constexpr uint32_t s0_split = get_compile_time_arg_val(11);  // units of the first K-block
    constexpr auto out_args = TensorAccessorArgs<12>();
    constexpr auto act_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto mc_act = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("a_ct_offset"),
        get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t item_tiles = block_m * block_n;
    constexpr uint32_t num_kblocks = tensor_k_tiles / kb;
    constexpr uint32_t act_block_tiles = block_m * kb;
    constexpr uint32_t act_tiles = block_m * tensor_k_tiles;
    constexpr uint32_t ROLE_START = 0, ROLE_RELAY = 1, ROLE_OWN = 2;

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t m0 = get_arg_val<uint32_t>(a++);
    const uint32_t own_n0 = get_arg_val<uint32_t>(a++);  // first output tile-column of this core's own-stripe block
    const uint32_t freed = get_arg_val<uint32_t>(a++);
    const uint32_t act_addr = get_arg_val<uint32_t>(a++);
    // arrival streams: A = from p-1 (counter on this chip's port facing p-1, this core's link), B = from p+1
    const uint32_t stream_addr = get_arg_val<uint32_t>(a + 4);
    const uint64_t stream_a = get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), stream_addr);
    const uint64_t stream_b = get_noc_addr(get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), stream_addr);
    a += 5;
    const uint32_t calls_addr = get_arg_val<uint32_t>(a++);    // this core's persistent call count
    const uint32_t scratch_addr = get_arg_val<uint32_t>(a++);  // 4-byte landing word of the stream polls
    const uint32_t entries_a = get_arg_val<uint32_t>(a++);     // entries per call of stream A / B
    const uint32_t entries_b = get_arg_val<uint32_t>(a++);
    const uint32_t slot_args = a;  // per slot: role, wait_a[bm], wait_b[bm], port_x, port_y, flag[bm], debug_n0
    constexpr uint32_t SLOT_ARGS = 4 + 3 * block_m;

    const auto out = TensorAccessor(out_args, out_addr);

    // load_act_block for slot 0: DRAM read on column 0 + row multicast, per K-block in step with the compute. The
    // sender multicasts block k as soon as it landed and then reads block k+1 (the multicast drains under the reads).
    {
        MaybeDeviceZoneScope("wr-act");
        Noc noc;
        CircularBuffer act_buf(cb_act);
        const auto act = TensorAccessor(act_args, act_addr);
#if defined(MRS_ABL_NODM)
        const bool act_sender = false;  // perf-only ablation: no A reads or multicast
#else
        const bool act_sender = mc_act.can_send();
#endif
        const uint32_t act_base = act_buf.get_write_ptr();  // fresh CB: block k at act_base + k * block bytes
        constexpr uint32_t NB = NUM_DRAM_BANKS;
        constexpr uint32_t nb_row = NB < tensor_k_tiles ? NB : tensor_k_tiles;
        uint64_t row_addr[block_m][nb_row] = {};  // each row's first nb_row tile addresses
        auto a_pipe = mc_act.optional_sender(noc);
        if (act_sender) {
            act_buf.reserve_back(act_tiles);  // the whole (empty) row-block
            for (uint32_t i = 0; i < block_m; ++i) {
                for (uint32_t r = 0; r < nb_row; ++r) {
                    row_addr[i][r] = act.get_noc_addr((m0 + i) * tensor_k_tiles + r);
                }
            }
        }
        // unit u: block 0's units first (u < s0_split), then block u - s0_split + 1; a unit's tiles are contiguous
        constexpr uint32_t num_units = num_kblocks - 1 + s0_split;
        constexpr uint32_t unit0_tiles = act_block_tiles / s0_split;
        for (uint32_t u = 0; u < num_units; ++u) {
            const bool first = u < s0_split;
            const uint32_t tiles = first ? unit0_tiles : act_block_tiles;
            const uint32_t dst = act_base + (first ? u * unit0_tiles : (u - s0_split + 1) * act_block_tiles) * act_page;
            if (act_sender) {
                const uint32_t k0 = first ? u * (kb / s0_split) : (u - s0_split + 1) * kb;
                const uint32_t nk = first ? kb / s0_split : kb;
                uint32_t d = dst;
                for (uint32_t i = 0; i < block_m; ++i) {
                    for (uint32_t k = k0; k < k0 + nk; ++k) {
                        noc_async_read<NOC_MAX_BURST_SIZE>(row_addr[i][k % nb_row] + (k / nb_row) * act_page, d,
                                                           act_page);
                        d += act_page;
                    }
                }
                noc_async_read_barrier();  // unit u landed
                MaybeDeviceZoneScope("a-mcast");
                if (a_pipe) {
                    a_pipe->template send<dataflow_kernel_lib::SourceL1Guard::CallerManaged>(dst, dst,
                                                                                             tiles * act_page);
                }
            } else {
                act_buf.reserve_back(tiles);
#if !defined(MRS_ABL_NODM)
                auto pipe = mc_act.optional_receiver(noc);
                if (pipe) {
                    pipe->receive();
                }
#endif
            }
            act_buf.push_back(tiles);
        }
        if (act_sender) {
            noc_async_write_barrier();  // the last multicast has landed
        }
    }

    constexpr uint32_t ring_rows = 2 * block_m;  // cb_item = 2 items of block_m tile-rows
    constexpr uint32_t row_bytes = block_n * out_page;
    const uint32_t item_base = get_read_ptr(cb_item);  // CB pointers start at the CB base every launch
    volatile tt_l1_ptr uint32_t* freed_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(freed);
    volatile tt_l1_ptr uint32_t* calls_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(calls_addr);
    volatile tt_l1_ptr uint32_t* scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr);
    invalidate_l1_cache();
    const uint32_t calls = *calls_ptr;
    uint32_t handed = 0;  // rows handed to a port
    uint32_t seen = 0;    // rows of cb_item consumed (waited for)
    uint32_t popped = 0;  // rows popped (handed rows whose port entry was freed)
    // pop every handed row its port has pulled (non-blocking)
    auto try_pop = [&]() {
        invalidate_l1_cache();
        const uint32_t f = *freed_ptr;
        if (f > popped) {
            cb_pop_front(cb_item, (f - popped) * block_n);
            popped = f;
        }
    };
    // stream position wait; MRS_ABL_NOFABRIC (perf-only ablation, wrong results by design): no arrivals are sent, so
    // none are awaited
    auto wait_stream = [&](uint64_t src, uint32_t target) {
#if !defined(MRS_ABL_NOFABRIC)
        uint32_t polls = 0;
        const uint32_t limit = MRS_WAIT_LIMIT >> 8;  // a poll is a NoC round trip
        while (true) {
            noc_async_read(src, scratch_addr, 4);
            noc_async_read_barrier();
            invalidate_l1_cache();
            if ((int32_t)(*scratch - target) >= 0) {
                break;
            }
            if (++polls >= limit) {
                MRS_WAIT_LIMIT = 64;
                break;
            }
            try_pop();
            for (uint32_t d = 0; d < 32; ++d) {
                asm volatile("nop");
            }
        }
#else
        (void)src;
        (void)target;
#endif
    };

    for (uint32_t slot = 0; slot < num_slots; ++slot) {
        const uint32_t base = slot_args + slot * SLOT_ARGS;
        const uint32_t role = get_arg_val<uint32_t>(base + 0);
        const uint32_t port_x = get_arg_val<uint32_t>(base + 1 + 2 * block_m);
        const uint32_t port_y = get_arg_val<uint32_t>(base + 2 + 2 * block_m);
        const uint32_t flag0 = base + 3 + 2 * block_m;

        for (uint32_t i = 0; i < block_m; ++i) {
            // 1. arrival credits for this row's combine
            if (role != ROLE_START) {
                MaybeDeviceZoneScope("wr-arrive");
                const uint32_t wait_a = get_arg_val<uint32_t>(base + 1 + i);  // stream position (0: none)
                const uint32_t wait_b = get_arg_val<uint32_t>(base + 1 + block_m + i);
                if (wait_a) {
                    wait_stream(stream_a, calls * entries_a + wait_a);
                }
                if (wait_b) {
                    wait_stream(stream_b, calls * entries_b + wait_b);
                }
                const uint32_t n = role == ROLE_RELAY ? block_n : 2 * block_n;
                cb_reserve_back(cb_recv, n);
                cb_push_back(cb_recv, n);
            }
            // 2. the row has landed
            {
                MaybeDeviceZoneScope("wr-row");
                uint32_t polls = 0;
                while (!cb_pages_available_at_front(cb_item, (seen - popped + 1) * block_n)) {
                    if (++polls >= MRS_WAIT_LIMIT) {
                        MRS_WAIT_LIMIT = 64;
                        break;
                    }
                    try_pop();
                }
            }
            const uint32_t row_addr = item_base + (seen % ring_rows) * row_bytes;
            ++seen;
#ifdef MRS_DEBUG_PARTIAL
            {
                const uint32_t dbg_n0 = get_arg_val<uint32_t>(base + 3 + 3 * block_m);
                for (uint32_t j = 0; j < block_n; ++j) {
                    noc_async_write(row_addr + j * out_page, out.get_noc_addr((m0 + i) * out_width_tiles + dbg_n0 + j),
                                    out_page);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_item, block_n);  // nothing is held in this mode: the row is at the front
                ++popped;
                (void)port_x;
                (void)port_y;
                (void)flag0;
                (void)role;
            }
#else
            if (role == ROLE_OWN) {
                MaybeDeviceZoneScope("wr-out");
                for (uint32_t j = 0; j < block_n; ++j) {
                    noc_async_write(row_addr + j * out_page, out.get_noc_addr((m0 + i) * out_width_tiles + own_n0 + j),
                                    out_page);
                }
                noc_async_write_barrier();
            } else {
                noc_inline_dw_write(get_noc_addr(port_x, port_y, get_arg_val<uint32_t>(flag0 + i)), row_addr);
                ++handed;
            }
#endif
            // the compute is done with this slot's A blocks once its last row is out: re-push the resident A
            if (i + 1 == block_m && slot + 1 < num_slots) {
                cb_reserve_back(cb_act, act_tiles);
                cb_push_back(cb_act, act_tiles);
            }
        }
    }
    // free the handed rows once pulled, re-arm `freed`, count this call (the stream counters' per-call base)
#ifndef MRS_DEBUG_PARTIAL
    wait_at_least(freed, handed);
    noc_semaphore_inc(get_noc_addr(freed), 0u - handed);
    noc_async_atomic_barrier();
#if !defined(MRS_ABL_NOFABRIC)
    *calls_ptr = calls + 1;
#endif
#else
    (void)own_n0;
    (void)freed;
    (void)calls_ptr;
    (void)stream_a;
    (void)stream_b;
    (void)entries_a;
    (void)entries_b;
    (void)scratch;
#endif
    cb_pop_front(cb_item, (seen - popped) * block_n);
}
