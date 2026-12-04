// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// dyn_claim_v2 reader (NCRISC / NoC0): the op's latency_chain reader (kernels/aten_typecast_reader.cpp at e61f0e968ae)
// with a dynamic tail, ONE code path: a core with no pool (num_pools == 0) runs exactly the op's reader (the static
// base IS the op's range; only the drain is written over issued / pushed counters, same trids, same order).
//
// 1. Static base (num_blocks >= 1 blocks over the op's two-segment PageWalk): unchanged from the op — the first page
//    goes out (trid 1, CB region start) before the rest of the setup, one-packet reads, trid ring.
// 2. Dynamic pools (num_pools > 0): blocks of one pool's positions claimed with a NoC atomic fetch-and-add on a
//    counter word (semaphore pool_sem_id on the pool's counter core). noc_semaphore_inc is non-posted and the NoC
//    writes the counter's OLD value to this core's firmware-default atomic return slot MEM_NOC_ATOMIC_RET_VAL_ADDR
//    (noc_init programs it on the AT cmd buf; verified on Blackhole), so once the non-posted atomic is acked that
//    word is the claimed chunk index. While a claim is in flight the reader polls (no blocking barrier) and pushes
//    every block whose trid has landed, so no landed block waits behind a claim's round trip. Pools are tried in order
//    (own DRAM column first, then the other = steal); a claim past a pool's end moves to the next pool. This RISC is
//    the only one on the core that issues NoC atomics, so nothing else writes the return slot.
// 3. Throttle (max_pending > 0): a claim is issued only while fewer than max_pending of this core's committed blocks
//    (static + claimed) are unwritten (the writer publishes its written-block count in the core-local semaphore
//    written_sem_id). While throttled the reader keeps retiring its in-flight blocks (the writer can only progress on
//    pushed blocks, so this cannot deadlock).
// 4. Forwarding: each dynamic block's {page, run_pos, count} goes to the writer over cb_ctrl_w before its reads are
//    issued, each claimed chunk's block count to compute over cb_ctrl_c; a zero message ends each stream, sent as soon
//    as the pools are exhausted (before the drain).
//
// Ring: block b carries trid (b % read_depth) + 1 and lands (issued - pushed) block slots past the CB write pointer;
// at most read_depth blocks are unpushed. Raw dataflow: no kernel_lib helper claims work or forwards descriptors.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "../../../kernels/aten_typecast_page_io.hpp"
#include "../../../kernels/aten_typecast_page_walk.hpp"
#include "dcv2_claim.hpp"

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ctrl_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ctrl_c = get_compile_time_arg_val(3);
    constexpr uint32_t pool_sem_id = get_compile_time_arg_val(4);
    constexpr uint32_t written_sem_id = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr uint32_t walk_group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t walk_skip = get_named_compile_time_arg_val("walk_skip");
    constexpr uint32_t ctrl_depth = get_named_compile_time_arg_val("ctrl_depth");  // pages per control CB
    using Walk = aten_typecast::PageWalk<walk_group, walk_skip>;
    using Run = dcv2::Run<walk_group, walk_skip>;
    // runtime args: x_addr, num_blocks (static base), block_tiles, cb_blocks, read_depth, walk (6),
    //               max_pending, num_pools, pool words (POOL_WORDS per pool, padded to a fixed count by the host)
    constexpr uint32_t walk_first_arg = 5;
    constexpr uint32_t dyn_first_arg = walk_first_arg + Walk::NUM_ARGS;
    constexpr uint32_t pool_first_arg = dyn_first_arg + 2;
    const Noc noc;  // this RISC's default NoC: the one the page reads issue on

    uint32_t num_blocks;
    uint32_t read_depth;
    uint32_t block_tiles;
    uint32_t issued;  // blocks issued (static + dynamic)
    uint32_t pushed;  // blocks retired and pushed
    MaybeDeviceZoneScope("reader_total");
    {
        // Issue every block (and, past read_depth blocks, retire the oldest per trid: that wait is inside this zone).
        MaybeDeviceZoneScope("reader_issue");
        const auto x_accessor = TensorAccessor(x_args, get_arg_val<uint32_t>(0), in_page_bytes);
        auto read_page = [&](uint32_t page, uint32_t l1_addr) {
#ifdef ATEN_TYPECAST_ABLATE_READS
            (void)page;
            (void)l1_addr;
#else
            aten_typecast::read_page<in_page_bytes>(x_accessor, page, l1_addr);
#endif
        };
        // The core's first page (the walk starts at seg0_page; every core's static base owns >= 1 page) goes out
        // before anything else: block 0, trid 1, at the CB region start.
        const uint32_t cb_start = get_write_ptr(cb_input_tiles);  // before any push: the CB region's start
        dataflow_kernel_lib::set_read_trid(noc, 1);               // tags every read below until changed
        read_page(get_arg_val<uint32_t>(walk_first_arg), cb_start);

        num_blocks = get_arg_val<uint32_t>(1);
        block_tiles = get_arg_val<uint32_t>(2);
        const uint32_t cb_blocks = get_arg_val<uint32_t>(3);
        read_depth = get_arg_val<uint32_t>(4);
        Walk walk(walk_first_arg);
        ASSERT(read_depth >= 1 && read_depth <= NOC_MAX_TRANSACTION_ID && read_depth <= cb_blocks);
        ASSERT(block_tiles <= NOC_MAX_TRANSACTION_ID_COUNT);
        const uint32_t block_bytes = block_tiles * in_page_bytes;
        const uint32_t cb_bytes = cb_blocks * block_bytes;
        const uint32_t cb_end = cb_start + cb_bytes;
        // Block slot `j` past `from`, wrapped once at the end of the CB region (j < cb_blocks, so one wrap suffices).
        auto slot = [=](uint32_t from, uint32_t j) {
            const uint32_t a = from + j * block_bytes;
            return a >= cb_end ? a - cb_bytes : a;
        };

        uint32_t remaining = walk.total();
        (void)walk.next();  // the first page, issued above
        {
            // The rest of block 0 (same trid, contiguous after the first page).
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = cb_start + in_page_bytes;
            for (uint32_t i = 1; i < extent; ++i) {
                read_page(walk.next(), l1_addr);
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
        uint32_t trid = 1;  // the last issued block's id
        for (uint32_t block = 1; block < num_blocks; ++block) {
            trid = trid == read_depth ? 1 : trid + 1;  // (block % read_depth) + 1
            if (block >= read_depth) {
                // Retire block (block - read_depth): it carries this same id.
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_input_tiles, block_tiles);
            }
            const uint32_t in_flight = block < read_depth ? block : read_depth - 1;
            cb_reserve_back(cb_input_tiles, (in_flight + 1) * block_tiles);
            dataflow_kernel_lib::set_read_trid(noc, trid);
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = slot(get_write_ptr(cb_input_tiles), in_flight);
            for (uint32_t i = 0; i < extent; ++i) {
                read_page(walk.next(), l1_addr);
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
        issued = num_blocks;
        pushed = num_blocks > read_depth ? num_blocks - read_depth : 0;

        // ---- dynamic pools (none: the op's static reader) ----
        const uint32_t num_pools = get_arg_val<uint32_t>(dyn_first_arg + 1);
        if (num_pools != 0) {
            const uint32_t max_pending = get_arg_val<uint32_t>(dyn_first_arg);
            // Every control slot's key word starts CTRL_INVALID (dcv2_claim.hpp: self-validating slots). Nothing has
            // been pushed to either control CB yet, so the write pointers are the CB region starts.
            {
                const uint32_t w0 = get_write_ptr(cb_ctrl_w);
                const uint32_t c0 = get_write_ptr(cb_ctrl_c);
                for (uint32_t i = 0; i < ctrl_depth; ++i) {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w0 + i * dcv2::CTRL_PAGE_BYTES)[2] =
                        dcv2::CTRL_INVALID;
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c0 + i * dcv2::CTRL_PAGE_BYTES)[0] =
                        dcv2::CTRL_INVALID;
                }
            }
            uint32_t retire_trid = (pushed % read_depth) + 1;  // the oldest unpushed block's id
            auto retire_oldest = [&]() {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, retire_trid);
                cb_push_back(cb_input_tiles, block_tiles);
                ++pushed;
                retire_trid = retire_trid == read_depth ? 1 : retire_trid + 1;
            };
            auto issue_block = [&](Run& run, uint32_t extent) {
                if (issued - pushed == read_depth) {
                    retire_oldest();  // it carries the id this block takes
                }
                const uint32_t in_flight = issued - pushed;
                cb_reserve_back(cb_input_tiles, (in_flight + 1) * block_tiles);
                trid = trid == read_depth ? 1 : trid + 1;
                dataflow_kernel_lib::set_read_trid(noc, trid);
                uint32_t l1_addr = slot(get_write_ptr(cb_input_tiles), in_flight);
                for (uint32_t i = 0; i < extent; ++i) {
                    read_page(run.next(), l1_addr);
                    l1_addr += in_page_bytes;
                }
                ++issued;
            };

            const uint32_t sem_addr = get_semaphore(pool_sem_id);
            volatile tt_l1_ptr uint32_t* written =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(written_sem_id));
            volatile tt_l1_ptr uint32_t* ret_word =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);
            auto pool_word = [&](uint32_t p, uint32_t w) {
                return get_arg_val<uint32_t>(pool_first_arg + p * dcv2::POOL_WORDS + w);
            };
            uint32_t committed = num_blocks;  // blocks owned so far (static + claimed)
            auto throttle = [&]() {
                if (max_pending == 0) {
                    return;
                }
                for (;;) {
                    dcv2::l1_fence();
                    if (committed - *written < max_pending) {
                        return;
                    }
                    if (pushed < issued) {
                        retire_oldest();  // keep the pipeline moving while throttled
                    }
                }
            };
            // The return slot is reset to CLAIM_PENDING (a value the counter never reaches) before every claim, and
            // the claim is complete only once the atomic is acked AND the slot holds a new value: the ack counter can
            // advance before the NoC's return-value write lands in L1. Reading the slot on the ack alone returned the
            // PREVIOUS claim's index about once in 180 launches at 2 tiles per core (a chunk claimed twice, another
            // never written: test_dcv2_stress, results/stress_stress1.json).
            constexpr uint32_t CLAIM_PENDING = 0xFFFFFFFFu;
            auto claim_issue = [&](uint32_t p) {
#ifndef DCV2_NO_RET_SENTINEL  // diagnostic only (test_dcv2_stress attribution run)
                *ret_word = CLAIM_PENDING;
#endif
                noc_semaphore_inc(get_noc_addr(pool_word(p, 0), pool_word(p, 1), sem_addr), 1);
            };
            // Wait for the claim's return value. While it is in flight, publish every block whose reads have landed
            // (non-blocking per-trid check, oldest first): a landed block must never wait behind the claim's round
            // trip (v2.0 blocked in noc_async_atomic_barrier here, which held the static base back ~1.2 us at 2 tiles
            // per core).
            auto claim_get = [&]() -> uint32_t {
                const uint32_t noc_id = noc.get_noc_id();
                for (;;) {
                    if (ncrisc_noc_nonposted_atomics_flushed(noc_id)) {
                        dcv2::l1_fence();
                        const uint32_t v = *ret_word;
                        if (v != CLAIM_PENDING) {
                            return v;
                        }
                    }
                    if (pushed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_id, retire_trid)) {
                        cb_push_back(cb_input_tiles, block_tiles);
                        ++pushed;
                        retire_trid = retire_trid == read_depth ? 1 : retire_trid + 1;
                    }
                }
            };

            uint32_t p = 0;
            throttle();
            claim_issue(0);
            while (p < num_pools) {
                const uint32_t idx = claim_get();
                const uint32_t start = pool_word(p, 3);
                const uint32_t end = pool_word(p, 4);
                const uint32_t chunk = pool_word(p, 5);
                const uint32_t q0 = start + idx * chunk;
                if (q0 >= end) {  // pool exhausted: move on (no claim left in flight)
                    if (++p < num_pools) {
                        claim_issue(p);
                    }
                    continue;
                }
                const uint32_t n = (end - q0) < chunk ? (end - q0) : chunk;
                const uint32_t nblocks = (n + block_tiles - 1) / block_tiles;
                committed += nblocks;
                cb_reserve_back(cb_ctrl_c, 1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_c)) = nblocks;
                cb_push_back(cb_ctrl_c, 1);
                Run run = dcv2::run_at<walk_group, walk_skip>(pool_word(p, 2), q0);
                uint32_t left = n;
                for (uint32_t b = 0; b < nblocks; ++b) {
                    const uint32_t extent = left < block_tiles ? left : block_tiles;
                    cb_reserve_back(cb_ctrl_w, 1);
                    volatile tt_l1_ptr uint32_t* msg =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_w));
                    msg[0] = run.page;
                    msg[1] = run.run_pos;
                    msg[2] = extent;  // the key word, last (self-validating slot)
                    cb_push_back(cb_ctrl_w, 1);
                    issue_block(run, extent);
                    left -= extent;
                }
                throttle();
                claim_issue(p);  // its round trip overlaps this chunk's in-flight reads
            }
            // ---- end both control streams (the writer / compute see them after every dynamic block) ----
            cb_reserve_back(cb_ctrl_c, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_c)) = 0;
            cb_push_back(cb_ctrl_c, 1);
            cb_reserve_back(cb_ctrl_w, 1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_w))[2] = 0;
            cb_push_back(cb_ctrl_w, 1);
        }
    }
    // Drain the blocks still in flight, oldest first.
    {
        // Wait for the youngest blocks to land (the read latency left after the issue loop) and publish them.
        MaybeDeviceZoneScope("reader_drain");
        uint32_t retire_trid = (pushed % read_depth) + 1;
        for (; pushed < issued; ++pushed) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, retire_trid);
            cb_push_back(cb_input_tiles, block_tiles);
            retire_trid = retire_trid == read_depth ? 1 : retire_trid + 1;
        }
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads, as the firmware expects
}
