// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// dyn_claim reader (NCRISC / NoC0): the op's transaction-id reader (aten_typecast_reader.cpp) with a dynamic tail.
//
// 1. Static base: base_blocks blocks over the op's two-segment walk (may be empty), on the op's trid ring.
// 2. Dynamic pools: chunks of `chunk` positions of one DRAM column's page order, claimed with a NoC atomic
//    fetch-and-add on a shared counter (a semaphore word on the pool's counter core). noc_semaphore_inc is non-posted
//    on Blackhole and the NoC writes the counter's OLD value to this core's firmware-default atomic return slot
//    (MEM_NOC_ATOMIC_RET_VAL_ADDR, programmed by noc_init on the AT cmd buf), so after noc_async_atomic_barrier that
//    word is the claimed chunk index: a fetch-and-add with no raw NoC register programming. One claim is kept in
//    flight ahead of the chunk being issued (claim-ahead; DYN_NO_CLAIM_AHEAD turns it off), so its round trip hides
//    behind the chunk's reads. Pools are tried in order (own column, then optionally the other column = steal).
// 3. Throttle (max_pending > 0): the next claim is issued only after this chunk's reads are issued and while fewer
//    than max_pending of this core's claimed blocks are still unwritten (the writer bumps a core-local semaphore per
//    block); no claim-ahead then. Without it a core claims as fast as its CBs
//    absorb blocks, so up to ~2 CBs of work per core is committed long before it is written. While throttled the
//    reader keeps retiring in-flight blocks (no deadlock: the writer can only progress on pushed blocks).
// 4. Forwarding: every dynamic block's {page, run_pos, count} goes to the writer over cb_ctrl_w, and every claimed
//    chunk's block count to compute over cb_ctrl_c; a zero message ends each stream.
//
// Ring: block b carries trid (b % read_depth) + 1 and lands (issued - pushed) block slots past the CB write pointer;
// at most read_depth blocks are unpushed. Raw dataflow: no kernel_lib helper claims work or forwards descriptors.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "dyn_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ctrl_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ctrl_c = get_compile_time_arg_val(3);
    constexpr uint32_t sem_id = get_compile_time_arg_val(4);
    constexpr uint32_t written_sem_id = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr uint32_t group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t skip = get_named_compile_time_arg_val("walk_skip");

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);
    const uint32_t cb_blocks = get_arg_val<uint32_t>(2);
    const uint32_t read_depth = get_arg_val<uint32_t>(3);
    const uint32_t base_blocks = get_arg_val<uint32_t>(4);
    dyn::Walk<group, skip> base(5);
    const uint32_t max_pending = get_arg_val<uint32_t>(11);
    constexpr uint32_t pool_arg0 = 12;
    const uint32_t num_pools = get_arg_val<uint32_t>(pool_arg0);
    constexpr uint32_t POOL_WORDS = 6;  // counter_x, counter_y, g, start, end, chunk

    const auto x_accessor = TensorAccessor(x_args, x_addr, in_page_bytes);
    const Noc noc;

    const uint32_t block_bytes = block_tiles * in_page_bytes;
    const uint32_t cb_bytes = cb_blocks * block_bytes;
    const uint32_t cb_end = get_write_ptr(cb_in) + cb_bytes;
    auto slot = [=](uint32_t from, uint32_t j) {
        const uint32_t a = from + j * block_bytes;
        return a >= cb_end ? a - cb_bytes : a;
    };

    uint32_t issued = 0, pushed = 0;  // blocks
    uint32_t issue_trid = 1, retire_trid = 1;
    auto retire_oldest = [&]() {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, retire_trid);
        cb_push_back(cb_in, block_tiles);
        ++pushed;
        retire_trid = retire_trid == read_depth ? 1 : retire_trid + 1;
    };
    auto issue = [&](auto& walk, uint32_t count) {
        if (issued - pushed >= read_depth) {
            retire_oldest();
        }
        const uint32_t in_flight = issued - pushed;
        cb_reserve_back(cb_in, (in_flight + 1) * block_tiles);
        dataflow_kernel_lib::set_read_trid(noc, issue_trid);
        uint32_t l1_addr = slot(get_write_ptr(cb_in), in_flight);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read_page(walk.next(), x_accessor, l1_addr);
            l1_addr += in_page_bytes;
        }
        ++issued;
        issue_trid = issue_trid == read_depth ? 1 : issue_trid + 1;
    };

    // ---- 1. static base ----
    uint32_t remaining = base.total();
    for (uint32_t b = 0; b < base_blocks; ++b) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
        issue(base, extent);
        remaining -= extent;
    }

    // ---- 2. dynamic pools ----
    const uint32_t sem_addr = get_semaphore(sem_id);
    volatile tt_l1_ptr uint32_t* written =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(written_sem_id));
    volatile tt_l1_ptr uint32_t* ret_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    auto pool_word = [&](uint32_t p, uint32_t w) { return get_arg_val<uint32_t>(pool_arg0 + 1 + p * POOL_WORDS + w); };
    uint32_t committed = base_blocks;  // blocks claimed so far (static + dynamic)
    auto throttle = [&]() {
        // every committed block is issued here, so the writer progresses as soon as they are pushed
        for (;;) {
            invalidate_l1_cache();
            if (committed - *written < max_pending) {
                return;
            }
            if (pushed < issued) {
                retire_oldest();  // keep the pipeline moving while throttled
            }
        }
    };
#ifdef DYN_NO_CLAIM_AHEAD
    const bool claim_ahead = false;
#else
    const bool claim_ahead = max_pending == 0;  // a throttled claim waits for this chunk's issue
#endif
    auto claim_issue = [&](uint32_t p) {
        noc_semaphore_inc(get_noc_addr(pool_word(p, 0), pool_word(p, 1), sem_addr), 1);
    };
    auto claim_get = [&]() -> uint32_t {
        noc_async_atomic_barrier();
        invalidate_l1_cache();
        return *ret_word;
    };

    uint32_t p = 0;
    if (num_pools > 0) {
        if (max_pending) {
            throttle();
        }
        claim_issue(0);
    }
    while (p < num_pools) {
        const uint32_t idx = claim_get();
        const uint32_t g = pool_word(p, 2);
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
        if (claim_ahead) {
            claim_issue(p);  // next chunk's claim rides behind this chunk's reads
        }
        cb_reserve_back(cb_ctrl_c, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_c)) = nblocks;
        cb_push_back(cb_ctrl_c, 1);
        auto run = dyn::run_at<group, skip>(g, q0);
        uint32_t left = n;
        for (uint32_t b = 0; b < nblocks; ++b) {
            const uint32_t extent = left < block_tiles ? left : block_tiles;
            cb_reserve_back(cb_ctrl_w, 1);
            volatile tt_l1_ptr uint32_t* msg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_w));
            msg[0] = run.page;
            msg[1] = run.run_pos;
            msg[2] = extent;
            cb_push_back(cb_ctrl_w, 1);
            issue(run, extent);
            left -= extent;
        }
        if (!claim_ahead) {
            if (max_pending) {
                throttle();
            }
            claim_issue(p);  // its round trip overlaps this chunk's in-flight reads
        }
    }

    // ---- drain, oldest first ----
    while (pushed < issued) {
        retire_oldest();
    }
    // ---- end both control streams ----
    cb_reserve_back(cb_ctrl_c, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_c)) = 0;
    cb_push_back(cb_ctrl_c, 1);
    cb_reserve_back(cb_ctrl_w, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_w))[2] = 0;
    cb_push_back(cb_ctrl_w, 1);
    dataflow_kernel_lib::set_read_trid(noc, 0);
}
