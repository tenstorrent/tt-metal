// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fetch of an iHC site's data for a LATER program (fused/layer_mlp/site_fetch.py): data movement only, on a
// processor that the program it rides in leaves idle. A site core's data are, back to back (fused/ihc_site
// IhcSite.chain_bytes: what a resident site program reads as L1 data): the site's constants page, this core's `py`
// pages of the norm's weight, this core's `w_pages` fn^T pages, 4,096 B each, from the paged DRAM table of all sites
// (IhcSite.site_table: the pages ihc_site.cpp's reader and its tail read).
//
// A job puts one site core's data at an L1 address:
//   own     this core IS the site core: every page is read straight to its place;
//   relay   the site core is another core of the chip (both its data-movement processors run other kernels): the
//           pages are read into this core's scratch (two halves of `chunk` pages), `chunk` pages at a time, and
//           written on over the NoC. Scratch and destinations are 64-byte aligned (a NoC write takes its data at
//           the destination's offset within a 16-byte word).
// Nothing waits for this kernel but the end of its program; it waits for nothing but its own NoC barriers.
//
// Compile-time args: the TensorAccessor arguments of the fn^T tensor, of the constants tensor, of the norm-weight
// tensor (in this order).
// Runtime args: hold (wall-clock cycles the kernel waits before its first read; 0: none), the three tensors' addresses
// (fn^T, constants, norm weight), py, w_pages, the scratch's buffer index (two chunks; 0xFFFFFFFF: none: no relay
// job), chunk (pages), the base buffer's index (every job's destination is an offset from that buffer's start, which
// is the same L1 address on every core the buffer is on; 0xFFFFFFFF: the destinations are L1 addresses), jobs, then
// per job: target (NoC x | y << 16 of the site core, or 0xFFFFFFFF: this core), destination, the constants page, the
// first norm-weight page, the first fn^T page.
// HY4_SITE_FETCH_STAMPS=<address of 4 persistent L1 words of this core>: wall clock, low word: 0 start, 1 the hold
// over, 2 the own jobs' pages in, 3 the last relay written.
// HY4_SITE_FETCH_AFTER=<semaphore id> (site_fetch.py append_relay(after=)): the relay jobs from job `first` on go to
// the place of the program's OWN resident site (the data of the next program's site of that kind, for the tail of the
// program between them: fused/ihc_site HY4_IHC_TERMS == 3), which that site reads until it has handed its x over.
// Every site core counts itself in this core's semaphore when it has (fused/ihc_site HY4_IHC_DEAD: its writer,
// behind its shard of x); before the first of those jobs this kernel waits for as many counts as it has such jobs
// (bounded; the semaphore is the launch's). On a run-out: a code in the status word on the root site core, and the
// jobs are NOT done (the place keeps what it had). Their destination is an offset of the cores' program-buffer
// space, which starts at the same L1 address on every core: this core's scratch lies at offset `x` of it. Six
// more runtime args behind the jobs: first, x, the poll limit, the root site core (NoC x | y << 16), the status
// word's address, and the job before which the wait is made (first: only those jobs wait; 0: every relay job
// waits for the site's hand-over, so that none of this kernel's writes into the site cores crosses their shards
// of x on the way out). Stamp 2 is then the end of that wait.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#ifdef HY4_SITE_FETCH_PAD
// site_fetch.py kernel(pad=): bytes that do nothing (the size of the entry, in the launch ring, of the program this
// fetch rides in: fused/ihc_site kernels/ihc_site.cpp HY4_IHC_PAD)
__attribute__((used, section(".text"))) const uint8_t hy4_site_fetch_pad[HY4_SITE_FETCH_PAD] = {1};
#endif

namespace {
constexpr uint32_t PAGE = 4096;
constexpr uint32_t SELF = 0xFFFFFFFFu;
constexpr uint32_t NONE = 0xFFFFFFFFu;

FORCE_INLINE void stamp([[maybe_unused]] uint32_t n) {
#ifdef HY4_SITE_FETCH_STAMPS
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_SITE_FETCH_STAMPS)[n] = get_timestamp_32b();
#endif
}
}  // namespace

void kernel_main() {
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    stamp(0);
    const uint32_t hold = get_arg_val<uint32_t>(0);
    if (hold != 0) {
        const uint32_t t0 = get_timestamp_32b();
        while (get_timestamp_32b() - t0 < hold) {
        }
    }
    stamp(1);
    const auto weights = TensorAccessor(w_args, get_arg_val<uint32_t>(1), PAGE);
    const auto consts = TensorAccessor(c_args, get_arg_val<uint32_t>(2), PAGE);
    const auto gammas = TensorAccessor(g_args, get_arg_val<uint32_t>(3), PAGE);
    const uint32_t py = get_arg_val<uint32_t>(4);
    const uint32_t w_pages = get_arg_val<uint32_t>(5);
    const uint32_t scratch_cb = get_arg_val<uint32_t>(6);
    const uint32_t chunk = get_arg_val<uint32_t>(7);
    const uint32_t base_cb = get_arg_val<uint32_t>(8);
    const uint32_t jobs = get_arg_val<uint32_t>(9);
    constexpr uint32_t JOB = 10;
    const uint32_t scratch = scratch_cb == NONE ? 0 : get_write_ptr(scratch_cb);
    const uint32_t base = base_cb == NONE ? 0 : get_write_ptr(base_cb);
    const uint32_t pages = 1 + py + w_pages;

    // page p of a job's run: the constants page, the norm-weight pages, the fn^T pages
    auto source = [&](uint32_t job, uint32_t p) -> uint64_t {
        const uint32_t a = JOB + 5 * job;
        if (p == 0) {
            return consts.get_noc_addr(get_arg_val<uint32_t>(a + 2));
        }
        if (p <= py) {
            return gammas.get_noc_addr(get_arg_val<uint32_t>(a + 3) + (p - 1));
        }
        return weights.get_noc_addr(get_arg_val<uint32_t>(a + 4) + (p - 1 - py));
    };

    // the own jobs first: every page straight to its place, all requests out before anything is waited for
    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t a = JOB + 5 * j;
        if (get_arg_val<uint32_t>(a) != SELF) {
            continue;
        }
        const uint32_t dst = base + get_arg_val<uint32_t>(a + 1);
        for (uint32_t p = 0; p < pages; ++p) {
            noc_async_read(source(j, p), dst + p * PAGE, PAGE);
        }
    }
    noc_async_read_barrier();
    stamp(2);
    // the relays: `chunk` pages into one half of the scratch, then on to the site core, the two halves in turn: a
    // half is read into while the other half's write is in flight, and written from only when that write has left
    // (the write before it, from this same half, left one round earlier)
    uint32_t round = 0;
    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t a = JOB + 5 * j;
        const uint32_t target = get_arg_val<uint32_t>(a);
        if (target == SELF) {
            continue;
        }
#ifdef HY4_SITE_FETCH_AFTER
        const uint32_t after = JOB + 5 * jobs;
        const uint32_t after_first = get_arg_val<uint32_t>(after);
        if (j == get_arg_val<uint32_t>(after + 5)) {
            volatile tt_l1_ptr uint32_t* sem =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(HY4_SITE_FETCH_AFTER));
            const uint32_t need = jobs - after_first;
            const uint32_t limit = get_arg_val<uint32_t>(after + 2);
            bool handed = false;
            for (uint32_t polls = 0; polls < limit && !handed; ++polls) {
                invalidate_l1_cache();
                handed = sem[0] >= need;
            }
            if (!handed) {
                const uint32_t root = get_arg_val<uint32_t>(after + 3);
                noc_semaphore_inc(
                    get_noc_addr(root & 0xFFFF, root >> 16, get_arg_val<uint32_t>(after + 4)), 0xC8u << 24);
                noc_async_atomic_barrier();
                break;
            }
            stamp(2);
        }
        const uint32_t dst = j >= after_first ? scratch - get_arg_val<uint32_t>(after + 1) + get_arg_val<uint32_t>(a + 1)
                                              : base + get_arg_val<uint32_t>(a + 1);
#else
        const uint32_t dst = base + get_arg_val<uint32_t>(a + 1);
#endif
        for (uint32_t p0 = 0; p0 < pages; p0 += chunk, ++round) {
            const uint32_t n = pages - p0 < chunk ? pages - p0 : chunk;
            const uint32_t half = scratch + (round & 1u) * chunk * PAGE;
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_read(source(j, p0 + i), half + i * PAGE, PAGE);
            }
            noc_async_read_barrier();
            noc_async_write_barrier();
            noc_async_write(half, get_noc_addr(target & 0xFFFF, target >> 16, dst + p0 * PAGE), n * PAGE);
        }
#ifdef HY4_SITE_FETCH_DONE
        // (site_fetch.py kernel(done=): the site core's compute kernel goes on from these pages (fused/ihc_site
        // HY4_IHC_TERMS == 2): when the job's last write has landed, a count in the high half of that core's
        // semaphore; the semaphore is the launch's, so nothing of it outlives the program)
#ifdef HY4_SITE_FETCH_AFTER
        if (j < after_first)  // (the count is for the pages the site's own tail waits for: the jobs before)
#endif
        {
            noc_async_write_barrier();
            noc_semaphore_inc(
                get_noc_addr(target & 0xFFFF, target >> 16, get_semaphore(HY4_SITE_FETCH_DONE)), 0x10000);
        }
#endif
    }
    noc_async_write_barrier();
#ifdef HY4_SITE_FETCH_DONE
    noc_async_atomic_barrier();
#endif
    stamp(3);
}
