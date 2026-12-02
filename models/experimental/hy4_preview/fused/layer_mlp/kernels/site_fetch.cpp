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
// HY4_SITE_FETCH_PAUSE (site_fetch.py append_relay(pause=); the layer's HY4_MLP_RELAY_PAUSE): two more runtime args
// behind everything else: at, length (wall-clock cycles). The relay issues no round while the wall clock is in
// [at, at + length) behind this kernel's start, and its last write has left before it stops: the program's own x
// leaves the chip in that window (goal50/dec/NOTES.md S20). Once a launch; a kernel that comes by later than the
// window's end does not stop; length 0: no pause.
// HY4_SITE_FETCH_WAIT=<semaphore id> (site_fetch.py append_relay(wait=)): the relay jobs go to a range that the
// program's OWN resident site reads until it has handed its x over (the next program's entry into the chain's
// range inside a HEAD with a resident site). Every site core counts itself in this core's semaphore when it has
// (fused/ihc_site HY4_IHC_DEAD); before its first relay job this kernel waits for as many counts as it has relay
// jobs (bounded; the semaphore is the launch's). On a run-out: a code in the status word on the root site core,
// and NO job is done (the range keeps what it had). Four more runtime args behind the jobs: the poll limit, the
// root site core (NoC x | y << 16), the status word's address, what this core adds to that word on a run-out (the
// caller gives every relay core 0xC8 / their number in the top byte: 0xC8 when all of them ran out).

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
#ifdef HY4_SITE_FETCH_PAUSE
    const uint32_t pause_t0 = get_timestamp_32b();
    bool paused = false;
#endif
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
#ifdef HY4_SITE_FETCH_WAIT
    {
        uint32_t need = 0;
        for (uint32_t j = 0; j < jobs; ++j) {
            need += get_arg_val<uint32_t>(JOB + 5 * j) != SELF ? 1 : 0;
        }
        volatile tt_l1_ptr uint32_t* sem =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(HY4_SITE_FETCH_WAIT));
        const uint32_t wait = JOB + 5 * jobs;
        const uint32_t limit = get_arg_val<uint32_t>(wait);
        bool handed = false;
        for (uint32_t polls = 0; polls < limit && !handed; ++polls) {
            invalidate_l1_cache();
            handed = sem[0] >= need;
        }
        if (!handed) {
            const uint32_t root = get_arg_val<uint32_t>(wait + 1);
            noc_semaphore_inc(
                get_noc_addr(root & 0xFFFF, root >> 16, get_arg_val<uint32_t>(wait + 2)),
                get_arg_val<uint32_t>(wait + 3));
            noc_async_atomic_barrier();
            stamp(3);
            return;
        }
        stamp(2);
    }
#endif
    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t a = JOB + 5 * j;
        const uint32_t target = get_arg_val<uint32_t>(a);
        if (target == SELF) {
            continue;
        }
        const uint32_t dst = base + get_arg_val<uint32_t>(a + 1);
        for (uint32_t p0 = 0; p0 < pages; p0 += chunk, ++round) {
#ifdef HY4_SITE_FETCH_PAUSE
            if (!paused) {
#ifdef HY4_SITE_FETCH_WAIT
                constexpr uint32_t pause_arg = JOB + 4;
#else
                constexpr uint32_t pause_arg = JOB;
#endif
                const uint32_t at = get_arg_val<uint32_t>(pause_arg + 5 * jobs);
                if (get_timestamp_32b() - pause_t0 >= at) {
                    const uint32_t end = at + get_arg_val<uint32_t>(pause_arg + 5 * jobs + 1);
                    noc_async_write_barrier();
                    while (get_timestamp_32b() - pause_t0 < end) {
                    }
                    paused = true;
                }
            }
#endif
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
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(target & 0xFFFF, target >> 16, get_semaphore(HY4_SITE_FETCH_DONE)), 0x10000);
#endif
    }
    noc_async_write_barrier();
#ifdef HY4_SITE_FETCH_DONE
    noc_async_atomic_barrier();
#endif
    stamp(3);
}
