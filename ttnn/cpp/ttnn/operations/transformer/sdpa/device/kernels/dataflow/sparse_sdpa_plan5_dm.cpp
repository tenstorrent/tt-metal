// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa_plan, data movement RISCs (ROLE 0: NCRISC / worker 0, ROLE 1: BRISC / worker 1); see
// sparse_sdpa_plan_common.hpp.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_plan_common.hpp"

using namespace sparse_sdpa::plan5;

namespace {
constexpr uint32_t SEM_LOADED = 7;

FORCE_INLINE void l1_fence() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

FORCE_INLINE void wait_at_least(uint32_t sem_l1, uint32_t target) {
    while (true) {
        invalidate_l1_cache();
        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1) >= target) {
            return;
        }
        riscv_wait(16);
    }
}

FORCE_INLINE uint32_t valid_picks(const volatile tt_l1_ptr uint32_t* seg) {
    uint32_t lo = 0, hi = SEG;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (seg[mid] == SENTINEL) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}
}  // namespace

void kernel_main() {
    const uint32_t scratch = get_write_ptr(0);  // the scratch CB; the TRISCs get its address on SEM_SCRATCH
    if constexpr (ROLE == 0) {
        local_semaphore::post(local_semaphore::addr(SEM_SCRATCH), scratch);
    }
    const uint32_t idx_in_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t idx_out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t rows_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t* rect = reinterpret_cast<const uint32_t*>(get_common_arg_addr(4));  // NoC x0, y0, x1, y1
    const uint32_t* xy = reinterpret_cast<const uint32_t*>(get_common_arg_addr(8));
    const uint32_t core = get_arg_val<uint32_t>(0);
    const Layout L{scratch, core};
    constexpr uint32_t r = ROLE;
    const InterleavedAddrGen<IDX_IN_DRAM> idx_in = {.bank_base_address = idx_in_addr, .page_size = ROW_BYTES};
    const InterleavedAddrGen<true> idx_out = {.bank_base_address = idx_out_addr, .page_size = ROW_BYTES};
    const InterleavedAddrGen<true> rows_out = {.bank_base_address = rows_addr, .page_size = kp::PAGE_WORDS * 4};
    auto core_noc = [&](uint32_t c, uint32_t l1) { return get_noc_addr(xy[c] & 0xffffu, xy[c] >> 16, l1); };
    const uint32_t go_sem = get_semaphore(SEM_GO);
    const uint32_t arrive_sem = get_semaphore(SEM_ARRIVE);
    const uint64_t core0 = core_noc(0, 0);
    const bool noc0 = noc_index == 0;
    const uint64_t grid_mc =
        get_noc_multicast_addr(rect[noc0 ? 0 : 2], rect[noc0 ? 1 : 3], rect[noc0 ? 2 : 0], rect[noc0 ? 3 : 1], 0);
    auto barrier = [&](uint32_t phase) {
        noc_semaphore_inc(core0 | arrive_sem, 1);
        if (core == 0 && r == 0) {
            wait_at_least(arrive_sem, phase * 2 * G);
            if (ATOMIC_COUNTS && phase == GO_APPLY) {  // every core's table landed here: send all of them to all
                const uint32_t t = scratch + OFF_TABLES;
                l1_fence();
                noc_async_write_multicast_loopback_src(t, grid_mc | t, G * TABLE_WORDS * 4, G);
                noc_async_write_barrier();
            }
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_sem) = phase;
            noc_semaphore_set_multicast_loopback_src(go_sem, grid_mc | go_sem, G);
            noc_async_write_barrier();
        }
        noc_async_atomic_barrier();
    };
    // Units of worker w: u = core * NWK + w + j * NW.
    auto units = [&](uint32_t w) {
        uint32_t n = 0;
        for (uint32_t u = core * NWK + w; u < UNITS && n < MAX_UNITS; u += NW) {
            ++n;
        }
        return n;
    };

    if constexpr (r == 0) {
        DeviceZoneScopedN("PL_LOAD");
        for (uint32_t w = 0; w < NWK; ++w) {
            const uint32_t n = units(w);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t u = core * NWK + w + j * NW;
                noc_async_read(
                    get_noc_addr(u / SPLIT, idx_in, (u % SPLIT) * SEG_BYTES),
                    reinterpret_cast<uint32_t>(L.rows(w) + j * SEG),
                    SEG_BYTES);
            }
        }
        for (uint32_t i = 0; i < 2 * kp::PAGE_WORDS; ++i) {
            L.list()[i] = kp::EMPTY;  // the core's page (owners fill their shares), then an all-EMPTY page
        }
        noc_async_read_barrier();
        l1_fence();
        for (uint32_t w = 0; w < NWK; ++w) {
            const uint32_t n = units(w);
            for (uint32_t j = 0; j < n; ++j) {
                L.nv(w)[j] = valid_picks(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(L.rows(w) + j * SEG));
            }
        }
        local_semaphore::post(local_semaphore::addr(SEM_LOADED), 1);
    }
    if constexpr (ATOMIC_COUNTS) {
        DeviceZoneScopedN("PL_COUNT");
        if (r == 1) {  // the core's owner counts (OFF_CNT) start at zero on every core before any sample lands
            uint32_t* c = reinterpret_cast<uint32_t*>(scratch + OFF_CNT);
            for (uint32_t i = 0; i < NWK * CNT_STRIDE / 4; ++i) {
                c[i] = 0;
            }
            l1_fence();
        }
        barrier(1);
        wait_go(1);
        local_semaphore::wait_at_least(local_semaphore::addr(SEM_LOADED), 1);
        l1_fence();
        // Each sampled pick: +1 on its owner's 8-bit count (byte key % 4 of word key / 4) in the owner core's L1.
        // Units alternate between the two RISCs.
        uint32_t unit = 0;
        for (uint32_t w = 0; w < NWK; ++w) {
            const uint32_t n = units(w);
            for (uint32_t j = 0; j < n; ++j, ++unit) {
                if ((unit & 1) != r) {
                    continue;
                }
                const uint32_t* p = L.rows(w) + j * SEG;
                const uint32_t nvj = L.nv(w)[j];
                for (uint32_t k = 0; k < nvj; k += SAMPLE_STRIDE) {
                    const uint32_t v = p[k];
                    const uint32_t key = div_row<NW>(v);
                    const uint32_t rr = v - key * NW;
                    const uint32_t o = div_row<G>(rr);
                    const uint32_t c = rr - o * G;
                    noc_semaphore_inc(
                        core_noc(c, scratch + OFF_CNT + o * CNT_STRIDE + (key & ~3u)), 1u << (8 * (key & 3u)));
                }
            }
        }
        noc_async_atomic_barrier();
        barrier(2);
        wait_go(2);
    } else {
    local_semaphore::wait_at_least(local_semaphore::addr(SEM_LOADED), 1);
    {
        DeviceZoneScopedN("PL_BIN");
        bin(L, r);
        done(r, PHASE_BIN);
        wait_done_all(PHASE_BIN);
        merge(L, r);
        done(r, PHASE_MERGE);
    }
    {
        DeviceZoneScopedN("PL_SEND");
        wait_done_all(PHASE_MERGE);
        for (uint32_t oc = r; oc < G; oc += 2) {
            noc_async_write(
                reinterpret_cast<uint32_t>(L.mbin(OFF_MERGED, oc, 0)),
                core_noc(oc, scratch + OFF_INBOX + core * BLOCK_WORDS * 4),
                BLOCK_WORDS * 4);
        }
        noc_async_write_barrier();
        barrier(1);
        wait_go(1);
    }
    }
    {
        DeviceZoneScopedN("PL_OWN");
        l1_fence();
        own(L, r);
        done(r, PHASE_OWN);
    }
    {
        DeviceZoneScopedN("PL_REPLY");
        wait_done_all(PHASE_OWN);
        if (r == 0) {
            noc_async_write(reinterpret_cast<uint32_t>(L.list()), get_noc_addr(core, rows_out), kp::PAGE_WORDS * 4);
            for (uint32_t p = G + core; p < kp::PAGES; p += G) {
                noc_async_write(
                    reinterpret_cast<uint32_t>(L.list() + kp::PAGE_WORDS),
                    get_noc_addr(p, rows_out),
                    kp::PAGE_WORDS * 4);
            }
        }
        if constexpr (ATOMIC_COUNTS) {
            // The core's table to core 0, which multicasts all of them with GO 3 (120 concurrent multicasts, one per
            // core, took ~200 us).
            if (r == 1) {
                build_table(L);
                const uint32_t t = scratch + OFF_TABLES + core * TABLE_WORDS * 4;
                l1_fence();
                if (core != 0) {
                    noc_async_write(t, core0 | t, TABLE_WORDS * 4);
                }
            }
        } else {
            for (uint32_t c = r; c < G; c += 2) {
                noc_async_write(
                    reinterpret_cast<uint32_t>(L.mbin(OFF_INBOX, c, 0)),
                    core_noc(c, scratch + OFF_REPLY + core * BLOCK_WORDS * 4),
                    BLOCK_WORDS * 4);
            }
        }
        noc_async_write_barrier();
        barrier(GO_APPLY);
        wait_go(GO_APPLY);
    }
    {
        DeviceZoneScopedN("PL_APPLY");
        l1_fence();
        apply(L, r);
        done(r, PHASE_APPLY);
    }
    {
        DeviceZoneScopedN("PL_STORE");
        wait_done_all(PHASE_APPLY);
        for (uint32_t w = r; w < NWK; w += 2) {
            const uint32_t n = units(w);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t u = core * NWK + w + j * NW;
                noc_async_write(
                    reinterpret_cast<uint32_t>(L.rows(w) + j * SEG),
                    get_noc_addr(u / SPLIT, idx_out, (u % SPLIT) * SEG_BYTES),
                    SEG_BYTES);
            }
        }
        noc_async_write_barrier();
    }
}
