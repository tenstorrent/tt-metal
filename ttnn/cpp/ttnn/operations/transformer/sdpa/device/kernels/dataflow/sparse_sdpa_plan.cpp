// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa_plan: the exact KV staging plan of a sparse_sdpa call, computed once from its indices and reused by every
// call with the same indices (GLM-5.3: the shared layers that reuse one top-k). Runs on both data movement RISCs of a
// rectangular grid: NP = 2 * cores RISCs, each one sender and one owner. Logical row v has owner ow = v % NP and key
// v / NP. Owner ow stages at most SPO rows, at plan slots g = ow * SPO + i (kv_plan: holder core g / 256, slot g % 256).
//   1. Sender q loads its index-row segments into L1 (units u = q, q + NP, ...; row u / SPLIT) and bins every valid
//      pick per owner as (key << 16 | its word position in q's rows), at most BCAP per owner (the rest stay in DRAM).
//      It writes each owner its bin; a barrier through core 0 (IN sems) tells every owner all bins landed.
//   2. Owner ow counts its keys (local memory), stages the hottest (count >= MIN_COUNT) until they cover KNEE_PCT of its
//      picks (at most OWNER_CAP), writes its slots' rows (EMPTY for the unused ones) to the plan's row list, and writes
//      STAGED_BIT | holder << 16 | slot straight into the senders' rows at each staged pick's position (4-byte NoC
//      writes). A second barrier (DONE sems) tells every sender all owners are done.
//   3. Sender q writes its rows (staged picks rewritten, the rest unchanged) to the plan's index tensor.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"

namespace {
constexpr uint32_t R = get_compile_time_arg_val(0);
constexpr uint32_t NUM_CORES = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t TOPK = get_compile_time_arg_val(3);
constexpr uint32_t MAX_UNITS = get_compile_time_arg_val(4);
constexpr uint32_t KNEE_PCT = get_compile_time_arg_val(5);
constexpr uint32_t OWNER_CAP = get_compile_time_arg_val(6);
constexpr uint32_t MIN_COUNT = get_compile_time_arg_val(7);
constexpr uint32_t CB_ID = get_compile_time_arg_val(8);
constexpr uint32_t IN_SEM = get_compile_time_arg_val(9);    // core 0: senders whose bins landed
constexpr uint32_t GO_SEM = get_compile_time_arg_val(10);   // every core: 1 = all bins landed, 2 = all owners done
constexpr uint32_t DONE_SEM = get_compile_time_arg_val(11); // core 0: owners done
constexpr bool IDX_IN_DRAM = get_compile_time_arg_val(12) != 0;
constexpr uint32_t ROWS_OFF = get_compile_time_arg_val(13);
constexpr uint32_t BINS_OFF = get_compile_time_arg_val(14);
constexpr uint32_t INBOX_OFF = get_compile_time_arg_val(15);
constexpr uint32_t LIST_OFF = get_compile_time_arg_val(16);
constexpr uint32_t RISC_BYTES = get_compile_time_arg_val(17);
constexpr uint32_t SPLIT = get_compile_time_arg_val(18);
constexpr uint32_t SPO = get_compile_time_arg_val(19);  // plan slots per owner
constexpr uint32_t BB = get_compile_time_arg_val(20);   // bin bytes: [0] count, then 32-bit entries

namespace kp = sparse_sdpa::kv_plan;
constexpr uint32_t NR = 2;
constexpr uint32_t NP = NUM_CORES * NR;
constexpr uint32_t BW = BB / 4;
constexpr uint32_t BCAP = BW - 2;  // entries per bin; the last word catches the overflow
constexpr uint32_t SEG = TOPK / SPLIT;
constexpr uint32_t SEG_BYTES = SEG * 4;
constexpr uint32_t UNITS = S * SPLIT;
constexpr uint32_t ROW_BYTES = TOPK * 4;
constexpr uint32_t LEVELS = 16;
constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
constexpr uint32_t TOTAL_SLOTS = kp::HOLDER_CORES * 2 * kp::SLOTS;
static_assert(TOPK % SPLIT == 0 && SEG_BYTES % 64 == 0);
static_assert(OWNER_CAP <= SPO && NP * SPO <= TOTAL_SLOTS && kp::PAGE_WORDS % SPO == 0);
constexpr uint32_t LDM_KEYS = 3072;  // the kernel's local data region is 0x1250 bytes
constexpr uint32_t CNT_OFF = get_compile_time_arg_val(21);  // L1 counts when an owner has more keys
// Scratch: an owner's distinct keys (uint16, DIST_MAX), then the replies a sender receives (NP bins).
constexpr uint32_t VALS_OFF = get_compile_time_arg_val(22);
constexpr uint32_t DIST_MAX = 8192;
constexpr uint32_t REPLY_OFF = VALS_OFF + DIST_MAX * 2;

uint16_t fill[NP];
uint16_t level[LEVELS];
uint32_t lsum[LEVELS];
uint8_t cnt_ldm[LDM_KEYS];  // an owner's key counts (saturating at 127), then 0x80 | staged index

// floor(v / D) for v < 2^24 (one mulhu).
template <uint32_t D>
FORCE_INLINE uint32_t div_row(uint32_t v) {
    if constexpr ((D & (D - 1)) == 0) {
        return v / D;
    } else {
        constexpr uint32_t L = 31 - __builtin_clz(D);
        constexpr uint32_t SH = 31 + L;
        constexpr uint64_t M = ((uint64_t{1} << SH) + D - 1) / D;
        static_assert(M < (uint64_t{1} << 32));
        return static_cast<uint32_t>((static_cast<uint64_t>(v) * M) >> SH);
    }
}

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

FORCE_INLINE uint32_t valid_picks(const uint32_t* seg) {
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
    const uint32_t idx_in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t rows_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t kv_rows = get_common_arg_val<uint32_t>(3);
    const uint32_t* rect = reinterpret_cast<const uint32_t*>(get_common_arg_addr(4));  // NoC x0, y0, x1, y1
    const uint32_t* xy = reinterpret_cast<const uint32_t*>(get_common_arg_addr(8));
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t q = core * NR + R;

    const uint32_t cb = get_write_ptr(CB_ID);
    const auto region = [&](uint32_t r) { return cb + r * RISC_BYTES; };
    const uint32_t base = region(R);
    auto core_noc = [&](uint32_t c, uint32_t l1) { return get_noc_addr(xy[c] & 0xffffu, xy[c] >> 16, l1); };
    const InterleavedAddrGen<IDX_IN_DRAM> idx_in = {.bank_base_address = idx_in_addr, .page_size = ROW_BYTES};
    const InterleavedAddrGen<true> idx_out = {.bank_base_address = idx_out_addr, .page_size = ROW_BYTES};
    const InterleavedAddrGen<true> rows_out = {.bank_base_address = rows_addr, .page_size = kp::PAGE_WORDS * 4};
    const uint32_t go_sem = get_semaphore(GO_SEM);
    const uint64_t core0 = core_noc(0, 0);
    const bool coordinator = q == 0;
    // Sets GO on every core of the (rectangular) grid, this one included.
    auto broadcast_go = [&](uint32_t value) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_sem) = value;
        const bool noc0 = noc_index == 0;
        const uint64_t mc = get_noc_multicast_addr(
            rect[noc0 ? 0 : 2], rect[noc0 ? 1 : 3], rect[noc0 ? 2 : 0], rect[noc0 ? 3 : 1], go_sem);
        noc_semaphore_set_multicast_loopback_src(go_sem, mc, NUM_CORES);
        noc_async_write_barrier();
    };

    // 1. Load, bin, send.
    uint32_t nunits = 0;
    uint32_t nv[MAX_UNITS];
    {
        DeviceZoneScopedN("PL_LOAD");
        for (uint32_t u = q; u < UNITS && nunits < MAX_UNITS; u += NP, ++nunits) {
            noc_async_read(
                get_noc_addr(u / SPLIT, idx_in, (u % SPLIT) * SEG_BYTES), base + ROWS_OFF + nunits * SEG_BYTES, SEG_BYTES);
        }
        for (uint32_t o = 0; o < NP; ++o) {
            fill[o] = 0;
        }
        noc_async_read_barrier();
        l1_fence();
        for (uint32_t j = 0; j < nunits; ++j) {
            nv[j] = valid_picks(reinterpret_cast<const uint32_t*>(base + ROWS_OFF + j * SEG_BYTES));
        }
    }
    uint32_t* bins = reinterpret_cast<uint32_t*>(base + BINS_OFF);
    {
        DeviceZoneScopedN("PL_BIN");
        auto put = [&](uint32_t v, uint32_t pos) __attribute__((always_inline)) {
            const uint32_t key = div_row<NP>(v);
            const uint32_t ow = v - key * NP;
            uint32_t c = fill[ow];
            fill[ow] = c + 1;
            c = c < BCAP ? c : BCAP;
            bins[ow * BW + 1 + c] = (key << 16) | pos;
        };
        for (uint32_t j = 0; j < nunits; ++j) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(base + ROWS_OFF + j * SEG_BYTES);
            const uint32_t n = nv[j];
            const uint32_t pos0 = j * SEG;
            uint32_t k = 0;
            for (; k + 4 <= n; k += 4) {
                const uint32_t v0 = p[k], v1 = p[k + 1], v2 = p[k + 2], v3 = p[k + 3];
                put(v0, pos0 + k);
                put(v1, pos0 + k + 1);
                put(v2, pos0 + k + 2);
                put(v3, pos0 + k + 3);
            }
            for (; k < n; ++k) {
                put(p[k], pos0 + k);
            }
        }
        for (uint32_t o = 0; o < NP; ++o) {
            const uint32_t c = fill[o];
            bins[o * BW] = c < BCAP ? c : BCAP;
        }
    }
    {
        DeviceZoneScopedN("PL_SEND");
        l1_fence();
        for (uint32_t ow = 0; ow < NP; ++ow) {
            const uint32_t n = bins[ow * BW];
            noc_async_write(
                base + BINS_OFF + ow * BB,
                core_noc(ow / NR, region(ow % NR) + INBOX_OFF + q * BB),
                (4 + 4 * n + 15) / 16 * 16);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(core0 | get_semaphore(IN_SEM), 1);
        if (coordinator) {
            wait_at_least(get_semaphore(IN_SEM), NP);
            broadcast_go(1);
        }
    }

    // 2. Own ow = q.
    const uint32_t nlkeys = (kv_rows + NP - 1) / NP;
    uint8_t* cnt = nlkeys <= LDM_KEYS ? cnt_ldm : reinterpret_cast<uint8_t*>(base + CNT_OFF);
    {
        DeviceZoneScopedN("PL_WAIT_IN");
        uint32_t* c32 = reinterpret_cast<uint32_t*>(cnt);
        for (uint32_t i = 0; i < (nlkeys + 3) / 4; ++i) {
            c32[i] = 0;
        }
        for (uint32_t v = 0; v < LEVELS; ++v) {
            level[v] = 0;
            lsum[v] = 0;
        }
        wait_at_least(go_sem, 1);
    }
    l1_fence();
    uint32_t* inbox = reinterpret_cast<uint32_t*>(base + INBOX_OFF);
    uint32_t total = 0, nd = 0;
    uint16_t* dist = reinterpret_cast<uint16_t*>(base + VALS_OFF);
    {
        DeviceZoneScopedN("PL_COUNT");
        auto first = [&](uint32_t k) __attribute__((always_inline)) {
            if (nd < DIST_MAX) {
                dist[nd++] = k;
            }
        };
        for (uint32_t s = 0; s < NP; ++s) {
            const uint32_t* e = inbox + s * BW;
            const uint32_t n = e[0];
            total += n;
            uint32_t j = 1;
            for (; j + 4 <= n + 1; j += 4) {
                const uint32_t k0 = e[j] >> 16, k1 = e[j + 1] >> 16, k2 = e[j + 2] >> 16, k3 = e[j + 3] >> 16;
                uint32_t c0 = cnt[k0], c1 = cnt[k1], c2 = cnt[k2], c3 = cnt[k3];
                c1 += (k1 == k0);
                c2 += (k2 == k0) + (k2 == k1);
                c3 += (k3 == k0) + (k3 == k1) + (k3 == k2);
                cnt[k0] = c0 < 127 ? c0 + 1 : 127;
                cnt[k1] = c1 < 127 ? c1 + 1 : 127;
                cnt[k2] = c2 < 127 ? c2 + 1 : 127;
                cnt[k3] = c3 < 127 ? c3 + 1 : 127;
                if (c0 == 0) {
                    first(k0);
                }
                if (c1 == 0) {
                    first(k1);
                }
                if (c2 == 0) {
                    first(k2);
                }
                if (c3 == 0) {
                    first(k3);
                }
            }
            for (; j <= n; ++j) {
                const uint32_t k = e[j] >> 16;
                const uint32_t c = cnt[k];
                cnt[k] = c < 127 ? c + 1 : 127;
                if (c == 0) {
                    first(k);
                }
            }
        }
    }
    uint32_t* list = reinterpret_cast<uint32_t*>(base + LIST_OFF);
    {
        DeviceZoneScopedN("PL_SELECT");
        // Levels from the counts of the distinct keys (a key past DIST_MAX is never staged).
        for (uint32_t i = 0; i < nd; ++i) {
            const uint32_t c = cnt[dist[i]];
            if (c >= MIN_COUNT) {
                const uint32_t lv = c < LEVELS - 1 ? c : LEVELS - 1;
                level[lv]++;
                lsum[lv] += c;
            }
        }
        const uint32_t target = total * KNEE_PCT / 100;
        uint32_t cut = 0xffffu, partial = 0, taken = 0, covered = 0;
        for (uint32_t v = LEVELS - 1; v >= MIN_COUNT && taken < OWNER_CAP; --v) {
            const uint32_t lv = level[v];
            if (lv == 0) {
                continue;
            }
            const uint32_t take = lv < OWNER_CAP - taken ? lv : OWNER_CAP - taken;
            taken += take;
            covered += take == lv ? lsum[v] : take * (lsum[v] / lv);
            cut = v, partial = take;
            if (covered >= target) {
                break;
            }
        }
        uint32_t nst = 0;
        for (uint32_t i = 0; i < nd && nst < taken; ++i) {
            const uint32_t k = dist[i];
            uint32_t c = cnt[k];
            if (c < MIN_COUNT) {
                continue;
            }
            c = c < LEVELS - 1 ? c : LEVELS - 1;
            bool take = c > cut;
            if (c == cut && partial > 0) {
                take = true;
                --partial;
            }
            if (take) {
                cnt[k] = 0x80u | nst;
                list[nst++] = k * NP + q;
            }
        }
        for (uint32_t i = nst; i < SPO; ++i) {
            list[i] = kp::EMPTY;
        }
        l1_fence();
        const uint32_t g = q * SPO;
        noc_async_write(
            base + LIST_OFF, get_noc_addr(g / kp::PAGE_WORDS, rows_out, (g % kp::PAGE_WORDS) * 4), SPO * 4);
        // Slots no owner covers: EMPTY (dealt over the RISCs).
        for (uint32_t i = 0; i < SPO; ++i) {
            list[SPO + i] = kp::EMPTY;
        }
        l1_fence();
        for (uint32_t g2 = (NP + q) * SPO; g2 < TOTAL_SLOTS; g2 += NP * SPO) {
            noc_async_write(
                base + LIST_OFF + SPO * 4,
                get_noc_addr(g2 / kp::PAGE_WORDS, rows_out, (g2 % kp::PAGE_WORDS) * 4),
                SPO * 4);
        }
    }
    {
        DeviceZoneScopedN("PL_REPLY");
        // Each entry's reply, in place: STAGED_BIT | holder << 16 | slot when staged, else 0; each bin back to its sender.
        const uint32_t slot_base = q * SPO;
        for (uint32_t s = 0; s < NP; ++s) {
            uint32_t* e = inbox + s * BW;
            const uint32_t n = e[0];
            for (uint32_t j = 1; j <= n; ++j) {
                const uint32_t c = cnt[e[j] >> 16];
                const uint32_t g = slot_base + (c & 0x7fu);
                e[j] = (c & 0x80u) ? (kp::STAGED_BIT | ((g >> 8) << 16) | (g & 0xffu)) : 0u;
            }
        }
        l1_fence();
        for (uint32_t s = 0; s < NP; ++s) {
            const uint32_t n = inbox[s * BW];
            noc_async_write(
                base + INBOX_OFF + s * BB, core_noc(s / NR, region(s % NR) + REPLY_OFF + q * BB), (4 + 4 * n + 15) / 16 * 16);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(core0 | get_semaphore(DONE_SEM), 1);
        if (coordinator) {
            wait_at_least(get_semaphore(DONE_SEM), NP);
            broadcast_go(2);
        }
    }
    {
        DeviceZoneScopedN("PL_REWRITE");
        wait_at_least(go_sem, 2);
        l1_fence();
        uint32_t* rows = reinterpret_cast<uint32_t*>(base + ROWS_OFF);
        const uint32_t* replies = reinterpret_cast<const uint32_t*>(base + REPLY_OFF);
        for (uint32_t ow = 0; ow < NP; ++ow) {
            const uint32_t* mine = bins + ow * BW;
            const uint32_t* rep = replies + ow * BW;
            const uint32_t n = mine[0];
            for (uint32_t j = 1; j <= n; ++j) {
                const uint32_t v = rep[j];
                if (v != 0) {
                    rows[mine[j] & 0xffffu] = v;
                }
            }
        }
        l1_fence();
    }

    // 3. Store this RISC's rows.
    {
        DeviceZoneScopedN("PL_STORE");
        uint32_t u = q;
        for (uint32_t j = 0; j < nunits; ++j, u += NP) {
            noc_async_write(
                base + ROWS_OFF + j * SEG_BYTES, get_noc_addr(u / SPLIT, idx_out, (u % SPLIT) * SEG_BYTES), SEG_BYTES);
        }
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
