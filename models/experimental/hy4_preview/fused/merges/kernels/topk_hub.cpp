// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Cross-chip top-k merge, hub form (fused/merges/topk_merge.py TopkMergeHub): the kernel of the chip's hub core,
// the one landing core of the merge's site. Per round it waits for the chip's user cores (topk_user.cpp) to have
// written their vectors into the collective sender's staging buffer, raises the round's ready bit (ONE sender op
// and one packet per route for all users), waits for the 32 chips' payloads and decides for every user:
//   a round before the last   the bucket whose count reaches topk -> a 16-byte record to the user core
//   the last round            the cut key, and from every chip's counts above and at it this chip's `keep`
//                             (topk_merge.hpp) -> the user's result record, and the chip's cut page to DRAM
// A slot of the landing is one chip's payload: user u's vector at u * vector bytes; vector[i] = entries with
// key >= base + (i << shift), i = 0 .. n; vector[n + 1] = the bucket that chip's user core expected.
// The search for the last bucket whose total reaches topk starts at this chip's own expectation and gallops:
// two totals when the chips' lists are alike, 2 log2(n) at worst.
//
// Compile-time args: rounds, bits of round 0..3, topk, users, cb_records.
// Runtime args: this chip's slot, state address, cut buffer address, vector bytes, per user the core's NoC
// x | y << 16 (8 words), then one hy4_collective::Use per round.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "topk_merge.hpp"

namespace {

constexpr uint32_t rounds = get_compile_time_arg_val(0);
constexpr uint32_t bits[4] = {
    get_compile_time_arg_val(1), get_compile_time_arg_val(2), get_compile_time_arg_val(3), get_compile_time_arg_val(4)};
constexpr uint32_t topk = get_compile_time_arg_val(5);
constexpr uint32_t users = get_compile_time_arg_val(6);
constexpr uint32_t cb_records = get_compile_time_arg_val(7);
constexpr uint32_t MAX_USERS = 8;
static_assert(rounds >= 1 && rounds <= 4 && users <= MAX_USERS);

constexpr uint32_t ST_RECORD = 16, ST_GO = 32, ST_STAMPS = 8, ST_STATUS = 1;
// HY4_TOPK_HUB2 (topk_merge.py TopkMergeHub(hub2=True)): the decisions of a round on BOTH data-movement processors
// of the hub core: this kernel keeps users [0, users / 2), the same source built with HY4_TOPK_HELPER on the core's
// other processor takes [users / 2, users). The same search and the same records, each user's by one processor:
// the results are those of the one-processor hub, word for word. Hand-over, all in the hub's state tile and all
// consumed inside the round (at rest zero, as word ST_GO): the hub writes the landing's parity and its status
// (words ST_H_PARITY, ST_H_STATUS), then counts the round in ST_GO2; the helper waits for that count (bounded),
// takes it off, writes its users' records into the hub's record buffer (the same L1) and counts itself in ST_GO,
// which the hub waits for (bounded) before it sends the records. Between a round's landing and its records no
// user core counts in ST_GO (they wait for the records). The helper raises no op and touches no Use.
// HY4_TOPK_HUB2 == 2: the users dealt by parity instead (hub 0, 2, 4, 6; helper 1, 3, 5, 7), so that a pass with
// rows 0..3 alone (one conversation on a block of 4) has its decisions on both processors too.
constexpr uint32_t ST_GO2 = 33, ST_H_PARITY = 34, ST_H_STATUS = 35;
#if defined(HY4_TOPK_HUB2) && HY4_TOPK_HUB2 == 2
#if defined(HY4_TOPK_HELPER)
constexpr uint32_t U0 = 1, U1 = users, US = 2;
#else
constexpr uint32_t U0 = 0, U1 = users, US = 2;
#endif
#elif defined(HY4_TOPK_HELPER)
constexpr uint32_t U0 = users / 2, U1 = users, US = 1;
#elif defined(HY4_TOPK_HUB2)
constexpr uint32_t U0 = 0, U1 = users / 2, US = 1;
#else
constexpr uint32_t U0 = 0, U1 = users, US = 1;
#endif

// One user's vectors in a landing: chip c's at `first + c * stride`.
struct Column {
    uint32_t first;
    uint32_t stride;
    uint32_t members;
    FORCE_INLINE uint32_t at(uint32_t chip, uint32_t i) const {
        return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(first + chip * stride)[i];
    }
    // One out-of-line copy (it was inlined at every probe site); four independent loads in flight per step, so
    // their latencies overlap instead of each add waiting on its own load. The same integer sum.
    __attribute__((noinline)) uint32_t total(uint32_t i) const {
        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        uint32_t address = first + 2 * i;
        uint32_t c = members;
        for (; c >= 4; c -= 4, address += 4 * stride) {
            const uint32_t x0 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address);
            const uint32_t x1 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + stride);
            const uint32_t x2 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + 2 * stride);
            const uint32_t x3 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + 3 * stride);
            s0 += x0;
            s1 += x1;
            s2 += x2;
            s3 += x3;
        }
        for (; c != 0; --c, address += stride) {
            s0 += *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address);
        }
        return (s0 + s1) + (s2 + s3);
    }
    // The last round's counts at bucket i, in ONE pass over the chips (both entries of a chip loaded together, two
    // chips a step on independent sums): above = sum over all chips of at(c, i + 1); before = sum over c < chip of
    // at(c, i) - at(c, i + 1); this chip's at(chip, i + 1) and at(chip, i) - at(chip, i + 1). The same integer sums.
    __attribute__((noinline)) void cut_counts(
        uint32_t i, uint32_t chip, uint32_t& above, uint32_t& before, uint32_t& own_above, uint32_t& own_tied) const {
        uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
        uint32_t address = first + 2 * i;
        uint32_t c = 0;
        for (; c + 2 <= chip; c += 2, address += 2 * stride) {
            const uint32_t a0 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address);
            const uint32_t b0 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + 2);
            const uint32_t a1 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + stride);
            const uint32_t b1 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + stride + 2);
            x0 += a0;
            y0 += b0;
            x1 += a1;
            y1 += b1;
        }
        if (c < chip) {
            x0 += *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address);
            y0 += *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + 2);
            address += stride;
            ++c;
        }
        const uint32_t own_at = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address);
        const uint32_t own_a = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + 2);
        address += stride;
        ++c;
        for (; c + 2 <= members; c += 2, address += 2 * stride) {
            const uint32_t b0 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + 2);
            const uint32_t b1 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + stride + 2);
            z0 += b0;
            z1 += b1;
        }
        if (c < members) {
            z0 += *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address + 2);
        }
        const uint32_t y = y0 + y1;
        above = y + own_a + (z0 + z1);
        before = (x0 + x1) - y;
        own_above = own_a;
        own_tied = own_at - own_a;
    }
    // The last i in [0, n) whose total reaches `want`, searched from `hint`; total(0) reaches it, total(n) does not.
    inline uint32_t last_reaching(uint32_t n, uint32_t want, uint32_t hint) const {
        uint32_t lo = 0, hi = n, step = 1;
        if (hint >= n) {
            hint = n - 1;
        }
        if (hint == 0 || total(hint) >= want) {
            lo = hint;
            while (lo + step < n) {
                if (total(lo + step) >= want) {
                    lo += step;
                    step <<= 1;
                } else {
                    hi = lo + step;
                    break;
                }
            }
        } else {
            hi = hint;
            while (hi > step) {
                if (total(hi - step) < want) {
                    hi -= step;
                    step <<= 1;
                } else {
                    lo = hi - step;
                    break;
                }
            }
        }
        while (hi - lo > 1) {
            const uint32_t mid = (lo + hi) >> 1;
            if (total(mid) >= want) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
};

}  // namespace

void kernel_main() {
#ifdef HY4_MERGE_NOP
    return;
#else
    size_t arg = 0;
    const uint32_t chip = get_arg_val<uint32_t>(arg++);
    const uint32_t state = get_arg_val<uint32_t>(arg++);
    const uint32_t cuts_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t vector_bytes = get_arg_val<uint32_t>(arg++);
    uint32_t user_xy[MAX_USERS];
    for (uint32_t u = 0; u < MAX_USERS; ++u) {
        user_xy[u] = get_arg_val<uint32_t>(arg++);
    }
    hy4_collective::Use use[4];
    for (uint32_t r = 0; r < rounds; ++r) {
        use[r] = hy4_collective::read_use(arg);
    }

    volatile tt_l1_ptr uint32_t* st = hy4_collective::word(state);
    volatile tt_l1_ptr uint32_t* records = hy4_collective::word(get_write_ptr(cb_records));  // 16 bytes per user
#ifndef HY4_TOPK_HELPER
    st[ST_STAMPS + 0] = hy4_collective::now();
    hy4_collective::stamp(use[0].ctrl, hy4_collective::STAMP_START);
#endif
    const uint32_t sx = use[0].sender_xy & 0xFFFF;
    const uint32_t sy = use[0].sender_xy >> 16;
#ifdef HY4_TOPK_HELPER
    (void)sx;
    (void)sy;
    (void)cuts_addr;
    (void)user_xy;
#endif
    uint32_t base[MAX_USERS], flags[MAX_USERS];
    for (uint32_t u = 0; u < MAX_USERS; ++u) {
        base[u] = 0;
        flags[u] = 0;
    }
    uint32_t shift = 16, status = 0;
#ifdef HY4_TOPK_WIN
    // The windowed first round (topk_merge.hpp): round 0 has the windows' WIN_N buckets, and a user's round 1 the
    // classes of 2^sh[u] keys of its bucket (0 in a window: the key itself).
    static_assert(rounds == 2 && bits[1] == 6 && hy4_topk::win_valid(HY4_TOPK_WIN_NEG, HY4_TOPK_WIN_POS));
    uint32_t sh[MAX_USERS];
    for (uint32_t u = 0; u < MAX_USERS; ++u) {
        sh[u] = 0;
    }
#endif

    for (uint32_t r = 0; r < rounds; ++r) {
#ifdef HY4_TOPK_WIN
        const uint32_t n = r == 0 ? hy4_topk::WIN_N : (1u << bits[r]);
#else
        const uint32_t n = 1u << bits[r];
#endif
        const bool last = r + 1 == rounds;
        shift -= bits[r];

#ifdef HY4_TOPK_HELPER
        // The helper: the hub's count of this round (the round has landed; its parity and the hub's status are
        // in the state tile). No count within the bound: the hub's own wait for the helper runs out too.
        uint32_t parity = 0;
        {
            uint32_t got = 0;
            if (!hy4_collective::wait_min(state + 4 * ST_GO2, 1, got)) {
                return;
            }
            noc_semaphore_inc(get_noc_addr(state + 4 * ST_GO2), 0u - 1u);
            noc_async_atomic_barrier();
            invalidate_l1_cache();
            parity = st[ST_H_PARITY];
            status = st[ST_H_STATUS];
        }
#else
        // The users' vectors of this round are in the sender's staging buffer.
        WAYPOINT("THDW");
        uint32_t arrived = 0;
        if (hy4_collective::wait_min(state + 4 * ST_GO, users, arrived)) {
            noc_semaphore_inc(get_noc_addr(state + 4 * ST_GO), 0u - users);
        } else {
            status |= hy4_topk::FLAG_TIMEOUT;
        }
        // collective.hpp hand_over without the copy: the op's ready bit of this round's parity
        noc_semaphore_inc(
            get_noc_addr(sx, sy, get_semaphore(use[r].ready_id)),
            1u << (2 * use[r].op + hy4_collective::parity(use[r])));
        noc_async_atomic_barrier();
        if (r < 2) {
            st[ST_STAMPS + 1 + 3 * r] = hy4_collective::now();
        }
        uint32_t parity = 0;
        if (!hy4_collective::wait_landed(use[r], parity)) {
            status |= hy4_topk::FLAG_TIMEOUT;
        }
        if (r < 2) {
            st[ST_STAMPS + 2 + 3 * r] = hy4_collective::now();
        }
        invalidate_l1_cache();
#ifdef HY4_TOPK_HUB2
        st[ST_H_PARITY] = parity;
        st[ST_H_STATUS] = status;
        noc_semaphore_inc(get_noc_addr(state + 4 * ST_GO2), 1);
        noc_async_atomic_barrier();
#endif
#endif  // HY4_TOPK_HELPER

        WAYPOINT("THDC");
        const uint32_t landing = use[r].landing + parity * use[r].parity_stride;
        for (uint32_t u = U0; u < U1; u += US) {
            const Column column{landing + u * vector_bytes, use[r].slot_stride, use[r].members};
            volatile tt_l1_ptr uint32_t* record = records + 4 * u;
            if (r == 0 && column.total(0) < topk) {
                flags[u] |= hy4_topk::FLAG_ALL;
            }
            const bool all = (flags[u] & hy4_topk::FLAG_ALL) != 0;
            const uint32_t i = all ? 0 : column.last_reaching(n, topk, column.at(chip, n + 1));
            if (!last) {
#ifdef HY4_TOPK_WIN
                base[u] = hy4_topk::win_threshold(i, HY4_TOPK_WIN_NEG, HY4_TOPK_WIN_POS);
                sh[u] = hy4_topk::win_shift(i);
                (void)shift;
                if (sh[u] != 0 && !all) {
                    flags[u] |= hy4_topk::FLAG_COARSE;
                }
#else
                base[u] += i << shift;
#endif
                record[0] = i;
                record[1] = flags[u];
                record[2] = 0;
                record[3] = 0;
                continue;
            }
            uint32_t keep = column.at(chip, 0), key = 0, above = 0, before = 0;  // everything seen, when all is kept
            if (!all) {
                uint32_t own_above = 0, own_tied = 0;
                column.cut_counts(i, chip, above, before, own_above, own_tied);
                const uint32_t left = topk - above;
                keep = own_above + (before >= left ? 0 : (left - before < own_tied ? left - before : own_tied));
#ifdef HY4_TOPK_WIN
                key = base[u] + (i << sh[u]);
#else
                key = base[u] + i;
#endif
            }
            record[0] = (1u << 31) | keep;
            record[1] = key | ((flags[u] | status) << 16);
            record[2] = above;
            record[3] = before;
        }
#ifdef HY4_TOPK_HELPER
        // (this half's records are in the hub's buffer: counted for the hub, which sends them)
        noc_semaphore_inc(get_noc_addr(state + 4 * ST_GO), 1);
        noc_async_atomic_barrier();
        continue;
#endif
#ifdef HY4_TOPK_HUB2
        {
            uint32_t got = 0;
            if (hy4_collective::wait_min(state + 4 * ST_GO, 1, got)) {
                noc_semaphore_inc(get_noc_addr(state + 4 * ST_GO), 0u - 1u);
                noc_async_atomic_barrier();
            } else {
                status |= hy4_topk::FLAG_TIMEOUT;
            }
            invalidate_l1_cache();
        }
#endif
        if (r < 2) {
            st[ST_STAMPS + 3 + 3 * r] = hy4_collective::now();
        }

        // The records to the user cores: the bucket (word 16 of their state tile) or the result (word 0).
        WAYPOINT("THRW");
        const uint32_t target = state + 4 * (last ? 0 : ST_RECORD);
        for (uint32_t u = 0; u < users; ++u) {
            noc_async_write(
                reinterpret_cast<uint32_t>(records + 4 * u),
                get_noc_addr(user_xy[u] & 0xFFFF, user_xy[u] >> 16, target),
                16);
        }
        noc_async_write_barrier();
        for (uint32_t u = 0; u < users; ++u) {
            noc_semaphore_inc(get_noc_addr(user_xy[u] & 0xFFFF, user_xy[u] >> 16, state + 4 * ST_GO), 1);
        }
        noc_async_atomic_barrier();
        hy4_collective::finish(use[r]);
    }

#ifndef HY4_TOPK_HELPER
    // The chip's cut page for the scan's cut program: the users' cut words.
    for (uint32_t u = 0; u < users; ++u) {  // ascending: word u is read (as word 4 k, k <= u) before it is written
        records[u] = records[4 * u];
    }
    for (uint32_t u = users; u < 16; ++u) {
        records[u] = 0;
    }
    noc_async_write(get_write_ptr(cb_records), get_noc_addr_from_bank_id<true>(0, cuts_addr), 64);
    noc_async_write_barrier();
#endif
#ifdef HY4_TOPK_WIN
    // counters for the host (never read by a kernel; zeroed with the state tile): words 48 + u = merges of user u
    // whose cut lay outside the windows (FLAG_COARSE), 64 + u = merges in which everything was kept (FLAG_ALL),
    // 56 = merges
    for (uint32_t u = U0; u < U1; u += US) {
        if (flags[u] & hy4_topk::FLAG_COARSE) {
            st[48 + u] = st[48 + u] + 1;
        }
        if (flags[u] & hy4_topk::FLAG_ALL) {
            st[64 + u] = st[64 + u] + 1;
        }
    }
#ifndef HY4_TOPK_HELPER
    st[56] = st[56] + 1;
#endif
#endif
#ifndef HY4_TOPK_HELPER
    st[ST_STATUS] = status;
    st[ST_STAMPS + 7] = hy4_collective::now();
#endif
    WAYPOINT("THDN");
#endif
}
