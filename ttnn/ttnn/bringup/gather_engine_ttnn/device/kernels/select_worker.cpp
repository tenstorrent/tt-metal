// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The selective fetch's worker cores (select_common.hpp): P1 a slice of the chip's top-k rows -> a partial request
// bitmap; P2 the owners w, w + W, ..: every worker's partials ORed -> the request page and the rank bases; P3 the
// slice's ids remapped in place to the compact rows.
#include "select_common.hpp"

void kernel_main() {
    // [pos, out, scr, me, w, hx, hy, barrier, expected, go, (x, y) x W]
    size_t a = 0;
    const uint32_t pos = get_arg_val<uint32_t>(a++);
    (void)get_arg_val<uint32_t>(a++);  // (out: the ports')
    const uint32_t scr = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t w = get_arg_val<uint32_t>(a++);
    const uint32_t hx = get_arg_val<uint32_t>(a++);
    const uint32_t hy = get_arg_val<uint32_t>(a++);
    const uint32_t sem_bar = get_arg_val<uint32_t>(a++);
    const uint32_t sem_exp = get_arg_val<uint32_t>(a++);
    const uint32_t sem_go = get_arg_val<uint32_t>(a++);
    const uint32_t xy = a;
    const uint32_t gen = get_common_arg_val<uint32_t>(V_GEN);
    const uint32_t R = rows_r();
    const uint32_t DG = diag_bits();
    const uint32_t M = get_common_arg_val<uint32_t>(V_M);

    constexpr uint32_t ROWS_W = (QR + W - 1) / W;  // top-k rows a worker
    constexpr uint32_t BMB = N * RB;               // bytes a whole bitmap (every owner)
    const uint32_t base_l1 = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t part = base_l1;               // the partial bitmap (P1; every worker the same L1 address)
    const uint32_t full = part + BMB;            // P3: the merged bitmap of every owner
    const uint32_t rank = full + BMB;            // P3: the rank bases of every owner
    const uint32_t ids = rank + BMB;             // the slice's top-k rows
    const uint32_t tmp = ids + ROWS_W * KW * 4;  // P2: every worker's slice of an owner (W x RB)
    const uint32_t r0 = w * ROWS_W;
    const uint32_t r1 = r0 + ROWS_W < QR ? r0 + ROWS_W : QR;
    const uint64_t home_bar = get_noc_addr(hx, hy, sem_bar);
    const uint64_t home_exp = get_noc_addr(hx, hy, sem_exp);

    // ---- P1: the partial bitmap of the slice's ids
    uint32_t* pb = reinterpret_cast<uint32_t*>(part);  // (plain: this core alone writes it; read barriers invalidate)
    for (uint32_t i = 0; i < N * RW; ++i) {
        pb[i] = 0;
    }
    const auto P = TensorAccessor(t_args, pos, KW * 4);
    for (uint32_t r = r0; r < r1; ++r) {
        noc_async_read(P.get_noc_addr(r), ids + (r - r0) * KW * 4, KW * 4);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t* id = reinterpret_cast<uint32_t*>(ids);
    const uint32_t nid = (r1 > r0 ? r1 - r0 : 0) * KW;
    for (uint32_t i = 0; i < ((DG & 1u) ? 0u : nid); ++i) {
        const uint32_t v = id[i];
        if (v == NONE_ID) {
            continue;
        }
        const uint32_t q = div_r(v, R, M);
        const uint32_t l = v - q * R;
        pb[q * RW + (l >> 5)] |= 1u << (l & 31);
    }
    noc_semaphore_inc(home_bar, 1);
    noc_async_atomic_barrier();
    (void)wait_phase(sem_go, gen, 1);

    // ---- P2: owners o = w, w + W, ..: every worker's partial slice ORed; the request page, the rank bases
    const auto S = TensorAccessor(t_args, scr, RB);
    uint32_t* fb = reinterpret_cast<uint32_t*>(full);
    uint32_t* rk = reinterpret_cast<uint32_t*>(rank);
    uint32_t* tb = reinterpret_cast<uint32_t*>(tmp);
    uint32_t count = 0;
    for (uint32_t o = w; o < N; o += W) {
        uint32_t* m = fb + o * RW;  // (the merged slice where P3 wants it)
        for (uint32_t i = 0; i < RW; ++i) {
            m[i] = pb[o * RW + i];
        }
        for (uint32_t u = 0; u < W; ++u) {  // (every other worker's slice of o, behind one barrier)
            if (u == w) {
                continue;
            }
            const uint32_t x = get_arg_val<uint32_t>(xy + (2 * u)), y = get_arg_val<uint32_t>(xy + (2 * u) + 1);
            noc_async_read(get_noc_addr(x, y, part + o * RB), tmp + u * RB, RB);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t u = 0; u < ((DG & 4u) ? 0u : W); ++u) {
            if (u == w) {
                continue;
            }
            const uint32_t* t = tb + u * RW;
            for (uint32_t i = 0; i < RW; ++i) {
                m[i] = m[i] | t[i];
            }
        }
        uint32_t run = o * R;
        uint32_t* rb = rk + o * RW;
        for (uint32_t i = 0; i < RW; ++i) {
            rb[i] = run;
            run += popc(m[i]);
        }
        if (o != me) {
            count += run - o * R;
        }
        noc_async_write(full + o * RB, S.get_noc_addr(N + o), RB);
        noc_async_write(rank + o * RB, S.get_noc_addr(2 * N + o), RB);
    }
    noc_async_write_barrier();
    if (count) {
        noc_semaphore_inc(home_exp, count);
        noc_async_atomic_barrier();
    }
    noc_semaphore_inc(home_bar, 1);
    noc_async_atomic_barrier();
    (void)wait_phase(sem_go, gen, 2);

    // ---- P3: every owner's merged bitmap and rank bases, then the slice's ids remapped in place
    for (uint32_t o = 0; o < N; ++o) {
        if ((o % W) == w) {
            continue;  // (merged here)
        }
        noc_async_read(S.get_noc_addr(N + o), full + o * RB, RB);
        noc_async_read(S.get_noc_addr(2 * N + o), rank + o * RB, RB);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < ((DG & 2u) ? 0u : nid); ++i) {
        const uint32_t v = id[i];
        if (v == NONE_ID) {
            continue;
        }
        const uint32_t q = div_r(v, R, M);
        const uint32_t l = v - q * R;
        const uint32_t wi = q * RW + (l >> 5);
        const uint32_t below = (l & 31) ? (fb[wi] & ((1u << (l & 31)) - 1u)) : 0u;
        id[i] = rk[wi] + popc(below);
    }
    for (uint32_t r = r0; r < r1; ++r) {
        noc_async_write(ids + (r - r0) * KW * 4, P.get_noc_addr(r), KW * 4);
    }
    noc_async_write_barrier();
}
