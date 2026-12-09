// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_IDX_SELASC (tt/idx_select.py): top-K entry ids of every score row, ASCENDING, in one program (replaces
// topk_large_indices + the ascending id sort). NOT bit-exact with them: entries tied with the K-th score are taken
// lowest index first (topk_large_indices keeps a set that follows no index rule).
// Row r is split over P cores (core p: entries [p * M, p * M + cnt)); core 0 of the row is its leader.
//   pass A: 256-bin histogram of the high byte of the order key of every valid entry (bits != NEG) -> leader
//   leader: bin h of the K-th key, broadcast
//   pass B: entries above bin h -> list D (ids), entries in bin h -> list C (id << 8 | low byte) + 256-bin histogram
//           of their low byte -> leader (with |D|)
//   leader: low byte l of the K-th key, per core: ties to take (lowest index first over the cores) and output offset
//   pass C: merge D and C in index order (D always, C if low byte > l, or == l within the tie quota) -> leader's row
//   leader: row -> out page r, 0xFFFFFFFF after the valid entries when a row has fewer than K.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "ttnn/operations/transformer/sdpa/device/kernels/dataflow/metadata_scalar_read.hpp"

void kernel_main() {
    DeviceZoneScopedN("SEL");
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t NS = get_compile_time_arg_val(1);   // entries per row
    constexpr uint32_t M = get_compile_time_arg_val(2);    // entries per core (multiple of 32)
    constexpr uint32_t P = get_compile_time_arg_val(3);    // cores per row
    constexpr uint32_t NEG = get_compile_time_arg_val(4);  // bf16 bits of the mask value (entry not valid)
    constexpr uint32_t cb_s = get_compile_time_arg_val(5);
    constexpr auto s_args = TensorAccessorArgs<6>();
    constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    // HAS_V: the rows are live up to the valid length (u32 scalar of a device tensor, the batch maximum the score
    // kernel wrote up to); entries beyond it are stale and never read
    constexpr uint32_t HAS_V = get_compile_time_arg_val(o_args.next_compile_time_args_offset());
    constexpr auto v_args = TensorAccessorArgs<o_args.next_compile_time_args_offset() + 1>();
    // scratch layout (bytes, 16-aligned): scores | H | H2 (+|D|) | D | C | mailbox | emit staging | leader: H1s, H2s,
    // row
    constexpr uint32_t O_H = (M * 2 + 63) / 64 * 64;
    constexpr uint32_t O_H2 = O_H + 1024;
    constexpr uint32_t O_D = O_H2 + 1040;
    constexpr uint32_t O_C = O_D + K * 4;
    constexpr uint32_t O_MB = O_C + M * 4;
    constexpr uint32_t O_E =
        O_MB + 64;  // mailbox words: 0 hstar | 4..6 lstar, take, off (from the leader) | 8..11 leader's own
    constexpr uint32_t O_H1S = O_E + K * 4 + 16;
    constexpr uint32_t O_H2S = O_H1S + P * 1024;
    constexpr uint32_t O_ROW = O_H2S + P * 1040;
    constexpr uint32_t O_V =
        (O_ROW + K * 4 + 63) / 64 * 64;  // 256 B: valid-length read (64 B aligned like the DRAM source)

    const uint32_t r = get_arg_val<uint32_t>(0);
    const uint32_t p = get_arg_val<uint32_t>(1);
    const uint32_t lx = get_arg_val<uint32_t>(2), ly = get_arg_val<uint32_t>(3);
    // leader: args 4.. = phys x, y of the P cores of the row
    const uint32_t s_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);
    const auto s_acc = TensorAccessor(s_args, s_addr, NS * 2);
    const auto o_acc = TensorAccessor(o_args, o_addr, K * 4);
    const uint32_t base = get_write_ptr(cb_s);
    const uint32_t sem_h1 = get_semaphore(0), sem_b1 = get_semaphore(1), sem_h2 = get_semaphore(2),
                   sem_b2 = get_semaphore(3), sem_e = get_semaphore(4);
    uint32_t lim = NS;
    if constexpr (HAS_V) {
        Noc noc;
        const uint32_t v =
            trace_metadata::read_metadata_scalar_u32(noc, v_args, get_common_arg_val<uint32_t>(2), base + O_V);
        lim = v < NS ? v : NS;
    }
    uint32_t mrt = (lim + P - 1) / P;  // entries per core of this call (<= M)
    mrt = (mrt + 31) / 32 * 32;
    const uint32_t i0 = p * mrt;
    const uint32_t cnt = lim > i0 ? ((lim - i0) < mrt ? (lim - i0) : mrt) : 0;
    if (cnt) {
        uint32_t rb = (cnt * 2 + 63) / 64 * 64;  // whole 64 B (the row is NS * 2 bytes, a multiple of 64)
        if (rb > (NS - i0) * 2) {
            rb = (NS - i0) * 2;
        }
        noc_async_read(s_acc.get_noc_addr(r, i0 * 2), base, rb);
    }
    uint32_t* __restrict__ const H = reinterpret_cast<uint32_t*>(base + O_H);
    uint32_t* __restrict__ const H2 = reinterpret_cast<uint32_t*>(base + O_H2);
    for (uint32_t b = 0; b < 256; ++b) {
        H[b] = 0;
        H2[b] = 0;
    }
    {
        DeviceZoneScopedN("SEL_RD");
        noc_async_read_barrier();
    }
    asm volatile("" ::: "memory");
    const uint16_t* __restrict__ const S = reinterpret_cast<const uint16_t*>(base);
    auto key = [](uint32_t b) -> uint32_t { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u); };

    // pass A
    {
        DeviceZoneScopedN("SEL_A");
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t b = S[i];
            if (b != NEG) {
                H[key(b) >> 8]++;
            }
        }
    }
    asm volatile("" ::: "memory");
    const bool lead = (p == 0);
    const uint64_t lnoc = get_noc_addr(lx, ly, 0);
    {
        DeviceZoneScopedN("SEL_H1");
        if (lead) {
            uint32_t* d = reinterpret_cast<uint32_t*>(base + O_H1S);
            for (uint32_t b = 0; b < 256; ++b) {
                d[b] = H[b];
            }
        } else {
            noc_async_write(base + O_H, lnoc | (base + O_H1S + p * 1024), 1024);
            noc_async_write_barrier();
            noc_semaphore_inc(lnoc | sem_h1, 1);
        }
    }
    volatile tt_l1_ptr uint32_t* mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + O_MB);
    {
        DeviceZoneScopedN("SEL_S1");
        if (lead) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_h1), P - 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_h1) = 0;
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            const uint32_t* hs = reinterpret_cast<const uint32_t*>(base + O_H1S);
            uint32_t acc = 0, hstar = 0;
            for (int32_t b = 255; b >= 0; --b) {
                uint32_t t = 0;
                for (uint32_t c = 0; c < P; ++c) {
                    t += hs[c * 256 + b];
                }
                if (acc + t >= K) {
                    hstar = b;
                    break;
                }
                acc += t;
            }
            mb[0] = hstar;
            for (uint32_t c = 1; c < P; ++c) {
                const uint64_t dn = get_noc_addr(get_arg_val<uint32_t>(4 + 2 * c), get_arg_val<uint32_t>(5 + 2 * c), 0);
                noc_async_write(base + O_MB, dn | (base + O_MB), 16);
            }
            noc_async_write_barrier();
            for (uint32_t c = 1; c < P; ++c) {
                const uint64_t dn = get_noc_addr(get_arg_val<uint32_t>(4 + 2 * c), get_arg_val<uint32_t>(5 + 2 * c), 0);
                noc_semaphore_inc(dn | sem_b1, 1);
            }
        } else {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_b1), 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_b1) = 0;
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
        }
    }
    const uint32_t hstar = mb[0];

    // pass B
    uint32_t* __restrict__ const D = reinterpret_cast<uint32_t*>(base + O_D);
    uint32_t* __restrict__ const C = reinterpret_cast<uint32_t*>(base + O_C);
    uint32_t nd = 0, nc = 0;
    asm volatile("" ::: "memory");
    {
        DeviceZoneScopedN("SEL_B");
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t b = S[i];
            if (b == NEG) {
                continue;
            }
            const uint32_t u = key(b);
            const uint32_t hi = u >> 8;
            if (hi > hstar) {
                D[nd++] = i0 + i;
            } else if (hi == hstar) {
                C[nc++] = ((i0 + i) << 8) | (u & 0xFFu);
                H2[u & 0xFFu]++;
            }
        }
    }
    H2[256] = nd;
    asm volatile("" ::: "memory");
    {
        DeviceZoneScopedN("SEL_H2");
        if (lead) {
            uint32_t* d = reinterpret_cast<uint32_t*>(base + O_H2S);
            for (uint32_t b = 0; b < 257; ++b) {
                d[b] = H2[b];
            }
        } else {
            noc_async_write(base + O_H2, lnoc | (base + O_H2S + p * 1040), 1040);
            noc_async_write_barrier();
            noc_semaphore_inc(lnoc | sem_h2, 1);
        }
    }
    {
        DeviceZoneScopedN("SEL_S2");
        if (lead) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_h2), P - 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_h2) = 0;
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            const uint32_t* hs = reinterpret_cast<const uint32_t*>(base + O_H2S);
            uint32_t above = 0;
            for (uint32_t c = 0; c < P; ++c) {
                above += hs[c * 260 + 256];
            }
            // low byte of the K-th key; a row with fewer than K valid entries takes all of them (lstar 0, every tie)
            uint32_t acc = above, lstar = 0, eq_left = 0;
            bool found = false;
            for (int32_t l = 255; l >= 0; --l) {
                uint32_t t = 0;
                for (uint32_t c = 0; c < P; ++c) {
                    t += hs[c * 260 + l];
                }
                if (acc + t >= K) {
                    lstar = l;
                    eq_left = K - acc;
                    found = true;
                    break;
                }
                acc += t;
            }
            if (!found) {
                eq_left = 0xFFFFFFFFu;
            }
            uint32_t off = 0;
            uint32_t* lmb = reinterpret_cast<uint32_t*>(base + O_MB + 16);
            for (uint32_t c = 0; c < P; ++c) {
                uint32_t gt = hs[c * 260 + 256];
                for (uint32_t l = lstar + 1; l < 256; ++l) {
                    gt += hs[c * 260 + l];
                }
                const uint32_t eq = hs[c * 260 + lstar];
                const uint32_t take = eq < eq_left ? eq : eq_left;
                if (eq_left != 0xFFFFFFFFu) {
                    eq_left -= take;
                }
                if (c == 0) {
                    mb[8] = lstar;
                    mb[9] = take;
                    mb[10] = off;
                } else {
                    lmb[0] = lstar;
                    lmb[1] = take;
                    lmb[2] = off;
                    asm volatile("" ::: "memory");
                    const uint64_t dn =
                        get_noc_addr(get_arg_val<uint32_t>(4 + 2 * c), get_arg_val<uint32_t>(5 + 2 * c), 0);
                    noc_async_write(base + O_MB + 16, dn | (base + O_MB + 16), 16);
                    noc_async_write_barrier();
                    noc_semaphore_inc(dn | sem_b2, 1);
                }
                off += gt + take;
            }
            mb[11] = off;  // ids in the row (K, or fewer valid entries)
        } else {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_b2), 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_b2) = 0;
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
        }
    }
    const uint32_t lstar = lead ? mb[8] : mb[4], take = lead ? mb[9] : mb[5], off = lead ? mb[10] : mb[6];

    // pass C: merge D and C by id, emit at the leader's row + off (same 16 B phase on both sides)
    uint32_t* __restrict__ const E = reinterpret_cast<uint32_t*>(base + O_E) + (off & 3u);
    uint32_t ne = 0, a = 0, c2 = 0, taken = 0;
    asm volatile("" ::: "memory");
    {
        DeviceZoneScopedN("SEL_C");
        while (a < nd || c2 < nc) {
            const uint32_t idd = a < nd ? D[a] : 0xFFFFFFFFu;
            const uint32_t cv = c2 < nc ? C[c2] : 0xFFFFFFFFu;
            const uint32_t idc = cv >> 8;
            if (idd < idc) {
                E[ne++] = idd;
                ++a;
            } else {
                const uint32_t lo = cv & 0xFFu;
                if (lo > lstar || (lo == lstar && taken < take)) {
                    E[ne++] = idc;
                    taken += (lo == lstar);
                }
                ++c2;
            }
        }
    }
    asm volatile("" ::: "memory");
    const uint32_t row = base + O_ROW;
    {
        DeviceZoneScopedN("SEL_E");
        if (lead) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(row) + off;
            for (uint32_t i = 0; i < ne; ++i) {
                dst[i] = E[i];
            }
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_e), P - 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_e) = 0;
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            uint32_t* rw = reinterpret_cast<uint32_t*>(row);
            for (uint32_t i = mb[11]; i < K; ++i) {
                rw[i] = 0xFFFFFFFFu;
            }
            asm volatile("" ::: "memory");
            noc_async_write(row, o_acc.get_noc_addr(r), K * 4);
            noc_async_write_barrier();
        } else {
            if (ne) {
                noc_async_write(reinterpret_cast<uint32_t>(E), lnoc | (row + off * 4), ne * 4);
                noc_async_write_barrier();
            }
            noc_semaphore_inc(lnoc | sem_e, 1);
            noc_async_atomic_barrier();
        }
    }
}
