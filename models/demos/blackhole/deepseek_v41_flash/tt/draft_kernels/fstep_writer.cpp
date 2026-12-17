// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused draft step (DSV41_DRAFTF_CHAIN), writer (BRISC). As mstep_writer.cpp: stream this core's markov-head tiles,
// scan the biased logits (cb_sum) of every user row. The scan keeps both the exact fp32 (max, index) of the stock
// chain (argmax_float32_greater, column order) and the top-32 of the bf16-rounded values (round to nearest even, the
// rounding of ttnn.typecast; ties: the lower index), each candidate one word (key16(bf16) << 16 | 0xFFFF - index, so
// one unsigned compare orders by value then index). Reduction in core order over a two-level tree (groups of G cores,
// group leaders, then core 0), each level a merge of sorted lists; the first maximum is kept because the groups are
// contiguous in core order and merged in order. Core 0 writes the step tile pair [U, 64] fp32: tile 0 face 0 row u
// col 0 = max, tile 1 face 0 = the index as a float (the stock pair tile; every other face-0 element 0), face 1 row u
// of tile 0 / tile 1 = the 32 bf16 values / uint16 indices, best first, two per word (low half first).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include <ttnn/operations/reduction/argmax/device/kernels/argmax_common.hpp>

namespace {
inline uint32_t u32_to_f32_bits(uint32_t v) {
    if (v == 0) {
        return 0;
    }
    uint32_t e = 31 - __builtin_clz(v);
    return ((127 + e) << 23) | ((v << (23 - e)) & 0x7FFFFFu);
}
inline uint32_t key16(uint32_t b) { return (b & 0x8000u) ? ((~b) & 0xFFFFu) : (b | 0x8000u); }
inline uint32_t unkey16(uint32_t k) { return (k & 0x8000u) ? (k & 0x7FFFu) : ((~k) & 0xFFFFu); }

// min-heap of 32 words at h (root = the worst kept candidate)
inline void sift_down(uint32_t* h, uint32_t i) {
    const uint32_t x = h[i];
    while (true) {
        uint32_t c = 2 * i + 1;
        if (c >= 32) {
            break;
        }
        if (c + 1 < 32 && h[c + 1] < h[c]) {
            ++c;
        }
        if (h[c] >= x) {
            break;
        }
        h[i] = h[c];
        i = c;
    }
    h[i] = x;
}

inline void sort_desc(uint32_t* a) {
    for (uint32_t i = 1; i < 32; ++i) {
        const uint32_t x = a[i];
        uint32_t j = i;
        while (j > 0 && a[j - 1] < x) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = x;
    }
}

// block of one core / group: U x [32 sorted candidate words], then U x (max bits, index)
template <uint32_t U>
struct Blk {
    static constexpr uint32_t W = U * 32 + U * 2;  // words
};

// merge n blocks (word pointers, in core order) into out: per user the best 32 of the sorted lists; argmax first max
template <uint32_t U>
inline void merge_blocks(uint32_t* const* src, uint32_t n, uint32_t* out) {
    for (uint32_t u = 0; u < U; ++u) {
        uint32_t hd[32];
        uint32_t hv[32];
        for (uint32_t k = 0; k < n; ++k) {
            hd[k] = 0;
            hv[k] = src[k][u * 32];
        }
        for (uint32_t o = 0; o < 32; ++o) {
            uint32_t b = 0;
            for (uint32_t k = 1; k < n; ++k) {
                if (hv[k] > hv[b]) {
                    b = k;
                }
            }
            out[u * 32 + o] = hv[b];
            const uint32_t nh = ++hd[b];
            hv[b] = nh < 32 ? src[b][u * 32 + nh] : 0u;
        }
        uint32_t bv = NEG_INF_FLOAT32, bi = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t pv = src[k][U * 32 + 2 * u];
            if (argmax_float32_greater(pv, bv)) {
                bv = pv;
                bi = src[k][U * 32 + 2 * u + 1];
            }
        }
        out[U * 32 + 2 * u] = bv;
        out[U * 32 + 2 * u + 1] = bi;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(2);  // (G + NG + 1) blocks
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);   // 8192 B: the two output tiles
    constexpr uint32_t U = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t NTILES = get_compile_time_arg_val(6);
    constexpr uint32_t KT = get_compile_time_arg_val(7);
    constexpr uint32_t TRID = get_compile_time_arg_val(8);
    constexpr uint32_t G = get_compile_time_arg_val(9);    // cores per group
    constexpr uint32_t NG = get_compile_time_arg_val(10);  // groups
    constexpr auto w_args = TensorAccessorArgs<11>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    static_assert(U >= 1 && U <= 16 && G <= 32 && NG <= 32);
    constexpr uint32_t BB = ((Blk<U>::W * 4 + 63) / 64) * 64;  // (NoC copies: 64 B aligned slots)
    // part CB: slot 0 = own scan block, slots 1 .. G = the group's members (leader), slots G + 1 .. G + NG = the
    // group results (core 0), slot G + NG + 1 = this leader's merged group block
    constexpr uint32_t S_MEM = 1, S_GRP = G + 1, S_OWN_G = G + NG + 1;

    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t lead_x = get_arg_val<uint32_t>(3);  // this core's group leader
    const uint32_t lead_y = get_arg_val<uint32_t>(4);
    const uint32_t root_x = get_arg_val<uint32_t>(5);  // core 0
    const uint32_t root_y = get_arg_val<uint32_t>(6);
    const uint32_t gsize = get_arg_val<uint32_t>(7);  // members of this core's group (leader only)

    Noc noc;
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1), 4096);
    experimental::CB cbw(cb_w), cbsum(cb_sum), cbpart(cb_part), cbout(cb_out);

    // 1. head tiles
    cbw.reserve_back(nt * KT);
    const uint32_t wbase = cbw.get_write_ptr();
    for (uint32_t n = 0; n < nt; ++n) {
        if constexpr (TRID) {
            noc_async_read_set_trid(1 + (n & 7));
        }
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read(w_acc.get_noc_addr(k * NTILES + n0 + n), wbase + (n * KT + k) * 2048, 2048);
        }
        if constexpr (TRID) {
            if (n >= 7) {
                noc_async_read_barrier_with_trid(1 + ((n - 7) & 7));
                cbw.push_back(KT);
            }
        }
    }
    if constexpr (TRID) {
        const uint32_t first = nt > 7 ? nt - 7 : 0;
        for (uint32_t n = first; n < nt; ++n) {
            noc_async_read_barrier_with_trid(1 + (n & 7));
            cbw.push_back(KT);
        }
        noc_async_read_set_trid(0);
    } else {
        noc_async_read_barrier();
        cbw.push_back(nt * KT);
    }

    cbpart.reserve_back(1);
    const uint32_t part_base = cbpart.get_write_ptr();
    auto slot = [&](uint32_t s) { return reinterpret_cast<uint32_t*>(part_base + s * BB); };
    uint32_t* own = slot(0);

    // 2. scan
    uint32_t max_val[U], max_idx[U], cnt[U];
    uint32_t heap[U][32];  // (local memory: the scan's inner loop)
    for (uint32_t u = 0; u < U; ++u) {
        max_val[u] = NEG_INF_FLOAT32;
        max_idx[u] = 0;
        cnt[u] = 0;
    }
    for (uint32_t n = 0; n < nt; ++n) {
        cbsum.wait_front(1);
        volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsum.get_read_ptr());
        const uint32_t col0 = (n0 + n) * 32;
        for (uint32_t u = 0; u < U; ++u) {
            uint32_t* hp = heap[u];
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* row = v + h * 256 + u * 16;
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t x = row[j];
                    const uint32_t id = col0 + h * 16 + j;
                    if (argmax_float32_greater(x, max_val[u])) {
                        max_val[u] = x;
                        max_idx[u] = id;
                    }
                    const uint32_t b16 = (x + 0x7FFFu + ((x >> 16) & 1u)) >> 16;
                    const uint32_t e = (key16(b16) << 16) | (0xFFFFu - id);
                    if (cnt[u] < 32) {
                        hp[cnt[u]++] = e;
                        if (cnt[u] == 32) {
                            for (int32_t i = 15; i >= 0; --i) {
                                sift_down(hp, (uint32_t)i);
                            }
                        }
                    } else if (e > hp[0]) {
                        hp[0] = e;
                        sift_down(hp, 0);
                    }
                }
            }
        }
        cbsum.pop_front(1);
    }
    for (uint32_t u = 0; u < U; ++u) {
        uint32_t* hp = heap[u];
        for (uint32_t i = cnt[u]; i < 32; ++i) {
            hp[i] = 0;  // (fewer than 32 columns on this core: empty entries sort last)
        }
        sort_desc(hp);
        for (uint32_t i = 0; i < 32; ++i) {
            own[u * 32 + i] = hp[i];
        }
        own[U * 32 + 2 * u] = max_val[u];
        own[U * 32 + 2 * u + 1] = max_idx[u];
    }

    // 3. tree: members -> leader (slot 1 + c - leader), leaders -> core 0 (slot G + 1 + group)
    const uint32_t sem0_addr = get_semaphore(0);
    const uint32_t sem1_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);
    const uint32_t g = c / G, lc = c % G;
    if (lc != 0) {
        noc_async_write(part_base, get_noc_addr(lead_x, lead_y, part_base + (S_MEM + lc) * BB), BB);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(lead_x, lead_y, sem0_addr), 1);
        noc_async_atomic_barrier();
        return;
    }
    uint32_t* gblk = own;
    if (gsize > 1) {
        noc_semaphore_wait(sem0, gsize - 1);
        *sem0 = 0;
        uint32_t* src[32];
        src[0] = own;
        for (uint32_t k = 1; k < gsize; ++k) {
            src[k] = slot(S_MEM + k);
        }
        gblk = slot(S_OWN_G);
        merge_blocks<U>(src, gsize, gblk);
    }
    if (c != 0) {
        noc_async_write(
            reinterpret_cast<uint32_t>(gblk), get_noc_addr(root_x, root_y, part_base + (S_GRP + g) * BB), BB);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_x, root_y, sem1_addr), 1);
        noc_async_atomic_barrier();
        return;
    }
    uint32_t* fin = gblk;
    uint32_t fbuf_slot = S_MEM;  // (core 0's member slots are free again once its group merge is done)
    if constexpr (NG > 1) {
        noc_semaphore_wait(sem1, NG - 1);
        *sem1 = 0;
        uint32_t* src[32];
        src[0] = gblk;
        for (uint32_t k = 1; k < NG; ++k) {
            src[k] = slot(S_GRP + k);
        }
        fin = slot(fbuf_slot);
        merge_blocks<U>(src, NG, fin);
    }

    // 4. core 0: the step tile pair
    cbout.reserve_back(1);
    const uint32_t out_base = cbout.get_write_ptr();
    noc.async_write_zeros(cbout, 8192, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_base);
    for (uint32_t u = 0; u < U; ++u) {
        o[u * 16] = fin[U * 32 + 2 * u];
        o[1024 + u * 16] = u32_to_f32_bits(fin[U * 32 + 2 * u + 1]);
        for (uint32_t w = 0; w < 16; ++w) {
            const uint32_t a = fin[u * 32 + 2 * w], b = fin[u * 32 + 2 * w + 1];
            o[256 + u * 16 + w] = unkey16(a >> 16) | (unkey16(b >> 16) << 16);
            o[1024 + 256 + u * 16 + w] = (0xFFFFu - (a & 0xFFFFu)) | ((0xFFFFu - (b & 0xFFFFu)) << 16);
        }
    }
    noc.async_write(cbout, o_acc, 4096, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(cbout, o_acc, 4096, {.offset_bytes = 4096}, {.page_id = 1, .offset_bytes = 0});
    noc.async_write_barrier();
}
