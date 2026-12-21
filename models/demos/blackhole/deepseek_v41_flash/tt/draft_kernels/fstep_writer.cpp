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
#include "fstep_common.hpp"

namespace {
inline uint32_t u32_to_f32_bits(uint32_t v) {
    if (v == 0) {
        return 0;
    }
    uint32_t e = 31 - __builtin_clz(v);
    return ((127 + e) << 23) | ((v << (23 - e)) & 0x7FFFFFu);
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
    constexpr uint32_t DBG =
        get_compile_time_arg_val(11);  // timing breakdown only: 2 = no candidates in the scan, 4 = argmax-only merges
    constexpr auto w_args = TensorAccessorArgs<12>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    static_assert(U >= 1 && U <= 16 && G <= 32 && NG <= 32);
    constexpr uint32_t BB = ((U * 34 * 4 + 63) / 64) * 64;  // (NoC copies: 64 B aligned slots)
    // part CB: slot 0 = own scan block, slots 1 .. G = the group's members (leader), slots G + 1 .. G + NG = the
    // group results (core 0), slot G + NG + 1 = this leader's merged group block
    // slot G + NG + 2 / G + NG + 3 = this core's two half scans (writer: the first half of its column tiles, reader:
    // the second)
    constexpr uint32_t S_MEM = 1, S_GRP = G + 1, S_OWN_G = G + NG + 1, S_WR = G + NG + 2, S_RD = G + NG + 3;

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
    auto merge = [&](const uint32_t* const* src, uint32_t n, uint32_t* out) {
        if constexpr (DBG & 4) {  // (timing breakdown: argmax only)
            for (uint32_t u = 0; u < U; ++u) {
                uint32_t mv = NEG_INF_FLOAT32, mi = 0;
                for (uint32_t k = 0; k < n; ++k) {
                    if (argmax_float32_greater(src[k][U * 32 + 2 * u], mv)) {
                        mv = src[k][U * 32 + 2 * u];
                        mi = src[k][U * 32 + 2 * u + 1];
                    }
                }
                out[U * 32 + 2 * u] = mv;
                out[U * 32 + 2 * u + 1] = mi;
            }
        } else {
            fstep::merge_blocks<U>(src, n, out);
        }
    };
    auto merge2 = [&](const uint32_t* const* src, uint32_t* out) { merge(src, 2, out); };

    // 2. scan of the first half of the column tiles (the reader scans the rest; cb_sum holds all nt tiles, nothing is
    // popped)
    const uint32_t half = nt - nt / 2;
    {
        fstep::Scan<U> sc;
        sc.init();
        const uint32_t base = cbsum.get_read_ptr();
        for (uint32_t n = 0; n < half; ++n) {
            cbsum.wait_front(n + 1);
            sc.template tile<DBG>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + n * 4096), (n0 + n) * 32);
        }
        sc.finish(slot(S_WR));
    }
    {
        volatile tt_l1_ptr uint32_t* sem3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
        noc_semaphore_wait(sem3, 1);
        invalidate_l1_cache();
        const uint32_t* hs[2] = {slot(S_WR), slot(S_RD)};
        merge2(hs, own);
    }

#ifdef FS_ROOTS
    // DSV41_RFL_FSTEP_ROOTS (default off): one merge level per user instead of the two-level tree. Core u < U is the
    // root of user u: every core sends its user-u sub-block (32 keys + (max, index)) to slot c of root u's receive
    // area, root u merges the C sorted lists (the top 32 of distinct keys and their order are unique, so any exact
    // merge gives the tree's list) and takes the argmax over the C partials in core order (first maximum, as the tree:
    // groups are contiguous in core order); it writes its user's rows of the step tile pair, core 0 the zero bytes of
    // the other rows.
    {
        constexpr uint32_t UB = 144;                 // 34 words, 16 B aligned
        constexpr uint32_t RS0 = (G + NG + 4) * BB;  // receive area: C sub-blocks of UB bytes
        static_assert(U * UB <= BB, "staging of the U sub-blocks in one slot");
        uint32_t* stg = slot(S_OWN_G);  // (unused in this mode)
        for (uint32_t u = 0; u < U; ++u) {
            for (uint32_t k = 0; k < 32; ++k) {
                stg[u * 36 + k] = own[u * 32 + k];
            }
            stg[u * 36 + 32] = own[U * 32 + 2 * u];
            stg[u * 36 + 33] = own[U * 32 + 2 * u + 1];
            stg[u * 36 + 34] = 0;
            stg[u * 36 + 35] = 0;
        }
        const uint32_t sem0_addr_r = get_semaphore(0);
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t rx = get_arg_val<uint32_t>(8 + 2 * u), ry = get_arg_val<uint32_t>(9 + 2 * u);
            noc_async_write(
                reinterpret_cast<uint32_t>(stg) + u * UB, get_noc_addr(rx, ry, part_base + RS0 + c * UB), UB);
        }
        noc_async_write_barrier();
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t rx = get_arg_val<uint32_t>(8 + 2 * u), ry = get_arg_val<uint32_t>(9 + 2 * u);
            noc_semaphore_inc(get_noc_addr(rx, ry, sem0_addr_r), 1);
        }
        noc_async_atomic_barrier();
        if (c >= U) {
            return;
        }
        volatile tt_l1_ptr uint32_t* sem0r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr_r);
        noc_semaphore_wait(sem0r, C);
        *sem0r = 0;
        invalidate_l1_cache();
        const uint32_t* blk = reinterpret_cast<const uint32_t*>(part_base + RS0);
        // (block k of the receive area: words k * 36 .. k * 36 + 33)
        uint32_t fin[34];
        if constexpr ((DBG & 4) == 0) {
            // max-heap of the C list heads (C <= 128): 32 pops
            uint8_t hk[128];
            uint8_t hp[128];  // read position in list k
            uint32_t n = C;
            auto key = [&](uint32_t k) -> uint32_t { return hp[k] < 32 ? blk[k * 36 + hp[k]] : 0u; };
            auto sift = [&](uint32_t i) {
                const uint8_t x = hk[i];
                const uint32_t xv = key(x);
                while (true) {
                    uint32_t ch = 2 * i + 1;
                    if (ch >= n) {
                        break;
                    }
                    if (ch + 1 < n && key(hk[ch + 1]) > key(hk[ch])) {
                        ++ch;
                    }
                    if (key(hk[ch]) <= xv) {
                        break;
                    }
                    hk[i] = hk[ch];
                    i = ch;
                }
                hk[i] = x;
            };
            for (uint32_t k = 0; k < C; ++k) {
                hk[k] = (uint8_t)k;
                hp[k] = 0;
            }
            for (int32_t i = (int32_t)C / 2 - 1; i >= 0; --i) {
                sift((uint32_t)i);
            }
            for (uint32_t o = 0; o < 32; ++o) {
                const uint8_t top = hk[0];
                fin[o] = key(top);  // (equal heads are only the empty word 0: the same output word)
                ++hp[top];
                sift(0);
            }
        } else {
            for (uint32_t o = 0; o < 32; ++o) {
                fin[o] = 0;
            }
        }
        uint32_t mv = NEG_INF_FLOAT32, mi = 0;
        for (uint32_t k = 0; k < C; ++k) {
            const uint32_t pv = blk[k * 36 + 32];
            if (argmax_float32_greater(pv, mv)) {
                mv = pv;
                mi = blk[k * 36 + 33];
            }
        }
        fin[32] = mv;
        fin[33] = mi;
        // rows of user c: page p face 0 row c (64 B at 64 c), face 1 row c (64 B at 1024 + 64 c)
        cbout.reserve_back(1);
        const uint32_t out_base = cbout.get_write_ptr();
        noc.async_write_zeros(cbout, 8192, {.offset_bytes = 0});
        noc.write_zeros_l1_barrier();
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_base);
        const uint32_t u = c;
        o[u * 16] = fin[32];
        o[1024 + u * 16] = u32_to_f32_bits(fin[33]);
        for (uint32_t w = 0; w < 16; ++w) {
            const uint32_t a = fin[2 * w], b = fin[2 * w + 1];
            o[256 + u * 16 + w] = fstep::unkey16(a >> 16) | (fstep::unkey16(b >> 16) << 16);
            o[1024 + 256 + u * 16 + w] = (0xFFFFu - (a & 0xFFFFu)) | ((0xFFFFu - (b & 0xFFFFu)) << 16);
        }
        for (uint32_t pg = 0; pg < 2; ++pg) {
            noc.async_write(
                cbout, o_acc, 64, {.offset_bytes = pg * 4096 + u * 64}, {.page_id = pg, .offset_bytes = u * 64});
            noc.async_write(
                cbout,
                o_acc,
                64,
                {.offset_bytes = pg * 4096 + 1024 + u * 64},
                {.page_id = pg, .offset_bytes = 1024 + u * 64});
            if (c == 0) {
                // the other rows (all zero): face 0 / 1 rows U .. 31 and faces 2 / 3
                noc.async_write(
                    cbout,
                    o_acc,
                    1024 - U * 64,
                    {.offset_bytes = pg * 4096 + U * 64},
                    {.page_id = pg, .offset_bytes = U * 64});
                noc.async_write(
                    cbout,
                    o_acc,
                    1024 - U * 64,
                    {.offset_bytes = pg * 4096 + 1024 + U * 64},
                    {.page_id = pg, .offset_bytes = 1024 + U * 64});
                noc.async_write(
                    cbout, o_acc, 2048, {.offset_bytes = pg * 4096 + 2048}, {.page_id = pg, .offset_bytes = 2048});
            }
        }
        noc.async_write_barrier();
        return;
    }
#endif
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
        const uint32_t* src[32];
        src[0] = own;
        for (uint32_t k = 1; k < gsize; ++k) {
            src[k] = slot(S_MEM + k);
        }
        gblk = slot(S_OWN_G);
        merge(src, gsize, gblk);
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
        const uint32_t* src[32];
        src[0] = gblk;
        for (uint32_t k = 1; k < NG; ++k) {
            src[k] = slot(S_GRP + k);
        }
        fin = slot(fbuf_slot);
        merge(src, NG, fin);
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
            o[256 + u * 16 + w] = fstep::unkey16(a >> 16) | (fstep::unkey16(b >> 16) << 16);
            o[1024 + 256 + u * 16 + w] = (0xFFFFu - (a & 0xFFFFu)) | ((0xFFFFu - (b & 0xFFFFu)) << 16);
        }
    }
    noc.async_write(cbout, o_acc, 4096, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(cbout, o_acc, 4096, {.offset_bytes = 4096}, {.page_id = 1, .offset_bytes = 0});
    noc.async_write_barrier();
}
