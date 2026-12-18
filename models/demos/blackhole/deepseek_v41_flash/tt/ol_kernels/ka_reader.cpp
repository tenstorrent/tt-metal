// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_KAPPEND=1: key append of the owner layers' column-sharded slab, reader. One core per user u (the core holding
// the L1 height shard of user u of the key_rows outputs). The 2N steps (slab s = i / N: 0 = k_cache, 1 = k_head; block
// index j = i % N) are the same read-modify-write as the stock paged_update_cache of a bfp8 cache with a [U] int32
// index tensor
// (-1 = skip): read the 4 tiles of the tile row holding the entry, untilize (compute), patch the 256 B row from the key
// row (row 0 of the 4 update tiles in the local L1 shard), tilize (compute), write back (writer), strictly in order
// (done handshake: the next step may read a tile the previous one wrote). CT: 0 cb_cache, 1 cb_ut, 2 cb_ut2, 3 cb_done,
// 4 cb_meta, 5 cb_misc, 6 U, 7 N, 8 TB_C (bfp8 tile bytes), 9 TPU_C (tiles per user of k_cache), 10 TPU_H (of k_head),
// then TensorAccessorArgs(k_cache), (k_head), (idx). Common: k_cache addr, k_head addr, N shard addrs, U x (noc x, noc
// y) of the shard core of user u, 2N idx addrs. Two cores per user: row 0 appends the k_cache, row 1 the k_head (in
// parallel).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_cache = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ut = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ut2 = get_compile_time_arg_val(2);
    constexpr uint32_t cb_done = get_compile_time_arg_val(3);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(4);
    constexpr uint32_t cb_misc = get_compile_time_arg_val(5);
    constexpr uint32_t U = get_compile_time_arg_val(6);
    constexpr uint32_t N = get_compile_time_arg_val(7);
    constexpr uint32_t TB_C = get_compile_time_arg_val(8);
    constexpr uint32_t TPU_C = get_compile_time_arg_val(9);
    constexpr uint32_t TPU_H = get_compile_time_arg_val(10);
    constexpr auto c_args = TensorAccessorArgs<11>();
    constexpr auto h_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto i_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr uint32_t WT = 4, WBYTES = 256;
    const uint32_t u = get_absolute_logical_x();
    const uint32_t s = get_absolute_logical_y();  // slab of this core: row 0 k_cache, row 1 k_head
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), TB_C);
    const auto h_acc = TensorAccessor(h_args, get_common_arg_val<uint32_t>(1), TB_C);
    Noc noc;
    CircularBuffer cache(cb_cache), ut(cb_ut), ut2(cb_ut2), done(cb_done), meta(cb_meta), misc(cb_misc);
    misc.reserve_back(1);
    const uint32_t mb = misc.get_write_ptr();
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mb);
#ifdef KFA_P4
    // DSV41_KF_ATTN_P4: the update tiles are written by the key-rows cores of the same program (keyrows_writer.cpp
    // KFA_P4); each of the KFA_P4_NKR cores counts itself on this semaphore once its writes have landed.
    bool rows_ready = false;
#endif
    for (uint32_t j = 0; j < N; ++j) {
        const uint32_t i = s * N + j;
        if (j > 0) {
            done.wait_front(1);
            done.pop_front(1);
        }
        const auto idx_acc = TensorAccessor(i_args, get_common_arg_val<uint32_t>(2 + N + 2 * U + i), U * 4);
        noc.async_read(idx_acc, misc, U * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
        const uint32_t v = sc[u];
        const bool skip = (v == 0xFFFFFFFFu);
        uint32_t tile_base = u * (s == 0 ? TPU_C : TPU_H);
        uint32_t off = 0;
        if (!skip) {
            tile_base += (v / 32) * WT;
            off = (v % 32) * WBYTES;
        }
        cache.reserve_back(WT);
        for (uint32_t t = 0; t < WT; ++t) {
            if (s == 0) {
                noc.async_read(
                    c_acc, cache, TB_C, {.page_id = tile_base + t, .offset_bytes = 0}, {.offset_bytes = t * TB_C});
            } else {
                noc.async_read(
                    h_acc, cache, TB_C, {.page_id = tile_base + t, .offset_bytes = 0}, {.offset_bytes = t * TB_C});
            }
        }
        noc.async_read_barrier();
        cache.push_back(WT);
        meta.reserve_back(1);
        volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr());
        mp[0] = skip ? 1u : 0u;
        mp[1] = tile_base;
        mp[2] = s;
        meta.push_back(1);
        ut.wait_front(WT);
        if (!skip) {
#ifdef KFA_P4
            if (!rows_ready) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KFA_P4_SEM)), KFA_P4_NKR);
                rows_ready = true;
            }
#endif
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ut.get_read_ptr() + off);
            // key row: row 0 of the 4 bf16 update tiles of (j, u), in the L1 shard of core (u, 0): 8 reads of 32 B
            const uint32_t kb = get_common_arg_val<uint32_t>(2 + j);
            const uint32_t nx = get_common_arg_val<uint32_t>(2 + N + 2 * u);
            const uint32_t ny = get_common_arg_val<uint32_t>(2 + N + 2 * u + 1);
            const uint32_t sb = mb + 64;  // 256 B scratch
            for (uint32_t c = 0; c < WT; ++c) {
                noc_async_read(get_noc_addr(nx, ny, kb + c * 2048), sb + c * 64, 32);
                noc_async_read(get_noc_addr(nx, ny, kb + c * 2048 + 512), sb + c * 64 + 32, 32);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sb);
            for (uint32_t w = 0; w < 64; ++w) {
                dst[w] = sp[w];
            }
        }
        ut2.reserve_back(WT);
        ut2.push_back(WT);
        ut.pop_front(WT);
    }
}
