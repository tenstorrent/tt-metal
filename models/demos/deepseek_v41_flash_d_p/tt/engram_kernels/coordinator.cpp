// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common.hpp"

constexpr uint32_t W = get_compile_time_arg_val(0);  // ids a mesh row (a page of the ids tensors)
constexpr uint32_t SP = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t VOCAB = get_compile_time_arg_val(3);
constexpr uint32_t NCHIPS = get_compile_time_arg_val(4);
constexpr auto in_args = TensorAccessorArgs<5>();
constexpr auto all_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
constexpr auto emb_args = TensorAccessorArgs<all_args.next_compile_time_args_offset()>();
constexpr auto st_args = TensorAccessorArgs<emb_args.next_compile_time_args_offset()>();
constexpr auto tl_args = TensorAccessorArgs<st_args.next_compile_time_args_offset()>();

void kernel_main() {
    size_t a = 0;
    const uint32_t start = get_arg_val<uint32_t>(a++);
    const uint32_t valid = get_arg_val<uint32_t>(a++);
    const uint32_t ids_in = get_arg_val<uint32_t>(a++);
    const uint32_t ids_all = get_arg_val<uint32_t>(a++);
    const uint32_t emb = get_arg_val<uint32_t>(a++);
    const uint32_t status = get_arg_val<uint32_t>(a++);
    const uint32_t tailp = get_arg_val<uint32_t>(a++);     // the slot's explicit tail [flag, c0, c1, c2]
    const uint32_t my_r = get_arg_val<uint32_t>(a++);      // mesh row
    const uint32_t ids_sem = get_arg_val<uint32_t>(a++);   // global: column peers' ids arrived
    const uint32_t rows_sem = get_arg_val<uint32_t>(a++);  // global: rows of my tokens arrived
    const uint32_t go_sem = get_arg_val<uint32_t>(a++);    // local semaphore id on hash / convert cores
    const uint32_t n_hash = get_arg_val<uint32_t>(a++);
    const size_t hash_xy = a;
    a += n_hash;
    const uint32_t n_conv = get_arg_val<uint32_t>(a++);
    const size_t conv_xy = a;
    a += n_conv;
    const auto IN = TensorAccessor(in_args, ids_in, W * 4);
    const auto ALL = TensorAccessor(all_args, ids_all, W * 4);
    const auto EMB = TensorAccessor(emb_args, emb, W * 4);
    const auto ST = TensorAccessor(st_args, status, 64);
    cb_reserve_back(1, 1);
    const uint32_t buf = (get_write_ptr(1) + 63) & ~63u;  // S ids, 64 B status, W ids out
    const uint32_t stat = buf + S * 4;
    volatile tt_l1_ptr uint32_t* sv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stat);
    for (uint32_t i = 0; i < 16; ++i) {
        sv[i] = 0;
    }
    // my mesh row's ids -> ids_all page my_r (the peers' land there through the fabric)
    noc_async_read(IN.get_noc_addr(0), buf, W * 4);
    noc_async_read_barrier();
    noc_async_write(buf, ALL.get_noc_addr(my_r), W * 4);
    noc_async_write_barrier();
    const uint64_t ids_noc = get_noc_addr(ids_sem);
    if (SP > 1) {
        if (!wait_min(ids_sem, SP - 1)) {
            sv[0] = 1;
        } else {
            noc_semaphore_inc(ids_noc, 0u - (SP - 1));
            noc_async_atomic_barrier();
        }
    }
    const uint32_t go = get_semaphore(go_sem);
    for (uint32_t i = 0; i < n_hash; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(hash_xy + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    // natural-order ids of my mesh row for the embedding (positions >= valid: the clamped pad, VOCAB - 1)
    for (uint32_t r = 0; r < SP; ++r) {
        noc_async_read(ALL.get_noc_addr(r), buf + r * W * 4, W * 4);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    const uint32_t out = buf + S * 4 + 64;
    volatile tt_l1_ptr uint32_t* ov = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    for (uint32_t j = 0; j < W; ++j) {
        const uint32_t d = my_r * W + j;
        uint32_t id = d < valid ? ids[server_index<W, SP, S>(d, start)] : VOCAB - 1;
        ov[j] = id < VOCAB ? id : VOCAB - 1;
    }
    noc_async_write(out, EMB.get_noc_addr(0), W * 4);
    a = conv_xy + n_conv;
    const uint32_t req_sem = get_arg_val<uint32_t>(a++);
    const uint32_t senders = get_arg_val<uint32_t>(a++);
    if (wait_min(req_sem, NCHIPS)) {
        noc_semaphore_inc(get_noc_addr(req_sem), 0u - NCHIPS);
        noc_async_atomic_barrier();
    } else {
        sv[4] = 1;
    }
    for (uint32_t i = 0; i < senders; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(a++);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
    }
    noc_async_atomic_barrier();
    // First wave uses its own counter. Fast second-wave sources cannot satisfy it.
    const uint32_t early_sem = get_arg_val<uint32_t>(a++);
    if (wait_min(early_sem, NCHIPS)) {
        noc_semaphore_inc(get_noc_addr(early_sem), 0u - NCHIPS);
    } else {
        sv[5] = 1;
    }
    for (uint32_t w = 0; w < n_conv; ++w) {
        const uint32_t xy = get_arg_val<uint32_t>(conv_xy + w);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    const uint32_t expect = NCHIPS;
    if (expect) {
        if (!wait_min(rows_sem, expect)) {
            sv[1] = 1;
            sv[2] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_sem);
            sv[3] = expect;
        } else {
            noc_semaphore_inc(get_noc_addr(rows_sem), 0u - expect);
            noc_async_atomic_barrier();
        }
    }
    for (uint32_t i = 0; i < n_conv; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(conv_xy + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, go), 1);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    noc_async_write(stat, ST.get_noc_addr(0), 64);
    // the explicit tail served this chunk only: cleared once every hash core is done (they all are: rows arrived)
    const auto TL = TensorAccessor(tl_args, tailp, 64);
    for (uint32_t i = 0; i < 16; ++i) {
        ids[i] = 0;  // (the ids area is free now; ``out`` may still be on its way to the embedding's ids)
    }
    noc_async_write(buf, TL.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
