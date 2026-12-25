// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of attention_ring (NOC 1): this head's part of the qkv weight, constant tiles, the rotary table, during the attention the
// weight of the output projection, at last the output tiles, each to the core that normalizes it (ln_split).
// Compile-time args: Kc, H, Kt, first page of the qkv weight in the region, reads per barrier, M, 1 if spare cores are used (layout.h), TensorAccessorArgs(wq), (wp), (rot), residual map of y
// Runtime args: wq, wp, rot, y addrs, position in the head's ring, x, y of the previous core of the head, head, first row, rows,
// 1 if this core's share of the qkv weight is preloaded, address of the preload buffer, qkv weight of the next block or 0, grid column, row,
// 1 if this kernel sends the outputs around the group, not the reader, x, y of the next core of the group,
// x, y of the spare core of this head, first semaphore of the head there, 1 if it computes the attention of the last row
// Semaphores: 8 count and 9 shares of the qkv weight that arrived

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "layout.h"
#include "../global_attention/zone.h"
#include "output.h"
#include "unit.h"

using namespace layout;

void kernel_main() {
    constexpr uint32_t Kc = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t WQ0 = get_compile_time_arg_val(3);
    constexpr uint32_t batch = get_compile_time_arg_val(4);
    constexpr uint32_t M = get_compile_time_arg_val(5);
    constexpr bool spare = get_compile_time_arg_val(6) != 0;
    constexpr auto wq_args = TensorAccessorArgs<7>();
    constexpr auto wp_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<wp_args.next_compile_time_args_offset()>();
    using Out = Residual<r_args.next_compile_time_args_offset()>;
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_r = 9, cb_y = 16;
    const uint32_t head = get_arg_val<uint32_t>(7);
    const uint32_t row = get_arg_val<uint32_t>(8);
    const uint32_t rows = get_arg_val<uint32_t>(9);

    auto fill8 = [](uint32_t addr, bool all) {  // a bfp8 tile: 64 exponent bytes, then sign + 7 bit mantissas
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        for (uint32_t w = 0; w < 16; ++w) {
            p[w] = 0x7F7F7F7F;
        }
        for (uint32_t w = 0; w < 256; ++w) {  // all ones, or ones in columns 0 to 2
            p[16 + w] = all ? 0x40404040 : ((w % 4 == 0 && (w / 64) % 2 == 0) ? 0x00404040 : 0);
        }
    };
    const uint32_t wb = get_tile_size(cb_wq);
    constexpr uint32_t WQ_TILES = (Kt + 1) * QKV;
    const uint32_t me = get_arg_val<uint32_t>(4), pre_addr = get_arg_val<uint32_t>(11);
    auto start = [](uint32_t s) { return share(s, Kt, M) * QKV; };
    auto read_share = [&](uint32_t addr, uint32_t dst) {
        const auto w = TensorAccessor(wq_args, addr);
        for (uint32_t t = start(me); t < start(me + 1); ++t) {
            noc_async_read(w.get_noc_addr(head * WQ_TILES + t), dst + (t - start(me)) * wb, wb);
        }
    };
    auto fill_ones16 = []() {
        // bf16: 16 words per 2 face rows; faces 0 and 2 have the ones
        volatile tt_l1_ptr uint32_t* o16 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones16));
        for (uint32_t w = 0; w < 512; w += 8) {
            const bool left = (w & 128) == 0;
            o16[w] = left ? 0x3F803F80 : 0;
            o16[w + 1] = left ? 0x00003F80 : 0;
            for (uint32_t i = 2; i < 8; ++i) {
                o16[w + i] = 0;
            }
        }
    };
#ifdef ROW_MAX
    fill_unit(26);
#endif
    {
        ZONE("WQ IN");
        // The cores of a head read one share of its weight each; the shares go around them, every one to its place.
        const uint32_t dst = get_write_ptr(cb_wq) + WQ0 * wb;
        if (get_arg_val<uint32_t>(10)) {
            noc_async_read(get_noc_addr(pre_addr), dst + start(me) * wb, (start(me + 1) - start(me)) * wb);
        } else {
            read_share(get_arg_val<uint32_t>(0), dst + start(me) * wb);
        }
        noc_async_read_barrier();
        auto arrived_one = []() {
            cb_reserve_back(tok_wq, 1);
            cb_push_back(tok_wq, 1);
        };
        arrived_one();
        const uint64_t to = get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), 0);
        volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8));
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9));
        for (uint32_t t = 1; t < M; ++t) {
            const uint32_t s = (me + t - 1) % M, at = dst + start(s) * wb;
            noc_async_write(at, to | at, (start(s + 1) - start(s)) * wb);
            *count = t;
            noc_semaphore_set_remote(get_semaphore(8), to | get_semaphore(9));
            if (t == 1) {
                if constexpr (cb_ones_x == cb_ones8) {
                    fill8(get_write_ptr(cb_ones8), false);
                } else {
                    fill_ones16();
                }
            }
            noc_async_writes_flushed();  // before `count` changes
            noc_semaphore_wait_min(arrived, t);
            arrived_one();
        }
    }

    // Every third tile of the own value chunk is ones (the ring carries them along). The compute kernel needs them after the
    // rotary, which waits for the table below.
    const uint32_t v_bytes = get_tile_size(cb_v);
    const uint32_t base = get_write_ptr(cb_v);
    fill8(base + 2 * v_bytes, true);
    for (uint32_t i = 1; i < Kc; ++i) {
        noc_async_write(base + 2 * v_bytes, get_noc_addr(base + (3 * i + 2) * v_bytes), v_bytes);
    }
    noc_async_write_barrier();

    {
        ZONE("TABLE READ");
        const auto r = TensorAccessor(r_args, get_arg_val<uint32_t>(2));
        const uint32_t rb = get_tile_size(cb_r);
        for (uint32_t b = 0; b < rows; ++b) {
            cb_reserve_back(cb_r, 4);
            const uint32_t p = get_write_ptr(cb_r);
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_read(r.get_noc_addr(4 * (row + b) + i), p + i * rb, rb);
            }
            noc_async_read_barrier();
            cb_push_back(cb_r, 4);
        }
    }
    if constexpr (spare) {
        ZONE("KEEP");
        using P = Keep<Kc>;
        cb_wait_front(tok_keep, 1);
        const uint32_t keep = get_write_ptr(cb_keep);
        noc_async_write(get_write_ptr(cb_k), get_noc_addr(keep + P::K * v_bytes), 2 * Kc * v_bytes);
        noc_async_write(base, get_noc_addr(keep + P::V * v_bytes), 3 * Kc * v_bytes);
        if (get_arg_val<uint32_t>(21)) {
            noc_async_write(get_write_ptr(cb_q) + 2 * (rows - 1) * v_bytes, get_noc_addr(keep + P::Q * v_bytes), 2 * v_bytes);
        }
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_kept)) = 1;
        const uint64_t at = get_noc_addr(get_arg_val<uint32_t>(18), get_arg_val<uint32_t>(19), 0);
        volatile tt_l1_ptr uint32_t* address = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_base));
        *address = keep;
        noc_semaphore_set_remote(get_semaphore(sem_base), at | get_semaphore(sem_base));
        noc_async_write_barrier();
        noc_semaphore_inc(at | get_semaphore(get_arg_val<uint32_t>(20)), 1);
        noc_async_atomic_barrier();
    }
    {
        ZONE("WP IN");
        const uint32_t ones8 = get_write_ptr(cb_ones8);
        fill8(ones8, false);
        for (uint32_t i = 1; i < 8; ++i) {
            noc_async_write(ones8, get_noc_addr(ones8 + i * v_bytes), v_bytes);
        }
        noc_async_write_barrier();
        constexpr uint32_t WP_TILES = (Kt + 1) * 2;
        const auto wp = TensorAccessor(wp_args, get_arg_val<uint32_t>(1));
        cb_reserve_back(cb_wp, WP_TILES);
        const uint32_t p = get_write_ptr(cb_wp);
        for (uint32_t t = 0; t < WP_TILES; ++t) {
            noc_async_read(wp.get_noc_addr(head * WP_TILES + t), p + t * wb, wb);
            if ((t + 1) % batch == 0) {
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_wp, WP_TILES);
        if (get_arg_val<uint32_t>(12)) {
            read_share(get_arg_val<uint32_t>(12), pre_addr);
            noc_async_read_barrier();
        }
    }

    if (get_arg_val<uint32_t>(15)) {
        gather_send<H>(get_noc_addr(get_arg_val<uint32_t>(16), get_arg_val<uint32_t>(17), 0), head, 2 * Kc, 2 * rows, [](uint32_t) {});
    }
    send_output<Out, Kt, false>(cb_y, 8, get_arg_val<uint32_t>(3), row, rows, head, get_arg_val<uint32_t>(13), get_arg_val<uint32_t>(14));
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
