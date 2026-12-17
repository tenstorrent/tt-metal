// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_KF_TAIL_TAILAR: ft_expand_writer.cpp with the MoE tail's output step inserted after the A tiles are built: the
// TPC tail tiles of this core go to the partial (DRAM, as moe_tail_writer.cpp writes them), then, once written, every
// all-reduce reader of the partial (comm cores, reducers) gets one increment of local semaphore KSEM. The rest is the
// stock expand writer.
// CT args: 0..9 + accessors out, comb, post = ft_expand_writer's; then (at TB) cb_to, TPC, NSIG, KSEM, part accessor.
// Common args: 0..2 = ft_expand_writer's; 3 = part address; 4.. = NSIG (x, y) NOC coordinates of the signal targets.
// Runtime args: 0..1 = ft_expand_writer's; 2 = first tail column tile of this core.

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_a = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sa = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t NG = get_compile_time_arg_val(5);
    constexpr uint32_t HAS_Y2 = get_compile_time_arg_val(6);
    constexpr uint32_t TG =
        get_compile_time_arg_val(7);  // tokens per group (4 or 6): rows 4 tl + j of A / out, y column 4 TG + tl
    constexpr uint32_t NGRP = get_compile_time_arg_val(8);  // core groups
    constexpr uint32_t G = get_compile_time_arg_val(9);     // passes: this core serves token groups g0, g0 + NGRP, ...
    constexpr auto o_args = TensorAccessorArgs<10>();
    constexpr auto c_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;

    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t g0 = get_arg_val<uint32_t>(1);  // first token group of this core
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(2);

    Noc noc;
    const auto o_acc = TensorAccessor(o_args, o_addr, TILE);
    const auto c_acc = TensorAccessor(c_args, c_addr, TILE);
    const auto p_acc = TensorAccessor(p_args, p_addr, TILE);
    experimental::CB out(cb_out), cba(cb_a), csa(cb_sa);

    DeviceZoneScopedN("EW_ALL");
    csa.reserve_back(1);
    cba.reserve_back(G);
    // pass p serves token group g0 + NGRP p (nv_p = 0 past the last token: its A tile stays zero, its output is
    // dropped)
    auto group_tb = [&](uint32_t p) -> uint32_t { return TG * (g0 + NGRP * p); };
    auto group_nv = [&](uint32_t p) -> uint32_t {
        const uint32_t tb_p = group_tb(p);
        return tb_p >= T ? 0 : ((T - tb_p) < TG ? (T - tb_p) : TG);
    };
    noc.async_write_zeros(cba, G * TILE, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    volatile tt_l1_ptr uint32_t* A0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cba.get_write_ptr());
    volatile tt_l1_ptr uint32_t* SC = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(csa.get_write_ptr());
    // element (r, c) of the 32 x 32 fp32 tile: face (r / 16) * 2 + c / 16, 16 x 16 words per face
    auto aidx = [](uint32_t r, uint32_t c) -> uint32_t {
        return (((r >> 4) << 1) + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
    };
    for (uint32_t p = 0; p < G; ++p) {
        const uint32_t tb_p = group_tb(p);
        const uint32_t nv_p = group_nv(p);
        volatile tt_l1_ptr uint32_t* A = A0 + p * (TILE / 4);
        for (uint32_t tl = 0; tl < nv_p; ++tl) {
            noc.async_read(c_acc, csa, 256, {.page_id = tb_p + tl, .offset_bytes = 0}, {.offset_bytes = tl * 512});
            noc.async_read(
                p_acc, csa, 256, {.page_id = tb_p + tl, .offset_bytes = 0}, {.offset_bytes = tl * 512 + 256});
        }
        noc.async_read_barrier();
        for (uint32_t tl = 0; tl < nv_p; ++tl) {
            volatile tt_l1_ptr uint32_t* sc = SC + tl * 128;
            volatile tt_l1_ptr uint32_t* sp = sc + 64;
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t r = 4 * tl + j;  // new stream j of token tl
                for (uint32_t i = 0; i < 4; ++i) {
                    A[aidx(r, 4 * tl + i)] = sc[i * 16 + j];
                }
                A[aidx(r, 4 * TG + tl)] =
                    sp[j * 16];  // y column of token tl (the B tile holds the y rows after the 4 TG x rows)
                if (HAS_Y2) {
                    A[aidx(r, 4 * TG + 4 + tl)] = sp[j * 16];
                }
            }
        }
    }
    cba.push_back(G);
    {
        DeviceZoneScopedN("EW_Adone");
    }

    {
        DeviceZoneScopedN("KT_WR");
        constexpr uint32_t TB = p_args.next_compile_time_args_offset();
        constexpr uint32_t cb_to = get_compile_time_arg_val(TB + 0);
        constexpr uint32_t TPC = get_compile_time_arg_val(TB + 1);
        constexpr uint32_t NSIG = get_compile_time_arg_val(TB + 2);
        constexpr uint32_t KSEM = get_compile_time_arg_val(TB + 3);
        constexpr auto part_args = TensorAccessorArgs<TB + 4>();
        const auto part_acc = TensorAccessor(part_args, get_common_arg_val<uint32_t>(3), 2048);
        const uint32_t tj0 = get_arg_val<uint32_t>(2);
        experimental::CB to(cb_to);
        to.wait_front(TPC);
        for (uint32_t j = 0; j < TPC; ++j) {
            noc.async_write(to, part_acc, 2048, {.offset_bytes = j * 2048}, {.page_id = tj0 + j, .offset_bytes = 0});
        }
        noc.async_write_barrier();
        to.pop_front(TPC);
        const uint32_t ks = get_semaphore(KSEM);
        for (uint32_t i = 0; i < NSIG; ++i) {
            noc_semaphore_inc(
                get_noc_addr(get_common_arg_val<uint32_t>(4 + 2 * i), get_common_arg_val<uint32_t>(5 + 2 * i), ks), 1);
        }
    }

    const uint32_t nb = NG;  // one output tile per column tile: rows 4*tl + j hold the new streams of token tb + tl
    constexpr uint32_t CH =
        4;  // column tiles per chunk (CH * G output tiles in flight: the out CB holds gpc * G pages)
    for (uint32_t k = 0; k < nb; k += CH) {
        const uint32_t n = (nb - k) < CH ? (nb - k) : CH;
        out.wait_front(n * G);
        for (uint32_t q = 0; q < n; ++q) {
            const uint32_t j = j0 + k + q;
            for (uint32_t p = 0; p < G; ++p) {
                const uint32_t tb_p = group_tb(p);
                const uint32_t nv_p = group_nv(p);
                for (uint32_t tl = 0; tl < nv_p; ++tl) {
                    const uint32_t t = tb_p + tl;
                    // token tl: rows 4 tl .. 4 tl + 3 of the out tile (faces 0 / 1 for tl < 4, faces 2 / 3 above)
                    const uint32_t ob = (q * G + p) * TILE + (tl >> 2) * 2048 + (tl & 3) * 256;
                    noc.async_write(out, o_acc, 256, {.offset_bytes = ob}, {.page_id = t * NT + j, .offset_bytes = 0});
                    noc.async_write(
                        out, o_acc, 256, {.offset_bytes = ob + 1024}, {.page_id = t * NT + j, .offset_bytes = 1024});
                }
            }
        }
        noc.async_writes_flushed();
        out.pop_front(n * G);
    }
    noc.async_write_barrier();
    noc_async_atomic_barrier();
}
