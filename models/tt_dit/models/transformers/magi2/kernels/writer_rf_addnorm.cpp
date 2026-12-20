// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner residual add + RMS norm over TP (rf_kernels.add_norm), worker writer. In the compute kernel's order,
// per step j of this core (add of row-tile j, then norm of row-tile j - LOOK):
//   add:  the WT h tiles to DRAM; the row's ss tile (column 0) as a 128-byte stick into this core's position of its
//         forwarder's receive slot j % K, part `me` (this device's TP index); then the forwarder's arrival
//         semaphore of that slot + 1 (one per slot: a worker's stick of round j + 1 must not count for round j).
//   norm: wait for the forwarder's go (all P parts of that round received); read this core's P sticks from the
//         forwarder's slot and broadcast each over the columns into CB_RB (device order); the WT bf16 out tiles to
//         DRAM (OUT_SPLIT: two row parts).
// The receive region (CB_RECV) is a CB on every core of the program, so its address is the same on every core and on
// every device: [K slots][P parts][G positions][32 fp32]. Slot reuse is safe for K >= 2 LOOK + 2 (rf_kernels.add_norm).
// Common args: h, out (two parts), `me`.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "split_pages.hpp"
#include "work_split.hpp"

#ifndef OUT_SPLIT
#define OUT_SPLIT 0
#endif

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t STICK = 128;
constexpr uint32_t FP = 4096;
}  // namespace

void kernel_main() {
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o1_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t me = get_common_arg_val<uint32_t>(3);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_h = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ss = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rb = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(4);
    constexpr uint32_t cb_stg = get_compile_time_arg_val(5);
    constexpr uint32_t WT = get_compile_time_arg_val(6);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(7);
    constexpr uint32_t P = get_compile_time_arg_val(8);
    constexpr uint32_t LOOK = get_compile_time_arg_val(9);
    constexpr uint32_t K = get_compile_time_arg_val(10);
    constexpr uint32_t G = get_compile_time_arg_val(11);
    constexpr uint32_t SEM_ARR = get_compile_time_arg_val(12);
    constexpr uint32_t SEM_GO = get_compile_time_arg_val(13);
    constexpr auto h_args = TensorAccessorArgs<14>();
    constexpr auto o_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    const uint32_t hp = get_local_cb_interface(cb_h).fifo_page_size;
    const uint32_t op = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_h = TensorAccessor(h_args, h_addr);
    const auto s_o = TensorAccessor(o_args, o_addr);
    const auto s_o1 = TensorAccessor(o_args, OUT_SPLIT ? o1_addr : o_addr);

    // this worker's forwarder (the cores after the MHC_NCORES workers in the column-major deal) and position
    const uint32_t w = core_index();
    const uint32_t f = w / G, pos = w - f * G;
    const uint32_t fi = MHC_NCORES + f;
    const coord_t fc = get_virtual_coord_from_worker_logical_coord(fi / MHC_GRID_Y, fi % MHC_GRID_Y);
    const uint32_t recv = get_write_ptr(cb_recv);  // the same address on the forwarder
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GO));

    CircularBuffer cbh(cb_h), cbs(cb_ss), cbrb(cb_rb), cbo(cb_out), cbstg(cb_stg);
    cbstg.reserve_back(1);  // private staging: the outgoing stick, then the P incoming ones
    const uint32_t stg = get_write_ptr(cb_stg);
    volatile tt_l1_ptr uint32_t* stg_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);

    Noc noc;
    for (uint32_t j = 0; j < count + LOOK; ++j) {
        if (j < count) {
            const uint32_t r = start + j;
            for (uint32_t k = 0; k < WT; k += BLOCK) {
                cbh.wait_front(BLOCK);
                for (uint32_t b = 0; b < BLOCK; ++b) {
                    noc.async_write(cbh, s_h, hp, {.offset_bytes = b * hp}, {.page_id = r * WT + k + b});
                }
                noc.async_writes_flushed();
                cbh.pop_front(BLOCK);
            }
            cbs.wait_front(1);
            volatile tt_l1_ptr uint32_t* ss = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ss));
            for (uint32_t t = 0; t < 32; ++t) {
                stg_w[t] = ss[tile_word(t, 0)];
            }
            cbs.pop_front(1);
            const uint32_t slot = j % K;
            const uint32_t dst = recv + ((slot * P + me) * G + pos) * STICK;
            noc_async_write(stg, get_noc_addr(fc.x, fc.y, dst), STICK);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(fc.x, fc.y, get_semaphore(SEM_ARR + slot)), 1);
            noc_async_atomic_barrier();
        }
        if (j >= LOOK) {
            const uint32_t jn = j - LOOK;
            const uint32_t r = start + jn;
            noc_semaphore_wait_min(go, jn + 1);
            const uint32_t slot = jn % K;
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t src = recv + ((slot * P + p) * G + pos) * STICK;
                noc_async_read(get_noc_addr(fc.x, fc.y, src), stg + p * STICK, STICK);
            }
            noc_async_read_barrier();
            cbrb.reserve_back(P);
            for (uint32_t p = 0; p < P; ++p) {
                volatile tt_l1_ptr uint32_t* rb =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rb) + p * FP);
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t v = stg_w[p * 32 + t];
                    const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                    for (uint32_t i = 0; i < 16; ++i) {
                        rb[b0 + i] = v;
                        rb[b0 + 256 + i] = v;
                    }
                }
            }
            cbrb.push_back(P);
            for (uint32_t k = 0; k < WT; k += BLOCK) {
                cbo.wait_front(BLOCK);
                for (uint32_t b = 0; b < BLOCK; ++b) {
                    uint32_t page = r * WT + k + b;
                    const auto& so = split_part<OUT_SPLIT>(s_o, s_o1, page);
                    noc.async_write(cbo, so, op, {.offset_bytes = b * op}, {.page_id = page});
                }
                noc.async_writes_flushed();
                cbo.pop_front(BLOCK);
            }
        }
    }
    noc.async_write_barrier();
}
