// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batch-32 DFlash residual add + RMSNorm in one program (dflash/batched.py _ResNorm), reader (NCRISC). One core per
// (32-row tile m, NB-column-tile block nb) of the [rows, hidden] residual, block sharded on the GX x (rows / 32) grid
// (core (x = nb, y = m)). It replaces the all-reduce output's reshard to the residual, the residual add, the sharded
// norm and the norm output's copy to L1 interleaved (4 ops); with RN_ROUTER also the MoE router's matmul, with RN_X8
// the norm output's BFP8 copy (the grouped MoE's gather input). Pushes:
//   cb_r: this core's residual shard (tensor-backed: in place);
//   cb_y: the all-reduce output's NB tiles (m, nb NB + j) from its width shards ([rows, 32] per core: column tile c on
//         shard core c, tile m at offset m 2048);
//   cb_g: the norm weights' NB tiles (row 0 of faces 0 and 1 only: the row broadcast reads those);
//   cb_sc: the reduce scaler (1.0 in row 0 of each face);
//   cb_all: the row's GX partial row sums of squares (written into slot k by core k's writer, semaphore 0 counts them);
//   RN_ROUTER: cb_w: the router weights' NB K tiles (nb NB + j, 0) (BF16, [hidden, 32]); on the row's core 0 also
//   cb_lb: the router bias tile (every row the bias), cb_lall: the row's GX partial logits (semaphore 1 counts them).
//
// common runtime args: [y_addr, g_addr, (RN_ROUTER: w_addr, lb_addr), noc (x << 8 | y) of the all-reduce output's
// shard cores (2 per word)]
// RN_BIAS: cb_b: the bias's NB tiles (0, nb NB + j) of a [32, hidden] tensor (every row the bias).
// compile-time args: [cb_y, cb_r, cb_g, cb_sc, cb_all, NB, GX, cb_w, cb_lb, cb_lall, cb_b, accessors (g, (w, lb), (b))]
//
// RN_ARRN (dflash/batched.py _TPAllReduceResNorm: the TP all-reduce fused in, resnorm_compute.cpp RN_ARRN): the
// all-reduce output's read replaced by
//   cb_in:   this device's partial, the NB tiles (m, nb NB + j) of the [rows, hidden] partial sum (o_proj / MoE down
//            output, any tile layout: TensorAccessor, x_page bytes per page), first (the compute packs them to BF8 for
//            the fabric senders);
//   cb_recv: the 3 peer devices' BF8 partials of the same tiles (RECV_TILES = 3 NB tiles, backed by the persistent
//            receive buffer: the senders of the peers write it over the fabric), pushed once the receive semaphore (a
//            global semaphore, one per receive buffer) reaches EXPECTED (one increment per peer); the semaphore is
//            reset to 0 before the push (no peer can send into this buffer again before this program ends: see
//            _TPAllReduceResNorm).
// cb_y is not read here: the compute writes the 4-device sum into it. Everything else as above (cb_r,
// cb_g, cb_sc, RN_BIAS cb_b, RN_ROUTER cb_w / cb_lb, the exchange waits on program semaphores 0 / 1). One row tile per
// core (RN_MPC unsupported).
//
// defines (DFLASH_ARRN_DIAG; absent by default): ARRN_NO_AR: the peers' slots are not waited for (no fabric traffic);
// ARRN_AR_ONLY: no square-sum exchange (the program ends after the 4-device sum).
// ARRN_RN_XFACES (DFLASH_ARRN_RN_XCH=faces / mcast): the row's cores send only faces 0 and 2 of their partial square-sum
// tile (columns 0 .. 15; the packer zeroed every column but 0, resnorm_writer.cpp); faces 1 and 3 of every cb_all slot
// are zeroed here (local reads of MEM_ZEROS, disjoint from the peers' writes), so the tiles the compute reduces are
// the same bytes as before.
//
// common runtime args: [x_addr, g_addr, (RN_ROUTER: w_addr, lb_addr), (RN_BIAS: b_addr), recv_sem_addr]
// compile-time args: [cb_y, cb_r, cb_g, cb_sc, cb_all, NB, GX, cb_w, cb_lb, cb_lall, cb_b, cb_in, cb_recv, NT, x_page,
// RECV_TILES, EXPECTED, accessors (x, g, (w, lb), (b))]


#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#ifdef RN_ARRN
#ifdef RN_MPC
#error "RN_ARRN: one row tile per core (rows <= 256)"
#endif
#ifdef RN_YPARTS
#error "RN_ARRN: no all-reduce output parts"
#endif
#else
#ifdef ARRN_RN_XFACES
#error "ARRN_RN_XFACES: RN_ARRN only"
#endif
#ifndef RN_ARW
#define RN_ARW 1
#endif
#endif

void kernel_main() {
#ifdef RN_ARRN
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
#else
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
#endif
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
#ifndef RN_ARRN
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
#endif
    constexpr uint32_t cb_r = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_all = get_compile_time_arg_val(4);
    constexpr uint32_t NB = get_compile_time_arg_val(5);
    constexpr uint32_t GX = get_compile_time_arg_val(6);
    constexpr uint32_t cb_w = get_compile_time_arg_val(7);
    constexpr uint32_t cb_lb = get_compile_time_arg_val(8);
    constexpr uint32_t cb_lall = get_compile_time_arg_val(9);
    constexpr uint32_t cb_b = get_compile_time_arg_val(10);
#ifdef RN_ARRN
    constexpr uint32_t cb_in = get_compile_time_arg_val(11);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(12);
    constexpr uint32_t NT = get_compile_time_arg_val(13);
    constexpr uint32_t x_page = get_compile_time_arg_val(14);
    constexpr uint32_t RECV_TILES = get_compile_time_arg_val(15);
    constexpr uint32_t EXPECTED = get_compile_time_arg_val(16);
    constexpr auto x_args = TensorAccessorArgs<17>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
#else
    constexpr auto g_args = TensorAccessorArgs<11>();
#endif
#ifdef RN_ROUTER
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto lb_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t b_off = lb_args.next_compile_time_args_offset();
    constexpr uint32_t b_arg = 4;
#else
    constexpr uint32_t b_off = g_args.next_compile_time_args_offset();
    constexpr uint32_t b_arg = 2;
#endif
#if defined(RN_BIAS) && defined(RN_ARRN)
    constexpr auto b_args = TensorAccessorArgs<b_off>();
    constexpr uint32_t sem_arg = b_arg + 1;
#elif defined(RN_ARRN)
    constexpr uint32_t sem_arg = b_arg;
#elif defined(RN_BIAS)
    constexpr auto b_args = TensorAccessorArgs<b_off>();
    constexpr uint32_t noc_arg = b_arg + 1;
#else
    constexpr uint32_t noc_arg = b_arg;
#endif
    constexpr uint32_t tile = 2048;

    const uint32_t nb = get_absolute_logical_x(), m = get_absolute_logical_y();
#ifdef RN_ARRN
    // this device's partial first: the fabric send waits on it
    {
        const auto s_x = TensorAccessor(x_args, x_addr, x_page);
        cb_reserve_back(cb_in, NB);
        const uint32_t xl1 = get_write_ptr(cb_in);
        for (uint32_t j = 0; j < NB; ++j) {
            noc_async_read(s_x.get_noc_addr(m * NT + nb * NB + j), xl1 + j * x_page, x_page);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, NB);
    }

#endif
    const auto s_g = TensorAccessor(g_args, g_addr, tile);

#ifndef RN_MPC
#define RN_MPC 1
#endif
    // RN_MPC row tiles per core (core y = m: row tiles m RN_MPC .. m RN_MPC + RN_MPC - 1, one after another)
    cb_reserve_back(cb_r, NB * RN_MPC);  // (the residual shard: in place)
    cb_push_back(cb_r, NB * RN_MPC);

    // the weights / scaler / bias / router tiles once (every row tile uses them)
    cb_reserve_back(cb_g, NB);
    const uint32_t gl1 = get_write_ptr(cb_g);
    for (uint32_t j = 0; j < NB; ++j) {
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(s_g.get_noc_addr(nb * NB + j) + f * 512, gl1 + j * tile + f * 512, 64);
        }
    }
    // the scaler: 1.0 (BF16) in row 0 of each face, zeros elsewhere
    cb_reserve_back(cb_sc, 1);
    const uint32_t sc = get_write_ptr(cb_sc);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < tile; z += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, sc + z, MEM_ZEROS_SIZE);
    }
#ifdef ARRN_RN_XFACES
    {
        // (cb_all is reserved / pushed below, after the exchange; its slots' faces 1 and 3 zeroed now: the barrier below
        // covers these reads)
        static_assert(1024 % MEM_ZEROS_SIZE == 0, "ARRN_RN_XFACES: MEM_ZEROS_SIZE");
        const uint32_t all = get_write_ptr(cb_all);
        for (uint32_t k = 0; k < GX; ++k) {
            for (uint32_t f = 1; f < 4; f += 2) {
                for (uint32_t z = 0; z < 1024; z += MEM_ZEROS_SIZE) {
                    noc_async_read(zeros, all + k * 4096 + f * 1024 + z, MEM_ZEROS_SIZE);
                }
            }
        }
    }
#endif
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sc);
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t c = 0; c < 16; ++c) {
            s16[f * 256 + c] = 0x3F80;
        }
    }
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_g, NB);
#ifdef RN_BIAS
    {
        const auto s_b = TensorAccessor(b_args, get_common_arg_val<uint32_t>(b_arg), tile);
        cb_reserve_back(cb_b, NB);
        const uint32_t bl1 = get_write_ptr(cb_b);
        for (uint32_t j = 0; j < NB; ++j) {
            noc_async_read(s_b.get_noc_addr(nb * NB + j), bl1 + j * tile, tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_b, NB);
    }
#endif
#ifdef RN_ROUTER
    {
        const auto s_w = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), tile);
        cb_reserve_back(cb_w, NB);
        const uint32_t wl1 = get_write_ptr(cb_w);
        for (uint32_t j = 0; j < NB; ++j) {
            noc_async_read(s_w.get_noc_addr(nb * NB + j), wl1 + j * tile, tile);
        }
        if (nb == 0) {
            const auto s_lb = TensorAccessor(lb_args, get_common_arg_val<uint32_t>(3), tile);
            cb_reserve_back(cb_lb, 1);
            noc_async_read(s_lb.get_noc_addr(0), get_write_ptr(cb_lb), tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, NB);
        if (nb == 0) {
            cb_push_back(cb_lb, 1);
        }
    }
#endif

#ifdef RN_ARRN
    // the peers' partials: EXPECTED increments of the receive semaphore (one per peer device, fused into its last
    // packet to this core, after its data), then reset for this buffer's next use (two boundaries later)
    {
        volatile tt_l1_ptr uint32_t* rsem =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(sem_arg));
#ifdef ARRN_NO_AR
        (void)rsem;
        (void)EXPECTED;
#else
        noc_semaphore_wait_min(rsem, EXPECTED);
        noc_semaphore_set(rsem, 0);
#endif
        cb_reserve_back(cb_recv, RECV_TILES);
        cb_push_back(cb_recv, RECV_TILES);
    }

#ifdef ARRN_AR_ONLY
    return;
#endif
    // the row tile's partial square sums (every core of the row writes slot its x and increments semaphore 0)
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    cb_reserve_back(cb_all, GX);
    while (*sem < GX) {
        invalidate_l1_cache();
    }
    cb_push_back(cb_all, GX);
#ifdef RN_ROUTER
    if (nb == 0) {  // the row tile's partial logits
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        cb_reserve_back(cb_lall, GX);
        while (*sem1 < GX) {
            invalidate_l1_cache();
        }
        cb_push_back(cb_lall, GX);
    }
#endif
#else
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
#ifdef RN_ROUTER
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
#endif
    for (uint32_t mi = 0; mi < RN_MPC; ++mi) {
        const uint32_t rt = m * RN_MPC + mi;
        // the all-reduce output's NB tiles of row tile rt (RN_YPARTS: the output in parts of RN_YPART_RT row tiles,
        // part p > 0's address at common arg RN_YPART_ARG + p - 1)
        // (RN_ARW column tiles per width shard: tile (rt, c) on shard core c / RN_ARW, at row-major tile index
        // rt RN_ARW + c % RN_ARW of the shard)
#ifdef RN_YPARTS
        const uint32_t yp = rt / RN_YPART_RT;
        const uint32_t y_base = yp == 0 ? y_addr : get_common_arg_val<uint32_t>(RN_YPART_ARG + yp - 1);
        const uint32_t y_rt = rt % RN_YPART_RT;
#else
        const uint32_t y_base = y_addr;
        const uint32_t y_rt = rt;
#endif
        cb_reserve_back(cb_y, NB);
        const uint32_t yl1 = get_write_ptr(cb_y);
        for (uint32_t j = 0; j < NB; ++j) {
            const uint32_t c = nb * NB + j;
            const uint32_t sc = c / RN_ARW;
            const uint32_t w = get_common_arg_val<uint32_t>(noc_arg + sc / 2) >> (16 * (sc % 2));
            const uint32_t y_tile = y_base + (y_rt * RN_ARW + c % RN_ARW) * tile;
            noc_async_read(get_noc_addr((w >> 8) & 0xFF, w & 0xFF, y_tile), yl1 + j * tile, tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_y, NB);
        // the row tile's partials (every core of the row writes slot mi GX + its x and increments semaphore 0: the
        // count reaches GX (mi + 1) once row tile mi's are all in)
        cb_reserve_back(cb_all, GX);
        while (*sem < GX * (mi + 1)) {
            invalidate_l1_cache();
        }
        cb_push_back(cb_all, GX);
#ifdef RN_ROUTER
        if (nb == 0) {  // the row tile's partial logits
            cb_reserve_back(cb_lall, GX);
            while (*sem1 < GX * (mi + 1)) {
                invalidate_l1_cache();
            }
            cb_push_back(cb_lall, GX);
        }
#endif
    }
#endif
}
