// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// mHC front projection reader, DSV41_FZMHC (NCRISC). Same tiles in the same L1 places as mhc_proj5_reader (FRONT_FAST,
// stock order), so the compute and the collapse+norm cores see identical bytes; only the issue of the x gather changes:
//  - the x reads go out first (zero fill and weight copy behind them) and use the stateful one-packet path (one
//  set_state per column tile:
//    token t of tile j sits in the same DRAM bank at a fixed stride), because the per-read address generation and
//    command setup is what bounds the gather (2 T reads of 256 B per column tile);
//  - XS: this core reads face 0 (rows 0..3, cols 0..15) of every (token, tile) on its NoC and BRISC reads face 1 on
//    the other NoC, signalling each landed group through the local semaphore SEMX; the rows go to the collapse+norm
//    cores before the weight block is waited for;
//  - the core may own a subset of the token groups (GS: a twin core of the same column range owns the others); its
//    weight block comes from DRAM, from the local FPF buffer, or from the twin's FPF buffer (runtime WSRC).
// CT: 0 cb_x, 1 cb_w, 2 TG, 3 NT, 4 TPJ, 5 NGMAX, 6 cb_fx, 7 SEM2, 8 GPC, 9 GG, 10 MX0, 11 MY0, 12 MW, 13 SEMX, 14 XS,
//     15.. x accessor, w accessor
// RT: 0 r, 1 ngl, 2 wsrc (0 DRAM, 1 the CB W is this core's FPF buffer, 2 copy of the twin's FPF buffer), 3 twin noc x,
// 4 twin noc y,
//     then per local group: global group g, valid tokens nv
// common: x addr, w addr, FPF buffer addr

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#define RO(r) ((((r) >> 4) << 11) + (((r) & 15) << 6))

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t TG = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t TPJ = get_compile_time_arg_val(4);
    constexpr uint32_t NGMAX = get_compile_time_arg_val(5);
    constexpr uint32_t cb_fx = get_compile_time_arg_val(6);
    constexpr uint32_t SEM2 = get_compile_time_arg_val(7);
    constexpr uint32_t GPC = get_compile_time_arg_val(8);
    constexpr uint32_t GG = get_compile_time_arg_val(9);
    constexpr uint32_t MX0 = get_compile_time_arg_val(10);
    constexpr uint32_t MY0 = get_compile_time_arg_val(11);
    constexpr uint32_t MW = get_compile_time_arg_val(12);
    constexpr uint32_t SEMX = get_compile_time_arg_val(13);
    constexpr uint32_t XS = get_compile_time_arg_val(14);
    constexpr auto x_args = TensorAccessorArgs<15>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;
    // token t + 1 of a column tile is NT pages after token t: same bank, NT / banks pages further in it
    static_assert(NT % NUM_DRAM_BANKS == 0, "x pages of one column tile must stay in one DRAM bank");
    constexpr uint32_t XSTRIDE = (NT / NUM_DRAM_BANKS) * TILE;

    const uint32_t r = get_arg_val<uint32_t>(0);
    const uint32_t ROT = (r >> 1) % TPJ;
    const uint32_t ngl = get_arg_val<uint32_t>(1);
    const uint32_t wsrc = get_arg_val<uint32_t>(2);
    const uint32_t twx = get_arg_val<uint32_t>(3);
    const uint32_t twy = get_arg_val<uint32_t>(4);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t res_addr = get_common_arg_val<uint32_t>(2);

    Noc noc;
    const auto x_acc = TensorAccessor(x_args, x_addr, TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, TILE);
    experimental::CB cbx(cb_x), cbw(cb_w);

    DeviceZoneScopedN("FR_ALL");
    // per-id outstanding counters may hold counts left by earlier programs on this core: clear them before relying on
    // per-id barriers (no other RISC of this core uses this NoC)
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    cbx.reserve_back(NGMAX * TPJ);
    cbw.reserve_back(4 * TPJ);
    const uint32_t xb = cbx.get_write_ptr();
    for (uint32_t gl = 0; gl < ngl; ++gl) {
        const uint32_t g = get_arg_val<uint32_t>(5 + 2 * gl);
        const uint32_t nv = get_arg_val<uint32_t>(6 + 2 * gl);
        const uint32_t trid = 2 + gl;
        noc_async_read_set_trid(trid);
        for (uint32_t jj = 0; jj < TPJ; ++jj) {
            // column tile j of core r sits in DRAM bank (r * TPJ + j) % banks for every token: the start is rotated
            // per core (and per RISC) so that the cores spread over all banks instead of starting on the same two
            const uint32_t j = (jj + ROT) % TPJ;
            const uint64_t base = x_acc.get_noc_addr(g * TG * NT + r * TPJ + j);
            noc_async_read_one_packet_set_state(base, 256);
            const uint32_t dst = xb + (gl * TPJ + j) * TILE;
            for (uint32_t tl = 0; tl < nv; ++tl) {
                noc_async_read_one_packet_with_state_with_trid((uint32_t)base, tl * XSTRIDE, dst + RO(4 * tl), trid);
                if constexpr (XS == 0) {
                    noc_async_read_one_packet_with_state_with_trid(
                        (uint32_t)base, tl * XSTRIDE + 1024, dst + 1024 + RO(4 * tl), trid);
                }
            }
        }
    }
    {
        DeviceZoneScopedN("FR_Xissued");
    }
    // rows of absent tokens (disjoint from the rows read above): the zero fill is a loopback read, tagged ZTRID so that
    // its barrier does not wait for the x reads
    constexpr uint32_t ZTRID = 15;
    noc_async_read_set_trid(ZTRID);
    for (uint32_t gl = 0; gl < ngl; ++gl) {
        const uint32_t nv = get_arg_val<uint32_t>(6 + 2 * gl);
        for (uint32_t j = 0; j < TPJ; ++j) {
            const uint32_t tb = (gl * TPJ + j) * TILE;
            for (uint32_t q = 0; q < 2; ++q) {
                const int32_t left = (int32_t)nv - 4 * (int32_t)q;
                const uint32_t nvq = (q * 4 < TG && left > 0) ? (left < 4 ? (uint32_t)left : 4u) : 0u;
                if constexpr (XS != 0) {
                    // face 2q here; BRISC zeroes the absent rows of face 2q + 1 (it forwards that face)
                    if (nvq < 4) {
                        noc.async_write_zeros(cbx, 1024 - nvq * 256, {.offset_bytes = tb + q * 2048 + nvq * 256});
                    }
                } else if (nvq == 0) {
                    noc.async_write_zeros(cbx, 2048, {.offset_bytes = tb + q * 2048});
                } else if (nvq < 4) {
                    noc.async_write_zeros(cbx, 1024 - nvq * 256, {.offset_bytes = tb + q * 2048 + nvq * 256});
                    noc.async_write_zeros(cbx, 1024 - nvq * 256, {.offset_bytes = tb + q * 2048 + 1024 + nvq * 256});
                }
            }
        }
    }
    // weight block: wsrc 1 = the CB W is the FPF buffer itself (nothing to move), 2 = copy of the twin's FPF buffer,
    // 0 = DRAM
    noc_async_read_set_trid(1);
    if (wsrc == 0) {
        for (uint32_t n = 0; n < 4 * TPJ; ++n) {
            noc_async_read(w_acc.get_noc_addr(r * 4 * TPJ + n), cbw.get_write_ptr() + n * TILE, TILE);
        }
    } else if (wsrc == 2) {
        noc_async_read(get_noc_addr(twx, twy, res_addr), cbw.get_write_ptr(), 4 * TPJ * TILE);
    }
    noc_async_read_set_trid(0);
    if (wsrc == 1) {
        cbw.push_back(4 * TPJ);
    }
    noc_async_read_barrier_with_trid(ZTRID);

    // hand the gathered rows of every group to the collapse+norm cores as soon as they have landed (their x layout is
    // the same: row 4*(t%8)+i of tile (gi, t/8)); with XS this RISC forwards the even faces and BRISC the odd ones,
    // each counted on the collapse core's SEM2
    experimental::CB cbf(cb_fx);
    const uint32_t fxb = cbf.get_write_ptr();
    volatile tt_l1_ptr uint32_t* semx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMX));
    for (uint32_t gl = 0; gl < ngl; ++gl) {
        const uint32_t g = get_arg_val<uint32_t>(5 + 2 * gl);
        const uint32_t nv = get_arg_val<uint32_t>(6 + 2 * gl);
        noc_async_read_barrier_with_trid(2 + gl);
        const uint32_t nq = (nv + 3) >> 2;
        for (uint32_t j = 0; j < TPJ; ++j) {
            const uint32_t jg = r * TPJ + j;
            const uint32_t k = jg / GPC;
            const uint32_t gi = jg - k * GPC;
            const uint32_t cx = MX0 + (k % MW);
            const uint32_t cy = MY0 + (k / MW);
            for (uint32_t q = 0; q < nq; ++q) {
                const uint32_t qg = g * (TG >> 2) + q;
                const uint32_t src = xb + (gl * TPJ + j) * TILE + q * 2048;
                const uint32_t dst = fxb + (gi * GG + (qg >> 1)) * TILE + (qg & 1) * 2048;
                noc_async_write(src, get_noc_addr(cx, cy, dst), 1024);
                if constexpr (XS == 0) {
                    noc_async_write(src + 1024, get_noc_addr(cx, cy, dst + 1024), 1024);
                }
            }
        }
        noc_async_writes_flushed();  // the rows have left this core before the arrival counts follow them (same route)
        for (uint32_t j = 0; j < TPJ; ++j) {
            const uint32_t jg = r * TPJ + j;
            const uint32_t k = jg / GPC;
            const uint32_t cx = MX0 + (k % MW);
            const uint32_t cy = MY0 + (k / MW);
            for (uint32_t q = 0; q < nq; ++q) {
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM2)), 1);
            }
        }
        if constexpr (XS != 0) {
            noc_semaphore_wait_min(semx, gl + 1);  // BRISC's face-1 rows of this group have landed (and left)
        }
        cbx.push_back(TPJ);
    }
    {
        DeviceZoneScopedN("FR_Xfwd");
    }
    if (wsrc != 1) {
        noc_async_read_barrier_with_trid(1);
        cbw.push_back(4 * TPJ);
    }
    {
        DeviceZoneScopedN("FR_Wdone");
    }
    if constexpr (XS != 0) {
        noc_semaphore_set(semx, 0);  // BRISC's last signal was ngl, already seen above
    }
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
