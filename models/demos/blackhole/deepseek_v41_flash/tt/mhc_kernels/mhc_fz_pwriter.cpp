// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// mHC front projection writer, DSV41_FZMHC (BRISC). The writer of mhc_proj3 / mhc_proj4 (constant tiles, then the
// TG valid rows of each group's partial into its packed partial page on the group's post core), plus, with XS, the
// face-1 half of this core's x gather on BRISC's NoC (the reader issues face 0 on the other NoC): rows 0..3,
// cols 16..31 of every (token, column tile), into the same L1 places the stock reader fills. Each landed group is
// signalled to the reader through the local semaphore SEMX (same core: the read barrier has put the bytes in L1 before
// the store). With XS it also zeroes the absent rows of the odd faces and forwards the odd faces of the landed rows to
// the collapse+norm cores (counted on their SEM2 like the reader's even faces). CT: 0 cb_ones, 1 cb_sel, 2 cb_p, 3
// NCOL, 4 TG, 5 cb_q, 6 SEM, 7 TPJ, 8 NT, 9 SEMX, 10 XS, 11 cb_x, 12 cb_fx, 13 SEM2,
//     14 GPC, 15 GG, 16 MX0, 17 MY0, 18 MW, 19.. x accessor
// RT: 0 r, 1 ngl, 2 row0, then per local group: g, nv, post core noc x, post core noc y, page in the post core's Q CB
// common: x addr

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#define RO(r) ((((r) >> 4) << 11) + (((r) & 15) << 6))

void kernel_main() {
    constexpr uint32_t cb_ones = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sel = get_compile_time_arg_val(1);
    constexpr uint32_t cb_p = get_compile_time_arg_val(2);
    constexpr uint32_t NCOL = get_compile_time_arg_val(3);
    constexpr uint32_t TG = get_compile_time_arg_val(4);
    constexpr uint32_t cb_q = get_compile_time_arg_val(5);
    constexpr uint32_t SEM = get_compile_time_arg_val(6);
    constexpr uint32_t TPJ = get_compile_time_arg_val(7);
    constexpr uint32_t NT = get_compile_time_arg_val(8);
    constexpr uint32_t SEMX = get_compile_time_arg_val(9);
    constexpr uint32_t XS = get_compile_time_arg_val(10);
    constexpr uint32_t cb_x = get_compile_time_arg_val(11);
    constexpr uint32_t cb_fx = get_compile_time_arg_val(12);
    constexpr uint32_t SEM2 = get_compile_time_arg_val(13);
    constexpr uint32_t GPC = get_compile_time_arg_val(14);
    constexpr uint32_t GG = get_compile_time_arg_val(15);
    constexpr uint32_t MX0 = get_compile_time_arg_val(16);
    constexpr uint32_t MY0 = get_compile_time_arg_val(17);
    constexpr uint32_t MW = get_compile_time_arg_val(18);
    constexpr auto x_args = TensorAccessorArgs<19>();
    constexpr uint32_t TILE = 4096;
    static_assert(NT % NUM_DRAM_BANKS == 0, "x pages of one column tile must stay in one DRAM bank");
    constexpr uint32_t XSTRIDE = (NT / NUM_DRAM_BANKS) * TILE;

    const uint32_t r = get_arg_val<uint32_t>(0);
    const uint32_t ROT = ((r >> 1) + TPJ / 2) % TPJ;
    const uint32_t ngl = get_arg_val<uint32_t>(1);
    const uint32_t row0 = get_arg_val<uint32_t>(2);

    Noc noc;
    experimental::CB cbo(cb_ones), cbs(cb_sel), cbp(cb_p), cbq(cb_q);

    DeviceZoneScopedN("FW_ALL");
    constexpr uint32_t ZTRID = 15;
    if constexpr (XS != 0) {
        // the per-id outstanding counters of this NoC may hold counts left by earlier programs on this core (id 0 is
        // everyone's default tag): clear them before relying on per-id barriers (no other RISC of this core uses this
        // NoC)
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TILE);
        const uint32_t xb = get_write_ptr(cb_x);  // this RISC never moves cb_x: its pointer is the CB base
        for (uint32_t gl = 0; gl < ngl; ++gl) {
            const uint32_t g = get_arg_val<uint32_t>(3 + 5 * gl);
            const uint32_t nv = get_arg_val<uint32_t>(4 + 5 * gl);
            const uint32_t trid = 2 + gl;
            noc_async_read_set_trid(trid);
            for (uint32_t jj = 0; jj < TPJ; ++jj) {
                // rotated start per core, half a turn from the reader's: the two RISCs and the cores spread over
                // the DRAM banks (tile j of core r sits in bank (r * TPJ + j) % banks for every token)
                const uint32_t j = (jj + ROT) % TPJ;
                const uint64_t base = x_acc.get_noc_addr(g * TG * NT + r * TPJ + j);
                noc_async_read_one_packet_set_state(base, 256);
                const uint32_t dst = xb + (gl * TPJ + j) * TILE + 1024;
                for (uint32_t tl = 0; tl < nv; ++tl) {
                    noc_async_read_one_packet_with_state_with_trid(
                        (uint32_t)base, tl * XSTRIDE + 1024, dst + RO(4 * tl), trid);
                }
            }
        }
        noc_async_read_set_trid(ZTRID);
    }
    cbo.reserve_back(1);
    cbs.reserve_back(5);
    noc.async_write_zeros(cbo, TILE, {.offset_bytes = 0});
    noc.async_write_zeros(cbs, 5 * TILE, {.offset_bytes = 0});
    if constexpr (XS != 0) {
        // absent token rows of the odd faces (the reader zeroes the even ones)
        experimental::CB cbz(cb_x);  // this RISC never moves cb_x: offsets are from the CB base
        for (uint32_t gl = 0; gl < ngl; ++gl) {
            const uint32_t nv = get_arg_val<uint32_t>(4 + 5 * gl);
            for (uint32_t j = 0; j < TPJ; ++j) {
                for (uint32_t q = 0; q < 2; ++q) {
                    const int32_t left = (int32_t)nv - 4 * (int32_t)q;
                    const uint32_t nvq = (q * 4 < TG && left > 0) ? (left < 4 ? (uint32_t)left : 4u) : 0u;
                    if (nvq < 4) {
                        const uint32_t off = (gl * TPJ + j) * TILE + q * 2048 + 1024 + nvq * 256;
                        noc.async_write_zeros(cbz, 1024 - nvq * 256, {.offset_bytes = off});
                    }
                }
            }
        }
        // the zero fill is a loopback read tagged ZTRID: wait for it alone, not for the x reads
        noc_async_read_barrier_with_trid(ZTRID);
        noc_async_read_set_trid(0);
    } else {
        noc.write_zeros_l1_barrier();
    }
    {
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbo.get_write_ptr());
        for (uint32_t rr = 0; rr < 32; ++rr) {
            const uint32_t face = (rr >= 16 ? 2 : 0) + (NCOL >= 16 ? 1 : 0);
            o[face * 256 + (rr % 16) * 16 + (NCOL % 16)] = 0x3F800000u;
        }
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbs.get_write_ptr());
        for (uint32_t tl = 0; tl < TG; ++tl) {
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t c = 4 * tl + i;
                const uint32_t face = (tl >= 16 ? 2 : 0) + (c >= 16 ? 1 : 0);
                const uint32_t w = face * 256 + (tl % 16) * 16 + (c % 16);
                s[i * 1024 + w] = 0x3F800000u;
                s[4 * 1024 + w] = 0x3F800000u;
            }
        }
    }
    cbo.push_back(1);
    cbs.push_back(5);
    {
        DeviceZoneScopedN("FW_built");
    }
    if constexpr (XS != 0) {
        volatile tt_l1_ptr uint32_t* semx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMX));
        const uint32_t xb = get_write_ptr(cb_x);
        const uint32_t fxb = get_write_ptr(cb_fx);
        for (uint32_t gl = 0; gl < ngl; ++gl) {
            const uint32_t g = get_arg_val<uint32_t>(3 + 5 * gl);
            const uint32_t nv = get_arg_val<uint32_t>(4 + 5 * gl);
            const uint32_t nq = (nv + 3) >> 2;
            noc_async_read_barrier_with_trid(2 + gl);
            for (uint32_t j = 0; j < TPJ; ++j) {
                const uint32_t jg = r * TPJ + j;
                const uint32_t k = jg / GPC;
                const uint32_t gi = jg - k * GPC;
                for (uint32_t q = 0; q < nq; ++q) {
                    const uint32_t qg = g * (TG >> 2) + q;
                    const uint32_t src = xb + (gl * TPJ + j) * TILE + q * 2048 + 1024;
                    const uint32_t dst = fxb + (gi * GG + (qg >> 1)) * TILE + (qg & 1) * 2048 + 1024;
                    noc_async_write(src, get_noc_addr(MX0 + (k % MW), MY0 + (k / MW), dst), 1024);
                }
            }
            noc_async_writes_flushed();  // the rows have left this core before the arrival counts follow them
            for (uint32_t j = 0; j < TPJ; ++j) {
                const uint32_t k = (r * TPJ + j) / GPC;
                for (uint32_t q = 0; q < nq; ++q) {
                    noc_semaphore_inc(get_noc_addr(MX0 + (k % MW), MY0 + (k / MW), get_semaphore(SEM2)), 1);
                }
            }
            *semx = gl + 1;
        }
        {
            DeviceZoneScopedN("FW_Xlanded");
        }
    }

    const uint32_t dst_off = ((row0 >> 4) << 11) + ((row0 & 15) << 6);
    for (uint32_t gl = 0; gl < ngl; ++gl) {
        const uint32_t pnx = get_arg_val<uint32_t>(5 + 5 * gl);
        const uint32_t pny = get_arg_val<uint32_t>(6 + 5 * gl);
        const uint32_t page = get_arg_val<uint32_t>(7 + 5 * gl);
        cbp.wait_front(1);
        const uint32_t src = cbp.get_read_ptr();
        const uint32_t qb = cbq.get_write_ptr() + page * TILE + dst_off;
        noc_async_write(src, get_noc_addr(pnx, pny, qb), TG * 64);
        noc_async_write(src + 1024, get_noc_addr(pnx, pny, qb + 1024), TG * 64);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(pnx, pny, get_semaphore(SEM)), 1);
        noc_async_atomic_barrier();
        noc_async_write_barrier();
        cbp.pop_front(1);
    }
}
