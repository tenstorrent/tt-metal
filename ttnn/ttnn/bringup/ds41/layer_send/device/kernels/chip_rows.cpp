// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ChipRows (layer_send kind CHIP_ROWS; DS.4: moved verbatim from tt/packed_glued.py's kernel string).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PAGE = get_compile_time_arg_val(0);     // bytes a page
constexpr uint32_t PPU = get_compile_time_arg_val(1);      // pages a unit (a row: 1; a tile row: its tiles)
constexpr uint32_t B = get_compile_time_arg_val(2);        // pieces a NoC barrier
constexpr uint32_t NC = get_compile_time_arg_val(3);       // cores
constexpr uint32_t NBLK = get_compile_time_arg_val(4);     // blocks (the dims before the rows)
constexpr uint32_t SSTRIDE = get_compile_time_arg_val(5);  // source pages a block
constexpr uint32_t DSTRIDE = get_compile_time_arg_val(6);  // destination pages a block
constexpr uint32_t SEGB = get_compile_time_arg_val(7);     // bytes a piece of a page (a multiple of 64, <= PAGE)
constexpr auto s_args = TensorAccessorArgs<8>();
constexpr auto c_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto d_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t cst = get_arg_val<uint32_t>(1);
    const uint32_t dst = get_arg_val<uint32_t>(2);
    const uint32_t k = get_arg_val<uint32_t>(3);       // this core's index of NC
    const uint32_t toff = get_arg_val<uint32_t>(4);    // this call's table: byte offset in the chip's table page
    const uint32_t cbytes = get_arg_val<uint32_t>(5);  // bytes copied of each page (its prefix; PAGE: whole)
    const uint32_t cpage = get_arg_val<uint32_t>(6);   // bytes of the table page
    const auto S = TensorAccessor(s_args, src, PAGE);
    const auto C = TensorAccessor(c_args, cst, cpage);
    const auto D = TensorAccessor(d_args, dst, PAGE);
    cb_reserve_back(0, 1);
    const uint32_t tab = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t buf = tab + 128;
    noc_async_read(C.get_noc_addr(0, toff), tab, 128);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    const uint32_t np = w[0] < 8 ? w[0] : 8;
    uint32_t units = 0;
    for (uint32_t p = 0; p < np; ++p) {
        units += w[3 + 3 * p];
    }
    const uint32_t nb_bytes = cbytes < PAGE ? cbytes : PAGE;
    const uint32_t nseg = (nb_bytes + SEGB - 1) / SEGB;
    const uint32_t per_blk = units * PPU * nseg;
    const uint32_t total = NBLK * per_blk;
    const uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(total) * k) / NC);
    const uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(total) * (k + 1)) / NC);
    uint64_t daddr[B];
    uint32_t dlen[B];
    uint32_t g = lo;
    while (g < hi) {
        uint32_t nb = 0;
        for (; nb < B && g < hi; ++nb, ++g) {
            const uint32_t blk = g / per_blk, rem = g % per_blk;
            const uint32_t pg = rem / nseg, sg = rem % nseg;
            const uint32_t u = pg / PPU, pp = pg % PPU;
            uint32_t base = 0, su = 0, du = 0;
            for (uint32_t p = 0; p < np; ++p) {
                const uint32_t s0 = w[1 + 3 * p], d0 = w[2 + 3 * p], cnt = w[3 + 3 * p];
                if (u < base + cnt) {
                    su = s0 + (u - base);
                    du = d0 + (u - base);
                    break;
                }
                base += cnt;
            }
            const uint32_t off = sg * SEGB;
            const uint32_t len = (nb_bytes - off) < SEGB ? (nb_bytes - off) : SEGB;
            dlen[nb] = len;
            daddr[nb] = D.get_noc_addr(blk * DSTRIDE + du * PPU + pp, off);
            noc_async_read(S.get_noc_addr(blk * SSTRIDE + su * PPU + pp, off), buf + nb * SEGB, len);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < nb; ++t) {
            noc_async_write(buf + t * SEGB, daddr[t], dlen[t]);
        }
        noc_async_write_barrier();
    }
}
