// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The gather engine's table derived on the device (deepseek_v41_flash_d_p DT.1, OWNER 2026-12-04 serving rule): one
// core a chip copies a template (the table's static rows, written once a plan shape, then one descriptor page a piece)
// into the piece table, with every per-chunk word computed from the chunk header (a segment's actual_start) or a
// launch value (a single request's start):
//   descriptor page of piece p: d[0] != 0 when the piece has derived entries; entry j at d[1 + 4 j ..]:
//     [kind | seg << 8 | sh << 16, C, M, mul]   (kind 0: the template's entry as it is)
//     seg: the header segment whose actual_start the entry reads (0xFF: the launch's start value)
//     c = start / C;  kind 1 (history / keys): lo = 0, hi = ((c M) >> sh) mul;  kind 2 (tails): lo = c M,
//     hi = (c + 1 + (start % C > 0)) M;  kind 3 (tails to the segment's end, OT.1 / KC.1): lo = c M, for a header
//     segment hi = ceil(e / C) M with e = min(start + C, (actual_end / mul) mul) (mul: the KV block, PREFILL_END=cap:
//     the model's SegRun.run_end), for SEG_VALUE as kind 2 (a single request ends at start + C)
//   an entry with hi <= lo is cleared (source, lo, hi = 0); the piece's [a, b) is the min lo / max hi of the entries
//   with hi > lo (0, 0 for none): tt/gather_engine.Engine.piece's words, byte for byte.
// Data movement only; reads the template and the header, writes the table's pieces and (zero) progress pages.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TW = get_compile_time_arg_val(0);     // words a table page
constexpr uint32_t NROWS = get_compile_time_arg_val(1);  // table pages written (pieces + progress pages)
constexpr uint32_t MAXP = get_compile_time_arg_val(2);   // pieces (descriptor pages after NROWS in the template)
constexpr uint32_t NS = get_compile_time_arg_val(3);     // entry slots a piece
constexpr uint32_t W_SRC = get_compile_time_arg_val(4);  // the piece words (engine_common.hpp)
constexpr uint32_t W_A = get_compile_time_arg_val(5);
constexpr uint32_t W_B = get_compile_time_arg_val(6);
constexpr uint32_t HAS_HDR = get_compile_time_arg_val(7);    // 1: a chunk header tensor (io 2)
constexpr uint32_t HDR_BYTES = get_compile_time_arg_val(8);  // header bytes read
constexpr uint32_t HPAGE = get_compile_time_arg_val(9);      // the header tensor's page bytes
constexpr auto t_args = TensorAccessorArgs<10>();            // the table and the template (DRAM interleaved)
constexpr auto h_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();  // the header
constexpr uint32_t W_LO = W_SRC + NS;
constexpr uint32_t W_HI = W_LO + NS;
constexpr uint32_t PB = TW * 4;
constexpr uint32_t SEG_VALUE = 0xFF;

void kernel_main() {
    const uint32_t tab = get_arg_val<uint32_t>(0);
    const uint32_t tpl = get_arg_val<uint32_t>(1);
    const uint32_t hdr = get_arg_val<uint32_t>(2);
    const uint32_t hoff = get_arg_val<uint32_t>(3);
    const uint32_t start_v = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 1);
    const uint32_t base = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t hbuf = base + ((NROWS + MAXP) * PB);
    const auto T = TensorAccessor(t_args, tpl, PB);
    for (uint32_t i = 0; i < NROWS + MAXP; ++i) {
        noc_async_read(T.get_noc_addr(i), base + (i * PB), PB);
    }
    if constexpr (HAS_HDR) {
        const auto H = TensorAccessor(h_args, hdr, HPAGE);
        noc_async_read(H.get_noc_addr(0, hoff), hbuf, HDR_BYTES);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* hw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hbuf);
    for (uint32_t p = 0; p < MAXP; ++p) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + (p * PB));
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + ((NROWS + p) * PB));
        if (d[0] == 0) {
            continue;
        }
        bool any = false;
        uint32_t a = 0, b = 0;
        for (uint32_t j = 0; j < NS; ++j) {
            const uint32_t e = d[1 + (4 * j)];
            const uint32_t kind = e & 0xFFu;
            if (kind != 0) {
                const uint32_t seg = (e >> 8) & 0xFFu, sh = (e >> 16) & 0xFFu;
                uint32_t st = start_v;
                uint32_t en = 0;  // (kind 3: the header segment's actual_end; 0: none, end = start + C)
                if constexpr (HAS_HDR) {
                    if (seg != SEG_VALUE) {
                        st = hw[2 + (4 * seg)];  // (header: n, (slot, actual_start, actual_end, gws) x segments)
                        en = hw[3 + (4 * seg)];
                    }
                }
                const uint32_t cdiv = d[2 + (4 * j)], m = d[3 + (4 * j)], mul = d[4 + (4 * j)];
                const uint32_t c = st / cdiv;
                const uint32_t rem = st - (c * cdiv);
                uint32_t lo = 0, hi = 0;
                if (kind == 1) {
                    hi = ((c * m) >> sh) * mul;
                } else {
                    lo = c * m;
                    hi = (c + 1 + (rem > 0 ? 1 : 0)) * m;
                    if (kind == 3 && en != 0) {
                        const uint32_t cap = (en / mul) * mul;
                        const uint32_t e_ = cap < st + cdiv ? cap : st + cdiv;
                        hi = ((e_ + cdiv - 1) / cdiv) * m;
                    }
                }
                if (hi > lo) {
                    w[W_LO + j] = lo;
                    w[W_HI + j] = hi;
                } else {
                    w[W_SRC + j] = 0;
                    w[W_LO + j] = 0;
                    w[W_HI + j] = 0;
                }
            }
            const uint32_t lo = w[W_LO + j], hi = w[W_HI + j];
            if (hi > lo) {
                a = (any && a < lo) ? a : lo;
                b = b > hi ? b : hi;
                any = true;
            }
        }
        w[W_A] = a;
        w[W_B] = b;
    }
    const auto O = TensorAccessor(t_args, tab, PB);
    for (uint32_t i = 0; i < NROWS; ++i) {
        noc_async_write(base + (i * PB), O.get_noc_addr(i), PB);
    }
    noc_async_write_barrier();
}
