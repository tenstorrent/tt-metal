// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts, all experts of a layer in one program (tt/prefill_moe.py).
//
// xs  [R, 2048] bf16 TILE: token rows grouped by expert, every expert's rows starting on a row tile.
// Wegu [E, 2048, 512] bfp8 (per expert [gate local 256 | up local 256]), Wed [E, 256, 2048] bfp8 (decode format).
// dn  [R, 2048] bf16 TILE: dn = (silu(x @ Wg) * (x @ Wu)) @ Wd per row, for the row tiles of each item.
//
// Item = (first row tile rt0, expert e, row tiles mt <= 4), listed per core in runtime args
// [n_items, rt0, e, mt, rt0, e, mt, ...] (fixed length). Per item on one core:
//   gate/up: x block (mt x 64 tiles) resident; for n < 8: DST (full sync, 8 fp32 tiles) rows m of gate col n in
//            slot m and up col n+8 in slot 4+m, accumulated over K = 64 tiles; act = silu(g) * u -> bf16 L1.
//   down:    act (mt x 8) resident; for ng < 32: 2 output columns x mt rows accumulated over K = 8 tiles.
// Bank rotation: expert e's gate/up tiles of column n all sit in DRAM bank n % 8 (and its down tiles of column pair
//   ng in banks 2ng, 2ng+1), so every core walking n (ng) in the same order hit one bank at a time; each item starts
//   at n = e % 8 (ng = e % 32) instead.
// DEVITEMS=1: the item list is row core_index (per-core runtime arg 0) of a uint32 [NC, 128] DRAM table written by
//   kernels/prefill_route.cpp (no host routing); NCRISC reads it once into cb_it (TRISC) and cb_itb (BRISC).
// GATHER=1: instead of xs, the token rows are read in place from x_rm [Tp, 2048] bf16 ROW_MAJOR by gidx
//   ([R/32, 32] uint32, token of each row) and tilized on TRISC (no gathered copy of the rows in DRAM).
#include "common.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tilize.h"
#endif

using namespace q4;

constexpr uint32_t GATHER = NCT("gather");
constexpr uint32_t DEVITEMS = NCT("devitems");
constexpr uint32_t cb_it = NCT("cb_it"), cb_itb = NCT("cb_itb");
constexpr uint32_t cb_xrm = NCT("cb_xrm"), cb_gi = NCT("cb_gi");
constexpr uint32_t cb_x = NCT("cb_x"), cb_w = NCT("cb_w"), cb_act = NCT("cb_act"), cb_wd = NCT("cb_wd"),
                   cb_out = NCT("cb_out");
constexpr uint32_t ABLATE = NCT("ablate");  // profiling only: 1 = no math, 2 = no weight reads
constexpr uint32_t KT = 64;  // hidden 2048 / 32
constexpr uint32_t NI = 8;   // local intermediate 256 / 32
constexpr uint32_t KC = 16;  // K tiles per weight chunk (gate/up)
constexpr uint32_t NG = 32;  // down output column pairs (2048 / 64)

#if defined(COMPILE_FOR_TRISC)
#define IV(j) (DEVITEMS ? read_tile_value(cb_it, 0, (j)) : get_arg_val<uint32_t>(j))
#else
#define IV(j) (DEVITEMS ? itp[(j)] : get_arg_val<uint32_t>(j))
#endif

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    volatile tt_l1_ptr uint32_t* itp = nullptr;
    if constexpr (DEVITEMS) {
        const uint32_t a_it = get_common_arg_val<uint32_t>(4), ci = get_arg_val<uint32_t>(0);
        const InterleavedAddrGen<true> g{.bank_base_address = a_it, .page_size = 512};
        cb_reserve_back(cb_it, 1);
        cb_reserve_back(cb_itb, 1);
        noc_async_read(get_noc_addr(ci, g), get_write_ptr(cb_it), 512);
        noc_async_read(get_noc_addr(ci, g), get_write_ptr(cb_itb), 512);
        noc_async_read_barrier();
        itp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_it));
        cb_push_back(cb_it, 1);
        cb_push_back(cb_itb, 1);
    }
#elif defined(COMPILE_FOR_BRISC)
    volatile tt_l1_ptr uint32_t* itp = nullptr;
    if constexpr (DEVITEMS) {
        cb_wait_front(cb_itb, 1);
        itp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_itb));
    }
#else
    if constexpr (DEVITEMS) {
        cb_wait_front(cb_it, 1);
    }
#endif
    const uint32_t n_items = IV(0);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_x = get_common_arg_val<uint32_t>(0), a_wgu = get_common_arg_val<uint32_t>(1),
                   a_wd = get_common_arg_val<uint32_t>(2), a_gi = get_common_arg_val<uint32_t>(3);
    const uint32_t tx = get_tile_size(cb_x), tw = get_tile_size(cb_w), twd = get_tile_size(cb_wd);
    const InterleavedAddrGenFast<true> gx{
        .bank_base_address = a_x, .page_size = tx, .data_format = get_dataformat(cb_x)};
    const InterleavedAddrGenFast<true> gw{
        .bank_base_address = a_wgu, .page_size = tw, .data_format = get_dataformat(cb_w)};
    const InterleavedAddrGenFast<true> gd{
        .bank_base_address = a_wd, .page_size = twd, .data_format = get_dataformat(cb_wd)};
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t rt0 = IV(1 + 3 * it), e = IV(2 + 3 * it), mt = IV(3 + 3 * it);
        if constexpr (GATHER) {
            const InterleavedAddrGen<true> gg{.bank_base_address = a_gi, .page_size = 128};
            const InterleavedAddrGen<true> gr{.bank_base_address = a_x, .page_size = KT * 64};
            const uint32_t gl1 = get_write_ptr(cb_gi);
            for (uint32_t m = 0; m < mt; m++) {
                noc_async_read(get_noc_addr(rt0 + m, gg), gl1 + m * 128, 128);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* gi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gl1);
            for (uint32_t m = 0; m < mt; m++) {
                cb_reserve_back(cb_xrm, KT);
                const uint32_t l1 = get_write_ptr(cb_xrm);
                for (uint32_t r = 0; r < 32; r++) {
                    noc_async_read(get_noc_addr(gi[m * 32 + r], gr), l1 + r * KT * 64, KT * 64);
                }
                noc_async_read_barrier();
                cb_push_back(cb_xrm, KT);
            }
        } else {
            cb_reserve_back(cb_x, 4 * KT);
            uint32_t l1 = get_write_ptr(cb_x);
            for (uint32_t m = 0; m < mt; m++) {
                for (uint32_t k = 0; k < KT; k++) {
                    noc_async_read_tile((rt0 + m) * KT + k, gx, l1 + (m * KT + k) * tx);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 4 * KT);
        }
        const uint32_t wbase = e * KT * 2 * NI;
        for (uint32_t ni = 0; ni < NI; ni++) {
            const uint32_t n = (ni + e) % NI;  // bank rotation (see header)
            for (uint32_t kc = 0; kc < KT / KC; kc++) {
                cb_reserve_back(cb_w, 2 * KC);
                uint32_t a = get_write_ptr(cb_w);
                for (uint32_t k = 0; k < KC; k++) {
                    const uint32_t p = wbase + (kc * KC + k) * 2 * NI + n;
                    if constexpr (ABLATE != 2) {
                        noc_async_read_tile(p, gw, a);
                        noc_async_read_tile(p + NI, gw, a + tw);
                    }
                    a += 2 * tw;
                }
                noc_async_read_barrier();
                cb_push_back(cb_w, 2 * KC);
            }
        }
        const uint32_t dbase = e * NI * KT;
        for (uint32_t gi_ = 0; gi_ < NG; gi_++) {
            const uint32_t ng = (gi_ + e) % NG;
            cb_reserve_back(cb_wd, 2 * NI);
            uint32_t a = get_write_ptr(cb_wd);
            for (uint32_t k = 0; k < NI; k++) {
                if constexpr (ABLATE != 2) {
                    noc_async_read_tile(dbase + k * KT + 2 * ng, gd, a);
                    noc_async_read_tile(dbase + k * KT + 2 * ng + 1, gd, a + twd);
                }
                a += 2 * twd;
            }
            noc_async_read_barrier();
            cb_push_back(cb_wd, 2 * NI);
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_out = get_common_arg_val<uint32_t>(0);
    const uint32_t to = get_tile_size(cb_out);
    const InterleavedAddrGenFast<true> go{
        .bank_base_address = a_out, .page_size = to, .data_format = get_dataformat(cb_out)};
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t rt0 = IV(1 + 3 * it), e = IV(2 + 3 * it), mt = IV(3 + 3 * it);
        for (uint32_t gi_ = 0; gi_ < NG; gi_++) {
            const uint32_t ng = (gi_ + e) % NG;
            cb_wait_front(cb_out, 8);
            const uint32_t l1 = get_read_ptr(cb_out);
            for (uint32_t m = 0; m < mt; m++) {
                noc_async_write_tile((rt0 + m) * KT + 2 * ng, go, l1 + (m * 2) * to);
                noc_async_write_tile((rt0 + m) * KT + 2 * ng + 1, go, l1 + (m * 2 + 1) * to);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 8);
        }
    }
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_x, cb_w, cb_act);
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t mt = IV(3 + 3 * it), e = IV(2 + 3 * it);
        if constexpr (GATHER) {
            for (uint32_t m = 0; m < 4; m++) {
                cb_reserve_back(cb_x, KT);
                if (m < mt) {
                    cb_wait_front(cb_xrm, KT);
                    // the previous item left srcA = bfp8 (down weights): set bf16 for the tilize unpack
                    reconfig_data_format(cb_xrm, cb_xrm);
                    pack_reconfig_data_format(cb_x);
                    tilize_init(cb_xrm, KT, cb_x);
                    tilize_block(cb_xrm, KT, cb_x);
                    tilize_uninit(cb_xrm, cb_x);
                    cb_pop_front(cb_xrm, KT);
                }
                cb_push_back(cb_x, KT);
            }
        }
        cb_wait_front(cb_x, 4 * KT);
        cb_reserve_back(cb_act, 4 * NI);
        for (uint32_t ni = 0; ni < NI; ni++) {
            const uint32_t n = (ni + e) % NI;
            tile_regs_acquire();
            cfg_mm(cb_x, cb_w, cb_act);
            matmul_init(cb_x, cb_w);
            for (uint32_t kc = 0; kc < KT / KC; kc++) {
                cb_wait_front(cb_w, 2 * KC);
                for (uint32_t k = 0; k < KC && ABLATE != 1; k++) {
                    for (uint32_t m = 0; m < mt; m++) {
                        matmul_tiles(cb_x, cb_w, m * KT + kc * KC + k, 2 * k, m);
                        matmul_tiles(cb_x, cb_w, m * KT + kc * KC + k, 2 * k + 1, 4 + m);
                    }
                }
                cb_pop_front(cb_w, 2 * KC);
            }
            silu_tile_init();
            for (uint32_t m = 0; m < mt; m++) {
                silu_tile(m);
            }
            mul_binary_tile_init();
            for (uint32_t m = 0; m < mt; m++) {
                mul_binary_tile(m, 4 + m, m);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t m = 0; m < mt; m++) {
                pack_to(m, cb_act, m * NI + n);
            }
            tile_regs_release();
        }
        cb_push_back(cb_act, 4 * NI);
        cb_pop_front(cb_x, 4 * KT);
        cb_wait_front(cb_act, 4 * NI);
        for (uint32_t ng = 0; ng < NG; ng++) {
            cb_reserve_back(cb_out, 8);
            tile_regs_acquire();
            cfg_mm(cb_act, cb_wd, cb_out);
            matmul_init(cb_act, cb_wd);
            cb_wait_front(cb_wd, 2 * NI);
            for (uint32_t k = 0; k < NI && ABLATE != 1; k++) {
                for (uint32_t m = 0; m < mt; m++) {
                    matmul_tiles(cb_act, cb_wd, m * NI + k, 2 * k, 2 * m);
                    matmul_tiles(cb_act, cb_wd, m * NI + k, 2 * k + 1, 2 * m + 1);
                }
            }
            cb_pop_front(cb_wd, 2 * NI);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t m = 0; m < 2 * mt; m++) {
                pack_to(m, cb_out, m);
            }
            tile_regs_release();
            cb_push_back(cb_out, 8);
        }
        cb_pop_front(cb_act, 4 * NI);
    }
#endif
}
