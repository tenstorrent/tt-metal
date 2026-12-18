// SPDX-License-Identifier: Apache-2.0
// HUB stage: the wide residual of one sublayer on H hub cores (README.md "Hub").
//
// Layout ("flat tiles"): the activation of RT row tiles x 96 [R,32] tiles is, byte for byte, RT x 3R 32x32 tiles;
// hub core h owns flat tiles [h*F, (h+1)*F) of every row tile.  Elementwise math is layout-free; the per-row sum of
// squares is P @ (sq @ J) (J ones, P[i][j] = (i % R == j % R)), since batch row b sits in flat-tile rows == b mod R.
//
//   head    [write: X_s <- alpha_s X_s + beta_s sum_c z_c]  read: a = sum_s c_s X_s;  sq = a^2
//   stats   part = sum_f sq_f @ J  -> every hub core (parts landing slot h);  rs = rsqrt(P @ sum_h part_h / D + eps)
//   norm    act = a * rs * gamma (bf16) -> multicast to the consumers' activation landing
//   tail    [write]   (TAIL_WRITE: wait the partials, update X in place)
//
// CBs (named compile-time args): x / xo (X in / out, same L1 tensor, fp32 [3][RT][F]), z (partials landing, L1
// tensor fp32 [4][RT][F], slot = source chip rank), gamma (fp32 [RT][F]), a, sq (fp32 [RT][F]), part (fp32 [RT]),
// parts (landing fp32 [H][RT]), j, p (fp32 1 tile), rs (fp32 [RT]), act (bf16 [RT][F]).
#pragma once

#include "fused_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef TRISC_MATH
#include "sfpu_hub.h"
#endif
#endif

namespace ncf::hub {

struct Cfg {
    static constexpr uint32_t x = get_named_compile_time_arg_val("hub_cb_x");
    static constexpr uint32_t xo = get_named_compile_time_arg_val("hub_cb_xo");
    static constexpr uint32_t z = get_named_compile_time_arg_val("hub_cb_z");
    static constexpr uint32_t gamma = get_named_compile_time_arg_val("hub_cb_gamma");
    static constexpr uint32_t a = get_named_compile_time_arg_val("hub_cb_a");
    static constexpr uint32_t sq = get_named_compile_time_arg_val("hub_cb_sq");
    static constexpr uint32_t part = get_named_compile_time_arg_val("hub_cb_part");
    static constexpr uint32_t parts = get_named_compile_time_arg_val("hub_cb_parts");
    static constexpr uint32_t j = get_named_compile_time_arg_val("hub_cb_j");
    static constexpr uint32_t p = get_named_compile_time_arg_val("hub_cb_p");
    static constexpr uint32_t rs = get_named_compile_time_arg_val("hub_cb_rs");
    static constexpr uint32_t act = get_named_compile_time_arg_val("hub_cb_act");
    static constexpr uint32_t RT = get_named_compile_time_arg_val("hub_rt");
    static constexpr uint32_t F = get_named_compile_time_arg_val("hub_f");
    static constexpr uint32_t H = get_named_compile_time_arg_val("hub_h");
    static constexpr uint32_t R = get_named_compile_time_arg_val("hub_r");
    static constexpr bool head_write = get_named_compile_time_arg_val("hub_head_write") == 1;
    static constexpr bool tail_write = get_named_compile_time_arg_val("hub_tail_write") == 1;
    static constexpr bool do_read = get_named_compile_time_arg_val("hub_read") == 1;
    // MoE blocks: a first read + norm (the shortcut u) of X before the head write (README "Hub", pre-read)
    static constexpr bool pre_read = get_named_compile_time_arg_val("hub_pre_read") == 1;
    static constexpr uint32_t NCOEF = pre_read ? 14 : 11;
    // test only: 0 normal; the activation carries 1 a, 2 rs, 3 gamma, 4 rs without the rsqrt (sum of squares),
    // 5 + h the parts tile of hub h
    static constexpr uint32_t debug = get_named_compile_time_arg_val("hub_debug");
    // reducer exchange (NCF_HUB_REDUCER): hub core r < RT reduces row tile r: every hub core sends its part tile r to
    // it; it sums the totals, takes the rsqrt and multicasts rs tile r into the rsl landing of every hub core
    // (H x RT + RT messages instead of H^2)
    static constexpr bool reducer = get_named_compile_time_arg_val("hub_reducer") == 1;
    static constexpr uint32_t red_rt = get_named_compile_time_arg_val("hub_red_rt");  // RT: not a reducer
    static constexpr bool is_red = reducer && red_rt < RT;
    // gamma_late (NCF_HUB_GAMMA_LATE): gamma read as F pages (identical for every row tile), issued at the start and
    // waited only after the statistics (DRAM is busy with the streamers then: the read took 3-11 us at B=16)
    static constexpr bool gamma_late = get_named_compile_time_arg_val("hub_gamma_late") == 1;
    static constexpr uint32_t rsl = get_named_compile_time_arg_val("hub_cb_rsl");
    static constexpr uint32_t rs_in = reducer ? rsl : rs;  // the norm's rs: the landing in reducer mode
    static constexpr bool totals = !reducer || is_red;
    static_assert(!(reducer && debug >= 5), "debug >= 5 (parts tiles in the act) needs the all-to-all exchange");
    static constexpr uint32_t NX = 3 * RT * F;
    static constexpr uint32_t NZ = 4 * RT * F;
    static constexpr uint32_t NA = RT * F;
    static constexpr uint32_t NG = gamma_late ? F : NA;  // gamma pages per read
    static constexpr uint32_t NPARTS = reducer ? H : H * RT;  // parts tiles per round (reducer: its row tile only)
};

// ---------------------------------------------------------------- NCRISC
// Per-core runtime args: z semaphore, z count, parts semaphore, gamma DRAM address, number of DRAM banks,
// first gamma page (fp32, interleaved pages of 4096 B: page q in bank q % banks at address + (q / banks) * 4096).
#if defined(COMPILE_FOR_NCRISC)
// fp32 constant tiles (bf16 inputs next to fp32 unpack-to-dest operands unpacked wrongly: every other element)
FORCE_INLINE void fill_f32_tile(uint32_t cb, uint32_t R, bool ones) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 32; ++i) {
        for (uint32_t jj = 0; jj < 32; ++jj) {
            const uint32_t off = ((i >> 4) * 2 + (jj >> 4)) * 256 + (i & 15) * 16 + (jj & 15);
            t[off] = (ones || (i % R) == (jj % R)) ? 0x3F800000u : 0u;
        }
    }
    cb_push_back(cb, 1);
}

FORCE_INLINE void reader(ArgCursor pc, Tracer& tr) {
    using C = Cfg;
    const uint32_t zsem = pc.next();
    const uint32_t zcount = pc.next();
    const uint32_t psem = pc.next();
    const uint32_t gaddr = pc.next();
    const uint32_t nbanks = pc.next();
    const uint32_t gpage = pc.next();
    const uint32_t gaddr_sc = pc.next();  // pre-read gamma (same page layout); 0 without pre-read
    const uint32_t rsem = pc.next();      // reducer mode: rs landing semaphore (one increment per round)
    // persistent X: hand it to compute
    cb_reserve_back(C::x, C::NX);
    cb_push_back(C::x, C::NX);
    if constexpr (C::do_read) {
        cb_reserve_back(C::j, 1);  // resident constant tiles (ResidualState.consts)
        cb_push_back(C::j, 1);
        cb_reserve_back(C::p, 1);
        cb_push_back(C::p, 1);
        // gamma CB holds 2 NG with pre-read: the pre-read's gamma first
        if constexpr (C::gamma_late) {  // issue both reads now, push after the statistics (gamma_ready)
            cb_reserve_back(C::gamma, (C::pre_read ? 2u : 1u) * C::NG);
            uint32_t dst = get_write_ptr(C::gamma);
            for (uint32_t g = 0; g < (C::pre_read ? 2u : 1u); ++g) {
                const uint32_t ga = (C::pre_read && g == 0) ? gaddr_sc : gaddr;
                for (uint32_t q = 0; q < C::NG; ++q) {
                    const uint32_t page = gpage + q;
                    noc_async_read(get_noc_addr_from_bank_id<true>(page % nbanks, ga + (page / nbanks) * 4096), dst,
                                   4096);
                    dst += 4096;
                }
            }
        } else {
            for (uint32_t g = 0; g < (C::pre_read ? 2u : 1u); ++g) {
                const uint32_t ga = (C::pre_read && g == 0) ? gaddr_sc : gaddr;
                cb_reserve_back(C::gamma, C::NA);
                uint32_t dst = get_write_ptr(C::gamma);
                for (uint32_t q = 0; q < C::NA; ++q) {
                    const uint32_t page = gpage + q;
                    noc_async_read(get_noc_addr_from_bank_id<true>(page % nbanks, ga + (page / nbanks) * 4096), dst,
                                   4096);
                    dst += 4096;
                }
                noc_async_read_barrier();
                cb_push_back(C::gamma, C::NA);
            }
            tr.mark(0x13);
        }
    }
    if constexpr (C::pre_read) {
        // parts landing round 0 (slots [0, H)); round 1 lands in slots [H, 2H): no race between the rounds
        if constexpr (C::totals) {
            cb_reserve_back(C::parts, C::NPARTS);
            noc_semaphore_wait_min(sem_ptr(resolve_sem(psem)), C::H);
            cb_push_back(C::parts, C::NPARTS);
        }
        if constexpr (C::reducer) {
            cb_reserve_back(C::rsl, C::RT);
            noc_semaphore_wait_min(sem_ptr(resolve_sem(rsem)), C::RT);
            cb_push_back(C::rsl, C::RT);
        }
        if constexpr (C::gamma_late) {
            noc_async_read_barrier();
            cb_push_back(C::gamma, C::NG);
            tr.mark(0x13);
        }
        tr.mark(0x14);
    }
    if constexpr (C::head_write) {
        cb_reserve_back(C::z, C::NZ);
        noc_semaphore_wait_min(sem_ptr(resolve_sem(zsem)), zcount);
        noc_semaphore_set(sem_ptr(resolve_sem(zsem)), 0);  // a global semaphore: nobody else resets it
        cb_push_back(C::z, C::NZ);
        tr.mark(0x10);
    }
    if constexpr (C::do_read) {
        if constexpr (C::totals) {
            cb_reserve_back(C::parts, C::NPARTS);
            noc_semaphore_wait_min(sem_ptr(resolve_sem(psem)), C::pre_read ? 2 * C::H : C::H);
            cb_push_back(C::parts, C::NPARTS);
        }
        if constexpr (C::reducer) {
            cb_reserve_back(C::rsl, C::RT);
            noc_semaphore_wait_min(sem_ptr(resolve_sem(rsem)), C::pre_read ? 2 * C::RT : C::RT);
            cb_push_back(C::rsl, C::RT);
        }
        if constexpr (C::gamma_late) {
            if constexpr (!C::pre_read) {
                noc_async_read_barrier();
                tr.mark(0x13);
            }
            cb_push_back(C::gamma, C::NG);
        }
        tr.mark(0x11);
    }
    if constexpr (C::tail_write) {
        cb_reserve_back(C::z, C::NZ);
        noc_semaphore_wait_min(sem_ptr(resolve_sem(zsem)), zcount);
        noc_semaphore_set(sem_ptr(resolve_sem(zsem)), 0);  // a global semaphore: nobody else resets it
        cb_push_back(C::z, C::NZ);
        tr.mark(0x12);
    }
}
#endif

// ---------------------------------------------------------------- BRISC
// Per-core runtime args: the partial's destination (Dest: the parts landing of every hub core, at slot h), then
// the activation: number of destinations, Dest words each (row_stride = bytes per row tile on the consumer; the
// address already offset by h * F * 2048).
#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE void writer(ArgCursor pc, Tracer& tr) {
    using C = Cfg;
    // per read round (pre-read first): the parts Dests, then the activation Dests
    for (uint32_t round = 0; round < (C::pre_read ? 2u : 1u) && C::do_read; ++round) {
        // the partial to every hub core's parts landing (unicasts: H multicasts serialised at ~4 us each at B=16)
        const uint32_t npd = pc.next();
        cb_wait_front(C::part, C::RT);
        for (uint32_t d = 0; d < npd; ++d) {
            Dest pd;
            pd.load(pc);
            if constexpr (C::reducer) {  // dest d: reducer of row tile d
                pd.write(get_read_ptr(C::part) + d * 4096, 0, 4096);
            } else {
                pd.write(get_read_ptr(C::part), 0, C::RT * 4096);
            }
            pd.signal();
        }
        cb_pop_front(C::part, C::RT);
        tr.mark(0x20 + 2 * round);
        // reducer mode, core 0: rs (RT tiles) to every hub core's rsl landing (slot = round); others: none
        const uint32_t nrd = pc.next();
        if constexpr (C::is_red) {
            cb_wait_front(C::rs, 1);
            for (uint32_t d = 0; d < nrd; ++d) {
                Dest rd;
                rd.load(pc);
                rd.write(get_read_ptr(C::rs), 0, 4096);
                rd.signal();
            }
            cb_pop_front(C::rs, 1);
            tr.mark(0x28 + round);
        }
        const uint32_t nd = pc.next();
        cb_wait_front(C::act, C::NA);
        const uint32_t src = get_read_ptr(C::act);
        for (uint32_t d = 0; d < nd; ++d) {
            Dest e;
            e.load(pc);
            for (uint32_t r = 0; r < C::RT; ++r) {
                e.write(src + r * C::F * 2048, r * e.row_stride, C::F * 2048);
            }
            e.signal();
        }
        cb_pop_front(C::act, C::NA);
        tr.mark(0x21 + 2 * round);
    }
}
#endif

// ---------------------------------------------------------------- TRISC
// Common runtime args: alpha[3], beta[3], c[3] (fp32 bits), 1/D, eps.
#if defined(COMPILE_FOR_TRISC)
FORCE_INLINE void load_coeffs(ArgCursor& c, uint32_t* w) {
    for (uint32_t i = 0; i < Cfg::NCOEF; ++i) {
        w[i] = c.next();
    }
}

FORCE_INLINE void write_pass(const uint32_t* w, bool fused_read) {
    using C = Cfg;
    cb_wait_front(C::z, C::NZ);
    cb_reserve_back(C::xo, C::NX);
    if (fused_read) {
        cb_reserve_back(C::a, C::NA);
        cb_reserve_back(C::sq, C::NA);
    }
    for (uint32_t i = 0; i < C::NA; ++i) {
        tile_regs_acquire();
        copy_init(C::z);
        for (uint32_t c = 0; c < 4; ++c) {
            copy_tile(C::z, c * C::NA + i, c);
        }
        copy_init(C::x);
        for (uint32_t s = 0; s < 3; ++s) {
            copy_tile(C::x, s * C::NA + i, 4 + s);
        }
        MATH(({
            ncf_sfpu::Coeffs k;
            for (uint32_t q = 0; q < 3; ++q) {
                k.alpha[q] = w[q];
                k.beta[q] = w[3 + q];
                k.c[q] = w[6 + q];
            }
            ncf_sfpu::hub_sfpu_init();
            if (fused_read) {
                ncf_sfpu::write_read(k);
            } else {
                ncf_sfpu::write(k);
            }
        }));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(C::xo);
        for (uint32_t s = 0; s < 3; ++s) {
            pack_tile<true>(4 + s, C::xo, s * C::NA + i);
        }
        if (fused_read) {
            pack_reconfig_data_format(C::a);
            pack_tile<true>(7, C::a, i);
            pack_reconfig_data_format(C::sq);
            pack_tile<true>(0, C::sq, i);
        }
        tile_regs_release();
    }
    cb_push_back(C::xo, C::NX);
    cb_pop_front(C::z, C::NZ);
    if (fused_read) {
        cb_push_back(C::a, C::NA);
        cb_push_back(C::sq, C::NA);
    }
}

// read: a = sum_s c_s X_s, sq = round(a^2) (X stays in its CB)
FORCE_INLINE void read_pass(const uint32_t* c) {
    using C = Cfg;
    cb_reserve_back(C::a, C::NA);
    cb_reserve_back(C::sq, C::NA);
    for (uint32_t i = 0; i < C::NA; ++i) {
        tile_regs_acquire();
        copy_init(C::x);
        for (uint32_t s = 0; s < 3; ++s) {
            copy_tile(C::x, s * C::NA + i, s);
        }
        MATH(({
            ncf_sfpu::Coeffs k;
            for (uint32_t q = 0; q < 3; ++q) {
                k.c[q] = c[q];
            }
            ncf_sfpu::hub_sfpu_init();
            ncf_sfpu::read(k);
        }));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(C::a);
        pack_tile<true>(3, C::a, i);
        pack_reconfig_data_format(C::sq);
        pack_tile<true>(4, C::sq, i);
        tile_regs_release();
    }
    cb_push_back(C::a, C::NA);
    cb_push_back(C::sq, C::NA);
}

// stats over the hub cores, rsqrt, normalize with the next gamma -> act (w: the coefficients, w[9] 1/D, w[10] eps;
// mk: trace mark offset of the round)
FORCE_INLINE void stats_norm(const uint32_t* w, Tracer& tr, uint32_t mk) {
    using C = Cfg;
    // stats: per row tile, the row sums of this core's squares
    cb_wait_front(C::sq, C::NA);
    cb_wait_front(C::j, 1);
    cb_reserve_back(C::part, C::RT);
    // compute-kernel inits do not reconfigure unpacker formats here (no sentinel): switch srcA/srcB from the
    // unpack-to-dest fp32 operands to the matmul operands explicitly, and back before the next copies
    reconfig_data_format(C::j, C::sq);
    for (uint32_t r = 0; r < C::RT; ++r) {
        matmul_init(C::sq, C::j);  // per row tile: the rounding below changes math state
        tile_regs_acquire();
        for (uint32_t f = 0; f < C::F; ++f) {
            matmul_tiles(C::sq, C::j, r * C::F + f, 0, 0);
        }
        // the partial feeds the totals matmul, which unpacks TF32: round (truncation biased the norm)
        MATH(({
            ncf_sfpu::hub_sfpu_init();
            ncf_sfpu::round_tf32_tile(0);
        }));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(C::part);
        pack_tile<true>(0, C::part, r);
        tile_regs_release();
    }
    cb_push_back(C::part, C::RT);
    cb_pop_front(C::sq, C::NA);
    tr.mark(0x32 + mk);
    // totals over the hub cores, rsqrt (reducer mode: the reducers only, row tile red_rt)
    if constexpr (C::totals) {
    constexpr uint32_t r0 = C::reducer ? C::red_rt : 0;
    constexpr uint32_t r1 = C::reducer ? C::red_rt + 1 : C::RT;
    cb_wait_front(C::parts, C::NPARTS);
    cb_wait_front(C::p, 1);
    cb_reserve_back(C::rs, r1 - r0);
    for (uint32_t r = r0; r < r1; ++r) {
        reconfig_data_format(C::parts, C::p);
        matmul_init(C::p, C::parts);  // again per row tile: the rsqrt SFPU init below changes math state
        tile_regs_acquire();
        for (uint32_t h = 0; h < C::H; ++h) {
            matmul_tiles(C::p, C::parts, 0, C::reducer ? h : h * C::RT + r, 0);
        }
        if constexpr (C::debug != 4) {
            MATH(({
                ncf_sfpu::rms_init();
                ncf_sfpu::rms(w[9], w[10]);
            }));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(C::rs);
        pack_tile<true>(0, C::rs, r - r0);
        tile_regs_release();
    }
    cb_push_back(C::rs, r1 - r0);
    if constexpr (C::debug < 5) {
        cb_pop_front(C::parts, C::NPARTS);
    }
    }
    tr.mark(0x33 + mk);
    // normalize
    reconfig_data_format_srca(C::a);
    cb_wait_front(C::a, C::NA);
    cb_wait_front(C::rs_in, C::RT);
    cb_wait_front(C::gamma, C::NG);
    cb_reserve_back(C::act, C::NA);
    for (uint32_t r = 0; r < C::RT; ++r) {
        for (uint32_t f = 0; f < C::F; ++f) {
            const uint32_t i = r * C::F + f;
            tile_regs_acquire();
            copy_init(C::a);
            copy_tile(C::a, i, 0);
            copy_init(C::rs_in);
            copy_tile(C::rs_in, r, 1);
            copy_init(C::gamma);
            copy_tile(C::gamma, C::gamma_late ? f : i, 2);
            if constexpr (C::debug >= 5) {
                reconfig_data_format_srca(C::parts);
                copy_init(C::parts);
                copy_tile(C::parts, (C::debug - 5) * C::RT + r, 1);
                reconfig_data_format_srca(C::a);
            }
            if constexpr (C::debug == 0) {
                MATH(({
                    ncf_sfpu::hub_sfpu_init();
                    ncf_sfpu::scale2();
                }));
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(C::act);
            constexpr uint32_t src = C::debug == 0 ? 0 : (C::debug >= 4 ? 1 : C::debug - 1);
            pack_tile<true>(src, C::act, i);
            tile_regs_release();
        }
    }
    cb_push_back(C::act, C::NA);
    cb_pop_front(C::a, C::NA);
    cb_pop_front(C::rs_in, C::RT);
    cb_pop_front(C::gamma, C::NG);
    if constexpr (C::debug >= 5) {
        cb_pop_front(C::parts, C::H * C::RT);
    }
    tr.mark(0x34 + mk);
}

FORCE_INLINE void compute(ArgCursor cc, Tracer& tr) {
    using C = Cfg;
    uint32_t w[C::NCOEF];
    load_coeffs(cc, w);
    compute_kernel_hw_startup(C::x, C::x, C::a);
    cb_wait_front(C::x, C::NX);
    tr.mark(0x30);
    if constexpr (C::pre_read) {
        read_pass(&w[11]);
        tr.mark(0x36);
        stats_norm(w, tr, 0x10);  // marks 0x42..0x44
    }
    if constexpr (C::do_read) {
        if constexpr (C::head_write) {
            write_pass(w, true);
        } else {
            read_pass(&w[6]);
        }
        tr.mark(0x31);
        stats_norm(w, tr, 0);
    }
    if constexpr (C::tail_write) {
        write_pass(w, false);
        tr.mark(0x35);
    }
}
#endif

}  // namespace ncf::hub
