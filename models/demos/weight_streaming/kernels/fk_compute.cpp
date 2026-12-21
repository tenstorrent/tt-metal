// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream, full K (stream.py with GroupConfig.fk): a group core's compute. Core (c, r) of a 5 x 5 group, j =
// 5 c + r. The lane's experts in the chip's compute order (order entry n: expert | weight slot s << 16 | overlap <<
// 24), each expert's weights read from slot s of the K-slot weight CBs (use_slot). Before expert n the downs of every
// row so far are drained - n - 1 finished on its own, its slot free without n's weights - unless the schedule marks the
// boundary for cross-expert overlap (bit 24): then n - 1's last downs run inside n's first rows. Per row tile:
//   tilize: this core's x blocks (block r of the rows q with q % 5 == c; CB 7 row-major from the BRISC's gather ->
//     CB 8, which the BRISC sends to the hub's x ring). The row about to be computed needs its block (blocking); the
//     blocks of the rows up to TL ahead are tilized only once their gather has landed and CB 8 has room - the unpacker
//     peeks both and tells math and pack the count by mailbox - so a late gather does not stall the core's compute.
//   gate/up (owners, r < 4): the row's 5 x blocks (CB 0, BK tiles each, from the group's multicasts) x this core's pair
//     over the whole K (CB 1: K x (gate, up)) accumulated in DEST, SwiGLU on the packer -> the row's h tile (CB 16).
//   down: once DN_LAG further rows are done (or the expert's rows are done), the h row (CB 2, 20 tiles from the hub's
//     multicast) x this core's down columns (CB 3) -> the row tile pack-untilized into CB 17 for the NCRISC's row
//     writes; DEST's untilize remap is on for the whole kernel. Row 4 runs only the tilize and the downs.
// CT: 0 OWN, 1 KTD (h tiles a row), 2 DCOLS, 3 DB (down block width), 4 counts (L1), 5 TL, 6 the compute order (L1),
//     7 DN_LAG, 8 BK, 9 XB (x blocks a row), 10 CB 8 pages. RT: 0 stamps (word 0 start, 63 end), 1 j, 2 the lane's
//     experts.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack_untilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/expert_activation.hpp"
#include "glu.hpp"
#include "rowts.hpp"

constexpr uint32_t xr_cb = tt::CBIndex::c_0;
constexpr uint32_t w_cb = tt::CBIndex::c_1;
constexpr uint32_t hr_cb = tt::CBIndex::c_2;
constexpr uint32_t wd_cb = tt::CBIndex::c_3;
constexpr uint32_t xrm_cb = tt::CBIndex::c_7;
constexpr uint32_t xst_cb = tt::CBIndex::c_8;
constexpr uint32_t h_cb = tt::CBIndex::c_16;
constexpr uint32_t y_cb = tt::CBIndex::c_17;

constexpr bool OWN = get_compile_time_arg_val(0) != 0;
constexpr uint32_t ktd = get_compile_time_arg_val(1);
constexpr uint32_t dcols = get_compile_time_arg_val(2);
constexpr uint32_t DB = get_compile_time_arg_val(3);
constexpr uint32_t counts_l1 = get_compile_time_arg_val(4);
constexpr uint32_t TL = get_compile_time_arg_val(5);
constexpr uint32_t order_l1 = get_compile_time_arg_val(6);
constexpr uint32_t DN_LAG = get_compile_time_arg_val(7);
constexpr uint32_t BK = get_compile_time_arg_val(8);
constexpr uint32_t XB = get_compile_time_arg_val(9);
constexpr uint32_t XSTP = get_compile_time_arg_val(10);  // CB 8 pages
constexpr uint32_t NTR = 5;  // x rows are dealt q % 5 to the group's columns (core (c, r): K block r)
// any KT (GroupConfig.fk_bk / fk_bkl): x blocks of BK tiles (the x ring's slots), the last block BKL; a tilizer's own
// block BKT; a slot's gate/up and down tiles WGU / WDN, padded to whole packets (GroupConfig.slice_tiles)
#ifndef FK_BKL
#define FK_BKL BK
#endif
#ifndef FK_BKT
#define FK_BKT BK
#endif
constexpr uint32_t BKL = FK_BKL, BKT = FK_BKT;
#ifdef FK_WGU
constexpr uint32_t WGU = FK_WGU, WDN = FK_WDN;
#else
constexpr uint32_t WGU = OWN ? 2 * BK * XB : 0, WDN = ktd * dcols;
#endif
constexpr bool DN = dcols > 0;  // (the x hub, core 24, runs no downs: it only tilizes)
#ifndef FK_ROWMOP
#define FK_ROWMOP 1
#endif
// the matmuls as matmul_block_k with the row MOP (Blackhole: one math MOP per K step, the DEST offset written once a
// call): 1 x 2 gate/up 18.14 -> 17.36 cycles a tile product, 1 x 3 downs 17.5 -> 16.3-16.7 (ws_expert test_mm_bench_k)
constexpr bool ROW_MOP = FK_ROWMOP != 0;
static_assert(dcols % DB == 0);

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// WS_PROF: each TRISC charges the cycles of the marked waits and sections to zw[], written at the end to stamp words
// 160 (UNPACK), 176 (MATH), 192 (PACK) + slot; slot 15 the thread's total. Slots: 0 gate/up weights wait, 1 x block
// wait, 2 h row wait, 3 down weights wait (down row), 5 tilize, 6 down weights wait (pop), 7 gate/up row, 8 down
// block, 11 result row space, 12 h space
#ifdef STREAM_PROF
uint32_t zw[16] = {0};
#define ZW(i, ...)                  \
    do {                            \
        const uint32_t t_ = wall(); \
        __VA_ARGS__;                \
        zw[i] += wall() - t_;       \
    } while (0)
#else
#define ZW(i, ...) __VA_ARGS__
#endif

volatile uint32_t* counts = reinterpret_cast<volatile uint32_t*>(counts_l1);
uint32_t nexp_g;
volatile uint32_t* order = reinterpret_cast<volatile uint32_t*>(order_l1);
FORCE_INLINE uint32_t rows_of(uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; }
// point a weight CB's read side at slot s (CB of K slots x `tiles` tiles; read pointers in 16-byte units)
FORCE_INLINE void use_slot(uint32_t cb, uint32_t s, uint32_t tiles) {
    UNPACK({
        auto& c = get_local_cb_interface(cb);
        c.fifo_rd_ptr = c.fifo_limit - c.fifo_size + s * tiles * c.fifo_page_size;
    });
}

uint32_t mst = 2;  // the matmul configured for: 0 gate/up, 1 down, 2 neither (needs a full init)
// x block kb (BK tiles at CB 0's front, the last block's first BKL real) x the pair's gate / up tiles of that block
// -> DEST 0 / 1
FORCE_INLINE void mm_gu(uint32_t kb) {
    const uint32_t kt = kb == XB - 1 ? BKL : BK;
    if constexpr (ROW_MOP) {
        matmul_block_k<true>(xr_cb, w_cb, 0, kb * BK * 2, 0, false, 2, 1, BK, kt, 2);
    } else {
        for (uint32_t k = 0; k < kt; ++k) {
            matmul_block(xr_cb, w_cb, k, (kb * BK + k) * 2, 0, false, 2, 1, BK);
        }
    }
}
// the h row (KTD tiles) x down columns [b DB, b DB + DB) -> DEST 0 .. DB - 1
FORCE_INLINE void mm_down(uint32_t b) {
    if constexpr (ROW_MOP) {
        matmul_block_k<true>(hr_cb, wd_cb, 0, b * DB, 0, false, DB, 1, ktd, ktd, dcols);
    } else {
        for (uint32_t k = 0; k < ktd; ++k) {
            matmul_block(hr_cb, wd_cb, k, k * dcols + b * DB, 0, false, DB, 1, ktd);
        }
    }
}

FORCE_INLINE void to_gu() {
    if (mst == 2) {
        reconfig_data_format(w_cb, xr_cb);
        matmul_block_init<ROW_MOP>(xr_cb, w_cb, false, 2, 1, BK);
    } else if (mst == 1) {
        reconfig_data_format(w_cb, xr_cb);
        matmul_block_init<ROW_MOP>(xr_cb, w_cb, false, 2, 1, BK);
    }
    mst = 0;
}
FORCE_INLINE void to_dn() {
    if (mst != 1) {
        reconfig_data_format(wd_cb, hr_cb);
        matmul_block_init<ROW_MOP>(hr_cb, wd_cb, false, DB, 1, ktd);
    }
    mst = 1;
}

// the down weights of an expert are popped once all its rows' downs ran (wd_end: the rows up to and including expert
// wd_n)
uint32_t consumed = 0, wd_n = 0, wd_end = 0;
FORCE_INLINE void pop_finished_down(uint32_t upto_n) {
    if constexpr (!DN) {
        return;
    }
    while (wd_n < upto_n && consumed >= wd_end) {
        use_slot(wd_cb, (order[wd_n] >> 16) & 0xFF, WDN);
        ZW(6, cb_wait_front(wd_cb, WDN));
        cb_pop_front(wd_cb, WDN);
        ++wd_n;
        if (wd_n < nexp_g) {
            wd_end += rows_of(wd_n);
        }
    }
}

// (UNPACK peeks: has the h row landed? broadcast to math and pack by mailbox, so all three take the same branch)
FORCE_INLINE bool h_ready() {
    uint32_t r = 0;
    UNPACK(({
        const uint16_t rec = (uint16_t)reg_read((uint32_t)get_cb_tiles_received_ptr(hr_cb));
        r = (uint16_t)(rec - (uint16_t)get_local_cb_interface(hr_cb).tiles_acked) >= ktd;
        mailbox_write(ckernel::ThreadId::MathThreadId, r);
        mailbox_write(ckernel::ThreadId::PackThreadId, r);
    }));
    MATH((r = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    PACK((r = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    return r != 0;
}

// idle(): work to do while the h row is not in (row 4's tilize under FK_T4; else nothing: a blocking wait)
template <typename F>
FORCE_INLINE void down_row(F&& idle) {
    if constexpr (!DN) {
        return;
    } else {
        ZW(2, while (!idle.none && !h_ready()) { idle(); } cb_wait_front(hr_cb, ktd));
        UNPACK(RTS(4, consumed));
        use_slot(wd_cb, (order[wd_n] >> 16) & 0xFF, WDN);
        ZW(3, cb_wait_front(wd_cb, WDN));
        to_dn();
        pack_reconfig_data_format(y_cb);
        ZW(11, cb_reserve_back(y_cb, dcols));
        pack_untilize_dest_init<DB, dcols, false, TILE_C_DIM, false, false /*configure_remap*/>(y_cb);
        ZW(
            8, for (uint32_t b = 0; b < dcols / DB; ++b) {
                tile_regs_acquire();
                mm_down(b);
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<DB, dcols>(y_cb, 1, b);
                tile_regs_release();
            });
        pack_untilize_uninit(y_cb);
        cb_pop_front(hr_cb, ktd);
        cb_push_back(y_cb, dcols);
        PACK(RTS(5, consumed));
        ++consumed;
    }
}

// the gate/up of one row (owners): the 5 x blocks against the pair's K x (gate, up) tiles, accumulated in DEST 0 / 1,
// SwiGLU on the packer into DEST 0, packed as the row's h tile
FORCE_INLINE void gu_row(uint32_t q) {
    to_gu();
    ZW(12, cb_reserve_back(h_cb, 1));
    tile_regs_acquire();
    for (uint32_t kb = 0; kb < XB; ++kb) {
        ZW(1, cb_wait_front(xr_cb, BK));
        if (kb == 0) {
            UNPACK(RTS(0, q));
        }
        mm_gu(kb);
        cb_pop_front(xr_cb, BK);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(h_cb);
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    ws_glu::tile_pair<2>(0);
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile(0, h_cb);
    tile_regs_release();
    cb_push_back(h_cb, 1);
    PACK(RTS(3, q));
}

void kernel_main() {
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    nexp_g = get_arg_val<uint32_t>(2);
    if constexpr (DN) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(hr_cb, wd_cb, y_cb);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(xrm_cb, xrm_cb, xst_cb);  // (the x hub only tilizes)
    }
    MATH((llk_math_reconfig_remap(true)));  // (DEST's untilize remap on once: the down rows pack-untilize)
    ws_glu::init<2>();
    while (counts[0] == 0) {
    }
    UNPACK(stamps[0] = wall());
#ifdef STREAM_PROF
    const uint32_t zt0 = wall();
#endif
    uint32_t total_rows = 0;
    for (uint32_t n = 0; n < nexp_g; ++n) {
        total_rows += rows_of(n);
    }
    RTS_INIT(total_rows);
    DataflowBuffer xrm_dfb(xrm_cb), xst_dfb(xst_cb);
    uint32_t xq = 0, tb = 0;  // tb: own blocks tilized
    uint16_t x_iss = 0;       // (UNPACK) CB 8 pages issued
#ifdef FK_T4
    // (row 4 tilizes: core (c, 4) block c of every row; the owners none)
#ifdef FK_FEED
    const bool TIL = get_arg_val<uint32_t>(1) % 5 == 4 && get_arg_val<uint32_t>(1) / 5 < FK_XA;  // (the feeder's rest)
#else
    const bool TIL = get_arg_val<uint32_t>(1) % 5 == 4;
#endif
    auto own_before = [&](uint32_t n) { return TIL ? n : 0u; };
#else
    const uint32_t M = get_arg_val<uint32_t>(1) / 5;  // (core (c, r) tilizes block r of the rows q % 5 == c)
    auto own_before = [&](uint32_t n) { return (n + NTR - 1 - M) / NTR; };  // own rows q < n (q % 5 == M)
#endif
    // tilize this core's blocks: every own row q <= force (blocking), then, without blocking, those whose gather has
    // landed (CB 7) and that fit in CB 8, up to row ahead
    auto tilize_step = [&](uint32_t force, uint32_t ahead) {
        auto lim = [&](uint32_t q) { return own_before(q + 1 < total_rows ? q + 1 : total_rows); };
        const uint32_t fb = (force == ~0u || lim(force) <= tb) ? 0 : lim(force) - tb;
        const uint32_t wb = lim(ahead) > tb ? lim(ahead) - tb : 0;
        uint32_t nb = fb;
        if (wb > fb) {
            UNPACK(({
                const uint16_t rec7 = (uint16_t)reg_read((uint32_t)get_cb_tiles_received_ptr(xrm_cb));
                const uint32_t in7 = (uint16_t)(rec7 - (uint16_t)get_local_cb_interface(xrm_cb).tiles_acked) / BKT;
                const uint16_t ack8 = (uint16_t)reg_read((uint32_t)get_cb_tiles_acked_ptr(xst_cb));
                const uint32_t fr8 = (XSTP - (uint16_t)(x_iss - ack8)) / BKT;
                uint32_t a = in7 < fr8 ? in7 : fr8;
                a = a < wb ? a : wb;
                nb = a > fb ? a : fb;
                mailbox_write(ckernel::ThreadId::MathThreadId, nb);
                mailbox_write(ckernel::ThreadId::PackThreadId, nb);
            }));
            MATH((nb = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
            PACK((nb = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
        }
        if (nb) {
            ZW(5, compute_kernel_lib::tilize<BKT, xrm_cb, xst_cb>(xrm_dfb, xst_dfb, nb));
            UNPACK(x_iss += nb * BKT);
            mst = 2;
            tb += nb;
        }
    };
    // the row being computed needs this core's block of it; the x hub (no gate/up, no downs) only tilizes
    auto tilize_ahead = [&](uint32_t need) {
        if constexpr (!OWN && !DN) {
            tilize_step(need + TL, need + TL);
        } else {
            tilize_step(need, need + TL);
        }
    };
    // while a down waits for its h row, row 4 (FK_T4: the group's tilizers) tilizes whatever has landed
    struct Idle {
        bool none;
        decltype(tilize_step)& ts;
        uint32_t lim;
        void operator()() { ts(~0u, lim); }
    };
#ifdef FK_T4
    Idle idle{!TIL, tilize_step, total_rows};
#else
    Idle idle{true, tilize_step, total_rows};
#endif
    auto down_step = [&](uint32_t n, uint32_t e_start) {
        if (DN && consumed < xq && (consumed < e_start || consumed + DN_LAG < xq)) {
            pop_finished_down(n);
            down_row(idle);
            pop_finished_down(n);
        }
    };
    wd_end = nexp_g ? rows_of(0) : 0;
    uint32_t prev_start = 0;  // (the previous expert's first row)
    for (uint32_t n = 0; n < nexp_g; ++n) {
        const uint32_t R = rows_of(n);
        if (n > 0) {
            // before expert n: drain the downs of every row (or, cross-expert overlap, of the experts before n - 1)
            const bool ovl = (order[n] >> 24) & 1;
            const uint32_t upto = ovl ? prev_start : xq;
            while (DN && consumed < upto) {
                tilize_step(~0u, xq + TL);
                pop_finished_down(n);
                down_row(idle);
                pop_finished_down(n);
            }
            pop_finished_down(ovl ? n - 1 : n);
        }
        if constexpr (OWN) {
            use_slot(w_cb, (order[n] >> 16) & 0xFF, WGU);
            UNPACK(RTS(15, xq));  // (row stamps: entered the expert, before its weights)
            ZW(0, cb_wait_front(w_cb, WGU));
        }
        const uint32_t e_start = xq;
        prev_start = e_start;
        for (uint32_t r = 0; r < R; ++r) {
            tilize_ahead(xq);
            if constexpr (OWN) {
                ZW(7, gu_row(xq));
            }
            ++xq;
            down_step(n, e_start);
        }
        if constexpr (OWN) {
            cb_pop_front(w_cb, WGU);
        }
    }
    while (DN && consumed < xq) {
        pop_finished_down(nexp_g);
        down_row(idle);
        pop_finished_down(nexp_g);
    }
    pop_finished_down(nexp_g);
    PACK(stamps[63] = wall());
#ifdef STREAM_PROF
    zw[15] = wall() - zt0;
    UNPACK(for (uint32_t i = 0; i < 16; ++i) { stamps[160 + i] = zw[i]; });
    MATH(for (uint32_t i = 0; i < 16; ++i) { stamps[176 + i] = zw[i]; });
    PACK(for (uint32_t i = 0; i < 16; ++i) { stamps[192 + i] = zw[i]; });
#endif
}
