// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream (stream.py): a group core's compute. Core (c, r) of a 5 x 5 group, j = 5 c + r. The lane's experts
// in the chip's compute order (order entry n: expert | weight slot s << 16 | overlap << 24, in the slot table the
// NCRISC loads), each expert's weights read from slot s of the K-slot weight CBs (use_slot). Before expert n the folds
// and downs of every row so far are drained - n - 1 finished on its own, its slot free without n's weights - unless the
// schedule marks the boundary for cross-expert overlap (bit 24, schedule.overlap_plan): then n - 1's last downs run
// inside n's first rows, and only older experts' rows are drained. Per row tile of an expert:
//   tilize: this core's x rows (q % 5 == c; CB 7 row-major from the NCRISC's gather -> CB 8, which the BRISC sends to
//     the row) are tilized up to TL rows ahead of the row being computed.
//   gate/up: the row's x K slice (CB 0) x this core's gate/up tiles (CB 1: its K slice x its column's 4 pairs,
//     interleaved gate / up) -> 8 partial tiles (2 blocks of 1 x 4, CB 18), FL rows ahead of the fold.
//   fold (owners, r < 4): the 5 contributions of its pair (CB 4, landing tile 2 k + T: contributor k, T 0 gate / 1 up)
//     summed in fp32 DEST, SwiGLU -> the row's h tile (CB 16). Row 4 folds nothing: its rows count as folded at once.
//   down: once DN_LAG further rows are folded (or the expert's rows are done), the h row (CB 2, 20 tiles from the
//     hub's multicast) x this core's down columns (CB 3) -> the row tile pack-untilized into CB 17 (32 rows x DCOLS x
//     32 columns, row after row) for the NCRISC's row writes; DEST's untilize remap is on for the whole kernel.
// CT: 0 KSL, 1 KTD (h tiles a row), 2 DCOLS, 3 DB (down block width), 4 counts (L1), 5 NW, 6 FL, 7 TL, 8 OWN, 9 the
//     compute order (L1), 10 DN_LAG. RT: 0 stamps (word 0 start, 63 end; STREAM_XSTAMP: word 256 + n the time expert
//     n's gate/up weights are in), 1 j, 2 the lane's experts.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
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
constexpr uint32_t land_cb = tt::CBIndex::c_4;
constexpr uint32_t xrm_cb = tt::CBIndex::c_7;
constexpr uint32_t xst_cb = tt::CBIndex::c_8;
constexpr uint32_t h_cb = tt::CBIndex::c_16;
constexpr uint32_t y_cb = tt::CBIndex::c_17;
constexpr uint32_t p_cb = tt::CBIndex::c_18;

constexpr uint32_t KSL = get_compile_time_arg_val(0);
constexpr uint32_t ktd = get_compile_time_arg_val(1);
constexpr uint32_t dcols = get_compile_time_arg_val(2);
constexpr uint32_t DB = get_compile_time_arg_val(3);
constexpr uint32_t counts_l1 = get_compile_time_arg_val(4);
constexpr uint32_t NW = get_compile_time_arg_val(5);
constexpr uint32_t FL = get_compile_time_arg_val(6);
constexpr uint32_t TL = get_compile_time_arg_val(7);
constexpr bool OWN = get_compile_time_arg_val(8) != 0;
constexpr uint32_t order_l1 = get_compile_time_arg_val(9);
constexpr uint32_t DN_LAG = get_compile_time_arg_val(10);
constexpr uint32_t NCON = 5;       // contributions to a pair (the column's rows)
constexpr uint32_t NCOLS = 5;      // columns: x rows are dealt q % 5
constexpr uint32_t GB = 4;         // gate/up block width (1 x 4)
constexpr uint32_t LT = 2 * NCON;  // landing tiles a row: 5 contributions x (gate, up)
constexpr uint32_t WGU = KSL * NW, WDN = ktd * dcols;
static_assert(dcols % DB == 0 && NW % GB == 0);

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// WS_PROF: each TRISC charges the cycles of the marked waits and sections to zw[] (its own copy), written at the end to
// stamp words 160 (UNPACK), 176 (MATH), 192 (PACK) + slot; slot 15 the thread's total. Slots: 0 gate/up weights wait,
// 1 x row wait, 2 h row wait, 3 down weights wait (down row), 4 landing wait, 5 tilize, 6 down weights wait (pop),
// 7 gate/up block, 8 down block, 9 fold, 10 partial ring space, 11 result row space, 12 h space
#ifndef STREAM_ABL
#define STREAM_ABL 0
#endif
constexpr uint32_t ABL = STREAM_ABL;  // (scratch ablation bits: stream.py WS_ABL)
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

// the matmul blocks (StreamConfig.matmul): 0 one matmul_block a K step, 1 matmul_block_k (an output block's K steps in
// one call), 2 matmul_block_k with the row MOP (the DEST offset written once for the steps, one MOP a step)
#ifndef STREAM_MM
#define STREAM_MM 0
#endif
constexpr bool MM_ROW = STREAM_MM == 2;

uint32_t mst = 2;  // the matmul configured for: 0 gate/up, 1 down, 2 neither (needs a full init)
FORCE_INLINE void to_gu() {
    if (mst == 2) {
        reconfig_data_format(w_cb, xr_cb);
        matmul_block_init<MM_ROW>(xr_cb, w_cb, false, GB, 1, KSL);
    } else if (mst == 1) {
        reconfig_data_format_srcb(hr_cb, xr_cb);
    }
    mst = 0;
}
FORCE_INLINE void to_dn() {
    if (mst == 2) {
        reconfig_data_format(wd_cb, hr_cb);
        matmul_block_init<MM_ROW>(hr_cb, wd_cb, false, DB, 1, ktd);
    } else if (mst == 0) {
        reconfig_data_format_srcb(xr_cb, hr_cb);
    }
    mst = 1;
}

// the down weights of an expert are popped once all its rows' downs ran (wd_end: the rows up to and including expert
// wd_n)
uint32_t consumed = 0, wd_n = 0, wd_end = 0;
FORCE_INLINE void pop_finished_down(uint32_t upto_n) {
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

FORCE_INLINE void down_row() {
    ZW(2, cb_wait_front(hr_cb, ktd));
    UNPACK(RTS(4, consumed));
    use_slot(wd_cb, (order[wd_n] >> 16) & 0xFF, WDN);
    ZW(3, cb_wait_front(wd_cb, WDN));
    to_dn();
    pack_reconfig_data_format(p_cb, y_cb);
    ZW(11, cb_reserve_back(y_cb, dcols));
    if constexpr (!(ABL & 1)) {
        pack_untilize_dest_init<DB, dcols, false, TILE_C_DIM, false, false /*configure_remap*/>(y_cb);
    }
    ZW(
        8, for (uint32_t b = 0; b < dcols / DB; ++b) {
            tile_regs_acquire();
            if constexpr (!(ABL & 2)) {
                if constexpr (STREAM_MM == 0) {
                    for (uint32_t k = 0; k < ktd; ++k) {
                        matmul_block(hr_cb, wd_cb, k, k * dcols + b * DB, 0, false, DB, 1, ktd);
                    }
                } else {
                    matmul_block_k<MM_ROW>(hr_cb, wd_cb, 0, b * DB, 0, false, DB, 1, ktd, ktd, dcols);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (ABL & 1) {
                for (uint32_t t = 0; t < DB; ++t) {
                    pack_tile<true>(t, y_cb, b * DB + t);
                }
            } else {
                pack_untilize_dest<DB, dcols>(y_cb, 1, b);
            }
            tile_regs_release();
        });
    if constexpr (!(ABL & 1)) {
        pack_untilize_uninit(y_cb);
    }
    pack_reconfig_data_format(y_cb, p_cb);
    cb_pop_front(hr_cb, ktd);
    cb_push_back(y_cb, dcols);
    PACK(RTS(5, consumed));
    ++consumed;
}

// fold the NCON contributions (landing tile 2 k + T: contributor k, T 0 gate / 1 up) into DST d0: the first copied,
// then the rest added in pairs
template <uint32_t T>
FORCE_INLINE void foldw(uint32_t d0) {
    copy_init(land_cb);
    copy_tile(land_cb, T, d0);
    add_init(land_cb, land_cb, true);
    for (uint32_t c = 1; c < NCON; c += 2) {
        add_tiles(land_cb, land_cb, 2 * c + T, 2 * (c + 1) + T, d0);
    }
    add_init(land_cb, land_cb, false);
}
static_assert(NCON % 2 == 1, "fold pairs after the first copy");

uint32_t folded = 0;
FORCE_INLINE void fold_row() {
    if constexpr (!OWN) {
        ++folded;
        return;
    }
    ZW(4, cb_wait_front(land_cb, LT));
    UNPACK(RTS(2, folded));
#ifdef STREAM_PROF
    const uint32_t tf_ = wall();
#endif
    reconfig_data_format(land_cb, land_cb);
    mst = 2;
    tile_regs_acquire();
    if constexpr (!(ABL & 8)) {
        foldw<0>(0);
        foldw<1>(1);
    }
    tile_regs_commit();
    ZW(12, cb_reserve_back(h_cb, 1));
    tile_regs_wait();
    pack_reconfig_data_format(p_cb, h_cb);
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    if constexpr (!(ABL & 4096)) {  // (scratch ablation 4096: no SwiGLU - timing only)
        ws_glu::tile_pair<2>(0);
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile(0, h_cb);
    tile_regs_release();
    pack_reconfig_data_format(h_cb, p_cb);
    cb_push_back(h_cb, 1);
    PACK(RTS(3, folded));
    cb_pop_front(land_cb, LT);
#ifdef STREAM_PROF
    zw[9] += wall() - tf_;
#endif
    ++folded;
}

void kernel_main() {
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    nexp_g = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(xr_cb, w_cb, p_cb);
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
    uint32_t til = 0, xq = 0;
    const uint32_t C = get_arg_val<uint32_t>(1) / NCON;
    auto own_before = [&](uint32_t n) { return (n + NCOLS - 1 - C) / NCOLS; };  // own rows q < n (q % 5 == C)
    // continuous look-ahead: every own row q <= need + TL is tilized (rows are dealt 1 in 5, so a batch-on-demand
    // window of TL rows often holds no own row and the row a peer needs next is tilized only when it is due)
    auto tilize_ahead = [&](uint32_t need) {
        uint32_t upto = need + 1 + TL;
        if (upto > total_rows) {
            upto = total_rows;
        }
        if (til >= upto || own_before(upto) == own_before(til)) {
            return;
        }
        const uint32_t nb = own_before(upto) - own_before(til);
        if (nb) {
            ZW(5, compute_kernel_lib::tilize<KSL, xrm_cb, xst_cb>(xrm_dfb, xst_dfb, nb));
        }
        pack_reconfig_data_format(p_cb);
        mst = 2;
        til = upto;
    };
    auto down_step = [&](uint32_t n, uint32_t e_start) {
        if (consumed < folded && (consumed < e_start || consumed + DN_LAG < folded)) {
            pop_finished_down(n);
            down_row();
            pop_finished_down(n);
        }
    };
    wd_end = nexp_g ? rows_of(0) : 0;
    uint32_t prev_start = 0;  // (the previous expert's first row)
    for (uint32_t n = 0; n < nexp_g; ++n) {
        const uint32_t R = rows_of(n);
        if (n > 0) {
            // before expert n: fold every row so far (as the drain always did first: the h rows of n - 1's last rows
            // leave now, for the cores that wait on them), then drain the downs of every row - expert n - 1 finished on
            // its own, its slot free without expert n's weights (the schedule's rule) - or, cross-expert overlap (the
            // boundary's bit 24, schedule.overlap_plan: the model with n - 1's slot freeing only once n starts stays
            // free of wait cycles), only the downs of the experts before n - 1: n - 1's last downs run inside n's first
            // rows
            const bool ovl = (order[n] >> 24) & 1;
            const uint32_t upto = ovl ? prev_start : xq;
            while (folded < xq) {
                fold_row();
            }
            while (consumed < upto) {
                pop_finished_down(n);
                down_row();
                pop_finished_down(n);
            }
            pop_finished_down(ovl ? n - 1 : n);
        }
        use_slot(w_cb, (order[n] >> 16) & 0xFF, WGU);
        UNPACK(RTS(15, xq));  // (row stamps: entered the expert, before its weights)
        ZW(0, cb_wait_front(w_cb, WGU));
#ifdef STREAM_XSTAMP
        UNPACK(if (n < 256) { stamps[256 + n] = wall(); });
#endif
        const uint32_t e_start = xq;
        prev_start = e_start;
        for (uint32_t r = 0; r < R; ++r) {
            tilize_ahead(xq);
            to_gu();
            ZW(1, cb_wait_front(xr_cb, KSL));
            UNPACK(RTS(0, xq));
            ZW(10, cb_reserve_back(p_cb, NW));
            ZW(
                7, for (uint32_t b = 0; b < NW / GB; ++b) {
                    tile_regs_acquire();
                    if constexpr (!(ABL & 4)) {
                        if constexpr (STREAM_MM == 0) {
                            for (uint32_t k = 0; k < KSL; ++k) {
                                matmul_block(xr_cb, w_cb, k, k * NW + b * GB, 0, false, GB, 1, KSL);
                            }
                        } else {
                            matmul_block_k<MM_ROW>(xr_cb, w_cb, 0, b * GB, 0, false, GB, 1, KSL, KSL, NW);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < GB; ++t) {
                        pack_tile<true>(t, p_cb, b * GB + t);
                    }
                    tile_regs_release();
                });
            cb_push_back(p_cb, NW);
            PACK(RTS(1, xq));
            cb_pop_front(xr_cb, KSL);
            ++xq;
            if (folded + FL < xq) {
                fold_row();
            }
            down_step(n, e_start);
        }
        cb_pop_front(w_cb, WGU);
        // (the drain before the next expert: above)
    }
    while (folded < total_rows) {
        fold_row();
        down_step(nexp_g, 0);
    }
    while (consumed < folded) {
        pop_finished_down(nexp_g);
        down_row();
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
