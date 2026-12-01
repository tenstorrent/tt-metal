// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Expert stream, group core compute (TRISC). Core j of a group (column j / 10, row j % 10) computes, for each expert of
// this chip's compute order and each 32-token row of it:
//   - x tilize: this core tilizes the rows whose parity is its column (row-major x from CB 7, KSL tiles a row) straight
//     into its slot of the x ring (CB 0) and pushes one page of CB 8 to tell the data movement the row is in place (the
//     partner core tilizes the other rows; the data movement copies them over). Done in batches, up to TILIZE_AHEAD
//     rows past the row about to be downs_done.
//   - gate/up partials: x row (KSL tiles: K tiles [KSL r, KSL (r + 1)) of the row) times this core's K slice of the
//     column's 10 (gate, up) pairs -> 20 partial tiles, packed to CB 18 for the reduce-scatter down the column.
//   - fold: the 10 contributions of this core's pair (gate, up), landed in CB 4, are summed in DST, SwiGLU'd (glu.hpp)
//     into one h tile, packed to CB 16 (the data movement chains it to the whole group as a row of the h ring, CB 2).
//     The fold runs FOLD_LAG rows behind the gate/up.
//   - down: the h row (KTD tiles, CB 2) times this core's DCOLS down columns, pack-untilized into CB 17 (32 rows x
//     DCOLS * 32 columns, row after row) for the reader's row writes. Row q's down runs once row q + DN_LAG is folded
//     (rows of the previous expert run as soon as they are folded).
// Weights come from K slots (CB 1 gate/up, CB 3 down: K slots each) out of order: use_slot points the CB's read side at
// the expert's slot. The previous expert's last folds / downs overlap this expert's first rows; they are drained before
// this expert starts only if it reuses that expert's slot. The last expert is finished on its own.
//
// Compile-time args: 0 KSL (x tiles a row = K tiles of the slice), 1 KTD (h tiles a row), 2 DCOLS (down columns), 3 DB
// (down block width), 4 L1 address of the counts (word 0 nonzero once they landed; word 16 + e the token count of
// expert e), 5 G (unused), 6 GC (cores a group), 7 FOLD_LAG, 8 TILIZE_AHEAD, 9 L1 address of the order table (entry n:
// expert e | weight slot s << 16).
// Runtime args: 0 stamps L1 address, 1 j (core in the group), 2 g (group, unused), 3 order length.
// Defines: DN_LAG (down lag, rows), KS_XDIRECT (x ring rows), EXPERT_ACTIVATION_* (expert_activation.hpp).
// Stamps (wall clock): 0 start, 256 + n the end of the n-th expert (n < 200), 63 the end. Totals from the second expert
// on: UNPACK waits 40 tilize, 41 x, 42 weights, 43 h, 44 landing; MATH time 45 gate/up, 46 fold, 47 down, 48 tilize;
// PACK waits for space 64 partials, 65 h, 66 y; 67 MATH waits for DEST in gate/up.
//
// DEST's untilize remap is enabled once at the start (the tilize, gate/up, fold and SwiGLU work with it on); a down row
// only switches the packer's untilize init / uninit.
#ifndef DN_LAG
#define DN_LAG 1
#endif
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/expert_activation.hpp"
#include "glu.hpp"
#include "api/compute/pack_untilize.h"

constexpr uint32_t x_cb = tt::CBIndex::c_0;         // x ring: tilized x rows (KSL tiles a row)
constexpr uint32_t wgu_cb = tt::CBIndex::c_1;       // gate/up weight slots
constexpr uint32_t h_ring_cb = tt::CBIndex::c_2;    // h ring: the group's h rows (KTD tiles a row)
constexpr uint32_t wdn_cb = tt::CBIndex::c_3;       // down weight slots
constexpr uint32_t land_cb = tt::CBIndex::c_4;      // landed partials of this core's pair (LANDING_TILES a row)
constexpr uint32_t x_rm_cb = tt::CBIndex::c_7;      // row-major x to tilize
constexpr uint32_t x_ready_cb = tt::CBIndex::c_8;   // one page a tilized row (to the data movement)
constexpr uint32_t h_cb = tt::CBIndex::c_16;        // folded h tiles (to the data movement)
constexpr uint32_t y_cb = tt::CBIndex::c_17;        // untilized down rows
constexpr uint32_t partial_cb = tt::CBIndex::c_18;  // gate/up partials (PARTIALS tiles a row)

constexpr uint32_t KSL = get_compile_time_arg_val(0);
constexpr uint32_t KTD = get_compile_time_arg_val(1);
constexpr uint32_t DCOLS = get_compile_time_arg_val(2);
constexpr uint32_t DB = get_compile_time_arg_val(3);
constexpr uint32_t counts_l1 = get_compile_time_arg_val(4);
constexpr uint32_t GC = get_compile_time_arg_val(6);
constexpr uint32_t FOLD_LAG = get_compile_time_arg_val(7);
constexpr uint32_t TILIZE_AHEAD = get_compile_time_arg_val(8);
constexpr uint32_t order_l1 = get_compile_time_arg_val(9);
constexpr uint32_t COL_CORES = GC / 2;        // cores a column = pairs a column = contributions to a pair
constexpr uint32_t PARTIALS = 2 * COL_CORES;  // partial tiles a row (10 pairs: gate, up)
constexpr uint32_t GU_BLOCK = 4;              // gate/up block width (1 x 4)
constexpr uint32_t WGU = KSL * PARTIALS, WDN = KTD * DCOLS;
constexpr uint32_t LANDING_TILES = 2 * COL_CORES;  // landing tiles a row: 10 contributions x (gate, up)
static_assert(DCOLS % DB == 0 && PARTIALS % GU_BLOCK == 0 && KSL % 2 == 0);
static_assert(COL_CORES % 2 == 0);  // (the fold adds the contributions two at a time)

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// UNPACK-thread time: tilizing, waits for x / weights / h / landed partials
uint32_t t_tilize = 0, t_x_ring_wait = 0, t_w_wait = 0, t_h_ring_wait = 0, t_land_wait = 0;
uint32_t m_gate_up = 0, m_fold = 0, m_downs = 0, m_tilize = 0;  // MATH-thread time a phase
uint32_t p_partial_wait = 0, p_h_space = 0, p_y_wait = 0,
         m_dest_wait = 0;  // PACK waits for partial / h / y space, MATH waits for DEST in gate/up
volatile uint32_t* counts = reinterpret_cast<volatile uint32_t*>(counts_l1);
uint32_t group_, num_experts;  // (group_ is unused; dropping its store changes the image)
volatile uint32_t* order = reinterpret_cast<volatile uint32_t*>(order_l1);
// rows (of 32 tokens) of the n-th expert of the order
FORCE_INLINE uint32_t rows_of(uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; }
// point a weight CB's read side at slot s (CB of K slots x `tiles` tiles; read pointers in 16-byte units)
FORCE_INLINE void use_slot(uint32_t cb, uint32_t s, uint32_t tiles) {
    UNPACK({
        auto& c = get_local_cb_interface(cb);
        c.fifo_rd_ptr = c.fifo_limit - c.fifo_size + s * tiles * c.fifo_page_size;
    });
}

// unpacker / math state: 0 gate/up configured, 1 down configured (srcB h instead of x), 2 needs a full matmul init
// (after a fold's eltwise ops or a tilize). One full init a row (after the fold); gate/up <-> down only switch srcB.
uint32_t matmul_state = 2;
FORCE_INLINE void configure_gate_up() {
    if (matmul_state == 2) {
        reconfig_data_format(wgu_cb, x_cb);
        matmul_block_init(x_cb, wgu_cb, false, GU_BLOCK, 1, KSL);
    } else if (matmul_state == 1) {
        reconfig_data_format_srcb(h_ring_cb, x_cb);
    }
    matmul_state = 0;
}
FORCE_INLINE void configure_down() {
    if (matmul_state == 2) {
        reconfig_data_format(wdn_cb, h_ring_cb);
        matmul_block_init(h_ring_cb, wdn_cb, false, DB, 1, KTD);
    } else if (matmul_state == 0) {
        reconfig_data_format_srcb(x_cb, h_ring_cb);
    }
    matmul_state = 1;
}

// downs run on the rows in order; the down weights of expert down_expert are popped once its last row's down is done
// (down_expert_end: the row after it)
uint32_t downs_done = 0, down_expert = 0, down_expert_end = 0;
FORCE_INLINE void pop_finished_down(uint32_t upto_n) {
    while (down_expert < upto_n && downs_done >= down_expert_end) {
        cb_wait_front(wdn_cb, WDN);
        cb_pop_front(wdn_cb, WDN);
        ++down_expert;
        if (down_expert < num_experts) {
            down_expert_end += rows_of(down_expert);
        }
    }
}

FORCE_INLINE void down_row() {
    const uint32_t start = wall();
    use_slot(
        wdn_cb, order[down_expert] >> 16, WDN);  // (the row's expert: rows of the previous one may still be pending)
    {
        const uint32_t t = wall();
        cb_wait_front(h_ring_cb, KTD);
        t_h_ring_wait += wall() - t;
    }
    {
        const uint32_t t = wall();
        cb_wait_front(wdn_cb, WDN);
        t_w_wait += wall() - t;
    }
    configure_down();
    pack_reconfig_data_format(partial_cb, y_cb);
    PACK(const uint32_t t_pack = wall());
    cb_reserve_back(y_cb, DCOLS);
    PACK(p_y_wait += wall() - t_pack);
    pack_untilize_dest_init<DB, DCOLS, false, TILE_C_DIM, false, false /*configure_remap*/>(y_cb);
    for (uint32_t b = 0; b < DCOLS / DB; ++b) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < KTD; ++k) {
            matmul_block(h_ring_cb, wdn_cb, k, k * DCOLS + b * DB, 0, false, DB, 1, KTD);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_untilize_dest<DB, DCOLS>(y_cb, 1, b);
        tile_regs_release();
    }
    pack_untilize_uninit(y_cb);
    pack_reconfig_data_format(y_cb, partial_cb);
    cb_pop_front(h_ring_cb, KTD);
    cb_push_back(y_cb, DCOLS);
    ++downs_done;
    MATH(m_downs += wall() - start);
}

// fold NR rows: landing tile 2 k + t of a row is contributor k's gate (t 0) / up (t 1); the sums go to DST 2 i + t for
// row i, then SwiGLU into DST 2 i and pack to h
uint32_t folded = 0;
template <uint32_t NR>  // rows folded together (1 or 2: 2 x (gate, up) fill the fp32 DST half)
FORCE_INLINE void fold_rows() {
    const uint32_t start = wall();
    {
        const uint32_t t = wall();
        cb_wait_front(land_cb, NR * LANDING_TILES);
        t_land_wait += wall() - t;
    }
    reconfig_data_format(land_cb, land_cb);
    matmul_state = 2;
    tile_regs_acquire();
    // gate and up together: two inits a fold (not six)
    add_init(land_cb, land_cb, false);
    for (uint32_t i = 0; i < NR; ++i) {
        for (uint32_t t = 0; t < 2; ++t) {
            add_tiles(land_cb, land_cb, i * LANDING_TILES + t, i * LANDING_TILES + 2 + t, 2 * i + t);
        }
    }
    add_init(land_cb, land_cb, true);
    for (uint32_t c = 2; c + 1 < COL_CORES; c += 2) {
        for (uint32_t i = 0; i < NR; ++i) {
            for (uint32_t t = 0; t < 2; ++t) {
                add_tiles(
                    land_cb, land_cb, i * LANDING_TILES + 2 * c + t, i * LANDING_TILES + 2 * (c + 1) + t, 2 * i + t);
            }
        }
    }
    tile_regs_commit();
    PACK(const uint32_t t_pack = wall());
    cb_reserve_back(h_cb, NR);
    PACK(p_h_space += wall() - t_pack);
    tile_regs_wait();
    pack_reconfig_data_format(partial_cb, h_cb);  // (no-op unless h's format differs from the partials')
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < NR; ++i) {
        ws_glu::tile_pair<2>(2 * i);
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    for (uint32_t i = 0; i < NR; ++i) {
        pack_tile(2 * i, h_cb);
    }
    tile_regs_release();
    pack_reconfig_data_format(h_cb, partial_cb);
    cb_push_back(h_cb, NR);
    cb_pop_front(land_cb, NR * LANDING_TILES);
    folded += NR;
    MATH(m_fold += wall() - start);
}
FORCE_INLINE void fold_row() { fold_rows<1>(); }

void kernel_main() {
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    group_ = get_arg_val<uint32_t>(2);
    num_experts = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(x_cb, wgu_cb, partial_cb);
    MATH((llk_math_reconfig_remap(true)));
    ws_glu::init<2>();
    while (counts[0] == 0) {
    }
    UNPACK(stamps[0] = wall());
    uint32_t total_rows = 0;
    for (uint32_t n = 0; n < num_experts; ++n) {
        total_rows += rows_of(n);
    }
    // rows (over all experts) tilized / through gate/up
    uint32_t tilized = 0, gate_up_rows = 0;
    // tilize this core's x rows (rows r with r % 2 == its column, KSL tiles) in batches: when the row about to be
    // downs_done is not tilized yet, up to TILIZE_AHEAD rows past it
    const uint32_t column = get_arg_val<uint32_t>(1) / COL_CORES;
    auto tilize_ahead = [&](uint32_t need) {
        if (tilized > need || tilized >= total_rows) {
            return;
        }
        uint32_t upto = need + 1 + TILIZE_AHEAD;
        if (upto > total_rows) {
            upto = total_rows;
        }
        const uint32_t start = wall();
        // tilize straight into this core's x ring slot r % KS_XDIRECT (compute never moves its own view of CB 0's write
        // pointer, so the out-of-order pack index is the slot offset; the slot's previous row r - KS_XDIRECT is
        // downs_done: r <= gate_up_rows + TILIZE_AHEAD < gate_up_rows + KS_XDIRECT), then one page of CB 8 tells the
        // data movement the row is in place
        {
            constexpr uint32_t X_RING_ROWS = KS_XDIRECT;
            constexpr bool fast = compute_kernel_lib::can_use_fast_tilize<KSL, x_rm_cb, x_cb>();
            reconfig_data_format_srca(x_rm_cb);
            pack_reconfig_data_format(x_cb);
            if constexpr (fast) {
                fast_tilize_init(x_rm_cb, KSL, x_cb);
            } else {
                tilize_init(x_rm_cb, KSL, x_cb);
            }
            for (uint32_t r = tilized; r < upto; ++r) {
                if (r % 2 != column) {
                    continue;
                }
                cb_wait_front(x_rm_cb, KSL);
                if constexpr (fast) {
                    fast_tilize_block(x_rm_cb, KSL, x_cb, 0, (r % X_RING_ROWS) * KSL);
                } else {
                    tilize_block(x_rm_cb, KSL, x_cb, 0, (r % X_RING_ROWS) * KSL);
                }
                cb_pop_front(x_rm_cb, KSL);
                cb_reserve_back(x_ready_cb, 1);
                cb_push_back(x_ready_cb, 1);
            }
            if constexpr (fast) {
                fast_tilize_uninit(x_rm_cb, x_cb, KSL);
            } else {
                tilize_uninit(x_rm_cb, x_cb);
            }
        }
        pack_reconfig_data_format(partial_cb);
        matmul_state = 2;
        t_tilize += wall() - start;
        tilized = upto;
        MATH(m_tilize += wall() - start);
    };
    // one down row if one is due: a folded row of an earlier expert, or of this one with DN_LAG rows folded past it
    auto down_step = [&](uint32_t n, uint32_t expert_start) {
        if (downs_done < folded && (downs_done < expert_start || downs_done + DN_LAG < folded)) {
            pop_finished_down(n);
            down_row();
            pop_finished_down(n);
        }
    };
    down_expert_end = num_experts ? rows_of(0) : 0;
    uint32_t prev_start = 0;  // the previous expert's first row
    for (uint32_t n = 0; n < num_experts; ++n) {
        if (n == 1) {
            t_tilize = t_x_ring_wait = t_w_wait = t_h_ring_wait = t_land_wait = 0;
            m_gate_up = m_fold = m_downs = m_tilize = 0;
            p_partial_wait = p_h_space = p_y_wait = m_dest_wait = 0;
        }
        const uint32_t rows = rows_of(n);
        // the previous expert's last folds / downs overlap this one's first rows; drained first only if this expert
        // reuses its slot (the slot cannot hold this one before that one is done), and everything older always
        {
            const uint32_t upto = (n > 0 && (order[n] >> 16) == (order[n - 1] >> 16)) ? gate_up_rows : prev_start;
            while (folded < upto) {
                fold_row();
            }
            while (downs_done < upto) {
                pop_finished_down(n);
                down_row();
            }
            pop_finished_down(n);
        }
        prev_start = gate_up_rows;
        use_slot(wgu_cb, order[n] >> 16, WGU);
        {
            const uint32_t t = wall();
            cb_wait_front(wgu_cb, WGU);
            t_w_wait += wall() - t;
        }
        const uint32_t expert_start = gate_up_rows;
        for (uint32_t r = 0; r < rows; ++r) {
            tilize_ahead(gate_up_rows);
            const uint32_t start = wall();
            configure_gate_up();
            {
                const uint32_t t = wall();
                cb_wait_front(x_cb, KSL);
                t_x_ring_wait += wall() - t;
            }
            PACK(const uint32_t t_pack = wall());
            cb_reserve_back(partial_cb, PARTIALS);
            PACK(p_partial_wait += wall() - t_pack);
            for (uint32_t b = 0; b < PARTIALS / GU_BLOCK; ++b) {
                MATH(const uint32_t t_acquire = wall());
                tile_regs_acquire();
                MATH(m_dest_wait += wall() - t_acquire);
                for (uint32_t k = 0; k < KSL; ++k) {
                    matmul_block(x_cb, wgu_cb, k, k * PARTIALS + b * GU_BLOCK, 0, false, GU_BLOCK, 1, KSL);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < GU_BLOCK; ++t) {
                    pack_tile<true>(t, partial_cb, b * GU_BLOCK + t);
                }
                tile_regs_release();
            }
            cb_push_back(partial_cb, PARTIALS);
            cb_pop_front(x_cb, KSL);
            MATH(m_gate_up += wall() - start);
            ++gate_up_rows;
            if (folded + FOLD_LAG < gate_up_rows) {
                fold_row();
            }
            down_step(n, expert_start);
        }
        cb_pop_front(wgu_cb, WGU);  // this expert's gate/up weights are done
        if (n + 1 < num_experts) {
            if (n < 200) {
                PACK(stamps[256 + n] = wall());
            }
            continue;
        }
        // finish the last expert on its own: fold its remaining rows, drain the downs (rows of the previous expert
        // included: their own down weights)
        pop_finished_down(n);
        while (folded < gate_up_rows) {
            fold_row();
        }
        while (downs_done < folded) {
            pop_finished_down(n);
            down_row();
        }
        pop_finished_down(n + 1);
        if (n < 200) {
            PACK(stamps[256 + n] = wall());
        }
    }
    PACK(stamps[63] = wall());
    UNPACK(stamps[40] = t_tilize);
    UNPACK(stamps[41] = t_x_ring_wait);
    UNPACK(stamps[42] = t_w_wait);
    UNPACK(stamps[43] = t_h_ring_wait);
    UNPACK(stamps[44] = t_land_wait);
    MATH(stamps[45] = m_gate_up);
    MATH(stamps[46] = m_fold);
    MATH(stamps[47] = m_downs);
    MATH(stamps[48] = m_tilize);
    PACK(stamps[64] = p_partial_wait);
    PACK(stamps[65] = p_h_space);
    PACK(stamps[66] = p_y_wait);
    MATH(stamps[67] = m_dest_wait);
}
