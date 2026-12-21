// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared expert, cluster core compute (TRISC). Host side: fold.shared_parts(). The core owns NPAIR gate/up pairs and
// DC down columns, weights resident (CB 1, CB 3: shared_writer.cpp). Per row tile of its cluster:
// - gate/up: the row's NB = KT / BK x blocks (CB 0, the hub's multicasts, pushed by shared_reader.cpp) against the
//   core's GW = 2 NPAIR gate/up tile columns, accumulated in DEST; silu(g) * u (glu.hpp) -> NPAIR h tiles into CB 16,
//   which the NCRISC sends to the hub, which multicasts whole h rows into every cluster core's h ring;
// - down of the previous row: the whole h row (h ring CB 2, KTD tiles) against the core's DC down columns ->
//   pack-untilized into CB 17 (32 rows x DC * 32 columns, row after row) for the NCRISC's row writes to the end cores.
// The down lags one row (the h ring holds NS rows), so a row's h tiles go out before the core waits on its h row.
// CT: 0 KT (x row tiles), 1 NPAIR, 2 BK (x block tiles), 3 KTD (h row tiles), 4 DC (<= 8; the down in DEST blocks of
// DCB <= 4). RT: 0 stamps (0: start, 63: end, 41: cycles waiting for x blocks, 42: for h rows), 1 the cluster's row
// tiles. Defines: WC_GLU (the GLU's mode + 1, glu.hpp), EXPERT_ACTIVATION_* (expert_activation.hpp).
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/expert_activation.hpp"
#include "glu.hpp"
#ifndef WC_GLU
#define WC_GLU 3
#endif

constexpr uint32_t x_ring_cb = tt::CBIndex::c_0;
constexpr uint32_t gu_cb = tt::CBIndex::c_1;
constexpr uint32_t h_ring_cb = tt::CBIndex::c_2;
constexpr uint32_t down_cb = tt::CBIndex::c_3;
constexpr uint32_t h_cb = tt::CBIndex::c_16;
constexpr uint32_t y_cb = tt::CBIndex::c_17;

constexpr uint32_t KT = get_compile_time_arg_val(0);
constexpr uint32_t NPAIR = get_compile_time_arg_val(1);
constexpr uint32_t BK = get_compile_time_arg_val(2);
constexpr uint32_t KTD = get_compile_time_arg_val(3);
constexpr uint32_t DC = get_compile_time_arg_val(4);
constexpr uint32_t GW = 2 * NPAIR;  // gate/up tile columns (gate and up interleaved)
constexpr uint32_t NB = KT / BK;    // x blocks a row
// the down in DEST blocks of DCB columns (H past 5888: DC 5 on some cores), pack-untilized into CB 17's full DC width
constexpr uint32_t DCB = DC % 4 == 0 ? 4 : DC % 3 == 0 ? 3 : DC % 2 == 0 ? 2 : 1;
static_assert(KT % BK == 0 && GW <= 4 && DC <= 8 && DCB <= 4);

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

uint32_t t_x_wait = 0, t_h_wait = 0;

FORCE_INLINE void gate_up_init() { matmul_block_init(x_ring_cb, gu_cb, false, GW, 1, KT); }

FORCE_INLINE void down_row() {
    {
        const uint32_t a = wall();
        cb_wait_front(h_ring_cb, KTD);
        t_h_wait += wall() - a;
    }
    cb_reserve_back(y_cb, DC);
    matmul_block_init(h_ring_cb, down_cb, false, DCB, 1, KTD);
    pack_untilize_dest_init<DCB, DC, false, TILE_C_DIM, false, false /*configure_remap*/>(y_cb);
    for (uint32_t c = 0; c < DC / DCB; ++c) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < KTD; ++k) {
            matmul_block(h_ring_cb, down_cb, k, k * DC + c * DCB, 0, false, DCB, 1, KTD);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_untilize_dest<DCB, DC>(y_cb, 1, c);
        tile_regs_release();
    }
    pack_untilize_uninit(y_cb);
    pack_reconfig_data_format(h_cb);  // (the uninit leaves the packer at y's format; h may differ)
    cb_pop_front(h_ring_cb, KTD);
    cb_push_back(y_cb, DC);
    gate_up_init();
}

void kernel_main() {
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    const uint32_t rows = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(x_ring_cb, gu_cb, h_cb);
    // DEST's untilize read remap on for the whole kernel: the down's pack-untilize needs it, the other packs work
    // with it on, and toggling it syncs the Tensix pipeline
    MATH((llk_math_reconfig_remap(true)));
    ws_glu::init<WC_GLU - 1>();
    cb_wait_front(gu_cb, KT * GW);
    cb_wait_front(down_cb, KTD * DC);
    UNPACK(stamps[0] = wall());
    gate_up_init();
    for (uint32_t i = 0; i < rows; ++i) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t a = wall();
            cb_wait_front(x_ring_cb, BK);
            t_x_wait += wall() - a;
            for (uint32_t k = 0; k < BK; ++k) {
                matmul_block(x_ring_cb, gu_cb, k, (b * BK + k) * GW, 0, false, GW, 1, KT);
            }
            cb_pop_front(x_ring_cb, BK);
        }
        tile_regs_commit();
        cb_reserve_back(h_cb, NPAIR);
        tile_regs_wait();
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        for (uint32_t t = 0; t < GW; t += 2) {
            ws_glu::tile_pair<WC_GLU - 1>(t);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t t = 0; t < GW; t += 2) {
            pack_tile(t, h_cb);
        }
        tile_regs_release();
        cb_push_back(h_cb, NPAIR);
        if (i > 0) {
            down_row();
        }
    }
    if (rows > 0) {
        down_row();
    }
    PACK(stamps[63] = wall());
    UNPACK(stamps[41] = t_x_wait);
    UNPACK(stamps[42] = t_h_wait);
}
