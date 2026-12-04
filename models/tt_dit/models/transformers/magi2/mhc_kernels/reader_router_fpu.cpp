// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a60 router logits on the matrix unit (router_fpu.router_logits_fk): units u = (head h, expert group eg, row tile r),
// (h, eg)-major. Per (h, eg) the gate pieces of the group (RF_NG pieces x RF_DT k tiles x RF_EG expert tiles, CB
// position (j * DT + c) * EG + ee; gate tensor page ((h * NG + j) * DT + c) * ET + eg * EG + ee) once; per unit the
// row tile's RF_DT x tiles (page (h * RT + r) * DT + c) and its K tile (page h * RT + r).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t core_i = get_absolute_logical_x() * RF_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = RF_TOTAL / RF_NCORES, REM = RF_TOTAL % RF_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_K = get_compile_time_arg_val(1);
    constexpr uint32_t CB_G = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto k_args = TensorAccessorArgs<RF_K_CTA>();
    constexpr auto g_args = TensorAccessorArgs<RF_G_CTA>();
    constexpr uint32_t DT = RF_DT, EG = RF_EG, NG = RF_NG, ET = RF_ET, RT = RF_RT, NEG = RF_NEG;
    constexpr uint32_t NGT = NG * DT * EG;

    const uint32_t xpage = get_local_cb_interface(CB_X).fifo_page_size;
    const uint32_t kpage = get_local_cb_interface(CB_K).fifo_page_size;
    const uint32_t gpage = get_local_cb_interface(CB_G).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_k = TensorAccessor(k_args, k_addr);
    const auto s_g = TensorAccessor(g_args, g_addr);

#if RF_EPI
    constexpr uint32_t CB_B = 4;
    constexpr auto b_args = TensorAccessorArgs<RF_B_CTA>();
    const auto s_b = TensorAccessor(b_args, get_common_arg_val<uint32_t>(3));
    const uint32_t bpage = get_local_cb_interface(CB_B).fifo_page_size;
    CircularBuffer cbb(CB_B);
#endif
    Noc noc;
    CircularBuffer cbx(CB_X), cbk(CB_K), cbg(CB_G);
#if RF_KIN
    {  // the compute kernel's reduce scaler: one bf16 tile of 1.0 (CB 6)
        CircularBuffer cbs(6);
        cbs.reserve_back(1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbs.get_write_ptr());
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3F803F80u;
        }
        cbs.push_back(1);
    }
#endif
    uint32_t gcur = 0xFFFFFFFFu;
    constexpr uint32_t GR = RF_GR, RTG = RT / GR;  // RF_GR row tiles per unit
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t key = u / RTG;
        const uint32_t r0 = (u - key * RTG) * GR;
        const uint32_t h = key / NEG;
        const uint32_t eg = key - h * NEG;
        if (key != gcur) {
            cbg.reserve_back(NGT);  // (waits until compute released the previous group's pieces)
            for (uint32_t j = 0; j < NG; ++j) {
                for (uint32_t c = 0; c < DT; ++c) {
                    for (uint32_t ee = 0; ee < EG; ++ee) {
                        noc.async_read(s_g, cbg, gpage, {.page_id = ((h * NG + j) * DT + c) * ET + eg * EG + ee},
                                       {.offset_bytes = ((j * DT + c) * EG + ee) * gpage});
                    }
                }
            }
#if RF_EPI
            // the expert bias [1, H, 1, E] fp32 (tile page h * ET + e) of the group
            cbb.reserve_back(EG);
            for (uint32_t ee = 0; ee < EG; ++ee) {
                noc.async_read(s_b, cbb, bpage, {.page_id = h * ET + eg * EG + ee}, {.offset_bytes = ee * bpage});
            }
#endif
            noc.async_read_barrier();
            cbg.push_back(NGT);
#if RF_EPI
            cbb.push_back(EG);
#endif
            gcur = key;
        }
        cbx.reserve_back(GR * DT);
#if !RF_KIN
        cbk.reserve_back(GR);
#endif
        for (uint32_t ri = 0; ri < GR; ++ri) {
            for (uint32_t c = 0; c < DT; ++c) {
                noc.async_read(s_x, cbx, xpage, {.page_id = (h * RT + r0 + ri) * DT + c},
                               {.offset_bytes = (ri * DT + c) * xpage});
            }
#if !RF_KIN
            noc.async_read(s_k, cbk, kpage, {.page_id = h * RT + r0 + ri}, {.offset_bytes = ri * kpage});
#endif
        }
        noc.async_read_barrier();
        cbx.push_back(GR * DT);
#if !RF_KIN
        cbk.push_back(GR);
#endif
    }
}
