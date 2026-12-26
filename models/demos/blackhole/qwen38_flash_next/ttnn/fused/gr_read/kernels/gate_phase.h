// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The GR gate as a compute phase (gate_compute.cpp's body): the low-rank row (k_tiles tiles) times the branch weight
// columns (one per branch) in the 32-bit dest in K order, packed bf16; the bf16-dest sigmoid of each tile; the SFPU
// product with the branch's normalized tile; the branches' products summed with the zero tile in branch order; packed
// bf16.  The caller has run compute_kernel_hw_startup; a following phase re-inits its own formats.

#pragma once

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef GR_ROW0_SFPU
// QWEN38_GR_ROW0: only row 0 of each tile carries data (gr_rows.h), so the SFPU ops run on faces 0 and 1 only
#define GR_SFPU_VM VectorMode::R
#else
#define GR_SFPU_VM VectorMode::RC
#endif
#ifndef GR_SFPU_ITER
// SFPU iterations per face (each covers 4 rows x 8 columns): 2 = rows 0-3, enough when only row 0 carries data
#define GR_SFPU_ITER 8
#endif

ALWI void gr_mul_binary(uint32_t a, uint32_t b, uint32_t out) {
#ifdef GR_ROW0_SFPU
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        false,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, GR_SFPU_ITER, false),
        a,
        b,
        out,
        VectorMode::R)));
#else
    mul_binary_tile<false>(a, b, out);
#endif
}

template <
    uint32_t k_tiles,
    uint32_t branches,
    uint32_t c_lr,
    uint32_t c_w,
    uint32_t c_nws,
    uint32_t c_zero,
    uint32_t c_up,
    uint32_t c_gate,
    uint32_t c_gated,
    uint32_t c_out,
    uint32_t spill,
    uint32_t c_interm>
FORCE_INLINE void gr_gate_phase() {
    static_assert(spill > 0 && k_tiles % spill == 0, "the partials spill every `spill` K tiles");

    matmul_block_init(c_lr, c_w, 0, 1, 1, 1);
    DataflowBuffer lr(c_lr);
    DataflowBuffer weight(c_w);
    DataflowBuffer nws(c_nws);
    DataflowBuffer zero(c_zero);
    DataflowBuffer interm(c_interm);
    DataflowBuffer up(c_up);
    DataflowBuffer gate(c_gate);
    DataflowBuffer gated(c_gated);
    DataflowBuffer out(c_out);

    // K blocks of `spill` tiles over the `branches` output tiles; between blocks the partials spill to the fp32
    // intermediate CB and reload through SrcA (the DRAM-sharded up matmul's path).
    {
        lr.wait_front(k_tiles);
        weight.wait_front(branches * k_tiles);
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < k_tiles; kb += spill) {
            for (uint32_t b = 0; b < branches; ++b) {
                for (uint32_t kt = kb; kt < kb + spill; ++kt) {
                    matmul_block(c_lr, c_w, kt, b * k_tiles + kt, b, 0, 1, 1, 1);
                }
            }
            if (kb + spill < k_tiles) {
                tile_regs_commit();
                interm.reserve_back(branches);
                tile_regs_wait();
                for (uint32_t b = 0; b < branches; ++b) {
                    pack_tile(b, c_interm);
                }
                tile_regs_release();
                interm.push_back(branches);
                tile_regs_acquire();
                reconfig_data_format_srca(c_w, c_interm);
                copy_init(c_interm);
                interm.wait_front(branches);
                for (uint32_t b = 0; b < branches; ++b) {
                    copy_tile(c_interm, b, b);
                }
                interm.pop_front(branches);
                reconfig_data_format_srca(c_interm, c_w);
                matmul_block_init(c_lr, c_w, 0, 1, 1, 1);
            }
        }
        tile_regs_commit();
        up.reserve_back(branches);
        tile_regs_wait();
        pack_reconfig_data_format(c_up);
        for (uint32_t b = 0; b < branches; ++b) {
            pack_tile(b, c_up);
        }
        tile_regs_release();
        up.push_back(branches);
        weight.pop_front(branches * k_tiles);
        lr.pop_front(k_tiles);
    }

    {
        up.wait_front(branches);
        reconfig_data_format_srca(c_w, c_up);
        copy_init(c_up);
        pack_reconfig_data_format(c_gate);
        sigmoid_tile_init<false>();
        tile_regs_acquire();
        for (uint32_t b = 0; b < branches; ++b) {
            copy_tile(c_up, b, b);
            sigmoid_tile<GR_SFPU_VM, false, false, GR_SFPU_ITER>(b);
        }
        tile_regs_commit();
        gate.reserve_back(branches);
        tile_regs_wait();
        for (uint32_t b = 0; b < branches; ++b) {
            pack_tile(b, c_gate);
        }
        tile_regs_release();
        gate.push_back(branches);
        up.pop_front(branches);
    }

    {
        gate.wait_front(branches);
        nws.wait_front(branches);
        pack_reconfig_data_format(c_gated);
        mul_binary_tile_init();
        for (uint32_t b = 0; b < branches; b += 2) {
            gated.reserve_back(2);
            tile_regs_acquire();
            reconfig_data_format_srca(c_gate, c_nws);
            copy_init(c_nws);
            copy_tile(c_nws, b, 0);
            copy_tile(c_nws, b + 1, 2);
            reconfig_data_format_srca(c_nws, c_gate);
            copy_init(c_gate);
            copy_tile(c_gate, b, 1);
            gr_mul_binary(0, 1, 0);
            copy_tile(c_gate, b + 1, 3);
            gr_mul_binary(2, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, c_gated);
            pack_tile(2, c_gated);
            tile_regs_release();
            gated.push_back(2);
        }
        gate.pop_front(branches);
        nws.pop_front(branches);
    }

    {
        gated.wait_front(branches);
        zero.wait_front(1);
        add_init(c_gated, c_zero, true);
        reconfig_data_format(c_gated, c_zero);
        pack_reconfig_data_format(c_out);
        tile_regs_acquire();
        for (uint32_t b = 0; b < branches; ++b) {
            add_tiles(c_gated, c_zero, b, 0, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
        gated.pop_front(branches);
        zero.pop_front(1);
    }
}
