// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weight worker compute of gdn_core, two phases: in-proj then (has_b) out-proj, each one row tile (in0, k_tiles BF16
// tiles pushed kb at a time) times this core's weight columns, fp32 dest, nc output tiles per chunk.
// Compile-time args: 0 has_b; phase A 1-7: in0 cb, w cb, out cb, k_tiles, kb, chunks, nc; phase B 8-14: the same.
// GR phase first (named gr_role: 1 the down matmul of one partial column, gr_recip_last/kernels/down_phase.h; 2 the
// gate of one hidden column, gr_read/kernels/gate_phase.h; 0 none), then phase A re-configures its formats.  Named
// args: gr_in0, gr_w, gr_out (down: the fp32 partials; gate: the block tile), gr_k, gr_kb, gr_branch_k (down), gr_norm,
// gr_zero, gr_up, gr_gate, gr_gated, gr_interm (gate).

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "../../gr_recip_last/kernels/down_phase.h"
#include "../../gr_read/kernels/gate_phase.h"

template <uint32_t first>
FORCE_INLINE void phase() {
    constexpr uint32_t c_in0 = get_compile_time_arg_val(first);
    constexpr uint32_t c_w = get_compile_time_arg_val(first + 1);
    constexpr uint32_t c_out = get_compile_time_arg_val(first + 2);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(first + 3);
    constexpr uint32_t kb = get_compile_time_arg_val(first + 4);
    constexpr uint32_t chunks = get_compile_time_arg_val(first + 5);
    constexpr uint32_t nc = get_compile_time_arg_val(first + 6);
    static_assert(k_tiles % kb == 0 && nc <= 4, "whole K blocks; at most four fp32 dest tiles");
    reconfig_data_format(c_w, c_in0);
    pack_reconfig_data_format(c_out);
    matmul_block_init(c_in0, c_w, 0, 1, 1, 1);
    DataflowBuffer in0(c_in0);
    DataflowBuffer w(c_w);
    DataflowBuffer out(c_out);
    for (uint32_t c = 0; c < chunks; ++c) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_tiles; k += kb) {
            if (c == 0) {
                in0.wait_front(k + kb);
            }
            w.wait_front(kb * nc);
            for (uint32_t kk = 0; kk < kb; ++kk) {
                for (uint32_t j = 0; j < nc; ++j) {
                    matmul_block(c_in0, c_w, k + kk, kk * nc + j, j, 0, 1, 1, 1);
                }
            }
            w.pop_front(kb * nc);
        }
        tile_regs_commit();
        out.reserve_back(nc);
        tile_regs_wait();
        for (uint32_t j = 0; j < nc; ++j) {
            pack_tile(j, c_out);
        }
        tile_regs_release();
        out.push_back(nc);
    }
    in0.pop_front(k_tiles);
}

// The GR phase (a template, so the role that does not run is never instantiated).
template <uint32_t role>
FORCE_INLINE void gr_prologue() {
    if constexpr (role == 1) {
        constexpr uint32_t c_in0 = get_named_compile_time_arg_val("gr_in0");
        constexpr uint32_t c_w = get_named_compile_time_arg_val("gr_w");
        reconfig_data_format(c_w, c_in0);
        gr_down_phase<
            get_named_compile_time_arg_val("gr_k"),
            get_named_compile_time_arg_val("gr_kb"),
            get_named_compile_time_arg_val("gr_branch_k"),
            c_in0,
            c_w,
            get_named_compile_time_arg_val("gr_out"),
            4>();
    } else if constexpr (role == 2) {
        constexpr uint32_t c_lr = get_named_compile_time_arg_val("gr_in0");
        constexpr uint32_t c_w = get_named_compile_time_arg_val("gr_w");
        constexpr uint32_t k = get_named_compile_time_arg_val("gr_k");
        reconfig_data_format(c_w, c_lr);
        pack_reconfig_data_format(get_named_compile_time_arg_val("gr_up"));
        gr_gate_phase<
            k,
            4,
            c_lr,
            c_w,
            get_named_compile_time_arg_val("gr_norm"),
            get_named_compile_time_arg_val("gr_zero"),
            get_named_compile_time_arg_val("gr_up"),
            get_named_compile_time_arg_val("gr_gate"),
            get_named_compile_time_arg_val("gr_gated"),
            get_named_compile_time_arg_val("gr_out"),
            k,
            get_named_compile_time_arg_val("gr_interm")>();
    }
}

void kernel_main() {
    constexpr uint32_t has_b = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(
        get_compile_time_arg_val(1), get_compile_time_arg_val(2), get_compile_time_arg_val(3));
    gr_prologue<get_named_compile_time_arg_val("gr_role")>();
    phase<1>();
    if constexpr (has_b) {
        phase<8>();
    }
}
