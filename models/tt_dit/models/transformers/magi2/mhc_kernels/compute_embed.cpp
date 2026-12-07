// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a36 "emb" (a36_kernels.embed_rows): Magi2PreviewTransformer.embed's elementwise tail, per tile, the same fp32 SFPU
// ops in the same order as its ttnn ops (binary_ng fp32 multiply / add, then the bf16 typecast):
//   h  = (v * m0 + a * m1) + text                (select_rows, + text_rows)
//   tr = noisy * e_t + m2 * e_0                  (time_rows)
//   out = bf16(h * keep + tr)
// masks: column-broadcast tiles from the reader; keep / e_t / e_0: row 0 broadcast here (exact fp32 unpack-to-dest).
// Dest: full sync (8 fp32 tiles).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_IN = get_compile_time_arg_val(0);
constexpr uint32_t CB_MB = get_compile_time_arg_val(1);
constexpr uint32_t CB_RV = get_compile_time_arg_val(2);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);

FORCE_INLINE void cp(uint32_t cb, uint32_t i, uint32_t d) {
    copy_init(cb);
    copy_tile(cb, i, d);
}
FORCE_INLINE void row(uint32_t i, uint32_t d) {
    unary_bcast_init<BroadcastType::ROW>(CB_RV);
    unary_bcast<BroadcastType::ROW>(CB_RV, i, d);
    unary_bcast_uninit<BroadcastType::ROW>(CB_RV);
}
FORCE_INLINE void mul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
FORCE_INLINE void add(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
}  // namespace
constexpr uint32_t TC_F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

void kernel_main() {
    compute_kernel_hw_startup(CB_IN, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);
    CircularBuffer cbin(CB_IN), cbmb(CB_MB), cbrv(CB_RV), cbo(CB_OUT);
    uint32_t cur_r = 0xFFFFFFFFu;
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / CT;
        if (r != cur_r) {
            if (cur_r != 0xFFFFFFFFu) {
                cbmb.pop_front(4);
            }
            cbmb.wait_front(4);
            cur_r = r;
        }
        cbin.wait_front(3);
        cbrv.wait_front(3);
        tile_regs_acquire();
        cp(CB_IN, 0, 0);  // v
        cp(CB_MB, 0, 1);  // m0
        mul(0, 1, 0);
        cp(CB_IN, 1, 2);  // a
        cp(CB_MB, 1, 1);  // m1
        mul(2, 1, 2);
        add(0, 2, 0);
        cp(CB_IN, 2, 2);  // text
        add(0, 2, 0);
        row(0, 1);  // keep
        mul(0, 1, 0);
        cp(CB_MB, 3, 2);  // noisy
        row(1, 1);        // e_t
        mul(2, 1, 2);
        cp(CB_MB, 2, 3);  // m2
        row(2, 1);        // e_0
        mul(3, 1, 3);
        add(2, 3, 2);
        add(0, 2, 0);
        typecast_tile_init<TC_F32, TC_BF16>();
        typecast_tile<TC_F32, TC_BF16>(0);
        tile_regs_commit();
        cbin.pop_front(3);
        cbrv.pop_front(3);
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(0, CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
    }
    if (cur_r != 0xFFFFFFFFu) {
        cbmb.pop_front(4);
    }
}
