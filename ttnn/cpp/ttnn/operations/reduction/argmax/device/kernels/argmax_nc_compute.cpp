// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/shift.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

/**
 * Register-based argmax, element-wise across the tiles the reader supplies: along a non-HW (N or C)
 * dim for TILE-layout inputs, along any dim but the last for ROW_MAJOR inputs.
 *
 * For each output tile, the reader pushes `num_reduce_tiles` value tiles into
 * dfb::val (fp32, or bf16 declared as UInt16). Indices are NOT staged through a DFB — we materialize
 * them as uint32 scalars directly inside DST via fill_tile_int<UInt32>. This
 * matters because tt-metal's host-side unpack-to-dest plumbing only honors
 * UnpackToDestFp32 for Float32 CBs (see jit_build/data_format.cpp); a UInt32 CB
 * is silently forced through the SrcA datapath, which when alternated with the
 * bf16/fp32 value CB corrupts the low 16 bits of each uint32 index slot.
 *
 * The kernel tracks two running accumulators per output tile in DST:
 *   slot 0: max_val (fp value)
 *   slot 1: argmax  (int32 index, packed directly to UInt32 output)
 * plus three scratch slots (2,3,4) for the per-step new_val / new_idx, keep mask
 * and compare result. Five 32-bit tiles need the whole of DST, so the factory
 * runs it single-buffered; each value tile is then unpacked once per step.
 *
 * Both the max-value and argmax updates run through `where_tile`, just with
 * different DataFormat template parameters (Float32 / Int32) — same SFPU op,
 * different load/store mod. Using a single `where_tile_init()` avoids an
 * SFPCONFIG macro collision: `binary_max_min_init` and `where_tile_init` both
 * write SFPCONFIG macros 0 and 1, so they can't coexist in the same kernel.
 *
 * NaN follows PyTorch: a NaN outranks every number and the first NaN wins. So
 * the running max is kept when new_val <= max_val (false if either is NaN) or
 * when max_val is already NaN (max_val != max_val). This needs every value in
 * DST bit for bit, as a float32. fp32 tiles are unpacked straight to DST. A bf16
 * tile cannot be, and unpacked as a float it goes through SrcA, where a NaN
 * becomes an infinity of the same sign. So the bf16 value DFB is declared UInt16:
 * the 16 bits arrive in DST untouched, as an integer, and a shift left by 16
 * turns them into the float32 with the same value (a bf16 is the upper half of
 * that float32), NaN, sign and payload included. See load_value below.
 *
 *   keep   = (max_val != max_val) ? 1 : (new_val <= max_val)
 *   max    = where<Float32>(keep, max, new_val)
 *   argmax = where<Int32>  (keep, argmax, new_idx)
 *
 * `where_tile` checks the condition slot with SFPSETCC's LREG_EQ0 modifier —
 * any nonzero bit pattern is true, all-zero is false — so the raw 0/1 outputs
 * of the compares feed it directly. Keeping the max on equality makes the
 * first index win on ties, matching PyTorch.
 */
void kernel_main() {
    constexpr uint32_t num_output_tiles = get_arg(args::num_output_tiles);
    constexpr uint32_t num_reduce_tiles = get_arg(args::num_reduce_tiles);
    constexpr bool widen_bfloat16 = get_arg(args::widen_bfloat16) != 0;

    constexpr uint32_t dfb_val = dfb::val;
    constexpr uint32_t dfb_out = dfb::out;
    constexpr uint32_t onetile = 1;

    DataflowBuffer dfb_val_obj(dfb_val);
    DataflowBuffer dfb_out_obj(dfb_out);

    // Slot layout inside DST (32-bit mode):
    //   slot 0: max_val       (fp value)
    //   slot 1: argmax        (uint32 index)
    //   slot 2: new_val, then new_idx                     (scratch)
    //   slot 3: isnan(max_val), then keep                 (scratch, raw 0/1)
    //   slot 4: (new_val <= max_val)                      (scratch, raw 0/1)
    constexpr uint32_t dst_max = 0;
    constexpr uint32_t dst_argmax = 1;
    constexpr uint32_t dst_scratch_a = 2;
    constexpr uint32_t dst_scratch_b = 3;
    constexpr uint32_t dst_scratch_c = 4;

    compute_kernel_hw_startup(dfb_val, dfb_out);
    copy_init(dfb_val);
    // SFPU op inits. `where_tile_init` and `binary_max_min_init` BOTH install
    // SFPCONFIG macros 0 and 1 with different semantics, so they cannot be
    // active simultaneously. We sidestep the collision by using `where_tile`
    // for BOTH the max update (over fp32 values) and the argmax update (over
    // int32 indices) — same op, only the DataFormat template parameter differs.
    le_binary_tile_init();  // the fp32 compare init is op-independent, so it covers ne_binary_tile too
    where_tile_init();
    fill_tile_init();
    if constexpr (widen_bfloat16) {
        left_shift_tile_init();
    }

    // Front tile of dfb::val -> DST slot, as float32 bits. The Int32 shift also clears whatever the
    // unpack of a 16-bit integer left in the upper half of the 32-bit DST word.
    auto load_value = [&](uint32_t dst_slot) {
        copy_tile(dfb_val, 0, dst_slot);
        if constexpr (widen_bfloat16) {
            left_shift_tile<DataFormat::Int32>(dst_slot, 16);
        }
    };

    for (uint32_t out_i = 0; out_i < num_output_tiles; ++out_i) {
        tile_regs_acquire();

        // --- Initialize running accumulators from tile k=0 ---
        // max_val <- val[0]
        dfb_val_obj.wait_front(onetile);
        load_value(dst_max);
        dfb_val_obj.pop_front(onetile);

        // argmax <- 0 (uint32, materialized in-place via SFPU)
        fill_tile_int<DataFormat::UInt32>(dst_argmax, 0u);

        // --- Reduce over remaining tiles k=1 .. num_reduce_tiles-1 ---
        for (uint32_t k = 1; k < num_reduce_tiles; ++k) {
            dfb_val_obj.wait_front(onetile);

            // new_val -> scratch_a
            load_value(dst_scratch_a);
            dfb_val_obj.pop_front(onetile);

            // isnan(max_val) = (max_val != max_val) -> scratch_b
            ne_binary_tile(dst_max, dst_max, dst_scratch_b);

            // (new_val <= max_val) -> scratch_c; false if either is NaN
            le_binary_tile(dst_scratch_a, dst_max, dst_scratch_c);

            // keep = isnan(max_val) ? 1 : (new_val <= max_val) -> scratch_b
            where_tile<DataFormat::Float32>(dst_scratch_b, dst_scratch_b, dst_scratch_c, dst_scratch_b);

            // max_val = keep ? max_val : new_val  (fp32 ternary; in-place)
            where_tile<DataFormat::Float32>(dst_scratch_b, dst_max, dst_scratch_a, dst_max);

            // Overwrite scratch_a with new_idx = k (uint32) directly via SFPU,
            // bypassing the DFB / SrcA unpack path entirely.
            fill_tile_int<DataFormat::UInt32>(dst_scratch_a, k);

            // argmax = keep ? argmax : new_idx   (int32 ternary; in-place)
            where_tile<DataFormat::Int32>(dst_scratch_b, dst_argmax, dst_scratch_a, dst_argmax);
        }

        tile_regs_commit();

        dfb_out_obj.reserve_back(onetile);
        tile_regs_wait();
        pack_tile(dst_argmax, dfb_out);
        tile_regs_release();
        dfb_out_obj.push_back(onetile);
    }
}
