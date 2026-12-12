// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/tilize.h"
#include "api/compute/reduce.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "experimental/kernel_args.h"

template <uint32_t tiles_per_reduction, typename InDFB, typename ScalarDFB, typename OutDFB>
inline void reduce_h_fused(InDFB in_dfb, ScalarDFB scalar_dfb, OutDFB out_dfb) {
    const uint32_t in_cb_id = in_dfb.get_id();
    const uint32_t in_scalar_cb_id = scalar_dfb.get_id();
    const uint32_t out_cb_id = out_dfb.get_id();
    tile_regs_acquire();
    in_dfb.wait_front(4);

    // Template parameters for unpack_tilizeA_B_block:
    constexpr bool use_neginf_srcA = false;  // Don't use negative infinity for source A
    constexpr bool reload_srcB = true;       // Reload source B (bilinear weights) for each operation
    constexpr bool zero_srcA = false;        // Don't zero source A
    constexpr bool zero_srcA_reduce = true;  // Zero source A for reduce operation

    // Function parameters:
    constexpr uint32_t scalar_tile_idx = 0;  // Tile index for scalar CB (only 1 tile of weights loaded)
    constexpr uint32_t num_faces = 2;  // Unpack 2 faces (top faces contain 4 rows needed for bilinear interpolation)

    unpack_tilizeA_B_block<use_neginf_srcA, reload_srcB, zero_srcA, zero_srcA_reduce>(
        in_cb_id, in_scalar_cb_id, tiles_per_reduction, scalar_tile_idx);
    for (uint32_t c_i = 0; c_i < tiles_per_reduction; ++c_i) {
        reduce_tile_math<REDUCE_OP, REDUCE_DIM>(
            c_i, num_faces);  // Reduce the 2 faces (containing 4 rows for bilinear interpolation)
    }
    in_dfb.pop_front(4);

    tile_regs_wait();
    tile_regs_commit();
    pack_untilize_dest<tiles_per_reduction>(out_cb_id); /* face geometry comes from out_cb metadata */
    tile_regs_release();

    out_dfb.push_back(tiles_per_reduction);
}

void kernel_main() {
    // Runtime argument - work count for this core
    uint32_t nsticks_per_core_by_nblocks = get_arg(args::nsticks_per_core_by_nblocks);

    constexpr auto tilize_reduce_cb_0 = dfb::tilize_reduce_0;
    constexpr auto tilize_reduce_cb_1 = dfb::tilize_reduce_1;
    constexpr auto in_scalar_cb_id1 = dfb::scalar_1;
    constexpr auto in_scalar_cb_id2 = dfb::scalar_2;
    constexpr auto out_cb_id = dfb::out;

    constexpr uint32_t in_ntiles_c = get_arg(args::in_ntiles_c);
    constexpr uint32_t in_ntiles_hwc = get_arg(args::in_ntiles_hwc);
    constexpr uint32_t window_size_hw = get_arg(args::window_size_hw);
    constexpr uint32_t out_ntiles_c = get_arg(args::out_ntiles_c);
    constexpr uint32_t blocks = get_arg(args::blocks);
    constexpr uint32_t input_block_size_bytes = get_arg(args::input_block_size_bytes);

    constexpr uint32_t MAX_TILES_PER_REDUCTION = 8;

    constexpr uint32_t max_tiles_per_iter =
        in_ntiles_c < MAX_TILES_PER_REDUCTION ? in_ntiles_c : MAX_TILES_PER_REDUCTION;
    constexpr uint32_t partial_iter_output_tiles =
        in_ntiles_c % MAX_TILES_PER_REDUCTION == 0 ? max_tiles_per_iter : in_ntiles_c % MAX_TILES_PER_REDUCTION;

    constexpr uint32_t num_output_tiles = out_ntiles_c;  //* nblocks;

    constexpr bool use_neginf_srcA = false;  // Don't use negative infinity for source A
    constexpr bool zero_srcA_reduce = true;  // Zero source A for reduce operation

    DataflowBuffer tilize_reduce_dfb0(tilize_reduce_cb_0);
    DataflowBuffer tilize_reduce_dfb1(tilize_reduce_cb_1);
    DataflowBuffer scalar_dfb_1(in_scalar_cb_id1);
    DataflowBuffer scalar_dfb_2(in_scalar_cb_id2);
    DataflowBuffer out_dfb(out_cb_id);

    compute_kernel_hw_startup(tilize_reduce_cb_0, in_scalar_cb_id1, out_cb_id);
    tilizeA_B_reduce_init<use_neginf_srcA, zero_srcA_reduce>(tilize_reduce_cb_0, in_scalar_cb_id1, max_tiles_per_iter);
    pack_untilize_dest_init<max_tiles_per_iter>(out_cb_id); /* face geometry comes from out_cb metadata */
    for (uint32_t i = 0; i < nsticks_per_core_by_nblocks; i++) {
        auto cur_in_dfb = (i % 2 == 0) ? tilize_reduce_dfb0 : tilize_reduce_dfb1;
        auto cur_scalar_dfb = (i % 2 == 0) ? scalar_dfb_1 : scalar_dfb_2;

        for (uint32_t j = 0; j < blocks - 1; j++) {
            reduce_h_fused<max_tiles_per_iter>(cur_in_dfb, cur_scalar_dfb, out_dfb);
            cur_scalar_dfb.pop_front(1);
        }
        reduce_h_fused<partial_iter_output_tiles>(cur_in_dfb, cur_scalar_dfb, out_dfb);
        cur_scalar_dfb.pop_front(1);
    }

#ifdef ARCH_QUASAR
    // Nothing reads the output DFB (it is the borrowed output shard). On Quasar its posted tile counts must drain
    // before the kernel can exit, so release the entries here; WH/BH have no such wait and skip the cost.
    constexpr uint32_t out_tiles_per_stick = max_tiles_per_iter * (blocks - 1) + partial_iter_output_tiles;
    for (uint32_t i = 0; i < nsticks_per_core_by_nblocks; i++) {
        out_dfb.wait_front(out_tiles_per_stick);
        out_dfb.pop_front(out_tiles_per_stick);
    }
#endif
}  // void kernel_main()
