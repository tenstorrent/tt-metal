// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared compute kernel. The two readers differ only in which operands they stage.
//
// Two phases, interleaved (see below), per output block of up to 32 queries of
// one (batch, head), spanning n_d_tiles tiles side by side for D > 32:
//
//   GEOMETRY   msda_geometry.hpp, on the SFPU. Per sampling point it turns the
//              staged (location | reference + offset) and attn tiles into
//              the corner word — the in-bounds flags and in-level index of
//              the floored corner, handed back to the gathers — and the four
//              `attn * bilinear_corner_coefficient` scalar tiles.
//              With TILED_GEOMETRY the operands arrive once per block instead
//              (msda_tiled_geometry.hpp): one window solves each group of 16
//              points of the block, and each point's four scalar tiles are
//              then extracted from its group's weight tiles by matmul.
//
//   REDUCTION  for each of 4 * L * P (input_tiles, scalar_tile) groups:
//                for each d-tile k:
//                  dest[row, col] = input_tile_k[row, col] * scalar_tile[row, 0]
//                  pack into output_cb slot k, accumulating in L1
//
// The four consecutive corner groups of a point therefore sum to the
// bilinear-interpolated, attention-weighted sample, and the L * P points sum
// into the same accumulator. That accumulator is the op's output: no per-sample
// value is ever written back to DRAM, and no [B, Q, H, L, P, D] tensor exists at
// any point. The scalar tile is shared across a group's d-tiles — the weight is
// per query row and independent of D.
//
// Why the geometry is interleaved with the reduction
// --------------------------------------------------
// The reader cannot gather point j's corners until this kernel has floored
// them, and this kernel cannot reduce point j until the reader has gathered
// them. Solving one point ahead of the reduction is what keeps both busy: while
// the reader gathers point j, the SFPU is already solving point j+1. The tiled
// geometry solves a block ahead instead: block t+1 right after block t's first
// reduction (SOLVE_NEXT_BLOCK_AT), so its corner tiles are ready long before
// the reader finishes block t.
//
// Reader contract (see fused_msda_reader_common.hpp):
//   * geom / attn tiles: column 0 holds one query per row, 0 past v_rows; on
//     V2 column 16 of the geom tiles holds the sampling offset (float32 in
//     geom_x/geom_y under float32 reference points, bf16 otherwise). Every
//     other column is zeroed once per CB slot.
//   * tiled geometry instead: the staged page and the reference tile hold a
//     previous block's values in rows >= v_rows, so those rows' scalars are
//     not zero (msda_tiled_geometry.hpp). Rows never mix and the writer drops
//     them.
//   * input_tile: rows that are in range AND in bounds hold the gathered value
//     stick; every other row holds zero or an earlier stick. This kernel
//     zeroes the scalar of every out-of-bounds corner, which is what cancels
//     it.
//
// fp32_dest_acc_en is required. See msda_geometry.hpp.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/fused_msda/device/kernels/msda_dfb_id.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/fused_msda/device/kernels/msda_tiled_geometry.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/fused_msda/device/kernels/msda_work_list.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/fused_msda/device/kernels/compute/msda_geometry.hpp"

constexpr uint32_t input_cb_index = dfb::input_tile;
constexpr uint32_t scalar_cb_index = dfb::scalar;
constexpr uint32_t output_cb_index = dfb::output_tile;
constexpr uint32_t n_d_tiles = get_arg(args::n_d_tiles);  // = ceil(D / 32)

constexpr uint32_t NUM_HEADS = get_arg(args::num_heads);
constexpr uint32_t NUM_LEVELS = get_arg(args::num_levels);
constexpr uint32_t NUM_POINTS = get_arg(args::num_points);
constexpr bool FROM_OFFSETS = get_arg(args::from_offsets) != 0;
// Row-major staging (see fused_msda_reader_common.hpp): the reader hands over a
// point's four corners as one row-major block, tilized here into tiled_cb.
constexpr bool RM_STAGING = get_arg(args::rm_staging) != 0;
constexpr uint32_t tiled_cb_index = dfb_id_if_bound<"tiled_input">();
constexpr uint32_t mul_cb_index = RM_STAGING ? tiled_cb_index : input_cb_index;

constexpr bool TILED_GEOMETRY = get_arg(args::tiled_geometry) != 0;
// float32 reference points on the tiled geometry. The per-point path needs no
// flag: the factory's UnpackToDest on geom_x / geom_y carries them.
constexpr bool TILED_REF_FP32 = get_arg(args::tiled_ref_fp32) != 0;

constexpr uint32_t POINTS_PER_BLOCK = NUM_LEVELS * NUM_POINTS;
static_assert(!TILED_GEOMETRY || POINTS_PER_BLOCK <= fused_msda_tiled_geometry::MAX_POINTS);
// Tiled geometry solves block t+1 before reducing this point of block t. The
// reader publishes block t+1 right after pushing block t's first point, which
// reduce(0) has waited for, so the solve waits at most for that publish.
constexpr uint32_t SOLVE_NEXT_BLOCK_AT = fused_msda_tiled_geometry::SOLVE_NEXT_BLOCK_AT;
static_assert(!TILED_GEOMETRY || POINTS_PER_BLOCK >= fused_msda_tiled_geometry::MIN_POINTS);

// Runtime args: the common axis_constants, CONSTANTS_PER_LEVEL uint32 per level
// in the order fused_msda_program_factory.cpp::append_axis_constants emits, and
// the work split's core_index, num_cores and (MSDA_HOST_COUNTS) valid_counts,
// from which compute derives its tile count as the reader does. With MSDA_DEVICE_COUNTS the counts
// are a tensor only the reader reads; it passes the count through
// dfb::tile_count instead.
constexpr uint32_t CONSTANTS_PER_AXIS = fused_msda_tiled_geometry::CONSTANTS_PER_AXIS;

void kernel_main() {
    DataflowBufferAnyPattern input_cb(dfb::input_tile);
    DataflowBufferAnyPattern scalar_cb(dfb::scalar);
    DataflowBufferAnyPattern output_cb(dfb::output_tile);
    DataflowBufferAnyPattern corner_cb(dfb::corner);
    // Bound only with row-major staging (tiled_cb), only for the per-point
    // geometry (geom_x, geom_y, attn_tile) or only for the tiled geometry.
    DataflowBufferAnyPattern tiled_cb(tiled_cb_index);
    DataflowBufferAnyPattern geom_x_cb(dfb_id_if_bound<"geom_x">());
    DataflowBufferAnyPattern geom_y_cb(dfb_id_if_bound<"geom_y">());
    DataflowBufferAnyPattern attn_tile_cb(dfb_id_if_bound<"attn_tile">());
    DataflowBufferAnyPattern geom_rm_cb(dfb_id_if_bound<"geom_rm">());
    DataflowBufferAnyPattern geom_operand_cb(dfb_id_if_bound<"geom_operand">());
    DataflowBufferAnyPattern ref_tile_cb(dfb_id_if_bound<"ref_tile">());
    DataflowBufferAnyPattern ref_parts_cb(dfb_id_if_bound<"ref_parts">());
    DataflowBufferAnyPattern const_cb(dfb_id_if_bound<"consts">());
    DataflowBufferAnyPattern weight_cb(dfb_id_if_bound<"weights">());

    compute_kernel_hw_startup(input_cb_index, scalar_cb_index, output_cb_index);

#ifdef MSDA_DEVICE_COUNTS
    DataflowBufferAnyPattern tile_count_cb(dfb::tile_count);
    tile_count_cb.wait_front(1);
    const uint32_t num_output_tiles = tile_count_cb.read_tile_value(0, 0);
    tile_count_cb.pop_front(1);
#elif defined(MSDA_HOST_COUNTS)
    const auto valid_counts = get_arg(args::valid_counts);
    const uint32_t num_output_tiles =
        fused_msda_work::core_run(
            fused_msda_work::active_tiles([&](uint32_t b) { return valid_counts[b]; }, MSDA_BATCH, NUM_HEADS),
            get_arg(args::core_index),
            get_arg(args::num_cores))
            .count;
#else
    const uint32_t num_output_tiles =
        fused_msda_work::AllValidWorkList<MSDA_BATCH, get_arg(args::num_queries), NUM_HEADS>(
            get_arg(args::core_index), get_arg(args::num_cores))
            .run.count;
#endif

    // Per-level normalized -> pixel constants, folded on the host so that
    // align_corners / locations_in_grid_space / from_offsets never become a
    // branch on device. See fused_msda_program_factory.cpp::axis_constants.
    fused_msda_geometry::AxisConstants kx[NUM_LEVELS];
    fused_msda_geometry::AxisConstants ky[NUM_LEVELS];
    const auto axis_args = get_arg(args::axis_constants);
    auto axis_constants = [&](uint32_t a) {
        return fused_msda_geometry::AxisConstants{
            .primary_scale = axis_args[a + 0],
            .secondary_scale = axis_args[a + 1],
            .bias = axis_args[a + 2],
            .extent = axis_args[a + 3],
        };
    };
    for (uint32_t l = 0; l < NUM_LEVELS; ++l) {
        const uint32_t base = fused_msda_tiled_geometry::CONSTANTS_PER_LEVEL * l;
        kx[l] = axis_constants(base);
        ky[l] = axis_constants(base + CONSTANTS_PER_AXIS);
    }

    const fused_msda_geometry::BlockPipes block_cb{
        .rm = geom_rm_cb,
        .operands = geom_operand_cb,
        .ref = ref_tile_cb,
        // Must agree with block<..., TILED_REF_FP32>: it pops one tile here,
        // the split's tiles when float32.
        .ref_parts = TILED_REF_FP32 ? ref_parts_cb : ref_tile_cb,
        .consts = const_cb,
        .weights = weight_cb,
        .corner = corner_cb,
    };
    auto& mul_cb = RM_STAGING ? tiled_cb : input_cb;

    // Seeded with what startup left SrcA on (icb0), so the first geometry copy
    // reconfigures rather than comparing a CB against itself.
    uint32_t srca_cb = input_cb_index;

    if constexpr (TILED_GEOMETRY) {
        const_cb.wait_front(fused_msda_tiled_geometry::const_tiles(POINTS_PER_BLOCK));
        if (num_output_tiles > 0) {
            fused_msda_geometry::block<POINTS_PER_BLOCK, TILED_REF_FP32>(block_cb, srca_cb);
        }
    }

    for (uint32_t out = 0; out < num_output_tiles; ++out) {
        // Reserve the block's output tiles up front; the reduction accumulates
        // into them in L1, so they stay resident for every point of the block.
        output_cb.reserve_back(n_d_tiles);

        // Inlined so the DFB ids fold; called out of line, it takes them as runtime values.
        auto solve_geometry = [&](uint32_t j) __attribute__((always_inline)) {
            const uint32_t l = j / NUM_POINTS;
            // The geometry packs plain results. The previous point's reduction
            // left L1 accumulate enabled, so it has to be cleared before these
            // packs or they would add into the accumulator.
            pack_reconfig_l1_acc(0);
            fused_msda_geometry::point<FROM_OFFSETS>(
                geom_x_cb, geom_y_cb, attn_tile_cb, corner_cb, scalar_cb, kx[l], ky[l], srca_cb);
        };

        // One point of lookahead, matching the reader's: point j+1 is solved on
        // the SFPU while the reader gathers point j's corners over the NoC.
        if constexpr (!TILED_GEOMETRY) {
            solve_geometry(0);
        }

        for (uint32_t j = 0; j < POINTS_PER_BLOCK; ++j) {
            if constexpr (TILED_GEOMETRY) {
                // The previous point's reduction left L1 accumulate enabled;
                // these packs must overwrite.
                pack_reconfig_l1_acc(0);
                fused_msda_geometry::extract<POINTS_PER_BLOCK>(block_cb, scalar_cb, j, srca_cb);
                if (j == SOLVE_NEXT_BLOCK_AT && out + 1 < num_output_tiles) {
                    fused_msda_geometry::block<POINTS_PER_BLOCK, TILED_REF_FP32>(block_cb, srca_cb);
                }
            } else if (j + 1 < POINTS_PER_BLOCK) {
                solve_geometry(j + 1);
            }

            if constexpr (RM_STAGING) {
                // Tilize all four corners in one pass; the packer must not
                // accumulate into tiled_cb.
                pack_reconfig_l1_acc(0);
                tilize_init(input_cb_index, 4 * n_d_tiles, tiled_cb_index);
                input_cb.wait_front(4 * n_d_tiles);
                tiled_cb.reserve_back(4 * n_d_tiles);
                tilize_block(input_cb_index, 4 * n_d_tiles, tiled_cb_index);
                tiled_cb.push_back(4 * n_d_tiles);
                input_cb.pop_front(4 * n_d_tiles);
                tilize_uninit(input_cb_index, tiled_cb_index);
            }

            bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(mul_cb_index, scalar_cb_index);
            srca_cb = mul_cb_index;
            if constexpr (RM_STAGING) {
                mul_cb.wait_front(4 * n_d_tiles);
            }
            // out[k] += input_c[k] * scalar_c (COL broadcast) over the four
            // corners of every point. The scalar is per query row and
            // independent of D, so one scalar tile serves all n_d_tiles.
            for (uint32_t c = 0; c < 4; ++c) {
                // The block's first corner overwrites the accumulator; all
                // later corners and points accumulate into it.
                pack_reconfig_l1_acc((j == 0 && c == 0) ? 0 : 1);
                if constexpr (!RM_STAGING) {
                    mul_cb.wait_front(n_d_tiles);
                }
                scalar_cb.wait_front(1);
                const uint32_t first = RM_STAGING ? c * n_d_tiles : 0;
                for (uint32_t k = 0; k < n_d_tiles; ++k) {
                    tile_regs_acquire();
                    mul_tiles_bcast<BroadcastType::COL>(mul_cb_index, scalar_cb_index, first + k, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    // out_of_order_output=true so each iteration packs to an
                    // explicit slot (= k); the L1-acc mode then decides
                    // overwrite vs accumulate. The default would auto-advance
                    // the write pointer and clobber L1 past the block after the
                    // first corner.
                    pack_tile<true>(0, output_cb_index, k);
                    tile_regs_release();
                }
                if constexpr (!RM_STAGING) {
                    mul_cb.pop_front(n_d_tiles);
                }
                scalar_cb.pop_front(1);
            }
            if constexpr (RM_STAGING) {
                mul_cb.pop_front(4 * n_d_tiles);
            }
        }
        pack_reconfig_l1_acc(0);
        output_cb.push_back(n_d_tiles);
    }
}
