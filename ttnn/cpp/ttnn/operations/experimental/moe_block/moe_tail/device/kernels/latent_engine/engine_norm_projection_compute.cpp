// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// engine_norm_projection_compute: a latent engine core's compute. Per row block: my own rows' shares tilized into
// their landing slots. Each step computes local squares, reduces them once per row, projects a K half in DEST
// (my finished columns kept, the partner's sent), and finishes the previous step's
//   output = (mine + the partner's) x rsqrt(sum of squares / latent_dim + eps) + shared expert
// (the latent rmsnorm folded: its weight is in W', the 1 / rms applied to the fp32 sums).

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/matmul_fidelity.hpp"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tilize.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/output_math.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/output_partition.hpp"

constexpr uint32_t k_half_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kKHalfTiles);
constexpr uint32_t engine_columns = get_named_compile_time_arg_val(moe_tail_named_args::kEngineColumns);
constexpr uint32_t panel_columns = get_named_compile_time_arg_val(moe_tail_named_args::kPanelColumns);
constexpr uint32_t max_share_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kMaxShareTiles);
constexpr uint32_t exchange_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kExchangeTiles);
// row blocks (the kernel's own loop) and the landing slots a block (the CB_LANDING pushes a block: own steps, then
// filler)
constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
constexpr bool local_square = get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) != 0;
constexpr uint32_t ring_slots = get_named_compile_time_arg_val(moe_tail_named_args::kRingSlots);
constexpr uint32_t reduction_column = get_named_compile_time_arg_val(moe_tail_named_args::kReductionColumn);
constexpr uint32_t max_steps = get_named_compile_time_arg_val(moe_tail_named_args::kMaxSteps);
// (moe_tail_program_factory's engine_cb)
constexpr uint32_t CB_UP_WEIGHTS = 0, CB_RING = 1, CB_ROW_SQUARES = 2, CB_MY_SQUARES = 3, CB_ONES = 4, CB_FINISHED = 5,
                   CB_EXCHANGE_SEND = 6, CB_SUM_OF_SQUARES = 7;
constexpr uint32_t CB_EXCHANGE_RECEIVE = 8, CB_SHARED_EXPERT = 9, CB_OUTPUT = 10, CB_LANDING = 11, CB_OWN_ROWS = 12;
// DEST: 8 fp32 tiles (fp32 accumulation, full sync - the host's ComputeConfigDescriptor). The squares use tile 0 for
// the running sum and 1 .. 7 for the remaining squares in each batch.
constexpr uint32_t dest_tiles = 8;
// The seven-tile path runs on Blackhole with FP32 DEST and full tiles.
#if defined(ARCH_BLACKHOLE)
constexpr bool grouped_output = local_square;
#else
constexpr bool grouped_output = false;
#endif

// A BF16 square fits exactly in FP32. Accumulate in the original K order,
// keeping one vector in registers instead of writing each intermediate to DEST.
// Each tile has 32 SFPU rows, eight per face.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <uint32_t Count>
inline void tail_squares() {
#pragma GCC unroll 8
    for (int row = 0; row < 8; ++row) {
        const sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat sum = a * a;
#pragma GCC unroll 5
        for (uint32_t i = 1; i < Count; ++i) {
            const sfpi::vFloat z = sfpi::dst_reg[32 * i];
            sum = sum + z * z;
        }
        sfpi::dst_reg[0] = sum;
        sfpi::dst_reg++;
    }
}

// Tiles 5..7 contain a running sum and the final two BF16 inputs.
// Keep the original FP32 addition order across the two batches.
inline void complete_squares() {
#pragma GCC unroll 8
    for (int row = 0; row < 8; ++row) {
        sfpi::vFloat sum = sfpi::dst_reg[0];
        const sfpi::vFloat a = sfpi::dst_reg[32];
        const sfpi::vFloat b = sfpi::dst_reg[64];
        sum = sum + a * a;
        sfpi::dst_reg[0] = sum + b * b;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void init_square_macros() {
    // Macro i loads z into register i. Override VB with that same
    // register, then accumulate z*z + the preceding vector sum.
    TTI_SFPMAD(0, 0, 1, 12, 0);
    TTI_SFPMAD(1, 0, 0, 13, 0);
    TTI_SFPMAD(2, 0, 3, 14, 0);
    TTI_SFPMAD(3, 0, 2, 15, 0);
    tail_macro<0, 0x80 | 4>();
    tail_macro<1, 0x80 | 5>();
    tail_macro<2, 0x80 | 6>();
    tail_macro<3, 0x80 | 7>();
    TTI_SFPCONFIG(0x200, 8, 1);  // Count issued instructions for MAD delays.
}

// Each FP32 tile spans 64 address units. Advance twice per pair of
// vectors. Interleaving the two sums separates dependent MADs by two
// cycles while preserving the tile order of each FP32 sum. Clear the
// prior sums before loading the first BF16 input of each pair.
template <uint32_t Count>
inline void square_vectors() {
#pragma GCC unroll 4
    for (uint32_t pair = 0; pair < 4; ++pair) {
        TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        TTI_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, 0);
#pragma GCC unroll 6
        for (uint32_t i = 0; i < Count; ++i) {
            const uint32_t reg = i & 1;
            TTI_SFPLOADMACRO((reg << 2) | reg, InstrModLoadStore::DEFAULT, ADDR_MOD_7, i * 64);
            TTI_SFPLOADMACRO(((2 + reg) << 2) | (2 + reg), InstrModLoadStore::DEFAULT, ADDR_MOD_7, i * 64 + 2);
        }
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPSTORE((Count - 1) & 1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPSTORE(2 + ((Count - 1) & 1), InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    }
}
}  // namespace ckernel::sfpu
#endif
#endif

#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
constexpr bool scheduled_scale = grouped_output && (max_steps == 4 || row_blocks == 2);
#else
constexpr bool scheduled_scale = false;
#endif

template <uint32_t Count>
ALWI void tail_squares_tile() {
    MATH((SFPU_UNARY_INIT(unused)));
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
    if constexpr (local_square && (Count == 5 || Count == 6)) {
        MATH((ckernel::sfpu::init_square_macros()));
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, square_vectors, (Count), 0, VectorMode::RC)));
        return;
    }
#endif
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, tail_squares, (Count), 0, VectorMode::RC)));
}

void kernel_main() {
#ifdef ARCH_BLACKHOLE
    constexpr bool early_peer =
        DST_SYNC_MODE == DstSync::SyncFull && DST_ACCUM_MODE && engine_columns == 11 && max_steps == 8 &&
        k_half_tiles == 56 && exchange_tiles == 4 &&
        ((finish_workers && pipeline_blocks && row_blocks == 2 &&
          get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == moe_tail_transport::kFolded) ||
         (edge_finish && row_blocks == 1 &&
          get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == moe_tail_transport::kRectangular));
#else
    constexpr bool early_peer = false;
#endif
    // args: my column's tiles, my finished columns' offset in them and count, squares K range, steps, own steps,
    // local tilize width, row reducer flag, then the W' K range bounds after the first (the writer pushes W' range by
    // range)
    const uint32_t column_tiles = get_arg_val<uint32_t>(0), initial_offset = get_arg_val<uint32_t>(1);
    const uint32_t initial_count = get_arg_val<uint32_t>(2);
    const uint32_t share_k_first = get_arg_val<uint32_t>(3), share_k_end = get_arg_val<uint32_t>(4);
    const uint32_t steps = get_arg_val<uint32_t>(5), own_steps = get_arg_val<uint32_t>(6);
    const bool reduce_row = get_arg_val<uint32_t>(8) != 0;
    const bool second = finish_workers && reduce_row && column_tiles == 5;
    const bool delegated = (finish_workers || edge_finish) && (column_tiles == 6 || second);
    // The 56 square tiles and 56 output tiles use the same column boundaries.
    const OutputPartition partition{initial_count, column_tiles == 5 && !delegated, share_k_first};
    constexpr uint32_t w_k_bounds_arg = 9;
    uint32_t w_ranges_waited = 0, w_k_next = 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_RING, CB_UP_WEIGHTS, CB_FINISHED);
    auto prepare_rows = [&]() {
        // my shares of my own rows tilized into their landing slots (no separate tilize: the combine's rows read once);
        // the reader pushes whole max_share_tiles blocks. (Not compute_kernel_lib::tilize: the share's width is a
        // runtime value smaller than the block it pushes / pops, which the helper's compile-time block width cannot
        // express.)
        for (uint32_t own_step = 0; own_step < own_steps; ++own_step) {
            DeviceZoneScopedN("TL-TILIZE");
            const uint32_t share_tiles = get_arg_val<uint32_t>(7);
            cb_wait_front(CB_OWN_ROWS, max_share_tiles);
            cb_reserve_back(CB_LANDING, max_share_tiles);
            // A column without a transport share still consumes the same
            // number of input pages and reserves the same landing addresses.
            if (share_tiles != 0) {
                reconfig_data_format_srca(CB_OWN_ROWS);
                pack_reconfig_data_format(CB_LANDING);
                tilize_init(CB_OWN_ROWS, share_tiles, CB_LANDING);
                tilize_block(CB_OWN_ROWS, share_tiles, CB_LANDING);
                tilize_uninit(CB_OWN_ROWS, CB_LANDING);
            }
            cb_push_back(CB_LANDING, max_share_tiles);
            cb_pop_front(CB_OWN_ROWS, max_share_tiles);
        }
        // (the other steps' slots - landed by the gather: filler, so the CB's pointer is back at its base once the
        // writer pops the block's whole CB)
        if (own_steps < max_steps) {
            cb_reserve_back(CB_LANDING, (max_steps - own_steps) * max_share_tiles);
            cb_push_back(CB_LANDING, (max_steps - own_steps) * max_share_tiles);
        }
    };
    for (uint32_t block = 0; block < row_blocks; ++block) {
        if (!pipeline_blocks || block == 0) {
            prepare_rows();
        }
        constexpr bool reducer_only_ones = local_square && row_blocks == 1 && max_steps == 4;
        if (block == 0 && (!reducer_only_ones || reduce_row)) {
            cb_wait_front(CB_ONES, 1);  // (once a call: never popped)
        }
        // output = (mine + the partner's) x scale + shared expert for the oldest step not yet out - run behind the
        // next step's squares, reduction and matmul (the partner's half and its sum of squares land meanwhile: the
        // exchange's round trip off the step's critical path)
        const bool local_last = second && block + 1 == row_blocks;
        const bool can_overlap = early_peer && !delegated && column_tiles == 5;
        auto output_step = [&](uint32_t output_index, bool overlap) {
            const uint32_t finished_count = partition.count(output_index);
            const uint32_t received = local_last ? 2 * exchange_tiles : exchange_tiles;
            DeviceZoneScopedN("TL-OUT");
            cb_wait_front(CB_EXCHANGE_RECEIVE, received);
#ifdef ARCH_BLACKHOLE
            if (overlap) {
                // PACK reads only projection slots 0..4. The FP32 unpacker
                // can populate 5..7 once MATH has committed the projection.
                // Use the LLK handshake for these disjoint slots. copy_tile
                // requires ownership of all of DEST in full-sync mode.
                static_assert(dest_partner == 5 && dest_partner + 3 == dest_tiles);
                reconfig_data_format_srca(CB_EXCHANGE_RECEIVE);
                copy_init(CB_EXCHANGE_RECEIVE);
                for (uint32_t j = 0; j < finished_count; ++j) {
                    UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                        CB_EXCHANGE_RECEIVE, j, dest_partner + j)));
                    MATH((llk_math_eltwise_unary_datacopy<
                          DataCopyType::A2D,
                          DST_ACCUM_MODE,
                          BroadcastType::NONE,
                          UnpackToDestEn>(dest_partner + j, CB_EXCHANGE_RECEIVE)));
                }
            }
#endif
            if (!local_last) {
                cb_wait_front(CB_SUM_OF_SQUARES, 1);
            }
            cb_wait_front(CB_FINISHED, partition.pages());
            cb_wait_front(CB_SHARED_EXPERT, partition.pages());
            cb_reserve_back(CB_OUTPUT, partition.pages());
            if constexpr (grouped_output) {
                // The preceding FP32 packs have released DEST. Prepare the BF16
                // output format while math combines the partials and residual.
                pack_reconfig_data_format(CB_OUTPUT);
            }
            // Wait for PACK before overwriting slots 0..4.
            tile_regs_acquire();
            // On the last step of the delegated reducer the reader
            // publishes both sums in the peer buffer and retires the sum CB.
            const uint32_t scale_cb = local_last ? CB_EXCHANGE_RECEIVE : CB_SUM_OF_SQUARES;
            if (!overlap) {
                reconfig_data_format_srca(scale_cb);
                copy_init(scale_cb);
            }
            copy_tile(scale_cb, local_last ? exchange_tiles : 0, dest_scale);
            // All three inputs use the same FP32 unpack-to-DEST configuration.
            if constexpr (!grouped_output) {
                reconfig_data_format_srca(CB_EXCHANGE_RECEIVE);
                copy_init(CB_EXCHANGE_RECEIVE);
            }
            copy_tile(CB_EXCHANGE_RECEIVE, exchange_tiles - 1, dest_partner_sum);
            if (!overlap) {
                for (uint32_t j = 0; j < finished_count; ++j) {
                    copy_tile(CB_EXCHANGE_RECEIVE, j, dest_partner + j);
                }
            }
            if constexpr (!grouped_output) {
                // scale = rsqrt((my half's + the partner's sum of squares) / latent_dim + eps)
                add_binary_tile_init();
                add_binary_tile(dest_scale, dest_partner_sum, dest_scale, VectorMode::C);
                binop_with_scalar_tile_init();
                mul_unary_tile(dest_scale, inverse_latent_dim_bits, VectorMode::C);
                add_unary_tile(dest_scale, norm_eps_bits, VectorMode::C);
                rsqrt_tile_init();
                rsqrt_tile(dest_scale, VectorMode::C);
                reconfig_data_format_srca(CB_FINISHED);
                copy_init(CB_FINISHED);
            } else {
                tail_mean_tile();
            }
            for (uint32_t j = 0; j < finished_count; ++j) {
                copy_tile(CB_FINISHED, j, dest_mine + j);
            }
            // For two outputs, tile 3 is unused and tile 4 is free after tail_mean_tile.
            // Keep both shared tiles beside the partials and add them during scaling.
            if (!scheduled_scale && pipeline_blocks && finish_workers && grouped_output && finished_count == 2) {
                reconfig_data_format_srca(CB_SHARED_EXPERT);
                copy_init(CB_SHARED_EXPERT);
                copy_tile(CB_SHARED_EXPERT, 0, dest_shared_pair);
                copy_tile(CB_SHARED_EXPERT, 1, dest_shared_pair + 1);
                tail_scale_tile<2, true, true>();
            } else {
                if (finished_count == 3) {
                    scaled_tile<3, grouped_output, scheduled_scale>();
                } else if (finished_count == 2) {
                    scaled_tile<2, grouped_output, scheduled_scale>();
                } else {
                    tail_scale_tile<1, grouped_output>();
                }
                reconfig_data_format_srca(CB_SHARED_EXPERT);
                copy_init(CB_SHARED_EXPERT);
                for (uint32_t j = 0; j < finished_count; ++j) {
                    copy_tile(CB_SHARED_EXPERT, j, dest_shared_expert + j);
                }
                if constexpr (grouped_output) {
                    if (finished_count == 3) {
                        add_residual_tile<3, local_square>();
                    } else if (finished_count == 2) {
                        add_residual_tile<2, local_square>();
                    } else {
                        add_residual_tile<1, local_square>();
                    }
                } else {
                    add_binary_tile_init();
                    for (uint32_t j = 0; j < finished_count; ++j) {
                        add_binary_tile(dest_mine + j, dest_shared_expert + j, dest_mine + j);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (!grouped_output) {
                pack_reconfig_data_format(CB_OUTPUT);
            }
            for (uint32_t j = 0; j < finished_count; ++j) {
                pack_tile<balance_outputs>(dest_mine + j, CB_OUTPUT, j);
            }
            tile_regs_release();
            cb_push_back(CB_OUTPUT, partition.pages());
            cb_pop_front(CB_EXCHANGE_RECEIVE, received);
            if (!local_last) {
                cb_pop_front(CB_SUM_OF_SQUARES, 1);
            }
            cb_pop_front(CB_FINISHED, partition.pages());
            cb_pop_front(CB_SHARED_EXPERT, partition.pages());
        };
        for (uint32_t step = 0; step < steps; ++step) {
            const uint32_t finished_count = partition.count(step);
            const uint32_t finished_offset = partition.first(initial_offset, step);
            const bool offload = delegated && !(local_last && step + 1 == steps);
            const bool overlap_peer = can_overlap && step > 0;
            if (pipeline_blocks && block + 1 < row_blocks && step == 1) {
                prepare_rows();
            }
            constexpr bool project_first =
                row_blocks == 1 && max_steps == 4 && k_half_tiles == 56 && engine_columns == 11 && panel_columns == 5 &&
                get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == moe_tail_transport::kRectangular;
            // The four-step writer publishes 42 tiles before the final 14
            // for the workers that square columns 5..7.
            const bool third_quarter = project_first && share_k_end > 28 && share_k_end <= 42;
            const uint32_t panel_tiles =
                third_quarter ? 42 : (panel_columns < engine_columns ? k_half_tiles / 2 : k_half_tiles);
            // On the last step of the rectangular eight-step schedule, the
            // second panel can arrive long after the first. Keep the first
            // projection terms in tiles 0..4 and use 5..7 for the five squares.
            // Columns 5..8 pause after 14 K tiles, square at 49 and resume.
            // Columns 9..10 pause at 24 and need the whole row to square.
            constexpr bool early_panel =
                edge_finish && row_blocks == 1 && max_steps == 8 && k_half_tiles == 56 && engine_columns == 11 &&
                panel_columns == 5 &&
                get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == moe_tail_transport::kRectangular;
            // On the final two-block step the writer publishes K in runs of 28, 21 and 7.
            const bool stream49 =
                finish_workers && pipeline_blocks && row_blocks == 2 && engine_columns == 11 && k_half_tiles == 56 &&
                panel_columns == 5 &&
                get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == moe_tail_transport::kFolded &&
                block == 1 && step + 1 == steps;
            const bool partial = (stream49 && share_k_end > 28 && share_k_end <= 49) ||
                                 (early_panel && (step + 1 == steps) && share_k_end >= 31 && share_k_end <= 49);
            // First four columns square through tiles 6, 11, 16 and 21.
            // Round each up to a full seven-tile owner, matching the row writer.
            const uint32_t front = !early_panel        ? 0u
                                   : share_k_end == 6  ? 7u
                                   : share_k_end == 11 ? 14u
                                   : share_k_end == 16 ? 21u
                                   : share_k_end == 21 ? 21u
                                                       : 0u;
            const uint32_t usable = partial ? 49 : panel_tiles;
            // At four steps columns 5..7 can square from 42 tiles. Only
            // columns 8..10 still need the full input. On the final step
            // project 20 K tiles from their first panel while they wait.
            const uint32_t early_k = project_first ? 20 : (partial ? 14 : 24);
#if defined(ARCH_BLACKHOLE) && MM_THROTTLE == 0
            const bool preproject = (project_first || edge_finish) && DST_SYNC_MODE == DstSync::SyncFull &&
                                    !reduce_row && column_tiles == 5 && share_k_end - share_k_first == 5 &&
                                    share_k_end > panel_tiles && step + 1 == steps && step > 0;
            if (preproject) {
                cb_wait_front(CB_RING, panel_tiles);
                cb_reserve_back(CB_MY_SQUARES, 1);
                reconfig_data_format(CB_UP_WEIGHTS, CB_RING);
                matmul_block_init<true>(CB_RING, CB_UP_WEIGHTS, 0, 5, 1, k_half_tiles);
                tile_regs_acquire();
                matmul_block_k<true>(CB_RING, CB_UP_WEIGHTS, 0, 0, 0, false, 5, 1, k_half_tiles, early_k, 5);
                cb_wait_front(CB_RING, partial ? usable : k_half_tiles);
                DeviceZoneScopedN("TL-SQ");
                reconfig_data_format_srca(CB_RING);
                pack_reconfig_data_format(CB_MY_SQUARES);
                copy_init(CB_RING);
                for (uint32_t i = 0; i < 3; ++i) {
                    copy_tile(CB_RING, share_k_first + i, 5 + i);
                }
                MATH((SFPU_UNARY_INIT(unused)));
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, tail_squares, (3), 5, VectorMode::RC)));
                copy_tile(CB_RING, share_k_first + 3, 6);
                copy_tile(CB_RING, share_k_first + 4, 7);
                MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                    DST_SYNC_MODE, DST_ACCUM_MODE, complete_squares, 5, VectorMode::RC)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(5, CB_MY_SQUARES);
                PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
                cb_push_back(CB_MY_SQUARES, 1);
            } else
#else
            constexpr bool preproject = false;
#endif
            {
                cb_wait_front(CB_RING, front ? front : (share_k_end <= usable ? usable : k_half_tiles));
                {  // my share's squares accumulated elementwise in DEST (fp32, SFPU): sum_k z_k * z_k
                    DeviceZoneScopedN("TL-SQ");
                    cb_reserve_back(CB_MY_SQUARES, 1);
                    // From step two on, a local output_step ended the previous
                    // iteration with a full-tile BF16 copy from CB_SHARED_EXPERT.
                    // CB_RING uses that same unpack and math configuration.
                    const bool reuse_copy = grouped_output && !delegated && step >= 2;
                    if (!reuse_copy) {
                        reconfig_data_format_srca(CB_RING);
                    }
                    // The grouped path packs squares, row sums and projection
                    // partials in FP32 until output_step switches back to BF16.
                    pack_reconfig_data_format(CB_MY_SQUARES);
                    tile_regs_acquire();
                    // The first tile can be squared directly in the accumulator. Later
                    // batches reserve tile zero for the previous sum. Keep the FP32 add order.
                    for (uint32_t begin = share_k_first; begin < share_k_end;) {
                        const uint32_t offset = begin == share_k_first ? 0 : 1;
                        const uint32_t capacity = dest_tiles - offset;
                        const uint32_t count = share_k_end - begin < capacity ? share_k_end - begin : capacity;
                        if (!reuse_copy) {
                            copy_init(CB_RING);
                        }
                        for (uint32_t i = 0; i < count; ++i) {
                            copy_tile(CB_RING, begin + i, offset + i);
                        }
                        if constexpr (k_half_tiles / engine_columns == 5) {
                            if (count == 6) {
                                tail_squares_tile<6>();
                            } else {
                                tail_squares_tile<5>();
                            }
                        } else {
                            mul_binary_tile_init();
                            for (uint32_t i = offset; i < offset + count; ++i) {
                                mul_binary_tile(i, i, i);
                            }
                            add_binary_tile_init();
                            for (uint32_t i = 1; i < offset + count; ++i) {
                                add_binary_tile(0, i, 0);
                            }
                        }
                        begin += count;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (local_square && reduce_row) {
                        // The writer owns the row CB's pointers. The packer's base
                        // stays fixed, so index the same slot as the remote writers.
                        // The previous reduction retired its slot before this step.
                        const uint32_t slot = (block * steps + step) % ring_slots;
                        pack_tile<true>(0, CB_ROW_SQUARES, slot * engine_columns + reduction_column);
                    } else {
                        pack_tile(0, CB_MY_SQUARES);
                    }
                    tile_regs_release();
                    // On the direct path this token tells the writer that the
                    // pack into the row slot has completed.
                    cb_push_back(CB_MY_SQUARES, 1);
                }
            }
            // On four steps the reducer normally projects before returning the
            // row sum. In the last step, hide the first 14 K tiles behind the
            // arrivals of the second panel and the other columns' squares.
            // With edge helpers, overlap the first 24 K tiles on steps 1..7
            // with the incoming squares. Step zero still waits for weights.
#if defined(ARCH_BLACKHOLE) && MM_THROTTLE == 0
            const uint32_t prefix =
                edge_finish
                    ? (DST_SYNC_MODE == DstSync::SyncFull && reduce_row && column_tiles == 5 && step > 0 ? 24u : 0u)
                    : (project_first && DST_SYNC_MODE == DstSync::SyncFull && reduce_row && steps == 4 && step == 3 &&
                               column_tiles == 5
                           ? 14
                           : 0u);
            if (prefix) {
                reconfig_data_format(CB_UP_WEIGHTS, CB_RING);
                matmul_block_init<true>(CB_RING, CB_UP_WEIGHTS, 0, 5, 1, k_half_tiles);
                tile_regs_acquire();
                matmul_block_k<true>(CB_RING, CB_UP_WEIGHTS, 0, 0, 0, false, 5, 1, k_half_tiles, prefix, 5);
            }
#else
            constexpr uint32_t prefix = 0;
#endif
            // Only the reducer consumes the row's squares. Keep the original column
            // order and the nonzero HiFi4 terms. Its writer has popped the local squares by
            // the time it publishes CB_ROW_SQUARES, so reuse that single tile.
            auto reduce_squares = [&]() {
                DeviceZoneScopedN("TL-S");
                reconfig_data_format(CB_ONES, CB_ROW_SQUARES);
#if defined(ARCH_BLACKHOLE) && MM_THROTTLE == 0
                if constexpr (
                    panel_columns == 5 && engine_columns == 11 && k_half_tiles == 56 &&
                    (row_blocks == 1 || finish_workers)) {
                    // SrcA is exactly 1.0. Its low mantissa bits are zero, so phases
                    // 1 and 3 of the HiFi4 sum only add zeros. Run phases 0 and 2
                    // in column order. The projection reinitializes the address modes.
                    state_configure(CB_ONES, CB_ROW_SQUARES, __LINE__);
                    UNPACK((llk_unpack_AB_matmul_init(CB_ROW_SQUARES, CB_ONES, 0, 1, 1, 1)));
                    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(
                        CB_ROW_SQUARES, CB_ONES, 0, 1, 1)));
                    MATH(({
                        // The unthrottled Blackhole row MOP uses slot 5 between
                        // phases. Preserve its source and destination counter resets.
                        ckernel::addr_mod_t phase_step = {
                            .srca = {.incr = 0, .clr = 1, .cr = 1},
                            .srcb = {.incr = 0, .clr = 1, .cr = 1},
                            .dest = {.incr = 0, .clr = 0, .cr = 1},
                            .fidelity = {.incr = 2, .clr = 0},
                        };
                        phase_step.set(ckernel::ADDR_MOD_5);
                    }));
                    // Configure the reduction while peers send their partials.
                    if (!prefix) {
                        tile_regs_acquire();
                    }
                    cb_reserve_back(CB_MY_SQUARES, 1);
                    cb_wait_front(CB_ROW_SQUARES, engine_columns);
                    UNPACK(({
                        for (uint32_t i = 0; i < engine_columns; ++i) {
                            llk_unpack_AB_matmul(CB_ROW_SQUARES, CB_ONES, i, 0, 1, 1, 1);
                        }
                    }));
                    MATH((
                        llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(prefix ? 5 : 0, 1, 1, engine_columns)));
                } else
#endif
                {
                    cb_wait_front(CB_ROW_SQUARES, engine_columns);
                    cb_reserve_back(CB_MY_SQUARES, 1);
                    matmul_block_init_at<MathFidelity::HiFi4>(CB_ROW_SQUARES, CB_ONES, 0, 1, 1, 1);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < engine_columns; ++i) {
                        matmul_block_at<MathFidelity::HiFi4>(CB_ROW_SQUARES, CB_ONES, i, 0, 0, 0, 1, 1, 1);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (!grouped_output) {
                    pack_reconfig_data_format(CB_MY_SQUARES);
                }
                if constexpr (local_square) {
                    // The writer reserved this double-buffered sum slot
                    // before publishing CB_ROW_SQUARES.
                    pack_tile<true>(prefix ? 5 : 0, CB_SUM_OF_SQUARES, (block * steps + step) % 2);
                } else {
                    pack_tile(0, CB_MY_SQUARES);
                }
#if defined(ARCH_BLACKHOLE) && MM_THROTTLE == 0
                if (prefix) {
                    // Keep projection tiles 0..4 across the handoff. The row
                    // sum occupied only tile 5. Full sync waits for PACK to
                    // finish and returns the same bank without a ZEROACC.
                    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
                } else
#endif
                {
                    tile_regs_release();
                }
                cb_push_back(CB_MY_SQUARES, 1);
                cb_pop_front(CB_ROW_SQUARES, engine_columns);
            };
            if (reduce_row && (!project_first || prefix)) {
                reduce_squares();
            }
            {  // all of my half's K in DEST: my finished columns to CB_FINISHED, the partner's to CB_EXCHANGE_SEND
                DeviceZoneScopedN("TL-MM");
                reconfig_data_format(CB_UP_WEIGHTS, CB_RING);
                // Blackhole can issue the whole 1 x N projection row in one math MOP.
#ifdef ARCH_BLACKHOLE
                constexpr bool row_mop = true;
#else
                constexpr bool row_mop = false;
#endif
                matmul_block_init<row_mop>(CB_RING, CB_UP_WEIGHTS, 0, column_tiles, 1, k_half_tiles);
                cb_reserve_back(CB_FINISHED, offload ? 6 : partition.pages());
                if (!offload) {
                    cb_reserve_back(CB_EXCHANGE_SEND, exchange_tiles);
                }
                tile_regs_acquire();
                // Send a contiguous run of K tiles to the LLK. The first projection
                // still waits for each new weight range. An early first panel
                // cannot consume the second half until its ring pages arrive.
                for (uint32_t k_tile = preproject ? early_k : prefix; k_tile < k_half_tiles;) {
                    uint32_t end = k_half_tiles;
                    // Project only the published prefix before waiting for the
                    // rest of the first panel. Weight boundaries still apply.
                    if (front && k_tile < front) {
                        end = front;
                    } else if (share_k_end <= usable) {
                        if (front && k_tile == front) {
                            cb_wait_front(CB_RING, 28);
                        }
                        if (stream49 && usable == 28 && k_tile == 28) {
                            cb_wait_front(CB_RING, 49);
                            end = 49;
                        } else if (stream49 && usable == 28 && k_tile == 49) {
                            cb_wait_front(CB_RING, k_half_tiles);
                        } else if (k_tile < usable) {
                            end = usable;
                        } else if (k_tile == usable) {
                            cb_wait_front(CB_RING, k_half_tiles);
                        }
                    }
                    if (block == 0 && step == 0) {
                        if (k_tile == w_k_next) {
                            w_k_next = get_arg_val<uint32_t>(w_k_bounds_arg + w_ranges_waited++);
                            cb_wait_front(CB_UP_WEIGHTS, w_k_next * column_tiles);
                        }
                        if (end > w_k_next) {
                            end = w_k_next;
                        }
                    }
                    matmul_block_k<row_mop>(
                        CB_RING,
                        CB_UP_WEIGHTS,
                        k_tile,
                        k_tile * column_tiles,
                        0,
                        false,
                        column_tiles,
                        1,
                        k_half_tiles,
                        end - k_tile,
                        column_tiles);
                    k_tile = end;
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (!grouped_output) {
                    pack_reconfig_data_format(CB_FINISHED);
                }
                // Keep a fixed six-page slot for either delegated projection.
                if (offload) {
                    for (uint32_t j = 0; j < column_tiles; ++j) {
                        pack_tile<true>(j, CB_FINISHED, j);
                    }
                } else if constexpr (
                    pipeline_blocks && finish_workers && engine_columns == 11 && k_half_tiles == 56 &&
                    get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) ==
                        moe_tail_transport::kFolded) {
                    // K3.1 splits each five-tile projection into two contiguous
                    // ranges. Pack the partner's range first. Both are complete
                    // before releasing DEST and publishing either buffer.
                    const uint32_t peer_first = finished_offset == 0 ? finished_count : 0;
                    const uint32_t peer_count = column_tiles - finished_count;
                    pack_tile<true>(peer_first, CB_EXCHANGE_SEND, 0);
                    pack_tile<true>(peer_first + 1, CB_EXCHANGE_SEND, 1);
                    if (peer_count == 3) {
                        pack_tile<true>(peer_first + 2, CB_EXCHANGE_SEND, 2);
                    }
                    pack_tile<true>(finished_offset, CB_FINISHED, 0);
                    pack_tile<true>(finished_offset + 1, CB_FINISHED, 1);
                    if (finished_count == 3) {
                        pack_tile<true>(finished_offset + 2, CB_FINISHED, 2);
                    }
                } else {
                    for (uint32_t j = 0; j < finished_count; ++j) {
                        pack_tile<true>(finished_offset + j, CB_FINISHED, j);
                    }
                    for (uint32_t column_tile = 0, exchange_tile = 0; column_tile < column_tiles; ++column_tile) {
                        if (column_tile < finished_offset || column_tile >= finished_offset + finished_count) {
                            pack_tile<true>(column_tile, CB_EXCHANGE_SEND, exchange_tile++);
                        }
                    }
                }
#ifdef ARCH_BLACKHOLE
                if (overlap_peer) {
                    // The previous output overwrites every tile it consumes.
                    // Clearing here would race the unpack into tiles 5..7.
                    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
                } else
#endif
                {
                    tile_regs_release();
                }
                cb_push_back(CB_FINISHED, offload ? 6 : partition.pages());
                if (!offload) {
                    cb_push_back(CB_EXCHANGE_SEND, exchange_tiles);
                }
                cb_pop_front(CB_RING, k_half_tiles);
            }
            if (reduce_row && project_first && !prefix) {
                reduce_squares();
            }
            if (!delegated && step > 0) {
                output_step(step - 1, overlap_peer);  // (step - 1's)
            }
        }
        if ((!delegated || local_last) && steps) {
            output_step(steps - 1, false);
        }
    }
}
