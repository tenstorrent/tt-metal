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
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/matmul_fidelity.hpp"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/output_math.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

constexpr uint32_t k_half_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kKHalfTiles);
constexpr uint32_t panel_columns = get_named_compile_time_arg_val(moe_tail_named_args::kPanelColumns);
constexpr uint32_t exchange_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kExchangeTiles);
constexpr uint32_t ring_slots = get_named_compile_time_arg_val(moe_tail_named_args::kRingSlots);
constexpr uint32_t reduction_column = get_named_compile_time_arg_val(moe_tail_named_args::kReductionColumn);
// Each FP32 half has four slots. PACK can finish one half as MATH fills the other.
static_assert(DST_SYNC_MODE == DstSync::SyncHalf);
constexpr uint32_t dest_tiles = 4;

// A BF16 square fits exactly in FP32. Accumulate in the original K order,
// keeping one vector in registers instead of writing each intermediate to DEST.
// Each tile has 32 SFPU rows, eight per face.
#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu {
inline void tail_squares(uint32_t count, bool first) {
#pragma GCC unroll 8
    for (int row = 0; row < 8; ++row) {
        const sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat sum = first ? a * a : a;
#pragma GCC unroll 3
        for (uint32_t i = 1; i < dest_tiles; ++i) {
            if (i < count) {
                const sfpi::vFloat x = sfpi::dst_reg[32 * i];
                sum = sum + x * x;
            }
        }
        sfpi::dst_reg[0] = sum;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

// Each row sum is replicated across the 32 columns. Place one copy of
// each half in the two columns of faces of the same FP32 DEST tile.
ALWI void copy_sums() {
    // Use COL to select faces 0 and 2. Only the unpack MOP uses this mode.
    // The plain copy handshake skips broadcast expansion through SrcB.
    UNPACK((
        llk_unpack_A_init<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, true>(0, 0, CB_SUM_OF_SQUARES)));
    copy_tile(CB_SUM_OF_SQUARES, 0, 0);
    UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>(
        CB_EXCHANGE_RECEIVE, exchange_tiles - 1, 0)));
#ifdef TRISC_MATH
    math_unpack_to_dest_math_ready();
    math::set_dst_write_addr<DstTileShape::Tile16x16, UnpackDestination::DestReg>(1);
    math::math_unpack_to_dest_tile_ready();
#ifdef ARCH_BLACKHOLE
    // Match the FP32 unpack-to-DEST zero flag workaround in the datacopy LLK.
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, get_dest_index_in_faces(0, 1));
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, get_dest_index_in_faces(0, 3));
#endif
#endif
}

void kernel_main() {
    // args: my column's tiles, my finished columns' offset in them and count, squares K range, steps, own steps,
    // local tilize width, engine column, then the W' K range bounds after the first (the writer pushes W' range by
    // range)
    const uint32_t column_tiles = get_arg_val<uint32_t>(0), finished_offset = get_arg_val<uint32_t>(1);
    const uint32_t finished_count = get_arg_val<uint32_t>(2);
    const uint32_t share_k_first = get_arg_val<uint32_t>(3), share_k_end = get_arg_val<uint32_t>(4);
    const uint32_t steps = get_arg_val<uint32_t>(5), own_steps = get_arg_val<uint32_t>(6);
    const uint32_t column = get_arg_val<uint32_t>(8);
    const bool reduce_row = column == reduction_column;
    const bool delegated = delegates_output(column, reduction_column);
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
        constexpr bool short_projection =
            moe_tail_transport::is_short_projection(transport_mask, row_blocks, max_steps);
        if (block == 0 && reduce_row) {
            cb_wait_front(CB_ONES, 1);  // (once a call: never popped)
        }
        // Finish the previous step between this step's two projection groups.
        // The final tile on PACK overlaps the second matmul on MATH.
        auto output_step = [&]() {
            DeviceZoneScopedN("TL-OUT");
            cb_wait_front(CB_EXCHANGE_RECEIVE, exchange_tiles);
            cb_wait_front(CB_SUM_OF_SQUARES, 1);
            cb_wait_front(CB_FINISHED, finished_count);
            cb_wait_front(CB_SHARED_EXPERT, finished_count);
            cb_reserve_back(CB_OUTPUT, finished_count);
            pack_reconfig_data_format(CB_OUTPUT);
            for (uint32_t j = 0; j < finished_count; ++j) {
                tile_regs_acquire();
                reconfig_data_format_srca(CB_EXCHANGE_RECEIVE);
                copy_init(CB_EXCHANGE_RECEIVE);
                copy_tile(CB_EXCHANGE_RECEIVE, j, 2);
                copy_tile(CB_FINISHED, j, 1);
                copy_sums();
                reconfig_data_format_srca(CB_SHARED_EXPERT);
                copy_init(CB_SHARED_EXPERT);
                copy_tile(CB_SHARED_EXPERT, j, 3);
                tile_regs_commit();
                tile_regs_wait();
                finish_output_tile(j == 0);
                pack_tile(1, CB_OUTPUT);
                tile_regs_release();
            }
            cb_push_back(CB_OUTPUT, finished_count);
            cb_pop_front(CB_EXCHANGE_RECEIVE, exchange_tiles);
            cb_pop_front(CB_SUM_OF_SQUARES, 1);
            cb_pop_front(CB_FINISHED, finished_count);
            cb_pop_front(CB_SHARED_EXPERT, finished_count);
        };
        for (uint32_t step = 0; step < steps; ++step) {
            if (pipeline_blocks && block + 1 < row_blocks && step == 1) {
                prepare_rows();
            }
            // The four-step writer publishes 42 tiles before the final 14
            // for the workers that square columns 5..7.
            const bool third_quarter = short_projection && share_k_end > 28 && share_k_end <= 42;
            const uint32_t panel_tiles =
                third_quarter ? 42 : (panel_columns < engine_columns ? k_half_tiles / 2 : k_half_tiles);
            cb_wait_front(CB_RING, share_k_end <= panel_tiles ? panel_tiles : k_half_tiles);
            {  // my share's squares accumulated elementwise in DEST (fp32, SFPU): sum_k z_k * z_k
                DeviceZoneScopedN("TL-SQ");
                cb_reserve_back(CB_MY_SQUARES, 1);
                reconfig_data_format_srca(CB_RING);
                pack_reconfig_data_format(CB_MY_SQUARES);
                tile_regs_acquire();
                // After the first batch, slot 0 carries the sum and each
                // batch adds three tiles. Leave the last batch to PACK.
                constexpr uint32_t batch = dest_tiles - 1;
                uint32_t count = 1 + (share_k_end - share_k_first - 1) % batch;
                uint32_t offset = 0;
                for (uint32_t begin = share_k_first; begin < share_k_end;) {
                    copy_init(CB_RING);
                    for (uint32_t i = 0; i < count; ++i) {
                        copy_tile(CB_RING, begin + i, offset + i);
                    }
                    begin += count;
                    if (begin == share_k_end) {
                        break;
                    }
                    MATH((SFPU_UNARY_INIT(unused)));
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, tail_squares, 0, VectorMode::RC, count + offset, offset == 0)));
                    count = batch;
                    offset = 1;
                }
                tile_regs_commit();
                tile_regs_wait();
                PACK((SFPU_UNARY_INIT(unused)));
                PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                    DST_SYNC_MODE, DST_ACCUM_MODE, tail_squares, 0, VectorMode::RC, count + offset, offset == 0)));
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                if (reduce_row) {
                    // The writer owns the row CB's pointers. The packer's base
                    // stays fixed, so index the same slot as the remote writers.
                    // The previous reduction retired its slot before this step.
                    const uint32_t slot = (block * steps + step) % ring_slots;
                    pack_tile<true>(0, CB_ROW_SQUARES, slot * engine_columns + reduction_column);
                } else {
                    pack_tile(0, CB_MY_SQUARES);
                }
                tile_regs_release();
                // On the reducer the token signals that the local row slot is ready.
                cb_push_back(CB_MY_SQUARES, 1);
            }
            // Preserve the FP32 row sum order across columns.
            if (reduce_row) {
                DeviceZoneScopedN("TL-S");
                reconfig_data_format(CB_ONES, CB_ROW_SQUARES);
                cb_wait_front(CB_ROW_SQUARES, engine_columns);
                cb_reserve_back(CB_MY_SQUARES, 1);
                matmul_block_init_at<MathFidelity::HiFi4>(CB_ROW_SQUARES, CB_ONES, 0, 1, 1, 1);
                tile_regs_acquire();
                for (uint32_t i = 0; i < engine_columns; ++i) {
                    matmul_block_at<MathFidelity::HiFi4>(CB_ROW_SQUARES, CB_ONES, i, 0, 0, 0, 1, 1, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                // The writer reserved this sum slot before publishing the row.
                pack_tile<true>(0, CB_SUM_OF_SQUARES, (block * steps + step) % 2);
                tile_regs_release();
                cb_push_back(CB_MY_SQUARES, 1);
                cb_pop_front(CB_ROW_SQUARES, engine_columns);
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
                cb_reserve_back(CB_FINISHED, delegated ? moe_tail_finish::partials : finished_count);
                if (!delegated) {
                    cb_reserve_back(CB_EXCHANGE_SEND, exchange_tiles);
                }
                // Split at the existing exchange boundary. Both groups retain
                // the full row stride in W and publish their CBs together.
                const uint32_t first_width = (column_tiles + 1) / 2;
                for (uint32_t start = 0; start < column_tiles; start += first_width) {
                    if (start && !delegated && step > 0) {
                        output_step();
                        reconfig_data_format(CB_UP_WEIGHTS, CB_RING);
                        pack_reconfig_data_format(CB_FINISHED);
                    }
                    const uint32_t width = start == 0 ? first_width : column_tiles - start;
                    matmul_block_init<row_mop>(CB_RING, CB_UP_WEIGHTS, 0, width, 1, k_half_tiles);
                    tile_regs_acquire();
                    // Send a contiguous run of K tiles to the LLK. The first projection
                    // still waits for each new weight range. An early first panel
                    // cannot consume the second half until its ring pages arrive.
                    for (uint32_t k_tile = 0; k_tile < k_half_tiles;) {
                        uint32_t end = k_half_tiles;
                        if (start == 0 && share_k_end <= panel_tiles && panel_tiles < k_half_tiles) {
                            if (k_tile < panel_tiles) {
                                end = panel_tiles;
                            } else if (k_tile == panel_tiles) {
                                cb_wait_front(CB_RING, k_half_tiles);
                            }
                        }
                        if (start == 0 && block == 0 && step == 0) {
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
                            k_tile * column_tiles + start,
                            0,
                            false,
                            width,
                            1,
                            k_half_tiles,
                            end - k_tile,
                            column_tiles);
                        k_tile = end;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    const uint32_t target = delegated || start == finished_offset ? CB_FINISHED : CB_EXCHANGE_SEND;
                    const uint32_t offset = delegated ? start : 0;
                    for (uint32_t j = 0; j < width; ++j) {
                        pack_tile<true>(j, target, offset + j);
                    }
                    tile_regs_release();
                }
                cb_push_back(CB_FINISHED, delegated ? moe_tail_finish::partials : finished_count);
                if (!delegated) {
                    cb_push_back(CB_EXCHANGE_SEND, exchange_tiles);
                }
                cb_pop_front(CB_RING, k_half_tiles);
            }
        }
        if (!delegated && steps) {
            output_step();
            if (block + 1 < row_blocks) {
                // Drain the final PACK SFPU call before MATH reuses its vector
                // registers for the next block. Mid-block the second MM does this.
                tile_regs_acquire();
                tile_regs_commit();
                tile_regs_wait();
                tile_regs_release();
            }
        }
    }
}
