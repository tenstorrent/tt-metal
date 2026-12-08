// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm: row_mean_block under the reader's stream (Plan.input_push_tiles, Refinement 9), as block
// operations of the op's own (Refinement 10: the op carries what it needs, the shared kernel library is the
// campaign base's).
//
// Helper gap. compute_kernel_lib::reduce offers four input policies for a resident block that is not popped:
// WaitUpfrontNoPop waits for the WHOLE block before its first tile, NoWaitNoPop never waits. Neither can run a
// row reduce while the reader is still filling the block: that needs "indexed access, nothing popped, each tile
// waited for when it is reached" (cumulative wait_front(index + 1)). A wait cannot be put around the helper
// either -- it has to sit between two tiles of one DEST accumulation. What would close the gap: a fifth
// ReduceInputPolicy in reduce_helpers_compute (REDUCE_ROW, no cross-call Accumulate) that replaces the upfront
// wait by that per-tile wait. Until the library has it, the two reduces the op streams live here:
//
//   streamed_row_mean        FPU sum (16-bit input): compute_kernel_lib::reduce_mean<REDUCE_ROW, ...,
//                            WaitUpfrontNoPop, INPUT_AND_OUTPUT, Fast, AccumulateViaAdd> with the wait moved.
//   streamed_row_sum_exact   SFPU sum (float32 input): compute_kernel_lib::reduce<SUM, REDUCE_ROW, ...,
//                            WaitUpfrontNoPop, INPUT_AND_OUTPUT, Accurate> with the wait moved.
//
// Both issue the helper's operations in the helper's order (inits, reconfigs, DEST window, pack) -- the only
// difference to the WaitUpfrontNoPop call is where the input wait sits, so the results are bit-identical to it
// and the non-streamed build of the kernel keeps calling the library helper. No kernel_lib or LLK symbol is
// redefined; the masked fold of the last width tile is the one direct LLK sequence (as in the helper: the bcast
// shorthands overwrite DEST, the accumulating variant is the LLK with acc_to_dest).
//
// CB contract (both): `input` holds the block row-major with `row_pitch` tiles per tile-row and is left
// resident (no pop); the producer may still be pushing it. `output` gets one tile per tile-row.

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

namespace gen_layer_norm {

// mean = sum over the first `width_tiles` tiles of every tile-row / n_reduced -> one tile per tile-row.
// has_partial: the last width tile is folded in through the 0/1 row mask at mask[0] (padding columns add 0).
template <
    uint32_t cb_input,
    uint32_t cb_mask,
    uint32_t cb_output,
    typename InputBuffer,
    typename MaskBuffer,
    typename OutputBuffer>
ALWI void streamed_row_mean(
    InputBuffer& input,
    MaskBuffer& mask,
    OutputBuffer& output,
    uint32_t tile_rows,
    uint32_t width_tiles,
    uint32_t row_pitch,
    uint32_t n_reduced,
    bool has_partial) {
    constexpr DataFormat dst_fmt = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
    constexpr uint32_t mask_idx = 0;
    const uint32_t full_cnt = has_partial ? (width_tiles - 1u) : width_tiles;  // tiles summed by pure add_tiles
    float inv_f = 1.0f / static_cast<float>(n_reduced);
    uint32_t inv_bits = 0;
    __builtin_memcpy(&inv_bits, &inv_f, sizeof(inv_bits));

    ASSERT(cb_input != cb_output && tile_rows > 0 && width_tiles > 0 && row_pitch >= width_tiles && n_reduced > 0);
    reconfig_data_format(cb_input, cb_input);  // both add operands = the input CB
    pack_reconfig_data_format(cb_output);
    sfpu_reduce_init<PoolType::SUM, dst_fmt>();  // persists across the adds
    if (has_partial) {
        ASSERT(cb_input != cb_mask && cb_output != cb_mask);
        mask.wait_front(mask_idx + 1);
    }
    output.reserve_back(tile_rows);  // nothing is popped: every output page upfront, row o -> page o

    for (uint32_t o = 0; o < tile_rows; ++o) {
        tile_regs_acquire();
        const uint32_t start = o * row_pitch;
        // acc_to_dest throughout: a freshly acquired DEST reads 0 on its first write, so the first add is the
        // plain sum. Odd count: seed DEST with a unary copy.
        uint32_t k = 0;
        if (full_cnt & 1u) {
            input.wait_front(start + 1);
            copy_init(cb_input);
            copy_tile(cb_input, start, 0);
            k = 1;
        }
        add_init(cb_input, cb_input, true);
        for (; k < full_cnt; k += 2) {
            input.wait_front(start + k + 2);  // both tiles of the pair
            add_tiles(cb_input, cb_input, start + k, start + k + 1, 0);
        }
        if (has_partial) {
            // The last width tile, masked, ACCUMULATING into DEST.
            input.wait_front(start + full_cnt + 1);
            MATH((llk_math_eltwise_binary_init<
                  ckernel::EltwiseBinaryType::ELWMUL,
                  ckernel::BroadcastType::ROW,
                  MATH_FIDELITY>(cb_input, cb_mask, 1)));
            UNPACK((llk_unpack_AB_init<ckernel::BroadcastType::ROW>(cb_input, cb_mask)));
            UNPACK((llk_unpack_AB<ckernel::BroadcastType::ROW>(cb_input, cb_mask, start + full_cnt, mask_idx)));
            MATH((llk_math_eltwise_binary<
                  ckernel::EltwiseBinaryType::ELWMUL,
                  ckernel::BroadcastType::ROW,
                  DST_ACCUM_MODE,
                  MATH_FIDELITY>(0, false)));
        }
        sfpu_reduce<PoolType::SUM, dst_fmt, ReduceDim::REDUCE_ROW>(0, 1, 1);
        mul_unary_tile(0, inv_bits);  // armed by the sfpu_reduce init

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_output, o);
        tile_regs_release();
    }
    output.push_back(tile_rows);
}

// DEST[acc] = (((DEST[acc] + DEST[first]) + DEST[first + 1]) + ...) over COUNT operand tiles, one SFPU pass.
// The same SFPU adds on the same operands in the same order as COUNT add_binary_tile(acc, operand, acc) calls
// (fp32 DEST: a value stored to DEST and loaded back is the value), so the result is theirs bit for bit -- but
// the running sum stays in a register across the COUNT adds instead of being stored and loaded again, and the
// row loop is paid once. Helper gap: add_binary_tile takes one operand per pass; no kernel_lib or LLK operation
// accumulates several DEST tiles in one pass. What would close it: an n-ary SFPU add in eltwise_binary_sfpu.
// (SFPU code exists on the math thread only; MATH(()) drops the call on the other two.)
#ifdef TRISC_MATH
template <int ITERATIONS, uint32_t COUNT>
inline void accumulate_dest_tiles(const uint32_t acc, const uint32_t first, const uint32_t /*out: acc*/) {
    static_assert(COUNT >= 1 && COUNT <= 3);
    for (int d = 0; d < ITERATIONS; d++) {
        constexpr uint32_t dst_tile_size_sfpi = 32;  // rows of a DEST tile as sfpi addresses it
        sfpi::vFloat sum = sfpi::dst_reg[acc * dst_tile_size_sfpi];
        sfpi::vFloat operand = sfpi::dst_reg[first * dst_tile_size_sfpi];
        sum = sum + operand;
        if constexpr (COUNT > 1) {
            operand = sfpi::dst_reg[(first + 1) * dst_tile_size_sfpi];
            sum = sum + operand;
        }
        if constexpr (COUNT > 2) {
            operand = sfpi::dst_reg[(first + 2) * dst_tile_size_sfpi];
            sum = sum + operand;
        }
        sfpi::dst_reg[acc * dst_tile_size_sfpi] = sum;
        sfpi::dst_reg++;
    }
}

// DEST[acc] = DEST[acc] + DEST[operand] * scale, one SFPU pass: mul_unary_tile(operand, scale) and
// add_binary_tile(acc, operand, acc) with the row loop paid once (DEST[operand] is left as it was).
template <int ITERATIONS>
inline void add_scaled_dest_tile(
    const uint32_t acc, const uint32_t operand, const uint32_t /*out: acc*/, const uint32_t scale_bits) {
    const sfpi::vFloat scale = ckernel::sfpu::Converter::as_float(scale_bits);
    for (int d = 0; d < ITERATIONS; d++) {
        constexpr uint32_t dst_tile_size_sfpi = 32;
        sfpi::vFloat sum = sfpi::dst_reg[acc * dst_tile_size_sfpi];
        sfpi::vFloat value = sfpi::dst_reg[operand * dst_tile_size_sfpi];
        sfpi::dst_reg[acc * dst_tile_size_sfpi] = sum + value * scale;
        sfpi::dst_reg++;
    }
}

// DEST[first + j] = DEST[first + j] - DEST[operand] for j < COUNT, one SFPU pass: COUNT sub_binary_tile(first + j,
// operand, first + j) calls with the subtrahend loaded once per row and the row loop paid once. Same SFPU
// subtract on the same operands: bit-identical. Helper gap as above (one operand pair per pass).
template <int ITERATIONS, uint32_t COUNT>
inline void subtract_dest_tile(const uint32_t first, const uint32_t operand, const uint32_t /*out: first*/) {
    static_assert(COUNT >= 1 && COUNT <= 3);
    for (int d = 0; d < ITERATIONS; d++) {
        constexpr uint32_t dst_tile_size_sfpi = 32;
        sfpi::vFloat subtrahend = sfpi::dst_reg[operand * dst_tile_size_sfpi];
        sfpi::vFloat value = sfpi::dst_reg[first * dst_tile_size_sfpi];
        sfpi::dst_reg[first * dst_tile_size_sfpi] = value - subtrahend;
        if constexpr (COUNT > 1) {
            value = sfpi::dst_reg[(first + 1) * dst_tile_size_sfpi];
            sfpi::dst_reg[(first + 1) * dst_tile_size_sfpi] = value - subtrahend;
        }
        if constexpr (COUNT > 2) {
            value = sfpi::dst_reg[(first + 2) * dst_tile_size_sfpi];
            sfpi::dst_reg[(first + 2) * dst_tile_size_sfpi] = value - subtrahend;
        }
        sfpi::dst_reg++;
    }
}
#endif

// The two SFPU passes above and the block unpack below take at most this many operand tiles.
constexpr uint32_t max_sfpu_window_tiles = 3;

// `tiles` (1 .. max_sfpu_window_tiles) contiguous float32 tiles -> DEST from slot `dst_index` on.
template <uint32_t COUNT>
ALWI void copy_tiles_to_dest(uint32_t cb, uint32_t first_tile, uint32_t dst_index);
ALWI void copy_window_to_dest(uint32_t cb, uint32_t first_tile, uint32_t dst_index, uint32_t tiles) {
    if (tiles == 3) {
        copy_tiles_to_dest<3>(cb, first_tile, dst_index);
    } else if (tiles == 2) {
        copy_tiles_to_dest<2>(cb, first_tile, dst_index);
    } else {
        copy_tile(cb, first_tile, dst_index);
    }
}

// COUNT contiguous float32 tiles of `cb` from tile `first_tile` -> DEST slots [dst_index, dst_index + COUNT), with
// ONE unpack-to-DEST hand-over between the unpack and the math thread instead of one per tile (copy_tile: per
// tile four config-register round trips, a mailbox and two semaphores). The unpacker's face counters run on
// from tile to tile, on the source (the tiles are contiguous in L1: a float32 page is exactly its four faces)
// and in DEST, so every tile lands as copy_tile lands it: the values are bit-identical.
// Helper gap: copy_tile / the block datacopy LLKs hand over per tile. What would close it: a block form of
// llk_unpack_A + llk_math_eltwise_unary_datacopy for unpack-to-DEST operands. Needs copy_init(cb) (the per-tile
// MOP is the one that runs COUNT times). The tiles must be one linear run in the CB.
template <uint32_t COUNT>
ALWI void copy_tiles_to_dest(
    [[maybe_unused]] const uint32_t cb,
    [[maybe_unused]] const uint32_t first_tile,
    [[maybe_unused]] const uint32_t dst_index) {
    static_assert(COUNT >= 1 && COUNT <= compute_kernel_lib::DEST_AUTO_LIMIT);
#ifdef TRISC_UNPACK
    {
        using namespace ckernel;
        using namespace ckernel::unpacker;
        const uint32_t operand_id = get_operand_id(cb);
        const auto& cb_interface = get_local_cb_interface(operand_id);
        const uint32_t address = cb_interface.fifo_rd_ptr - 1 + cb_interface.fifo_page_size * first_tile;
        const uint32_t dst_format = unpack_dst_format[operand_id];
        TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
        volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
        wait_for_next_context(2);
        cfg[unp_cfg_context == 0 ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32] =
            address;
        semaphore_post(semaphore::UNPACK_SYNC);
        set_dst_write_addr(unp_cfg_context, dst_format);
        wait_for_dest_available();
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        for (uint32_t tile = 0; tile < COUNT; ++tile) {
            ckernel::ckernel_template::run();
        }
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        unpack_to_dest_tile_done(unp_cfg_context, dst_format);
        switch_config_context(unp_cfg_context);
    }
#endif
#ifdef TRISC_MATH
    {
        using namespace ckernel;
        using namespace ckernel::math;
        math_unpack_to_dest_math_ready();
        set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
        math_unpack_to_dest_tile_ready();
        // Zero flags of every face unpacked (as the per-tile datacopy re-clears them; fp32 DEST).
        for (uint32_t tile = 0; tile < COUNT; ++tile) {
            for (uint32_t face = 0; face < 4; ++face) {
                TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, get_dest_index_in_faces((dst_index + tile) & 3, face));
            }
        }
    }
#endif
}

// sum over the first `width_tiles` tiles of every tile-row at full fp32 (SFPU; the input never enters
// srcA / srcB), then post_reduce_op(dst) -> one tile per tile-row. Tile-aligned width only (the SFPU reduce
// applies no mask); `mask` is waited for and its format programmed as the helper does with its scaler.
// accumulate_tiles: operand tiles added per SFPU pass (accumulate_dest_tiles; they sit in DEST beside the sum,
// so at most DEST capacity - 1). 1 = one add_binary_tile per tile, the library reduce's own sequence.
// block_unpack: the operand tiles of a pass reach DEST in one hand-over (copy_tiles_to_dest).
template <
    uint32_t cb_input,
    uint32_t cb_mask,
    uint32_t cb_output,
    uint32_t accumulate_tiles,
    bool block_unpack,
    typename InputBuffer,
    typename MaskBuffer,
    typename OutputBuffer,
    typename PostReduceOp>
ALWI void streamed_row_sum_exact(
    InputBuffer& input,
    MaskBuffer& mask,
    OutputBuffer& output,
    uint32_t tile_rows,
    uint32_t width_tiles,
    uint32_t row_pitch,
    PostReduceOp post_reduce_op) {
    constexpr DataFormat reduce_format = static_cast<DataFormat>(unpack_src_format[cb_input]);
    static_assert(reduce_format == DataFormat::Float32, "streamed_row_sum_exact: float32 input (SFPU add)");
    constexpr uint32_t dst_idx = 0;
    constexpr uint32_t work_dst = 1;

    ASSERT(cb_input != cb_output && cb_input != cb_mask && cb_output != cb_mask);
    ASSERT(tile_rows > 0 && width_tiles > 0 && row_pitch >= width_tiles);
    reconfig_data_format(cb_input, cb_mask);
    pack_reconfig_data_format(cb_output);
    copy_init(cb_input);
    mask.wait_front(1);
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_ROW, PackMode::Default>(cb_output)));

    uint32_t index_offset = 0;
    for (uint32_t ht = 0; ht < tile_rows; ++ht) {
        tile_regs_acquire();
        if (width_tiles > 1) {
            add_binary_tile_init();
        }
        if constexpr (accumulate_tiles == 1) {
            for (uint32_t wt = 0; wt < width_tiles; ++wt) {
                input.wait_front(wt + index_offset + 1);
                if (wt == 0) {
                    copy_tile(cb_input, wt + index_offset, dst_idx);
                } else {
                    copy_tile(cb_input, wt + index_offset, work_dst);
                    add_binary_tile(dst_idx, work_dst, dst_idx);
                }
            }
        } else {
            static_assert(accumulate_tiles <= 3 && work_dst + accumulate_tiles <= compute_kernel_lib::DEST_AUTO_LIMIT);
            input.wait_front(index_offset + 1);
            copy_tile(cb_input, index_offset, dst_idx);
            for (uint32_t wt = 1; wt < width_tiles;) {
                const uint32_t tiles_left = width_tiles - wt;
                const uint32_t tiles = tiles_left < accumulate_tiles ? tiles_left : accumulate_tiles;
                input.wait_front(wt + tiles + index_offset);
                if constexpr (block_unpack) {
                    copy_window_to_dest(cb_input, wt + index_offset, work_dst, tiles);
                } else {
                    for (uint32_t j = 0; j < tiles; ++j) {
                        copy_tile(cb_input, wt + j + index_offset, work_dst + j);
                    }
                }
                // (the short last group of a row takes the pass of its own size)
                if (tiles == 3) {
                    MATH((_llk_math_eltwise_binary_sfpu_params_(
                        accumulate_dest_tiles<8, 3>, dst_idx, work_dst, dst_idx, VectorMode::RC)));
                } else if (tiles == 2) {
                    MATH((_llk_math_eltwise_binary_sfpu_params_(
                        accumulate_dest_tiles<8, 2>, dst_idx, work_dst, dst_idx, VectorMode::RC)));
                } else {
                    MATH((_llk_math_eltwise_binary_sfpu_params_(
                        accumulate_dest_tiles<8, 1>, dst_idx, work_dst, dst_idx, VectorMode::RC)));
                }
                wt += tiles;
            }
        }
        sfpu_reduce_init<PoolType::SUM, reduce_format>();
        sfpu_reduce<PoolType::SUM, reduce_format, ReduceDim::REDUCE_ROW>(dst_idx, /*ct_dim=*/1, /*rt_dim=*/1);
        post_reduce_op(dst_idx);

        output.reserve_back(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst_idx, cb_output);
        tile_regs_release();
        output.push_back(1);
        index_offset += row_pitch;
    }
    PACK((llk_pack_reduce_mask_clear()));
}

}  // namespace gen_layer_norm
