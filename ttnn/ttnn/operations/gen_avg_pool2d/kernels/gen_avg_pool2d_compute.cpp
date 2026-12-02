// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_avg_pool2d compute.
//
// R1_window, per needed input row h of a run (op_design "Block schedule"):
//   [TILE in] untilize the new tile-rows      untilize<C_t>              cb_in_tiles -> cb_in_sticks
//   wsum_row   Y(h) = sum_kw slab_kw          reduce ROW, AccumulateViaAdd + Skip (position-wise adds)
//   hfold_row  fold Y(h) into every open output's accumulator (rotating FIFO cb_h_acc, ascending ho):
//              open / rotate / finalize (x [1/Dw] x hs(ho) -> cb_out_sticks)   eltwise_chain
// R2_global, per unit (n, c_blk):
//   sum_chunk     reduce COL AccumulateViaAdd, Accumulate across chunks into cb_gacc
//   collapse_unit [RM: tilize] -> reduce COL Collapse + MulUnary(1/D) -> untilize -> cb_out_sticks (stick 0)
//   R2_split: each part finalizes a collapsed, scaled partial; contributors copy it to cb_psend (writer unicasts it),
//             the combiner folds the cb_partials arrivals into its own partial, then emits as above
// TILE output (op_design "Dataflow Strategy" TILE-output row): finalized rows are packed DEST width into
// cb_z; tilize<C_t> packs the output dtype once into cb_out_tiles:
//   direct (Wo % 32 == 0): each row segment is whole tile-rows -> tilize straight from cb_z
//   stream (Wo % 32 != 0): the writer repacks cb_z rows into 32-stick groups (cb_tile_stream) -> tilize
//   R2: the collapsed row is already tile row 0 of an output tile-row -> copy cb_gacc -> cb_out_tiles; a flat
//       N > 1 output untilizes it into cb_z as one stick and joins the stream repack (32 images per tile-row)

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "gen_avg_pool2d_common.hpp"

using namespace gap;
namespace ckl = compute_kernel_lib;

namespace {

constexpr auto Y_IN = ckl::input(cb_y_rows, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Block);
constexpr auto WS_IN = ckl::input(cb_wscale, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Block);
constexpr auto ACC_IN = ckl::input(cb_h_acc);  // streamed: wait/pop the FIFO front per tile
constexpr auto ACC_OUT = ckl::output(cb_h_acc);
constexpr uint32_t cb_fin = out_tile ? cb_z : cb_out_sticks;  // finalize target
constexpr auto OUT_STICKS = ckl::output(cb_fin);

struct R1Buffers {
    DataflowBuffer& y;
    DataflowBuffer& acc;
    DataflowBuffer& ws;
    DataflowBuffer& out;
};

// open: first row of a multi-row window -> append a new accumulator
FORCE_INLINE void hfold_open(R1Buffers& b) {
    ckl::eltwise_chain(ckl::IterationShape::tiles(R), ckl::CopyTile<Y_IN>{b.y}, ckl::PackTile<ACC_OUT>{b.acc});
}

// rotate: acc(front) + Y -> acc(back)
FORCE_INLINE void hfold_rotate(R1Buffers& b) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(R),
        ckl::BinaryFpu<ckl::BinaryFpuOp::Add, ACC_IN, Y_IN>{b.acc, b.y},
        ckl::PackTile<ACC_OUT>{b.acc});
}

// finalize from Y alone (window has one real row): Y [x wscale] x hs -> out
FORCE_INLINE void hfold_finalize_single(R1Buffers& b, uint32_t hs_bits) {
    if constexpr (scale_mode == SCALE_SEPARABLE) {
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(R),
            ckl::CopyTile<Y_IN>{b.y},
            ckl::DestReuseBinary<ckl::BinaryFpuOp::Mul, WS_IN, ckl::DestReuseType::DEST_TO_SRCA>{b.ws},
            ckl::MulUnary<>{hs_bits},
            ckl::PackTile<OUT_STICKS>{b.out});
    } else {
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(R),
            ckl::CopyTile<Y_IN>{b.y},
            ckl::MulUnary<>{hs_bits},
            ckl::PackTile<OUT_STICKS>{b.out});
    }
}

// finalize: acc(front) + Y [x wscale] x hs -> out
FORCE_INLINE void hfold_finalize(R1Buffers& b, uint32_t hs_bits) {
    if constexpr (scale_mode == SCALE_SEPARABLE) {
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(R),
            ckl::BinaryFpu<ckl::BinaryFpuOp::Add, ACC_IN, Y_IN>{b.acc, b.y},
            ckl::DestReuseBinary<ckl::BinaryFpuOp::Mul, WS_IN, ckl::DestReuseType::DEST_TO_SRCA>{b.ws},
            ckl::MulUnary<>{hs_bits},
            ckl::PackTile<OUT_STICKS>{b.out});
    } else {
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(R),
            ckl::BinaryFpu<ckl::BinaryFpuOp::Add, ACC_IN, Y_IN>{b.acc, b.y},
            ckl::MulUnary<>{hs_bits},
            ckl::PackTile<OUT_STICKS>{b.out});
    }
}

}  // namespace

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    const uint32_t unit_end = unit_start + unit_count;
    [[maybe_unused]] const uint32_t r2_part = get_arg_val<uint32_t>(2);  // R2_split: this core's part of the image

    if constexpr (regime == 0) {
        // ======================= R1_window =======================
        compute_kernel_hw_startup(cb_wslabs, cb_wslabs, cb_y_rows);
        if (unit_count == 0) {
            return;
        }
        DataflowBuffer wslabs(cb_wslabs), y(cb_y_rows), acc(cb_h_acc), ws(cb_wscale), out(cb_fin);
        DataflowBuffer in_tiles(cb_in_tiles), in_sticks(cb_in_sticks);
        DataflowBuffer stream(cb_tile_stream), out_tiles(cb_out_tiles);
        R1Buffers bufs{y, acc, ws, out};

        for (uint32_t u = unit_start; u < unit_end;) {
            const Run run = decode_run(u, unit_end);
            u += run.len;
            const uint32_t ho_b = run.ho_a + run.len - 1;
            const uint32_t h_first = first_row(run.ho_a);
            const uint32_t h_last = last_row(ho_b);
            [[maybe_unused]] const WRange wr = w_range(run.wo_blk);
            [[maybe_unused]] uint32_t t_hi = 0;  // TILE input: tile-rows untilized so far in this run
            [[maybe_unused]] const uint32_t u_run = u - run.len;  // unit of output row run.ho_a
            [[maybe_unused]] const uint32_t eff = wo_eff(run.wo_blk);

            // store_rows (TILE): output row ho was just finalized into cb_z (R tiles)
            auto emit_row = [&](uint32_t ho) {
                if constexpr (out_mode == OUT_TILE_DIRECT) {
                    // permuted rows (direct bank-run reads) are tilized from the writer's un-permuted copy
                    constexpr uint32_t cb_tz = out_permuted ? cb_tile_stream : cb_z;
                    ckl::tilize<C_t, cb_tz, cb_out_tiles>(out_permuted ? stream : out, out_tiles, eff / 32);
                    constexpr uint32_t z_pages_full = R;
                    const uint32_t rest = z_pages_full - (eff / 32) * C_t;  // short last W block
                    if (rest > 0) {
                        cb_wait_front(cb_tz, rest);
                        cb_pop_front(cb_tz, rest);
                    }
                } else if constexpr (out_mode == OUT_TILE_STREAM) {
                    const uint32_t ng = stream_new_groups(u_run + (ho - run.ho_a));
                    if (ng > 0) {
                        ckl::tilize<C_t, cb_tile_stream, cb_out_tiles>(stream, out_tiles, ng);
                    }
                }
            };

            if constexpr (scale_mode == SCALE_SEPARABLE) {
                cb_wait_front(cb_wscale, R);
            }

            int32_t open_hi = (int32_t)run.ho_a - 1;  // highest output opened so far
            for (uint32_t h = h_first; h <= h_last; ++h) {
                const int32_t lo = lo_out(h, run.ho_a);
                const int32_t hi = hi_out(h, ho_b);
                if (lo > hi) {
                    continue;
                }
                if constexpr (in_tile) {
                    // untilize the tile-rows this row reaches that are not resident yet (reader mirrors this)
                    const uint32_t tf = tile_row_of(run.n, h, wr.w_lo);
                    const uint32_t tl = tile_row_of(run.n, h, wr.w_hi - 1);
                    const uint32_t from = t_hi > tf ? t_hi : tf;
                    if (tl + 1 > from) {
                        ckl::untilize<C_t, cb_in_tiles, cb_in_sticks>(in_tiles, in_sticks, tl + 1 - from);
                    }
                    t_hi = tl + 1;
                }

                // wsum_row: Y(h)[r] = sum_kw slab_kw[r]   (position-wise; no within-tile collapse)
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_ROW,
                    cb_wslabs,
                    cb_wslabs,
                    cb_y_rows,
                    ckl::ReduceInputPolicy::WaitAndPopPerTile,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Fast,
                    ckl::ReduceAlgorithm::AccumulateViaAdd,
                    ckl::ReduceWithinTile::Skip>(wslabs, wslabs, y, ckl::ReduceInputBlockShape::of(R, kW));

                // hfold_row: Y(h) resident (R tiles) until its last use
                cb_wait_front(cb_y_rows, R);
                for (int32_t ho = lo; ho <= hi; ++ho) {
                    const bool is_new = ho > open_hi;
                    const bool is_last = last_row((uint32_t)ho) == h;
                    if (is_last) {
                        const uint32_t hs = row_scale_bits((uint32_t)ho);
                        if (is_new) {
                            hfold_finalize_single(bufs, hs);
                        } else {
                            hfold_finalize(bufs, hs);
                        }
                        emit_row((uint32_t)ho);
                    } else if (is_new) {
                        hfold_open(bufs);
                    } else {
                        hfold_rotate(bufs);
                    }
                }
                if (hi > open_hi) {
                    open_hi = hi;
                }
                cb_pop_front(cb_y_rows, R);
            }

            if constexpr (scale_mode == SCALE_SEPARABLE) {
                cb_pop_front(cb_wscale, R);
            }
        }
    } else {
        // ======================= R2_global =======================
        constexpr uint32_t cb_chunk_in = in_tile ? cb_in_tiles : cb_groups;
        compute_kernel_hw_startup(cb_chunk_in, cb_chunk_in, cb_gacc);
        if (unit_count == 0) {
            return;
        }
        DataflowBuffer chunk_in(cb_chunk_in), gacc(cb_gacc), gtiles(cb_gtiles), out(cb_out_sticks);
        DataflowBuffer out_tiles(cb_out_tiles), z(cb_z), stream(cb_tile_stream);
        [[maybe_unused]] DataflowBuffer partials(cb_partials), psend(cb_psend);
        auto scale_by_inv_d = [](uint32_t dst_idx) { mul_unary_tile(dst_idx, inv_D_bits); };

        for (uint32_t u = unit_start; u < unit_end; ++u) {
            uint32_t n, c_blk;
            decode_r2(u, n, c_blk);
            if constexpr (!in_tile) {
                // sum_chunk: position-wise sum of the image's 32-stick groups (this core's part under R2_split)
                uint32_t g0, g1;
                r2_part_range(r2_num_groups, r2_part, g0, g1);
                const uint32_t n_chunks = (g1 - g0 + chunk - 1) / chunk;
                for (uint32_t k = 0; k < n_chunks; ++k) {
                    ckl::Accumulate accum(gacc, k);
                    accum.last = (k + 1 == n_chunks);
                    ckl::reduce<
                        PoolType::SUM,
                        ReduceDim::REDUCE_COL,
                        cb_groups,
                        cb_groups,
                        cb_gacc,
                        ckl::ReduceInputPolicy::BulkWaitBulkPop,
                        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                        ReduceFp32Mode::Fast,
                        ckl::ReduceAlgorithm::AccumulateViaAdd,
                        ckl::ReduceWithinTile::Skip>(
                        chunk_in,
                        chunk_in,
                        gacc,
                        ckl::ReduceInputBlockShape::of(chunk, C_t),
                        ckl::ReduceInputMemoryLayout::contiguous(),
                        accum);
                }
                // collapse_unit: 32 stick slots -> tile rows, sum rows to row 0, x 1/D
                ckl::tilize<C_t, cb_gacc, cb_gtiles>(gacc, gtiles, 1);
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_COL,
                    cb_gtiles,
                    cb_gtiles,
                    cb_gacc,
                    ckl::ReduceInputPolicy::BulkWaitBulkPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Fast,
                    ckl::ReduceAlgorithm::AccumulateViaAdd,
                    ckl::ReduceWithinTile::Collapse>(
                    gtiles,
                    gtiles,
                    gacc,
                    ckl::ReduceInputBlockShape::of(1, C_t),
                    ckl::ReduceInputMemoryLayout::contiguous(),
                    ckl::NoAccumulation{},
                    scale_by_inv_d);
            } else {
                // sum_chunk over the image's tile-rows (foreign / pad rows zeroed by the reader), collapse
                // and scale on the last chunk
                uint32_t t0, t1;
                r2_part_range(r2_tr_count(n), r2_part, t0, t1);
                const uint32_t n_chunks = (t1 - t0 + chunk - 1) / chunk;
                for (uint32_t k = 0; k < n_chunks; ++k) {
                    ckl::Accumulate accum(gacc, k);
                    accum.last = (k + 1 == n_chunks);
                    ckl::reduce<
                        PoolType::SUM,
                        ReduceDim::REDUCE_COL,
                        cb_in_tiles,
                        cb_in_tiles,
                        cb_gacc,
                        ckl::ReduceInputPolicy::BulkWaitBulkPop,
                        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                        ReduceFp32Mode::Fast,
                        ckl::ReduceAlgorithm::AccumulateViaAdd,
                        ckl::ReduceWithinTile::Collapse>(
                        chunk_in,
                        chunk_in,
                        gacc,
                        ckl::ReduceInputBlockShape::of(chunk, C_t),
                        ckl::ReduceInputMemoryLayout::contiguous(),
                        accum,
                        scale_by_inv_d);
                }
            }
            if constexpr (r2_split) {
                // cb_gacc holds this part's collapsed, scaled partial row (scaling is linear, so the parts sum to the
                // mean). Contributor: hand it to the writer, which unicasts it to the combiner. Combiner: its own
                // partial is already in cb_gacc (summed first, never waiting on the NoC); fold the r2_parts - 1
                // arrivals on top of it — the same AccumulateViaAdd chunk sum, one block of (P - 1) x C_t tiles.
                if (r2_part != 0) {
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(C_t),
                        ckl::CopyTile<ckl::input(cb_gacc)>{gacc},
                        ckl::PackTile<ckl::output(cb_psend)>{psend});
                    continue;
                }
                ckl::Accumulate accum(gacc, 1);
                accum.last = true;
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_COL,
                    cb_partials,
                    cb_partials,
                    cb_gacc,
                    ckl::ReduceInputPolicy::BulkWaitBulkPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Fast,
                    ckl::ReduceAlgorithm::AccumulateViaAdd,
                    ckl::ReduceWithinTile::Skip>(
                    partials,
                    partials,
                    gacc,
                    ckl::ReduceInputBlockShape::of(r2_parts - 1, C_t),
                    ckl::ReduceInputMemoryLayout::contiguous(),
                    accum);
            }
            if constexpr (out_mode == OUT_TILE_STREAM) {
                // flat N > 1 TILE output: the collapsed row becomes output stick n of its 32-image group (writer
                // repack into cb_tile_stream, as R1 stream mode at Ho = Wo = 1); tilize each completed group
                ckl::untilize<C_t, cb_gacc, cb_z>(gacc, z, 1);
                const uint32_t ng = stream_new_groups(u);
                if (ng > 0) {
                    ckl::tilize<C_t, cb_tile_stream, cb_out_tiles>(stream, out_tiles, ng);
                }
            } else if constexpr (out_tile) {
                // the collapsed row is row 0 of the output tile-row: pack the output dtype once
                ckl::eltwise_chain(
                    ckl::IterationShape::tiles(C_t),
                    ckl::CopyTile<ckl::input(cb_gacc)>{gacc},
                    ckl::PackTile<ckl::output(cb_out_tiles)>{out_tiles});
            } else {
                // collapsed row (row 0 of each tile) -> stick 0 of an untilized tile-row
                ckl::untilize<C_t, cb_gacc, cb_out_sticks>(gacc, out, 1);
            }
        }
    }
}
