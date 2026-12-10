// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/matmul.h"
#ifdef FUSE_RMS_NORM
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/experimental/add_rsqrt.h"
#include "api/compute/experimental/mul_reduce_scalar.h"
#include "api/compute/experimental/pack_block.h"
#include "api/compute/experimental/rmsnorm.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#endif
#ifdef FUSE_SWIGLU
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#endif
#ifdef USE_CUSTOM_MM
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/experimental/pack_block.h"
#endif
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

using std::uint32_t;

#ifdef FUSE_RMS_NORM
ALWI void sum_gathered_tiles_exact(uint32_t cb_id, uint32_t tile_start, uint32_t tile_count) {
    copy_init(cb_id);
    copy_tile(cb_id, tile_start, 0);
    for (uint32_t contributor = 1; contributor < tile_count; ++contributor) {
        copy_init(cb_id);
        copy_tile(cb_id, tile_start + contributor, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void square_reduce_scalar_tiles(
    uint32_t input_cb_id, uint32_t output_cb_id, uint32_t tile_start, uint32_t tile_count) {
    // Accumulating ELWMUL reads the prior DST value. Seed it explicitly because acquiring a DST
    // slot does not guarantee that the preceding matmul or reduction left it clear.
    fill_tile_init();
    fill_tile(0, 0.0F);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(input_cb_id, input_cb_id, true);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        mul_tiles(input_cb_id, input_cb_id, tile_start + tile, tile_start + tile, 0);
    }

    UNPACK((llk_unpack_mul_reduce_scalar_switch_to_reduce()));
    MATH((llk_math_mul_reduce_scalar_reduce_init<is_fp32_dest_acc_en, MATH_FIDELITY>()));
    MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(0)));
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, is_fp32_dest_acc_en, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 1.0F));
    MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0)));
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, is_fp32_dest_acc_en, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 0.0F));
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_SCALAR, ckernel::PackMode::Default>(output_cb_id)));
    MATH((llk_math_mul_reduce_column<MATH_FIDELITY>(0, input_cb_id)));
    MATH((llk_math_mul_reduce_scalar<MATH_FIDELITY>()));
    MATH((llk_math_mul_reduce_scalar_clear_dvalid()));
}

#ifdef RMS_ROWS
// Row-block statistics ([h, 32] tiles, h > 1): a whole-tile scalar reduction would mix the h rows, so
// each row is reduced on its own. Sum the fragment's squares elementwise into DST (the accumulating FPU
// multiply the one-row path uses, which on [h, 32] tiles only touches h rows per face), pack that one
// [h, 32] tile, then multiply it by a 32x32 ones tile: row r of the product holds row r's sum of squares
// in every column. Matmul unpacks in1 (the ones) to SrcA, so the LoFi fidelity custom_mm leaves behind
// truncates nothing (1.0 has no mantissa bits) while the squares keep their whole bf16 mantissa in SrcB.
ALWI void row_sum_squares_tiles(
    uint32_t input_cb_id,
    uint32_t sq_cb_id,
    uint32_t ones_cb_id,
    uint32_t output_cb_id,
    uint32_t tile_start,
    uint32_t tile_count) {
    CircularBuffer sq_cb(sq_cb_id);
    CircularBuffer output_cb(output_cb_id);
    sq_cb.reserve_back(1);
    tile_regs_acquire();
    // The accumulating multiply reads the prior DST value, which acquiring does not clear.
    fill_tile_init();
    fill_tile(0, 0.0F);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(input_cb_id, input_cb_id, true);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        mul_tiles(input_cb_id, input_cb_id, tile_start + tile, tile_start + tile, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, sq_cb_id);
    tile_regs_release();
    sq_cb.push_back(1);

    sq_cb.wait_front(1);
    output_cb.reserve_back(1);
    tile_regs_acquire();
    // matmul_tiles accumulates into DST, which acquiring does not clear.
    fill_tile_init();
    fill_tile(0, 0.0F);
    matmul_init(sq_cb_id, ones_cb_id);
    matmul_tiles(sq_cb_id, ones_cb_id, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, output_cb_id);
    tile_regs_release();
    sq_cb.pop_front(1);
    output_cb.push_back(1);
}
#endif
#endif

// C = A @ B per core. full_in0 is sender-major. matmul_block does not reduce over kt_dim; K is accumulated in the loop.
//
// With IN1_PIPE the in1 tiles arrive through a relay over a PrefetcherPipe's ring instead of
// sitting resident, so this kernel must actually wait on them; popping a page is what lets the
// reader hand the pipe entry back to the prefetcher.
//
// num_k_blocks > 1 means a receiver's slab arrives as that many pipe entries ("pages") rather than
// one, so K becomes the outer loop: a page can only be read while it is held, and it is popped before
// the next arrives. Every output column is therefore still incomplete when its page is released, and
// the running sums live in the output CB, where the packer accumulates into them
// (pack_reconfig_l1_acc). num_k_blocks == 1 leaves the single-page traversal below unchanged: the
// loop runs once, the packer never switches into accumulate mode, and the tile indexing collapses
// to what it was.
using namespace ckernel;
void kernel_main() {
    constexpr uint32_t out_block_w = 1;

    constexpr uint32_t M_tiles = get_arg(args::M_tiles);
    constexpr uint32_t K_tiles = get_arg(args::K_tiles);
    constexpr uint32_t N_tiles_per_core = get_arg(args::N_tiles_per_core);
    constexpr uint32_t inA_K_tiles_per_core = get_arg(args::inA_K_tiles_per_core);
    constexpr uint32_t num_k_blocks = get_arg(args::num_k_blocks);

    constexpr uint32_t out_block_h = M_tiles;
    constexpr uint32_t in0_block_w = inA_K_tiles_per_core;

    // The reader gathers A into full_in0, which is what compute reads as its in0.
    constexpr uint32_t in0_cb_id = dfb::full_in0;
    constexpr uint32_t in1_cb_id = dfb::in1;
    constexpr uint32_t out_cb_id = dfb::out;
#ifdef FUSE_RMS_NORM
    constexpr uint32_t mm_out_cb_id = dfb::mm_out;
    constexpr uint32_t rms_local_cb_id = dfb::rms_local;
    constexpr uint32_t rms_gathered_cb_id = dfb::rms_gathered;
    // The scale as produced here on a group hub, handed to the writer RISC for distribution. Distinct
    // from rms_scale, which is the distribution's destination and is consumed by compute on every producer.
    constexpr uint32_t rms_scale_src_cb_id = dfb::rms_scale_src;
    constexpr uint32_t rms_scale_cb_id = dfb::rms_scale;
#if defined(FUSE_RMS_VECTOR_GAMMA) && !defined(RMS_ROWS)
    constexpr uint32_t rms_gamma_cb_id = dfb::rms_gamma;
#endif
#ifdef RMS_ROWS
    constexpr uint32_t rms_sq_cb_id = dfb::rms_sq;
    constexpr uint32_t rms_ones_cb_id = dfb::rms_ones;
#ifdef FUSE_RMS_VECTOR_GAMMA
    // gamma with each 1x32 tile repeated over the block's h rows, built by the writer.
    constexpr uint32_t rms_gamma_rows_cb_id = dfb::rms_gamma_rows;
#endif
#endif
    constexpr uint32_t rms_num_groups = get_arg(args::rms_num_groups);
    constexpr uint32_t rms_local_group_arg_words = 6;

    constexpr uint32_t rms_inv_group_size_bits = get_arg(args::rms_inv_group_size_bits);
    constexpr uint32_t rms_epsilon_bits = get_arg(args::rms_epsilon_bits);
#ifndef FUSE_RMS_VECTOR_GAMMA
    constexpr uint32_t rms_gamma_bits = get_arg(args::rms_gamma_bits);
#endif
    // This producer's RMS topology, as varargs (see full_width_rms_norm_transport.hpp).
    const uint32_t rms_local_group_count = get_vararg(0);
    const uint32_t rms_hub_group_count = get_vararg(1);
    const uint32_t rms_hub_contributor_count = get_vararg(2);
    constexpr uint32_t rms_local_groups_arg_base = 3;
    const uint32_t rms_hub_groups_arg_base =
        rms_local_groups_arg_base + rms_local_group_arg_words * rms_local_group_count;
#elif defined(FUSE_SWIGLU)
    // The [gate | up] matmul result, which the SwiGLU epilogue folds into out.
    constexpr uint32_t mm_out_cb_id = dfb::mm_out;
#else
    constexpr uint32_t mm_out_cb_id = out_cb_id;
#endif

    constexpr uint32_t in0_num_tiles = M_tiles * K_tiles;
    constexpr uint32_t num_senders = K_tiles / inA_K_tiles_per_core;
    constexpr uint32_t sender_slice_tiles = M_tiles * inA_K_tiles_per_core;
    // One page: k_block_tiles whole K-rows of this receiver's slab.
    constexpr uint32_t k_block_tiles = K_tiles / num_k_blocks;
    constexpr uint32_t in1_page_tiles = k_block_tiles * N_tiles_per_core;

    CircularBuffer in0_cb(in0_cb_id);
    CircularBuffer out_cb(mm_out_cb_id);
#ifdef IN1_PIPE
    // Constructing in1 from its relay token snaps it to the pipe's cursor, which carries over from
    // the previous launch; a CircularBuffer over the bare id would restart at the ring's base.
    DataflowBuffer in1_relay(dfb::in1);
#endif
    CircularBuffer in1_cb(in1_cb_id);

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_cb_id, in1_cb_id, mm_out_cb_id);

#ifndef IN1_PIPE
    // A packed weight's slab starts this many tiles into the shard in1 borrows.
    constexpr uint32_t in1_tile_offset = get_arg(args::in1_tile_offset);
    if constexpr (in1_tile_offset > 0) {
        in1_cb.wait_front(in1_tile_offset);
        in1_cb.pop_front(in1_tile_offset);
    }
#endif

    in0_cb.wait_front(in0_num_tiles);

#ifdef USE_CUSTOM_MM
    constexpr bool transpose = false;
    constexpr auto layout = CustomMmDestLayout::DenseSplitAcc;
    constexpr bool finalize = true;

    static_assert(k_block_tiles >= 2 && k_block_tiles <= 256 && k_block_tiles % 2 == 0);
    static_assert(N_tiles_per_core >= 1 && N_tiles_per_core <= 16);
    static_assert(num_k_blocks == 1 || M_tiles == 1, "streamed custom_mm keeps a whole output row in DST");

    custom_mm_block_init_short<transpose, layout>(in0_cb_id, in1_cb_id, mm_out_cb_id, N_tiles_per_core);
    pack_block_contiguous_init(mm_out_cb_id);

    out_cb.reserve_back(M_tiles * N_tiles_per_core);
    if constexpr (num_k_blocks == 1) {
#if defined(IN1_PIPE) || defined(IN1_STREAM)
        in1_cb.wait_front(in1_page_tiles);
#endif
        for (uint32_t mt = 0; mt < M_tiles; ++mt) {
            tile_regs_acquire();
            custom_mm_block<layout, finalize>(in0_cb_id, in1_cb_id, mt * K_tiles, 0, 0, K_tiles, N_tiles_per_core);
            tile_regs_commit();
            tile_regs_wait();
            pack_block_contiguous(0, mm_out_cb_id, N_tiles_per_core);
            tile_regs_release();
        }
#if defined(IN1_PIPE) || defined(IN1_STREAM)
        in1_cb.pop_front(in1_page_tiles);
#endif
    } else {
        // Each page covers k_block_tiles of the reduction, and MVMUL adds into DST without
        // clearing it, so chaining one call per page leaves the running sum in DST rather than in
        // the output CB. Only the last page finalizes, merging the split_acc partials once the
        // reduction is whole. This is why streaming needs no packer L1 accumulation here.
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
#if defined(IN1_PIPE) || defined(IN1_STREAM)
            in1_cb.wait_front(in1_page_tiles);
#endif
            const uint32_t in0_tile = kb * k_block_tiles;
            if (kb == num_k_blocks - 1) {
                custom_mm_block<layout, true>(in0_cb_id, in1_cb_id, in0_tile, 0, 0, k_block_tiles, N_tiles_per_core);
            } else {
                custom_mm_block<layout, false>(in0_cb_id, in1_cb_id, in0_tile, 0, 0, k_block_tiles, N_tiles_per_core);
            }
#if defined(IN1_PIPE) || defined(IN1_STREAM)
            // This page has been read in full; popping it lets the reader hand it back.
            in1_cb.pop_front(in1_page_tiles);
#endif
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_block_contiguous(0, mm_out_cb_id, N_tiles_per_core);
        tile_regs_release();
    }
    custom_mm_block_uninit<layout>(mm_out_cb_id);
    out_cb.push_back(M_tiles * N_tiles_per_core);
#else
    matmul_block_init(in0_cb_id, in1_cb_id, false, out_block_w, out_block_h, in0_block_w);

    out_cb.reserve_back(M_tiles * N_tiles_per_core);
    for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
#if defined(IN1_PIPE) || defined(IN1_STREAM)
        in1_cb.wait_front(in1_page_tiles);
#endif
        const uint32_t k_block_base = kb * k_block_tiles;
        for (uint32_t bw = 0; bw < N_tiles_per_core; ++bw) {
            tile_regs_acquire();
            for (uint32_t kc = 0; kc < k_block_tiles; ++kc) {
                const uint32_t k_global = k_block_base + kc;
                const uint32_t sender = k_global / inA_K_tiles_per_core;
                const uint32_t kc_local = k_global - sender * inA_K_tiles_per_core;
                const uint32_t in0_tile = sender * sender_slice_tiles + kc_local;
                // in1 is indexed within the page currently at the front of the CB.
                const uint32_t in1_tile = kc * N_tiles_per_core + bw;
                matmul_block(in0_cb_id, in1_cb_id, in0_tile, in1_tile, 0, false, out_block_w, out_block_h, in0_block_w);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t mt = 0; mt < out_block_h; ++mt) {
                pack_tile<true>(mt, mm_out_cb_id, mt * N_tiles_per_core + bw);
            }
            tile_regs_release();
        }
#if defined(IN1_PIPE) || defined(IN1_STREAM)
        // This page has been read in full; popping it lets the reader hand it back.
        in1_cb.pop_front(in1_page_tiles);
#endif
        if constexpr (num_k_blocks > 1) {
            // From here on the packs add to the partial sums the previous pages left behind.
            if (kb == 0) {
                pack_reconfig_l1_acc(1);
            }
        }
    }
    if constexpr (num_k_blocks > 1) {
        pack_reconfig_l1_acc(0);
    }
    out_cb.push_back(M_tiles * N_tiles_per_core);
#endif

    in0_cb.pop_front(in0_num_tiles);

#ifdef FUSE_SWIGLU
    {
        // out = silu(gate) * up: this core's slab is [gate | up], each half N_tiles_per_core / 2 wide. The gate
        // tiles go through DST (copy, SFPU silu), then the FPU multiplies them by the up tiles in place.
        constexpr uint32_t half = N_tiles_per_core / 2;
        static_assert(N_tiles_per_core % 2 == 0, "swiglu needs [gate | up] halves");
        constexpr uint32_t dst_chunk = 4;
        CircularBuffer mm_cb(mm_out_cb_id);
        CircularBuffer final_cb(out_cb_id);
        // custom_mm_block_uninit leaves the packer with a 32x32 tile stride; reprogram it for these tiles.
        compute_kernel_hw_startup(mm_out_cb_id, mm_out_cb_id, out_cb_id);
        mm_cb.wait_front(M_tiles * N_tiles_per_core);
        final_cb.reserve_back(M_tiles * half);
        for (uint32_t mt = 0; mt < M_tiles; ++mt) {
            for (uint32_t first = 0; first < half; first += dst_chunk) {
                const uint32_t count = half - first < dst_chunk ? half - first : dst_chunk;
                const uint32_t gate0 = mt * N_tiles_per_core + first;
                tile_regs_acquire();
                copy_init(mm_out_cb_id);
                for (uint32_t i = 0; i < count; ++i) {
                    copy_tile(mm_out_cb_id, gate0 + i, i);
                }
                silu_tile_init();
                for (uint32_t i = 0; i < count; ++i) {
                    silu_tile(i);
                }
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(mm_out_cb_id);
                for (uint32_t i = 0; i < count; ++i) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(mm_out_cb_id, gate0 + half + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < count; ++i) {
                    pack_tile<true>(i, out_cb_id, mt * half + first + i);
                }
                tile_regs_release();
            }
        }
        final_cb.push_back(M_tiles * half);
        mm_cb.pop_front(M_tiles * N_tiles_per_core);
    }
#endif

#ifdef FUSE_RMS_NORM
    constexpr uint32_t local_out_tiles = M_tiles * N_tiles_per_core;

    CircularBuffer mm_out_cb(mm_out_cb_id);
    CircularBuffer rms_local_cb(rms_local_cb_id);
    CircularBuffer rms_scale_cb(rms_scale_cb_id);
    CircularBuffer final_out_cb(out_cb_id);

    // custom_mm_block_uninit restores the packer's tile stride from TILE_NUM_FACES/FACE_R_DIM/
    // FACE_C_DIM, which are fixed 32x32 constants, so it leaves a 2048-byte stride behind. The
    // epilogue packs 1x32 tiles whose stride is 64 bytes, and with a 2048-byte stride each tile's
    // second face lands a whole 32x32 tile away instead of next to the first. Reprogram the packer
    // from the geometry of the circular buffers this epilogue actually uses.
#if defined(FUSE_RMS_VECTOR_GAMMA) && !defined(RMS_ROWS)
    compute_kernel_hw_startup(mm_out_cb_id, rms_gamma_cb_id, out_cb_id);
#else
    compute_kernel_hw_startup(mm_out_cb_id, mm_out_cb_id, out_cb_id);
#endif

    mm_out_cb.wait_front(local_out_tiles);

    // Compute one sum(x^2) for every local row/group intersection. For the legacy single-group
    // topology this is the original whole-shard reduction. Grouped topology supplies a contiguous
    // local tile interval for each fragment, in the same order the writer transports its pages.
    reconfig_data_format(mm_out_cb_id, mm_out_cb_id);
    pack_reconfig_data_format(rms_local_cb_id);
#ifdef RMS_ROWS
    CircularBuffer rms_ones_cb(rms_ones_cb_id);
    rms_ones_cb.wait_front(1);
    for (uint32_t mt = 0; mt < M_tiles; ++mt) {
        for (uint32_t lg = 0; lg < rms_local_group_count; ++lg) {
            const uint32_t fragment_arg = rms_local_groups_arg_base + lg * rms_local_group_arg_words;
            const uint32_t local_tile_offset = get_vararg(fragment_arg);
            const uint32_t fragment_tile_count = get_vararg(fragment_arg + 1);
            row_sum_squares_tiles(
                mm_out_cb_id,
                rms_sq_cb_id,
                rms_ones_cb_id,
                rms_local_cb_id,
                mt * N_tiles_per_core + local_tile_offset,
                fragment_tile_count);
        }
    }
    rms_ones_cb.pop_front(1);
#else
    for (uint32_t mt = 0; mt < M_tiles; ++mt) {
        for (uint32_t lg = 0; lg < rms_local_group_count; ++lg) {
            const uint32_t fragment_arg = rms_local_groups_arg_base + lg * rms_local_group_arg_words;
            const uint32_t local_tile_offset = get_vararg(fragment_arg);
            const uint32_t fragment_tile_count = get_vararg(fragment_arg + 1);
            const uint32_t fragment_start = mt * N_tiles_per_core + local_tile_offset;

            rms_local_cb.reserve_back(1);
            tile_regs_acquire();
            square_reduce_scalar_tiles(mm_out_cb_id, rms_local_cb_id, fragment_start, fragment_tile_count);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, rms_local_cb_id);
            mul_reduce_scalar_uninit();
            tile_regs_release();
            rms_local_cb.push_back(1);
        }
    }
#endif

    // Every first-contributor hub reduces exactly the contiguous contributor slots for each group
    // it owns, then publishes one row/group scale in row-major order for the writer to distribute.
    if (rms_hub_group_count != 0) {
        CircularBuffer rms_gathered_cb(rms_gathered_cb_id);
        CircularBuffer rms_scale_src_cb(rms_scale_src_cb_id);
        rms_gathered_cb.wait_front(M_tiles * rms_hub_contributor_count);
        reconfig_data_format(rms_gathered_cb_id, rms_gathered_cb_id);
        pack_reconfig_data_format(rms_scale_src_cb_id);
        for (uint32_t mt = 0; mt < M_tiles; ++mt) {
            uint32_t hub_group_arg = rms_hub_groups_arg_base;
            for (uint32_t hg = 0; hg < rms_hub_group_count; ++hg) {
                const uint32_t contributor_count = get_vararg(hub_group_arg++);
                const uint32_t gathered_slot_base = get_vararg(hub_group_arg++);
                rms_scale_src_cb.reserve_back(1);
                tile_regs_acquire();
                sum_gathered_tiles_exact(
                    rms_gathered_cb_id, mt * rms_hub_contributor_count + gathered_slot_base, contributor_count);
                // Contributors publish raw sums of squares; form the group mean here.
                binop_with_scalar_tile_init();
                mul_unary_tile(0, rms_inv_group_size_bits);
                add_rsqrt_tile_init();
#ifdef RMS_ROWS
                // Every row of the block carries its own statistic.
                add_rsqrt_tile(0, rms_epsilon_bits);
#else
                add_rsqrt_tile<false, VectorMode::RC_custom, 1>(0, rms_epsilon_bits);
#endif
#ifndef FUSE_RMS_VECTOR_GAMMA
                binop_with_scalar_tile_init();
                mul_unary_tile(0, rms_gamma_bits);
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, rms_scale_src_cb_id);
                tile_regs_release();
                rms_scale_src_cb.push_back(1);
                hub_group_arg += 4 * contributor_count;
            }
        }
        rms_gathered_cb.pop_front(M_tiles * rms_hub_contributor_count);
    }

    rms_scale_cb.wait_front(M_tiles * rms_local_group_count);
#if defined(RMS_DEBUG_DUMP_COPY)
    // TODO(debug): temporary. Plain copy of the matmul result through DST, to check whether an
    // ordinary unpack/pack round trip preserves all 32 datums of a narrow tile.
    final_out_cb.reserve_back(local_out_tiles);
    reconfig_data_format(mm_out_cb_id, mm_out_cb_id);
    pack_reconfig_data_format(out_cb_id);
    copy_init(mm_out_cb_id);
    for (uint32_t t = 0; t < local_out_tiles; ++t) {
        tile_regs_acquire();
        copy_tile(mm_out_cb_id, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, out_cb_id, t);
        tile_regs_release();
    }
    final_out_cb.push_back(local_out_tiles);
    rms_scale_cb.pop_front(M_tiles * rms_local_group_count);
    mm_out_cb.pop_front(local_out_tiles);
#elif defined(RMS_DEBUG_DUMP_LOCAL) || defined(RMS_DEBUG_DUMP_SCALE)
    // TODO(debug): temporary. Copies an intermediate statistics tile verbatim into every output tile
    // so host can read element [0] of each tile per core.
#ifdef RMS_DEBUG_DUMP_LOCAL
    constexpr uint32_t rms_dbg_cb_id = rms_local_cb_id;
#else
    constexpr uint32_t rms_dbg_cb_id = rms_scale_cb_id;
#endif
    final_out_cb.reserve_back(local_out_tiles);
    reconfig_data_format(rms_dbg_cb_id, rms_dbg_cb_id);
    pack_reconfig_data_format(out_cb_id);
    copy_init(rms_dbg_cb_id);
    for (uint32_t mt = 0; mt < M_tiles; ++mt) {
        for (uint32_t bw = 0; bw < N_tiles_per_core; ++bw) {
            tile_regs_acquire();
            copy_tile(rms_dbg_cb_id, mt * rms_local_group_count, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, out_cb_id, mt * N_tiles_per_core + bw);
            tile_regs_release();
        }
    }
    final_out_cb.push_back(local_out_tiles);
    rms_scale_cb.pop_front(M_tiles * rms_local_group_count);
    mm_out_cb.pop_front(local_out_tiles);
#elif defined(RMS_ROWS)
    // out = mm_out * scale (* gamma), elementwise on the FPU like the one-row path (mm_out in SrcA, then
    // the product reused from DST against gamma): the scale tile holds each row's scale in every column
    // of that row, and gamma_rows repeats gamma down the rows. Up to 8 tiles share one DST acquire.
    reconfig_data_format(mm_out_cb_id, mm_out_cb_id);
    pack_reconfig_data_format(out_cb_id);
#ifdef FUSE_RMS_VECTOR_GAMMA
    CircularBuffer rms_gamma_rows_cb(rms_gamma_rows_cb_id);
    rms_gamma_rows_cb.wait_front(N_tiles_per_core);
#endif
    for (uint32_t mt = 0; mt < M_tiles; ++mt) {
        final_out_cb.reserve_back(N_tiles_per_core);
        for (uint32_t lg = 0; lg < rms_local_group_count; ++lg) {
            const uint32_t fragment_arg = rms_local_groups_arg_base + lg * rms_local_group_arg_words;
            const uint32_t local_tile_offset = get_vararg(fragment_arg);
            const uint32_t fragment_tile_count = get_vararg(fragment_arg + 1);
            constexpr uint32_t dst_chunk = 8;
            for (uint32_t first = 0; first < fragment_tile_count; first += dst_chunk) {
                const uint32_t count =
                    fragment_tile_count - first < dst_chunk ? fragment_tile_count - first : dst_chunk;
                const uint32_t local_first = local_tile_offset + first;
                tile_regs_acquire();
                reconfig_data_format(mm_out_cb_id, rms_scale_cb_id);
                binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(mm_out_cb_id, rms_scale_cb_id);
                for (uint32_t i = 0; i < count; ++i) {
                    mul_tiles(
                        mm_out_cb_id,
                        rms_scale_cb_id,
                        mt * N_tiles_per_core + local_first + i,
                        mt * rms_local_group_count + lg,
                        i);
                }
#ifdef FUSE_RMS_VECTOR_GAMMA
                reconfig_data_format(rms_gamma_rows_cb_id, rms_gamma_rows_cb_id);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(rms_gamma_rows_cb_id);
                for (uint32_t i = 0; i < count; ++i) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        rms_gamma_rows_cb_id, local_first + i, i);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < count; ++i) {
                    pack_tile<true>(i, out_cb_id, local_first + i);
                }
                tile_regs_release();
            }
        }
        final_out_cb.push_back(N_tiles_per_core);
    }
#ifdef FUSE_RMS_VECTOR_GAMMA
    rms_gamma_rows_cb.pop_front(N_tiles_per_core);
#endif
    rms_scale_cb.pop_front(M_tiles * rms_local_group_count);
    mm_out_cb.pop_front(local_out_tiles);
#else
    // The single-group path retains the original whole-row operation and packing. Grouped output
    // uses the same narrow-tile-safe RMSNorm LLK one tile at a time so each local fragment can select
    // its own received scale while preserving output tile order.
    reconfig_data_format(rms_scale_cb_id, rms_scale_cb_id);
    pack_reconfig_data_format(out_cb_id);
    if constexpr (rms_num_groups == 1) {
        pack_block_contiguous_init(out_cb_id);
        for (uint32_t mt = 0; mt < M_tiles; ++mt) {
            final_out_cb.reserve_back(N_tiles_per_core);
            tile_regs_acquire();
#ifdef FUSE_RMS_VECTOR_GAMMA
            reconfig_data_format_srca(rms_gamma_cb_id, rms_scale_cb_id);
#else
            reconfig_data_format_srca(mm_out_cb_id, rms_scale_cb_id);
#endif
            copy_init(rms_scale_cb_id);
            copy_tile(rms_scale_cb_id, mt, 0);
            reconfig_data_format_srca(rms_scale_cb_id, mm_out_cb_id);
            rmsnorm_mul_bcast_scalar_reuse_tiles_init<N_tiles_per_core>(mm_out_cb_id);
            rmsnorm_mul_bcast_scalar_reuse_tiles<N_tiles_per_core, true>(mm_out_cb_id, mt * N_tiles_per_core, 0, 0);
#ifdef FUSE_RMS_VECTOR_GAMMA
            reconfig_data_format(rms_gamma_cb_id, rms_gamma_cb_id);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(rms_gamma_cb_id);
            for (uint32_t nt = 0; nt < N_tiles_per_core; ++nt) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(rms_gamma_cb_id, nt, nt);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_block_contiguous(0, out_cb_id, N_tiles_per_core);
            tile_regs_release();
            final_out_cb.push_back(N_tiles_per_core);
        }
    } else {
        for (uint32_t mt = 0; mt < M_tiles; ++mt) {
            final_out_cb.reserve_back(N_tiles_per_core);
            for (uint32_t lg = 0; lg < rms_local_group_count; ++lg) {
                const uint32_t fragment_arg = rms_local_groups_arg_base + lg * rms_local_group_arg_words;
                const uint32_t local_tile_offset = get_vararg(fragment_arg);
                const uint32_t fragment_tile_count = get_vararg(fragment_arg + 1);
                for (uint32_t nt = 0; nt < fragment_tile_count; ++nt) {
                    const uint32_t local_tile = local_tile_offset + nt;
                    tile_regs_acquire();
#ifdef FUSE_RMS_VECTOR_GAMMA
                    reconfig_data_format_srca(rms_gamma_cb_id, rms_scale_cb_id);
#else
                    reconfig_data_format_srca(mm_out_cb_id, rms_scale_cb_id);
#endif
                    copy_init(rms_scale_cb_id);
                    copy_tile(rms_scale_cb_id, mt * rms_local_group_count + lg, 0);
                    reconfig_data_format_srca(rms_scale_cb_id, mm_out_cb_id);
                    rmsnorm_mul_bcast_scalar_reuse_tiles_init<1>(mm_out_cb_id);
                    rmsnorm_mul_bcast_scalar_reuse_tiles<1, true>(
                        mm_out_cb_id, mt * N_tiles_per_core + local_tile, 0, 0);
#ifdef FUSE_RMS_VECTOR_GAMMA
                    reconfig_data_format(rms_gamma_cb_id, rms_gamma_cb_id);
                    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(rms_gamma_cb_id);
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(rms_gamma_cb_id, local_tile, 0);
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, out_cb_id, local_tile);
                    tile_regs_release();
                }
            }
            final_out_cb.push_back(N_tiles_per_core);
        }
    }
    rms_scale_cb.pop_front(M_tiles * rms_local_group_count);
    mm_out_cb.pop_front(local_out_tiles);
#endif
#endif
}
