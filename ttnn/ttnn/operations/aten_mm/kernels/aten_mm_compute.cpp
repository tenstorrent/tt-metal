// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm compute — regime `bf16_out2d_dram`. Per output block (bm x bn tiles, whole core K range):
//
//   matmul_accumulate_block  compute_kernel_lib::matmul_block over all num_k_chunks K-windows in ONE call.
//                            Each window's DEST result is packer-L1-accumulated (fp32) onto the block's
//                            running sum in cb_partial_acc, packed at absolute TileRowMajor offsets from a
//                            single caller-owned reserve (caller_owns_pack_target). The ragged last window
//                            narrows only the FMA step count (KBlockInnerDimFn, mechanism cap C4).
//   dest_resident_block      (unsplit block that is ONE matmul sub-block, i.e. fits the DEST half, and no per-window
//                            A transpose) replaces the two stages below: DEST is acquired once per block, every K
//                            window's tile products accumulate onto it in place (fp32 DEST), each window's A / B
//                            waited and popped as consumed, and the block is packed ONCE, straight to the output
//                            dtype. No fp32 partial, no per-window L1-accumulating packs, no downcast pass: after the
//                            last B window lands only its tile products, one output pack and the store remain
//                            (Perf 2, bf16_prefill_tail: prefill (128,1024)@(1024,3072) 19.27 -> 18.58 us median).
//   downcast_block           compute_kernel_lib::copy cb_partial_acc (fp32, UnpackToDestFp32: lossless
//                            reload) -> cb_out_block (a.dtype): the single rounding to the output dtype.
//                            Block-expressed: cb_partial_acc is waited once for the whole block and popped
//                            once at the end (compute -> compute: the matmul pushed the block in one go);
//                            the output is reserved / pushed per DEST batch (block_size is clamped by the
//                            chain to DEST_AUTO_LIMIT), so the writer still starts on the first rows early.
//
//   combine_block            (split-K root only, regime bf16_splitk_combine, Refinement 5) between the two above:
//                            the reader pushes the Gk - 1 peers' fp32 partials (cb_partial_gather) once they have all
//                            landed; each is reloaded losslessly (UnpackToDestFp32) and packer-L1-accumulated onto the
//                            still-reserved cb_partial_acc (pack into the destination: no extra CB, the sum never
//                            leaves fp32), so downcast_block is unchanged. A split-K peer stops after
//                            matmul_accumulate_block: its writer is cb_partial_acc's consumer and sends the partial
//                            to the root.
//
//   transpose_a_slice        (bfloat16 transpose_a with the A multicast; the group's injector only, before the block)
//                            the writer lands each STORED panel slice and pushes the alias cb_a_stored up to the
//                            slice's end; this kernel transposes the slice's tiles in place (transpose_a_window's
//                            per-tile mechanics) and answers with one cb_a_token page, after which the writer
//                            multicasts LOGICAL tiles: every core of the group multiplies them as they are (CT
//                            transpose_a_window = 0), so the transpose runs once per panel instead of once per core.
//
//   transpose_a_window       (transpose_a without the A multicast, Refinement 4; op_design.md → R5)
//                            matmul_block's PreKBlockFn: the reader lands the STORED A tiles in cb_a_stored,
//                            an alias of cb_a_chunk (one CB allocation, two ids, same page size and quanta). Per
//                            K-window: wait the stored window, reserve the same bytes as cb_a_chunk, transpose every
//                            valid tile in place in DEST-sized batches (unpack + transpose -> DEST -> pack back to
//                            the slot it came from), push cb_a_chunk. The multiply then waits / pops cb_a_chunk as
//                            before, and the PostKBlockFn pops cb_a_stored only after that, so the reader can never
//                            refill bytes the multiply still reads. InitMode::ShortAfterPreKBlock: the helper
//                            restores the matmul unpack/math/pack state after each window's transpose.
//
// Raw calls:
//   * dest_resident_block: matmul_block_init / matmul_block / tile_regs_* / pack_tile — bypasses
//     compute_kernel_lib::matmul_block, which always packs every K block out of DEST (packer-L1-accumulated into an
//     interm partial, or spilled and reloaded) and has no mode that keeps a single-sub-block output resident in DEST
//     across K blocks while waiting / popping in0 / in1 per K block. Gap: a matmul_block option "accumulate across K
//     blocks in DEST when the block is one sub-block" (acquire once, per-K-block wait / pop, one pack at the end).
//   * transpose_a_slice: the same raw transpose sequence as transpose_a_window, over a slice of the resident panel
//     (no matmul_block hook runs before the block: the slice is transposed before its multicast, not per K window).
//   * PACK(llk_pack_reconfig_l1_acc(0)) after matmul_block. The helper only ever SETS the packer L1-accumulate
//     state per pack and leaves it enabled after a multi-window block; the downcast pack would otherwise add onto
//     stale cb_out_block bytes. No helper owns that reset (op_design.md → API Mapping, "Helpers considered and
//     rejected"). The transpose hook resets it the same way before its own packs.
//   * transpose_init / transpose_tile / pack_tile<out_of_order> / tile_regs_* inside the transpose hook. No helper
//     performs a within-tile transpose: the eltwise chain has no Transpose element, and matmul_block's `transpose`
//     reaches the in1 (SrcA) unpacker only — A is in0 (SrcB), which the unpacker cannot transpose
//     (op_design.md → "Helpers considered and rejected", R5 rows). Gap: a Transpose chain element with a
//     slot-addressed in-place pack would close it.

#include <cstdint>
#include <type_traits>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "aten_mm_split_k.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;
using aten_mm::K_SLICE_PEER;
using aten_mm::K_SLICE_ROOT;

namespace {

// FMA step count per K-window: the full window except the ragged last one. The in0 row stride (kt_dim)
// stays k_chunk_tiles inside the helper, matching the reader's nominal slot layout. The core's window count is a
// runtime arg (a shorter last split-K slice has fewer / narrower windows).
struct LastKChunkInnerDim {
    uint32_t num_k_chunks;
    uint32_t last_k_chunk_tiles;
    ALWI uint32_t operator()(uint32_t k_block, uint32_t block_k) const {
        return (k_block == num_k_chunks - 1) ? last_k_chunk_tiles : block_k;
    }
};

// transpose_a_window (PreKBlockFn): stored A window in cb_a_stored -> logical A tiles in cb_a_chunk, in place. The
// two ids alias the same bytes and advance by the same window, so the stored tile at cb_a_stored slot s and the
// logical tile at cb_a_chunk slot s are the same L1 address: within a DEST batch every unpack completes before
// the batch's packs (pack waits on math, math on unpack), and batches touch disjoint slots. Only the valid K
// columns of the ragged last window are transposed (the multiply never reads the rest); stale rows of a ragged M
// edge are transposed harmlessly (they only feed output rows the writer skips).
template <uint32_t cb_a_stored, uint32_t cb_a_chunk, uint32_t bm, uint32_t k_chunk_tiles>
struct TransposeAWindow {
    static constexpr uint32_t window_tiles = bm * k_chunk_tiles;
    static constexpr uint32_t batch_tiles = ckl::DEST_AUTO_LIMIT;
    uint32_t num_k_chunks;  // the core's K range in windows (runtime)
    uint32_t last_k_chunk_tiles;

    ALWI void operator()(uint32_t k_block, uint32_t /*num_k_blocks*/, bool /*is_last*/) const {
        const uint32_t k_width = (k_block == num_k_chunks - 1) ? last_k_chunk_tiles : k_chunk_tiles;
        cb_wait_front(cb_a_stored, window_tiles);
        cb_reserve_back(cb_a_chunk, window_tiles);

        reconfig_data_format_srca(cb_a_stored);
        pack_reconfig_data_format(cb_a_chunk);
        PACK((llk_pack_reconfig_l1_acc(0)));  // matmul_block leaves L1 accumulation on after an accumulating pack
        transpose_init(cb_a_stored);

        uint32_t r = 0;
        uint32_t k = 0;
        for (uint32_t done = 0; done < bm * k_width;) {
            const uint32_t remaining = bm * k_width - done;
            const uint32_t n = remaining < batch_tiles ? remaining : batch_tiles;
            uint32_t slots[batch_tiles];
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                slots[i] = r * k_chunk_tiles + k;
                transpose_tile(cb_a_stored, slots[i], i);
                if (++k == k_width) {
                    k = 0;
                    ++r;
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile</*out_of_order_output=*/true>(i, cb_a_chunk, slots[i]);
            }
            tile_regs_release();
            done += n;
        }
        cb_push_back(cb_a_chunk, window_tiles);
    }
};

// The PreKBlockFn instance: the transpose hook carries the core's runtime window count, NoPreKBlock nothing.
template <bool transpose_a, typename PreKBlock>
ALWI PreKBlock make_pre_k_block(uint32_t num_k_chunks, uint32_t last_k_chunk_tiles) {
    if constexpr (transpose_a) {
        return PreKBlock{num_k_chunks, last_k_chunk_tiles};
    } else {
        return PreKBlock{};
    }
}

// PostKBlockFn: release the stored window once the multiply has popped cb_a_chunk (the helper calls this after its
// input pops), so the reader cannot refill the bytes before the multiply has read them.
template <uint32_t cb_a_stored, uint32_t window_tiles>
struct ReleaseAStoredWindow {
    ALWI void operator()(uint32_t, uint32_t, bool) const { cb_pop_front(cb_a_stored, window_tiles); }
};

// dest_resident_block: see the header. DEST holds the block row-major (r * bn + c), the TileRowMajor output order.
// Precision: the whole K range accumulates in fp32 DEST (FPU adds) instead of per-window DEST sums packer-added into an
// fp32 L1 partial; rounded once to the output dtype as before (not bit-identical on multi-window blocks).
template <
    uint32_t bm,
    uint32_t bn,
    uint32_t k_chunk_tiles,
    bool transpose_b,
    uint32_t cb_a,
    uint32_t cb_b,
    uint32_t cb_out>
ALWI void dest_resident_block(uint32_t num_k_chunks, uint32_t last_k_chunk_tiles) {
    constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
    constexpr uint32_t b_window_tiles = k_chunk_tiles * bn;
    constexpr uint32_t block_tiles = bm * bn;
    reconfig_data_format(cb_b, cb_a);  // matmul: SrcA <- in1 (B), SrcB <- in0 (A)
    pack_reconfig_data_format(cb_out);
    PACK((llk_pack_reconfig_l1_acc(0)));
    ckernel::matmul_block_init(cb_a, cb_b, transpose_b, bn, bm, k_chunk_tiles);
    tile_regs_acquire();
    for (uint32_t w = 0; w < num_k_chunks; ++w) {
        const uint32_t k_width = (w == num_k_chunks - 1) ? last_k_chunk_tiles : k_chunk_tiles;
        cb_wait_front(cb_a, a_window_tiles);
        cb_wait_front(cb_b, b_window_tiles);
        uint32_t in0_index = 0;
        uint32_t in1_index = 0;
        for (uint32_t k = 0; k < k_width; ++k) {
            ckernel::matmul_block(cb_a, cb_b, in0_index, in1_index, 0, transpose_b, bn, bm, k_chunk_tiles);
            ++in0_index;
            in1_index += bn;
        }
        cb_pop_front(cb_a, a_window_tiles);
        cb_pop_front(cb_b, b_window_tiles);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, block_tiles);
    tile_regs_wait();
    for (uint32_t t = 0; t < block_tiles; ++t) {
        pack_tile(t, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, block_tiles);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(0);
    constexpr uint32_t in1_num_subblocks = get_compile_time_arg_val(1);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(2);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(3);
    constexpr uint32_t k_chunk_tiles = get_compile_time_arg_val(4);
    constexpr bool transpose_b = get_compile_time_arg_val(5) != 0;
    // CB ids: single source of truth is the host (aten_mm_program_descriptor.py, CB_*).
    constexpr uint32_t cb_a_chunk = get_compile_time_arg_val(6);
    constexpr uint32_t cb_b_chunk = get_compile_time_arg_val(7);
    constexpr uint32_t cb_partial_acc = get_compile_time_arg_val(8);
    constexpr uint32_t cb_out_block = get_compile_time_arg_val(9);
    // transpose_a without the A multicast: A arrives as stored (k, m) tiles in cb_a_stored (alias of cb_a_chunk) and is
    // transposed per window (transpose_a_window).
    constexpr bool transpose_a = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t cb_a_stored = get_compile_time_arg_val(11);
    // Split-K (Refinement 5): K slices per block (1: no split) and the root's gather CB.
    constexpr uint32_t num_k_slices = get_compile_time_arg_val(12);
    constexpr uint32_t cb_partial_gather = get_compile_time_arg_val(13);
    // transpose_a with the A multicast: the injector transposes each of the panel's a_mcast_slices slices once.
    constexpr bool transpose_a_slice = get_compile_time_arg_val(14) != 0;
    constexpr uint32_t a_mcast_slices = get_compile_time_arg_val(15);
    constexpr uint32_t cb_a_token = get_compile_time_arg_val(16);

    constexpr uint32_t bm = in0_num_subblocks * out_subblock_h;
    constexpr uint32_t bn = in1_num_subblocks * out_subblock_w;
    constexpr uint32_t block_tiles = bm * bn;

    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(0);
    // The core's K range in windows of k_chunk_tiles (per core: a shorter last split-K slice differs).
    const uint32_t num_k_chunks = get_arg_val<uint32_t>(1);
    const uint32_t last_k_chunk_tiles = get_arg_val<uint32_t>(2);
    [[maybe_unused]] const uint32_t k_slice_role = get_arg_val<uint32_t>(3);  // K_SLICE_* (aten_mm_split_k.hpp)

    // transpose_a_window rides matmul_block's K-window hooks; the helper restores matmul state after it.
    using PreKBlock =
        std::conditional_t<transpose_a, TransposeAWindow<cb_a_stored, cb_a_chunk, bm, k_chunk_tiles>, ckl::NoPreKBlock>;
    using PostKBlock =
        std::conditional_t<transpose_a, ReleaseAStoredWindow<cb_a_stored, bm * k_chunk_tiles>, ckl::NoPostKBlock>;
    constexpr auto init_mode =
        transpose_a ? ckl::matmul_config::InitMode::ShortAfterPreKBlock : ckl::matmul_config::InitMode::Short;
    const PreKBlock pre_k_block = make_pre_k_block<transpose_a, PreKBlock>(num_k_chunks, last_k_chunk_tiles);

    // Matmul maps in0 -> SrcB and in1 -> SrcA: boot once with SrcOrder::Reverse.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_chunk, cb_b_chunk, cb_partial_acc);

    // ---- transpose_a_slice (A multicast injector, bfloat16 transpose_a): every panel slice transposed in place before
    // its multicast; the matmul below then reads logical tiles, like every receiver ----
    if constexpr (transpose_a_slice) {
        const bool a_injector = get_arg_val<uint32_t>(6) != 0;  // this core is its group's A injector
        if (a_injector) {
            MaybeDeviceZoneScope("compute_a_slice_transpose");  // includes waiting for each slice's reads
            constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
            constexpr uint32_t batch_tiles = ckl::DEST_AUTO_LIMIT;
            reconfig_data_format_srca(cb_a_stored);
            pack_reconfig_data_format(cb_a_stored);
            PACK((llk_pack_reconfig_l1_acc(0)));
            transpose_init(cb_a_stored);
            for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                // Slice = windows [slice * nk / S, (slice + 1) * nk / S), as the writer cuts them (empty: skipped).
                const uint32_t t0 = aten_mm::a_slice_first_window<a_mcast_slices>(slice, num_k_chunks) * a_window_tiles;
                const uint32_t t1 =
                    aten_mm::a_slice_first_window<a_mcast_slices>(slice + 1, num_k_chunks) * a_window_tiles;
                if (t0 == t1) {
                    continue;
                }
                // The writer pushed the alias up to the slice's end (its front stays at the panel base).
                cb_wait_front(cb_a_stored, t1);
                for (uint32_t t = t0; t < t1; t += batch_tiles) {
                    const uint32_t n = (t1 - t) < batch_tiles ? (t1 - t) : batch_tiles;
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < n; ++i) {
                        transpose_tile(cb_a_stored, t + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < n; ++i) {
                        pack_tile</*out_of_order_output=*/true>(i, cb_a_stored, t + i);  // back into its own slot
                    }
                    tile_regs_release();
                }
                cb_reserve_back(cb_a_token, 1);
                cb_push_back(cb_a_token, 1);
            }
        }
    }

    CircularBuffer a_buf(cb_a_chunk), b_buf(cb_b_chunk), partial_buf(cb_partial_acc), out_buf(cb_out_block);
    DataflowBuffer partial_dfb(cb_partial_acc), out_dfb(cb_out_block);

    const auto shape = ckl::MatmulBlockShape::of(
        in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, k_chunk_tiles, num_k_chunks);

    // dest_resident_block: an unsplit block that is one matmul sub-block, without the per-window transpose hook (it
    // needs DEST between windows). A split-K slice keeps its fp32 partial (its root combines fp32 partials).
    constexpr bool dest_resident =
        num_k_slices == 1 && in0_num_subblocks == 1 && in1_num_subblocks == 1 && !transpose_a;
    for (uint32_t block = 0; block < num_blocks_this_core; ++block) {
        if constexpr (dest_resident) {
            MaybeDeviceZoneScope("compute_matmul_block");  // occupancy: includes the per-window A / B waits
            dest_resident_block<bm, bn, k_chunk_tiles, transpose_b, cb_a_chunk, cb_b_chunk, cb_out_block>(
                num_k_chunks, last_k_chunk_tiles);
            continue;
        }
        // ---- matmul_accumulate_block: whole K range, fp32 partial resident in cb_partial_acc ----
        partial_buf.reserve_back(block_tiles);
        {
            // Stage zone (permanent): occupancy — includes the helper's per-window cb_wait_front on A / B (unpack
            // thread).
            MaybeDeviceZoneScope("compute_matmul_block");
            ckl::matmul_block<
                transpose_b,
                /*packer_l1_acc=*/true,
                ckl::LastBlockTarget::Interm,
                ckl::OutputCBLayout::TileRowMajor,
                init_mode,
                ckl::InputPolicy::WaitAndPopPerKBlock,
                ckl::InputPolicy::WaitAndPopPerKBlock,
                ckl::NoPostCompute,
                PreKBlock,
                PostKBlock,
                /*untilize_block_ct_dim=*/0,
                LastKChunkInnerDim,
                ckl::NoIn0Source,
                ckl::NoIn1BaseOffset,
                /*caller_owns_pack_target=*/true>(
                a_buf,
                b_buf,
                out_buf,  // format placeholder only: under Interm every pack targets cb_partial_acc
                partial_buf,
                shape,
                {},
                pre_k_block,
                /*in1_per_core_w=*/bn,
                /*out_row_width=*/bn,
                PostKBlock{},
                LastKChunkInnerDim{num_k_chunks, last_k_chunk_tiles});
        }

        if constexpr (num_k_slices > 1) {
            // ---- combine_block (split-K root): fold the Gk - 1 peers' fp32 partials onto this core's, in place ----
            // cb_partial_acc is still reserved (caller-owned pack target): each gathered tile (g, t) is reloaded
            // losslessly (UnpackToDestFp32) and packer-L1-accumulated onto tile t of the partial (row stride 0), so
            // the sum stays fp32 and the block packs nothing extra. Slots in peer order: a fixed summation order.
            if (k_slice_role == K_SLICE_ROOT) {
                MaybeDeviceZoneScope("compute_combine");  // includes waiting for the gathered partials
                DataflowBuffer gather_dfb(cb_partial_gather);
                ckl::eltwise_chain(
                    ckl::IterationShape::grid(num_k_slices - 1, block_tiles),
                    ckl::CopyTile<ckl::input(
                        cb_partial_gather,
                        ckl::WaitPolicy::Upfront,
                        ckl::PopPolicy::AtEnd,
                        ckl::InputTileMapping::Block)>{gather_dfb},
                    ckl::PackTile<ckl::output(
                        cb_partial_acc,
                        ckl::ReservePolicy::None,
                        ckl::PushPolicy::None,
                        ckl::DataFormatReconfig::Enabled,
                        ckl::TileAddressing::Strided,
                        ckl::DestAccumulation::Disabled,
                        ckl::L1Accumulation::AddToExisting)>{partial_dfb, ckl::StridedTileRange{0, 0}});
            }
        }
        partial_buf.push_back(block_tiles);
        // The helper leaves packer L1 accumulation enabled after a multi-window block.
        PACK((llk_pack_reconfig_l1_acc(0)));

        if constexpr (num_k_slices > 1) {
            if (k_slice_role == K_SLICE_PEER) {
                continue;  // the writer hands the fp32 partial to the block's root (send_partial)
            }
        }

        // ---- downcast_block: fp32 partial -> output dtype (the single rounding) ----
        MaybeDeviceZoneScope("compute_downcast");
        ckl::copy<
            ckl::input(cb_partial_acc, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
            ckl::output(cb_out_block, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>(
            ckl::IterationShape::tiles(block_tiles).block_size(block_tiles), partial_dfb, out_dfb);
    }
}
