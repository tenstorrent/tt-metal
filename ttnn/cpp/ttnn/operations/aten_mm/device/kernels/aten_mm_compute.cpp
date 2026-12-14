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
//   kmajor_last_window_block (LAST_WINDOW_EPILOGUE: the K-streamed map's single-wave blocks of 20 tiles or more)
//                            replaces the two stages above: window 0 seeds DEST with the row bias, the middle windows
//                            packer-L1-accumulate the fp32 partial, and the last window reloads it losslessly, adds its
//                            products and the residual and packs the output (activation, single rounding), so the
//                            output rows leave during the last window instead of after it.
//
//   combine_block            (split-K root only, regime bf16_splitk_combine, Refinement 5) between the two above:
//                            the reader pushes the Gk - 1 peers' fp32 partials (cb_partial_gather) once they have all
//                            landed; each is reloaded losslessly (UnpackToDestFp32) and packer-L1-accumulated onto the
//                            still-reserved cb_partial_acc (pack into the destination: no extra CB, the sum never
//                            leaves fp32), so downcast_block is unchanged. A split-K peer stops after
//                            matmul_accumulate_block: its writer is cb_partial_acc's consumer and sends the partial
//                            to the root.
//
//   row bias (Refinement 7, has_bias): added to the fp32 sum once per block this core finishes, before the single
//                            rounding — dest_resident_block: DEST is preloaded with the row-broadcast bias before the
//                            first K window (exact: bf16 bias in SrcB, fp32 DEST) and the tile products accumulate on
//                            it; bias_downcast_block (every other unsplit block, the split-K root after combine_block):
//                            the downcast copy is replaced by compute_kernel_lib::add_bias_bcast_rows (FPU: partial
//                            via SrcA + bias row broadcast from SrcB -> DEST -> one pack), or, with the parked knob
//                            BIAS_DOWNCAST_EXACT, by bias_downcast_exact (partial reloaded losslessly, SFPU fp32 add).
//                            panel_rows_block: each sub-block's DEST is preloaded the same way (panel_rows_epi_chunk),
//                            so its biased sum packs straight to the output dtype (no fp32 partial, no bias pass).
//                            A split-K peer never adds it (its partial is not the block's sum).
//
//   residual (has_residual): an output-shaped bfloat16 tensor added to the fp32 sum (with the bias) before the
//                            activation and the single rounding. The writer reads it in epilogue chunks (out_subblock_h
//                            tile rows x up to epi_chunk_tiles / out_subblock_h columns, one ring slot each) in the
//                            order compute consumes them: dest_resident_block and panel_rows_epi_chunk seed DEST with
//                            the chunk (epi_seed_dest: residual, or residual + bias row in one FPU add) before the tile
//                            products; the K-major stages add it in epi_downcast_block instead of the downcast copy.
//
//   panel_rows_block         (the 2D map's row-sliced panels, Refinement 7b; replaces the K-major stages above unless
//                            dest_resident_block applies) both K-panels are resident and whole-K (one window), and the
//                            A panel arrives in row slices (a_slice_unit_rows rows each). Per A slice, one
//                            compute_kernel_lib::matmul_block call over its rows x bn with the whole K in DEST (fp32,
//                            num_k_blocks = 1): packed straight to the output dtype (the single rounding); with a row
//                            bias, the products accumulate onto DEST preloaded with it (panel_rows_epi_chunk, up to
//                            DEST_AUTO_LIMIT / out_subblock_h columns a sub-block; BGE-M3 / ViT-Base / Whisper's
//                            biased single-window projections 2-6% faster than the former fp32 chunk and its
//                            add_bias_bcast_rows pass). B is waited once and kept (WaitAndRetainOnLastBlock) for every
//                            chunk, popped after the block. So compute starts on the first A rows instead of after the
//                            whole panel, and the writer drains each finished chunk while the next one computes (the
//                            store overlaps the rest of the block instead of following it). No fp32 partial
//                            accumulation, no downcast.
//                            Streamed rows (Refinement 7c, a_stream_slice_rows > 0): the same per-slice call over the
//                            reader's ring of row slices (ceil(bm / slice rows) of them, the last one shorter), each
//                            popped before its slot is refilled; the output is a ring the writer drains. (The
//                            K-streamed 2D map uses the K-major stages above: matmul_accumulate_block + downcast_block
//                            per block.)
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
//   * epi_seed_dest (dest_resident_block's and panel_rows_epi_chunk's bias / residual preload): unary_bcast<ROW>,
//     copy_tile or add_tiles_bcast_rows into the DEST the matmul then accumulates into. The kernel_lib chain elements
//     own their own acquire / pack, so they cannot seed that DEST.
//   * epi_downcast_block: add_tiles / add_tiles_bcast_rows / add_reuse_dest_tiles + pack_subblock_row_strided per
//     chunk. add_bias_bcast_rows inits its add once per call, so its PostBiasFn cannot run another unpack (the
//     residual) between sub-blocks; the eltwise chain has no strided row-group pack.
//   * panel_rows_epi_chunk: matmul_block_init / matmul_block / tile_regs_* / pack_subblock_row_strided per sub-block:
//     compute_kernel_lib::matmul_block has no hook between a sub-block's DEST acquire and its first tile products
//     (PreKBlockFn runs once per K block before the sub-block loop, PostComputeFn after the products). Gap: a
//     per-sub-block pre-compute hook (DEST acquired, before the products; the helper re-inits the matmul after it).
//   * bias_downcast_exact (parked knob only): copy_tile + sfpu_add_bcast_row + pack_tile<out_of_order>. No helper adds
//     a row-broadcast operand to an fp32 DEST value without passing that value through the 19-bit SrcA (the bias
//     helper and the eltwise chain's BinaryFpu / DestReuseBinary all do). Measured +6% on SDXL (4096,640)@w(640,640)^T
//     and (1024)^3 against the helper, so the helper path is the default.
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
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/bias_add_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/sfpu_activation_helpers.hpp"
#include "aten_mm_split_k.hpp"
#include "aten_mm_args.hpp"
#include "aten_mm_sfpu.hpp"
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

// The output's activation (compute_ct::ACTIVATION): the SFPU ones run on the packer thread right before each final
// output pack (compute_kernel_lib::apply_activation_from_pack, in place of tile_regs_wait); relu is the packer's own
// (no SFPU). Never on an fp32 partial. The output is bfloat16, so the gelu forms are the LLK's bfloat16-result bodies
// (within 1 bfloat16 ULP of torch: gelu's piecewise CDF instead of its float32 16/16 rational erf, gelu tanh's fast
// form): the pack-thread SFPU does not overlap the matmul, so its instruction count is the epilogue's cost.
template <uint32_t activation>
using OutActivation = std::conditional_t<
    activation == 1,
    ckl::GeluActivation</*Fast=*/0, /*Bf16Result=*/1>,
    std::conditional_t<
        activation == 2,
        ckl::ActivationOp<KernelActivation::GELU_TANH, /*fast=*/1>,
        std::conditional_t<activation == 3, ckl::SiluActivation, ckl::NoneActivation>>>;

// gelu (activation 1): aten_unary's bfloat16 body (aten_mm_sfpu.hpp), about half the SFPU cost of the LLK's bfloat16
// body (ViT-Base fc1 (1970, 768) @ (768, 3072) with gelu 148.7 -> 120.4 us, the product alone 88.1; the float32 body
// 168.1), on every pack of this kernel: the kernel_lib helpers that would pack a gelu output (matmul_block, the bias
// downcast) are routed around (panel_rows_epi_chunk, epi_downcast_block), as they reach only the LLK's bodies.
constexpr bool GELU_OWN_BODY = true;

template <uint32_t activation>
ALWI void out_activation_init() {
    using Act = OutActivation<activation>;
    if constexpr (activation == 1 && GELU_OWN_BODY) {
        aten_mm::gelu_bf16_init_pack();
    } else {
        ckl::ActivationInitHelper<Act::activation, Act::param0, Act::param1>::init();
    }
}

template <uint32_t activation>
ALWI void out_activation_wait(uint32_t num_tiles) {
    using Act = OutActivation<activation>;
    if constexpr (activation == 1 && GELU_OWN_BODY) {
        aten_mm::gelu_bf16_from_pack(num_tiles);
    } else if constexpr (Act::activation != KernelActivation::NONE) {
        ckl::apply_activation_from_pack<Act::activation, Act::param0, Act::param1, Act::param2>(num_tiles);
    } else {
        tile_regs_wait();
    }
}

template <uint32_t activation>
ALWI void out_relu(bool on) {
    if constexpr (activation == 4) {
        PACK((llk_pack_relu_config(on ? ReluConfig::zero() : ReluConfig::none())));
    }
}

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

// epi_seed_dest: the epilogue's DEST seed for one chunk of h x w output tiles (DEST tile r * w + c), before the
// matmul's tile products accumulate onto it: the row-broadcast bias (bias columns c0 + c: FPU datacopy B2D, row
// broadcast), the residual chunk (the writer's ring slot, tile r * w + c: FPU datacopy A2D), or their sum (one FPU add:
// the residual in SrcA, the bias row broadcast from SrcB). The bias and the residual are bfloat16, exact in SrcA / SrcB
// and in fp32 DEST, so the output still rounds once. The residual slot is popped once its tiles are in DEST.
// `cb_srcb_prev`: the CB SrcB was last configured for (the bias-only seed reconfigures from it).
template <
    bool has_bias,
    uint32_t cb_bias,
    bool has_residual,
    uint32_t cb_residual,
    uint32_t epi_chunk_tiles,
    uint32_t cb_srcb_prev>
ALWI void epi_seed_dest(uint32_t h, uint32_t w, uint32_t c0) {
    if constexpr (has_residual) {
        cb_wait_front(cb_residual, epi_chunk_tiles);
        if constexpr (has_bias) {
            reconfig_data_format(cb_residual, cb_bias);
            add_bcast_rows_init(cb_residual, cb_bias);
            for (uint32_t r = 0; r < h; ++r) {
                for (uint32_t c = 0; c < w; ++c) {
                    add_tiles_bcast_rows(cb_residual, cb_bias, (r * w) + c, c0 + c, (r * w) + c);
                }
            }
        } else {
            reconfig_data_format_srca(cb_residual);
            copy_init(cb_residual);
            for (uint32_t i = 0; i < h * w; ++i) {
                copy_tile(cb_residual, i, i);
            }
        }
        cb_pop_front(cb_residual, epi_chunk_tiles);
    } else if constexpr (has_bias) {
        reconfig_data_format_srcb(cb_srcb_prev, cb_bias);
        unary_bcast_init<BroadcastType::ROW>(cb_bias);
        for (uint32_t r = 0; r < h; ++r) {
            for (uint32_t c = 0; c < w; ++c) {
                unary_bcast<BroadcastType::ROW>(cb_bias, c0 + c, (r * w) + c);
            }
        }
        unary_bcast_uninit<BroadcastType::ROW>(cb_bias);
    }
}

// epi_downcast_block (K-major stages with a residual, or with a bias and this kernel's own gelu body): the block's fp32
// partial (cb_partial, TileRowMajor) plus the residual and / or the row bias, packed once to the output dtype after the
// activation. Epilogue chunks in the writer's order: per tile row group of h = out_subblock_h rows, the bn columns in
// balanced groups of at most epi_chunk_tiles / h (the residual ring's slots). Per chunk, one FPU add into DEST:
// partial (SrcA) + residual (SrcB), or partial (SrcA) + bias row (SrcB, row broadcast), then with both + residual (DEST
// reused as SrcA). The partial passes the 19-bit SrcA like add_bias_bcast_rows' (the bias downcast's precision). The
// output row group is reserved / pushed whole and each chunk packed at its row-major slots.
template <
    uint32_t bm,
    uint32_t bn,
    uint32_t h,
    uint32_t epi_chunk_tiles,
    uint32_t cb_partial,
    bool has_residual,
    uint32_t cb_residual,
    bool has_bias,
    uint32_t cb_bias,
    uint32_t cb_out,
    uint32_t activation>
ALWI void epi_downcast_block() {
    static_assert(has_residual || has_bias, "aten_mm: the epilogue downcast adds a residual or a bias");
    constexpr uint32_t w_max = epi_chunk_tiles / h;
    static_assert(w_max >= 1, "aten_mm: an epilogue chunk row fits DEST");
    constexpr uint32_t groups = (bn + w_max - 1) / w_max;
    constexpr uint32_t row_group_tiles = h * bn;
    cb_wait_front(cb_partial, bm * bn);  // compute -> compute: the block was pushed in one go
    pack_reconfig_data_format(cb_out);
    if constexpr (!has_bias) {
        reconfig_data_format(cb_partial, cb_residual);
        add_init(cb_partial, cb_residual);
    }
    if constexpr (has_bias && !has_residual) {
        reconfig_data_format(cb_partial, cb_bias);
        add_bcast_rows_init(cb_partial, cb_bias);
    }
    for (uint32_t rg = 0; rg < bm / h; ++rg) {
        cb_reserve_back(cb_out, row_group_tiles);
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t c0 = g * bn / groups;
            const uint32_t w = ((g + 1) * bn / groups) - c0;
            if constexpr (has_residual) {
                cb_wait_front(cb_residual, epi_chunk_tiles);
            }
            tile_regs_acquire();
            if constexpr (has_bias) {
                if constexpr (has_residual) {
                    reconfig_data_format(cb_partial, cb_bias);
                    add_bcast_rows_init(cb_partial, cb_bias);
                }
                for (uint32_t r = 0; r < h; ++r) {
                    for (uint32_t c = 0; c < w; ++c) {
                        add_tiles_bcast_rows(cb_partial, cb_bias, ((rg * h + r) * bn) + c0 + c, c0 + c, (r * w) + c);
                    }
                }
                if constexpr (has_residual) {
                    reconfig_data_format_srcb(cb_bias, cb_residual);
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_residual);
                    for (uint32_t i = 0; i < h * w; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_residual, i, i);
                    }
                }
            } else {
                for (uint32_t r = 0; r < h; ++r) {
                    for (uint32_t c = 0; c < w; ++c) {
                        add_tiles(cb_partial, cb_residual, ((rg * h + r) * bn) + c0 + c, (r * w) + c, (r * w) + c);
                    }
                }
            }
            tile_regs_commit();
            out_activation_wait<activation>(h * w);
            ckl::pack_subblock_row_strided(0, cb_out, c0, bn, h, w);
            tile_regs_release();
            if constexpr (has_residual) {
                cb_pop_front(cb_residual, epi_chunk_tiles);
            }
        }
        cb_push_back(cb_out, row_group_tiles);
    }
    cb_pop_front(cb_partial, bm * bn);
}

// dest_resident_block: see the header. DEST holds the block row-major (r * bn + c), the TileRowMajor output order.
// Precision: the whole K range accumulates in fp32 DEST (FPU adds) instead of per-window DEST sums packer-added into an
// fp32 L1 partial; rounded once to the output dtype as before (not bit-identical on multi-window blocks).
// Row bias (has_bias): before the first K window, DEST tile (r, c) is preloaded with row 0 of bias tile c broadcast
// over its 32 rows (FPU datacopy B2D, row broadcast: the bf16 bias is exact in SrcB and in fp32 DEST), so every tile
// product accumulates onto the bias in fp32 and the block packs the biased sum once — the single rounding to the output
// dtype. The bias rows 1..31 of a 1-D bias tile are never read. Tiles are waited at the block's start and popped after
// its pack.
template <
    uint32_t bm,
    uint32_t bn,
    uint32_t k_chunk_tiles,
    bool transpose_b,
    uint32_t cb_a,
    uint32_t cb_b,
    uint32_t cb_out,
    bool has_bias,
    uint32_t cb_bias,
    uint32_t activation,
    bool has_residual,
    uint32_t cb_residual,
    uint32_t epi_chunk_tiles>
ALWI void dest_resident_block(uint32_t num_k_chunks, uint32_t last_k_chunk_tiles) {
    constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
    constexpr uint32_t b_window_tiles = k_chunk_tiles * bn;
    constexpr uint32_t block_tiles = bm * bn;
    tile_regs_acquire();
    if constexpr (has_bias) {
        cb_wait_front(cb_bias, bn);
    }
    // The block is one epilogue chunk (bm = out_subblock_h rows, bn columns): DEST seeded with its bias / residual.
    epi_seed_dest<has_bias, cb_bias, has_residual, cb_residual, epi_chunk_tiles, cb_a>(bm, bn, 0);
    reconfig_data_format(cb_b, cb_a);  // matmul: SrcA <- in1 (B), SrcB <- in0 (A)
    pack_reconfig_data_format(cb_out);
    PACK((llk_pack_reconfig_l1_acc(0)));
    ckernel::matmul_block_init(cb_a, cb_b, transpose_b, bn, bm, k_chunk_tiles);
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
    out_relu<activation>(true);
    out_activation_wait<activation>(block_tiles);
    for (uint32_t t = 0; t < block_tiles; ++t) {
        pack_tile(t, cb_out);
    }
    tile_regs_release();
    out_relu<activation>(false);
    cb_push_back(cb_out, block_tiles);
    if constexpr (has_bias) {
        cb_pop_front(cb_bias, bn);
    }
}

// bias_downcast_block (row bias, exact variant): the fp32 partial is reloaded losslessly into DEST (UnpackToDestFp32),
// bias tile c staged next to it (bf16 -> fp32, exact), the SFPU adds row 0 of the bias tile to every row in fp32
// (sfpu_add_bcast_row), and the biased sum is packed once to the output dtype. DEST holds pairs (partial, bias); the
// output row is reserved / pushed whole (the writer drains rows) and packed at its slots.
// `rows`: the partial's tile rows (the block's bm, or one row chunk of the 2D map's panel_rows_block).
template <uint32_t bn, uint32_t cb_partial, uint32_t cb_bias, uint32_t cb_out>
ALWI void bias_downcast_exact(uint32_t rows) {
    constexpr uint32_t pairs = ckl::DEST_AUTO_LIMIT / 2;
    static_assert(pairs >= 1, "a partial and its bias tile per DEST pair");
    cb_wait_front(cb_partial, rows * bn);  // compute -> compute: the rows were pushed before this call
    pack_reconfig_data_format(cb_out);
    sfpu_add_bcast_row_init();
    uint32_t srca_cb = cb_partial;
    for (uint32_t r = 0; r < rows; ++r) {
        cb_reserve_back(cb_out, bn);
        for (uint32_t c0 = 0; c0 < bn; c0 += pairs) {
            const uint32_t n = (bn - c0) < pairs ? (bn - c0) : pairs;
            tile_regs_acquire();
            reconfig_data_format_srca(srca_cb, cb_bias);
            copy_init(cb_bias);
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb_bias, c0 + j, 2 * j + 1);
            }
            reconfig_data_format_srca(cb_bias, cb_partial);
            copy_init(cb_partial);
            srca_cb = cb_partial;
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb_partial, r * bn + c0 + j, 2 * j);
            }
            for (uint32_t j = 0; j < n; ++j) {
                sfpu_add_bcast_row(2 * j, 2 * j + 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile</*out_of_order_output=*/true>(2 * j, cb_out, c0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, bn);
    }
    cb_pop_front(cb_partial, rows * bn);
}

// panel_rows_epi_chunk: one A row slice (chunk_subblocks sub-block rows x the whole K) of panel_rows_block with a row
// bias and / or a residual. Per sub-block, DEST is seeded with them (epi_seed_dest: exact bf16 values in fp32 DEST)
// before the whole K's tile products accumulate onto it, and the sum is packed once, straight to the output dtype at
// its row-major slots: no fp32 partial, no add_bias_bcast_rows pass. A sub-block is out_subblock_h rows by up to
// epi_chunk_tiles (= DEST_AUTO_LIMIT) / out_subblock_h columns, bn split evenly (ragged widths: each preload is
// followed by the matmul init anyway, which takes the sub-block's width): the residual's epilogue chunk. The B panel
// stays waited (the caller pops it after the block); the A slice is popped at the end.
template <
    uint32_t bn,
    uint32_t out_subblock_h,
    uint32_t k_chunk_tiles,
    bool transpose_b,
    uint32_t cb_a,
    uint32_t cb_b,
    bool has_bias,
    uint32_t cb_bias,
    uint32_t cb_out,
    uint32_t activation,
    bool has_residual,
    uint32_t cb_residual,
    uint32_t epi_chunk_tiles>
ALWI void panel_rows_epi_chunk(uint32_t chunk_subblocks) {
    constexpr uint32_t h = out_subblock_h;
    constexpr uint32_t w_max = epi_chunk_tiles / h;
    static_assert(w_max >= 1, "aten_mm: a sub-block row fits DEST");
    constexpr uint32_t groups = (bn + w_max - 1) / w_max;
    constexpr uint32_t row_group_tiles = h * bn;
    constexpr uint32_t in0_subblock_tiles = h * k_chunk_tiles;
    const uint32_t a_tiles = chunk_subblocks * in0_subblock_tiles;
    cb_wait_front(cb_a, a_tiles);
    cb_wait_front(cb_b, k_chunk_tiles * bn);
    pack_reconfig_data_format(cb_out);
    PACK((llk_pack_reconfig_l1_acc(0)));
    for (uint32_t s = 0; s < chunk_subblocks; ++s) {
        cb_reserve_back(cb_out, row_group_tiles);
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t c0 = g * bn / groups;
            const uint32_t w = ((g + 1) * bn / groups) - c0;
            tile_regs_acquire();
            epi_seed_dest<has_bias, cb_bias, has_residual, cb_residual, epi_chunk_tiles, cb_a>(h, w, c0);
            reconfig_data_format(cb_b, cb_a);  // matmul: SrcA <- in1 (B), SrcB <- in0 (A)
            ckernel::matmul_block_init(cb_a, cb_b, transpose_b, w, h, k_chunk_tiles);
            uint32_t in0_index = s * in0_subblock_tiles;
            uint32_t in1_index = c0;
            for (uint32_t k = 0; k < k_chunk_tiles; ++k) {
                ckernel::matmul_block(cb_a, cb_b, in0_index, in1_index, 0, transpose_b, w, h, k_chunk_tiles);
                ++in0_index;
                in1_index += bn;
            }
            tile_regs_commit();
            out_activation_wait<activation>(h * w);
            ckl::pack_subblock_row_strided(0, cb_out, c0, bn, h, w);
            tile_regs_release();
        }
        cb_push_back(cb_out, row_group_tiles);
    }
    cb_pop_front(cb_a, a_tiles);
}

// kmajor_last_window_block (K-major blocks, LAST_WINDOW_EPILOGUE): matmul_accumulate_block and the downcast stages in
// one pass whose last K window packs the output. Sub-blocks are the epilogue's chunks (out_subblock_h rows x up to
// epi_chunk_tiles / out_subblock_h columns, bn split evenly: the order the writer's residual follows). Window 0 seeds
// each sub-block's DEST with the row bias (exact: bf16 in SrcB, fp32 DEST) and packs its sum to the fp32 partial
// (cb_partial, TileRowMajor); the middle windows packer-L1-accumulate onto it; the last window reloads it
// (UnpackToDestFp32: lossless; with a residual one FPU add of partial and residual, the partial through the 19-bit
// SrcA as in the epilogue downcast), adds its tile products and packs once to the output dtype after the activation.
// A single-window block seeds DEST with the residual (and bias) exactly. So the output rows leave during the last window
// instead of after it (their stores overlap its tile products; BGE-M3 4096 x 4096 x 1024 stored ~25 us after the last
// product before) and the separate downcast pass is gone. A single-window block seeds, multiplies and packs at once.
template <
    uint32_t bm,
    uint32_t bn,
    uint32_t out_subblock_h,
    uint32_t k_chunk_tiles,
    bool transpose_b,
    uint32_t cb_a,
    uint32_t cb_b,
    bool has_bias,
    uint32_t cb_bias,
    uint32_t cb_out,
    uint32_t activation,
    bool has_residual,
    uint32_t cb_residual,
    uint32_t epi_chunk_tiles,
    uint32_t cb_partial>
ALWI void kmajor_last_window_block(uint32_t num_k_chunks, uint32_t last_k_chunk_tiles) {
    constexpr uint32_t h = out_subblock_h;
    constexpr uint32_t w_max = epi_chunk_tiles / h;
    static_assert(w_max >= 1, "aten_mm: a sub-block row fits DEST");
    static_assert(bm % h == 0, "aten_mm: a block is whole sub-block rows");
    constexpr uint32_t groups = (bn + w_max - 1) / w_max;
    constexpr uint32_t row_group_tiles = h * bn;
    constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
    constexpr uint32_t b_window_tiles = k_chunk_tiles * bn;
    constexpr uint32_t block_tiles = bm * bn;
    if (num_k_chunks > 1) {
        cb_reserve_back(cb_partial, block_tiles);
    }
    if constexpr (has_bias) {
        cb_wait_front(cb_bias, bn);
    }
    for (uint32_t win = 0; win < num_k_chunks; ++win) {
        const bool first = win == 0;
        const bool last = win == num_k_chunks - 1;
        const uint32_t steps = last ? last_k_chunk_tiles : k_chunk_tiles;
        cb_wait_front(cb_a, a_window_tiles);
        cb_wait_front(cb_b, b_window_tiles);
        if (last) {
            if (!first) {
                // The partial is complete (packed by the earlier windows): hand it from the packer to the unpacker.
                cb_push_back(cb_partial, block_tiles);
                cb_wait_front(cb_partial, block_tiles);
            }
            pack_reconfig_data_format(cb_out);
            PACK((llk_pack_reconfig_l1_acc(0)));
            out_relu<activation>(true);
        } else {
            pack_reconfig_data_format(cb_partial);
            PACK((llk_pack_reconfig_l1_acc(first ? 0 : 1)));
            out_relu<activation>(false);
        }
        // A middle window only multiplies: the matmul state is set once per sub-block width (the seed / reload /
        // residual steps of the first and last windows reconfigure the unpacker and re-init it per sub-block).
        const bool reinit = first || last;
        uint32_t init_w = 0;
        for (uint32_t row = 0; row < bm; row += h) {
            if (last) {
                cb_reserve_back(cb_out, row_group_tiles);
            }
            for (uint32_t g = 0; g < groups; ++g) {
                const uint32_t c0 = g * bn / groups;
                const uint32_t w = ((g + 1) * bn / groups) - c0;
                tile_regs_acquire();
                if (first) {
                    if (last) {  // a single window: the residual (+ bias) seeds DEST exactly
                        epi_seed_dest<has_bias, cb_bias, has_residual, cb_residual, epi_chunk_tiles, cb_a>(h, w, c0);
                    } else {
                        epi_seed_dest<has_bias, cb_bias, /*has_residual=*/false, cb_residual, epi_chunk_tiles, cb_a>(
                            h, w, c0);
                    }
                } else if (last) {
                    if constexpr (has_residual) {
                        // The reloaded partial plus the residual in one FPU add before the tile products (partial
                        // in the 19-bit SrcA, the epilogue downcast's precision; residual exact in SrcB). Adding the
                        // residual after the products through SrcA (DEST_TO_SRCA) truncated the fp32 sum to SrcA's
                        // bfloat16 (B's format): 4096 x 4096 x 1024 + bias + residual max error 0.705 -> 0.281.
                        cb_wait_front(cb_residual, epi_chunk_tiles);
                        reconfig_data_format(cb_partial, cb_residual);
                        add_init(cb_partial, cb_residual);
                        for (uint32_t r = 0; r < h; ++r) {
                            for (uint32_t c = 0; c < w; ++c) {
                                add_tiles(cb_partial, cb_residual, ((row + r) * bn) + c0 + c, (r * w) + c, (r * w) + c);
                            }
                        }
                        cb_pop_front(cb_residual, epi_chunk_tiles);
                    } else {
                        reconfig_data_format_srca(cb_partial);
                        copy_init(cb_partial);
                        ckl::copy_subblock_row_strided(cb_partial, (row * bn) + c0, bn, h, w);
                    }
                }
                if (reinit || w != init_w) {
                    reconfig_data_format(cb_b, cb_a);  // matmul: SrcA <- in1 (B), SrcB <- in0 (A)
                    ckernel::matmul_block_init(cb_a, cb_b, transpose_b, w, h, k_chunk_tiles);
                    init_w = w;
                }
                uint32_t in0_index = row * k_chunk_tiles;  // A tile (r, k) at r * k_chunk_tiles + k
                uint32_t in1_index = c0;                   // B tile (k, c) at k * bn + c
                for (uint32_t k = 0; k < steps; ++k) {
                    ckernel::matmul_block(cb_a, cb_b, in0_index, in1_index, 0, transpose_b, w, h, k_chunk_tiles);
                    ++in0_index;
                    in1_index += bn;
                }
                tile_regs_commit();
                if (last) {
                    out_activation_wait<activation>(h * w);
                    ckl::pack_subblock_row_strided(0, cb_out, c0, bn, h, w);
                } else {
                    tile_regs_wait();
                    ckl::pack_subblock_row_strided(0, cb_partial, (row * bn) + c0, bn, h, w);
                }
                tile_regs_release();
            }
            if (last) {
                cb_push_back(cb_out, row_group_tiles);
            }
        }
        cb_pop_front(cb_a, a_window_tiles);
        cb_pop_front(cb_b, b_window_tiles);
    }
    if (num_k_chunks > 1) {
        cb_pop_front(cb_partial, block_tiles);
    }
    if constexpr (has_bias) {
        cb_pop_front(cb_bias, bn);
    }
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
    // Row bias (Refinement 7): its CB and how the downcast adds it (exact: SFPU fp32 add in DEST; else the FPU
    // add_bias_bcast_rows helper over the partial).
    constexpr bool has_bias = get_compile_time_arg_val(17) != 0;
    constexpr uint32_t cb_bias = get_compile_time_arg_val(18);
    constexpr bool bias_exact = get_compile_time_arg_val(19) != 0;
    // The A panel's slice unit (2D map, Refinement 7b): 0 = whole K windows; > 0 = this many rows of the whole-K window
    // (a multiple of out_subblock_h): panel_rows_block.
    constexpr uint32_t a_slice_unit_rows = get_compile_time_arg_val(20);
    // Streamed rows (2D map, Refinement 7c): rows per A slice of the reader's ring (a multiple of out_subblock_h; the
    // last slice may hold fewer); 0: the resident panel's a_mcast_slices slices.
    constexpr uint32_t a_stream_slice_rows = get_compile_time_arg_val(21);
    // The output's activation (0 none, 1 gelu, 2 gelu tanh form, 3 silu, 4 relu): on every final output pack.
    constexpr uint32_t activation = get_compile_time_arg_val(22);
    using Act = OutActivation<activation>;
    static_assert(activation == 0 || !bias_exact, "aten_mm: the parked exact bias downcast takes no activation");
    // The epilogue's residual (an output-shaped bfloat16 tensor): the writer pushes its tiles in epilogue chunks of
    // out_subblock_h rows x up to epi_chunk_tiles / out_subblock_h columns, one ring slot of epi_chunk_tiles pages
    // each; added to the product (and the bias) in fp32 before the activation and the single rounding.
    constexpr bool has_residual = get_compile_time_arg_val(aten_mm_args::compute_ct::HAS_RESIDUAL) != 0;
    constexpr uint32_t cb_residual = get_compile_time_arg_val(aten_mm_args::compute_ct::CB_RESIDUAL);
    constexpr uint32_t epi_chunk_tiles = get_compile_time_arg_val(aten_mm_args::compute_ct::EPI_CHUNK_TILES);
    // K-major blocks whose last K window packs the output (kmajor_last_window_block; the host's choice).
    constexpr bool last_window_epilogue = get_compile_time_arg_val(aten_mm_args::compute_ct::LAST_WINDOW_EPILOGUE) != 0;
    static_assert(epi_chunk_tiles == ckl::DEST_AUTO_LIMIT, "aten_mm: the host's epilogue chunk is DEST's capacity");
    static_assert(!has_residual || !bias_exact, "aten_mm: the parked exact bias downcast takes no residual");

    constexpr uint32_t bm = in0_num_subblocks * out_subblock_h;
    constexpr uint32_t bn = in1_num_subblocks * out_subblock_w;
    constexpr uint32_t block_tiles = bm * bn;

    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(aten_mm_args::compute_rt::NUM_BLOCKS);
    // The core's K range in windows of k_chunk_tiles (per core: a shorter last split-K slice differs).
    const uint32_t num_k_chunks = get_arg_val<uint32_t>(aten_mm_args::compute_rt::NUM_K_CHUNKS);
    const uint32_t last_k_chunk_tiles = get_arg_val<uint32_t>(aten_mm_args::compute_rt::LAST_K_CHUNK_TILES);
    [[maybe_unused]] const uint32_t k_slice_role =
        get_arg_val<uint32_t>(aten_mm_args::compute_rt::K_SLICE_ROLE);  // K_SLICE_* (aten_mm_split_k.hpp)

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
    // The SFPU activation's packer-thread state, once: nothing else in this kernel runs the SFPU.
    out_activation_init<activation>();

    // ---- transpose_a_slice (A multicast injector, bfloat16 transpose_a): every panel slice transposed in place before
    // its multicast; the matmul below then reads logical tiles, like every receiver ----
    if constexpr (transpose_a_slice) {
        const bool a_injector =
            get_arg_val<uint32_t>(aten_mm_args::compute_rt::A_INJECTOR) != 0;  // this core is its group's A injector
        if (a_injector) {
            MaybeDeviceZoneScope("compute_a_slice_transpose");  // includes waiting for each slice's reads
            // Slice = units [slice * units / S, (slice + 1) * units / S), as the writer cuts them (APanel; empty:
            // skipped): K windows, or a_slice_unit_rows rows of the whole-K window.
            constexpr uint32_t a_unit_tiles =
                a_slice_unit_rows != 0 ? a_slice_unit_rows * k_chunk_tiles : bm * k_chunk_tiles;
            const uint32_t a_units = a_slice_unit_rows != 0 ? bm / a_slice_unit_rows : num_k_chunks;
            constexpr uint32_t batch_tiles = ckl::DEST_AUTO_LIMIT;
            reconfig_data_format_srca(cb_a_stored);
            pack_reconfig_data_format(cb_a_stored);
            PACK((llk_pack_reconfig_l1_acc(0)));
            transpose_init(cb_a_stored);
            for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                const uint32_t t0 = aten_mm::a_slice_first_window<a_mcast_slices>(slice, a_units) * a_unit_tiles;
                const uint32_t t1 = aten_mm::a_slice_first_window<a_mcast_slices>(slice + 1, a_units) * a_unit_tiles;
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
    // panel_rows_block (2D map's row-sliced panels): one block per core. Resident panel: its a_mcast_slices slices of
    // whole sub-block rows (a_slice_first_window's cut). Streamed rows (Refinement 7c): ceil(bm / a_stream_slice_rows)
    // slices of a_stream_slice_rows rows (the last one shorter), each consumed (popped) before the reader reuses its
    // ring slot; the output rows go to the writer's ring as they are packed.
    constexpr bool streamed_rows = a_stream_slice_rows != 0;
    if constexpr (streamed_rows || (a_slice_unit_rows != 0 && !dest_resident)) {
        static_assert(a_slice_unit_rows % out_subblock_h == 0, "aten_mm: an A row slice is whole sub-block rows");
        static_assert(a_stream_slice_rows % out_subblock_h == 0, "aten_mm: a streamed slice is whole sub-block rows");
        MaybeDeviceZoneScope("compute_panel_rows_block");  // occupancy: includes waiting for each A slice
        out_relu<activation>(true);                        // every pack here is a final output
        [[maybe_unused]] CircularBuffer bias_buf(cb_bias);
        if constexpr (has_bias) {
            bias_buf.wait_front(bn);  // caller-owned bias lifecycle (helper contract), kept for every chunk
        }
        constexpr uint32_t a_units = bm / (a_slice_unit_rows != 0 ? a_slice_unit_rows : 1);
        constexpr uint32_t stream_units = a_stream_slice_rows / (a_slice_unit_rows != 0 ? a_slice_unit_rows : 1);
        constexpr uint32_t num_slices = streamed_rows ? (a_units + (stream_units != 0 ? stream_units : 1) - 1) /
                                                            (stream_units != 0 ? stream_units : 1)
                                                      : a_mcast_slices;
        for (uint32_t slice = 0; slice < num_slices; ++slice) {
            uint32_t u0, u1;
            if constexpr (streamed_rows) {
                u0 = slice * stream_units;
                u1 = (u0 + stream_units) < a_units ? (u0 + stream_units) : a_units;
            } else {
                u0 = aten_mm::a_slice_first_window<a_mcast_slices>(slice, a_units);
                u1 = aten_mm::a_slice_first_window<a_mcast_slices>(slice + 1, a_units);
            }
            if (u0 == u1) {
                continue;
            }
            const uint32_t chunk_subblocks = (u1 - u0) * a_slice_unit_rows / out_subblock_h;
            const auto chunk_shape = ckl::MatmulBlockShape::of(
                chunk_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, k_chunk_tiles, 1);
            if constexpr (has_bias || has_residual || (activation == 1 && GELU_OWN_BODY)) {
                // The bias / residual seed each sub-block's DEST: no fp32 partial, no separate epilogue pass (gelu
                // without them too: the matmul_block helper's pack would take the LLK's gelu body).
                panel_rows_epi_chunk<
                    bn,
                    out_subblock_h,
                    k_chunk_tiles,
                    transpose_b,
                    cb_a_chunk,
                    cb_b_chunk,
                    has_bias,
                    cb_bias,
                    cb_out_block,
                    activation,
                    has_residual,
                    cb_residual,
                    epi_chunk_tiles>(chunk_subblocks);
            } else {
                ckl::matmul_block<
                    transpose_b,
                    /*packer_l1_acc=*/false,
                    ckl::LastBlockTarget::Out,
                    ckl::OutputCBLayout::TileRowMajor,
                    ckl::matmul_config::InitMode::Short,
                    ckl::InputPolicy::WaitAndPopPerKBlock,
                    ckl::InputPolicy::WaitAndRetainOnLastBlock,
                    ckl::NoPostCompute,
                    ckl::NoPreKBlock,
                    ckl::NoPostKBlock,
                    /*untilize_block_ct_dim=*/0,
                    ckl::NoKBlockInnerDimFn,
                    ckl::NoIn0Source,
                    ckl::NoIn1BaseOffset,
                    /*caller_owns_pack_target=*/false,
                    Act>(
                    a_buf, b_buf, out_buf, out_buf, chunk_shape, {}, {}, /*in1_per_core_w=*/bn, /*out_row_width=*/bn);
            }
        }
        b_buf.pop_front(k_chunk_tiles * bn);  // the B panel, kept for every chunk
        if constexpr (has_bias) {
            bias_buf.pop_front(bn);
        }
        out_relu<activation>(false);
        return;
    }

#ifdef ATEN_MM_ABLATE_COMPUTE  // perf-only ablation: the K windows consumed, no math, the output pushed unfilled
    if constexpr (num_k_slices == 1) {
        for (uint32_t block = 0; block < num_blocks_this_core; ++block) {
            for (uint32_t w = 0; w < num_k_chunks; ++w) {
                cb_wait_front(cb_a_chunk, bm * k_chunk_tiles);
                cb_wait_front(cb_b_chunk, k_chunk_tiles * bn);
                cb_pop_front(cb_a_chunk, bm * k_chunk_tiles);
                cb_pop_front(cb_b_chunk, k_chunk_tiles * bn);
            }
            cb_reserve_back(cb_out_block, block_tiles);
            cb_push_back(cb_out_block, block_tiles);
        }
        return;
    }
#endif
    for (uint32_t block = 0; block < num_blocks_this_core; ++block) {
        if constexpr (dest_resident) {
            MaybeDeviceZoneScope("compute_matmul_block");  // occupancy: includes the per-window A / B waits
            dest_resident_block<
                bm,
                bn,
                k_chunk_tiles,
                transpose_b,
                cb_a_chunk,
                cb_b_chunk,
                cb_out_block,
                has_bias,
                cb_bias,
                activation,
                has_residual,
                cb_residual,
                epi_chunk_tiles>(num_k_chunks, last_k_chunk_tiles);
            continue;
        }
        if constexpr (last_window_epilogue) {
            static_assert(
                !last_window_epilogue || (num_k_slices == 1 && !transpose_a),
                "aten_mm: the last-window epilogue is the unsplit K-major path");  // (evaluated in every build)
            MaybeDeviceZoneScope("compute_matmul_block");  // occupancy: includes the per-window A / B waits
            kmajor_last_window_block<
                bm,
                bn,
                out_subblock_h,
                k_chunk_tiles,
                transpose_b,
                cb_a_chunk,
                cb_b_chunk,
                has_bias,
                cb_bias,
                cb_out_block,
                activation,
                has_residual,
                cb_residual,
                epi_chunk_tiles,
                cb_partial_acc>(num_k_chunks, last_k_chunk_tiles);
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
        if constexpr (has_residual || (has_bias && activation == 1 && GELU_OWN_BODY)) {
            // epi_downcast_block: the residual and / or the row bias join the fp32 sum here, chunk by chunk (a bias
            // with gelu too: add_bias_bcast_rows' pack would take the LLK's gelu body).
            [[maybe_unused]] CircularBuffer bias_buf(cb_bias);
            if constexpr (has_bias) {
                bias_buf.wait_front(bn);
            }
            out_relu<activation>(true);
            epi_downcast_block<
                bm,
                bn,
                out_subblock_h,
                epi_chunk_tiles,
                cb_partial_acc,
                has_residual,
                cb_residual,
                has_bias,
                cb_bias,
                cb_out_block,
                activation>();
            out_relu<activation>(false);
            if constexpr (has_bias) {
                bias_buf.pop_front(bn);
            }
            continue;
        }
        if constexpr (has_bias) {
            // bias_downcast_block: the row bias joins the fp32 sum here, once per block (on the split-K root after the
            // combine), before the single rounding to the output dtype.
            if constexpr (bias_exact) {
                CircularBuffer bias_buf(cb_bias);
                bias_buf.wait_front(bn);
                bias_downcast_exact<bn, cb_partial_acc, cb_bias, cb_out_block>(bm);
                bias_buf.pop_front(bn);
            } else {
                CircularBuffer bias_buf(cb_bias);
                bias_buf.wait_front(bn);  // caller-owned bias lifecycle (helper contract)
                out_relu<activation>(true);
                ckl::add_bias_bcast_rows<
                    ckl::BiasBroadcast::RowBroadcast,
                    ckl::OutputCBLayout::TileRowMajor,
                    ckl::bias_add_config::NoPostBias,
                    Act>(
                    partial_buf,
                    bias_buf,
                    out_buf,
                    ckl::BiasAddShape::of(in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, bn));
                out_relu<activation>(false);
                bias_buf.pop_front(bn);
            }
            continue;
        }
        if constexpr (activation != 0) {
            // activation_downcast_block: the fp32 partial reloaded losslessly (UnpackToDestFp32) in DEST batches, the
            // activation applied by the packer thread (or its relu), packed once to the output dtype.
            constexpr uint32_t batch = ckl::DEST_AUTO_LIMIT;
            cb_wait_front(cb_partial_acc, block_tiles);  // compute -> compute: the block was pushed in one go
            reconfig_data_format_srca(cb_partial_acc);
            pack_reconfig_data_format(cb_out_block);
            copy_init(cb_partial_acc);
            out_relu<activation>(true);
            for (uint32_t t0 = 0; t0 < block_tiles; t0 += batch) {
                const uint32_t n = (block_tiles - t0) < batch ? (block_tiles - t0) : batch;
                cb_reserve_back(cb_out_block, n);
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(cb_partial_acc, t0 + i, i);
                }
                tile_regs_commit();
                out_activation_wait<activation>(n);
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_out_block);
                }
                tile_regs_release();
                cb_push_back(cb_out_block, n);
            }
            out_relu<activation>(false);
            cb_pop_front(cb_partial_acc, block_tiles);
        } else {
            ckl::copy<
                ckl::input(
                    cb_partial_acc, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                ckl::output(cb_out_block, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>(
                ckl::IterationShape::tiles(block_tiles).block_size(block_tiles), partial_dfb, out_dfb);
        }
    }
}
