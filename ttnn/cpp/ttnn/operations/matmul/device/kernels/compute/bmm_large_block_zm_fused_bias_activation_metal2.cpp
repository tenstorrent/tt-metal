// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/matmul.h"
#ifdef ARCH_BLACKHOLE
#include "api/compute/experimental/matmul_specialized.h"
#endif
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"  // pack_init: Quasar re-programs the pack BFD on pack-output-operand switch (§7)
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/mod_div_lib.h"

#ifdef FUSE_BIAS
#include "api/compute/bcast.h"
#endif
#ifdef FUSE_BIAS_SFPU
#include "api/compute/experimental/sfpu_binary_bcast_pack.h"
#endif

#include "api/compute/eltwise_binary.h"
#include "experimental/kernel_args.h"
#if defined(SFPU_ACTIVATION) || defined(FUSE_BIAS_SFPU)
#include "bmm_fused_activation.hpp"
#endif

// This is the Metal 2.0 fork of bmm_large_block_zm_fused_bias_activation.cpp, which still sits
// beside it and still serves the matmul factories that have not been ported. Changes to either
// copy should be evaluated for the other until the last legacy consumer migrates and the legacy
// copy is retired.
//
// The binding and argument names below are this fork's interface: every factory that later ports
// onto it inherits them and cannot rename them.
//
// A third copy lives at
// tests/tt_metal/tt_metal/perf_microbenchmark/1_compute_mm/kernels/bmm_large_block_zm_fused_bias_activation_copy.cpp
// because tests/tt_metal cannot import ttnn. It tracks the legacy copy, not this one: it is driven
// by imperative Metal calls with positional compile-time args, whereas everything here is named.

/**
 * @brief Transposes a block of tiles from one dataflow buffer to another.
 *
 * This function reads a block of tiles from the input dataflow buffer, performs a width-height
 * (WH) transpose on each tile, and writes the transposed tiles to the output dataflow buffer.
 * The operation is performed in blocks of `block_size` tiles for efficiency, with a separate loop
 * at the end to handle any leftover tiles when the total tile count is not divisible by
 * `block_size`. The default block size is 4, since there are guaranteed to be 4 tiles in the dst
 *               regs irrespective of dst sync mode or data format.
 *
 * @tparam in0_block_num_tiles The number of tiles in the block to be transposed.
 * @tparam block_size The number of tiles in each block to be transposed.
 * @param in0_transpose_dfb Dataflow buffer to read the original tiles from.
 * @param in0_dfb Dataflow buffer to which the transposed tiles are written.
 */
template <uint32_t in0_block_num_tiles, uint32_t block_size = 4, typename In0TransposeDFB, typename In0DFB>
FORCE_INLINE void transpose_tile_block(In0TransposeDFB& in0_transpose_dfb, In0DFB& in0_dfb) {
    const uint32_t in0_transpose_dfb_id = in0_transpose_dfb.get_id();
    const uint32_t in0_dfb_id = in0_dfb.get_id();
    constexpr uint32_t num_blocks = in0_block_num_tiles / block_size;
    constexpr uint32_t last_block_size = in0_block_num_tiles % block_size;
    // Lets do 2 passes: One loop until last and one last for the left overs
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        in0_transpose_dfb.wait_front(block_size);
        tile_regs_acquire();
        for (uint32_t tile_idx = 0; tile_idx < block_size; tile_idx++) {
            transpose_tile(in0_transpose_dfb_id, tile_idx, tile_idx);
        }
        tile_regs_commit();
        in0_transpose_dfb.pop_front(block_size);

        in0_dfb.reserve_back(block_size);
        tile_regs_wait();
        for (uint32_t tile_idx = 0; tile_idx < block_size; tile_idx++) {
            pack_tile(tile_idx, in0_dfb_id);
        }
        tile_regs_release();
        in0_dfb.push_back(block_size);
    }

    if constexpr (last_block_size > 0) {
        in0_transpose_dfb.wait_front(last_block_size);
        tile_regs_acquire();
        for (uint32_t tile_idx = 0; tile_idx < last_block_size; tile_idx++) {
            transpose_tile(in0_transpose_dfb_id, tile_idx, tile_idx);
        }
        tile_regs_commit();
        in0_transpose_dfb.pop_front(last_block_size);

        in0_dfb.reserve_back(last_block_size);
        tile_regs_wait();
        for (uint32_t tile_idx = 0; tile_idx < last_block_size; tile_idx++) {
            pack_tile(tile_idx, in0_dfb_id);
        }
        tile_regs_release();
        in0_dfb.push_back(last_block_size);
    }
}

template <
    uint32_t out_subblock_w,
    uint32_t out_subblock_h,
    uint32_t in0_block_w,
    bool in1_transpose_tile,
    typename MmPartialsDFB,
    typename MmPartialsReloadDFB>
FORCE_INLINE void reload_from_dfb_to_dst(
    MmPartialsDFB& mm_partials_dfb,
    MmPartialsReloadDFB& mm_partials_reload_dfb,
    uint32_t in0_dfb_id,
    uint32_t in1_dfb_id,
    uint32_t out_subblock_num_tiles) {
    const uint32_t mm_partials_dfb_id = mm_partials_dfb.get_id();
    const uint32_t mm_partials_reload_dfb_id = mm_partials_reload_dfb.get_id();
    // mm_partials_reload_dfb_id is the buffer view the reload copies through. It equals
    // mm_partials_dfb_id unless the reload is marked UnpackToDestFp32 and the partials buffer is also
    // read as an FPU operand elsewhere (the fused bias add reads it via SrcA). In that case
    // UnpackToDestFp32 cannot be set on the partials buffer directly; instead a second buffer aliases
    // the same SRAM with UnpackToDestFp32 set, and the reload copies through that alias while the FPU
    // consumer keeps the original view. The alias has its own read pointer, so align it with the
    // partials buffer's current read position before copying.
    // Undo the MxFp4 2x src format matmul_init latched on Quasar (no-op otherwise).
    mm_uninit(in0_dfb_id, in1_dfb_id);
    // Reconfigure input
    reconfig_data_format_srca(in1_dfb_id, mm_partials_reload_dfb_id);
    copy_init(mm_partials_reload_dfb_id);
    mm_partials_dfb.wait_front(static_cast<uint16_t>(out_subblock_num_tiles));

#ifdef MM_PARTIALS_RELOAD_ALIAS
    if (mm_partials_reload_dfb_id != mm_partials_dfb_id) {
        // Only the unpacker owns the FIFO read pointer; keep this off the MATH/PACK threads.
        UNPACK((mm_partials_reload_dfb.evil_set_read_ptr(mm_partials_dfb.get_read_ptr())));
    }
#endif

    const uint32_t start_dst_index = 0;
    const uint32_t start_tile_index = 0;
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    copy_block(mm_partials_reload_dfb_id, start_tile_index, start_dst_index, out_subblock_num_tiles);
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

    mm_partials_dfb.pop_front(static_cast<uint16_t>(out_subblock_num_tiles));
    // Reconfigure srcA back
    reconfig_data_format_srca(mm_partials_reload_dfb_id, in1_dfb_id);
#ifdef ARCH_BLACKHOLE
    ckernel::experimental::
        matmul_block_init<out_subblock_w, out_subblock_h, in0_block_w, in1_transpose_tile, false, (in0_block_w > 1)>(
            in0_dfb_id, in1_dfb_id);
#else
    matmul_block_init(
        in0_dfb_id, in1_dfb_id, static_cast<uint32_t>(in1_transpose_tile), out_subblock_w, out_subblock_h, in0_block_w);
#endif
}

template <uint32_t out_subblock_w, uint32_t out_block_w, typename IntermDFB, typename OutDFB>
inline void reblock_and_untilize(
    IntermDFB& interm_dfb,
    OutDFB& out_dfb,
    uint32_t num_out_subblocks_in_col,
    uint32_t out_subblock_num_tiles,
    uint32_t out_subblock_h) {
    const uint32_t interm_dfb_id = interm_dfb.get_id();
    const uint32_t out_dfb_id = out_dfb.get_id();
    const uint32_t num_tiles_in_row_of_subblocks = mulsi3(out_subblock_num_tiles, num_out_subblocks_in_col);
    interm_dfb.wait_front(static_cast<uint16_t>(num_tiles_in_row_of_subblocks));

    uint32_t within_block_index = 0;
    for (uint32_t h = 0; h < out_subblock_h; h++) {
        uint32_t block_offset = 0;

        out_dfb.reserve_back(out_block_w);
        for (uint32_t n = 0; n < num_out_subblocks_in_col; n++) {
            tile_regs_acquire();
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            for (uint32_t w = 0; w < out_subblock_w; w++) {
                const uint32_t tile_index = block_offset + within_block_index + w;
                copy_tile(interm_dfb_id, tile_index, w);
            }
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<out_subblock_w, out_block_w>(out_dfb_id, 1, n);
            tile_regs_release();
            block_offset += out_subblock_num_tiles;
        }
        out_dfb.push_back(out_block_w);

        within_block_index += out_subblock_w;
    }
    interm_dfb.pop_front(static_cast<uint16_t>(num_tiles_in_row_of_subblocks));
}

void kernel_main() {
// RUNTIME ARGS
#ifdef MATMUL_DRAM_SHARDED
    const bool is_worker_core = get_arg(args::is_worker_core) == 1;
    // if not worker core, skip
    if (not is_worker_core) {
        return;
    }
#endif

    constexpr auto in0_block_w = get_arg(args::in0_block_w);              // inner block size in tiles
    constexpr auto in0_num_subblocks = get_arg(args::in0_num_subblocks);  // outer row block size (in inner row blocks)
    constexpr auto in0_block_num_tiles =
        get_arg(args::in0_block_num_tiles);  // out_subblock_h*in0_block_w*in0_num_subblocks;
    constexpr auto in0_subblock_num_tiles = get_arg(args::in0_subblock_num_tiles);  // out_subblock_h*in0_block_w
    constexpr auto in1_num_subblocks =
        get_arg(args::in1_num_subblocks);  // outer column block size (in inner column blocks)
    constexpr auto in1_block_num_tiles =
        get_arg(args::in1_block_num_tiles);                   // out_subblock_w*in0_block_w* in1_num_subblocks;
    constexpr auto in1_block_w = get_arg(args::in1_block_w);  // out_subblock_w*in1_num_subblocks
    constexpr auto num_blocks_inner_dim = get_arg(args::num_blocks_inner_dim);  // outer inner dim (in inner dim blocks)
    constexpr auto num_blocks_w_dim = get_arg(args::num_blocks_w_dim);          // outer inner dim (in inner dim blocks)
    constexpr auto num_blocks_h_dim = get_arg(args::num_blocks_h_dim);          // outer inner dim (in inner dim blocks)
    constexpr auto out_subblock_h = get_arg(args::out_subblock_h);              // inner row block size in tiles
    constexpr auto out_subblock_w = get_arg(args::out_subblock_w);              // inner column block size in tiles
    constexpr auto out_subblock_num_tiles = get_arg(args::out_subblock_num_tiles);  // out_subblock_h * out_subblock_w;
    constexpr auto batch = get_arg(args::batch);                                    // batch dim
    constexpr auto out_block_num_tiles = get_arg(args::out_block_num_tiles);        // number of tiles in out_block
    constexpr bool untilize_out = get_arg(args::untilize_out) != 0;                 // untilize output
    // This boolean is set when the number of batches is only known at runtime, typically based on a sparsity tensor.
    constexpr bool get_batch_from_reader = static_cast<bool>(get_arg(args::get_batch_from_reader));
    // Whether in0 arrives needing a tile transpose. This arrives as a define rather than an
    // argument because dfb::in0_transposed is only bound when the transpose is actually wanted:
    // selecting the buffer with a ternary would name-look-up both operands regardless of the
    // condition and fail on the unbound one, so the #ifdef just below drops the token entirely
    // instead. Future factories adopting this fork must keep the #ifdef, not restore a ternary.
#ifdef IN0_TRANSPOSE_TILE
    constexpr bool in0_transpose_tile = true;
#else
    constexpr bool in0_transpose_tile = false;
#endif

    constexpr uint32_t out_block_w = out_subblock_w * in1_num_subblocks;

#ifdef IN0_TRANSPOSE_TILE
    constexpr uint32_t in0_dfb_id = dfb::in0_transposed;
#else
    constexpr uint32_t in0_dfb_id = dfb::in0;
#endif
    constexpr uint32_t in1_dfb_id = dfb::in1;
    constexpr uint32_t out_dfb_id = dfb::out;
    constexpr uint32_t mm_partials_dfb_id = dfb::intermed0;
    // Buffer view the cross-block reload copies through: the UnpackToDestFp32-marked alias of the
    // partials buffer when the factory defines MM_PARTIALS_RELOAD_ALIAS, otherwise the partials buffer
    // itself.
#ifdef MM_PARTIALS_RELOAD_ALIAS
    // The partials buffer is also read as an FPU operand (fused bias) and so cannot carry
    // UnpackToDestFp32; the reload instead copies through this alias view of the same SRAM, which
    // does carry the flag.
    constexpr uint32_t mm_partials_reload_dfb_id = dfb::intermed0_reload_alias;
#else
    constexpr uint32_t mm_partials_reload_dfb_id = mm_partials_dfb_id;
#endif
    constexpr uint32_t untilize_mode_out_dfb_id = untilize_out ? mm_partials_dfb_id : out_dfb_id;
    // When in0 needs to be transposed, the original data is read from the in0 buffer
    // (in0_transpose_dfb_id), transposed, and the result is written to the in0_transposed buffer
    // (in0_dfb_id), which is then used as input for the matmul call.
    constexpr uint32_t in0_transpose_dfb_id = dfb::in0;

    DataflowBuffer in0_dfb(in0_dfb_id);
#ifdef IN0_TRANSPOSE_TILE
    DataflowBuffer in0_transpose_dfb(in0_transpose_dfb_id);
#else
    // Same id as in0_dfb here; named only so the if constexpr transpose branch below still compiles.
    auto& in0_transpose_dfb = in0_dfb;
#endif
    // From the binding token, not the bare id: under PrefetcherPipe delivery the host makes in1 a
    // relay, and only the token constructor re-aligns it to the pipe's durable read cursor (firmware
    // resets the buffer's pointers at every launch). Identical to the id form on every other path.
    DataflowBuffer in1_dfb(dfb::in1);
    DataflowBuffer mm_partials_dfb(mm_partials_dfb_id);
#ifdef MM_PARTIALS_RELOAD_ALIAS
    DataflowBuffer mm_partials_reload_dfb(mm_partials_reload_dfb_id);
#else
    auto& mm_partials_reload_dfb = mm_partials_dfb;
#endif
    DataflowBuffer out_dfb(out_dfb_id);
    auto& untilize_mode_out_dfb = untilize_out ? mm_partials_dfb : out_dfb;

    // Quasar only: with get_batch_from_reader, the in0 kernel on this node sends one entry per batch
    // through dfb::batch_valid, nonzero when the batch is valid; WH/BH use the BRISC mailbox. The buffer
    // is bound only in that mode, so a define gates the token, for the same reason as IN0_TRANSPOSE_TILE
    // above.
#ifdef BATCH_VALID_DFB
    static_assert(get_batch_from_reader, "BATCH_VALID_DFB requires get_batch_from_reader");
    DataflowBuffer batch_valid_dfb(dfb::batch_valid);
#endif

#ifdef FUSE_BIAS
    constexpr uint32_t bias_dfb_id = dfb::bias;
    constexpr auto bias_ntiles = get_arg(args::bias_ntiles);
#ifdef BIAS_PER_GROUP
    constexpr bool bias_per_group = true;
#else
    constexpr bool bias_per_group = false;
#endif
    constexpr uint32_t mm_out_dfb_id = mm_partials_dfb_id;
    // true: row-0 broadcast ([N] / [...,1,N]); false: elementwise add_tiles (bias has multiple M rows).
    constexpr bool row_broadcast_bias = static_cast<bool>(get_arg(args::row_broadcast_bias));
    DataflowBuffer bias_dfb(bias_dfb_id);
    auto& mm_out_dfb = mm_partials_dfb;
#else
    constexpr uint32_t mm_out_dfb_id = untilize_mode_out_dfb_id;
    auto& mm_out_dfb = untilize_mode_out_dfb;
#endif

    // Number of valid in1 columns in the last in1 subblock. For the DRAM-sharded variant the
    // planner may pad per_core_N_compute beyond per_core_N_in1_sender so that out_subblock_w can be
    // larger; the reader only pushes per_core_N_in1_sender tiles per block into the in1 buffer. To
    // avoid reading those non-existent (padded) in1 tiles, the compute kernel narrows the
    // matmul_block call on the last in1 subblock to last_subblock_w_valid lanes. When no padding
    // occurs this equals out_subblock_w and the original full-width path is preserved.
#ifdef MATMUL_DRAM_SHARDED
    constexpr auto last_subblock_w_valid = get_arg(args::last_subblock_w_valid);
#else
    constexpr uint32_t last_subblock_w_valid = out_subblock_w;
#endif
    constexpr bool last_subblock_padded = last_subblock_w_valid < out_subblock_w;
#ifdef ARCH_QUASAR
    // Quasar's matmul LLK bakes ct_dim/rt_dim into the unpack/math MOPs at matmul_block_init; the
    // narrowed matmul_block call below (effective_subblock_w < out_subblock_w) desynchronizes the
    // src-register handshake and hangs. The factory must not pad per_core_N_compute on Quasar.
    static_assert(!last_subblock_padded, "a narrowed last in1 subblock (padded per_core_N) is not supported on Quasar");
#endif

#ifdef SFPU_ACTIVATION
    constexpr KernelActivation activation_type = static_cast<KernelActivation>(get_arg(args::activation_type));
    constexpr auto activation_param0 = get_arg(args::activation_param0);
    constexpr auto activation_param1 = get_arg(args::activation_param1);
    constexpr auto activation_param2 = get_arg(args::activation_param2);

    ActivationInitHelper<activation_type, activation_param0, activation_param1>::init();
#endif

#ifdef IN1_TRANSPOSE_TILE
    constexpr uint32_t in1_transpose_tile = 1;
#else
    constexpr uint32_t in1_transpose_tile = 0;
#endif

    constexpr bool spill = num_blocks_inner_dim > 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_dfb_id, in1_dfb_id, mm_partials_dfb_id);
#ifdef ARCH_BLACKHOLE
    constexpr uint32_t safe_last_subblock_w = last_subblock_padded ? last_subblock_w_valid : out_subblock_w;
    ckernel::experimental::matmul_block_init<
        out_subblock_w,
        out_subblock_h,
        in0_block_w,
        (in1_transpose_tile != 0),
        false,
        (in0_block_w > 1)>(in0_dfb_id, in1_dfb_id);
#else
    matmul_block_init(in0_dfb_id, in1_dfb_id, in1_transpose_tile, out_subblock_w, out_subblock_h, in0_block_w);
#endif
    for (uint32_t b = 0; b < batch; b++) {
        if constexpr (get_batch_from_reader) {
            // Check whether this batch is valid
#ifdef ARCH_QUASAR
            // Quasar has no BRISC->compute mailbox (ckernel::ThreadId::BriscThreadId does not exist), so the
            // reader-driven batch-skip (is_batch_valid) handoff goes through dfb::batch_valid instead.
#ifdef BATCH_VALID_DFB
            batch_valid_dfb.wait_front(1);
            const bool is_batch_valid = batch_valid_dfb.read_tile_value<uint16_t>(0, 0) != 0;
            // TEN-4746 (#48552): read_tile_value is a plain SRAM load, not an UNPACR, so this
            // wait_front->pop_front pair is bare. dummy_unpack issues an UNPACR_NOP that reads nothing and
            // orders the POP after the WAIT.
            dummy_unpack(batch_valid_dfb.get_id());
            batch_valid_dfb.pop_front(1);
#else
            // Without dfb::batch_valid, compute cannot learn which batches the in0 kernels skip.
            static_assert(
                !get_batch_from_reader,
                "get_batch_from_reader (batch sparsity) on Quasar requires the batch_valid dataflow buffer "
                "(BATCH_VALID_DFB), which this factory does not bind.");
            const bool is_batch_valid = true;  // unreachable when the static_assert holds (flag is false)
#endif
#else
            bool is_batch_valid = false;
            UNPACK(is_batch_valid = static_cast<bool>(mailbox_read(ckernel::ThreadId::BriscThreadId));)
            MATH(is_batch_valid = static_cast<bool>(mailbox_read(ckernel::ThreadId::BriscThreadId));)
            PACK(is_batch_valid = static_cast<bool>(mailbox_read(ckernel::ThreadId::BriscThreadId));)
#endif
            if (!is_batch_valid) {
                continue;
            }
        }

        for (uint32_t bh = 0; bh < num_blocks_h_dim; ++bh) {
            for (uint32_t bw = 0; bw < num_blocks_w_dim; ++bw) {
                bool enable_reload = false;

#ifdef PACK_RELU
                // for each batch we start with relu disabled so that intermediate results are not relu'd
                if constexpr (batch > 1 || num_blocks_h_dim > 1 || num_blocks_w_dim > 1) {
                    PACK((llk_pack_relu_config(ReluConfig::none())));
                }
#endif

                if constexpr (batch > 1 || num_blocks_h_dim > 1 || num_blocks_w_dim > 1) {
                    PACK((pack_reconfig_data_format(mm_partials_dfb_id)));
#ifdef ARCH_QUASAR
                    // Quasar (§7): BFDs live in the pack *init*, not the format reconfig above. A previous
                    // block-group's tail (last-block pack to mm_out, or the bias / untilize pack to out) left
                    // the pack BFD on a non-partials DFB; re-init pack for the partials DFB so this group's
                    // accumulation packs reference the correct BFD. Unconditional (covers non-bias, bias, and
                    // untilize tails); a redundant re-init is harmless (it re-programs the fixed Pack0 BFD).
                    // (reconfig_data_format.h ARCH_QUASAR note: call pack_init on pack-output switch.)
                    pack_init(mm_partials_dfb_id);
#endif
                }

                for (uint32_t block = 0; block < num_blocks_inner_dim; block++) {
                    const bool last_out = block == (num_blocks_inner_dim - 1);

                    if constexpr (in0_transpose_tile) {
                        reconfig_data_format_srca(in1_dfb_id, in0_transpose_dfb_id);
                        transpose_init(in0_transpose_dfb_id);
                        PACK((pack_reconfig_data_format(in0_dfb_id)));
#ifdef ARCH_QUASAR
                        // Quasar (§7): transpose_tile_block packs into in0_dfb_id -> re-init pack for it.
                        pack_init(in0_dfb_id);
#endif
#ifdef PACKER_L1_ACC
                        PACK((llk_pack_reconfig_l1_acc(0)));
#endif
                        transpose_tile_block<in0_block_num_tiles>(in0_transpose_dfb, in0_dfb);
                        reconfig_data_format_srca(in0_transpose_dfb_id, in1_dfb_id);
#ifdef ARCH_BLACKHOLE
                        ckernel::experimental::matmul_block_init<
                            out_subblock_w,
                            out_subblock_h,
                            in0_block_w,
                            (in1_transpose_tile != 0),
                            false,
                            (in0_block_w > 1)>(in0_dfb_id, in1_dfb_id);
#else
                        matmul_block_init(
                            in0_dfb_id, in1_dfb_id, in1_transpose_tile, out_subblock_w, out_subblock_h, in0_block_w);
#endif
                        PACK((pack_reconfig_data_format(mm_partials_dfb_id)));
#ifdef ARCH_QUASAR
                        // Quasar (§7): switch the pack BFD back to partials after the transpose pack above.
                        pack_init(mm_partials_dfb_id);
#endif
                    }

// Enable packer ReLU only after the in0 transpose pack above, so it governs
// matmul output packs only (not the transpose stage that packs in0_dfb).
#if not defined FUSE_BIAS and defined PACK_RELU
                    if (last_out) {
                        PACK((llk_pack_relu_config(ReluConfig::zero())));
                    }
#endif

#ifdef ARCH_QUASAR
                    // Quasar (§7): the accumulation blocks pack to mm_partials_dfb_id; the FINAL block packs to
                    // mm_out_dfb_id (a different DFB when not FUSE_BIAS/untilize). BFDs live in the pack init, so
                    // re-init pack for mm_out ONCE here on the last block (hoisted out of the per-subblock pack
                    // loop below to avoid re-initing every subblock). The gated format reconfig before pack_block
                    // does not reprogram the BFD. No-op when mm_out == mm_partials.
                    if (last_out) {
                        if constexpr (mm_out_dfb_id != mm_partials_dfb_id) {
                            pack_init(mm_out_dfb_id);
                        }
                    }
#endif

                    in0_dfb.wait_front(in0_block_num_tiles);
                    in1_dfb.wait_front(in1_block_num_tiles);

                    uint32_t in0_index_subblock_offset = 0;
                    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
                        uint32_t in1_index_subblock_offset = 0;
                        for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; in1_subblock++) {
                            // When last_subblock_padded is true the last in1 subblock has
                            // (out_subblock_w - last_subblock_w_valid) padded lanes whose in1 tiles were
                            // never pushed by the reader. Narrow matmul_block so the unpacker only touches
                            // tiles that exist; the padded dst lanes are left at whatever the previous
                            // operation wrote there and the output writer (BRISC) drops those columns.
                            const bool is_last_in1_subblock_padded =
                                last_subblock_padded && (in1_subblock == in1_num_subblocks - 1);
                            const uint32_t effective_subblock_w =
                                is_last_in1_subblock_padded ? last_subblock_w_valid : out_subblock_w;

                            tile_regs_acquire();
                            if (enable_reload) {
                                reload_from_dfb_to_dst<
                                    out_subblock_w,
                                    out_subblock_h,
                                    in0_block_w,
                                    (in1_transpose_tile != 0)>(
                                    mm_partials_dfb,
                                    mm_partials_reload_dfb,
                                    in0_dfb_id,
                                    in1_dfb_id,
                                    out_subblock_num_tiles);
                            }

#ifndef SKIP_COMPUTE
                            // Compute output sub-block
#ifdef ARCH_BLACKHOLE
                            if constexpr (last_subblock_padded) {
                                if (is_last_in1_subblock_padded) {
                                    ckernel::experimental::matmul_block_init<
                                        safe_last_subblock_w,
                                        out_subblock_h,
                                        in0_block_w,
                                        (in1_transpose_tile != 0),
                                        false,
                                        (in0_block_w > 1)>(in0_dfb_id, in1_dfb_id);
                                    ckernel::experimental::matmul_block_k<
                                        safe_last_subblock_w,
                                        out_subblock_h,
                                        in0_block_w,
                                        (in1_transpose_tile != 0),
                                        false,
                                        (in0_block_w > 1)>(
                                        in0_dfb_id,
                                        in1_dfb_id,
                                        in0_index_subblock_offset,
                                        in1_index_subblock_offset,
                                        0,
                                        in0_block_w,
                                        in1_block_w);
                                    ckernel::experimental::matmul_block_init<
                                        out_subblock_w,
                                        out_subblock_h,
                                        in0_block_w,
                                        (in1_transpose_tile != 0),
                                        false,
                                        (in0_block_w > 1)>(in0_dfb_id, in1_dfb_id);
                                } else {
                                    ckernel::experimental::matmul_block_k<
                                        out_subblock_w,
                                        out_subblock_h,
                                        in0_block_w,
                                        (in1_transpose_tile != 0),
                                        false,
                                        (in0_block_w > 1)>(
                                        in0_dfb_id,
                                        in1_dfb_id,
                                        in0_index_subblock_offset,
                                        in1_index_subblock_offset,
                                        0,
                                        in0_block_w,
                                        in1_block_w);
                                }
                            } else {
                                ckernel::experimental::matmul_block_k<
                                    out_subblock_w,
                                    out_subblock_h,
                                    in0_block_w,
                                    (in1_transpose_tile != 0),
                                    false,
                                    (in0_block_w > 1)>(
                                    in0_dfb_id,
                                    in1_dfb_id,
                                    in0_index_subblock_offset,
                                    in1_index_subblock_offset,
                                    0,
                                    in0_block_w,
                                    in1_block_w);
                            }
#else
                            const uint32_t dst_index =
                                0;  // start at 0, each call to matmul_block internally increments dst_index
                            uint32_t in0_index = in0_index_subblock_offset;  // offset into in0 block
                            uint32_t in1_index = in1_index_subblock_offset;  // offset into in1 block
                            // inner dim that we accumulate is the inner dim of in0/in1, which is in0_block_w
                            for (uint32_t inner_dim_idx = 0; inner_dim_idx < in0_block_w; ++inner_dim_idx) {
                                // matmul outer product of (out_subblock_h x out_subblock_w) tiles that fill dst
                                // accumulation is done by iterating matmul_block across inner dim
                                // in0_block_w is passed as innder dim (kt) to matmul_block, internally used to stride
                                // in0
                                matmul_block(
                                    in0_dfb_id,
                                    in1_dfb_id,
                                    in0_index,
                                    in1_index,
                                    dst_index,
                                    in1_transpose_tile,
                                    effective_subblock_w,
                                    out_subblock_h,
                                    in0_block_w);
                                in0_index++;               // stride right by 1
                                in1_index += in1_block_w;  // to stride down by 1 need to stride by in_per_core_w
                                                           // (should be called in1_block_w)
                            }
#endif

#endif  // SKIP_COMPUTE

                            if (last_out) {
                                tile_regs_commit();
                                mm_out_dfb.reserve_back(out_subblock_num_tiles);

#if defined SFPU_ACTIVATION and not defined FUSE_BIAS
                                apply_activation_from_pack<
                                    activation_type,
                                    activation_param0,
                                    activation_param1,
                                    activation_param2>(out_subblock_num_tiles);
#else
                                tile_regs_wait();
#endif

#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                                PACK((pack_reconfig_data_format(mm_out_dfb_id)));
#endif

#ifdef PACKER_L1_ACC
#ifdef FUSE_BIAS
                                if (block == 0) {  // no accumulation for first iteration
                                    PACK((llk_pack_reconfig_l1_acc(0)));
                                } else {
                                    PACK((llk_pack_reconfig_l1_acc(1)));
                                }
#else
                                PACK((llk_pack_reconfig_l1_acc(0)));
#endif
#endif
                                const uint32_t start_dst_index = 0;
                                pack_block(start_dst_index, mm_out_dfb_id, out_subblock_num_tiles);

                                tile_regs_release();
                                mm_out_dfb.push_back(out_subblock_num_tiles);

                            } else {
                                tile_regs_commit();
                                mm_partials_dfb.reserve_back(out_subblock_num_tiles);
                                tile_regs_wait();

#ifdef PACKER_L1_ACC
                                if (block == 0) {  // no accumulation for first iteration
                                    PACK((llk_pack_reconfig_l1_acc(0)));
                                } else if (block == 1) {
                                    PACK((llk_pack_reconfig_l1_acc(1)));
                                } else if (in0_transpose_tile) {
                                    // For each block, l1_acc would have been enabled during the
                                    // transpose stage. So let us put it back here.
                                    PACK((llk_pack_reconfig_l1_acc(1)));
                                }
#endif

                                const uint32_t start_dst_index = 0;
                                pack_block(start_dst_index, mm_partials_dfb_id, out_subblock_num_tiles);

                                tile_regs_release();
                                mm_partials_dfb.push_back(out_subblock_num_tiles);
                            }

                            in1_index_subblock_offset += out_subblock_w;
                        }
                        in0_index_subblock_offset += in0_subblock_num_tiles;
                    }

#ifdef PACKER_L1_ACC
#ifdef FUSE_BIAS
                    if (block < num_blocks_inner_dim - 1) {
                        // Wait/pop in subblock-sized steps so the step size
                        // matches the bias section's wait_front(out_subblock_num_tiles),
                        // satisfying the dataflow buffer API requirement that all
                        // wait_front increments on a given buffer are identical.
                        for (uint32_t s = 0; s < out_block_num_tiles; s += out_subblock_num_tiles) {
                            mm_partials_dfb.wait_front(out_subblock_num_tiles);
#ifdef ARCH_QUASAR
                            // TEN-4746 (#48552): this is a BARE wait_front->pop_front drain (mm_partials is
                            // discarded, not consumed). On Quasar the TDMA engine won't order the POP after the
                            // WAIT without a real UNPACR between them, tripping LLK_TDMA_GUARD_ASSERT_DISARMED
                            // (llk_io_unpack.h). dummy_unpack issues an UNPACR_NOP that reads nothing (so
                            // PACKER_L1_ACC is undisturbed) and disarms the guard. Mirrors the proven
                            // experimental/quasar matmul kernel. WH/BH have no such requirement.
                            dummy_unpack(mm_partials_dfb_id);
#endif
                            mm_partials_dfb.pop_front(out_subblock_num_tiles);
                        }
                    }
                    // never reload when with bias, bias uses intermediate buffer
                    enable_reload = false;
#else
                    // Last iteration does spill and reload to output buffer
                    if (block < num_blocks_inner_dim - 2) {
                        for (uint32_t s = 0; s < out_block_num_tiles; s += out_subblock_num_tiles) {
                            mm_partials_dfb.wait_front(out_subblock_num_tiles);
#ifdef ARCH_QUASAR
                            // TEN-4746 (#48552): bare wait_front->pop_front drain -- see the FUSE_BIAS drain
                            // above. dummy_unpack orders the POP after the WAIT on Quasar (UNPACR_NOP, reads
                            // nothing). WH/BH unaffected.
                            dummy_unpack(mm_partials_dfb_id);
#endif
                            mm_partials_dfb.pop_front(out_subblock_num_tiles);
                        }
                    }
                    if (block == num_blocks_inner_dim - 2) {
                        enable_reload = true;
                    }  // reload when last iteration
#endif
#else
                    if constexpr (spill) {
                        enable_reload = true;
                    }
#endif

                    in0_dfb.pop_front(in0_block_num_tiles);
                    in1_dfb.pop_front(in1_block_num_tiles);
                }

#ifdef FUSE_BIAS
#ifdef PACK_RELU
                // if last block we pack the final result with relu enabled
                PACK((llk_pack_relu_config(ReluConfig::zero())));
#endif
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                PACK((pack_reconfig_data_format(out_dfb_id)));
#endif
#ifdef PACKER_L1_ACC
                PACK((llk_pack_reconfig_l1_acc(0)));
#endif
                // Reader only pushes bias once when num_blocks_w_dim == 1;
                // the tiles stay in the buffer for reuse across bh/batch iterations.
                // With BIAS_PER_GROUP (sparse matmul, per-group bias) every batch gets its own tiles.
                if (bias_per_group || (b == 0 && bh == 0) || num_blocks_w_dim > 1) {
                    bias_dfb.wait_front(bias_ntiles);
                }
                // Undo the MxFp4 2x src format matmul_init latched on Quasar before bias add (no-op otherwise).
                mm_uninit(in0_dfb_id, in1_dfb_id);
#ifdef FUSE_BIAS_SFPU
                // FP32 bias on FP32 partials: an FPU add reads both through SrcA/SrcB as TF32, which drops the
                // bias's low 13 mantissa bits, a per-column error that does not average out. Both buffers
                // unpack to DEST unchanged instead, and the SFPU adds the bias's row 0 to every row in FP32.
                // Each output tile takes two DEST tiles (its partials and its bias tile), so an acquire uses four:
                // all of FP32 DEST in half sync, half of it in full sync.
                static_assert(row_broadcast_bias, "FUSE_BIAS_SFPU takes a row-broadcast bias");
                constexpr uint32_t sfpu_bias_tiles_per_acquire = 2;
                reconfig_data_format_srca(in1_dfb_id, mm_partials_dfb_id);
                // One copy init serves both buffers: the factory gives the bias the partials' format (FP32) and
                // tile shape (32x32), and nothing below changes the unpack or math state.
                copy_init(mm_partials_dfb_id);
                for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
                    uint32_t in1_index_subblock_offset = 0;
                    for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; in1_subblock++) {
                        const bool is_last_in1_subblock_padded =
                            last_subblock_padded && (in1_subblock == in1_num_subblocks - 1);
                        // Unlike the FPU path, the output is reserved before the partials are popped: the chunks
                        // below unpack and pack one at a time. The two buffers keep separate counters, so neither
                        // wait depends on the other; when they share L1, chunk i packs over partials that chunk i
                        // has already unpacked to DEST.
                        mm_partials_dfb.wait_front(out_subblock_num_tiles);
                        untilize_mode_out_dfb.reserve_back(out_subblock_num_tiles);
                        for (uint32_t first = 0; first < out_subblock_num_tiles; first += sfpu_bias_tiles_per_acquire) {
                            const uint32_t count =
                                std::min<uint32_t>(sfpu_bias_tiles_per_acquire, out_subblock_num_tiles - first);
                            tile_regs_acquire();
                            for (uint32_t t = 0; t < count; t++) {
                                copy_tile(mm_partials_dfb_id, first + t, t);
                            }
                            for (uint32_t t = 0; t < count; t++) {
                                const uint32_t k = (first + t) % out_subblock_w;
                                // Padded output columns of the last in1 subblock read bias tile 0; the
                                // writer drops them.
                                const uint32_t bias_tile_idx =
                                    (is_last_in1_subblock_padded && k >= last_subblock_w_valid)
                                        ? 0u
                                        : in1_index_subblock_offset + k;
                                copy_tile(bias_dfb_id, bias_tile_idx, sfpu_bias_tiles_per_acquire + t);
                            }
                            tile_regs_commit();
                            pack_sfpu_begin();
                            sfpu_add_bcast_row_init_pack();
                            for (uint32_t t = 0; t < count; t++) {
                                sfpu_add_bcast_row_pack(t, sfpu_bias_tiles_per_acquire + t);
                            }
#ifdef SFPU_ACTIVATION
                            ActivationInitHelper<activation_type, activation_param0, activation_param1>::init();
                            for (uint32_t t = 0; t < count; t++) {
                                ActivationApplyHelper<
                                    activation_type,
                                    activation_param0,
                                    activation_param1,
                                    activation_param2>::apply(t);
                            }
#endif
                            pack_sfpu_end();
                            for (uint32_t t = 0; t < count; t++) {
                                pack_tile<true>(t, untilize_mode_out_dfb_id, first + t);
                            }
                            tile_regs_release();
                        }
                        mm_partials_dfb.pop_front(out_subblock_num_tiles);
                        untilize_mode_out_dfb.push_back(out_subblock_num_tiles);

                        in1_index_subblock_offset += out_subblock_w;
                    }
                }
#else
                reconfig_data_format(in1_dfb_id, mm_partials_dfb_id, in0_dfb_id, bias_dfb_id);
                if constexpr (row_broadcast_bias) {
                    add_bcast_rows_init(mm_partials_dfb_id, bias_dfb_id);
                } else {
                    add_init(mm_partials_dfb_id, bias_dfb_id);
                }
#ifdef ARCH_QUASAR
                // Quasar (§7): the accumulation above left the pack BFD on mm_partials_dfb_id; the bias pack
                // below targets untilize_mode_out_dfb_id. Re-init pack for it when it differs (non-untilize
                // bias -> out). For untilize bias (== partials) this is a no-op.
                if constexpr (untilize_mode_out_dfb_id != mm_partials_dfb_id) {
                    pack_init(untilize_mode_out_dfb_id);
                }
#endif
                for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
                    uint32_t in1_index_subblock_offset = 0;
                    for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; in1_subblock++) {
                        // See matmul stage: the last in1 subblock has padded lanes whose bias tile was
                        // never pushed by the reader. Redirect those out-of-range bias_tile_idx reads to
                        // tile 0 of the bias buffer to keep them in-bounds; the resulting padded output columns
                        // are dropped by the writer.
                        const bool is_last_in1_subblock_padded =
                            last_subblock_padded && (in1_subblock == in1_num_subblocks - 1);
                        // Redundant wait since we know data was just pushed
                        mm_partials_dfb.wait_front(out_subblock_num_tiles);
                        tile_regs_acquire();
                        for (uint32_t i = 0, j = 0; j < out_subblock_h; j++) {
#ifdef BIAS_FULL_BLOCK
                            // The bias buffer holds a full [M, N] tile block. m_tile is this output tile's
                            // row within that block; bias_tile_idx is the position of the matching bias
                            // tile in the buffer (row m_tile, column in1_index_subblock_offset). Only
                            // matmul_multicore_reuse_optimized loads the full block; other callers load a
                            // single bias row and use the N-only index below.
                            const uint32_t m_tile = in0_subblock * out_subblock_h + j;
                            uint32_t bias_tile_idx = m_tile * in1_block_w + in1_index_subblock_offset;
#else
                            uint32_t bias_tile_idx = in1_index_subblock_offset;
#endif
                            for (uint32_t k = 0; k < out_subblock_w; k++, i++) {
                                const uint32_t safe_bias_tile_idx =
                                    (is_last_in1_subblock_padded && k >= last_subblock_w_valid)
                                        ? 0u              // Padded output columns with bias tile 0 added are
                                        : bias_tile_idx;  // dropped by the writer.

                                if constexpr (row_broadcast_bias) {
                                    add_tiles_bcast_rows(mm_partials_dfb_id, bias_dfb_id, i, safe_bias_tile_idx, i);
                                } else {
                                    add_tiles(mm_partials_dfb_id, bias_dfb_id, i, safe_bias_tile_idx, i);
                                }
                                bias_tile_idx++;
                            }
                        }
                        tile_regs_commit();

                        mm_partials_dfb.pop_front(out_subblock_num_tiles);

                        // Pack out to output buffer
                        untilize_mode_out_dfb.reserve_back(out_subblock_num_tiles);

#ifdef SFPU_ACTIVATION
                        apply_activation_from_pack<
                            activation_type,
                            activation_param0,
                            activation_param1,
                            activation_param2>(out_subblock_num_tiles);
#else
                        tile_regs_wait();
#endif
                        for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                            pack_tile(i, untilize_mode_out_dfb_id);
                        }
                        tile_regs_release();
                        untilize_mode_out_dfb.push_back(out_subblock_num_tiles);

                        in1_index_subblock_offset += out_subblock_w;
                    }
                }
#endif  // FUSE_BIAS_SFPU
                if constexpr (bias_per_group || num_blocks_w_dim > 1) {
                    bias_dfb.pop_front(bias_ntiles);
                }
#endif  // FUSE_BIAS
                if constexpr (untilize_out) {
#ifdef PACK_RELU
                    PACK((llk_pack_relu_config(ReluConfig::none())));
#endif  // PACK_RELU
#ifndef FUSE_BIAS
                    mm_uninit(in0_dfb_id, in1_dfb_id);
                    reconfig_data_format_srca(in1_dfb_id, mm_partials_dfb_id);
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                    PACK((pack_reconfig_data_format(out_dfb_id)));
#endif
#ifdef PACKER_L1_ACC
                    PACK((llk_pack_reconfig_l1_acc(0)));
#endif
#endif  // FUSE_BIAS
                    pack_untilize_dest_init<out_subblock_w, out_block_w>(out_dfb_id);
                    copy_init(mm_partials_dfb_id);
                    for (uint32_t in0_subblock_i = 0; in0_subblock_i < in0_num_subblocks; ++in0_subblock_i) {
                        reblock_and_untilize<out_subblock_w, out_block_w>(
                            mm_partials_dfb, out_dfb, in1_num_subblocks, out_subblock_num_tiles, out_subblock_h);
                    }
                    pack_untilize_uninit(mm_partials_dfb_id);
                }
                if constexpr (batch > 1 || num_blocks_w_dim > 1 || num_blocks_h_dim > 1) {
#ifdef FUSE_BIAS
                    // reconfigure unpacker df for src A and src B
                    reconfig_data_format(mm_partials_dfb_id, in1_dfb_id, bias_dfb_id, in0_dfb_id);
#else
                    // reconfigure unpacker df for src A
                    reconfig_data_format_srca(mm_partials_dfb_id, in1_dfb_id);
#endif
                    // reconfigure init for matmul
#ifdef ARCH_BLACKHOLE
                    ckernel::experimental::matmul_block_init<
                        out_subblock_w,
                        out_subblock_h,
                        in0_block_w,
                        (in1_transpose_tile != 0),
                        false,
                        (in0_block_w > 1)>(in0_dfb_id, in1_dfb_id);
#else
                    matmul_block_init(
                        in0_dfb_id, in1_dfb_id, in1_transpose_tile, out_subblock_w, out_subblock_h, in0_block_w);
#endif
                }
            }
        }
    }
#ifdef FUSE_BIAS
    // For num_blocks_w_dim == 1 the reader pushes bias once and the kernel holds it resident,
    // reusing it across all batch/bh/block iterations without popping. Pop it once here, after the
    // last use, so the buffer is balanced. (For num_blocks_w_dim > 1 the per-block pop above already
    // balances each re-pushed bias block.)
    if constexpr (!bias_per_group && num_blocks_w_dim == 1) {
        bias_dfb.pop_front(bias_ntiles);
    }
#endif
}
