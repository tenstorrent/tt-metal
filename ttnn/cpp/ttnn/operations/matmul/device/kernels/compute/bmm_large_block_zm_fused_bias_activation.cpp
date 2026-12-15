// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: A Metal 2.0 fork of this kernel lives beside it, as
// bmm_large_block_zm_fused_bias_activation_metal2.cpp. Ops ported to Metal 2.0 bind the fork; this
// file serves the consumers still on the legacy API. Until the last of them migrates and this file
// is retired, changes here likely belong in the fork too.

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/mod_div_lib.h"

#ifdef FUSE_BIAS
#include "api/compute/bcast.h"
#endif

#include "api/compute/eltwise_binary.h"
#ifdef SFPU_ACTIVATION
#include "bmm_fused_activation.hpp"
#endif

#if defined(FUSE_GLU) && defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
namespace ckernel::sfpu {
template <bool IS_SILU, uint32_t N_TILES>
FORCE_INLINE void fast_glu_act_mul_math_block() {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);

    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];

    constexpr uint32_t UP_OFF = N_TILES * 32u;
    for (uint32_t f = 0; f < N_TILES * 4u; ++f) {
#pragma GCC unroll 8
        for (int d = 0; d < 8; ++d) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat half = sfpi::vConstFloatPrgm0;
            sfpi::vFloat s = sfpi::lut(x * half, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain) + half;
            if constexpr (IS_SILU) {
                s = x * s;
            }
            sfpi::vFloat u = sfpi::dst_reg[UP_OFF];
            sfpi::dst_reg[0] = sfpi::convert<sfpi::vFloat16b>(s * u, sfpi::RoundMode::Nearest);
            sfpi::dst_reg++;
        }
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }

    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;

    math::clear_dst_reg_addr();
}

inline void fast_glu_act_math_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 0.5f;
    // 6-segment SFPLUTFP32 TABLE1 fit to 0.5 * tanh(0.5 * x) (pcc=0.9999987)
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.462158f, 0.299561f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.003531f, 0.087158f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.143555f, 0.058868f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.240967f, 0.365967f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.015511f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.452881f, 0.5f);
}
}  // namespace ckernel::sfpu
#endif

// Please update
// tests/tt_metal/tt_metal/perf_microbenchmark/1_compute_mm/kernels/bmm_large_block_zm_fused_bias_activation_copy.cpp
// when making any changes to this file.
// Have to keep a copy because cannot import ttnn into tests/tt_metal.
// With FUSE_BIAS: row_broadcast_bias (row-broadcast vs elementwise add_tiles) is compile-time arg 18 here;
// the perf copy uses index 14 (different compile-time arg layout).

/**
 * @brief Transposes a block of tiles from one circular buffer to another.
 *
 * This function reads a block of tiles from the input circular buffer (cb), performs a width-height
 * (WH) transpose on each tile, and writes the transposed tiles to the output circular buffer.
 * The operation is performed in blocks of `block_size` tiles for efficiency, with a separate loop
 * at the end to handle any leftover tiles when the total tile count is not divisible by
 * `block_size`. The default block size is 4, since there are guaranteed to be 4 tiles in the dst
 *               regs irrespective of dst sync mode or data format.
 *
 * @tparam in0_block_num_tiles The number of tiles in the block to be transposed.
 * @tparam block_size The number of tiles in each block to be transposed.
 * @param in0_transpose_dfb_id Circular buffer ID to read the original tiles from.
 * @param in0_dfb_id Circular buffer ID to which the transposed tiles are written.
 */
template <uint32_t in0_block_num_tiles, uint32_t block_size = 4>
FORCE_INLINE void transpose_tile_block(uint32_t in0_transpose_dfb_id, uint32_t in0_dfb_id) {
    DataflowBuffer in0_transpose_dfb(static_cast<uint16_t>(in0_transpose_dfb_id));
    DataflowBuffer in0_dfb(static_cast<uint16_t>(in0_dfb_id));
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

FORCE_INLINE void reload_from_cb_to_dst(
    uint32_t in0_dfb_id,
    uint32_t in1_dfb_id,
    uint32_t mm_partials_dfb_id,
    uint32_t mm_partials_reload_dfb_id,
    bool in1_transpose_tile,
    uint32_t out_subblock_num_tiles,
    uint32_t out_subblock_w,
    uint32_t out_subblock_h,
    uint32_t in0_block_w) {
    DataflowBuffer mm_partials_dfb(static_cast<uint16_t>(mm_partials_dfb_id));
    // mm_partials_reload_dfb_id is the CB view the reload copies through. It equals mm_partials_dfb_id
    // unless the partials CB is also read as an FPU operand elsewhere (the fused bias add reads it via
    // SrcA), in which case UnpackToDestFp32 cannot be set on it directly; instead a second buffer index
    // aliases the same SRAM with UnpackToDestFp32 set, and the reload copies through that alias while the
    // FPU consumer keeps the original view. The alias has its own read pointer, so align it with the
    // partials CB's current read position before copying.
    // Reconfigure input
    reconfig_data_format_srca(in1_dfb_id, mm_partials_reload_dfb_id);
    copy_init(mm_partials_reload_dfb_id);
    mm_partials_dfb.wait_front(static_cast<uint16_t>(out_subblock_num_tiles));

    if (mm_partials_reload_dfb_id != mm_partials_dfb_id) {
        // Only the unpacker owns cb_interface / the read pointer; keep this off the MATH/PACK threads.
        UNPACK(
            (get_local_cb_interface(mm_partials_reload_dfb_id).fifo_rd_ptr =
                 get_local_cb_interface(mm_partials_dfb_id).fifo_rd_ptr));
    }

    const uint32_t start_dst_index = 0;
    const uint32_t start_tile_index = 0;
    copy_block(mm_partials_reload_dfb_id, start_tile_index, start_dst_index, out_subblock_num_tiles);

    mm_partials_dfb.pop_front(static_cast<uint16_t>(out_subblock_num_tiles));
    // Reconfigure srcA back
    reconfig_data_format_srca(mm_partials_reload_dfb_id, in1_dfb_id);
    matmul_block_init(
        in0_dfb_id, in1_dfb_id, static_cast<uint32_t>(in1_transpose_tile), out_subblock_w, out_subblock_h, in0_block_w);
}

template <uint32_t out_subblock_w, uint32_t out_block_w>
inline void reblock_and_untilize(
    uint32_t num_out_subblocks_in_col,
    uint32_t out_subblock_num_tiles,
    uint32_t out_subblock_h,
    uint32_t interm_dfb_id,
    uint32_t out_dfb_id) {
    DataflowBuffer interm_dfb(static_cast<uint16_t>(interm_dfb_id));
    DataflowBuffer out_dfb(static_cast<uint16_t>(out_dfb_id));
    const uint32_t num_tiles_in_row_of_subblocks = mulsi3(out_subblock_num_tiles, num_out_subblocks_in_col);
    interm_dfb.wait_front(static_cast<uint16_t>(num_tiles_in_row_of_subblocks));

    uint32_t within_block_index = 0;
    for (uint32_t h = 0; h < out_subblock_h; h++) {
        uint32_t block_offset = 0;

        out_dfb.reserve_back(out_block_w);
        for (uint32_t n = 0; n < num_out_subblocks_in_col; n++) {
            tile_regs_acquire();
            for (uint32_t w = 0; w < out_subblock_w; w++) {
                const uint32_t tile_index = block_offset + within_block_index + w;
                copy_tile(interm_dfb_id, tile_index, w);
            }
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
    const bool is_worker_core = get_arg_val<uint32_t>(0) == 1;
    // if not worker core, skip
    if (not is_worker_core) {
        return;
    }
#endif

    constexpr uint32_t in0_block_w = get_compile_time_arg_val(0);        // inner block size in tiles
    constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(1);  // outer row block size (in inner row blocks)
    constexpr uint32_t in0_block_num_tiles =
        get_compile_time_arg_val(2);  // out_subblock_h*in0_block_w*in0_num_subblocks;
    constexpr uint32_t in0_subblock_num_tiles = get_compile_time_arg_val(3);  // out_subblock_h*in0_block_w
    constexpr uint32_t in1_num_subblocks =
        get_compile_time_arg_val(4);  // outer column block size (in inner column blocks)
    constexpr uint32_t in1_block_num_tiles =
        get_compile_time_arg_val(5);                               // out_subblock_w*in0_block_w* in1_num_subblocks;
    constexpr uint32_t in1_block_w = get_compile_time_arg_val(6);  // out_subblock_w*in1_num_subblocks
    constexpr uint32_t num_blocks_inner_dim = get_compile_time_arg_val(7);     // outer inner dim (in inner dim blocks)
    constexpr uint32_t num_blocks_w_dim = get_compile_time_arg_val(8);         // outer inner dim (in inner dim blocks)
    constexpr uint32_t num_blocks_h_dim = get_compile_time_arg_val(9);         // outer inner dim (in inner dim blocks)
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(10);          // inner row block size in tiles
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(11);          // inner column block size in tiles
    constexpr uint32_t out_subblock_num_tiles = get_compile_time_arg_val(12);  // out_subblock_h * out_subblock_w;
    constexpr uint32_t batch = get_compile_time_arg_val(13);                   // batch dim
    constexpr uint32_t out_block_num_tiles = get_compile_time_arg_val(14);     // number of tiles in out_block
    constexpr bool untilize_out = get_compile_time_arg_val(15);                // untilize output
    // This boolean is set when the number of batches is only known at runtime, typically based on a sparsity tensor.
    constexpr bool get_batch_from_reader = static_cast<bool>(get_compile_time_arg_val(16));
    constexpr bool in0_transpose_tile = static_cast<bool>(get_compile_time_arg_val(17));

    constexpr uint32_t out_block_w = out_subblock_w * in1_num_subblocks;

    constexpr uint32_t in0_dfb_id = in0_transpose_tile ? get_named_compile_time_arg_val("cb_in0_transposed")
                                                       : get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t in1_dfb_id = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t out_dfb_id = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t mm_partials_dfb_id = get_named_compile_time_arg_val("cb_intermed0");
    // CB view the cross-block reload copies through: the UnpackToDestFp32-marked alias of the partials
    // CB when it is also read as an FPU operand (fused bias), otherwise the partials CB itself.
#ifdef MM_PARTIALS_RELOAD_ALIAS_CB
    // The partials CB is also read as an FPU operand (fused bias) and so cannot carry UnpackToDestFp32;
    // the reload instead copies through this alias view of the same SRAM, which does carry the flag.
    constexpr uint32_t mm_partials_reload_dfb_id = MM_PARTIALS_RELOAD_ALIAS_CB;
#else
    constexpr uint32_t mm_partials_reload_dfb_id = mm_partials_dfb_id;
#endif
    constexpr uint32_t untilize_mode_out_dfb_id = untilize_out ? mm_partials_dfb_id : out_dfb_id;
    // When in0 needs to be transposed, the original data is read from cb_in0 (in0_transpose_dfb_id),
    // transposed, and the result is written to cb_in0_transposed (in0_dfb_id), which is then used
    // as input for the matmul call.
    constexpr uint32_t in0_transpose_dfb_id = get_named_compile_time_arg_val("cb_in0");

    DataflowBuffer in0_dfb(in0_dfb_id);
    DataflowBuffer in1_dfb(in1_dfb_id);
    DataflowBuffer mm_partials_dfb(mm_partials_dfb_id);
    DataflowBuffer untilize_mode_out_dfb(untilize_mode_out_dfb_id);

#ifdef FUSE_BIAS
    constexpr uint32_t bias_dfb_id = get_named_compile_time_arg_val("cb_bias");
    constexpr uint32_t bias_ntiles = get_named_compile_time_arg_val("bias_ntiles");
    constexpr uint32_t mm_out_dfb_id = mm_partials_dfb_id;
    // true: row-0 broadcast ([N] / [...,1,N]); false: elementwise add_tiles (bias has multiple M rows).
    constexpr bool row_broadcast_bias = static_cast<bool>(get_compile_time_arg_val(18));
    DataflowBuffer bias_dfb(bias_dfb_id);
#else
    constexpr uint32_t mm_out_dfb_id = untilize_mode_out_dfb_id;
#endif
    DataflowBuffer mm_out_dfb(mm_out_dfb_id);

    // Number of valid in1 columns in the last in1 subblock. For the DRAM-sharded variant the
    // planner may pad per_core_N_compute beyond per_core_N_in1_sender so that out_subblock_w can be
    // larger; the reader only pushes per_core_N_in1_sender tiles per block into cb_in1. To avoid
    // reading those non-existent (padded) cb_in1 tiles, the compute kernel narrows the matmul_block
    // call on the last in1 subblock to last_subblock_w_valid lanes. When no padding occurs this
    // equals out_subblock_w and the original full-width path is preserved.
#ifdef MATMUL_DRAM_SHARDED
    constexpr uint32_t last_subblock_w_valid = get_named_compile_time_arg_val("last_subblock_w_valid");
#else
    constexpr uint32_t last_subblock_w_valid = out_subblock_w;
#endif
    constexpr bool last_subblock_padded = last_subblock_w_valid < out_subblock_w;

#ifdef SFPU_ACTIVATION
    constexpr KernelActivation activation_type =
        static_cast<KernelActivation>(get_named_compile_time_arg_val("activation_type"));
    constexpr uint32_t activation_param0 = get_named_compile_time_arg_val("activation_param0");
    constexpr uint32_t activation_param1 = get_named_compile_time_arg_val("activation_param1");
    constexpr uint32_t activation_param2 = get_named_compile_time_arg_val("activation_param2");

#ifndef FUSE_GLU
    ActivationInitHelper<activation_type, activation_param0, activation_param1>::init();
#endif
#endif

#ifdef IN1_TRANSPOSE_TILE
    constexpr bool in1_transpose_tile = true;
#else
    constexpr bool in1_transpose_tile = false;
#endif

    constexpr bool spill = num_blocks_inner_dim > 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_dfb_id, in1_dfb_id, mm_partials_dfb_id);
    matmul_block_init(
        in0_dfb_id, in1_dfb_id, static_cast<uint32_t>(in1_transpose_tile), out_subblock_w, out_subblock_h, in0_block_w);
    for (uint32_t b = 0; b < batch; b++) {
        if constexpr (get_batch_from_reader) {
            // Check whether this batch is valid
            bool is_batch_valid = false;
            UNPACK(is_batch_valid = static_cast<bool>(mailbox_read(ckernel::ThreadId::BriscThreadId));)
            MATH(is_batch_valid = static_cast<bool>(mailbox_read(ckernel::ThreadId::BriscThreadId));)
            PACK(is_batch_valid = static_cast<bool>(mailbox_read(ckernel::ThreadId::BriscThreadId));)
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
                    pack_relu_config(ReluConfig::none());
                }
#endif

                if constexpr (batch > 1 || num_blocks_h_dim > 1 || num_blocks_w_dim > 1) {
                    pack_reconfig_data_format(mm_partials_dfb_id);
                }

                for (uint32_t block = 0; block < num_blocks_inner_dim; block++) {
                    const bool last_out = block == (num_blocks_inner_dim - 1);
// Configure packer once for pack out without Bias
#if not defined FUSE_BIAS and defined PACK_RELU
                    if (last_out) {
                        // if last block we pack the final result with relu enabled
                        pack_relu_config(ReluConfig::zero());
                    }
#endif

                    if constexpr (in0_transpose_tile) {
                        reconfig_data_format_srca(in1_dfb_id, in0_transpose_dfb_id);
                        transpose_init(in0_transpose_dfb_id);
                        pack_reconfig_data_format(in0_dfb_id);
#ifdef PACKER_L1_ACC
                        pack_reconfig_l1_acc(0);
#endif
                        transpose_tile_block<in0_block_num_tiles>(in0_transpose_dfb_id, in0_dfb_id);
                        reconfig_data_format_srca(in0_transpose_dfb_id, in1_dfb_id);
                        matmul_block_init(
                            in0_dfb_id,
                            in1_dfb_id,
                            static_cast<uint32_t>(in1_transpose_tile),
                            out_subblock_w,
                            out_subblock_h,
                            in0_block_w);
                        pack_reconfig_data_format(mm_partials_dfb_id);
                    }

                    in0_dfb.wait_front(in0_block_num_tiles);
                    in1_dfb.wait_front(in1_block_num_tiles);

                    uint32_t in0_index_subblock_offset = 0;
                    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
                        uint32_t in1_index_subblock_offset = 0;
                        for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; in1_subblock++) {
                            // When last_subblock_padded is true the last in1 subblock has
                            // (out_subblock_w - last_subblock_w_valid) padded lanes whose cb_in1 tiles were
                            // never pushed by the reader. Narrow matmul_block so the unpacker only touches
                            // tiles that exist; the padded dst lanes are left at whatever the previous
                            // operation wrote there and the output writer (BRISC) drops those columns.
                            const bool is_last_in1_subblock_padded =
                                last_subblock_padded && (in1_subblock == in1_num_subblocks - 1);
                            const uint32_t effective_subblock_w =
                                is_last_in1_subblock_padded ? last_subblock_w_valid : out_subblock_w;

                            tile_regs_acquire();
                            if (enable_reload) {
                                reload_from_cb_to_dst(
                                    in0_dfb_id,
                                    in1_dfb_id,
                                    mm_partials_dfb_id,
                                    mm_partials_reload_dfb_id,
                                    in1_transpose_tile,
                                    out_subblock_num_tiles,
                                    out_subblock_w,
                                    out_subblock_h,
                                    in0_block_w);
                            }

#ifndef SKIP_COMPUTE
                            // Compute output sub-block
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
                                pack_reconfig_data_format(mm_out_dfb_id);
#endif

#ifdef PACKER_L1_ACC
#ifdef FUSE_BIAS
                                if (block == 0) {  // no accumulation for first iteration
                                    pack_reconfig_l1_acc(0);
                                } else {
                                    pack_reconfig_l1_acc(1);
                                }
#else
                                pack_reconfig_l1_acc(0);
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
                                    pack_reconfig_l1_acc(0);
                                } else if (block == 1 || in0_transpose_tile) {
                                    // block == 1 switches accumulation on. For later blocks, the transpose stage
                                    // disabled it again, so put it back here.
                                    pack_reconfig_l1_acc(1);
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
                        // satisfying the CB API requirement that all wait_front
                        // increments on a given CB are identical.
                        for (uint32_t s = 0; s < out_block_num_tiles; s += out_subblock_num_tiles) {
                            mm_partials_dfb.wait_front(out_subblock_num_tiles);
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
                pack_relu_config(ReluConfig::zero());
#endif
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                pack_reconfig_data_format(out_dfb_id);
#endif
#ifdef PACKER_L1_ACC
                pack_reconfig_l1_acc(0);
#endif
                reconfig_data_format(in1_dfb_id, mm_partials_dfb_id, in0_dfb_id, bias_dfb_id);
                if constexpr (row_broadcast_bias) {
                    add_bcast_rows_init(mm_partials_dfb_id, bias_dfb_id);
                } else {
                    add_init(mm_partials_dfb_id, bias_dfb_id);
                }
                // Reader only pushes bias once when num_blocks_w_dim == 1;
                // the tiles stay in the CB for reuse across bh/batch iterations.
                if ((b == 0 && bh == 0) || num_blocks_w_dim > 1) {
                    bias_dfb.wait_front(bias_ntiles);
                }
#ifdef FUSE_GLU
                constexpr bool glu_is_silu = (activation_type == KernelActivation::SILU);
                MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>(
                    ckernel::sfpu::fast_glu_act_math_init)));

                // Zero-spill in-DST FUSE_GLU: zero glu_tmp_dfb L1 traffic, zero loop reconfigs/inits!
                // Supports arbitrary half_n_subblocks = in1_num_subblocks / 2 (e.g. 1 for encoder, 3 for decoder).
                // Processes gate[0..n-1] in DST[0..n-1] and up[0..n-1] in DST[n..2n-1] simultaneously (n<=4),
                // computing act(gate+b0) * (up+b1) in one fused SFPU pass and packing straight to out_dfb!
                constexpr uint32_t half_n_subblocks = in1_num_subblocks / 2u;
                constexpr uint32_t half_row_tiles   = half_n_subblocks * out_subblock_num_tiles;
                constexpr uint32_t half_bias_w      = half_n_subblocks * out_subblock_w;
                constexpr uint32_t N_FULL           = out_subblock_num_tiles / 4u;
                constexpr uint32_t N_REM            = out_subblock_num_tiles % 4u;

                for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
                    mm_partials_dfb.wait_front(2u * half_row_tiles);

                    for (uint32_t sb = 0; sb < half_n_subblocks; ++sb) {
                        untilize_mode_out_dfb.reserve_back(out_subblock_num_tiles);
                        const uint32_t g_base  = sb * out_subblock_num_tiles;
                        const uint32_t u_base  = half_row_tiles + g_base;
                        const uint32_t bg_base = sb * out_subblock_w;
                        const uint32_t bu_base = half_bias_w + bg_base;
                        uint32_t col = 0u;

                        for (uint32_t c = 0; c < N_FULL; ++c) {
                            const uint32_t off = c * 4u;
                            tile_regs_acquire();
                            for (uint32_t m = 0; m < 4u; ++m) {
                                const uint32_t idx = off + m;
                                if constexpr (row_broadcast_bias) {
                                    add_tiles_bcast_rows(mm_partials_dfb_id, bias_dfb_id, g_base + idx, bg_base + col, m);
                                    add_tiles_bcast_rows(mm_partials_dfb_id, bias_dfb_id, u_base + idx, bu_base + col, 4u + m);
                                } else {
                                    add_tiles(mm_partials_dfb_id, bias_dfb_id, g_base + idx, bg_base + col, m);
                                    add_tiles(mm_partials_dfb_id, bias_dfb_id, u_base + idx, bu_base + col, 4u + m);
                                }
                                if (++col == out_subblock_w) {
                                    col = 0u;
                                }
                            }
                            MATH((ckernel::sfpu::fast_glu_act_mul_math_block<glu_is_silu, 4u>()));
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t m = 0; m < 4u; ++m) {
                                pack_tile(m, untilize_mode_out_dfb_id);
                            }
                            tile_regs_release();
                        }

                        if constexpr (N_REM > 0u) {
                            constexpr uint32_t off = N_FULL * 4u;
                            tile_regs_acquire();
                            for (uint32_t m = 0; m < N_REM; ++m) {
                                const uint32_t idx = off + m;
                                if constexpr (row_broadcast_bias) {
                                    add_tiles_bcast_rows(mm_partials_dfb_id, bias_dfb_id, g_base + idx, bg_base + col, m);
                                    add_tiles_bcast_rows(mm_partials_dfb_id, bias_dfb_id, u_base + idx, bu_base + col, N_REM + m);
                                } else {
                                    add_tiles(mm_partials_dfb_id, bias_dfb_id, g_base + idx, bg_base + col, m);
                                    add_tiles(mm_partials_dfb_id, bias_dfb_id, u_base + idx, bu_base + col, N_REM + m);
                                }
                                if (++col == out_subblock_w) {
                                    col = 0u;
                                }
                            }
                            MATH((ckernel::sfpu::fast_glu_act_mul_math_block<glu_is_silu, N_REM>()));
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t m = 0; m < N_REM; ++m) {
                                pack_tile(m, untilize_mode_out_dfb_id);
                            }
                            tile_regs_release();
                        }

                        untilize_mode_out_dfb.push_back(out_subblock_num_tiles);
                    }

                    mm_partials_dfb.pop_front(2u * half_row_tiles);
                }
#else
                for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
                    uint32_t in1_index_subblock_offset = 0;
                    for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; in1_subblock++) {
                        // See matmul stage: the last in1 subblock has padded lanes whose bias tile was
                        // never pushed by the reader. Redirect those out-of-range bias_tile_idx reads to
                        // tile 0 of cb_bias to keep them in-bounds; the resulting padded output columns
                        // are dropped by the writer.
                        const bool is_last_in1_subblock_padded =
                            last_subblock_padded && (in1_subblock == in1_num_subblocks - 1);
                        // Redundant wait since we know data was just pushed
                        mm_partials_dfb.wait_front(out_subblock_num_tiles);
                        tile_regs_acquire();
                        for (uint32_t i = 0, j = 0; j < out_subblock_h; j++) {
#ifdef BIAS_FULL_BLOCK
                            // The bias CB holds a full [M, N] tile block. m_tile is this output tile's
                            // row within that block; bias_tile_idx is the position of the matching bias
                            // tile in the CB (row m_tile, column in1_index_subblock_offset). Only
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
                                        ? 0u              // Padded output columns with tile 0 of cb_bias added are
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
#endif  // FUSE_GLU
                if constexpr (num_blocks_w_dim > 1) {
                    bias_dfb.pop_front(bias_ntiles);
                }
#endif  // FUSE_BIAS
                if constexpr (untilize_out) {
#ifdef PACK_RELU
                    pack_relu_config(ReluConfig::none());
#endif  // PACK_RELU
#ifndef FUSE_BIAS
                    reconfig_data_format_srca(in1_dfb_id, mm_partials_dfb_id);
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                    pack_reconfig_data_format(out_dfb_id);
#endif
#ifdef PACKER_L1_ACC
                    pack_reconfig_l1_acc(0);
#endif
#endif  // FUSE_BIAS
                    pack_untilize_dest_init<out_subblock_w, out_block_w>(out_dfb_id);
                    copy_init(mm_partials_dfb_id);
                    for (uint32_t in0_subblock_i = 0; in0_subblock_i < in0_num_subblocks; ++in0_subblock_i) {
                        reblock_and_untilize<out_subblock_w, out_block_w>(
                            in1_num_subblocks, out_subblock_num_tiles, out_subblock_h, mm_partials_dfb_id, out_dfb_id);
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
                    matmul_block_init(
                        in0_dfb_id,
                        in1_dfb_id,
                        static_cast<uint32_t>(in1_transpose_tile),
                        out_subblock_w,
                        out_subblock_h,
                        in0_block_w);
                }
            }
        }
    }
#ifdef FUSE_BIAS
    // For num_blocks_w_dim == 1 the reader pushes bias once and the kernel holds it resident,
    // reusing it across all batch/bh/block iterations without popping. Pop it once here, after the
    // last use, so the CB is balanced. (For num_blocks_w_dim > 1 the per-block pop above already
    // balances each re-pushed bias block.)
    if constexpr (num_blocks_w_dim == 1) {
        bias_dfb.pop_front(bias_ntiles);
    }
#endif
}
