// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 2D compute: tt-metal's bmm_large_block_zm_fused_bias_activation.cpp reduced to what the 2D path uses
// (one output block per core, no bias / activation / transpose / untilize, batch 1), same compile-time and named
// arguments, so it is a drop-in. AMM_FAST_MM = 1 replaces the per-K-step matmul_block calls with the mm_fast.h row
// loop (one unpack call and one MOP run per subblock row and K-block).
// Spill (several K-blocks): every block's subblock is packed into fp32 partials; with PACKER_L1_ACC the packer adds
// it in L1 from the second block on, and the last block reloads the sum into Dst and packs the bf16 output (as
// tt-metal); without it every block after the first reloads the partials.
// Fused activation (host defines): AMM_PACK_RELU turns the packer's ReLU on for the last K block's bf16 packs only;
// AMM_SFPU_ACT runs the activation on the pack thread over each output subblock of the last K block, after the
// partials are reloaded and the last block is added, right before the pack (amm_act.h epi_pack: tt-metal's
// apply_activation_from_pack, plus the bf16-grade forms AMM_ACT_FAST).
// AMM_SWIGLU (a paired weight; the host keeps every subblock width even): the pack thread folds each gate / up pair of
// the last K block's subblock into its gate tile (amm_act.h) and packs those only, so out_cb gets sh x sw / 2 tiles per
// subblock (the writers get halved output geometry from the host). Output dtype = out_cb's (bf16 or fp32).
// AMM_FASTBLK (host: AMM_2D_FASTBLK=1, with PACKER_L1_ACC only): the partials CB is reserved once (whole block) at block
// 0, every subblock is packed out of order to its fixed tile offset (L1 accumulation as before) and the block is pushed
// once, after block nb - 2; the unpacker no longer waits for / pops each block's partials. That per-block handshake
// drained the unpack -> math -> pack pipeline at every K block (~300-390 cycles per block, MEAS_cp s8). The last block's
// reload reads the same tiles in the same order.
// AMM_REM_W (= r, host define, AMM_2D_REM=1; F2 2026-11-24): pcn = q x sw + r columns per core. Each subblock row is q
// full-width subblocks plus one remainder subblock of r columns (in1_num_subblocks = q + 1), instead of a narrower
// divisor width for all of them (a prime pcn forced 1x1). One-row subblocks and the mm_fast.h row loop only: the row MOP's
// tile count is re-programmed at each width change (amm::row_mop_set_ct), unpack_row takes the width per call. The
// partials stay compact (r tiles for the remainder); the output CB keeps one full sw-wide slot per subblock (sh x sw
// tiles reserved and pushed, the remainder's r tiles first), so the writers read the remainder as the padded last
// subblock they already handle (host: last subblock width r, skip of sw - r tiles), on every core.
// AMM_BIAS (= the scratch CB; NAT 2026-12-04): a fused bias (cb_bias: this core's pcn bias tiles, multicast by the in1
// sender after the K loop, tt-metal's FUSE_BIAS data movement). In the last K block each subblock's fp32 result is
// packed to the scratch CB, added to the bias row (add_tiles_bcast_rows, row 0 broadcast) back into Dst, then the
// epilogue and the pack; the matmul configuration is restored for the next subblock.
// AMM_TERN (= 1: b [M, N], 2: b one row [1, N]; GCL5 C9, DESIGN.md 2.76): tt-metal's fused addcmul, out = a + s (y +
// bias) b (tt-metal's add_bias_and_addcmul_block order). The in0 RISC reads this core's block of a (cb_ta) and b (cb_tb)
// (amm_tern.h). In the last K block each subblock's result is packed to the scratch CB AMM_TERN_TMP (+ the bias row and
// packed again with AMM_BIAS), then Dst = scratch x b (bcast rows / eltwise), x s (SFPU, AMM_TERN_SC = the fp32 bits),
// + a (dest reuse: Dst -> SrcA), packed to the output; the matmul's configuration is restored for the next subblock.
// AMM_DSTRES (PV4, host: the batched program when a core's output block is one subblock): the subblock stays in Dst
// (fp32) across the K blocks: Dst is acquired at block 0, every block's matmul accumulates into it, and only the last
// block commits and packs the output. No fp32 partials are packed per block and none are reloaded (the reload measured
// 296-413 unpacker cycles at one or two tiles: srcA reconfiguration, copy and matmul inits, the copy; DESIGN 2.104).
// AMM_RESID (X2, the fused matmul + reduce-scatter's steps 2-4): out = a @ W + R, R (bf16, cb_resid, the whole output
// block in subblock order) packed onto the fp32 partials with L1 accumulation at the end of block nb - 2.
// AMM_HB0 (= h = in0_block_w / 2; NAT29, DESIGN.md 2.115): K block 0 arrives in two half-depth parts in its slot (in0:
// the part's bh x h tiles row-major, part b after part a; in1: K rows [0, h), then [h, 2h)) and is computed in two
// passes, so the K loop runs num_blocks + 1 passes: pass 0 = part a (waits for its half only), pass 1 = part b, pass
// p >= 2 = block p - 1. The partials' logic counts passes as blocks. One output block per core, one phase.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"
#include "mm_fast.h"
#if defined(AMM_BIAS) || defined(AMM_TERN)
#include "api/compute/bcast.h"
#endif
#ifdef AMM_TERN
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
// AMM_IN1_TR (NAT): the weight is stored [N, K] (transpose_b read in place): each in1 tile is transposed in the unpacker
// (matmul_block's transpose argument, tt-metal's transpose_b); the row loop (AMM_FAST_MM) does not transpose
#ifndef AMM_IN1_TR
#define AMM_IN1_TR 0
#endif
#if AMM_IN1_TR && defined(AMM_FAST_MM)
#error "AMM_IN1_TR needs matmul_block (no AMM_FAST_MM)"
#endif
#ifndef AMM_FAST_MM
#define AMM_FAST_MM 0
#endif
// BLK (DESIGN.md 2.46): AMM_IN1_TRB8 = q: the [N, K] weight's K-strip read (q = ibw / 8 tiles per bank and column)
#if defined(AMM_IN1_TRB8) && (!AMM_IN1_TR || AMM_FAST_MM)
#error "AMM_IN1_TRB8 needs the transposed matmul_block path"
#endif
#if defined(AMM_SFPU_ACT) || defined(AMM_SWIGLU)
#include "amm_act.h"
#endif
// AMM_MATH_ACT (NAT12, DESIGN.md "Native epilogue"): any other ttnn unary op by tt-metal's own SFPU defines on the math
// thread (amm_epi.h, GCB4's shared code): AMM_MATH_EPI(n) = the op's init, then SFPU_OP_FUNC_ACTIVATION over the final
// subblock's Dst tiles right before its commit (after the fused bias), as tt-metal's bmm_large_block_zm_fused_bias_
// activation; then the matmul's own init again for the next subblock (the SFPU init reprograms ADDR_MOD_6 for some ops,
// which the row MOP uses). Never with AMM_SFPU_ACT / AMM_SWIGLU / AMM_PACK_RELU (amm_epi.h #error).
#include "amm_epi.h"
// AMM_OUT_RM (NAT12b / NAT19, = the row-major CB's index; amm_rm.h): the last K block's final subblocks are packed as
// for a tiled output into cb_out (one subblock row); after each subblock row's last subblock, amm_rm::untilize_rows
// turns its tile rows into row-major rows of the row-major CB (the whole block; the writers write row pages while the
// next subblock row computes), then the matmul's configuration is restored. One output block per core
#ifdef AMM_OUT_RM
#include "amm_rm.h"
#if defined(AMM_SWIGLU) || defined(AMM_NOB) || defined(AMM_SPARSE) || defined(XRS_NPH) || defined(AMM_RESID) || \
    defined(AMM_TERN)
#error "AMM_OUT_RM: one output block per core, no SwiGLU fold, no addcmul"
#endif
#endif
// AMM_IN0_TR (NAT-4, transpose_a): the activation tensor is [K, M]; the in0 reader swaps its tile strides and each K
// block's in0 tiles (cb_in0, as read) are transposed into cb_in0_transposed before the block's matmul (tt-metal's
// transpose_tile_block, 4 tiles per Dst acquire), which then reads them as in0
#ifdef AMM_IN0_TR
#include "api/compute/transpose.h"
#define AMM_IN0_TR_ON 1
// NAT15 (DESIGN.md 2.75, §4 NAT8-3): AMM_TR_TDIM (host: a weight in 32x16 tiles) switches the packer between the 4-face
// in0 tiles of the transpose pass and the 2-face [32, 16] partials / output tiles with its tile-dimension reconfig
// (pack_reconfig_data_format<true>: llk_pack_init reprograms the pack MOP for the CB's face count). The plain reconfig
// sets formats and the face-count registers but keeps the MOP that mm_block_init built for 2-face tiles, so the pass
// packed half of each transposed in0 tile (exabox 292611 QB2: transpose_a PCC -0.005)
#ifdef AMM_TR_TDIM
#define AMM_TR_PRC(cb) pack_reconfig_data_format<true>(cb)
#else
#define AMM_TR_PRC(cb) pack_reconfig_data_format(cb)
#endif
#else
#define AMM_IN0_TR_ON 0
#endif
#ifndef AMM_REM_W
#define AMM_REM_W 0
#endif
#if AMM_REM_W && defined(AMM_RESID)
#error "AMM_REM_W: the AMM_RESID partials walk assumes equal subblocks"
#endif
#ifndef AMM_HB0
#define AMM_HB0 0
#endif
#if AMM_HB0 && (defined(AMM_RESID) || defined(AMM_IN0_TR) || defined(AMM_IN1_TRB8) || defined(AMM_DSTRES) || \
                defined(AMM_NOB) || defined(AMM_SPARSE) || defined(XRS_NPH) || defined(AMM_TERN) || AMM_IN1_TR || \
                defined(AMM_IN0_PK))
#error "AMM_HB0: the standard program (no RESID / transpose / K-permuted / DSTRES / NOB / sparse / phases / addcmul / [N, K] / PK)"
#endif
#if defined(AMM_RESID) && !(defined(AMM_FASTBLK) && defined(PACKER_L1_ACC))
#error "AMM_RESID needs the FASTBLK L1-accumulation path (AMM_2D_FASTBLK=1, l1acc, >= 3 K blocks)"
#endif

#ifdef AMM_IN0_TR
template <uint32_t n_tiles>
inline void amm_transpose_block(uint32_t src_cb, uint32_t dst_cb) {
    constexpr uint32_t B = 4;  // Dst tiles per acquire whatever the sync mode / format
    for (uint32_t t0 = 0; t0 < n_tiles; t0 += B) {
        const uint32_t n = (t0 + B <= n_tiles) ? B : n_tiles - t0;
        cb_wait_front(src_cb, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            transpose_tile(src_cb, i, i);
        }
        tile_regs_commit();
        cb_pop_front(src_cb, n);
        cb_reserve_back(dst_cb, n);
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, dst_cb);
        }
        tile_regs_release();
        cb_push_back(dst_cb, n);
    }
}
#endif

void kernel_main() {
    constexpr uint32_t in0_block_w = get_compile_time_arg_val(0);
    constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(1);
    constexpr uint32_t in0_block_num_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t in0_subblock_num_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t in1_num_subblocks = get_compile_time_arg_val(4);
    constexpr uint32_t in1_block_num_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t in1_block_w = get_compile_time_arg_val(6);
    constexpr uint32_t num_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(10);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(11);
    constexpr uint32_t out_subblock_num_tiles = get_compile_time_arg_val(12);
    constexpr uint32_t out_block_num_tiles = get_compile_time_arg_val(14);
#ifdef AMM_IN0_TR
    constexpr uint32_t in0_raw_cb = get_named_compile_time_arg_val("cb_in0");  // as read ([K, M] tiles)
    constexpr uint32_t in0_cb = get_named_compile_time_arg_val("cb_in0_transposed");
#else
    constexpr uint32_t in0_cb = get_named_compile_time_arg_val("cb_in0");
#endif
    constexpr uint32_t in1_cb = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t out_cb = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t part_cb = get_named_compile_time_arg_val("cb_intermed0");
    constexpr bool spill = num_blocks > 1;
    static_assert(AMM_HB0 == 0 || (2 * AMM_HB0 == in0_block_w && num_blocks >= 2), "AMM_HB0: half of an even K block");
    constexpr uint32_t NBP = num_blocks + (AMM_HB0 ? 1 : 0);  // K passes (AMM_HB0: block 0 in two)
#ifdef AMM_DSTRES
    constexpr bool DSTRES = true;
    static_assert(in0_num_subblocks == 1 && in1_num_subblocks == 1 && AMM_REM_W == 0,
                  "AMM_DSTRES: one output subblock per core (it stays in Dst across the K blocks)");
#if defined(AMM_RESID) || defined(AMM_IN0_TR) || !defined(FP32_DEST_ACC_EN)
#error "AMM_DSTRES: fp32 Dst accumulation, no partials reload step (AMM_RESID) and no in0 transpose pass (AMM_IN0_TR)"
#endif
#else
    constexpr bool DSTRES = false;
#endif
#if defined(AMM_FASTBLK) && defined(PACKER_L1_ACC)
    constexpr bool FASTBLK = true;
#else
    constexpr bool FASTBLK = false;
#endif

#ifdef AMM_SFPU_ACT
    amm_act::init();  // before the hw startup, as tt-metal's bmm
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_cb, in1_cb, part_cb);
    AMM_MATH_EPI_INIT();  // (AMM_MATH_ACT only)
#ifdef AMM_SWIGLU
    amm_act::swiglu_init();  // after the hw startup, as minimal_matmul's fused SwiGLU
    constexpr uint32_t out_sub_tiles = out_subblock_num_tiles / 2;  // one output tile per gate / up pair
#else
    constexpr uint32_t out_sub_tiles = out_subblock_num_tiles;
#endif
#ifdef AMM_OUT_RM
    static_assert(AMM_REM_W == 0, "AMM_OUT_RM: whole subblocks");
    constexpr uint32_t RM_W = in1_num_subblocks * out_subblock_w;  // the block's width in tiles (one row-major tile row)
#endif
    matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, out_subblock_w, out_subblock_h, in0_block_w);
    // the row loop reuses the activation tile along a subblock row: subblocks at least as wide as tall only (taller ones
    // keep matmul_block, which reuses the weight tile down a column)
    constexpr bool FAST = AMM_FAST_MM && out_subblock_w >= out_subblock_h;
    // PK (DESIGN.md 2.103): stacked 8-row pages are read by the row MOP's SrcB walk only (mm_fast.h), not matmul_block
    static_assert(AMM_IN0_PK != 4 || FAST, "AMM_IN0_PK 4: the mm_fast.h row loop (subblocks at least as wide as tall)");
    static_assert(AMM_REM_W == 0 || (FAST && out_subblock_h == 1 && AMM_REM_W < out_subblock_w),
                  "AMM_REM_W: one-row subblocks on the mm_fast.h row loop, remainder narrower than the subblock");
    if constexpr (FAST) {
        MATH((amm::row_mop_init<MATH_FIDELITY, true>(out_subblock_w)));
    }
    [[maybe_unused]] uint32_t cur_w = out_subblock_w;  // the row MOP's current tile count (AMM_REM_W)
#ifdef AMM_NOB
#define XRS_NPH AMM_NOB  // PF: AMM_NOB output blocks per core along M, one phase each (in0 rows of the next block)
#endif
#ifndef XRS_NPH
#define XRS_NPH 1  // X2 multi-phase reduce-scatter: phases (one output block each, same in0 rows)
#endif
#ifndef XRS_PH0
#define XRS_PH0 0  // first phase that adds a received partial (AMM_RESID)
#endif
#ifdef AMM_SPARSE
    // NWT R1 (sparse_matmul): one phase per item of this core's group; the count comes from the in1 reader-writer on
    // RISCV_0 through the TRISC mailboxes (tt-metal's batch-valid pattern, bmm_large_block_zm_fused_bias_activation.cpp)
    uint32_t nph = 0;
    UNPACK(nph = mailbox_read(ckernel::ThreadId::BriscThreadId);)
    MATH(nph = mailbox_read(ckernel::ThreadId::BriscThreadId);)
    PACK(nph = mailbox_read(ckernel::ThreadId::BriscThreadId);)
#else
    constexpr uint32_t nph = XRS_NPH;
#endif
    for (uint32_t ph = 0; ph < nph; ++ph) {
    if (ph > 0) {
        pack_reconfig_data_format(part_cb);  // the previous phase's last block packed the output format
#ifdef AMM_PACK_RELU
        pack_relu_config(ReluConfig::none());  // the previous phase's last block packed with ReLU
#endif
    }
    bool enable_reload = false;
    for (uint32_t block = 0; block < NBP; block++) {  // (block: the K pass; = the K block without AMM_HB0)
        const bool last_out = block == (NBP - 1);
        // AMM_HB0: passes 0 / 1 are block 0's parts a / b (h deep; part b's in0 tiles after part a's, its in1 rows
        // [h, 2h) of the slot); kw: this pass's K depth (the in0 row stride and the K steps)
        const bool hb_a = AMM_HB0 && block == 0, hb_b = AMM_HB0 && block == 1;
        const uint32_t kw = (hb_a || hb_b) ? uint32_t(AMM_HB0) : in0_block_w;
        if constexpr (AMM_HB0 != 0 && !FAST) {
            if (block == 0 || block == 2) {  // matmul_block's K stride changes (h, then the whole block)
                matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, out_subblock_w, out_subblock_h, kw);
            }
        }
#ifdef AMM_PACK_RELU
        if (last_out) {
            pack_relu_config(ReluConfig::zero());  // the final bf16 packs only (the partials before stay unclipped)
        }
#endif
#ifdef AMM_OUT_RM
        if (last_out) {
            amm_rm::remap_on();  // NAT19: the untilize's Dst remap, before the last block (no Dst tile live here)
        }
#endif
#ifdef AMM_IN0_TR
        {
            DeviceZoneScopedN("C_TR0");
            reconfig_data_format_srca(in1_cb, in0_raw_cb);
            transpose_init(in0_raw_cb);
            AMM_TR_PRC(in0_cb);
#ifdef PACKER_L1_ACC
            pack_reconfig_l1_acc(0);
#endif
            amm_transpose_block<in0_block_num_tiles>(in0_raw_cb, in0_cb);
            reconfig_data_format_srca(in0_raw_cb, in1_cb);
            matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, out_subblock_w, out_subblock_h, in0_block_w);
            if constexpr (FAST) {
                MATH((amm::row_mop_init<MATH_FIDELITY, true>(out_subblock_w)));
            }
            cur_w = out_subblock_w;
            AMM_TR_PRC(part_cb);
        }
#endif
        {
            DeviceZoneScopedN("C_WAIT0");
            cb_wait_front(in0_cb, hb_a ? in0_block_num_tiles / 2 : in0_block_num_tiles);
        }
        {
            DeviceZoneScopedN("C_WAIT1");
            cb_wait_front(in1_cb, hb_a ? in1_block_num_tiles / 2 : in1_block_num_tiles);
        }
        uint32_t in0_off = hb_b ? in0_block_num_tiles / 2 : 0;
        const uint32_t in1_k0 = hb_b ? uint32_t(AMM_HB0) * in1_block_w : 0;  // (AMM_HB0: part b's first in1 row)
        uint32_t part_off = 0;  // FASTBLK: this subblock's tile offset in the block of partials
        for (uint32_t sbr = 0; sbr < in0_num_subblocks; sbr++) {
            uint32_t in1_off = 0;
            for (uint32_t sbc = 0; sbc < in1_num_subblocks; sbc++) {
                // this subblock's width and tile count (the remainder subblock is the last of the row)
                const uint32_t sw_ = (AMM_REM_W && sbc == in1_num_subblocks - 1) ? AMM_REM_W : out_subblock_w;
                const uint32_t nt_ = out_subblock_h * sw_;
                if (!DSTRES || block == 0) {
                    tile_regs_acquire();  // (AMM_DSTRES: once per output block, held across its K blocks)
                }
                if (enable_reload) {
                    reconfig_data_format_srca(in1_cb, part_cb);
                    copy_init(part_cb);
                    cb_wait_front(part_cb, nt_);
                    copy_block(part_cb, 0, 0, nt_);
                    cb_pop_front(part_cb, nt_);
                    reconfig_data_format_srca(part_cb, in1_cb);
                    matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, sw_, out_subblock_h, kw);
                    if constexpr (FAST) {
                        MATH((amm::row_mop_init<MATH_FIDELITY, true>(sw_)));
                    }
                    cur_w = sw_;
                }
                if constexpr (AMM_REM_W != 0) {
                    if (sw_ != cur_w) {
                        MATH((amm::row_mop_set_ct<MATH_FIDELITY, true>(sw_)));
                        cur_w = sw_;
                    }
                }
#if defined AMM_SKIP_MM  // experiment: data movement and packing only
#else
                if constexpr (FAST) {
                    DeviceZoneScopedN("C_MM");
                    for (uint32_t t = 0; t < out_subblock_h; ++t) {
                        UNPACK((amm::unpack_row(
                            in0_cb,
                            in1_cb,
                            in0_off + t * kw,
                            in1_k0 + in1_off,
                            sw_,
                            kw,
                            in1_block_w)));
                        MATH((amm::row_k_block(t * sw_, kw)));
                    }
                } else {
                    DeviceZoneScopedN("C_MM");
#ifdef AMM_IN1_TRB8
                    // BLK (DESIGN.md 2.46): the in1 block is column-major and K-permuted (one subblock column per
                    // column, sw = 1): K row k of column in1_off sits at in1_off ibw + (k % 8) q + k / 8
                    uint32_t in0_index = in0_off;
                    for (uint32_t k = 0; k < in0_block_w; ++k) {
                        matmul_block(
                            in0_cb, in1_cb, in0_index, in1_off * in0_block_w + (k & 7) * AMM_IN1_TRB8 + (k >> 3), 0,
                            AMM_IN1_TR, out_subblock_w, out_subblock_h, in0_block_w);
                        in0_index++;
                    }
#else
                    uint32_t in0_index = in0_off, in1_index = in1_k0 + in1_off;
                    for (uint32_t k = 0; k < kw; ++k) {
                        matmul_block(
                            in0_cb, in1_cb, in0_index, in1_index, 0, AMM_IN1_TR, out_subblock_w, out_subblock_h,
                            kw);
                        in0_index++;
                        in1_index += in1_block_w;
                    }
#endif
                }
#endif
                if constexpr (DSTRES) {
                    if (!last_out) {  // the sum stays in Dst: no commit, no partials pack
                        part_off += nt_;
                        in1_off += sw_;
                        continue;
                    }
                }
#if defined(AMM_MATH_ACT) && !defined(AMM_BIAS)
                if (last_out) {  // NAT12: the activation on the final Dst tiles (with a bias: after it, below)
                    AMM_MATH_EPI(nt_);  // (its init first: amm_epi.h)
                    // the SFPU init's address modes (ADDR_MOD_7, and 6 for some ops: the row MOP's) -> the matmul's
                    // configuration back for the next subblock, as the bias pass does
                    matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, sw_, out_subblock_h, in0_block_w);
                    if constexpr (FAST) {
                        MATH((amm::row_mop_init<MATH_FIDELITY, true>(sw_)));
                    }
                    cur_w = sw_;
                }
#endif
                tile_regs_commit();
                DeviceZoneScopedN("C_PACK");
#ifdef AMM_TERN
                if (last_out) {
                    // GCL5 (C9): out = a + s (y + bias) b on this subblock
                    constexpr uint32_t ttmp_cb = AMM_TERN_TMP;
                    constexpr uint32_t ta_cb = get_named_compile_time_arg_val("cb_ta");
                    constexpr uint32_t tb_cb = get_named_compile_time_arg_val("cb_tb");
                    constexpr uint32_t TPCN = AMM_TERN_PCN;
                    // the subblock's sum -> the scratch CB (the Dst's format)
                    cb_reserve_back(ttmp_cb, nt_);
                    tile_regs_wait();
                    pack_reconfig_data_format(ttmp_cb);
#ifdef PACKER_L1_ACC
                    pack_reconfig_l1_acc(0);
#endif
                    for (uint32_t i = 0; i < nt_; ++i) {
                        pack_tile(i, ttmp_cb);
                    }
                    tile_regs_release();
                    cb_push_back(ttmp_cb, nt_);
                    if (sbr == 0 && sbc == 0) {
                        cb_wait_front(ta_cb, AMM_TERN_PCM * TPCN);
                        cb_wait_front(tb_cb, AMM_TERN == 2 ? TPCN : AMM_TERN_PCM * TPCN);
                    }
#ifdef AMM_BIAS
                    constexpr uint32_t bias_cb = get_named_compile_time_arg_val("cb_bias");
                    // + the bias row of each column, packed back to the scratch CB
                    if (sbr == 0 && sbc == 0) {
                        cb_wait_front(bias_cb, in1_block_w);
                    }
                    reconfig_data_format(in1_cb, ttmp_cb, in0_cb, bias_cb);
                    add_bcast_rows_init(ttmp_cb, bias_cb);
                    cb_wait_front(ttmp_cb, nt_);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < nt_; ++i) {
                        add_tiles_bcast_rows(ttmp_cb, bias_cb, i, in1_off + i % sw_, i);
                    }
                    tile_regs_commit();
                    cb_pop_front(ttmp_cb, nt_);
                    cb_reserve_back(ttmp_cb, nt_);
                    tile_regs_wait();
                    for (uint32_t i = 0; i < nt_; ++i) {
                        pack_tile(i, ttmp_cb);
                    }
                    tile_regs_release();
                    cb_push_back(ttmp_cb, nt_);
                    reconfig_data_format_srcb(bias_cb, tb_cb);
#else
                    reconfig_data_format(in1_cb, ttmp_cb, in0_cb, tb_cb);
#endif
                    // x b
#if AMM_TERN == 2
                    mul_bcast_rows_init(ttmp_cb, tb_cb);
#else
                    mul_init(ttmp_cb, tb_cb);
#endif
                    cb_wait_front(ttmp_cb, nt_);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < nt_; ++i) {
#if AMM_TERN == 2
                        mul_tiles_bcast_rows(ttmp_cb, tb_cb, i, in1_off + i % sw_, i);
#else
                        mul_tiles(ttmp_cb, tb_cb, i, (sbr * out_subblock_h + i / sw_) * TPCN + in1_off + i % sw_, i);
#endif
                    }
                    // x s (SFPU, in Dst; nothing for s = 1)
                    if constexpr (uint32_t(AMM_TERN_SC) != 0x3f800000u) {
                        binop_with_scalar_tile_init();
                        for (uint32_t i = 0; i < nt_; ++i) {
                            mul_unary_tile(i, AMM_TERN_SC);
                        }
                    }
                    // + a (Dst -> SrcA, a -> SrcB)
                    reconfig_data_format_srcb(tb_cb, ta_cb);
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(ta_cb);
                    for (uint32_t i = 0; i < nt_; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            ta_cb, (sbr * out_subblock_h + i / sw_) * TPCN + in1_off + i % sw_, i);
                    }
                    tile_regs_commit();
                    cb_pop_front(ttmp_cb, nt_);
                    cb_reserve_back(out_cb, out_sub_tiles);
                    pack_reconfig_data_format(ttmp_cb, out_cb);
                    tile_regs_wait();
                    pack_block(0, out_cb, nt_);
                    tile_regs_release();
                    cb_push_back(out_cb, out_sub_tiles);
                    // the matmul's configuration for the next subblock
                    reconfig_data_format(ttmp_cb, in1_cb, ta_cb, in0_cb);
                    matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, sw_, out_subblock_h, in0_block_w);
                    if constexpr (FAST) {
                        MATH((amm::row_mop_init<MATH_FIDELITY, true>(sw_)));
                    }
                    cur_w = sw_;
                } else
#endif
#if defined(AMM_BIAS) && !defined(AMM_TERN)
                if (last_out) {
                    constexpr uint32_t bias_cb = get_named_compile_time_arg_val("cb_bias");
                    constexpr uint32_t btmp_cb = AMM_BIAS;
                    // the subblock's fp32 sum -> the scratch CB (no ReLU on this pack)
                    cb_reserve_back(btmp_cb, nt_);
                    tile_regs_wait();
#ifdef AMM_PACK_RELU
                    pack_relu_config(ReluConfig::none());
#endif
                    pack_reconfig_data_format(btmp_cb);
#ifdef PACKER_L1_ACC
                    pack_reconfig_l1_acc(0);
#endif
                    for (uint32_t i = 0; i < nt_; ++i) {
                        pack_tile(i, btmp_cb);
                    }
                    tile_regs_release();
                    cb_push_back(btmp_cb, nt_);
                    // + the bias row of each column -> Dst
                    if (sbr == 0 && sbc == 0) {
                        cb_wait_front(bias_cb, in1_block_w);
                    }
                    reconfig_data_format(in1_cb, btmp_cb, in0_cb, bias_cb);
                    add_bcast_rows_init(btmp_cb, bias_cb);
                    cb_wait_front(btmp_cb, nt_);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < nt_; ++i) {
                        add_tiles_bcast_rows(btmp_cb, bias_cb, i, in1_off + i % sw_, i);
                    }
                    AMM_MATH_EPI(nt_);  // NAT12 (AMM_MATH_ACT; its init first: amm_epi.h)
                    tile_regs_commit();
                    cb_pop_front(btmp_cb, nt_);
                    cb_reserve_back(out_cb, out_sub_tiles);
                    pack_reconfig_data_format(btmp_cb, out_cb);
#ifdef AMM_PACK_RELU
                    pack_relu_config(ReluConfig::zero());
#endif
#if defined(AMM_SFPU_ACT)
                    amm_act::epi_pack<1>(nt_, out_cb);
#elif defined(AMM_SWIGLU)
                    // GCL4 (F22): the bias, then each gate / up pair folded (tt-metal's fused SwiGLU adds the bias first)
                    amm_act::epi_pack<2>(nt_, out_cb);
#else
                    tile_regs_wait();
                    pack_block(0, out_cb, nt_);
#endif
                    tile_regs_release();
                    cb_push_back(out_cb, out_sub_tiles);
                    // the matmul's configuration for the next subblock
                    reconfig_data_format(btmp_cb, in1_cb, bias_cb, in0_cb);
                    matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, sw_, out_subblock_h, in0_block_w);
                    if constexpr (FAST) {
                        MATH((amm::row_mop_init<MATH_FIDELITY, true>(sw_)));
                    }
                    cur_w = sw_;
                } else
#endif
                if (last_out) {
                    cb_reserve_back(out_cb, out_sub_tiles);
#if defined(AMM_SWIGLU) || defined(AMM_SFPU_ACT)
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                    pack_reconfig_data_format(out_cb);
#endif
#ifdef PACKER_L1_ACC
                    pack_reconfig_l1_acc(0);
#endif
#ifdef AMM_SWIGLU
                    amm_act::epi_pack<2>(nt_, out_cb);
#else
                    amm_act::epi_pack<1>(nt_, out_cb);
#endif
#else
                    tile_regs_wait();
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                    pack_reconfig_data_format(out_cb);
#endif
#ifdef PACKER_L1_ACC
                    pack_reconfig_l1_acc(0);
#endif
                    pack_block(0, out_cb, nt_);
#endif
                    tile_regs_release();
                    cb_push_back(out_cb, out_sub_tiles);
                } else if constexpr (FASTBLK) {
                    if (block == 0 && part_off == 0) {
                        cb_reserve_back(part_cb, out_block_num_tiles);  // once: the whole block, pushed after nb - 2
                    }
                    tile_regs_wait();
                    if (block == 0) {
                        pack_reconfig_l1_acc(0);
                    } else if (block == 1 || (AMM_IN0_TR_ON && part_off == 0)) {
                        pack_reconfig_l1_acc(1);  // (NAT-4: the transpose pass turned it off for its packs)
                    }
                    for (uint32_t i = 0; i < nt_; ++i) {
                        pack_tile<true>(i, part_cb, part_off + i);
                    }
                    tile_regs_release();
                    if (block == NBP - 2 && part_off + nt_ == out_block_num_tiles) {
#ifdef AMM_RESID
                        if (ph >= XRS_PH0)
                        // X2 reduce-scatter step (AMM_RESID): add the received partial R (bf16, this core's output
                        // block in subblock order, cb_resid) into the fp32 partials before the last K block. Each R
                        // subblock is copied into Dst and packed onto the partials with the packer's L1 accumulation
                        // (on since block 1), so the last block reloads (sum of K blocks 0..nb-2) + R and the output
                        // is a @ W + R. Needed only here, at the end of the K loop: the transfer of R overlaps it.
                        {
                            DeviceZoneScopedN("C_RESID");
                            constexpr uint32_t resid_cb = get_named_compile_time_arg_val("cb_resid");
                            cb_wait_front(resid_cb, out_block_num_tiles);
                            reconfig_data_format_srca(in1_cb, resid_cb);
                            copy_init(resid_cb);
                            for (uint32_t s = 0; s < out_block_num_tiles; s += out_subblock_num_tiles) {
                                tile_regs_acquire();
                                copy_block(resid_cb, s, 0, out_subblock_num_tiles);
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t i = 0; i < out_subblock_num_tiles; ++i) {
                                    pack_tile<true>(i, part_cb, s + i);
                                }
                                tile_regs_release();
                            }
                            cb_pop_front(resid_cb, out_block_num_tiles);
                            reconfig_data_format_srca(resid_cb, in1_cb);
                            matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, out_subblock_w, out_subblock_h, in0_block_w);
                            if constexpr (FAST) {
                                MATH((amm::row_mop_init<MATH_FIDELITY, true>(out_subblock_w)));
                            }
                        }
#endif
                        cb_push_back(part_cb, out_block_num_tiles);
                    }
                } else {
                    cb_reserve_back(part_cb, nt_);
                    tile_regs_wait();
#ifdef PACKER_L1_ACC
                    if (block == 0) {
                        pack_reconfig_l1_acc(0);
                    } else if (block == 1 || (AMM_IN0_TR_ON && part_off == 0)) {
                        pack_reconfig_l1_acc(1);
                    }
#endif
                    pack_block(0, part_cb, nt_);
                    tile_regs_release();
                    cb_push_back(part_cb, nt_);
                }
#ifdef AMM_OUT_RM
                if (last_out && sbc == in1_num_subblocks - 1) {
                    // NAT19: this subblock row (out_subblock_h tile rows of RM_W tiles in cb_out) untilized into the
                    // row-major CB, then the matmul's unpack / math / pack configuration back for the next one
                    DeviceZoneScopedN("C_RMR");
                    amm_rm::untilize_rows<out_subblock_w, out_subblock_h, RM_W,
                                          AMM_RM_FAST && RM_W >= 2 && (out_subblock_h == 1 || out_subblock_w == RM_W)>(
                        out_cb, AMM_OUT_RM, 1);
                    pack_reconfig_data_format(out_cb);
#ifdef PACKER_L1_ACC
                    pack_reconfig_l1_acc(0);
#endif
#ifdef AMM_PACK_RELU
                    pack_relu_config(ReluConfig::zero());
#endif
                    reconfig_data_format(in1_cb, in0_cb);
                    matmul_block_init(in0_cb, in1_cb, AMM_IN1_TR, out_subblock_w, out_subblock_h, in0_block_w);
                    if constexpr (FAST) {
                        MATH((amm::row_mop_init<MATH_FIDELITY, true>(out_subblock_w)));
                    }
                    cur_w = out_subblock_w;
                }
#endif
                part_off += nt_;
                in1_off += sw_;
            }
            in0_off += AMM_HB0 ? out_subblock_h * kw : in0_subblock_num_tiles;
        }
#ifdef PACKER_L1_ACC
        // the partials stay in place (the packer adds into them); the last block reloads their sum
        if (DSTRES) {
        } else if (!FASTBLK && block < NBP - 2) {
            for (uint32_t s = 0; s < in0_num_subblocks; ++s) {
                for (uint32_t c = 0; c < in1_num_subblocks; ++c) {
                    const uint32_t n_ = out_subblock_h * ((AMM_REM_W && c == in1_num_subblocks - 1) ? AMM_REM_W
                                                                                                   : out_subblock_w);
                    cb_wait_front(part_cb, n_);
                    cb_pop_front(part_cb, n_);
                }
            }
        }
        if (block == NBP - 2 && !DSTRES) {
            enable_reload = true;
        }
#else
        if constexpr (spill && !DSTRES) {
            enable_reload = true;
        }
#endif
        if (!hb_a) {  // (AMM_HB0: block 0's slot after its part b)
            cb_pop_front(in0_cb, in0_block_num_tiles);
            cb_pop_front(in1_cb, in1_block_num_tiles);
        }
    }
#if defined(AMM_BIAS) && defined(AMM_BIAS_PH)
    cb_pop_front(get_named_compile_time_arg_val("cb_bias"), in1_block_w);  // SPM: one bias row per phase (item)
#endif
    }  // phases
#if defined(AMM_BIAS) && !defined(AMM_BIAS_PH)
    cb_pop_front(get_named_compile_time_arg_val("cb_bias"), in1_block_w);
#endif
#ifdef AMM_TERN
    cb_pop_front(get_named_compile_time_arg_val("cb_ta"), AMM_TERN_PCM * AMM_TERN_PCN);
    cb_pop_front(get_named_compile_time_arg_val("cb_tb"), AMM_TERN == 2 ? AMM_TERN_PCN : AMM_TERN_PCM * AMM_TERN_PCN);
#endif
#ifdef AMM_PACK_RELU
    pack_relu_config(ReluConfig::none());
#endif
}
