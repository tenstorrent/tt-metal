// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc. (derived from
// reader_bmm_tile_layout_in1_sender_writer_padding.cpp)
//
// Copy of tt-metal's reader_bmm_tile_layout_in1_sender_writer_padding.cpp (2D multicast matmul, in1 sender +
// output writer), unchanged except for the IN1_STRIPS path: in1 is read from the automatmul 32-strip weight layout
// (8 DRAM banks x 4 contiguous K-major strips) instead of an interleaved [K, N] tensor. This core column's
// N range is a list of segments (bank, address of row 0, row stride, tiles); every K row of a segment is one
// contiguous read.
// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: A Metal 2.0 fork of this kernel lives beside it, as
// reader_bmm_tile_layout_in1_sender_writer_padding_metal2.cpp. Ops ported to Metal 2.0 bind the fork; this
// file serves the consumers still on the legacy API. Until the last of them migrates and this
// file is retired, changes here likely belong in the fork too.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#if defined(XRS_PZ) || defined(PROFILE_KERNEL)
#include "api/debug/kernel_profiler.hpp"
#endif
// NAT23 zone stamps (device-profiler builds only, PROFILE_KERNEL; nothing otherwise): the in1 sender's block phases,
// I1_RSV (its CB slot), I1_BAR (the read barrier after the block's issue: interleaved / natural-order reads),
// I1_SEMW (the receivers' ready count) and I1_MC (the block's multicast and flag)
#if defined(PROFILE_KERNEL)
#define AMM_I1Z(n) DeviceZoneScopedN(n)
#else
#define AMM_I1Z(n)
#endif
#include "api/debug/assert.h"
#include "hostdevcommon/common_values.hpp"
#include "tt_mm2d_worker_sync.hpp"  // automatmul copy of tt-metal worker_sync_utils.hpp (DESIGN.md: own kernel copies)
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/remote_circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#ifdef AMM_RD1
#include "amm_rd1.h"  // FAB (DESIGN.md 2.41 item 4): under AMM_RD1 the weight / bias DRAM reads <= 1 KiB per command on NoC1
#endif
// AMM_OUT_PERM_WB (automatmul define, = Wb): the weight is a DRAM-interleaved tensor read in place as a DRAM-sharded
// one, so the program computes the output columns in bank-major order: computed column c = b * Wb + j is output column
// b + 8 j. Every output page id (row * NF + c, NF = out_tensor_stride_h) is remapped before the write.
#ifdef AMM_OUT_PERM_WB
#define AMM_OPAGE(p, nf) ((p) / (nf) * (nf) + (((p) % (nf)) % AMM_OUT_PERM_WB) * 8 + ((p) % (nf)) / AMM_OUT_PERM_WB)
#else
#define AMM_OPAGE(p, nf) (p)
#endif
#ifdef AMM_NOB
#include "amm_ob_wr.h"  // PF: several output blocks per core, writes interleaved with the next block's K loop
#ifndef AMM_OB_Q
#define AMM_OB_Q 1
#endif
#endif
#ifdef XRS_SIG
// KRN (DESIGN.md 2.41, the collectives fix): with AMM_OUT_POSTED the caller runs amm_fence.finish() first (every write
// of the phase complete: per bank written, a 64 B read of the last 64 B written there, same door and VC, then the read
// barrier); the reads land in AMM_FENCE_CB (128 B, dedicated: the out CB may already hold the next phase's tiles).
#if defined(AMM_OUT_POSTED) && !defined(AMM_FENCE_CB)
#error "XRS_SIG with AMM_OUT_POSTED needs AMM_FENCE_CB (the fence reads' scratch)"
#endif
#if defined(AMM_OUT_POSTED) && defined(AMM_NOB)
#error "XRS_SIG with AMM_OUT_POSTED: interleaved output blocks (AMM_NOB) would signal before the phase's writes issue"
#endif
// X2: after a phase's output block is written (every write acked), one increment of the RS workers' "written" counter
// (program semaphore XRS_WSEM on each of the 4 worker cores, NoC coordinates XRS_WXY = x0, y0, x1, y1, ...)
inline void xrs_signal_written() {
    noc_async_write_barrier();
#ifdef XRS_PZ
    DeviceTimestampedData("PH_WR", 0);  // X3 profiling: this core's phase output is in DRAM
#endif
    constexpr uint32_t xy[] = {XRS_WXY};  // X4: 4 RS workers, + 4 finishers (FusedRSD)
    const uint32_t a = get_semaphore(XRS_WSEM);
    for (uint32_t i = 0; i < sizeof(xy) / sizeof(xy[0]) / 2; ++i) {
        noc_semaphore_inc(get_noc_addr(xy[2 * i], xy[2 * i + 1], a), 1);
    }
}
#endif
// ISR-7 (AMM_OUT_WVC, host: a DRAM output): where this kernel writes on NoC1, pages of banks 4-7 (NoC1 doors at x = 9)
// go on static VC 3 and banks 0-3 (x = 0) on NOC_UNICAST_WRITE_VC, as amm_out_r1.h / astream_out.cpp: a door row's two
// NoC1 doors share its westbound links, and on one VC a page held at one door blocks the other door's pages behind it
// (wormhole head-of-line; DESIGN.md 2.18 N15, BSM2, 2.24 ISR-7). One tile per NoC per bank either way (doors unchanged).
#ifdef AMM_OUT_POSTED
// KRN (DESIGN.md 2.41): a DRAM output's pages go posted through amm_fence (amm_ow_fence.h), finished at the kernel end
#include "amm_ow_fence.h"
#define AMM_2D_OWRITE_ACC(acc, pid)                                                                                              \
    do {                                                                                                                \
        const uint32_t p_ = (pid);                                                                                      \
        amm_fence.write(dfb_out.get_read_ptr() + out_read_offset, (acc).get_noc_addr(p_), output_single_tile_size_bytes,\
                        p_ % NUM_DRAM_BANKS, AMM_OWVC(p_));                                                             \
    } while (0)
#elif defined(AMM_OUT_WVC)
#define AMM_2D_OWRITE_ACC(acc, pid)                                                                                              \
    do {                                                                                                                \
        const uint32_t p_ = (pid);                                                                                      \
        noc_async_write(dfb_out.get_read_ptr() + out_read_offset, (acc).get_noc_addr(p_), output_single_tile_size_bytes,\
                        noc_index, (noc_index == 1 && (p_ % NUM_DRAM_BANKS) >= 4) ? 3 : NOC_UNICAST_WRITE_VC);          \
    } while (0)
#else
#define AMM_2D_OWRITE_ACC(acc, pid) \
    noc.async_write(dfb_out, (acc), output_single_tile_size_bytes, {.offset_bytes = out_read_offset}, {.page_id = (pid)})
#endif

#ifdef AMM_OUT_RM
#include "amm_rm.h"  // NAT12b: a row-major output's row-page writes
#ifdef AMM_OUT_POSTED
#define FENCEPTR (&amm_fence)
#else
#define FENCEPTR ((int*)nullptr)
#endif
#ifndef AMM_OWVC
#define AMM_OWVC(p) NOC_UNICAST_WRITE_VC
#endif
#define AMM_RM_VC(r) AMM_OWVC(r)
#endif
#include "amm_icpf.h"  // ICACHE: the kernel-scoped I$ prefetcher experiment (off unless AMM_IC_PREFETCH)
#define AMM_2D_OWRITE(pid) AMM_2D_OWRITE_ACC(s, pid)
#include "amm_och.h"  // GCL4 (C8): output chunks

void kernel_main() {
    AMM_IC_PREFETCH_SCOPE;
    // READER
    uint32_t rt_args_idx = 0;
    // in1 tensor args
    const uint32_t in1_tensor_addr = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    uint32_t in1_tensor_start_tile_id = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    // in1 mcast args
    const uint32_t in1_mcast_dest_noc_start_x = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t in1_mcast_dest_noc_start_y = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t in1_mcast_dest_noc_end_x = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t in1_mcast_dest_noc_end_y = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    // sparsity args
    const uint32_t sparsity_addr = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    // WRITER
    // out tensor args
    const uint32_t out_tensor_addr = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    uint32_t out_tensor_start_tile_id = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    // padding args (READER)
    const uint32_t last_block_w = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    // padding args (WRITER)
    const uint32_t out_num_nonzero_subblocks_h = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_last_subblock_h = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t padded_block_tiles_h_skip = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_num_nonzero_subblocks_w = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_last_num_nonzero_subblocks_w = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_last_subblock_w = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t padded_subblock_tiles_addr_skip = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t padded_block_tiles_w_skip = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    // COMPILE TIME ARGS
    // READER
    // in1 tensor args
    constexpr uint32_t in1_tensor_stride_w = get_compile_time_arg_val(0);
    constexpr uint32_t in1_tensor_stride_h = get_compile_time_arg_val(1);
    constexpr uint32_t in1_tensor_next_block_stride = get_compile_time_arg_val(2);
    constexpr uint32_t in1_tensor_next_w_dim_block_stride = get_compile_time_arg_val(3);
    // in1 block args
    constexpr uint32_t in1_block_w = get_compile_time_arg_val(4);
    constexpr uint32_t in1_block_h = get_compile_time_arg_val(5);
    constexpr uint32_t in1_block_num_tiles = get_compile_time_arg_val(6);
    // in0/in1 common args
    constexpr uint32_t num_blocks_inner_dim = get_compile_time_arg_val(7);
    constexpr uint32_t num_blocks_w_dim = get_compile_time_arg_val(8);
    constexpr uint32_t num_blocks_h_dim = get_compile_time_arg_val(9);
#ifdef AMM_KMAP
    // GCL2 (DESIGN.md 2.52): the fused all-gather's matmul runs K in this die's ring order (own slice, then gather K
    // block kb of each remote slice in G block order: xfu_in0_sender.cpp); a weight read in place keeps its natural K
    // order, so K block blk reads the natural rows that block holds. AMM_KMAP_ORD: ring_order(rank), own slice first.
#if defined(AMM_IN1_COLREAD) || defined(AMM_IN1_PIPE) || defined(AMM_IN1_SPLIT) || defined(IN1_KPERM) || \
    defined(IN1_DRAM_WIDTH_SHARDED) || defined(IN1_DRAM_HEIGHT_SHARDED) || defined(IN1_SHARDED) || defined(AMM_IL_NOC1) || \
    defined(AMM_ILS)
#error "AMM_KMAP: the interleaved tile read or the strips only"
#endif
    constexpr uint32_t KM_ORD[] = {AMM_KMAP_ORD};
    constexpr uint32_t KM_KTL = AMM_KMAP_KTL, KM_KBW = AMM_KMAP_KBW, KM_NB1 = sizeof(KM_ORD) / sizeof(KM_ORD[0]) - 1;
    static_assert(KM_KTL % in1_block_h == 0 && KM_KBW % in1_block_h == 0, "AMM_KMAP: K blocks inside gather K blocks");
    auto amm_kmap = [&](uint32_t blk) -> uint32_t {  // the natural K tile of K block blk's first row
        constexpr uint32_t XKB = KM_KTL / in1_block_h, R = KM_KBW / in1_block_h;
        if (blk < XKB) {
            return KM_ORD[0] * KM_KTL + blk * in1_block_h;
        }
        const uint32_t j = blk - XKB, jb = j / R, sl = jb % KM_NB1, kb = jb / KM_NB1;
        return KM_ORD[1 + sl] * KM_KTL + kb * KM_KBW + (j - jb * R) * in1_block_h;
    };
#endif

    // in1 mcast args
    constexpr uint32_t in1_mcast_num_dests = get_compile_time_arg_val(12);
    constexpr uint32_t in1_mcast_num_cores = get_compile_time_arg_val(13);
    // batch args
    constexpr uint32_t KtNt = get_compile_time_arg_val(14);
    constexpr uint32_t batch = get_compile_time_arg_val(15);
    constexpr uint32_t bcast_B = get_compile_time_arg_val(16);
    // sparsity args
    constexpr uint32_t batchB = get_compile_time_arg_val(17);
    constexpr uint32_t sparsity_pagesize = get_compile_time_arg_val(18);

    // WRITER
    // out tensor args
    constexpr uint32_t out_tensor_stride_w = get_compile_time_arg_val(19);
    constexpr uint32_t out_tensor_stride_h = get_compile_time_arg_val(20);
    constexpr uint32_t out_tensor_next_subblock_stride_w = get_compile_time_arg_val(21);
    constexpr uint32_t out_tensor_next_subblock_stride_h = get_compile_time_arg_val(22);
    constexpr uint32_t out_tensor_next_w_dim_block_stride = get_compile_time_arg_val(23);
    constexpr uint32_t out_tensor_next_h_dim_block_stride = get_compile_time_arg_val(24);
    // out subblock args
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(25);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(26);
    constexpr uint32_t out_subblock_tile_count = get_compile_time_arg_val(27);
    // batch args
    constexpr uint32_t MtNt = get_compile_time_arg_val(28);  // if 0
    // Don't need batch; same as batch from READER args
    constexpr bool compact_output = get_compile_time_arg_val(32);

    // When sparsity is disabled, we just loop once
    constexpr uint32_t batchB_lim = batchB == 0 ? 1u : batchB;

    // Indexed/gather mode: iterate only the num_active sparse groups named by the caller's `indices`
    // operand. Each iteration gathers the weights of group indices[i] and writes its result to COMPACT
    // output slot i, so there is no sparsity scan and no skipped slot.
    //
    // The id list rides in the sparsity operand's plumbing (accessor args, `sparsity_addr` runtime arg,
    // sparsity DataflowBuffer): the sparsity mask itself is never read in this mode, so reusing those
    // slots keeps the compile-time arg layout of this shared kernel unchanged.
    //
    // Every factory that builds this kernel passes "num_active"; only the sparse matmul factory ever
    // sets it non-zero. 0 means not indexed, i.e. the unchanged dense sparsity-scan path.
    constexpr uint32_t num_active = get_named_compile_time_arg_val("num_active");
    constexpr bool use_indices = num_active > 0;
    constexpr uint32_t batch_loop_lim = use_indices ? num_active : batchB_lim;

#ifdef FUSE_BIAS
    // in3 mcast args
    const uint32_t in3_tensor_addr = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
#ifdef BIAS_PER_GROUP
    constexpr bool bias_per_group = true;
#else
    constexpr bool bias_per_group = false;
#endif
    const uint32_t in3_tensor_start_tile_id = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    constexpr uint32_t in3_tensor_stride_w = get_compile_time_arg_val(29);

    constexpr uint32_t dfb_id_in3 = get_named_compile_time_arg_val("cb_bias");
    // Use the CB page size (padded to the DRAM alignment by the factory) for DRAM reads
    // and L1 write strides, NOT the raw tile size. On Blackhole, the DRAM read alignment
    // is 64B, so a sub-64B tile (e.g. 32B for a (1,16) bf16 bias tile) cannot be read
    // directly from DRAM, and 32B-strided L1 writes land at non-64B-aligned addresses
    // that disagree with the 64B-aligned DRAM source. The factory pads the CB page to
    // 64B; the unpacker still reads the actual 32B tile from the padded page via tile
    // dims. For tiles already >= dram_alignment (e.g. 32x32 bf16 = 2048B), the page size
    // equals the tile size, so this is a no-op. Mirrors how in0/in1 readers walk at the
    // aligned stride.
    const uint32_t bias_single_tile_size_bytes = get_local_cb_interface(dfb_id_in3).fifo_page_size;

#ifndef BIAS_SHARDED
    uint32_t l1_write_addr_in3;
    // Bias accessor will be defined later after TensorAccessor args
#endif  // BIAS_SHARDED
#else
    rt_args_idx += 2;  // Skip over placeholders
#endif  // FUSE_BIAS
#ifndef OUT_SHARDED
    const uint32_t last_num_blocks_w_dim = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
#endif  // OUT_SHARDED

    constexpr bool fuse_op_all_gather = static_cast<bool>(get_compile_time_arg_val(30));
    constexpr bool fuse_op_reduce_scatter = static_cast<bool>(get_compile_time_arg_val(31));

    MatmulOpReceiver fused_op_receiver;
    OpSignaler op_signaler;
    if constexpr (fuse_op_all_gather) {
        fused_op_receiver = MatmulOpReceiver(
            false, /* wait_for_op_signal */
            rt_args_idx,
            num_blocks_inner_dim,
            in1_block_h /* tiles_per_block (in the same dimension */
        );
    } else if constexpr (fuse_op_reduce_scatter) {
        op_signaler = OpSignaler(rt_args_idx);
    }

    constexpr auto in1_args = TensorAccessorArgs<33>();
    constexpr auto sparsity_args = TensorAccessorArgs<decltype(in1_args)::next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<decltype(sparsity_args)::next_compile_time_args_offset()>();
#ifdef FUSE_BIAS
    constexpr auto bias_args = TensorAccessorArgs<decltype(out_args)::next_compile_time_args_offset()>();
    constexpr auto after_bias_offset = decltype(bias_args)::next_compile_time_args_offset();
#else
    constexpr auto after_bias_offset = decltype(out_args)::next_compile_time_args_offset();
#endif  // FUSE_BIAS

// RT and COMPILE TIME ARGS for DRAM sharded weights
#ifdef IN1_DRAM_WIDTH_SHARDED
    const uint32_t vc = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t num_dram_shards_to_read = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t dram_tensor_start_offset = get_arg_val<uint32_t>(rt_args_idx++);
    tt_l1_ptr uint32_t* in1_block_w_dram_stride_bytes =
        reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg_addr(static_cast<int>(rt_args_idx++)));
    tt_l1_ptr uint32_t* current_dram_bank_id =
        reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg_addr(static_cast<int>(rt_args_idx++)));

    constexpr uint32_t in1_dram_block_num_tiles = get_compile_time_arg_val(after_bias_offset);
    constexpr uint32_t in1_block_w_dram_bytes = get_compile_time_arg_val(after_bias_offset + 1);
#endif  // IN1_DRAM_WIDTH_SHARDED

#ifdef IN1_STRIPS
#ifndef IN1_NSLOT
#define IN1_NSLOT 1  // in1 CB slots (blocks); the one-block-ahead read needs 3
#endif
#ifdef XRS_NPH
    // X2 multi-phase reduce-scatter (batch = XRS_NPH phases): one padded segment list per phase, then the address of
    // the output the last phase writes (the earlier phases write the stacked partials at MtNt offsets)
    const uint32_t xrs_seg_idx = rt_args_idx;
    uint32_t strip_nseg = get_arg_val<uint32_t>(rt_args_idx);
    tt_l1_ptr uint32_t* strip_seg = reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg_addr(static_cast<int>(rt_args_idx + 1)));
    rt_args_idx += XRS_NPH * (1 + 4 * IN1_MAXSEG);
    const uint32_t xrs_final_addr = get_arg_val<uint32_t>(rt_args_idx++);
#else
#ifndef AMM_NOBW
#define AMM_NOBW 1  // PF: N blocks per core (num_blocks_w_dim): one padded segment list each
#endif
    const uint32_t strip_seg_idx0 = rt_args_idx;
    uint32_t strip_nseg = get_arg_val<uint32_t>(rt_args_idx++);
    tt_l1_ptr uint32_t* strip_seg = reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg_addr(static_cast<int>(rt_args_idx)));
    rt_args_idx += 4 * IN1_MAXSEG;  // the list is padded to the program's longest (a define: part of the program hash)
    rt_args_idx += (AMM_NOBW - 1) * (1 + 4 * IN1_MAXSEG);  // the other N blocks' lists
    (void)strip_seg_idx0;
#ifdef AMM_NOB
    // the full N blocks' last subblock column (AMM_NOBW > 1; the core's own last one is in the padding args above)
    const uint32_t amm_nz_w_full = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t amm_sbw_full = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t amm_skip_full = get_arg_val<uint32_t>(rt_args_idx++);
#endif
#endif
#endif  // IN1_STRIPS

#ifdef IN1_DRAM_HEIGHT_SHARDED
    constexpr uint32_t in1_KtNt_per_batch = get_compile_time_arg_val(after_bias_offset);        // K*N tiles per batch
    constexpr uint32_t in1_batches_per_bank = get_compile_time_arg_val(after_bias_offset + 1);  // batches per DRAM bank
#endif  // IN1_DRAM_HEIGHT_SHARDED

#ifdef FUSE_BIAS
#ifndef BIAS_SHARDED
    const auto s3 = TensorAccessor(bias_args, in3_tensor_addr);
#endif  // BIAS_SHARDED
#endif  // FUSE_BIAS

    constexpr uint32_t dfb_id_in1 = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t in1_single_tile_size_bytes = get_tile_size(dfb_id_in1);
    // Tiles whose size is not a multiple of the DRAM alignment are padded to it in DRAM, and the
    // interleaved in1 CB pages are sized to match (see the program factory). On the plain interleaved
    // path the NOC reads the unpadded tile of data into each padded slot and tiles are laid out /
    // multicast at the padded stride. No-op when already aligned. The sharded / DRAM-sharded paths
    // keep their natural (unpadded) stride.
    constexpr uint32_t in1_aligned_tile_size_bytes =
        (in1_single_tile_size_bytes + (DRAM_ALIGNMENT - 1)) & ~(DRAM_ALIGNMENT - 1);
#if !defined(IN1_SHARDED) && !defined(IN1_DRAM_WIDTH_SHARDED) && !defined(IN1_DRAM_HEIGHT_SHARDED) && \
    !defined(ENABLE_GLOBAL_CB)
    constexpr uint32_t in1_block_size_bytes = in1_block_num_tiles * in1_aligned_tile_size_bytes;
#else
    constexpr uint32_t in1_block_size_bytes = in1_block_num_tiles * in1_single_tile_size_bytes;
#endif

    constexpr uint32_t dfb_id_out0 = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t output_single_tile_size_bytes = get_tile_size(dfb_id_out0);

    const Noc noc;
    DataflowBuffer dfb_in1(dfb_id_in1);
    DataflowBuffer dfb_out(dfb_id_out0);
#ifdef AMM_OUT_POSTED
    AmmOwFence amm_fence;  // KRN: the posted output pages' completion (amm_ow_fence.h)
#endif
    Semaphore<> sender_sem(get_compile_time_arg_val(10));
    Semaphore<> receiver_sem(get_compile_time_arg_val(11));
#ifdef FUSE_BIAS
    DataflowBuffer dfb_in3(dfb_id_in3);
#endif

//  READER
#ifdef IN1_SHARDED
#ifdef AMM_IN1_INPLACE
    // NWT-3 (the batched mode): a weight L1-sharded by whole batches is this core's own shard, the in1 CB itself
    // (globally allocated on the shard): every batch's blocks are in place
    dfb_in1.reserve_back(in1_block_num_tiles * num_blocks_inner_dim * batch);
    dfb_in1.push_back(in1_block_num_tiles * num_blocks_inner_dim * batch);
#else
    dfb_in1.reserve_back(in1_block_num_tiles * num_blocks_inner_dim);
    dfb_in1.push_back(in1_block_num_tiles * num_blocks_inner_dim);
#endif
#elif !defined(ENABLE_GLOBAL_CB)
    uint32_t l1_write_addr_in1;

    [[maybe_unused]] const auto s1 = TensorAccessor(in1_args, in1_tensor_addr);
#endif  // IN1_SHARDED / ENABLE_GLOBAL_CB

#ifdef AMM_IN1_SPLIT
    // NWT-3 (the batched mode, a weight in L1): the NoC1 RISC (mm2d_in0_sender.cpp, AMM_IN1_SPLIT) reads the odd tiles
    // (h in1_block_w + w odd) of every in1 block into the same slot, through ILNOC1's handshake: per block this RISC
    // posts the slot address (sem AMM_IL_SEM + 1) and its count (sem AMM_IL_SEM), reads the even tiles on NoC0, and
    // pushes the block once the NoC1 RISC's count (sem AMM_IL_SEM + 2) has reached it. Both NoCs carry half of the
    // L1-to-L1 weight stream (DESIGN.md 2.43 NWT-3).
    volatile tt_l1_ptr uint32_t* amm_il_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* amm_il_addr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* amm_il_done =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));
    uint32_t amm_il_blk = 0;
#endif
#ifdef AMM_IL_NOC1
    // ILNOC1 (DESIGN.md 2.33 round 12): this core's cross-door bank (runtime arg AMM_IL_ARG; >= 8: none) is read by the
    // NoC1 RISC (in0r_il.cpp) into the same in1 block: per block this RISC posts the block's address (sem AMM_IL_SEM + 1)
    // and its count (sem AMM_IL_SEM), skips that bank's tiles, and pushes the block once the NoC1 RISC's count (sem
    // AMM_IL_SEM + 2) has reached it
    const uint32_t amm_il_xbank = get_arg_val<uint32_t>(AMM_IL_ARG);
    volatile tt_l1_ptr uint32_t* amm_il_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* amm_il_addr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* amm_il_done =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));
    uint32_t amm_il_blk = 0;
#endif
#ifdef AMM_ILS
    // NAT28 ILS (DESIGN.md 2.112): the natural-order DRAM weight read split by block columns: this RISC reads columns
    // [0, w1) of every K block (w1: runtime arg AMM_ILS_ARG), the other RISC of this core (in0r_ils.cpp, or on the corner
    // mm2d_in0_sender.cpp AMM_ILS) columns [w1, the block's valid width) on its NoC, into the same slot, through ILNOC1's
    // handshake: per block this RISC posts the slot address (sem AMM_IL_SEM + 1) and its count (sem AMM_IL_SEM), and
    // multicasts / pushes the block once its own reads have landed and the other RISC's count (sem AMM_IL_SEM + 2) has
    // reached it. Each RISC issues about half the block's tile reads (item 76's issue chain, the block-0 fill's bound).
#if defined(AMM_IN1_SPLIT) || defined(AMM_IL_NOC1) || defined(AMM_IN1_COLREAD) || defined(AMM_IN1_TRB8) || \
    defined(AMM_IN1_PIPE) || defined(IN1_STRIPS) || defined(IN1_SHARDED) || defined(ENABLE_GLOBAL_CB) || \
    defined(IN1_DRAM_WIDTH_SHARDED) || defined(IN1_DRAM_HEIGHT_SHARDED) || defined(AMM_IL_CAP)
#error "AMM_ILS: the stock interleaved tile read only"
#endif
    // Block 0 (the fill) is multicast in two parts: once rows [0, ibw / 2) of both RISCs have landed (this RISC's under
    // transaction id 1, the other RISC's count 1), they go out unlinked (no flag) while rows [ibw / 2, ibw) still land
    // (this RISC's under id 2); the rest then goes linked with the flag, as every other block. No read is issued between
    // the two (every read of the block went out before the first), none inside the link. The other RISC's count: 1
    // when block 0's first rows have landed, b + 2 when block b has (amm_il_blk + 1 here).
    [[maybe_unused]] constexpr uint32_t amm_ils_h1 = in1_block_h / 2;
    [[maybe_unused]] bool amm_ils_half = false;  // block 0's first rows already multicast
    const uint32_t amm_ils_w1 = get_arg_val<uint32_t>(AMM_ILS_ARG);
    volatile tt_l1_ptr uint32_t* amm_il_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* amm_il_addr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* amm_il_done =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));
    uint32_t amm_il_blk = 0;
#endif

#ifdef ENABLE_GLOBAL_CB
    constexpr uint32_t remote_cb_id = tt::CBIndex::c_31;
    const uint32_t in1_fifo_tiles = get_local_cb_interface(dfb_id_in1).fifo_num_pages;
#endif

    //  WRITER
#ifdef XRS_ALLSTACK
    // X4 decoupled RS (FusedRSD): every phase, the last too, goes to the stacked partials (the RS workers add and write
    // the output) and raises the workers' WRITTEN counter
    constexpr bool XRS_ALLSTACK_V = true;
#else
    constexpr bool XRS_ALLSTACK_V = false;
#endif
#ifdef XRS_NPH
    const auto s_stack = TensorAccessor(out_args, out_tensor_addr);
    const auto s_final = TensorAccessor(out_args, xrs_final_addr);
    const uint32_t xrs_out_start0 = out_tensor_start_tile_id;
#else
    const auto s = TensorAccessor(out_args, out_tensor_addr);
    AMM_OCH_SETUP(out_tensor_start_tile_id, out_tensor_stride_h)
#endif
#ifdef AMM_NOB
    // the sender's own core (grid row 0 / transposed column 0) has every block inside the tensor (host: >= 2 grid rows)
    AmmObWriter<Noc, DataflowBuffer, decltype(s)> amm_obw{noc, dfb_out, s, dfb_out.get_tile_size(),
        num_blocks_h_dim * num_blocks_w_dim, num_blocks_h_dim, AMM_OB_NSUBH, out_num_nonzero_subblocks_w, out_num_nonzero_subblocks_h, out_last_subblock_h,
        out_last_num_nonzero_subblocks_w, out_last_subblock_w, padded_subblock_tiles_addr_skip, out_subblock_tile_count,
        out_subblock_h, out_subblock_w, out_tensor_stride_h, out_tensor_next_subblock_stride_w,
        out_tensor_next_subblock_stride_h, out_tensor_next_h_dim_block_stride, out_tensor_start_tile_id,
        num_blocks_w_dim, last_num_blocks_w_dim, out_tensor_next_w_dim_block_stride, amm_nz_w_full, amm_sbw_full,
        amm_skip_full};
#ifdef AMM_OUT_POSTED
    amm_obw.fence = &amm_fence;
#endif
#endif
    // `s` is only consumed inside the `#ifndef OUT_SHARDED` write path below; mark it used so
    // sharded builds don't warn (-Wunused-but-set-variable).
#ifndef XRS_NPH
    (void)s;
#else
#define s (b + 1 == batch ? s_final : s_stack)
#endif

    // sparsity accessor
    constexpr uint32_t dfb_id_sparsity = get_named_compile_time_arg_val("cb_sparsity");
    DataflowBuffer dfb_sparsity(dfb_id_sparsity);
    const auto s_sparsity = TensorAccessor(sparsity_args, sparsity_addr);

#ifndef SKIP_MCAST
    // Set ur local VALID value, to be mcasted to destinations flag address after the data has been mcasted
    receiver_sem.set(VALID);
    // local address that will be atomically incremented by mcast receivers, to know when all receivers are ready
    // to receive the mcast

#ifdef IN1_SHARDED
    uint64_t in1_start_address = dfb_in1.get_write_ptr();
#endif  // IN1_SHARDED
#endif  // SKIP_MCAST

    uint32_t l1_write_addr_sparsity = 0;
    if constexpr (batchB > 0) {
        dfb_sparsity.reserve_back(1);
        l1_write_addr_sparsity = dfb_sparsity.get_write_ptr();
    }

    if constexpr (use_indices) {
        // Indexed/gather mode: the sparsity operand slot carries the active-group id list instead of
        // the mask. It is a single ROW_MAJOR stick (validated on the host), so one page-0 read pulls
        // in the whole list, once, for every outer batch.
        noc.async_read(s_sparsity, dfb_sparsity, sparsity_pagesize, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
    }

#ifdef IN1_DRAM_WIDTH_SHARDED
    constexpr uint32_t in1_dram_block_size_bytes = in1_dram_block_num_tiles * in1_single_tile_size_bytes;
    uint32_t in1_block_w_bytes = in1_block_w * in1_single_tile_size_bytes;
#endif  // IN1_DRAM_WIDTH_SHARDED

#ifdef IN1_DRAM_HEIGHT_SHARDED
    constexpr uint32_t in1_batch_stride_bytes = in1_KtNt_per_batch * in1_single_tile_size_bytes;
#endif  // IN1_DRAM_HEIGHT_SHARDED

#ifdef IN1_STRIPS
    // segment i covers strip_seg[4i+3] tile columns of one strip; every K row of a segment is one contiguous read
    auto strips_read = [&](uint32_t blk, uint32_t l1_base) {
#ifdef AMM_KMAP
        const uint32_t k0 = amm_kmap(blk);  // GCL2: the natural K row of this ring-order block
#else
        const uint32_t k0 = blk * in1_block_h;
#endif
#ifdef AMM_IN1_EARLY
        noc_async_read_set_trid((blk % 15) + 1);  // K10: unique among the <= 2 blocks in flight; set before the reads
#endif
        uint32_t col_off = 0;
        for (uint32_t i = 0; i < strip_nseg; ++i) {
            const uint32_t bank = strip_seg[4 * i];
            const uint32_t stride = strip_seg[4 * i + 2];
            const uint32_t nbytes = strip_seg[4 * i + 3] * in1_single_tile_size_bytes;
            const uint32_t base = strip_seg[4 * i + 1];
            uint32_t l1 = l1_base + col_off;
#ifdef IN1_KPERM
            // strip rows are permuted (AutoMatmulWeight.k_order): K row k = 8 j + b sits at row
            // ((j / R) * 8 + b) * R + j % R. Walk k incrementally: b + 1 adds R rows; b wrapping
            // to 0 moves j on (one division per 8 rows, not per row).
            uint32_t kj = k0 / 8, kbk = k0 % 8;
            uint32_t row = ((kj / IN1_KPERM_R) * 8 + kbk) * IN1_KPERM_R + kj % IN1_KPERM_R;
#else
            uint32_t row = k0;
#endif
#ifdef AMM_IN1_VCMAP
            // L1 (DESIGN.md 2.18): this segment's requests on the static VC the host chose for its door
            // (_noc.assign_vcs over the program's door crossings, 2 bits per bank), not the default read VC every
            // door shares: a request passing another door's router on its VC queues behind that door's unaccepted
            // requests (N9 P13, request head-of-line blocking)
            noc_async_read_one_packet_set_state<true>(
                get_noc_addr_from_bank_id<true>(bank, base), nbytes, (AMM_IN1_VCMAP >> (2 * bank)) & 3);
#endif
            for (uint32_t h = 0; h < in1_block_h; ++h) {
#ifdef AMM_RD1
                // FAB: the transposed program's strips on NoC1 in <= 1 KiB plain reads (NOC_CTRL keeps the VC set above)
                amm_read<true>(get_noc_addr_from_bank_id<true>(bank, base + row * stride), l1, nbytes);
#else
#ifdef AMM_IN1_VCMAP
                noc_async_read_one_packet_with_state<true>(
                    static_cast<uint32_t>(get_noc_addr_from_bank_id<true>(bank, base + row * stride)), l1);
#else
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, base + row * stride), l1, nbytes);
#endif
#endif
                l1 += in1_block_w * in1_aligned_tile_size_bytes;
#ifdef IN1_KPERM
                if (++kbk == 8) {
                    kbk = 0;
                    ++kj;
                    row = ((kj / IN1_KPERM_R) * 8) * IN1_KPERM_R + kj % IN1_KPERM_R;
                } else {
                    row += IN1_KPERM_R;
                }
#else
                ++row;
#endif
            }
            col_off += strip_seg[4 * i + 3] * in1_aligned_tile_size_bytes;
        }
#ifdef AMM_IN1_EARLY
        noc_async_read_set_trid(0);
#endif
    };
    uint32_t in1_cb_base = 0, in1_slot = 0;
    bool in1_cb_base_set = false, in1_prefetched = false;
#endif  // IN1_STRIPS

#ifdef AMM_IN1_PIPE
    // NAT round 3 (the batched mode: SKIP_MCAST, interleaved weight, IN1_NSLOT = 3): one block's reads into the slot at
    // l1 under transaction id g % 15 + 1 (at most two blocks in flight), row-major or (AMM_IN1_COLREAD) column by column
    auto in1p_read = [&](uint32_t tile0, uint32_t l1, uint32_t g) {
        noc_async_read_set_trid((g % 15) + 1);
#ifdef AMM_IN1_COLREAD
        for (uint32_t w = 0; w < in1_block_w; ++w) {
            uint32_t tid = tile0 + w * in1_tensor_stride_w;
            for (uint32_t h = 0; h < in1_block_h; ++h) {
#ifdef AMM_RD1
                amm_read_acc(s1, tid, l1 + (h * in1_block_w + w) * in1_aligned_tile_size_bytes,
                             in1_single_tile_size_bytes);  // (FAB: amm_rd1.h)
#else
                noc_async_read(s1.get_noc_addr(tid), l1 + (h * in1_block_w + w) * in1_aligned_tile_size_bytes,
                               in1_single_tile_size_bytes);
#endif
                tid += in1_tensor_stride_h;
            }
        }
#else
        for (uint32_t h = 0; h < in1_block_h; ++h) {
            uint32_t tid = tile0;
            for (uint32_t w = 0; w < in1_block_w; ++w) {
#ifdef AMM_RD1
                amm_read_acc(s1, tid, l1, in1_single_tile_size_bytes);  // (FAB: amm_rd1.h)
#else
                noc_async_read(s1.get_noc_addr(tid), l1, in1_single_tile_size_bytes);
#endif
                l1 += in1_aligned_tile_size_bytes;
                tid += in1_tensor_stride_w;
            }
            tile0 += in1_tensor_stride_h;
        }
#endif
        noc_async_read_set_trid(0);
    };
    uint32_t in1p_base = 0, in1p_slot = 0, in1p_g = 0;
    bool in1p_base_set = false, in1p_prefetched = false;
#endif  // AMM_IN1_PIPE

    for (uint32_t b = 0; b < batch; ++b) {
        uint32_t in1_batch_tile_id = in1_tensor_start_tile_id;
#ifdef XRS_NPH
        strip_nseg = get_arg_val<uint32_t>(xrs_seg_idx + b * (1 + 4 * IN1_MAXSEG));
        strip_seg = reinterpret_cast<tt_l1_ptr uint32_t*>(
            get_arg_addr(static_cast<int>(xrs_seg_idx + b * (1 + 4 * IN1_MAXSEG) + 1)));
        if (b + 1 == batch && !XRS_ALLSTACK_V) {
            out_tensor_start_tile_id = xrs_out_start0;  // the last phase writes the output tensor, same geometry
        }
#endif

#ifdef IN1_DRAM_HEIGHT_SHARDED
        // Compute DRAM bank and offset for this batch
        uint32_t in1_dram_bank_id = b / in1_batches_per_bank;
        uint32_t in1_batch_in_shard = b % in1_batches_per_bank;
        AllocatorBank<AllocatorBankType::DRAM> dram_src;
        uint32_t in1_dram_batch_offset = in1_batch_in_shard * in1_batch_stride_bytes;
#endif  // IN1_DRAM_HEIGHT_SHARDED

        if constexpr (batchB > 0 && !use_indices) {
            noc.async_read(s_sparsity, dfb_sparsity, sparsity_pagesize, {.page_id = b}, {.offset_bytes = 0});
            noc.async_read_barrier();
        }

        // Indexed/gather mode writes to compact output slots, so capture this outer batch's output
        // base and index it by the compact slot (the loop counter) each iteration.
        [[maybe_unused]] const uint32_t out_base_tile_id = out_tensor_start_tile_id;

        for (uint32_t bB = 0; bB < batch_loop_lim; ++bB) {
#ifdef BIAS_PER_GROUP
            // Per-group fused bias (sparse matmul, indexed mode): tile row `group_id` of the bias tensor,
            // i.e. out_tensor_stride_h (= Nt) tiles per group.
            uint32_t in3_group_tile_offset = 0;
#endif
            if constexpr (use_indices) {
                // Gather: jump straight to group indices[bB]'s weight block, scatter its result to
                // compact output slot bB. Every iterated group is active, so nothing is skipped.
                const uint32_t group_id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_write_addr_sparsity)[bB];
#ifdef BIAS_PER_GROUP
                in3_group_tile_offset = group_id * out_tensor_stride_h;
#endif
                // The ids are device-resident, so the host can only bound their count, not their
                // values. An out-of-range id would silently read an unrelated weight block; assert
                // loudly (under watcher) instead, as the in0 sender does for the exact-nnz contract.
                ASSERT(group_id < batchB);
                in1_batch_tile_id = in1_tensor_start_tile_id + group_id * KtNt;
                out_tensor_start_tile_id = out_base_tile_id + bB * MtNt;
            } else if constexpr (batchB > 0) {
                if (reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_write_addr_sparsity)[bB] == 0) {
                    if constexpr (!compact_output) {
                        out_tensor_start_tile_id += MtNt;
                    }
                    in1_batch_tile_id += KtNt;
                    continue;
                }
            }

            const uint32_t in1_tensor_current_h_dim_block_tile_id = in1_batch_tile_id;
            uint32_t out_tensor_current_h_dim_block_tile_id = out_tensor_start_tile_id;
            for (uint32_t bh = 0; bh < num_blocks_h_dim; ++bh) {
                uint32_t in1_tensor_current_w_dim_block_tile_id = in1_tensor_current_h_dim_block_tile_id;
                uint32_t out_tensor_current_w_dim_block_tile_id = out_tensor_current_h_dim_block_tile_id;
#ifdef FUSE_BIAS
#ifdef BIAS_PER_GROUP
                uint32_t in3_tensor_current_w_dim_block_tile_id = in3_tensor_start_tile_id + in3_group_tile_offset;
#else
                uint32_t in3_tensor_current_w_dim_block_tile_id = in3_tensor_start_tile_id;
#endif  // BIAS_PER_GROUP
#endif  // FUSE_BIAS
                for (uint32_t bw = 0; bw < num_blocks_w_dim; ++bw) {
#if defined(IN1_STRIPS) && !defined(XRS_NPH)
                    if constexpr (AMM_NOBW > 1) {  // this N block's strip segments (PF)
                        const uint32_t i0 = strip_seg_idx0 + bw * (1 + 4 * IN1_MAXSEG);
                        strip_nseg = get_arg_val<uint32_t>(i0);
                        strip_seg = reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg_addr(static_cast<int>(i0 + 1)));
                    }
#endif
                    uint32_t in1_tensor_current_inner_dim_block_start_tile_id = in1_tensor_current_w_dim_block_tile_id;
#ifdef IN1_DRAM_WIDTH_SHARDED
                    // Reset DRAM read offset for each bh block — the inner dim loop
                    // advances through K, and each output row block re-reads the same
                    // in1 columns from K=0. (bw is always 1 for DRAM-sharded senders.)
                    uint32_t l1_read_addr_in1_offset = 0;
#endif  // IN1_DRAM_WIDTH_SHARDED

                    for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
                        if constexpr (fuse_op_all_gather) {
                            fused_op_receiver.update_current_block_start_tile_id(
                                block, in1_tensor_current_inner_dim_block_start_tile_id, in1_batch_tile_id);
                        }
#if defined(ENABLE_GLOBAL_CB)
                        // The tensor prefetcher pushes this receiver's K-blocks in natural order.
                        // Keep one block of lookahead: publish the current block to compute, then
                        // wait for the unpack engine to drain the previous block before returning
                        // its remote-CB credit to the prefetcher.
                        dfb_in1.reserve_back(in1_block_num_tiles);
                        experimental::remote_cb_wait_front(remote_cb_id, block == 0 ? 1u : 2u);
#elif defined(IN1_DRAM_WIDTH_SHARDED)
                        // Operand 1 - DRAM width sharded
                        dfb_in1.reserve_back(in1_block_num_tiles);

                        uint64_t in1_start_address =
                            dfb_in1.get_write_ptr();  // copy start address of block, to be used for mcasting

                        uint32_t l1_write_addr_in1_offset = 0;
                        uint32_t next_bank_id_and_dram_stride_index = 0;

                        AllocatorBank<AllocatorBankType::DRAM> dram_bank;
                        for (uint32_t i = 0; i < num_dram_shards_to_read; ++i) {
                            uint32_t shard_bank_id = current_dram_bank_id[next_bank_id_and_dram_stride_index];
                            uint32_t shard_base_addr = in1_tensor_addr;
                            if (i == 0) {
                                shard_base_addr += dram_tensor_start_offset;
                            }
                            noc.set_async_read_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
                                dram_bank,
                                in1_single_tile_size_bytes,
                                {.bank_id = shard_bank_id, .addr = shard_base_addr},
                                NocOptVals{.vc = vc});

                            uint32_t l1_read_addr_in1 = l1_read_addr_in1_offset;
                            uint32_t l1_write_addr_in1 = dfb_in1.get_write_ptr() + l1_write_addr_in1_offset;
                            uint32_t in1_block_w_dram =
                                in1_block_w_dram_stride_bytes[next_bank_id_and_dram_stride_index] /
                                in1_single_tile_size_bytes;

                            for (uint32_t m = 0; m < in1_block_h; ++m) {
                                uint32_t l1_read_addr_in1_temp = l1_read_addr_in1;
                                uint32_t l1_write_addr_in1_temp = l1_write_addr_in1;
                                for (uint32_t w = 0; w < in1_block_w_dram; ++w) {
                                    noc.async_read_with_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
                                        dram_bank,
                                        CoreLocalMem<uint32_t>(l1_write_addr_in1_temp),
                                        in1_single_tile_size_bytes,
                                        {.bank_id = shard_bank_id, .addr = shard_base_addr + l1_read_addr_in1_temp},
                                        {},
                                        NocOptVals{.vc = vc});
                                    l1_read_addr_in1_temp += in1_single_tile_size_bytes;
                                    l1_write_addr_in1_temp += in1_single_tile_size_bytes;
                                }
                                l1_read_addr_in1 += in1_block_w_dram_bytes;
                                l1_write_addr_in1 += in1_block_w_bytes;
                            }
                            l1_write_addr_in1_offset +=
                                in1_block_w_dram_stride_bytes[next_bank_id_and_dram_stride_index];
                            next_bank_id_and_dram_stride_index += 2;
                        }
                        l1_read_addr_in1_offset += in1_dram_block_size_bytes;
                        noc.async_read_barrier();
#elif defined(IN1_DRAM_HEIGHT_SHARDED)
                        // Operand 1 - DRAM height sharded (batched)
                        // Each DRAM bank holds batches_per_bank complete [K, N] matrices
                        // Bank and offset computed at start of batch loop
                        dfb_in1.reserve_back(in1_block_num_tiles);

                        l1_write_addr_in1 = dfb_in1.get_write_ptr();
                        uint64_t in1_start_address =
                            l1_write_addr_in1;  // copy start address of block, to be used for mcasting

                        // Read in1 block from the correct DRAM bank
                        // Tile layout within a batch: row-major [K, N], same strides as interleaved
                        uint32_t in1_tensor_row_start_tile_id = in1_tensor_current_inner_dim_block_start_tile_id;
                        for (uint32_t h = 0; h < in1_block_h; ++h) {
                            uint32_t in1_tensor_tile_id = in1_tensor_row_start_tile_id;
                            for (uint32_t w = 0; w < in1_block_w; ++w) {
                                if (bw < num_blocks_w_dim - 1 || w < last_block_w) {
                                    uint32_t tile_byte_offset =
                                        in1_dram_batch_offset + in1_tensor_tile_id * in1_single_tile_size_bytes;
                                    noc.async_read(
                                        dram_src,
                                        CoreLocalMem<uint32_t>(l1_write_addr_in1),
                                        in1_single_tile_size_bytes,
                                        {.bank_id = in1_dram_bank_id, .addr = in1_tensor_addr + tile_byte_offset},
                                        {});
                                }
                                l1_write_addr_in1 += in1_single_tile_size_bytes;
                                in1_tensor_tile_id += in1_tensor_stride_w;
                            }
                            in1_tensor_row_start_tile_id += in1_tensor_stride_h;
                        }
                        in1_tensor_current_inner_dim_block_start_tile_id += in1_tensor_next_block_stride;

                        // Barrier! make sure the reads are done
                        noc.async_read_barrier();
#elif defined(IN1_STRIPS)
                        // Operand 1 - automatmul strips, read one block ahead: block k + 1's reads are issued (into
                        // the CB slot after k's) before block k is multicast, so the DRAM reads and the multicast
                        // overlap instead of alternating (the stock path reads, waits, multicasts, flushes).
                        dfb_in1.reserve_back(in1_block_num_tiles);
                        const uint64_t in1_start_address = dfb_in1.get_write_ptr();
                        if (!in1_cb_base_set) {
                            in1_cb_base = static_cast<uint32_t>(in1_start_address);
                            in1_cb_base_set = true;
                        }
                        if (!in1_prefetched) {
                            noc.async_writes_flushed();  // this slot's previous multicast has left L1
                            strips_read(block, static_cast<uint32_t>(in1_start_address));
                        }
#if defined(AMM_IN1_EARLY) && IN1_NSLOT > 2
                        // PF: block k + 1's reads before block k's barrier when its slot is already free (no wait here:
                        // a wait would hold block k's multicast), so the read stream has no first-response gap per
                        // block. Both blocks' reads go out before block k's linked multicast opens (K2)
                        bool in1_early = false;
                        if (block + 1 < num_blocks_inner_dim &&
                            dfb_in1.pages_reservable_at_back(2 * in1_block_num_tiles)) {
                            noc.async_writes_flushed();
                            const uint32_t nxt = (in1_slot + 1) % IN1_NSLOT;
                            strips_read(block + 1, in1_cb_base + nxt * in1_block_size_bytes);
                            in1_early = true;
                        }
                        noc_async_read_barrier_with_trid((block % 15) + 1);
                        in1_prefetched = in1_early;
                        if (!in1_early && block + 1 < num_blocks_inner_dim) {
#elif IN1_NSLOT > 2
                        noc_async_read_barrier();
                        in1_prefetched = false;
                        if (block + 1 < num_blocks_inner_dim) {
#else
                        noc_async_read_barrier();
                        in1_prefetched = false;
#endif
#if IN1_NSLOT > 2
                            // the next slot (block k - 2's) is free once this core's compute has popped all but the
                            // last pushed block: the same condition the receivers meet before they signal ready
                            while (!dfb_in1.pages_reservable_at_back(2 * in1_block_num_tiles)) {
                            }
                            noc.async_writes_flushed();  // the multicast out of the next slot (block k - 1) is done
                            const uint32_t nxt = (in1_slot + 1) % IN1_NSLOT;
                            strips_read(block + 1, in1_cb_base + nxt * in1_block_size_bytes);
                            in1_prefetched = true;
                        }
#endif
                        in1_slot = (in1_slot + 1) % IN1_NSLOT;
#elif defined(AMM_IN1_PIPE)
                        // NAT round 3: the interleaved read one block ahead, the next batch's first block included:
                        // block k + 1's reads go out before block k's barrier when its slot is free (no wait here), so
                        // the reader has no first-response gap per block. The stock path below reads, waits, pushes:
                        // one read latency per block, during which this core has no request at the DRAM channels and,
                        // the cores running the same block schedule, neither has any other (DESIGN NAT-15, measured)
                        dfb_in1.reserve_back(in1_block_num_tiles);
                        if (!in1p_base_set) {
                            in1p_base = static_cast<uint32_t>(dfb_in1.get_write_ptr());
                            in1p_base_set = true;
                        }
                        if (!in1p_prefetched) {
                            in1p_read(in1_tensor_current_inner_dim_block_start_tile_id,
                                      in1p_base + in1p_slot * in1_block_size_bytes, in1p_g);
                        }
                        in1_tensor_current_inner_dim_block_start_tile_id += in1_tensor_next_block_stride;
                        {
                            bool has_next = block + 1 < num_blocks_inner_dim;
                            uint32_t nxt_tile = in1_tensor_current_inner_dim_block_start_tile_id;
                            if constexpr (
                                num_blocks_h_dim == 1 && num_blocks_w_dim == 1 && batch_loop_lim == 1 && bcast_B == 0) {
                                if (!has_next && b + 1 < batch) {  // the next batch's block 0
                                    has_next = true;
                                    nxt_tile = in1_tensor_start_tile_id + KtNt;
                                }
                            }
                            bool early = false;
                            if (has_next && dfb_in1.pages_reservable_at_back(2 * in1_block_num_tiles)) {
                                in1p_read(nxt_tile, in1p_base + ((in1p_slot + 1) % IN1_NSLOT) * in1_block_size_bytes,
                                          in1p_g + 1);
                                early = true;
                            }
                            noc_async_read_barrier_with_trid((in1p_g % 15) + 1);
                            in1p_prefetched = early;
                            in1p_slot = (in1p_slot + 1) % IN1_NSLOT;
                            ++in1p_g;
                        }
#elif !defined(IN1_SHARDED)
                        // Operand 1 - interleaved
                        {
                            AMM_I1Z("I1_RSV");
                            dfb_in1.reserve_back(in1_block_num_tiles);
                        }
                        uint32_t in1_write_offset = 0;
                        const uint64_t in1_start_address =
                            dfb_in1.get_write_ptr();  // copy start address of block, to be used for mcasting

                        // Copy in1 block into CB, as the default kernel
#ifdef AMM_KMAP
                        // GCL2: this ring-order K block's natural rows (in1_tensor_stride_h tiles per K row)
                        in1_tensor_current_inner_dim_block_start_tile_id =
                            in1_tensor_current_w_dim_block_tile_id + amm_kmap(block) * in1_tensor_stride_h;
#endif
                        uint32_t in1_tensor_row_start_tile_id = in1_tensor_current_inner_dim_block_start_tile_id;
#ifdef AMM_IN1_SPLIT
                        *amm_il_addr = static_cast<uint32_t>(in1_start_address);
                        *amm_il_go = ++amm_il_blk;  // after the address: one hart's stores land in order
#endif
#if defined(AMM_IN1_TRB8) && defined(AMM_IN1_SPLIT)
#error "AMM_IN1_TRB8 reads whole K strips on one RISC (no AMM_IN1_SPLIT)"
#endif
#if defined(AMM_IN1_COLREAD) && defined(AMM_IN1_TRB8)
                        // BLK (DESIGN.md 2.46): an [N, K] weight's K strips. Pages n Kt + k0 + r + 8 j (j < q) are
                        // consecutive pages of bank (n Kt + k0 + r) % 8 (interleaved pages of tile size), so each
                        // column's block is 8 reads of q = ibw / 8 tiles (<= 16 KB, NoC0, the same MRISC doors as the
                        // tile reads), landing column-major and K-permuted: K row k0 + r + 8 j of column w at
                        // w ibw + r q + j (the compute indexes it so; sw = 1)
                        static_assert(in1_block_h == 8 * AMM_IN1_TRB8, "AMM_IN1_TRB8: ibw = 8 q");
                        static_assert(in1_aligned_tile_size_bytes == in1_single_tile_size_bytes, "AMM_IN1_TRB8: packed tiles");
#ifdef AMM_IL_NOC1
                        // BLK ILNOC1: the cross bank's strips are the NoC1 RISC's (in0r_il.cpp, AMM_IL_TRB8)
                        if (amm_il_xbank < 8) {
                            *amm_il_addr = static_cast<uint32_t>(in1_start_address);
                            *amm_il_go = ++amm_il_blk;  // after the address: one hart's stores land in order
                        }
#endif
                        for (uint32_t w = 0; w < in1_block_w; ++w) {
                            if (bw < num_blocks_w_dim - 1 || w < last_block_w) {
                                const uint32_t tid = in1_tensor_row_start_tile_id + w * in1_tensor_stride_w;
                                for (uint32_t r = 0; r < 8; ++r) {
#ifdef AMM_IL_NOC1
                                    if ((tid + r) % NUM_DRAM_BANKS == amm_il_xbank) {
                                        continue;
                                    }
#endif
                                    noc_async_read(
                                        s1.get_noc_addr(tid + r),
                                        static_cast<uint32_t>(in1_start_address) +
                                            (w * in1_block_h + r * AMM_IN1_TRB8) * in1_aligned_tile_size_bytes,
                                        AMM_IN1_TRB8 * in1_single_tile_size_bytes);
                                }
                            }
                        }
                        in1_write_offset = in1_block_h * in1_block_w * in1_aligned_tile_size_bytes;
                        for (uint32_t h = 0; h < 0; ++h) {
#elif defined(AMM_IN1_COLREAD)
                        // NAT (an [N, K] weight, Kt % 8 == 0): one K row's tiles of every column sit in one bank (page
                        // n Kt + k), so the row-major order sends every sender's requests to one bank at a time; walk
                        // the block column by column (consecutive K rows: consecutive banks), same CB placement
                        for (uint32_t w = 0; w < in1_block_w; ++w) {
                            if (bw < num_blocks_w_dim - 1 || w < last_block_w) {
                                uint32_t tid = in1_tensor_row_start_tile_id + w * in1_tensor_stride_w;
                                for (uint32_t h = 0; h < in1_block_h; ++h) {
#ifdef AMM_IN1_SPLIT
                                    if (((h * in1_block_w + w) & 1) == 0)
#endif
#ifdef AMM_RD1
                                    amm_read_acc(s1, tid,
                                                 dfb_in1.get_write_ptr() + (h * in1_block_w + w) * in1_aligned_tile_size_bytes,
                                                 in1_single_tile_size_bytes);  // FAB
#else
                                    noc.async_read(
                                        s1,
                                        dfb_in1,
                                        in1_single_tile_size_bytes,
                                        {.page_id = tid},
                                        {.offset_bytes = (h * in1_block_w + w) * in1_aligned_tile_size_bytes});
#endif
                                    tid += in1_tensor_stride_h;
                                }
                            }
                        }
                        in1_write_offset = in1_block_h * in1_block_w * in1_aligned_tile_size_bytes;
                        for (uint32_t h = 0; h < 0; ++h) {
#elif defined(AMM_ILS)
                        // NAT28 ILS: post the slot, then this RISC's columns [0, w1) of the block's valid ones
                        *amm_il_addr = static_cast<uint32_t>(in1_start_address);
                        *amm_il_go = ++amm_il_blk;  // after the address: one hart's stores land in order
                        {
                            const uint32_t wv = (bw < num_blocks_w_dim - 1) ? in1_block_w : last_block_w;
                            const uint32_t we = wv < amm_ils_w1 ? wv : amm_ils_w1;
                            uint32_t row = in1_tensor_row_start_tile_id;
                            uint32_t l1r = static_cast<uint32_t>(in1_start_address);
                            const bool b0 = amm_il_blk == 1 && amm_ils_h1 > 0;  // block 0: its two parts' ids
                            if (b0) {
                                noc_async_read_set_trid(1);
                            }
                            for (uint32_t h = 0; h < in1_block_h; ++h) {
                                if (b0 && h == amm_ils_h1) {
                                    noc_async_read_set_trid(2);
                                }
                                uint32_t tid = row, l1 = l1r;
                                for (uint32_t w = 0; w < we; ++w) {
#ifdef AMM_RD1
                                    amm_read_acc(s1, tid, l1, in1_single_tile_size_bytes);  // (FAB: amm_rd1.h)
#else
                                    noc_async_read(s1.get_noc_addr(tid), l1, in1_single_tile_size_bytes);
#endif
                                    tid += in1_tensor_stride_w;
                                    l1 += in1_aligned_tile_size_bytes;
                                }
                                row += in1_tensor_stride_h;
                                l1r += in1_block_w * in1_aligned_tile_size_bytes;
                            }
                            if (b0) {
                                noc_async_read_set_trid(0);
                            }
                        }
                        in1_write_offset = in1_block_h * in1_block_w * in1_aligned_tile_size_bytes;
                        for (uint32_t h = 0; h < 0; ++h) {
#else
#ifdef AMM_IL_NOC1
                        if (amm_il_xbank < 8) {
                            *amm_il_addr = static_cast<uint32_t>(in1_start_address);
                            *amm_il_go = ++amm_il_blk;  // after the address: one hart's stores land in order
                        }
#endif
#ifdef AMM_IL_CAP
                        uint32_t amm_cap_n = 0;  // DOOR5: reads issued since the last chunk barrier
#endif
                        for (uint32_t h = 0; h < in1_block_h; ++h) {
#endif
                            uint32_t in1_tensor_tile_id = in1_tensor_row_start_tile_id;
                            for (uint32_t w = 0; w < in1_block_w; ++w) {
#ifdef AMM_IL_NOC1
                                if ((bw < num_blocks_w_dim - 1 || w < last_block_w) &&
                                    in1_tensor_tile_id % NUM_DRAM_BANKS != amm_il_xbank) {
#elif defined(AMM_IN1_SPLIT)
                                if ((bw < num_blocks_w_dim - 1 || w < last_block_w) && ((h * in1_block_w + w) & 1) == 0) {
#else
                                if (bw < num_blocks_w_dim - 1 || w < last_block_w) {
#endif
#ifdef AMM_RD1
                                    amm_read_acc(s1, in1_tensor_tile_id, dfb_in1.get_write_ptr() + in1_write_offset,
                                                 in1_single_tile_size_bytes);  // FAB
#else
                                    noc.async_read(
                                        s1,
                                        dfb_in1,
                                        in1_single_tile_size_bytes,
                                        {.page_id = in1_tensor_tile_id},
                                        {.offset_bytes = in1_write_offset});
#endif
#ifdef AMM_IL_CAP
                                    // DOOR5 (DESIGN 2.94): at most AMM_IL_CAP of this block's reads in flight: a deep
                                    // block's whole burst backs the request paths past the routers' shared-buffer
                                    // threshold (NOC_LOW), where every VC sends only with all its credits back
                                    if (++amm_cap_n == AMM_IL_CAP) {
                                        noc.async_read_barrier();
                                        amm_cap_n = 0;
                                    }
#endif
                                }
                                in1_write_offset += in1_aligned_tile_size_bytes;
                                in1_tensor_tile_id += in1_tensor_stride_w;
                            }
                            in1_tensor_row_start_tile_id += in1_tensor_stride_h;
                        }
                        in1_tensor_current_inner_dim_block_start_tile_id += in1_tensor_next_block_stride;
#if defined(AMM_ILS) && !defined(SKIP_MCAST)
                        if (amm_il_blk == 1 && amm_ils_h1 > 0) {  // NAT28 ILS: block 0's first rows, unlinked
                            AMM_I1Z("I1_MCH");
                            noc_async_read_barrier_with_trid(1);
                            while (*amm_il_done < 1) {
                                invalidate_l1_cache();
                            }
                            sender_sem.wait(in1_mcast_num_dests);
                            sender_sem.set(0);
                            const MulticastEndpoint mcast_dst;
                            noc.async_write_multicast(
                                CoreLocalMem<uint32_t>(static_cast<uint32_t>(in1_start_address)),
                                mcast_dst,
                                amm_ils_h1 * in1_block_w * in1_aligned_tile_size_bytes,
                                in1_mcast_num_cores,
                                {},
                                {.noc_x_start = in1_mcast_dest_noc_start_x,
                                 .noc_y_start = in1_mcast_dest_noc_start_y,
                                 .noc_x_end = in1_mcast_dest_noc_end_x,
                                 .noc_y_end = in1_mcast_dest_noc_end_y,
                                 .addr = static_cast<uint32_t>(in1_start_address)},
                                false);
                            amm_ils_half = true;
                        }
#endif

                        // Barrier! make sure the reads are done
                        {
                            AMM_I1Z("I1_BAR");
                            noc.async_read_barrier();
                        }
#ifdef AMM_IN1_SPLIT
                        while (*amm_il_done < amm_il_blk) {  // the NoC1 RISC's half of this block has landed
                            invalidate_l1_cache();
                        }
#endif
#ifdef AMM_IL_NOC1
                        if (amm_il_xbank < 8) {  // the NoC1 RISC's tiles of this block have landed
                            while (*amm_il_done < amm_il_blk) {
                                invalidate_l1_cache();
                            }
                        }
#endif
#ifdef AMM_ILS
                        {
                            AMM_I1Z("I1_ILSW");  // NAT28 zone: the other RISC's columns of this block
                            while (*amm_il_done < amm_il_blk + 1) {  // NAT28 ILS: the other RISC's columns have landed
                                invalidate_l1_cache();
                            }
                        }
#endif
#endif  // IN1_DRAM_WIDTH_SHARDED / IN1_DRAM_HEIGHT_SHARDED / IN1_SHARDED

#ifndef SKIP_MCAST
                        // wait until all in1 mcast destinations have atomically incremented the in1 semaphore_addr
                        // (i.e. its value should be in0_mcast_num_dests), then reset the semaphore_addr value back to
                        // zero for the next block
#ifdef AMM_ILS
                        // NAT28 ILS: block 0's first rows are out (the receivers' count taken then): the rest only
                        const uint32_t amm_mc_off =
                            amm_ils_half ? amm_ils_h1 * in1_block_w * in1_aligned_tile_size_bytes : 0;
                        if (!amm_ils_half) {
                            AMM_I1Z("I1_SEMW");
                            sender_sem.wait(in1_mcast_num_dests);
                            sender_sem.set(0);
                        }
                        amm_ils_half = false;
#else
                        {
                            AMM_I1Z("I1_SEMW");
                            sender_sem.wait(in1_mcast_num_dests);
                        }
                        sender_sem.set(0);
#endif
                        {
                        AMM_I1Z("I1_MC");

                        // Now we have the block in the CB address, we can mcast to dests!
                        const MulticastEndpoint mcast_dst;
                        // num_dests must not include source, since we are NOT really doing a local copy!
#ifdef AMM_ILS
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(static_cast<uint32_t>(in1_start_address) + amm_mc_off),
                            mcast_dst,
                            in1_block_size_bytes - amm_mc_off,
                            in1_mcast_num_cores,
                            {},
                            {.noc_x_start = in1_mcast_dest_noc_start_x,
                             .noc_y_start = in1_mcast_dest_noc_start_y,
                             .noc_x_end = in1_mcast_dest_noc_end_x,
                             .noc_y_end = in1_mcast_dest_noc_end_y,
                             .addr = static_cast<uint32_t>(in1_start_address) + amm_mc_off},
                            true);
#else
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(static_cast<uint32_t>(in1_start_address)),
                            mcast_dst,
                            in1_block_size_bytes,
                            in1_mcast_num_cores,
                            {},
                            {.noc_x_start = in1_mcast_dest_noc_start_x,
                             .noc_y_start = in1_mcast_dest_noc_start_y,
                             .noc_x_end = in1_mcast_dest_noc_end_x,
                             .noc_y_end = in1_mcast_dest_noc_end_y,
                             .addr = static_cast<uint32_t>(in1_start_address)},
                            true);
#endif

                        // Note: no need for write barrier, since these two multicasts are done on the same noc id and
                        // same vc even though cmd bufs are different Also, this only works because we are setting VCs
                        // statically (using NOC_CMD_STATIC_VC).
#ifdef ARCH_BLACKHOLE
                        // On Blackhole the flush is needed because NoC latency is higher than L1 <-> RISCV latency
                        // which means data could be changed before
                        //  write is issued.
                        noc.async_writes_flushed();
#endif  // ARCH_BLACKHOLE

                        // We should also multicast the flag to destinations
                        // num_dests must not include source, since we are NOT really doing a local copy!
                        receiver_sem.set_multicast(
                            noc,
                            in1_mcast_dest_noc_start_x,
                            in1_mcast_dest_noc_start_y,
                            in1_mcast_dest_noc_end_x,
                            in1_mcast_dest_noc_end_y,
                            in1_mcast_num_cores);
                        }  // I1_MC
#endif  // SKIP_MCAST

#ifndef IN1_SHARDED
                        dfb_in1.push_back(in1_block_num_tiles);
#endif  // IN1_SHARDED
#ifdef AMM_NOB
                        // after the flag: the link is closed (K2 concerns reads; writes here never sit inside it)
                        amm_obw.write_upto(bh * num_blocks_w_dim + bw, AMM_OB_Q);
#endif
#ifdef ENABLE_GLOBAL_CB
                        if (block >= 1) {
                            while (!dfb_in1.pages_reservable_at_back(in1_fifo_tiles - in1_block_num_tiles)) {
                                invalidate_l1_cache();
                            }
                            experimental::remote_cb_pop_front(remote_cb_id, 1);
                        }
#endif
                    }
#ifdef ENABLE_GLOBAL_CB
                    if (num_blocks_inner_dim > 0) {
                        while (!dfb_in1.pages_reservable_at_back(in1_fifo_tiles)) {
                            invalidate_l1_cache();
                        }
                        experimental::remote_cb_pop_front(remote_cb_id, 1);
                    }
#endif
#ifdef FUSE_BIAS
                    // Only read bias on first batch, or we have multiple output blocks; a per-group bias
                    // is re-read for every group (the compute kernel pops it after each group).
                    if (bias_per_group || (b == 0 && bh == 0) || num_blocks_w_dim > 1) {
                        // Operand 1
#ifndef BIAS_SHARDED
                        dfb_in3.reserve_back(in1_block_w);
                        uint32_t in3_write_offset = 0;

                        const uint64_t in3_start_address =
                            dfb_in3.get_write_ptr();        // copy start address of block, to be used for mcasting
                        uint32_t in3_block_size_bytes = 0;  // can be optimized later, pass it to kernel

#ifdef IN1_DRAM_WIDTH_SHARDED
                        uint32_t l1_write_addr_in3_offset = 0;
                        uint32_t next_bank_id_and_dram_stride_index = 0;

                        AllocatorBank<AllocatorBankType::DRAM> bias_dram_bank;
                        for (uint32_t i = 0; i < num_dram_shards_to_read; ++i) {
                            uint32_t bias_shard_bank_id = current_dram_bank_id[next_bank_id_and_dram_stride_index];
                            uint32_t bias_shard_base_addr = in3_tensor_addr;
                            if (i == 0) {
                                // dram_tensor_start_offset is in in1 tile bytes; convert to
                                // bias tile bytes since bias_dtype may differ from in1_dtype.
                                bias_shard_base_addr += (dram_tensor_start_offset / in1_single_tile_size_bytes) *
                                                        bias_single_tile_size_bytes;
                            }

                            noc.set_async_read_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
                                bias_dram_bank,
                                bias_single_tile_size_bytes,
                                {.bank_id = bias_shard_bank_id, .addr = bias_shard_base_addr},
                                NocOptVals{.vc = vc});

                            uint32_t l1_read_addr_in3 = 0;
                            l1_write_addr_in3 = dfb_in3.get_write_ptr() + l1_write_addr_in3_offset;
                            // in1_block_w_dram_stride_bytes is in in1 tile bytes, so divide
                            // by in1_single_tile_size_bytes (not bias) to get the tile count.
                            uint32_t in3_block_w_dram =
                                in1_block_w_dram_stride_bytes[next_bank_id_and_dram_stride_index] /
                                in1_single_tile_size_bytes;

                            for (uint32_t w = 0; w < in3_block_w_dram; ++w) {
                                noc.async_read_with_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
                                    bias_dram_bank,
                                    CoreLocalMem<uint32_t>(l1_write_addr_in3),
                                    bias_single_tile_size_bytes,
                                    {.bank_id = bias_shard_bank_id, .addr = bias_shard_base_addr + l1_read_addr_in3},
                                    {},
                                    NocOptVals{.vc = vc});
                                l1_read_addr_in3 += bias_single_tile_size_bytes;
                                l1_write_addr_in3 += bias_single_tile_size_bytes;
                                in3_block_size_bytes += bias_single_tile_size_bytes;
                            }
                            // Advance L1 offset in bias tile bytes, not in1 stride bytes.
                            l1_write_addr_in3_offset += in3_block_w_dram * bias_single_tile_size_bytes;
                            next_bank_id_and_dram_stride_index += 2;
                        }
                        noc.async_read_barrier();
#else
                        // Copy in1 block into CB, as the default kernel
                        uint32_t in3_tensor_tile_id = in3_tensor_current_w_dim_block_tile_id;
                        for (uint32_t w = 0; w < in1_block_w; ++w) {
                            if (bw < num_blocks_w_dim - 1 || w < last_block_w) {
                                // NAT: with AMM_OUT_PERM_WB computed column c is output column (c % Wb) * 8 + c / Wb:
                                // its bias tile is that output column's
#ifdef AMM_RD1
                                amm_read_acc(s3,
#ifdef AMM_OUT_PERM_WB
                                             (in3_tensor_tile_id % AMM_OUT_PERM_WB) * 8 + in3_tensor_tile_id / AMM_OUT_PERM_WB,
#else
                                             in3_tensor_tile_id,
#endif
                                             dfb_in3.get_write_ptr() + in3_write_offset, bias_single_tile_size_bytes);  // FAB
#else
                                noc.async_read(
                                    s3,
                                    dfb_in3,
                                    bias_single_tile_size_bytes,
#ifdef AMM_OUT_PERM_WB
                                    {.page_id = (in3_tensor_tile_id % AMM_OUT_PERM_WB) * 8 +
                                                in3_tensor_tile_id / AMM_OUT_PERM_WB},
#else
                                    {.page_id = in3_tensor_tile_id},
#endif
                                    {.offset_bytes = in3_write_offset});
#endif
                            }
                            in3_write_offset += bias_single_tile_size_bytes;
                            in3_tensor_tile_id += in3_tensor_stride_w;
                            in3_block_size_bytes += bias_single_tile_size_bytes;
                        }
                        // Barrier! make sure the reads are done
                        noc.async_read_barrier();
#endif  // IN1_DRAM_WIDTH_SHARDED

#ifndef SKIP_MCAST

                        // wait until all in1 mcast destinations have atomically incremented the in1 semaphore_addr
                        // (i.e. its value should be in0_mcast_num_dests), then reset the semaphore_addr value back to
                        // zero for the next block
                        sender_sem.wait(in1_mcast_num_dests);
                        sender_sem.set(0);

                        // Now we have the block in the CB address, we can mcast to dests!
                        const MulticastEndpoint mcast_dst;
                        // num_dests must not include source, since we are NOT really doing a local copy!
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(static_cast<uint32_t>(in3_start_address)),
                            mcast_dst,
                            in3_block_size_bytes,
                            in1_mcast_num_cores,
                            {},
                            {.noc_x_start = in1_mcast_dest_noc_start_x,
                             .noc_y_start = in1_mcast_dest_noc_start_y,
                             .noc_x_end = in1_mcast_dest_noc_end_x,
                             .noc_y_end = in1_mcast_dest_noc_end_y,
                             .addr = static_cast<uint32_t>(in3_start_address)},
                            true);
                        // Note: no need for write barrier, since these two multicasts are done on the same noc id, same
                        // vc, same cmd_buf Also, this only works because we are setting VCs statically (using
                        // NOC_CMD_STATIC_VC).
#ifdef ARCH_BLACKHOLE
                        // On Blackhole the flush is needed because NoC latency is higherthan L1 <-> RISCV
                        // latency which means data could be changed before write is issued.
                        noc.async_writes_flushed();
#endif  // ARCH_BLACKHOLE

                        // We should also multicast the flag to destinations
                        // num_dests must not include source, since we are NOT really doing a local copy!
                        receiver_sem.set_multicast(
                            noc,
                            in1_mcast_dest_noc_start_x,
                            in1_mcast_dest_noc_start_y,
                            in1_mcast_dest_noc_end_x,
                            in1_mcast_dest_noc_end_y,
                            in1_mcast_num_cores);
#endif  // SKIP_MCAST

                        dfb_in3.push_back(in1_block_w);
#else
                        dfb_in3.reserve_back(in1_block_w);
                        dfb_in3.push_back(in1_block_w);
#endif  // BIAS_SHARDED
                    }
#endif  // FUSE_BIAS

#if !defined(OUT_SHARDED) && !defined(AMM_OUT_R1) && !defined(AMM_NOB)
                    // WRITER (AMM_OUT_R1, 1D: the in0 RISC writes the output on NoC1 instead, amm_out_r1.h)
                    const uint32_t num_blocks_w_dim_ =
                        bw >= last_num_blocks_w_dim - 1 ? last_num_blocks_w_dim : num_blocks_w_dim;
                    const uint32_t out_num_nonzero_subblocks_h_ = out_num_nonzero_subblocks_h;
                    uint32_t out_num_nonzero_subblocks_w_ = out_num_nonzero_subblocks_w;
                    if (bw == num_blocks_w_dim_ - 1) {
                        out_num_nonzero_subblocks_w_ = out_last_num_nonzero_subblocks_w;
                    }
#ifdef AMM_OUT_RM
                    // NAT12b: the row-major block (compute's untilize pass) as row pages (amm_rm.h)
                    amm_rm::block(
                        AMM_OUT_RM, out_tensor_current_w_dim_block_tile_id, AMM_RM_ROWS, AMM_RM_W, out_tensor_stride_h,
                        bh < num_blocks_h_dim && bw < num_blocks_w_dim_, [](uint32_t p) { return AMM_OPAGE(p, out_tensor_stride_h); },
                        FENCEPTR, out_tensor_addr, [](uint32_t b) { return uint32_t(AMM_RM_VC(b)); });
#else
                    uint32_t out_tensor_sbh_start_tile_id = out_tensor_current_w_dim_block_tile_id;
                    for (uint32_t sbh = 0; sbh < out_num_nonzero_subblocks_h_; ++sbh) {
                        uint32_t out_tensor_sbw_start_tile_id = out_tensor_sbh_start_tile_id;
                        for (uint32_t sbw = 0; sbw < out_num_nonzero_subblocks_w_; ++sbw) {
                            uint32_t out_tensor_sb_row_start_tile_id = out_tensor_sbw_start_tile_id;

                            uint32_t out_subblock_h_ = out_subblock_h;
                            uint32_t out_subblock_w_ = out_subblock_w;
                            uint32_t subblock_tiles_addr_skip = 0;
                            if (bh == num_blocks_h_dim - 1 && sbh == out_num_nonzero_subblocks_h - 1) {
                                out_subblock_h_ = out_last_subblock_h;
                            }
                            if (bw == num_blocks_w_dim_ - 1 && sbw == out_num_nonzero_subblocks_w_ - 1) {
                                out_subblock_w_ = out_last_subblock_w;
                                subblock_tiles_addr_skip = padded_subblock_tiles_addr_skip;
                            }

                            dfb_out.wait_front(out_subblock_tile_count);
                            uint32_t out_read_offset = 0;

                            for (uint32_t h = 0; h < out_subblock_h_; ++h) {
                                uint32_t out_tensor_tile_id = out_tensor_sb_row_start_tile_id;
                                for (uint32_t w = 0; w < out_subblock_w_; ++w) {
                                    if (bw < num_blocks_w_dim_) {
                                        AMM_OCH_WRITE(AMM_OPAGE(out_tensor_tile_id, out_tensor_stride_h), out_tensor_stride_h);
                                    }

                                    out_read_offset += output_single_tile_size_bytes;

                                    out_tensor_tile_id += out_tensor_stride_w;
                                }
                                // Skip padded tiles in subblock along row
                                out_read_offset += subblock_tiles_addr_skip;
                                out_tensor_sb_row_start_tile_id += out_tensor_stride_h;
                            }

#if defined(AMM_OUT_POSTED)
                            amm_fence.flushed();  // KRN: posted pages, no ack per subblock; the fence at the end
#elif defined(AMM_OUT_PERM_WB) || defined(AMM_OUT_WFLUSH)
                            // AMM_OUT_WFLUSH (1D, N11 G33): the same for strip weights: no ack round trip per subblock
                            // permuted columns: a subblock's tiles share one DRAM bank; keep several subblocks in flight (their data
                            // has left L1, so the slot can be reused; the kernel ends with a write barrier)
                            noc.async_writes_flushed();
#else
                            noc.async_write_barrier();
#endif
                            dfb_out.pop_front(out_subblock_tile_count);
                            out_tensor_sbw_start_tile_id += out_tensor_next_subblock_stride_w;
                        }
                        // Pop fully padded subblocks along the row
                        if (bw == num_blocks_w_dim_ - 1) {
                            dfb_out.wait_front(static_cast<uint16_t>(padded_block_tiles_w_skip));
                            dfb_out.pop_front(static_cast<uint16_t>(padded_block_tiles_w_skip));
                        }
                        out_tensor_sbh_start_tile_id += out_tensor_next_subblock_stride_h;
                    }
                    // Pop row(s) of fully padded subblocks
                    if (bh == num_blocks_h_dim - 1) {
                        dfb_out.wait_front(static_cast<uint16_t>(padded_block_tiles_h_skip));
                        dfb_out.pop_front(static_cast<uint16_t>(padded_block_tiles_h_skip));
                    }
#endif  // AMM_OUT_RM

#endif
                    in1_tensor_current_w_dim_block_tile_id += in1_tensor_next_w_dim_block_stride;
                    out_tensor_current_w_dim_block_tile_id += out_tensor_next_w_dim_block_stride;
#ifdef FUSE_BIAS
                    in3_tensor_current_w_dim_block_tile_id += in1_block_w;
#endif
                }
                out_tensor_current_h_dim_block_tile_id += out_tensor_next_h_dim_block_stride;
            }
            out_tensor_start_tile_id += MtNt;
            in1_batch_tile_id += KtNt;
        }
        if constexpr (bcast_B == 0) {
#ifndef IN1_DRAM_HEIGHT_SHARDED
            // For height-sharded DRAM, tile IDs are relative within a batch;
            // batch offset is handled by switching DRAM banks
            in1_tensor_start_tile_id += KtNt;
#endif
        }

        if (fuse_op_reduce_scatter) {
            // Signal reduce_scatter to go
            op_signaler.synchronize_workers_and_signal_op(0);
        }
#ifdef XRS_SIG
        if (b + 1 < batch || XRS_ALLSTACK_V) {
#ifdef AMM_OUT_POSTED
            amm_fence.finish((get_write_ptr(AMM_FENCE_CB) + 63u) & ~63u);  // KRN: the phase's writes in DRAM first
#endif
            xrs_signal_written();  // this core's block of phase b is in DRAM: the RS workers may send it
        }
#endif
    }
#ifdef XRS_NPH
#undef s
#endif

#ifdef OUT_SHARDED
    const uint16_t out_num_tiles = static_cast<uint16_t>(
        batch * out_num_nonzero_subblocks_h * out_num_nonzero_subblocks_w * out_subblock_w * out_subblock_h);
    dfb_out.wait_front(out_num_tiles);
    // Pop the same number of tiles that were waited for.
    dfb_out.pop_front(out_num_tiles);
#endif
#ifdef ENABLE_GLOBAL_CB
    experimental::update_remote_cb_config_in_l1(remote_cb_id);
#endif
    // #53329: this kernel issues non-posted NOC atomics (multicast semaphore increments, and
    // OpSignaler in the fused reduce-scatter path). Flushing only writes lets the kernel retire
    // with atomics still unacknowledged -> watcher reports an inter-kernel data race under load.
    // Barrier both, unconditionally, mirroring the CCL reader fix in #53595.
#ifdef AMM_NOB
    amm_obw.write_upto(num_blocks_h_dim * num_blocks_w_dim, 0xffffffffu);  // the last block's output (the program's tail)
#endif
#ifdef AMM_OUT_POSTED
    amm_fence.finish(dfb_out.get_write_ptr());  // every output page popped: the CB's free space takes the fence reads
#endif
    noc.async_atomic_barrier();
    noc.async_write_barrier();
#ifdef AMM_IN1_VCMAP
    // PF2 (MAIN-1): give the read command buffer back with the firmware's static request VC (noc_init: VC 1). The strip
    // reads set a per-door VC on it (noc_async_read_one_packet_set_state above); in dedicated NoC mode a plain
    // noc_async_read never rewrites NOC_CTRL, so that VC would outlive this kernel and every later program's reads on
    // this core / NoC would go out on it (MAIN: after-BANDS 2D +2-6 % from wstream's same leak).
    NOC_CMD_BUF_WRITE_REG(
        noc_index, read_cmd_buf, NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
#endif

#ifdef IN1_DRAM_WIDTH_SHARDED
    // Restore only NCRISC read_cmd_buf NOC_CTRL VC to firmware default; a full set_async_read_state
    // would also clobber NOC_TARG_ADDR_* / NOC_AT_LEN_BE sticky regs that the next kernel's async_read_*_with_state
    // fast paths read.
    const uint32_t noc_rd_cmd_field =
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1);
    NOC_CMD_BUF_WRITE_REG(noc_index, NCRISC_RD_CMD_BUF, NOC_CTRL, noc_rd_cmd_field);
#endif

    // The sparsity slot is reserved once to take its base address and is re-read by this kernel
    // alone; it is never handed to a consumer, so complete the handshake here rather than leaving
    // the reserve dangling. The guard matches the one on the reserve.
    if constexpr (batchB > 0) {
        dfb_sparsity.push_back(1);
    }
}
