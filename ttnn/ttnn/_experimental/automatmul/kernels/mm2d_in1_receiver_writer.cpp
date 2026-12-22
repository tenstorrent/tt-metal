// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul copy of tt-metal's reader_bmm_tile_layout_in1_receiver_writer_padding.cpp (2D in1 receiver + output
// writer), used only with AMM_OUT_PERM_WB (an in-place DRAM-interleaved weight); otherwise program_2d uses the stock
// kernel. The only change: output page ids go through AMM_OPAGE.

// NOTE: A Metal 2.0 fork of this kernel lives beside it, as
// reader_bmm_tile_layout_in1_receiver_writer_padding_metal2.cpp. Ops ported to Metal 2.0 bind the fork; this
// file serves the consumers still on the legacy API. Until the last of them migrates and this
// file is retired, changes here likely belong in the fork too.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "tt_mm2d_worker_sync.hpp"  // automatmul copy of tt-metal worker_sync_utils.hpp (DESIGN.md: own kernel copies)
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
// AMM_OUT_PERM_WB (automatmul define, = Wb): the weight is a DRAM-interleaved tensor read in place as a DRAM-sharded
// one, so the program computes the output columns in bank-major order: computed column c = b * Wb + j is output column
// b + 8 j. Every output page id (row * NF + c, NF = out_tensor_stride_h) is remapped before the write.
#ifdef AMM_OUT_PERM_WB
#define AMM_OPAGE(p, nf) ((p) / (nf) * (nf) + (((p) % (nf)) % AMM_OUT_PERM_WB) * 8 + ((p) % (nf)) / AMM_OUT_PERM_WB)
#else
#define AMM_OPAGE(p, nf) (p)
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
    // in1 mcast args
    const uint32_t in1_mcast_sender_noc_x = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t in1_mcast_sender_noc_y = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    // WRITER
    // out tensor args
    const uint32_t out_tensor_addr = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    uint32_t out_tensor_start_tile_id = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    // padding args (WRITER)
    const uint32_t out_num_nonzero_subblocks_h = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_last_num_nonzero_subblocks_h = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_last_subblock_h = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t padded_block_tiles_h_skip = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

    const uint32_t out_num_nonzero_subblocks_w = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_last_num_nonzero_subblocks_w = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t out_last_subblock_w = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t padded_subblock_tiles_addr_skip = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t padded_block_tiles_w_skip = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));

#ifndef OUT_SHARDED
    const uint32_t last_num_blocks_h_dim = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
    const uint32_t last_num_blocks_w_dim = get_arg_val<uint32_t>(static_cast<int>(rt_args_idx++));
#endif

    // COMPILE TIME ARGS
    // READER
    // in1 block args
    constexpr uint32_t in1_block_num_tiles = get_compile_time_arg_val(0);
    // in0/in1 common args
    constexpr uint32_t num_blocks_inner_dim = get_compile_time_arg_val(1);
    constexpr uint32_t num_blocks_w_dim = get_compile_time_arg_val(2);
    constexpr uint32_t num_blocks_h_dim = get_compile_time_arg_val(3);
    // in1 mcast args
    // batch args
    constexpr uint32_t batch = get_compile_time_arg_val(6);

    // WRITER
    // out tensor args
    constexpr uint32_t out_tensor_stride_w = get_compile_time_arg_val(7);
    constexpr uint32_t out_tensor_stride_h = get_compile_time_arg_val(8);
    constexpr uint32_t out_tensor_next_subblock_stride_w = get_compile_time_arg_val(9);
    constexpr uint32_t out_tensor_next_subblock_stride_h = get_compile_time_arg_val(10);
    constexpr uint32_t out_tensor_next_w_dim_block_stride = get_compile_time_arg_val(11);
    constexpr uint32_t out_tensor_next_h_dim_block_stride = get_compile_time_arg_val(12);

    // out subblock args
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(13);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(14);
    constexpr uint32_t out_subblock_tile_count = get_compile_time_arg_val(15);

    // batch args
    constexpr uint32_t MtNt = get_compile_time_arg_val(16);  // if 0
    // Don't need batch; same as batch from READER args

#ifdef FUSE_BIAS
    // in3 block args
    constexpr uint32_t in3_block_w = get_compile_time_arg_val(17);

    constexpr uint32_t dfb_id_in3 = get_named_compile_time_arg_val("cb_bias");
#endif
    constexpr bool fuse_op_reduce_scatter = static_cast<bool>(get_compile_time_arg_val(18));

    constexpr auto out_args = TensorAccessorArgs<19>();
    OpSignaler op_signaler;
    if constexpr (fuse_op_reduce_scatter) {
        op_signaler = OpSignaler(rt_args_idx);
    }
    // WRITER

    constexpr uint32_t dfb_id_in1 = get_named_compile_time_arg_val("cb_in1");

    // WRITER
    constexpr uint32_t dfb_id_out0 = get_named_compile_time_arg_val("cb_out");

    const Noc noc;
    DataflowBuffer dfb_in1(dfb_id_in1);
    DataflowBuffer dfb_out(dfb_id_out0);
#ifdef AMM_OUT_POSTED
    AmmOwFence amm_fence;  // KRN: the posted output pages' completion (amm_ow_fence.h)
#endif
    Semaphore<> sender_sem(get_compile_time_arg_val(4));
    Semaphore<> receiver_sem(get_compile_time_arg_val(5));
#ifdef FUSE_BIAS
    DataflowBuffer dfb_in3(dfb_id_in3);
#endif

    // WRITER
    // single-tile
    const uint32_t output_single_tile_size_bytes = dfb_out.get_tile_size();

    // WRITER
    const auto s = TensorAccessor(out_args, out_tensor_addr);
    AMM_OCH_SETUP(out_tensor_start_tile_id, out_tensor_stride_h)
    // `s` is only consumed inside the `#ifndef OUT_SHARDED` write path below; mark it used so
    // sharded builds don't warn (-Wunused-but-set-variable).
    (void)s;

    for (uint32_t b = 0; b < batch; ++b) {
        uint32_t out_tensor_current_h_dim_block_tile_id = out_tensor_start_tile_id;
        for (uint32_t bh = 0; bh < num_blocks_h_dim; ++bh) {
            uint32_t out_tensor_current_w_dim_block_tile_id = out_tensor_current_h_dim_block_tile_id;
            for (uint32_t bw = 0; bw < num_blocks_w_dim; ++bw) {
                for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
                    // Operand 1
                    dfb_in1.reserve_back(in1_block_num_tiles);

                    // Set in1 semaphore value to INVALID
                    receiver_sem.set(INVALID);

                    // Atomic increment source core counter
                    sender_sem.up(noc, in1_mcast_sender_noc_x, in1_mcast_sender_noc_y, 1);

                    // wait on in1 semaphore value to become VALID (set by mcast sender after it multicasts data)
                    receiver_sem.wait(VALID);
#ifdef AMM_HB0
                    // NAT29 (DESIGN.md 2.115): block 0 in two half-depth parts (K rows [0, h), then [h, 2h)), each its
                    // own handshake round with the sender; the compute starts on the first
                    if (block == 0 && bh == 0 && bw == 0 && b == 0) {
                        static_assert(num_blocks_inner_dim >= 2 && in1_block_num_tiles % 2 == 0, "AMM_HB0: two parts");
                        dfb_in1.push_back(in1_block_num_tiles / 2);
                        receiver_sem.set(INVALID);
                        sender_sem.up(noc, in1_mcast_sender_noc_x, in1_mcast_sender_noc_y, 1);
                        receiver_sem.wait(VALID);
                        dfb_in1.push_back(in1_block_num_tiles / 2);
                        continue;
                    }
#endif

                    dfb_in1.push_back(in1_block_num_tiles);
                }

#ifdef FUSE_BIAS
                // Only read bias on first batch, or we have multiple output blocks
                if ((b == 0 && bh == 0) || num_blocks_w_dim > 1) {
                    // Operand 2
                    dfb_in3.reserve_back(in3_block_w);

                    // Set in1 semaphore value to INVALID
                    receiver_sem.set(INVALID);

                    // Atomic increment source core counter
                    sender_sem.up(noc, in1_mcast_sender_noc_x, in1_mcast_sender_noc_y, 1);

                    // wait on in1 semaphore value to become VALID (set by mcast sender after it multicasts data)
                    receiver_sem.wait(VALID);

                    dfb_in3.push_back(in3_block_w);
                }
#endif

#ifndef OUT_SHARDED
                // WRITER
                const uint32_t num_blocks_h_dim_ =
                    bh >= last_num_blocks_h_dim - 1 ? last_num_blocks_h_dim : num_blocks_h_dim;
                const uint32_t num_blocks_w_dim_ =
                    bw >= last_num_blocks_w_dim - 1 ? last_num_blocks_w_dim : num_blocks_w_dim;
                uint32_t out_num_nonzero_subblocks_h_ = out_num_nonzero_subblocks_h;
                uint32_t out_num_nonzero_subblocks_w_ = out_num_nonzero_subblocks_w;
                if (bh == num_blocks_h_dim_ - 1) {
                    out_num_nonzero_subblocks_h_ = out_last_num_nonzero_subblocks_h;
                }
                if (bw == num_blocks_w_dim_ - 1) {
                    out_num_nonzero_subblocks_w_ = out_last_num_nonzero_subblocks_w;
                }
#ifdef AMM_OUT_RM
                // NAT12b: the row-major block (compute's untilize pass) as row pages (amm_rm.h)
                amm_rm::block(
                    AMM_OUT_RM, out_tensor_current_w_dim_block_tile_id, AMM_RM_ROWS, AMM_RM_W, out_tensor_stride_h,
                    bh < num_blocks_h_dim_ && bw < num_blocks_w_dim_, [](uint32_t p) { return AMM_OPAGE(p, out_tensor_stride_h); },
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
                        if (bh == num_blocks_h_dim_ - 1 && sbh == out_num_nonzero_subblocks_h_ - 1) {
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
                                if (bh < num_blocks_h_dim_ && bw < num_blocks_w_dim_) {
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
#elif defined(AMM_OUT_PERM_WB)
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
                if (bh == num_blocks_h_dim_ - 1) {
                    dfb_out.wait_front(static_cast<uint16_t>(padded_block_tiles_h_skip));
                    dfb_out.pop_front(static_cast<uint16_t>(padded_block_tiles_h_skip));
                }
#endif  // AMM_OUT_RM
#endif
                out_tensor_current_w_dim_block_tile_id += out_tensor_next_w_dim_block_stride;
            }
            out_tensor_current_h_dim_block_tile_id += out_tensor_next_h_dim_block_stride;
        }
        out_tensor_start_tile_id += MtNt;

        if (fuse_op_reduce_scatter) {
            // Signal reduce_scatter to go
            op_signaler.synchronize_workers_and_signal_op(0);
        }
    }

#ifdef OUT_SHARDED
    const uint16_t out_num_tiles = static_cast<uint16_t>(
        batch * out_num_nonzero_subblocks_h * out_num_nonzero_subblocks_w * out_subblock_w * out_subblock_h);
    dfb_out.wait_front(out_num_tiles);
    // Pop the same number of tiles that were waited for.
    dfb_out.pop_front(out_num_tiles);
#endif
#ifdef AMM_OUT_POSTED
    amm_fence.finish(dfb_out.get_write_ptr());  // every output page popped: the CB's free space takes the fence reads
#endif
#ifdef AMM_OUT_PERM_WB
    noc.async_write_barrier();
#endif
}
