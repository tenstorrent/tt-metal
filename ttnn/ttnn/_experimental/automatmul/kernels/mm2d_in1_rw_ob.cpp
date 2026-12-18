// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 2D in1 receiver + output writer for AMM_NOB output blocks per core (PF 2026-11-26; amm_ob_wr.h): the same
// compile-time and runtime arguments as tt-metal's reader_bmm_tile_layout_in1_receiver_writer_padding.cpp (automatmul's
// copy kernels/tt_mm2d_in1_receiver_writer.cpp: num_blocks_h_dim = the blocks per core, out_tensor_next_h_dim_block_stride
// = the block's rows x N), batch 1, no bias, interleaved output. What differs: the writes of output block j are
// interleaved with block j + 1's in1 handshakes (AMM_OB_Q subblocks after each), flushed, not acked per subblock.
// AMM_OUT_PERM_WB (an in-place DRAM-interleaved weight): output page ids remapped as in mm2d_in1_receiver_writer.cpp.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#ifdef AMM_OUT_PERM_WB
#define AMM_OPAGE(p, nf) ((p) / (nf) * (nf) + (((p) % (nf)) % AMM_OUT_PERM_WB) * 8 + ((p) % (nf)) / AMM_OUT_PERM_WB)
#endif
#include "amm_ob_wr.h"
#ifndef AMM_OB_Q
#define AMM_OB_Q 1
#endif

#include "amm_icpf.h"  // ICACHE: the kernel-scoped I$ prefetcher experiment (off unless AMM_IC_PREFETCH)
void kernel_main() {
    AMM_IC_PREFETCH_SCOPE;
    uint32_t i = 0;
    const uint32_t snd_x = get_arg_val<uint32_t>(i++);
    const uint32_t snd_y = get_arg_val<uint32_t>(i++);
    const uint32_t out_addr = get_arg_val<uint32_t>(i++);
    const uint32_t out_start = get_arg_val<uint32_t>(i++);
    const uint32_t nz_h = get_arg_val<uint32_t>(i++);        // out_num_nonzero_subblocks_h (= subblock rows)
    const uint32_t nz_h_last = get_arg_val<uint32_t>(i++);   // out_last_num_nonzero_subblocks_h
    const uint32_t sbh_last = get_arg_val<uint32_t>(i++);    // out_last_subblock_h
    i++;                                                     // padded_block_tiles_h_skip (whole subblocks: popped one by one)
    const uint32_t nsub_w = get_arg_val<uint32_t>(i++);      // out_num_nonzero_subblocks_w (= subblock columns in the CB)
    const uint32_t nz_w = get_arg_val<uint32_t>(i++);        // out_last_num_nonzero_subblocks_w
    const uint32_t sbw_last = get_arg_val<uint32_t>(i++);    // out_last_subblock_w
    const uint32_t skip = get_arg_val<uint32_t>(i++);        // padded_subblock_tiles_addr_skip
    i++;                                                     // padded_block_tiles_w_skip
    const uint32_t valid = get_arg_val<uint32_t>(i++);       // last_num_blocks_h_dim
    const uint32_t validw = get_arg_val<uint32_t>(i++);      // last_num_blocks_w_dim (AMM_NOBW: N blocks in the tensor)
    // the full N blocks' last subblock column (AMM_NOBW; = the last block's on a core with one N block)
    const uint32_t nz_w_full = get_arg_val<uint32_t>(i++);
    const uint32_t sbw_full = get_arg_val<uint32_t>(i++);
    const uint32_t skip_full = get_arg_val<uint32_t>(i++);
    (void)nz_h;

    constexpr uint32_t in1_block_num_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t nb = get_compile_time_arg_val(1);
    constexpr uint32_t nobw = get_compile_time_arg_val(2);       // N blocks per core
    constexpr uint32_t nob = get_compile_time_arg_val(3) * nobw;  // output blocks per core (M blocks x N blocks)
    constexpr uint32_t bw_stride = get_compile_time_arg_val(11);  // out_tensor_next_w_dim_block_stride
    constexpr uint32_t nf = get_compile_time_arg_val(8);  // out_tensor_stride_h
    constexpr uint32_t sub_stride_w = get_compile_time_arg_val(9);
    constexpr uint32_t sub_stride_h = get_compile_time_arg_val(10);
    constexpr uint32_t ob_stride = get_compile_time_arg_val(12);
    constexpr uint32_t sw = get_compile_time_arg_val(13);
    constexpr uint32_t sh = get_compile_time_arg_val(14);
    constexpr uint32_t sub_tiles = get_compile_time_arg_val(15);
    constexpr auto out_args = TensorAccessorArgs<19>();
    constexpr uint32_t nsub_h = AMM_OB_NSUBH;  // subblock rows per block (host define)

    const Noc noc;
    DataflowBuffer dfb_in1(get_named_compile_time_arg_val("cb_in1"));
    DataflowBuffer dfb_out(get_named_compile_time_arg_val("cb_out"));
    Semaphore<> sender_sem(get_compile_time_arg_val(4));
    Semaphore<> receiver_sem(get_compile_time_arg_val(5));
    const auto s = TensorAccessor(out_args, out_addr);
    AmmObWriter<Noc, DataflowBuffer, decltype(s)> wr{noc, dfb_out, s, dfb_out.get_tile_size(), nob, valid, nsub_h, nsub_w,
                                                     nz_h_last, sbh_last, nz_w, sbw_last, skip, sub_tiles, sh, sw, nf,
                                                     sub_stride_w, sub_stride_h, ob_stride, out_start,
                                                     nobw, validw, bw_stride, nz_w_full, sbw_full, skip_full};
#ifdef AMM_OUT_POSTED
    AmmOwFence amm_fence;  // KRN: the posted output pages' completion (amm_ow_fence.h)
    wr.fence = &amm_fence;
#endif

    for (uint32_t ob = 0; ob < nob; ++ob) {
        for (uint32_t block = 0; block < nb; ++block) {
            dfb_in1.reserve_back(in1_block_num_tiles);
            receiver_sem.set(INVALID);
            sender_sem.up(noc, snd_x, snd_y, 1);
            // the finished blocks' subblocks, AMM_OB_Q at a time, while this block's multicast is on its way: after the
            // ready signal, so a write that waits for the NoC (all cores write at once) does not delay the in1 sender's
            // multicast (exabox 237696 zones, qkv4k M=4096: written after the push, the writes held the ready signal and
            // the senders waited 116 k cycles per core for their receivers)
            wr.write_upto(ob, AMM_OB_Q);
            receiver_sem.wait(VALID);
            dfb_in1.push_back(in1_block_num_tiles);
        }
    }
    wr.write_upto(nob, 0xffffffffu);
#ifdef AMM_OUT_POSTED
    amm_fence.finish(dfb_out.get_write_ptr());  // every output page popped: the CB's free space takes the fence reads
#endif
    noc.async_write_barrier();
}
