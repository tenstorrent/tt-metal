// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of reader_bmm_tile_layout_in1_ring_all_gather.cpp, which lives beside it, for the gather_in0
// matmul's in1 read from the weight itself: from DRAM (IN1_DRAM_INTERLEAVED, IN1_DRAM_SHARDED), or in place from
// this core's L1 shard (neither). The original keeps the GlobalCircularBuffer transports, several weights and the
// fused reduce-scatter signaler; PrefetcherPipe in1 is reader_bmm_tile_layout_in1_prefetcher_pipe_metal2.cpp.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

#if defined(IN1_DRAM_INTERLEAVED)
template <typename TensorAccessorType, typename DFB>
void read_block_from_dram(
    const Noc& noc,
    DFB& dfb,
    const TensorAccessorType& s1,
    uint32_t tensor_width_in_tiles,
    uint32_t block_w_idx,
    uint32_t block_h_idx,
    uint32_t block_w_t,
    uint32_t block_h_t,
    uint32_t tile_size_bytes) {
    uint32_t write_offset = 0;

    // Horizontal idx + vertical idx * width = row major index
    const uint32_t block_tile_id = (block_w_idx * block_w_t) + ((block_h_idx * block_h_t) * tensor_width_in_tiles);
    for (uint32_t h = 0; h < block_h_t; ++h) {
        const uint32_t tile_id = block_tile_id + (h * tensor_width_in_tiles);
        for (uint32_t w = 0; w < block_w_t; ++w) {
            noc.async_read(s1, dfb, tile_size_bytes, {.page_id = tile_id + w}, {.offset_bytes = write_offset});
            write_offset += tile_size_bytes;
        }
    }
    noc.async_read_barrier();
}
#endif

void kernel_main() {
    constexpr auto in1_block_height_in_tiles = get_arg(args::in1_block_height_in_tiles);  // Padded block shape
    constexpr auto in1_block_width_in_tiles = get_arg(args::in1_block_width_in_tiles);
    constexpr auto num_blocks = get_arg(args::num_blocks);
    constexpr auto out_block_num_tiles = get_arg(args::out_block_num_tiles);

    // A core that only fills out the ring's rectangle: it holds no shard and takes no part.
    if (get_arg(args::is_worker_core) == 0) {
        return;
    }
    const uint32_t ring_idx = get_arg(args::ring_idx);

    const Noc noc;
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);

    constexpr uint32_t in1_block_num_tiles = in1_block_height_in_tiles * in1_block_width_in_tiles;
    constexpr uint32_t in1_single_tile_size_bytes = get_tile_size(dfb::in1);

#if defined(IN1_DRAM_INTERLEAVED)
    constexpr auto in1_tensor_width_in_tiles = get_arg(args::in1_tensor_width_in_tiles);
    const auto s1 = TensorAccessor(tensor::in1);
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t block_idx = (ring_idx + block) % num_blocks;

        dfb_in1.reserve_back(in1_block_num_tiles);
        read_block_from_dram(
            noc,
            dfb_in1,
            s1,
            in1_tensor_width_in_tiles,
            ring_idx,
            block_idx,
            in1_block_width_in_tiles,
            in1_block_height_in_tiles,
            in1_single_tile_size_bytes);
        dfb_in1.push_back(in1_block_num_tiles);
    }
#elif defined(IN1_DRAM_SHARDED)
    // Each core reads from its own bank; the cores on one row that share a bank read it at different offsets.
    constexpr auto in1_block_page_size = get_arg(args::in1_block_page_size);
    constexpr auto in1_block_page_size_last = get_arg(args::in1_block_page_size_last);
    constexpr auto in1_block_width_num_pages = get_arg(args::in1_block_width_num_pages);
    constexpr auto in1_shard_width_in_dram = get_arg(args::in1_shard_width_in_dram);
    const uint32_t dram_bank_id = get_arg(args::dram_bank_id);
    const uint32_t vc = get_arg(args::vc);
    const uint32_t dram_read_offset = get_arg(args::dram_read_offset);

    const auto s1 = TensorAccessor(tensor::in1);
    const uint32_t in1_shard_width_offset_bytes = in1_shard_width_in_dram * in1_single_tile_size_bytes;
    const uint32_t in1_dram_shard_block_size_bytes = in1_shard_width_offset_bytes * in1_block_height_in_tiles;
    const uint32_t dram_read_offset_bytes = dram_read_offset * in1_block_width_in_tiles * in1_single_tile_size_bytes;

    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t block_idx = (ring_idx + block) % num_blocks;
        uint32_t l1_read_addr_in1 = block_idx * in1_dram_shard_block_size_bytes + dram_read_offset_bytes;
        // Operand 1
        dfb_in1.reserve_back(in1_block_num_tiles);
        uint32_t l1_write_addr_in1 = dfb_in1.get_write_ptr();

        const BankView dram_bank(s1);
        for (uint32_t h = 0; h < in1_block_height_in_tiles; ++h) {
            uint32_t curr_l1_read_addr_in1 = l1_read_addr_in1;
            for (uint32_t w = 0; w < in1_block_width_num_pages; ++w) {
                const uint32_t curr_page_size =
                    w == in1_block_width_num_pages - 1 ? in1_block_page_size_last : in1_block_page_size;
                noc.set_async_read_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
                    dram_bank, curr_page_size, {.bank_id = dram_bank_id, .offset_bytes = 0}, NocOptVals{.vc = vc});
                noc.async_read_with_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
                    dram_bank,
                    CoreLocalMem<uint32_t>(l1_write_addr_in1),
                    curr_page_size,
                    {.bank_id = dram_bank_id, .offset_bytes = curr_l1_read_addr_in1},
                    {},
                    NocOptVals{.vc = vc});
                curr_l1_read_addr_in1 += curr_page_size;
                l1_write_addr_in1 += curr_page_size;
            }
            l1_read_addr_in1 += in1_shard_width_offset_bytes;
        }

        noc.async_read_barrier();
        dfb_in1.push_back(in1_block_num_tiles);
    }
#else
    // in1 is this core's L1 shard, already resident: the buffer borrows it, so publishing it to compute
    // moves no data. Compute reads each K-block in place.
    constexpr auto in1_resident_num_tiles = get_arg(args::in1_resident_num_tiles);
    dfb_in1.reserve_back(in1_resident_num_tiles);
    dfb_in1.push_back(in1_resident_num_tiles);
#endif

    // The output stays resident in the sharded output tensor; wait for compute to finish it so this
    // buffer has the consumer every buffer needs. The pop releases compute's credits (the kernel-exit
    // drain waits for them) and leaves the data in place.
    dfb_out.wait_front(out_block_num_tiles);
    dfb_out.pop_front(out_block_num_tiles);

#if defined(IN1_DRAM_SHARDED)
    // Restore only NCRISC read_cmd_buf NOC_CTRL VC to firmware default; a full set_async_read_state
    // would also clobber NOC_TARG_ADDR_* / NOC_AT_LEN_BE sticky regs that the next kernel's async_read_*_with_state
    // fast paths read.
    const uint32_t noc_rd_cmd_field =
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1);
    NOC_CMD_BUF_WRITE_REG(noc_index, NCRISC_RD_CMD_BUF, NOC_CTRL, noc_rd_cmd_field);
#endif
}
