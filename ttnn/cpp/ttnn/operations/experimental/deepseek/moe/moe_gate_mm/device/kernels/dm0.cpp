// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

// Triple buffering constants
#define NUM_SLOTS 3  // 3 slots in CB

// Helper macros for counter advancement (avoids modulo on RISC-V)
#define ADVANCE_SLOT(s)       \
    do {                      \
        (s)++;                \
        if ((s) >= NUM_SLOTS) \
            (s) = 0;          \
    } while (0)
#define ADVANCE_TRID(t)      \
    do {                     \
        (t)++;               \
        if ((t) > NUM_SLOTS) \
            (t) = 1;         \
    } while (0)

void kernel_main() {
    // Compile time arguments
    constexpr uint32_t layer_id = get_named_compile_time_arg_val("layer_id");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t collector_physical_x = get_named_compile_time_arg_val("collector_physical_x");
    constexpr uint32_t collector_physical_y = get_named_compile_time_arg_val("collector_physical_y");
    constexpr uint32_t first_physical_x = get_named_compile_time_arg_val("first_physical_x");
    constexpr uint32_t first_physical_y = get_named_compile_time_arg_val("first_physical_y");

    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    // Run-time arguments
    uint32_t argidx = 0;
    const auto dram_bank_id = get_arg_val<uint32_t>(argidx++);
    const auto vchannel = get_arg_val<uint32_t>(argidx++);
    const auto in_addr = get_arg_val<uint32_t>(argidx++);
    const auto w_addr = get_arg_val<uint32_t>(argidx++);
    const auto out_addr = get_arg_val<uint32_t>(argidx++);
    const auto partial_semaphore = get_arg_val<uint32_t>(argidx++);
    const auto is_send_core = get_arg_val<uint32_t>(argidx++);
    const auto neighbor1_physical_x = get_arg_val<uint32_t>(argidx++);
    const auto neighbor1_physical_y = get_arg_val<uint32_t>(argidx++);
    const auto neighbor2_physical_x = get_arg_val<uint32_t>(argidx++);
    const auto neighbor2_physical_y = get_arg_val<uint32_t>(argidx++);
    const auto core_id = get_arg_val<uint32_t>(argidx++);
    const auto collector_semaphore = get_arg_val<uint32_t>(argidx++);

    // CBs
    constexpr auto cb_r2c_w_id = tt::CBIndex::c_0;
    constexpr auto cb_s2c_in_id = tt::CBIndex::c_1;
    constexpr auto cb_c2w_rdy_id = tt::CBIndex::c_2;
    constexpr auto cb_w2c_in2_id = tt::CBIndex::c_3;
    constexpr auto cb_s2c_out_id = tt::CBIndex::c_4;
    constexpr auto cb_w2c_in3_id = tt::CBIndex::c_5;
    constexpr auto cb_w2c_in4_id = tt::CBIndex::c_6;
    constexpr auto cb_w2c_in5_id = tt::CBIndex::c_7;
    constexpr auto cb_w2c_in6_id = tt::CBIndex::c_8;
    constexpr auto cb_w2c_in7_id = tt::CBIndex::c_9;

    CircularBuffer cb_r2c_w(cb_r2c_w_id);

    // Tile sizes
    constexpr uint32_t in_tile_size = get_tile_size(cb_s2c_in_id);
    constexpr uint32_t w_tile_size = get_tile_size(cb_r2c_w_id);
    constexpr uint32_t out_tile_size = get_tile_size(cb_s2c_out_id);

    // NOC Packet size
    constexpr uint32_t noc_packet_size = 8192;

    // Constants for MoE Gate MM
    const uint32_t num_w_tiles_h = is_send_core ? (2 * 72) : (2 * 76 + 1);
    constexpr uint32_t num_w_tiles_w = 1;

    //-------------------------------------------------------------------------
    // W reading constants
    //-------------------------------------------------------------------------
    constexpr uint32_t w_txns_per_block = 8;
    constexpr uint32_t w_tiles_per_txn = noc_packet_size / 2048;
    constexpr uint32_t w_tiles_per_block = w_tiles_per_txn * w_txns_per_block;
    const uint32_t w_num_blocks = num_w_tiles_h * num_w_tiles_w / w_tiles_per_block;
    const uint32_t w_remaining_tiles = (num_w_tiles_h * num_w_tiles_w) % w_tiles_per_block;
    const uint32_t w_last_block_txns = (w_remaining_tiles + w_tiles_per_txn - 1) / w_tiles_per_txn;  // Ceiling division

    //-------------------------------------------------------------------------
    // DRAM Reading constants
    //-------------------------------------------------------------------------
    constexpr uint32_t w_bytes_per_block = w_tiles_per_block * w_tile_size;
    constexpr uint32_t w_bytes_per_txn = w_tiles_per_txn * w_tile_size;

    // This core reads its own DRAM bank of w, by byte offset into the tensor's region of that bank
    const auto w_accessor = TensorAccessor(w_args, w_addr);
    const BankView w_bank(w_accessor);

    const Noc noc;

    //-------------------------------------------------------------------------
    // CB addresses
    //-------------------------------------------------------------------------
    const uint32_t w_cb_base_addr = cb_r2c_w.get_write_ptr();

    // Precompute slot addresses (avoid multiply in hot loop)
    // Each slot holds txns_per_block tiles
    uint32_t slot_addr[NUM_SLOTS][w_txns_per_block];

    uint32_t slot_addr_offset = 0;
    for (uint32_t i = 0; i < NUM_SLOTS; ++i) {
        for (uint32_t j = 0; j < w_txns_per_block; ++j) {
            slot_addr[i][j] = w_cb_base_addr + slot_addr_offset;
            slot_addr_offset += w_bytes_per_txn;
        }
    }

    //-------------------------------------------------------------------------
    // Variables to track pipeline state
    //-------------------------------------------------------------------------
    uint32_t trid_to_issue = 1, trid_to_wait = 1, slot_to_issue = 0;
    bool txns_in_flight = false;

    // We reserve one to kick start the pipeline, and then it is steady state
    cb_r2c_w.reserve_back(w_tiles_per_block);

    //-------------------------------------------------------------------------
    // Pipelined reading of W0/W1
    //-------------------------------------------------------------------------
    uint32_t w_dram_read_offset = 0;

    for (uint32_t block_id = 0; block_id < w_num_blocks; ++block_id) {
        // Program the read state (bank, txn size, VC) with the trid this block's reads carry
        noc.set_async_read_state<NocOptions::TXN_ID | NocOptions::CUSTOM_VC, w_bytes_per_txn>(
            w_bank, w_bytes_per_txn, {.bank_id = dram_bank_id}, {.vc = vchannel, .trid = trid_to_issue});
        for (uint32_t txn_id = 0; txn_id < w_txns_per_block; ++txn_id) {
            noc.async_read_with_state<NocOptions::TXN_ID, w_bytes_per_txn>(
                w_bank,
                CoreLocalMem<uint32_t>(slot_addr[slot_to_issue][txn_id]),
                w_bytes_per_txn,
                {.bank_id = dram_bank_id, .offset_bytes = w_dram_read_offset},
                {},
                {.trid = trid_to_issue});
            w_dram_read_offset += w_bytes_per_txn;
        }

        ADVANCE_SLOT(slot_to_issue);
        ADVANCE_TRID(trid_to_issue);

        // Only when we first start the pipeline, we don't have any txns in flight
        if (txns_in_flight) {
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = trid_to_wait});
            cb_r2c_w.push_back(w_tiles_per_block);

            ADVANCE_TRID(trid_to_wait);

            // Reserve for next block
            // Reserve back is not incremental, so to reserve one more, we need to reserve 2
            // This accounts for the one we already have reserved (for in-flight read)
            cb_r2c_w.reserve_back(w_tiles_per_block * 2);
        }
        txns_in_flight = true;
    }

    // Issue txns for the last block
    noc.set_async_read_state<NocOptions::TXN_ID | NocOptions::CUSTOM_VC, w_bytes_per_txn>(
        w_bank, w_bytes_per_txn, {.bank_id = dram_bank_id}, {.vc = vchannel, .trid = trid_to_issue});
    for (uint32_t txn_id = 0; txn_id < w_last_block_txns; ++txn_id) {
        noc.async_read_with_state<NocOptions::TXN_ID, w_bytes_per_txn>(
            w_bank,
            CoreLocalMem<uint32_t>(slot_addr[slot_to_issue][txn_id]),
            w_bytes_per_txn,
            {.bank_id = dram_bank_id, .offset_bytes = w_dram_read_offset},
            {},
            {.trid = trid_to_issue});
        w_dram_read_offset += w_bytes_per_txn;
    }

    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = trid_to_wait});
    cb_r2c_w.push_back(w_tiles_per_block);

    ADVANCE_TRID(trid_to_wait);

    // Drain the pipeline - the last txn in flight
    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = trid_to_wait});
    cb_r2c_w.push_back(w_tiles_per_block);

    // The custom VC programmed into the read cmd buf's NOC_CTRL persists across kernel launches; restore the
    // firmware default (VC=1) so later readers on this core don't inherit it.
    noc_read_init_state<read_cmd_buf>(noc_index);
}

#undef ADVANCE_TRID
#undef ADVANCE_SLOT
#undef NUM_SLOTS
