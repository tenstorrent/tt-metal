// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Active-ERISC side of the X280 TX offload: pulls frames the X280 has written into its LIM slot ring,
// and sends each one through raw TX queue #2. The host has already turned keepalives off and
// programmed TX header table entry `txhdr_id`.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/ethernet/tunneling.h"
#include "../../../include/eth_offload_abi.h"

namespace {

constexpr uint32_t kTxq = 2;
constexpr uint32_t kTxqCmdRaw = 1;
constexpr uint32_t kTxqPktCfgSelSw = 0x80;

inline volatile uint32_t* l1_word(uint32_t addr) { return reinterpret_cast<volatile uint32_t*>(addr); }

}  // namespace

void kernel_main() {
    const uint32_t frames = get_arg_val<uint32_t>(0);
    const uint32_t frame_bytes = get_arg_val<uint32_t>(1);
    const uint32_t slots = get_arg_val<uint32_t>(2);
    const uint32_t slot_bytes = get_arg_val<uint32_t>(3);
    const uint32_t max_batch = get_arg_val<uint32_t>(4);
    const uint32_t x_noc_x = get_arg_val<uint32_t>(5);
    const uint32_t x_noc_y = get_arg_val<uint32_t>(6);
    const uint32_t txhdr_id = get_arg_val<uint32_t>(7);

    auto* res = reinterpret_cast<volatile eob_erisc_result_t*>(EOB_L1_RESULT);
    volatile uint32_t* produced = l1_word(EOB_L1_TX_PRODUCED);
    volatile uint32_t* stop = l1_word(EOB_L1_STOP);
    volatile uint32_t* staging = l1_word(EOB_L1_STAGING);
    const uint64_t lim_ring = get_noc_addr(x_noc_x, x_noc_y, EOB_LIM_RING);
    const uint64_t lim_consumed = get_noc_addr(x_noc_x, x_noc_y, EOB_LIM_TX_CONSUMED);

    eth_txq_reg_write(kTxq, kTxqPktCfgSelSw, txhdr_id);
    eth_txq_reg_write(kTxq, ETH_TXQ_TRANSFER_SIZE_BYTES, frame_bytes);
    *l1_word(EOB_L1_READY) = EOB_READY_MAGIC;

    uint32_t rd_issued = 0;
    uint32_t rd_done = 0;
    uint32_t tx_sent = 0;
    bool reading = false;
    uint32_t batches = 0;
    uint32_t biggest = 0;
    uint32_t busy_polls = 0;
    uint32_t idle_polls = 0;
    uint64_t t_first = 0;
    uint32_t error = EOB_ERR_NONE;

    while (tx_sent < frames) {
        invalidate_l1_cache();
        const uint32_t p = *produced;
        if (!reading) {
            // A slot is free once its previous frame has been sent; only the last CMD can still be reading.
            const uint32_t room = tx_sent + slots - 1;
            uint32_t end = p < room ? p : room;
            if (end - rd_issued > max_batch) {
                end = rd_issued + max_batch;
            }
            if (end != rd_issued) {
                if (t_first == 0) {
                    t_first = eth_read_wall_clock();
                }
                for (uint32_t i = rd_issued; i != end; ++i) {
                    const uint32_t off = (i % slots) * slot_bytes;
                    noc_async_read(lim_ring + off, EOB_L1_DATA + off, frame_bytes);
                }
                biggest = end - rd_issued > biggest ? end - rd_issued : biggest;
                rd_issued = end;
                reading = true;
                ++batches;
            } else if (tx_sent == rd_done) {
                ++idle_polls;
                if (*stop == EOB_STOP_MAGIC) {
                    error = EOB_ERR_STOPPED;
                    break;
                }
            }
        }
        if (reading && ncrisc_noc_reads_flushed(noc_index)) {
            rd_done = rd_issued;
            reading = false;
            noc_async_writes_flushed();
            staging[0] = rd_done;
            noc_async_write(EOB_L1_STAGING, lim_consumed, 16);
        }
        if (tx_sent != rd_done) {
            if (internal_::eth_txq_is_busy(kTxq)) {
                ++busy_polls;
            } else {
                eth_txq_reg_write(
                    kTxq, ETH_TXQ_TRANSFER_START_ADDR, EOB_L1_DATA + (tx_sent % slots) * slot_bytes);
                eth_txq_reg_write(kTxq, ETH_TXQ_CMD, kTxqCmdRaw);
                ++tx_sent;
            }
        }
    }
    while (internal_::eth_txq_is_busy(kTxq)) {
    }
    const uint64_t t_last = eth_read_wall_clock();
    noc_async_write_barrier();

    res->frames = tx_sent;
    res->batches = batches;
    res->max_batch = biggest;
    res->busy_polls = busy_polls;
    res->stalls = idle_polls;
    res->t_first = t_first;
    res->t_last = t_last;
    res->bytes = static_cast<uint64_t>(tx_sent) * frame_bytes;
    res->drops = 0;
    res->error = error;
    res->done = EOB_DONE_MAGIC;
}
