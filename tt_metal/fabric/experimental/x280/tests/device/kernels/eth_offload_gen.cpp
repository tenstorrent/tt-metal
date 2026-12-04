// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Raw frame generator for the X280 RX offload: sends `frames` frames of `frame_bytes` through raw TX
// queue #2, as fast as the queue accepts them or `gap_ticks` wall-clock (AICLK) cycles apart, each carrying its sequence number in
// its first payload word. Two buffers alternate so the next frame is stamped while the last is sent.
// The host has already turned keepalives off and programmed TX header table entry `txhdr_id`.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/ethernet/tunneling.h"
#include "../../../include/eth_offload_abi.h"

namespace {

constexpr uint32_t kTxq = 2;
constexpr uint32_t kTxqCmdRaw = 1;
constexpr uint32_t kTxqPktCfgSelSw = 0x80;

}  // namespace

void kernel_main() {
    const uint32_t frames = get_arg_val<uint32_t>(0);
    const uint32_t frame_bytes = get_arg_val<uint32_t>(1);
    const uint32_t gap_ticks = get_arg_val<uint32_t>(2);
    const uint32_t txhdr_id = get_arg_val<uint32_t>(3);

    auto* res = reinterpret_cast<volatile eob_erisc_result_t*>(EOB_L1_RESULT);
    const uint32_t stride = (frame_bytes + 63u) & ~63u;
    for (uint32_t b = 0; b < 2; ++b) {
        auto* buf = reinterpret_cast<volatile uint32_t*>(EOB_L1_DATA + b * stride);
        for (uint32_t w = 0; w < frame_bytes / 4; ++w) {
            buf[w] = 0xA5000000u | (b << 16) | w;
        }
    }
    eth_txq_reg_write(kTxq, kTxqPktCfgSelSw, txhdr_id);
    eth_txq_reg_write(kTxq, ETH_TXQ_TRANSFER_SIZE_BYTES, frame_bytes);

    uint32_t busy_polls = 0;
    const uint64_t t_first = eth_read_wall_clock();
    uint64_t next = t_first;
    for (uint32_t i = 0; i < frames; ++i) {
        const uint32_t addr = EOB_L1_DATA + (i & 1u) * stride;
        *reinterpret_cast<volatile uint32_t*>(addr) = i;
        if (gap_ticks != 0) {
            while (eth_read_wall_clock() < next) {
            }
            next += gap_ticks;
        }
        while (internal_::eth_txq_is_busy(kTxq)) {
            ++busy_polls;
        }
        eth_txq_reg_write(kTxq, ETH_TXQ_TRANSFER_START_ADDR, addr);
        eth_txq_reg_write(kTxq, ETH_TXQ_CMD, kTxqCmdRaw);
    }
    while (internal_::eth_txq_is_busy(kTxq)) {
    }
    const uint64_t t_last = eth_read_wall_clock();

    res->frames = frames;
    res->batches = 0;
    res->max_batch = 0;
    res->busy_polls = busy_polls;
    res->stalls = 0;
    res->t_first = t_first;
    res->t_last = t_last;
    res->bytes = static_cast<uint64_t>(frames) * frame_bytes;
    res->drops = 0;
    res->error = EOB_ERR_NONE;
    res->done = EOB_DONE_MAGIC;
}
