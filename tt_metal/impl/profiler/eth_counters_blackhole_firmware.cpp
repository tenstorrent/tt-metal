// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "eth_counters.hpp"

// Own translation unit: the Blackhole and Wormhole firmware headers both define boot_results_t.
// Found through the SYSTEM include of the Blackhole firmware directory (see impl/CMakeLists.txt).
#include "eth_fw_api.h"

namespace tt::tt_metal::eth_counters {

namespace ec = llk::perf::eth;

std::optional<uint32_t> blackhole_firmware_address(ec::EthCounter counter, int8_t queue) {
    constexpr uint32_t live = MEM_SYSENG_ETH_LIVE_STATUS;
#define LIVE_STATUS_FIELD(field) (live + static_cast<uint32_t>(offsetof(eth_live_status_t, field)))
    switch (counter) {
        case ec::EthCounter::FW_RETRAIN_COUNT: return LIVE_STATUS_FIELD(retrain_count);
        case ec::EthCounter::FW_LINK_FLAP_COUNT: return LIVE_STATUS_FIELD(link_flap_count);
        case ec::EthCounter::FW_LINK_POLL_ALIVE_COUNT: return LIVE_STATUS_FIELD(link_poll_alive_count);
        case ec::EthCounter::FW_FRAMES_TXD: return LIVE_STATUS_FIELD(frames_txd);
        case ec::EthCounter::FW_FRAMES_TXD_OK: return LIVE_STATUS_FIELD(frames_txd_ok);
        case ec::EthCounter::FW_FRAMES_TXD_BADFCS: return LIVE_STATUS_FIELD(frames_txd_badfcs);
        case ec::EthCounter::FW_BYTES_TXD: return LIVE_STATUS_FIELD(bytes_txd);
        case ec::EthCounter::FW_BYTES_TXD_OK: return LIVE_STATUS_FIELD(bytes_txd_ok);
        case ec::EthCounter::FW_BYTES_TXD_BADFCS: return LIVE_STATUS_FIELD(bytes_txd_badfcs);
        case ec::EthCounter::FW_FRAMES_RXD: return LIVE_STATUS_FIELD(frames_rxd);
        case ec::EthCounter::FW_FRAMES_RXD_OK: return LIVE_STATUS_FIELD(frames_rxd_ok);
        case ec::EthCounter::FW_FRAMES_RXD_BADFCS: return LIVE_STATUS_FIELD(frames_rxd_badfcs);
        case ec::EthCounter::FW_FRAMES_RXD_DROPPED: return LIVE_STATUS_FIELD(frames_rxd_dropped);
        case ec::EthCounter::FW_BYTES_RXD: return LIVE_STATUS_FIELD(bytes_rxd);
        case ec::EthCounter::FW_BYTES_RXD_OK: return LIVE_STATUS_FIELD(bytes_rxd_ok);
        case ec::EthCounter::FW_BYTES_RXD_BADFCS: return LIVE_STATUS_FIELD(bytes_rxd_badfcs);
        case ec::EthCounter::FW_BYTES_RXD_DROPPED: return LIVE_STATUS_FIELD(bytes_rxd_dropped);
        case ec::EthCounter::FW_CORR_CW: return LIVE_STATUS_FIELD(corr_cw);
        case ec::EthCounter::FW_UNCORR_CW: return LIVE_STATUS_FIELD(uncorr_cw);
        case ec::EthCounter::FW_TXQ_RESEND_CNT:
            switch (queue) {
                case 0: return LIVE_STATUS_FIELD(txq0_resend_cnt);
                case 1: return LIVE_STATUS_FIELD(txq1_resend_cnt);
                case 2: return LIVE_STATUS_FIELD(txq2_resend_cnt);
                default: return std::nullopt;
            }
        case ec::EthCounter::FW_RXQ_PKT_DROP:
            switch (queue) {
                case 0: return LIVE_STATUS_FIELD(rxq0_pkt_drop);
                case 1: return LIVE_STATUS_FIELD(rxq1_pkt_drop);
                case 2: return LIVE_STATUS_FIELD(rxq2_pkt_drop);
                default: return std::nullopt;
            }
        default: return std::nullopt;
    }
#undef LIVE_STATUS_FIELD
}

}  // namespace tt::tt_metal::eth_counters
