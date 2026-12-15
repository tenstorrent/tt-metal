// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

#ifndef ETH_FW_BOOT_RESULTS_H
#define ETH_FW_BOOT_RESULTS_H

// Boot results: the status, training results, and live counters that the ETH FW
// writes to L1 at BOOT_RESULTS_ADDR.

#include <stdint.h>
#include <stddef.h>

#include "eth_fw_defs.h"
#include "eth_fw_l1_map.h"

namespace bh_eth {

typedef struct {
  uint32_t patch : 8;
  uint32_t minor : 8;
  uint32_t major : 8;
  uint32_t unused : 8;
} fw_version_t;

typedef struct {
  uint8_t pcb_type; // 0
  uint8_t asic_location;
  uint8_t eth_id;
  uint8_t logical_eth_id;
  uint32_t board_id_hi;  // 1
  uint32_t board_id_lo;  // 2
  uint32_t mac_addr_org; // 3
  uint32_t mac_addr_id;  // 4
  uint32_t asic_id_hi;   // 5
  uint32_t asic_id_lo;   // 6
  uint32_t req_ack;      // 7
} chip_info_t;

static_assert(sizeof(chip_info_t) == 32, "chip_info_t size is not 32 bytes");
static_assert(offsetof(chip_info_t, board_id_hi) == 1 * 4, "chip_info_t.board_id_hi must be at dw 1");

// Holds the stage the fw is in in accordance with the layout shared with tt-metal
typedef struct {
  uint32_t stage[2];
} eth_fw_stage_t;

typedef struct {
  // Basic status
  uint32_t postcode;                // 0
  eth_port_state_e port_state;      // 1
  link_train_status_e train_status; // 2
  uint32_t train_speed;             // 3 - Actual resulting speed from training

  eth_fw_stage_t eth_fw_stage; // 4-5 - Execution-stage breadcrumb

  uint32_t spare[28 - 6]; // 6-27

  // Heartbeat
  uint32_t heartbeat[4]; // 28-31
} eth_status_t;

static_assert(sizeof(eth_status_t) == 128, "eth_status_t size is not 128 bytes");
static_assert(offsetof(eth_status_t, eth_fw_stage) == 4 * 4, "eth_status_t.eth_fw_stage must be at dw 4");

typedef struct {
  uint32_t postcode;          // 0
  uint32_t serdes_inst;       // 1
  uint32_t serdes_lane_mask;  // 2
  uint32_t target_speed;      // 3 - Target speed from the boot params
  uint32_t data_rate;         // 4
  uint32_t data_width;        // 5
  uint32_t spare_main[8 - 6]; // 6-7

  // Training retries
  uint32_t anlt_retry_cnt;      // 8
  uint32_t manual_eq_retry_cnt; // 9

  // LCPLL
  uint32_t lcpll_lock_fail_cnt; // 10

  // Manual EQ sigdet loss during the RX EQ (linkeval ack) poll, accumulated over all attempts:
  // [15:0] sigdet 1->0 drops, [31:16] ~1 ms samples without sigdet (saturating)
  uint32_t man_eq_sigdet_loss;      // 11 - RX EQ calls: bits 15:0 with a sigdet drop, 31:16 with no sigdet
  uint32_t lcpll_retry_cnt;         // 12 - CMN resets after an LCPLL lock failure in this op, at boot only
  uint32_t man_eq_sigdet_abort_cnt; // 13 - EQ aborts on sigdet loss in this op, up to ETH_SIGDET_ABORT_MAX
  uint32_t spare[16 - 14];          // 14-15

  // BIST
  uint32_t bist_mode;      // 16
  uint32_t bist_test_time; // 17
  // test_time in cycles for bist mode 0 and ms for bist mode 1
  uint32_t bist_err_cnt_lo[NUM_SERDES_LANES];          // 18-25
  uint32_t bist_err_cnt_hi[NUM_SERDES_LANES];          // 26-33
  uint32_t bist_err_cnt_overflow_nt[NUM_SERDES_LANES]; // 34-41

  uint32_t cdr_unlocked_cnt;       // 42
  uint32_t cdr_unlock_transitions; // 43

  uint32_t initial_serdes_init;      // 44 - 1 from the SerDes set-up until the first SerDes up
  uint32_t serdes_out_of_reset;      // 45 - 1 = the SerDes CMN block is out of reset
  uint32_t serdes_lane_out_of_reset; // 46 - 1 = this tile's lanes are out of reset

  uint32_t host_msg; // 47 - Communication field for host/firmware handshake

  // Training times
  uint32_t man_eq_cmn_pstate_time;     // 48
  uint32_t man_eq_tx_ack_time;         // 49
  uint32_t man_eq_rx_ack_time;         // 50
  uint32_t man_eq_rx_eq_assert_time;   // 51
  uint32_t man_eq_rx_eq_deassert_time; // 52
  uint32_t anlt_auto_neg_time;         // 53
  uint32_t anlt_link_train_time;       // 54
  uint32_t anlt_retrain_time;          // 55 - LT time of a retrain that restarts LT
  uint32_t cdr_lock_time;              // 56
  uint32_t bist_lock_time;             // 57
  uint32_t man_eq_sigdet_time;         // 58
  uint32_t lcpll_check_time;           // 59

  uint32_t spare_time[62 - 60];                // 60-61
  uint32_t serdes_reset_deassert_timestamp_hi; // 62
  uint32_t serdes_reset_deassert_timestamp_lo; // 63
} serdes_results_t;

static_assert(sizeof(serdes_results_t) == 256, "serdes_results_t size is not 256 bytes");
typedef struct {
  uint32_t postcode; // 0

  uint32_t macpcs_retry_cnt;         // 1
  eth_mac_fault_e rx_rs_link_fault;  // 2 - Last MAC RS RX link fault status, from the link wait loop
  eth_train_state_e eth_train_state; // 3 - The current training state, to show where a failure occurs
  uint32_t link_wait_retry_cnt;      // 4 - Link-wait time-outs in this op, up to ETH_LINK_WAIT_MAX_ATTEMPTS
  uint32_t spare[24 - 5];            // 5-23

  // Training times
  uint32_t link_up_time;   // 24
  uint32_t chip_info_time; // 25

  uint32_t spare_time[30 - 26];                // 26-29
  uint32_t macpcs_reset_deassert_timestamp_hi; // 30
  uint32_t macpcs_reset_deassert_timestamp_lo; // 31
} macpcs_results_t;

static_assert(sizeof(macpcs_results_t) == 128, "macpcs_results_t size is not 128 bytes");

// The link-health levels of the last link-state poll. One byte for each signal.
typedef struct {
  uint8_t sigdet_lanes;    // 0 - Signal detect, one bit for each active lane
  uint8_t cdr_lock_lanes;  // 1 - CDR lock, one bit for each active lane
  uint8_t rs_local_fault;  // 2 - 1 = RS local fault now
  uint8_t rs_remote_fault; // 3 - 1 = RS remote fault now
} eth_link_health_t;

static_assert(sizeof(eth_link_health_t) == 4, "eth_link_health_t size is not 4 bytes");

typedef struct {
  uint32_t retrain_cnt;          // 0
  uint32_t rx_link_up;           // 1 - PCS link up
  eth_link_health_t link_health; // 2
  uint16_t rs_local_fault_cnt;   // 3 lo - RS local fault events, saturates at 0xFFFF
  uint16_t rs_remote_fault_cnt;  // 3 hi - RS remote fault events, saturates at 0xFFFF
  uint64_t link_state_ts;        // 4,5 - PTP time of the last link-state poll
  uint64_t counter_ts;           // 6,7 - PTP time of the last counter poll

  // Snapshot registers
  uint64_t frames_txd;         // 8,9 - Cumulative TX Packets Transmitted count
  uint64_t frames_txd_ok;      // 10,11 - Cumulative TX Packets Transmitted OK count
  uint64_t frames_txd_badfcs;  // 12,13 - Cumulative TX Packets Transmitted with BAD FCS count
  uint64_t bytes_txd;          // 14,15 - Cumulative TX Bytes Transmitted count
  uint64_t bytes_txd_ok;       // 16,17 - Cumulative TX Bytes Transmitted OK count
  uint64_t bytes_txd_badfcs;   // 18,19 - Cumulative TX Bytes Transmitted with BAD FCS count
  uint64_t frames_rxd;         // 20,21 - Cumulative Packets Received count
  uint64_t frames_rxd_ok;      // 22,23 - Cumulative Packets Received OK count
  uint64_t frames_rxd_badfcs;  // 24,25 - Cumulative Packets Received with BAD FCS count
  uint64_t frames_rxd_dropped; // 26,27 - Cumulative Dropped Packets Received count
  uint64_t bytes_rxd;          // 28,29 - Cumulative Bytes received count
  uint64_t bytes_rxd_ok;       // 30,31 - Cumulative Bytes received OK count
  uint64_t bytes_rxd_badfcs;   // 32,33 - Cumulative Bytes received with BAD FCS count
  uint64_t bytes_rxd_dropped;  // 34,35 - Cumulative Bytes received and dropped count
  uint64_t corr_cw;            // 36,37 - Cumulative Corrected Codeword count
  uint64_t uncorr_cw;          // 38,39 - Cumulative Uncorrected Codeword count

  // TX/RX Queue registers
  uint64_t txq0_resend_cnt; // 40,41 - Cumulative Packet Reset count on TXQ0
  uint64_t txq1_resend_cnt; // 42,43 - Cumulative Packet Reset count on TXQ1
  uint64_t txq2_resend_cnt; // 44,45 - Cumulative Packet Reset count on TXQ2
  uint64_t rxq0_pkt_drop;   // 46,47 - Cumulative Packet Drop count on RXQ0
  uint64_t rxq1_pkt_drop;   // 48,49 - Cumulative Packet Drop count on RXQ1
  uint64_t rxq2_pkt_drop;   // 50,51 - Cumulative Packet Drop count on RXQ2

  // Snapshot registers
  uint64_t frames_txd_unicast;   // 52,53 - Cumulative unicast TX Packets Transmitted OK count
  uint64_t frames_txd_multicast; // 54,55 - Cumulative multicast TX Packets Transmitted OK count
  uint64_t frames_txd_broadcast; // 56,57 - Cumulative broadcast TX Packets Transmitted OK count
  uint64_t frames_rxd_unicast;   // 58,59 - Cumulative unicast Packets Received OK count
  uint64_t frames_rxd_multicast; // 60,61 - Cumulative multicast Packets Received OK count
  uint64_t frames_rxd_broadcast; // 62,63 - Cumulative broadcast Packets Received OK count
} eth_live_status_t;

static_assert(sizeof(eth_live_status_t) == 256, "eth_live_status_t size is not 256 bytes");
static_assert(offsetof(eth_live_status_t, link_health) == 2 * 4, "eth_live_status_t.link_health must be at dw 2");
static_assert(offsetof(eth_live_status_t, rs_local_fault_cnt) == 3 * 4,
              "eth_live_status_t.rs_local_fault_cnt must be at dw 3");
static_assert(offsetof(eth_live_status_t, link_state_ts) == 4 * 4, "eth_live_status_t.link_state_ts must be at dw 4");

// FW builds are 32-bit (uint32_t*). 64-bit hosts (e.g. UMD) get uint32_t FW addresses.
#if UINTPTR_MAX == 0xFFFFFFFFu
typedef struct {
  uint32_t* send_eth_msg_ptr;          // 0 - Pointer to the send eth msg function
  uint32_t* service_eth_msg_ptr;       // 1 - Pointer to the service eth msg function
  uint32_t* eth_link_status_check_ptr; // 2 - Pointer to the eth link status check function
  uint32_t* eth_dynamic_noc_init_ptr;  // 3 - Pointer to the eth dynamic noc init function
  uint32_t* eth_service_loop_ptr;      // 4 - Pointer to the service loop function

  uint32_t spare[16 - 5]; // 5-15
} eth_api_table_t;
#else
typedef struct {
  uint32_t send_eth_msg_ptr;          // 0 - Pointer to the send eth msg function
  uint32_t service_eth_msg_ptr;       // 1 - Pointer to the service eth msg function
  uint32_t eth_link_status_check_ptr; // 2 - Pointer to the eth link status check function
  uint32_t eth_dynamic_noc_init_ptr;  // 3 - Pointer to the eth dynamic noc init function
  uint32_t eth_service_loop_ptr;      // 4 - Pointer to the service loop function

  uint32_t spare[16 - 5]; // 5-15
} eth_api_table_t;
#endif

static_assert(sizeof(eth_api_table_t) == 64, "eth_api_table_t size is not 64 bytes");

typedef struct {
  eth_status_t eth_status;         // 0 - 31
  serdes_results_t serdes_results; // 32 - 95
  macpcs_results_t macpcs_results; // 96 - 127

  eth_live_status_t eth_live_status; // 128 - 191
  eth_api_table_t eth_api_table;     // 192 - 207

  uint32_t spare[238 - 208]; // 208 - 237

  fw_version_t serdes_fw_ver; // 238
  fw_version_t eth_fw_ver;    // 239
  chip_info_t local_info;     // 240 - 247
  chip_info_t remote_info;    // 248 - 255
} boot_results_t;

static_assert(sizeof(boot_results_t) == 1024, "boot_results_t size is not 1024 bytes");
static_assert(offsetof(boot_results_t, serdes_results) == 32 * 4, "boot_results_t.serdes_results must be at dw 32");
static_assert(offsetof(boot_results_t, macpcs_results) == 96 * 4, "boot_results_t.macpcs_results must be at dw 96");
static_assert(offsetof(boot_results_t, eth_live_status) == 128 * 4, "boot_results_t.eth_live_status must be at dw 128");
static_assert(offsetof(boot_results_t, eth_api_table) == 192 * 4, "boot_results_t.eth_api_table must be at dw 192");
static_assert(offsetof(boot_results_t, serdes_fw_ver) == 238 * 4, "boot_results_t.serdes_fw_ver must be at dw 238");
static_assert(offsetof(boot_results_t, eth_fw_ver) == 239 * 4, "boot_results_t.eth_fw_ver must be at dw 239");
static_assert(offsetof(boot_results_t, local_info) == 240 * 4, "boot_results_t.local_info must be at dw 240");
static_assert(offsetof(boot_results_t, remote_info) == 248 * 4, "boot_results_t.remote_info must be at dw 248");

} // namespace bh_eth

#endif
