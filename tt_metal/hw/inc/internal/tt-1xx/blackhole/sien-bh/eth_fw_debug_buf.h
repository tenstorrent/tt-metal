// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

#ifndef ETH_FW_DEBUG_BUF_H
#define ETH_FW_DEBUG_BUF_H

// Debug buffer: the FW debug and visibility state at DEBUG_BUF_ADDR in L1.

#include <stdint.h>
#include <stddef.h>

#include "eth_fw_boot_results.h"

namespace bh_eth {

typedef struct {
  // Counters and timestamps for each eth_api, these can be used to monitor
  // how often each API is being called, when they are called, and how long they take

  // Call counters
  uint32_t send_eth_msg_api_call_cnt;
  uint32_t service_eth_msg_api_call_cnt;
  uint32_t eth_link_status_check_api_call_cnt;
  uint32_t eth_dynamic_noc_init_api_call_cnt;
  uint32_t eth_service_loop_api_call_cnt;
  uint32_t api_call_cnt_spare[16 - 5]; // 5-15

  // Entry timestamps (in PTP cycles)
  uint64_t send_eth_msg_api_entry_timestamp;
  uint64_t service_eth_msg_api_entry_timestamp;
  uint64_t eth_link_status_check_api_entry_timestamp;
  uint64_t eth_dynamic_noc_init_api_entry_timestamp;
  uint64_t eth_service_loop_api_entry_timestamp;
  uint64_t api_entry_timestamp_spare[16 - 5]; // 5-15

  // Function time deltas in ms (calculated as exit timestamp - entry timestamp, converted from PTP cycles to ms)
  uint32_t send_eth_msg_api_delta_ms;
  uint32_t service_eth_msg_api_delta_ms;
  uint32_t eth_link_status_check_api_delta_ms;
  uint32_t eth_dynamic_noc_init_api_delta_ms;
  uint32_t eth_service_loop_api_delta_ms;
  uint32_t api_delta_ms_spare[16 - 5]; // 5-15
} eth_api_metrics_t;

static_assert(sizeof(eth_api_metrics_t) == 256, "eth_api_metrics_t size is not 256 bytes");
static_assert(offsetof(eth_api_metrics_t, send_eth_msg_api_entry_timestamp) == 16 * 4,
              "eth_api_metrics_t.send_eth_msg_api_entry_timestamp must be at dw 16");
static_assert(offsetof(eth_api_metrics_t, send_eth_msg_api_delta_ms) == 48 * 4,
              "eth_api_metrics_t.send_eth_msg_api_delta_ms must be at dw 48");

// ---------------------------------------------------------------------------------------------
// debug_buf visibility instrumentation (dw 100-399 of debug_buf_t)
// This block is never cleared at runtime; only eth_l1_init
// clears it at boot. Rings are stored as parallel u32 arrays (not arrays of structs) so the
// generated eth_l1.json exposes them as indexable fields for host tooling.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t DEBUG_EVENT_LOG_SIZE = (40);
constexpr uint32_t DEBUG_API_CALL_LOG_SIZE = (20);
constexpr uint32_t DEBUG_INSTR_START_DW = (100);      // first dword of the never-cleared-at-runtime block
constexpr uint32_t DEBUG_INSTR_END_DW = (400);        // one past the last dword of the block
constexpr uint32_t DEBUG_SCRATCHPAD_START_DW = (496); // scratchpad[16]: owned by runtime FW, never cleared by base FW

typedef struct {
  uint64_t wait_start_timestamp; // 0-1 - PTP cycles before the non-posted write ack spin, 0 = none in flight
  uint32_t target_xy;            // 2 - (x << 8) | y of the non-posted write target
  uint32_t target_addr_lo;       // 3 - Low 32 bits of the non-posted write target address
} noc_ack_watchdog_t;

static_assert(sizeof(noc_ack_watchdog_t) == 16, "noc_ack_watchdog_t size is not 16 bytes");
static_assert(offsetof(noc_ack_watchdog_t, target_xy) == 2 * 4, "noc_ack_watchdog_t.target_xy must be at dw 2");

// SerDes sync word of one role. Each ETH writes its own role's word for itself and its partner.
typedef struct {
  uint8_t state;  // 0 - serdes_sync_state_e
  uint8_t cmn_up; // 1 - 1 = the CMN is out of reset and its init is done
  uint16_t spare; // 2-3
} serdes_sync_t;

static_assert(sizeof(serdes_sync_t) == 4, "serdes_sync_t size is not 4 bytes");
static_assert(offsetof(serdes_sync_t, spare) == 2, "serdes_sync_t.spare must be at byte 2");

// The frame counts of the MAC for each frame size, added up by the firmware. The bins are 64, 65-127, 128-254,
// 255-511, 512-1023, 1024-2047, 2048-4095, and 4096 bytes or more.
typedef struct {
  uint64_t tx_frames_size_bin[8]; // 0-15
  uint64_t rx_frames_size_bin[8]; // 16-31
} eth_frame_size_bins_t;

static_assert(sizeof(eth_frame_size_bins_t) == 128, "eth_frame_size_bins_t size is not 128 bytes");

// What the automatic recovery remembers between two OP_LINK_RECOVERY ops
typedef struct {
  uint16_t esc_reinit_next;     // 0 lo - 1 = the last recovery passed, and the link is not held up yet
  uint16_t esc_exhausted;       // 0 hi - 1 = the last recovery failed, and the port is in PORT_STATE_RX_DOWN
  uint32_t esc_recovery_cnt;    // 1 - Recoveries started since the link was last held up
  uint64_t esc_gap_start_ts_ms; // 2-3 - When the last recovery ended, in ms. Used only while esc_recovery_cnt != 0
} eth_escalator_state_t;

static_assert(sizeof(eth_escalator_state_t) == 16, "eth_escalator_state_t size is not 16 bytes");
static_assert(offsetof(eth_escalator_state_t, esc_recovery_cnt) == 1 * 4,
              "eth_escalator_state_t.esc_recovery_cnt must be at dw 1");
static_assert(offsetof(eth_escalator_state_t, esc_gap_start_ts_ms) == 2 * 4,
              "eth_escalator_state_t.esc_gap_start_ts_ms must be at dw 2");

typedef struct {
  uint32_t seq;                                      // 0 - Monotonically increasing, slot = seq % DEBUG_EVENT_LOG_SIZE
  uint32_t event_id[DEBUG_EVENT_LOG_SIZE];           // 1-40 - debug_event_id_e
  uint32_t event_arg[DEBUG_EVENT_LOG_SIZE];          // 41-80 - Event specific payload
  uint32_t event_timestamp_lo[DEBUG_EVENT_LOG_SIZE]; // 81-120 - PTP cycles, low 32 bits
  uint32_t event_timestamp_hi[DEBUG_EVENT_LOG_SIZE]; // 121-160 - PTP cycles, high 32 bits
} debug_event_log_t;

static_assert(sizeof(debug_event_log_t) == (1 + 4 * DEBUG_EVENT_LOG_SIZE) * 4, "debug_event_log_t size mismatch");

typedef struct {
  uint32_t seq;                             // 0 - Monotonically increasing, slot = seq % DEBUG_API_CALL_LOG_SIZE
  uint32_t api_id[DEBUG_API_CALL_LOG_SIZE]; // 1-20 - debug_api_id_e
  uint32_t caller_context[DEBUG_API_CALL_LOG_SIZE];    // 21-40 - Reserved, 0 today
  uint32_t call_timestamp_lo[DEBUG_API_CALL_LOG_SIZE]; // 41-60 - PTP cycles at call entry, low 32 bits
  uint32_t call_timestamp_hi[DEBUG_API_CALL_LOG_SIZE]; // 61-80 - PTP cycles at call entry, high 32 bits
} debug_api_call_log_t;

static_assert(sizeof(debug_api_call_log_t) == (1 + 4 * DEBUG_API_CALL_LOG_SIZE) * 4,
              "debug_api_call_log_t size mismatch");

typedef struct {
  uint32_t port_info_arm_ts_ms; // 0 - Time when the port-info service last started to ask
  uint32_t link_thresh_flags;   // 1 - The threshold levels of the last evaluation, as eth_service_flag_bits_e bits

  // Recording last read values of the TXQ and RXQ counters
  uint32_t txq0_resend_cnt_last; // 2
  uint32_t txq1_resend_cnt_last; // 3
  uint32_t txq2_resend_cnt_last; // 4
  uint32_t rxq0_pkt_drop_last;   // 5
  uint32_t rxq1_pkt_drop_last;   // 6
  uint32_t rxq2_pkt_drop_last;   // 7

  // Recording last read values of the live status counters being used for link stability checks
  eth_live_status_t link_stability_last_live_status; // 8-71

  // Store the TX FIR values for each lane
  uint32_t serdes_tx_eq_afe_val[NUM_SERDES_LANES]; // 72-79

  // Ctrl lock request for the shared SERDES_CTRL registers, written by the partner: 1 = it requests or holds the lock
  uint32_t serdes_ctrl_lock_req; // 80

  serdes_sync_t lead_eth_serdes_sync;   // 81
  serdes_sync_t follow_eth_serdes_sync; // 82

  uint8_t serdes_partner_eth_id; // 83 - eth_id of the SerDes partner ETH, for training and debug
  uint8_t serdes_partner_eth_x;  // 83
  uint8_t serdes_partner_eth_y;  // 83
  uint8_t serdes_partner_gone;   // 83 - 1 = the three-way rule found the partner core gone

  // Shared SerDes state of this tile
  serdes_sync_t serdes_partner_sync_seen; // 84 - The partner sync word that the last full call read
  uint32_t serdes_peer_wait_hb;           // 85 - Partner heartbeat at the first wait for the partner in this op
  uint32_t serdes_peer_wait_ts_ms;        // 86 - Time of the first wait for the partner in this op, 0 = no wait
  uint8_t serdes_peer_event_pending;      // 87 - eth_peer_event_bits_e bits to send to the partner after this call
  uint8_t serdes_clock_claim_pending;     // 87 - 1 = the partner went down, and the lane clock check is still due
  uint8_t serdes_runs_an;                 // 87 - 1 = this tile runs auto-negotiation in this op
  uint8_t spare_serdes;                   // 87

  // Interrupt status snapshots, polled by the link monitor
  uint32_t eth_ctrl_intp_stat_raw; // 88
  uint32_t eth_ctrl_intp_stat;     // 89
  uint32_t mac_rx_int;             // 90
  uint32_t mac_tx_int;             // 91
  uint32_t pcs_tx_int;             // 92
  uint32_t pcs_rx_int;             // 93
  uint32_t pma_int;                // 94

  uint32_t spare_dw95; // 95 - Keeps escalator_state 8-byte aligned

  eth_escalator_state_t escalator_state; // 96-99

  // Visibility instrumentation block - never cleared at runtime (see DEBUG_INSTR_START_DW/END_DW)
  noc_ack_watchdog_t noc_ack_watchdog; // 100-103
  debug_event_log_t event_log;         // 104-264
  debug_api_call_log_t api_call_log;   // 265-345
  uint32_t instr_spare[400 - 346];     // 346-399

  // API call and timing metrics
  eth_api_metrics_t eth_api_metrics; // 400-463

  eth_frame_size_bins_t frame_size_bins; // 464-495

  // Scratchpad area for persistent debug info
  uint32_t scratchpad[16]; // 496-511
} debug_buf_t;

static_assert(sizeof(debug_buf_t) == 2048, "debug_buf_t size is not 2048 bytes");
static_assert(offsetof(debug_buf_t, link_stability_last_live_status) == 8 * 4,
              "debug_buf_t.link_stability_last_live_status must be at dw 8");
static_assert(offsetof(debug_buf_t, serdes_tx_eq_afe_val) == 72 * 4,
              "debug_buf_t.serdes_tx_eq_afe_val must be at dw 72");
static_assert(offsetof(debug_buf_t, lead_eth_serdes_sync) == 81 * 4,
              "debug_buf_t.lead_eth_serdes_sync must be at dw 81");
static_assert(offsetof(debug_buf_t, follow_eth_serdes_sync) == 82 * 4,
              "debug_buf_t.follow_eth_serdes_sync must be at dw 82");
static_assert(offsetof(debug_buf_t, serdes_partner_eth_id) == 83 * 4,
              "debug_buf_t.serdes_partner_eth_id must be at dw 83");
static_assert(offsetof(debug_buf_t, serdes_partner_gone) == 83 * 4 + 3,
              "debug_buf_t.serdes_partner_gone must be at dw 83, byte 3");
static_assert(offsetof(debug_buf_t, serdes_partner_sync_seen) == 84 * 4,
              "debug_buf_t.serdes_partner_sync_seen must be at dw 84");
static_assert(offsetof(debug_buf_t, serdes_peer_wait_hb) == 85 * 4, "debug_buf_t.serdes_peer_wait_hb must be at dw 85");
static_assert(offsetof(debug_buf_t, serdes_peer_event_pending) == 87 * 4,
              "debug_buf_t.serdes_peer_event_pending must be at dw 87");
static_assert(offsetof(debug_buf_t, eth_ctrl_intp_stat_raw) == 88 * 4,
              "debug_buf_t.eth_ctrl_intp_stat_raw must be at dw 88");
static_assert(offsetof(debug_buf_t, escalator_state) == 96 * 4, "debug_buf_t.escalator_state must be at dw 96");
static_assert(offsetof(debug_buf_t, noc_ack_watchdog) == DEBUG_INSTR_START_DW * 4,
              "debug_buf_t instrumentation block must start at DEBUG_INSTR_START_DW");
static_assert(offsetof(debug_buf_t, event_log) == 104 * 4, "debug_buf_t.event_log must be at dw 104");
static_assert(offsetof(debug_buf_t, api_call_log) == 265 * 4, "debug_buf_t.api_call_log must be at dw 265");
static_assert(offsetof(debug_buf_t, eth_api_metrics) == DEBUG_INSTR_END_DW * 4,
              "debug_buf_t instrumentation block must end at DEBUG_INSTR_END_DW");
static_assert(offsetof(debug_buf_t, frame_size_bins) == 464 * 4, "debug_buf_t.frame_size_bins must be at dw 464");
static_assert(offsetof(debug_buf_t, scratchpad) == DEBUG_SCRATCHPAD_START_DW * 4,
              "debug_buf_t.scratchpad must start at DEBUG_SCRATCHPAD_START_DW");

} // namespace bh_eth

#endif
