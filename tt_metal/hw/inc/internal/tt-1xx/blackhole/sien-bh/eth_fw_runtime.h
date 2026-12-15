// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

#ifndef ETH_FW_RUNTIME_H
#define ETH_FW_RUNTIME_H

// The runtime interface of the ETH FW: the mailboxes, the scheduler block, and the port-info frame.

#include <stdint.h>
#include <stddef.h>

#include "eth_fw_defs.h"
#include "eth_fw_l1_map.h"
#include "eth_fw_sm.h"
#include "eth_fw_boot_results.h"

namespace bh_eth {

// ---- Mailboxes ----
// The message slots at ETH_MAILBOX_ADDR that host SW, RISC1, and CMFW
// use to send messages to the ETH FW.

typedef struct {
  uint32_t msg;    // 0 - Message type
  uint32_t arg[3]; // 1-3 - Arguments to the message (not all need to be used)
} eth_mailbox_t;

typedef struct {
  eth_mailbox_t mailbox[4]; // 0-15 - 4 mailbox entries, 0 - Host, 1 - RSIC1, 2 - CMFW, 3 - Other
} all_eth_mailbox_t;

static_assert(sizeof(all_eth_mailbox_t) == 64, "all_eth_mailbox_t size is not 64 bytes");

// ---- Scheduler block ----
// The state and the result of the service loop, which the ETH FW
// writes to L1 at ETH_SCHED_ADDR.

// OP_MAX, as a literal so that generate_struct_csv.py can size the per-op arrays
constexpr uint32_t NUM_ETH_ASYNC_OPS = 8;

// The service-loop contract: the timing of a call, in ms, and its stack bound
// Design target: a full call finishes within 1 ms
constexpr uint32_t ETH_SERVICE_CALL_TARGET_MS = 1;
// Limit: a longer call counts in call_over_bound_cnt and sets EVT_OVER_BOUND
constexpr uint32_t ETH_SERVICE_CALL_MAX_MS = 5;
// A service call less than 1 ms after the last full call only scans the mailbox
constexpr uint32_t ETH_SERVICE_MIN_INTERVAL_MS = 1;
// Stack that a service call can use below its entry, in bytes
constexpr uint32_t ETH_SERVICE_STACK_BOUND = 512;
// How long a ready hand-over waits for RELEASE_CORE before it is cancelled
constexpr uint32_t ETH_HANDOFF_READY_TIMEOUT_MS = 10000;

typedef struct {
  eth_handoff_state_e state; // 0
  uint32_t elapsed_ms;       // 1 - Time since TAKEOVER was accepted
  uint32_t ready_ts_ms;      // 2 - Time when state became HANDOFF_READY, valid only in HANDOFF_READY
  uint32_t release_entry;    // 3 - RELEASE_CORE entry address, 0 = none
} eth_handoff_t;

static_assert(sizeof(eth_handoff_t) == 16, "eth_handoff_t size is not 16 bytes");

typedef struct {
  uint32_t seq;                     // 0 - +1 per full call, written last. 0 = no full call yet
  eth_port_state_e port_state;      // 1
  eth_next_action_e next_action;    // 2
  uint16_t next_call_hint_ms;       // 3 lo - 0 = no preference
  uint16_t spare0;                  // 3 hi
  uint32_t flags;                   // 4 - eth_service_flag_bits_e levels
  uint32_t events;                  // 5 - eth_service_event_bits_e of this full call only
  link_train_status_e train_status; // 6 - Copy of eth_status.train_status
  uint32_t mailbox_rc;             // 7 - One eth_service_rc_e byte per slot in eth_mailbox_e order, 0xFF = not serviced
  eth_async_op_e op;               // 8 - The op that runs, OP_NONE = none
  eth_sm_state_e op_postcode;      // 9 - Its current state, SM_NONE when op is OP_NONE
  uint32_t op_elapsed_ms;          // 10 - Time since the op began
  eth_async_op_e last_op;          // 11 - The last op that ended, OP_NONE = none yet
  eth_op_status_e last_op_status;  // 12 - Status of that op
  eth_sm_state_e last_op_postcode; // 13 - SM_DONE if it passed, else the state that failed or ran at the abort
  uint32_t setup_cnt;              // 14 - +1 at the end of each Ethernet controller and MAC/PCS set-up, never cleared
  uint32_t spare;                  // 15
} eth_service_result_t;

static_assert(sizeof(eth_service_result_t) == 64, "eth_service_result_t size is not 64 bytes");
static_assert(offsetof(eth_service_result_t, next_call_hint_ms) == 3 * 4,
              "eth_service_result_t.next_call_hint_ms must be at dw 3");
static_assert(offsetof(eth_service_result_t, flags) == 4 * 4, "eth_service_result_t.flags must be at dw 4");
static_assert(offsetof(eth_service_result_t, setup_cnt) == 14 * 4, "eth_service_result_t.setup_cnt must be at dw 14");

typedef struct {
  int32_t cnt;           // 0 - Over 0 = consecutive good full calls, under 0 = consecutive bad, up to LINK_CNT_MAX
  uint32_t change_ts_ms; // 1 - Time of the last sign change
} eth_link_cnt_t;

static_assert(sizeof(eth_link_cnt_t) == 8, "eth_link_cnt_t size is not 8 bytes");

typedef struct {
  // Which op
  eth_async_op_e op;            // 0
  eth_op_requester_e requester; // 1
  eth_recovery_part_e part;     // 2 - The part of OP_LINK_RECOVERY that runs
  uint32_t announced;           // 3 - 1 = announced, starts when nothing holds it
  // Time, on the PTP clock (8-byte aligned)
  uint64_t op_start_ts;   // 4-5 - When the op started, or began after an announcement
  uint64_t deadline_ts;   // 6-7 - 0 = none
  uint64_t not_before_ts; // 8-9 - Fixed delays and the backoff
  // Position in the FSM
  eth_sm_state_e postcode; // 10 - Current state
  uint32_t step;           // 11 - Sub-step inside the current state, 0 on state entry
  uint32_t entry_step;     // 12 - Sub-step at which the next state starts
  // Attempts and failure
  uint32_t attempt;                // 13 - Current attempt, from 1
  uint32_t max_attempts;           // 14 - Set when the op starts
  eth_sm_state_e fail_postcode;    // 15 - The state whose deadline expired or that failed
  eth_sm_state_e reentry_postcode; // 16 - The state that SM_RETRAIN enters
  uint32_t failed;                 // 17 - 1 = SM_FAIL ended the op
  // State scratch
  uint32_t lane_ack_mask;                // 18 - Lanes already acknowledged in this sub-step
  uint32_t sigdet_seen;                  // 19 - 1 = a lane saw signal during the current SM_SIGDET_WAIT
  uint32_t cmn_claim_held;               // 20 - 1 = this op held the CMN-init claim
  uint32_t peer_hb_entry;                // 21 - Partner heartbeat at the first ctrl-lock contention of the sub-step
  uint32_t bkg_eq_on;                    // 22 - SM_BKG_EQ target, 1 = on, 0 = off
  eth_sm_state_e bkg_eq_return_postcode; // 23 - The state after SM_BKG_EQ, SM_NONE = the op ends
  uint32_t spare0;                       // 24
  uint32_t fail_on_deadline;             // 25 - 1 = the op runner entered SM_FAIL because a deadline expired
  eth_link_cnt_t mac_ok;                 // 26-27 - Loopback link wait: calls with no MAC fault, cleared per sub-step
  uint64_t step_start_ts;                // 28-29 - When the current sub-step started, on the PTP clock
  uint32_t ctrl_lock_wait_ts_ms;         // 30 - When the sub-step first found the SerDes ctrl lock taken, 0 = no wait
  uint32_t ctrl_lock_timeout;            // 31 - 1 = the op waited for the ctrl lock for ETH_PARTNER_SYNC_TIMEOUT_S
} eth_async_op_t;

static_assert(sizeof(eth_async_op_t) == 128, "eth_async_op_t size is not 128 bytes");
static_assert(offsetof(eth_async_op_t, op_start_ts) == 4 * 4, "eth_async_op_t.op_start_ts must be at dw 4");
static_assert(offsetof(eth_async_op_t, postcode) == 10 * 4, "eth_async_op_t.postcode must be at dw 10");
static_assert(offsetof(eth_async_op_t, mac_ok) == 26 * 4, "eth_async_op_t.mac_ok must be at dw 26");
static_assert(offsetof(eth_async_op_t, step_start_ts) == 28 * 4, "eth_async_op_t.step_start_ts must be at dw 28");
static_assert(offsetof(eth_async_op_t, ctrl_lock_wait_ts_ms) == 30 * 4,
              "eth_async_op_t.ctrl_lock_wait_ts_ms must be at dw 30");

typedef struct {
  // Full-call cost
  uint32_t call_last_us;        // 0 - The last full call
  uint32_t call_max_us;         // 1 - Longest full call
  uint64_t call_sum_us;         // 2-3
  uint32_t call_over_bound_cnt; // 4 - Full calls over ETH_SERVICE_CALL_MAX_MS
  uint32_t call_fast_path_cnt;  // 5 - Fast-path calls
  uint32_t hist_call_us[8];     // 6-13 - Full calls under 10us, 100us, 1ms, 5ms, 10ms, 100ms, 1s, and the rest
  uint32_t sm_step_max_us;      // 14 - Slowest single step
  uint32_t stack_hwm_bytes;     // 15 - Stack high-water mark below the service loop entry
  // NOC
  uint32_t noc_round_trip_max_us; // 16 - Slowest single round trip
  // Ops, one entry per eth_async_op_e
  uint32_t op_cnt[NUM_ETH_ASYNC_OPS];     // 17-24 - Outer ops started
  uint32_t last_op_ms[NUM_ETH_ASYNC_OPS]; // 25-32 - Duration of the last op that ended
  uint32_t op_max_ms[NUM_ETH_ASYNC_OPS];  // 33-40 - Longest op since boot
  // Hand-over, counted on every call
  uint32_t handoff_req_to_ready_ms_max; // 41 - Longest time from TAKEOVER to HANDOFF_READY since boot
  uint32_t release_cnt;                 // 42 - RELEASE_CORE accepted since boot
  uint32_t handback_cnt;                // 43 - Hand-backs since boot
  uint32_t last_release_ts_ms;          // 44 - Time of the last RELEASE_CORE, 0 = none
  uint32_t last_handback_ts_ms;         // 45 - Time of the last hand-back, 0 = none
  uint32_t noc_outstanding_cnt;         // 46 - Full calls that ended with a NOC read or non-posted write outstanding
  uint32_t noc_timeout_cnt; // 47 - 1 after a NOC read or non-posted write had no response in time (a NOC fault)
} eth_service_metrics_t;

static_assert(sizeof(eth_service_metrics_t) == 192, "eth_service_metrics_t size is not 192 bytes");
static_assert(offsetof(eth_service_metrics_t, call_sum_us) == 2 * 4,
              "eth_service_metrics_t.call_sum_us must be at dw 2");
static_assert(offsetof(eth_service_metrics_t, call_over_bound_cnt) == 4 * 4,
              "eth_service_metrics_t.call_over_bound_cnt must be at dw 4");
static_assert(NUM_ETH_ASYNC_OPS == OP_MAX, "NUM_ETH_ASYNC_OPS must match OP_MAX");

typedef struct {
  eth_admin_state_e admin_state; // 0
  uint32_t configured_speed;     // 1 - Speed of the last completed SM_MACPCS_CFG, 0 = not configured
  uint32_t prbs_state;           // 2 - Bits 0-7 TX pattern, 8-15 RX pattern, 16 TX on, 17 RX on. 0 = off
} eth_port_cfg_t;

static_assert(sizeof(eth_port_cfg_t) == 12, "eth_port_cfg_t size is not 12 bytes");

typedef struct {
  uint32_t received; // 0 - Last partner sequence consumed
  uint32_t tx_seq;   // 1 - Sequence that this tile sends
} eth_peer_seq_t;

static_assert(sizeof(eth_peer_seq_t) == 8, "eth_peer_seq_t size is not 8 bytes");

typedef struct {
  eth_link_cnt_t sigdet;  // 0-1 - Signal detect on every active lane
  eth_link_cnt_t cdr;     // 2-3 - CDR lock on every active lane
  eth_link_cnt_t link_up; // 4-5 - CDR lock and PCS link up
  uint32_t link_poll_cnt; // 6 - Link-state polls
} eth_link_monitor_t;

static_assert(sizeof(eth_link_monitor_t) == 28, "eth_link_monitor_t size is not 28 bytes");
static_assert(offsetof(eth_link_monitor_t, cdr) == 2 * 4, "eth_link_monitor_t.cdr must be at dw 2");
static_assert(offsetof(eth_link_monitor_t, link_up) == 4 * 4, "eth_link_monitor_t.link_up must be at dw 4");

typedef struct {
  eth_port_info_state_e state; // 0
  uint32_t pending_ack;        // 1 - An accepted REQ waits for its ACK
  uint32_t req_tx_cnt;         // 2 - REQs sent
  uint32_t ack_tx_cnt;         // 3 - ACKs sent
  uint32_t rx_cnt;             // 4 - Frames accepted
  uint32_t last_tx_ts_ms;      // 5 - Time of the last REQ
  uint32_t last_rx_ts_ms;      // 6 - Time of the last accepted frame
  uint32_t bad_read;           // 7 - eth_port_info_bad_read_bits_e bits of the last call
  uint32_t realign_cnt;        // 8 - Slot re-alignments
} eth_port_info_service_t;

static_assert(sizeof(eth_port_info_service_t) == 36, "eth_port_info_service_t size is not 36 bytes");

typedef struct {
  uint32_t magic;                    // 0 - ETH_SCHED_MAGIC, written at boot
  eth_core_owner_e owner;            // 1 - Read by the partner over the NOC
  eth_handoff_t handoff;             // 2-5 - handoff.state is at 0x7C208
  uint64_t last_call_ts;             // 6-7 - Time of the last full call
  eth_service_result_t last_result;  // 8-23 - The result at 0x7C220, rewritten on every full call
  eth_async_op_t async_op;           // 24-55
  eth_service_metrics_t metrics;     // 56-103
  uint32_t mbox_scan_start;          // 104 - Round-robin start slot, in eth_mailbox_e order
  eth_port_cfg_t port;               // 105-107
  uint32_t peer_event;               // 108 - Written whole and non-posted by the partner over the NOC
  eth_peer_seq_t peer_seq;           // 109-110
  eth_link_monitor_t link;           // 111-117
  eth_port_info_service_t port_info; // 118-126
  uint32_t abi_version;              // 127 - ETH_INIT_VERSION_SEMANTIC, checked with magic
} eth_sched_t;

static_assert(sizeof(eth_sched_t) == ETH_SCHED_SIZE, "eth_sched_t size is not 512 bytes");
static_assert(offsetof(eth_sched_t, handoff) == 2 * 4, "eth_sched_t.handoff must be at dw 2");
static_assert(offsetof(eth_sched_t, last_call_ts) == 6 * 4, "eth_sched_t.last_call_ts must be at dw 6");
static_assert(offsetof(eth_sched_t, last_result) == 8 * 4, "eth_sched_t.last_result must be at dw 8");
static_assert(offsetof(eth_sched_t, async_op) == 24 * 4, "eth_sched_t.async_op must be at dw 24");
static_assert(offsetof(eth_sched_t, metrics) == 56 * 4, "eth_sched_t.metrics must be at dw 56");
static_assert(offsetof(eth_sched_t, mbox_scan_start) == 104 * 4, "eth_sched_t.mbox_scan_start must be at dw 104");
static_assert(offsetof(eth_sched_t, port) == 105 * 4, "eth_sched_t.port must be at dw 105");
static_assert(offsetof(eth_sched_t, peer_seq) == 109 * 4, "eth_sched_t.peer_seq must be at dw 109");
static_assert(offsetof(eth_sched_t, link) == 111 * 4, "eth_sched_t.link must be at dw 111");
static_assert(offsetof(eth_sched_t, port_info) == 118 * 4, "eth_sched_t.port_info must be at dw 118");

// ---- Port-info frame ----
// The raw frame that the port-info service of each end of a link sends to the other end, in
// queue ETH_PORT_INFO_QUEUE. The base FW receives it at ETH_PORT_INFO_RX_ADDR and builds it at ETH_PORT_INFO_TX_ADDR.

// The frame that the port-info service exchanges with the far end. Little-endian.
typedef struct {
  uint32_t magic;       // 0 - ETH_PORT_INFO_MAGIC
  uint32_t cmd;         // 1 - ETH_TELEMETRY_CHIP_INFO_EXCHANGE_REQ or _ACK
  chip_info_t info;     // 2-9 - The local_info of the sender, with req_ack = 0
  uint32_t reserved[4]; // 10-13 - 0
  uint16_t req_seq;     // 14 lo - Requests that the sender sent, this frame included
  uint16_t ack_seq;     // 14 hi - Answers that the sender sent, this frame included
  uint32_t crc;         // 15 - CRC-32 (ISO-HDLC) of bytes 0-59
} eth_port_info_frame_t;

static_assert(sizeof(eth_port_info_frame_t) == 64, "eth_port_info_frame_t size is not 64 bytes");
static_assert(ETH_PORT_INFO_TX_ADDR == ETH_PORT_INFO_RX_ADDR + sizeof(eth_port_info_frame_t),
              "ETH_PORT_INFO_TX_ADDR must follow one eth_port_info_frame_t");

} // namespace bh_eth

#endif
