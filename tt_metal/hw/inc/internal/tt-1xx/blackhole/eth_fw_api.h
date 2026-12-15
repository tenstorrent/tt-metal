// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

// All the ERISC FW interface headers, in namespace bh_eth, so that other files include only this file. The files in
// sien-bh/ are copies of the bh_eth/ headers of sien-bh, which bh-erisc generates. Do not edit them here: copy them
// again from sien-bh.
// The definitions in this file are for ERISC FW 1.x. Code for ERISC FW 2.0 uses the bh_eth names.
#include "sien-bh/eth_fw_boot_results.h"
#include "sien-bh/eth_fw_debug_buf.h"
#include "sien-bh/eth_fw_defs.h"
#include "sien-bh/eth_fw_l1_map.h"
#include "sien-bh/eth_fw_runtime.h"
#include "sien-bh/eth_fw_sm.h"

#define MEM_SYSENG_ETH_MSG_STATUS_MASK 0xFFFF0000
#define MEM_SYSENG_ETH_MSG_CALL 0xCA110000
#define MEM_SYSENG_ETH_MSG_DONE 0xD0E50000
#define MEM_SYSENG_ETH_MSG_TYPE_MASK 0x0000FFFF
#define MEM_SYSENG_ETH_MSG_LINK_STATUS_CHECK 0x0001
#define MEM_SYSENG_ETH_MSG_RELEASE_CORE 0x0002
#define MEM_SYSENG_ETH_MSG_PORT_REINIT_MACPCS 0x0006
#define MEM_SYSENG_ETH_MSG_PORT_ACTION 0x0009
#define MEM_SYSENG_ETH_MSG_DYNAMIC_NOC_INIT 0x000F
#define MEM_SYSENG_ETH_MAILBOX_ADDR 0x7D000
#define MEM_SYSENG_ETH_MAILBOX_NUM_ARGS 3
#define MEM_SYSENG_ETH_HEARTBEAT 0x7CC70
#define MEM_SYSENG_ETH_API_TABLE 0x7CF00
#define MEM_SYSENG_BOOT_RESULTS_BASE 0x7CC00
#define MEM_SYSENG_ETH_DEBUG_BUF_ADDR 0x7C400
#define MEM_SYSENG_ETH_DEBUG_BUF_SIZE 2048
// A constexpr in eth_fw_l1_map.h. A macro with this name would break that header.
using bh_eth::NUM_SERDES_LANES;

#define ETH_RISC_CTRL_A_INTERRUPT_MODE_0__REG_ADDR 0xFFB14020  // NOLINT(bugprone-reserved-identifier)
#define ETH_RISC_NUM_INTERRUPT_VECS 5
#define ETH_CORE_A_ETH_CTRL_A_PTP_TIMER_A_CFR_TIMER_LO_REG_ADDR 0xFFB98850
#define ETH_CORE_A_ETH_CTRL_A_PTP_TIMER_A_CFR_TIMER_HI_REG_ADDR 0xFFB98854
#define ETH_CORE_A_ETH_CTRL_A_PCS_STATUS_REG_ADDR 0xFFB9800C
#define ETH_CORE_A_ETH_CTRL_A_ERR_STAT_REG_ADDR 0xFFB980D8
#define ETH_CLOCK_CYCLE_1MS 1000000
#define ETH_UPDATE_LINK_STATUS_INTERVAL_MS 1000

enum link_train_status_e : uint32_t {
    LINK_TRAIN_TRAINING,
    LINK_TRAIN_SKIP,
    LINK_TRAIN_PASS,
    LINK_TRAIN_INT_LB,
    LINK_TRAIN_EXT_LB,
    LINK_TRAIN_TIMEOUT_MANUAL_EQ,
    LINK_TRAIN_TIMEOUT_ANLT,
    LINK_TRAIN_TIMEOUT_CDR_LOCK,
    LINK_TRAIN_TIMEOUT_BIST_LOCK,
    LINK_TRAIN_TIMEOUT_LINK_UP,
    LINK_TRAIN_TIMEOUT_CHIP_INFO,
};

enum port_status_e : uint32_t {
    PORT_UNKNOWN,
    PORT_UP,
    PORT_DOWN,
    PORT_UNUSED,
};

enum serdes_sync_status_e : uint32_t {
    SERDES_SYNC_TRAINING,
    SERDES_SYNC_TRAINED,
    SERDES_SYNC_FAILED,
};

struct fw_version_t {
    uint32_t patch : 8;
    uint32_t minor : 8;
    uint32_t major : 8;
    uint32_t unused : 8;
};

struct chip_info_t {
    uint8_t pcb_type;
    uint8_t asic_location;
    uint8_t eth_id;
    uint8_t logical_eth_id;
    uint32_t board_id_hi;
    uint32_t board_id_lo;
    uint32_t mac_addr_org;
    uint32_t mac_addr_id;
    uint32_t asic_id_hi;
    uint32_t asic_id_lo;
    uint32_t req_ack;
};

static_assert(sizeof(chip_info_t) == 32, "chip_info_t size is not 32 bytes");

// Coarse, always-on execution-stage breadcrumb for ethernet cores.
//
// Unlike watcher waypoints (which are compiled out unless -DWATCHER_ENABLED), this breadcrumb is
// written unconditionally by the ethernet application firmware and kernels. That makes it possible
// to recover, offline via a plain UMD L1 read, which layer of the ethernet firmware stack a stalled
// core was executing (base FW vs Metal application FW vs a launched kernel) without a special build
// or a live repro. Values are ASCII-packed (little-endian) so a raw hex dump is human-readable.
//
// It lives in eth_status_t.eth_fw_stage (MEM_SYSENG_ETH_FW_STAGE), so base FW and Metal FW share the
// same words. It is exposed to the host as HalL1MemAddrType::FW_STAGE, which has size 0 on arches that
// don't implement it. One 32-bit slot per physical erisc (0 = erisc0/ierisc, 1 = erisc1/subordinate
// ierisc); in single-erisc mode the Metal processor runs on erisc1 and so writes slot 1.
//
// The host initializes Metal's slots to ETH_FW_STAGE_UNKNOWN before the application FW starts, and the
// application FW stamps ETH_FW_STAGE_BASE_FW right before handing the core back to base FW. Newer base FW
// also stamps its own stages in slot 0 (BASE_INIT, BASE_FW, BASE_MSG, API_REQUEST); older base FW leaves it.
enum eth_fw_stage_e : uint32_t {
    ETH_FW_STAGE_UNKNOWN = 0,               // Nothing recorded since the slot was last cleared
    ETH_FW_STAGE_BASE_FW = 0x45534142,      // "BASE": base FW main loop, or app FW returned control
    ETH_FW_STAGE_FW_INIT = 0x494e4946,      // "FINI": app FW early init, before the mailbox poll loop
    ETH_FW_STAGE_FW_LOOP = 0x50554c46,      // "FLUP": app FW dispatch/poll loop, idle waiting for a go signal
    ETH_FW_STAGE_KERNEL = 0x4c4e524b,       // "KRNL": executing a launched kernel (fabric router adds EDMStatus)
    ETH_FW_STAGE_BASE_INIT = 0x494e4942,    // "BINI": base FW boot-time link training
    ETH_FW_STAGE_BASE_MSG = 0x47534d42,     // "BMSG": base FW servicing a mailbox message
    ETH_FW_STAGE_API_REQUEST = 0x49504142,  // "BAPI": app FW called a base FW API
};

struct eth_fw_stage_t {
    uint32_t stage[2];
};

struct eth_status_t {
    // Basic status
    uint32_t postcode;
    port_status_e port_status;
    link_train_status_e train_status;
    uint32_t train_speed;  // Actual resulting speed from training

    eth_fw_stage_t eth_fw_stage;

    uint32_t spare[28 - 6];

    // Heartbeat
    uint32_t heartbeat[4];
};

static_assert(sizeof(eth_status_t) == 128, "eth_status_t size is not 128 bytes");

struct serdes_results_t {
    uint32_t postcode;
    uint32_t serdes_inst;
    uint32_t serdes_lane_mask;
    uint32_t target_speed;  // Target speed from the boot params
    uint32_t data_rate;
    uint32_t data_width;
    uint32_t spare_main[8 - 6];

    // Training retries
    uint32_t anlt_retry_cnt;
    uint32_t manual_eq_retry_cnt;

    // LCPLL
    uint32_t lcpll_lock_fail_cnt;
    uint32_t spare[16 - 11];

    // BIST
    uint32_t bist_mode;
    uint32_t bist_test_time;  // Test time in cycles for bist mode 0 and ms for bist mode 1
    uint32_t bist_err_cnt_lo[NUM_SERDES_LANES];
    uint32_t bist_err_cnt_hi[NUM_SERDES_LANES];
    uint32_t bist_err_cnt_overflow_nt[NUM_SERDES_LANES];

    uint32_t cdr_unlocked_cnt;
    uint32_t cdr_unlock_transitions;

    uint32_t initial_serdes_init;
    uint32_t serdes_reset_status;
    uint32_t serdes_lane_reset_status;

    uint32_t host_msg;  // Communication field for host/firmware handshake

    // Training times
    uint32_t man_eq_cmn_pstate_time;
    uint32_t man_eq_tx_ack_time;
    uint32_t man_eq_rx_ack_time;
    uint32_t man_eq_rx_eq_assert_time;
    uint32_t man_eq_rx_eq_deassert_time;
    uint32_t anlt_auto_neg_time;
    uint32_t anlt_link_train_time;
    uint32_t anlt_retrain_time;
    uint32_t cdr_lock_time;
    uint32_t bist_lock_time;
    uint32_t man_eq_sigdet_time;
    uint32_t lcpll_check_time;

    uint32_t spare_time[62 - 60];
    uint32_t serdes_reset_deassert_timestamp_hi;
    uint32_t serdes_reset_deassert_timestamp_lo;
};

static_assert(sizeof(serdes_results_t) == 256, "serdes_results_t size is not 256 bytes");

struct macpcs_results_t {
    uint32_t postcode;

    uint32_t macpcs_retry_cnt;
    uint32_t eth_cntrl_int;

    uint32_t spare[24 - 3];

    // Training times
    uint32_t link_up_time;
    uint32_t chip_info_time;

    uint32_t spare_time[30 - 26];
    uint32_t macpcs_reset_deassert_timestamp_hi;
    uint32_t macpcs_reset_deassert_timestamp_lo;
};

static_assert(sizeof(macpcs_results_t) == 128, "macpcs_results_t size is not 128 bytes");

struct eth_live_status_t {
    uint32_t retrain_count;
    uint32_t rx_link_up;  // MAC/PCS RX Link Up
    uint32_t link_flap_count;        // Link Flap Count
    uint32_t link_poll_alive_count;  // Link Poll Alive Count
    uint32_t spare[8 - 4];

    // Snapshot registers
    uint64_t frames_txd;          // Cumulative TX Packets Transmitted count
    uint64_t frames_txd_ok;       // Cumulative TX Packets Transmitted OK count
    uint64_t frames_txd_badfcs;   // Cumulative TX Packets Transmitted with BAD FCS count
    uint64_t bytes_txd;           // Cumulative TX Bytes Transmitted count
    uint64_t bytes_txd_ok;        // Cumulative TX Bytes Transmitted OK count
    uint64_t bytes_txd_badfcs;    // Cumulative TX Bytes Transmitted with BAD FCS count
    uint64_t frames_rxd;          // Cumulative Packets Received count
    uint64_t frames_rxd_ok;       // Cumulative Packets Received OK count
    uint64_t frames_rxd_badfcs;   // Cumulative Packets Received with BAD FCS count
    uint64_t frames_rxd_dropped;  // Cumulative Dropped Packets Received count
    uint64_t bytes_rxd;           // Cumulative Bytes received count
    uint64_t bytes_rxd_ok;        // Cumulative Bytes received OK count
    uint64_t bytes_rxd_badfcs;    // Cumulative Bytes received with BAD FCS count
    uint64_t bytes_rxd_dropped;   // Cumulative Bytes received and dropped count
    uint64_t corr_cw;             // Cumulative Corrected Codeword count
    uint64_t uncorr_cw;           // Cumulative Uncorrected Codeword count

    // TX/RX Queue registers
    uint64_t txq0_resend_cnt;  // Cumulative Packet Reset count on TXQ0
    uint64_t txq1_resend_cnt;  // Cumulative Packet Reset count on TXQ1
    uint64_t txq2_resend_cnt;  // Cumulative Packet Reset count on TXQ2
    uint64_t rxq0_pkt_drop;    // Cumulative Packet Drop count on RXQ0
    uint64_t rxq1_pkt_drop;    // Cumulative Packet Drop count on RXQ1
    uint64_t rxq2_pkt_drop;    // Cumulative Packet Drop count on RXQ2

    uint32_t spare2[64 - 52];  // 52-63
};

// SysEng base firmware debug buffer
struct debug_buf_t {
    uint32_t serdes_init_lead_message_expected;
    uint32_t serdes_init_follow_message_expected;

    uint32_t txq0_resend_cnt_last;
    uint32_t txq1_resend_cnt_last;
    uint32_t txq2_resend_cnt_last;
    uint32_t rxq0_pkt_drop_last;
    uint32_t rxq1_pkt_drop_last;
    uint32_t rxq2_pkt_drop_last;

    eth_live_status_t link_stability_last_live_status;

    uint32_t serdes_tx_eq_afe_val[NUM_SERDES_LANES];

    uint32_t serdes_ctrl_lock_counter;

    serdes_sync_status_e lead_eth_serdes_status;
    serdes_sync_status_e follow_eth_serdes_status;

    uint16_t serdes_partner_eth_id;
    uint8_t serdes_partner_eth_x;
    uint8_t serdes_partner_eth_y;

    uint32_t eth_ctrl_intp_stat_raw;
    uint32_t eth_ctrl_intp_stat;
    uint32_t mac_rx_int;
    uint32_t mac_tx_int;
    uint32_t pcs_tx_int;
    uint32_t pcs_rx_int;
    uint32_t pma_int;

    uint32_t user_command;
    uint32_t link_down_cnt;
    uint32_t link_recovery_cnt;
    uint32_t link_recovery_retry_cnt;
    uint32_t link_recovery_give_up_cnt;

    uint32_t runtime_serdes_retrain_cnt;
    uint32_t runtime_serdes_reinit_cnt;
    uint32_t runtime_macpcs_reinit_cnt;
    uint32_t runtime_macpcs_only_reinit_cnt;

    uint32_t spare[400 - 100];

    uint32_t eth_api_metrics[64];

    uint64_t eth_link_recovery_backoff_timestamp;
    uint64_t eth_link_status_check_timestamp;
    uint64_t eth_dynamic_state_check_timestamp;
    uint32_t timestamp_spare[496 - 470];

    uint32_t scratchpad[16];
};

static_assert(sizeof(debug_buf_t) == MEM_SYSENG_ETH_DEBUG_BUF_SIZE, "debug_buf_t size is not 2048 bytes");
static_assert(
    MEM_SYSENG_ETH_DEBUG_BUF_ADDR + MEM_SYSENG_ETH_DEBUG_BUF_SIZE == MEM_SYSENG_BOOT_RESULTS_BASE,
    "debug_buf_t must end where the boot results begin");

#define MEM_AERISC_PTP_TRACE_ADDR (MEM_SYSENG_ETH_DEBUG_BUF_ADDR + offsetof(debug_buf_t, scratchpad))

#define AERISC_PTP_TRACE_MAGIC 0x1234ABCD

// Runtime FW tenure stamps, in 20 ns PTP ticks. Base FW zeroes the debug buffer once at load, so
// an all-zero record means runtime FW has not run since. Reader contract:
//   magic != AERISC_PTP_TRACE_MAGIC -> entry in flight or never stamped; sample again
//   fw_exit_valid == 0              -> runtime FW took the core at fw_entry_ptp and still owns it
//   fw_exit_valid != 0              -> runtime FW owned the core from fw_entry_ptp to fw_exit_ptp
struct aerisc_ptp_trace_t {
    uint32_t magic;
    uint32_t run_count;  // +1 per entry; counts runtime FW entries since base FW load
    uint32_t fw_entry_ptp_lo;
    uint32_t fw_entry_ptp_hi;
    uint32_t fw_exit_ptp_lo;
    uint32_t fw_exit_ptp_hi;
    uint32_t fw_exit_valid;
};

static_assert(
    sizeof(aerisc_ptp_trace_t) <= sizeof(debug_buf_t::scratchpad),
    "aerisc_ptp_trace_t must fit in the scratchpad words metal owns");

struct eth_api_table_t {
    uint32_t* send_eth_msg_ptr;           // Pointer to the send eth msg function
    uint32_t* service_eth_msg_ptr;        // Pointer to the service eth msg function
    uint32_t* eth_link_status_check_ptr;  // Pointer to the eth link status check function
    uint32_t* eth_dynamic_noc_init_ptr;   // Pointer to the eth dynamic noc init function
    uint32_t* eth_link_recovery_ptr;      // Pointer to the eth link recovery function

    uint32_t spare[16 - 5];  // 5-15
};

enum eth_mailbox_e : uint32_t {
    MAILBOX_HOST,
    MAILBOX_RISC1,
    MAILBOX_CMFW,
    MAILBOX_OTHER,
    NUM_ETH_MAILBOX,
};

struct eth_mailbox_t {
    uint32_t msg;     // Message type. Defined with MEM_SYSENG_ETH_MSG_* macros
    uint32_t arg[3];  // Arguments to the message (not all need to be used)
};

struct all_eth_mailbox_t {
    eth_mailbox_t mailbox[4];  // 4 mailbox entries, 0 - Host, 1 - RSIC1, 2 - CMFW, 3 - Other
};

static_assert(sizeof(all_eth_mailbox_t) == 64, "all_eth_mailbox_t size is not 64 bytes");

struct boot_results_t {
    eth_status_t eth_status;
    serdes_results_t serdes_results;
    macpcs_results_t macpcs_results;

    eth_live_status_t eth_live_status;
    eth_api_table_t eth_api_table;

    uint32_t spare[238 - 208];

    fw_version_t serdes_fw_ver;
    fw_version_t eth_fw_ver;
    chip_info_t local_info;
    chip_info_t remote_info;
};

#define MEM_SYSENG_ETH_STATUS (MEM_SYSENG_BOOT_RESULTS_BASE + offsetof(boot_results_t, eth_status))
#define MEM_SYSENG_ETH_LIVE_STATUS (MEM_SYSENG_BOOT_RESULTS_BASE + offsetof(boot_results_t, eth_live_status))
#define MEM_SYSENG_ETH_FW_STAGE (MEM_SYSENG_ETH_STATUS + offsetof(eth_status_t, eth_fw_stage))
#define MEM_SYSENG_ETH_FW_STAGE_SIZE (sizeof(eth_fw_stage_t))

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#include "internal/tt-1xx/risc_common.h"
#include "internal/ethernet/tt_eth_api.h"
#include "hostdev/dev_msgs.h"

// AERISC_PTP_TRACE_SUPPORTED means base FW is new enough to have debug_buf_t::scratchpad.
// Under watcher, erisc_exit()'s longjmp bypasses the exit stamp in main(), leaving no exit to record.
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0) && defined(AERISC_PTP_TRACE_SUPPORTED) && \
    !(defined(WATCHER_ENABLED) && !defined(FORCE_WATCHER_OFF))
#define AERISC_PTP_TRACE_ENABLED 1
#else
#define AERISC_PTP_TRACE_ENABLED 0
#endif

uint64_t get_next_link_status_check_timestamp() {
    return *reinterpret_cast<volatile tt_l1_ptr uint64_t*>(GET_MAILBOX_ADDRESS_DEV(link_status_check_timestamp));
}

void update_next_link_status_check_timestamp() {
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)
    uint64_t timestamp = eth_read_wall_clock() + (ETH_CLOCK_CYCLE_1MS * ETH_UPDATE_LINK_STATUS_INTERVAL_MS);
    *reinterpret_cast<volatile tt_l1_ptr uint64_t*>(GET_MAILBOX_ADDRESS_DEV(link_status_check_timestamp)) = timestamp;
#endif
}

FORCE_INLINE uint64_t eth_read_ptp_clock() {
    // Reading TIMER_LO latches TIMER_HI, so order is important
    uint32_t ptp_timer_lo = eth_reg_read(ETH_CORE_A_ETH_CTRL_A_PTP_TIMER_A_CFR_TIMER_LO_REG_ADDR);
    uint32_t ptp_timer_hi = eth_reg_read(ETH_CORE_A_ETH_CTRL_A_PTP_TIMER_A_CFR_TIMER_HI_REG_ADDR);
    return (static_cast<uint64_t>(ptp_timer_hi) << 32) | ptp_timer_lo;
}

static __attribute__((unused)) void aerisc_ptp_trace_entry() {
#if AERISC_PTP_TRACE_ENABLED
    auto* trace = reinterpret_cast<volatile tt_l1_ptr aerisc_ptp_trace_t*>(MEM_AERISC_PTP_TRACE_ADDR);

    trace->magic = 0;
    trace->run_count = trace->run_count + 1;
    trace->fw_exit_valid = 0;
    uint64_t entry_ptp = eth_read_ptp_clock();
    trace->fw_entry_ptp_hi = static_cast<uint32_t>(entry_ptp >> 32);
    trace->fw_entry_ptp_lo = static_cast<uint32_t>(entry_ptp);
    trace->magic = AERISC_PTP_TRACE_MAGIC;
#endif
}

static __attribute__((unused)) void aerisc_ptp_trace_exit() {
#if AERISC_PTP_TRACE_ENABLED
    auto* trace = reinterpret_cast<volatile tt_l1_ptr aerisc_ptp_trace_t*>(MEM_AERISC_PTP_TRACE_ADDR);
    uint64_t exit_ptp = eth_read_ptp_clock();
    trace->fw_exit_ptp_hi = static_cast<uint32_t>(exit_ptp >> 32);
    trace->fw_exit_ptp_lo = static_cast<uint32_t>(exit_ptp);
    trace->fw_exit_valid = 1;  // single-word commit, so it must follow both halves
#endif
}

void eth_set_interrupt_mode(uint32_t interrupt_number, uint32_t mode_val) {
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)
    auto reg_ptr = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
        ETH_RISC_CTRL_A_INTERRUPT_MODE_0__REG_ADDR + (4 * interrupt_number));
    *reg_ptr = mode_val;
#endif
}

void disable_interrupts() {
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)
    for (uint32_t i = 0; i < ETH_RISC_NUM_INTERRUPT_VECS; i++) {
        eth_set_interrupt_mode(i, 0);
    }
#endif
}

FORCE_INLINE bool is_link_up() {
    auto pcs_status_ptr = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(ETH_CORE_A_ETH_CTRL_A_PCS_STATUS_REG_ADDR);
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 1)
    return *pcs_status_ptr == 1;
#else
    if (*pcs_status_ptr != 1) {
        // erisc0 checks link status and does retraining. If link down is detected, wait a bit and check again
        eth_wait_cycles(3 << 30);
        eth_wait_cycles(2 << 30);
    }
    return *pcs_status_ptr == 1;
#endif
}

FORCE_INLINE void base_fw_dynamic_noc_local_state_init() {
    // Reinitialize the dynamic NOC counters in base firmware
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 1)
    constexpr uint32_t risc1_mailbox_addr = MEM_SYSENG_ETH_MAILBOX_ADDR + (MAILBOX_RISC1 * sizeof(eth_mailbox_t));

    volatile tt_l1_ptr uint32_t* risc1_mailbox_msg_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(risc1_mailbox_addr + offsetof(eth_mailbox_t, msg));
    uint32_t risc1_mailbox_val = *risc1_mailbox_msg_ptr;

    // Make sure mailbox is free to accept a new message
    do {
        invalidate_l1_cache();
        risc1_mailbox_val = *risc1_mailbox_msg_ptr;
    } while (((risc1_mailbox_val & MEM_SYSENG_ETH_MSG_STATUS_MASK) != MEM_SYSENG_ETH_MSG_DONE) &&
             risc1_mailbox_val != 0);

    *risc1_mailbox_msg_ptr = MEM_SYSENG_ETH_MSG_CALL | MEM_SYSENG_ETH_MSG_DYNAMIC_NOC_INIT;

    do {
        invalidate_l1_cache();
        risc1_mailbox_val = *risc1_mailbox_msg_ptr;
    } while ((risc1_mailbox_val & MEM_SYSENG_ETH_MSG_STATUS_MASK) == MEM_SYSENG_ETH_MSG_CALL);
#else
    // Directly call the function on ERISC0. No need to switch to base firmware.
    reinterpret_cast<void (*)()>(
        (uint32_t)(((eth_api_table_t*)(MEM_SYSENG_ETH_API_TABLE))->eth_dynamic_noc_init_ptr))();
#endif
}

FORCE_INLINE bool is_port_up() {
    invalidate_l1_cache();
    return ((eth_status_t*)(MEM_SYSENG_ETH_STATUS))->port_status == port_status_e::PORT_UP;
}

static __attribute__((unused)) void service_eth_msg() {
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)
    invalidate_l1_cache();
    reinterpret_cast<void (*)()>((uint32_t)(((eth_api_table_t*)(MEM_SYSENG_ETH_API_TABLE))->service_eth_msg_ptr))();
#endif
}

static __attribute__((unused)) void update_boot_results_eth_link_status_check() {
#if defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)
    uint64_t curr_timestamp = eth_read_wall_clock();
    uint64_t next_timestamp = get_next_link_status_check_timestamp();
    // Debounce to only be called at every interval
    // wrap-around safe comparison. calling this too many times can result in link
    // instability
    if ((curr_timestamp - next_timestamp) < (UINT64_MAX / 2)) {
        invalidate_l1_cache();
        reinterpret_cast<void (*)(uint32_t)>(
            (uint32_t)(((eth_api_table_t*)(MEM_SYSENG_ETH_API_TABLE))->eth_link_status_check_ptr))(0xFFFFFFFF);

        update_next_link_status_check_timestamp();
    }
#endif
}

// Essentially a copy of what the base erisc main loop does
FORCE_INLINE void aerisc_context_switch() {
#if defined(ARCH_BLACKHOLE) && defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)
    volatile boot_results_t* const boot_results = (volatile boot_results_t*)(MEM_SYSENG_BOOT_RESULTS_BASE);

    // Update heartbeat - base fw populates 0xabcdxxxx into heartbeat[0], software
    // fabric will also populate that heartbeat. To further help denote that SW has
    // taken over the core, we will populate heartbeat[1] with 0xdcbaxxxx
    volatile uint32_t heartbeat_val = (boot_results->eth_status.heartbeat[0] & 0xFFFF);
    heartbeat_val++;
    heartbeat_val &= 0xFFFF;
    boot_results->eth_status.heartbeat[1] = 0xdcba0000 | heartbeat_val;

    service_eth_msg();
    update_boot_results_eth_link_status_check();

#endif
}

#endif
