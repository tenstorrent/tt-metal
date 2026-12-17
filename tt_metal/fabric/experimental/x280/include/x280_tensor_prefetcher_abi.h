// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Shared C/C++ wire contract between host TensorPrefetcherManager (X280 mode)
 * and X280 active firmware src/x280_tensor_prefetcher.c.
 */
#ifndef X280_TENSOR_PREFETCHER_ABI_H
#define X280_TENSOR_PREFETCHER_ABI_H

#include <stdint.h>

#define X280_TP_MAGIC 0x54502801u
#define X280_TP_MAX_SEATS 16u
#define X280_TP_MAX_RECV_PER_SEAT 8u
#define X280_TP_QUEUE_CAP 8u
#define X280_TP_CMD_BYTES 24u
#define X280_TP_RING_SLOTS 512u
#define X280_TP_MAX_INFLIGHT_STREAMS 4u

/* Request opcodes (mirror TensorPrefetcherCmdId) */
#define X280_TP_OP_STOP 0u
#define X280_TP_OP_PREFETCH 1u
#define X280_TP_OP_WAIT_SIGNAL 2u
#define X280_TP_OP_DRAIN 3u

/* StreamDesc::pipe_flags (mirror drisc_service::abi::STREAM_PIPE_*) */
#define X280_TP_PIPE_ENABLE (1u << 0)
#define X280_TP_PIPE_STREAMING (1u << 1)
#define X280_TP_PIPE_KROW (1u << 2)
#define X280_TP_PIPE_DRAIN (1u << 3)
#define X280_TP_PIPE_WAIT_SIG (1u << 4)

/* StreamDesc::stream_opts (mirror drisc_service::abi::STREAM_OPT_*) */
#define X280_TP_STREAM_OPT_NOC0 (1u << 0)

/* Number of CQ fence slots at the front of signal_slots table (matches kNumCqSignalSlots) */
#define X280_TP_NUM_CQ_SIGNAL_SLOTS 2u

/* Status codes reported per hart */
#define X280_TP_STATUS_INIT 0u
#define X280_TP_STATUS_OK 1u
#define X280_TP_STATUS_STOPPED 2u
#define X280_TP_STATUS_BAD_ARGS 3u

/* LIM layout offsets relative to args_addr (all 64-byte aligned) */
#define X280_TP_OFF_ARGS 0x0000u       /* <= 4 KB: x280_tp_args_t */
#define X280_TP_OFF_CTRL_PAGES 0x1000u /* 16 * 64 B = 1 KB: DRISC ControlPage targets */
#define X280_TP_OFF_HOST_WR 0x1400u    /* 64 B: host ring write cursor (monotonic) */
#define X280_TP_OFF_HART_RD 0x1440u    /* 4 * 64 B = 256 B: per-hart ring read cursors */
#define X280_TP_OFF_STATUS 0x1540u     /* 4 * 64 B = 256 B: per-hart status & counters */
#define X280_TP_OFF_RING 0x2000u       /* 512 * 448 B = 224 KB: request ring */
#define X280_TP_TOTAL_LIM_BYTES 0x3A000u

typedef struct {
    uint32_t drisc_tx;
    uint32_t drisc_ty;
    uint32_t slot;
    uint32_t noc;
    uint32_t queue_l1_addr;
    uint32_t doorbell_l1_addr;
    uint32_t stream_desc_l1_addr;
    uint32_t initial_doorbell;
    uint32_t hart_owner;
    uint32_t op_signal_forward_xy;
    uint32_t stream_opts;
    uint32_t pad;
} x280_tp_seat_t;

typedef struct {
    uint32_t magic;
    uint32_t num_seats;
    uint32_t signal_slots_l1_addr;
    uint32_t signal_slot_stride;
    uint32_t ring_slots;
    uint32_t pad[3];
    x280_tp_seat_t seats[X280_TP_MAX_SEATS];
} x280_tp_args_t;

typedef struct {
    uint32_t done_count;
    uint32_t heartbeat;
    uint32_t pad[14];
} x280_tp_ctrl_page_t;

typedef struct {
    uint32_t status;
    uint32_t seats_driven;
    uint32_t reqs_processed;
    uint32_t cmds_issued;
    uint32_t cmds_retired;
    uint32_t pad[11];
} x280_tp_hart_status_t;

typedef struct {
    uint32_t op;
    uint32_t seat_mask;
    uint64_t dram_src_base;
    uint32_t dram_recv_stride;
    uint32_t block_bytes;
    uint32_t total_blocks;
    uint32_t flags;
    uint32_t krow_row_bytes;
    uint32_t krow_block_stride;
    uint32_t hdr_pad[2];
    uint32_t config_page_addr[X280_TP_MAX_SEATS];
    uint32_t slab_byte_offset[X280_TP_MAX_SEATS];
    uint16_t rotation[X280_TP_MAX_SEATS][X280_TP_MAX_RECV_PER_SEAT];
    uint32_t tail_pad[4];
} x280_tp_req_t;

#if defined(__cplusplus)
static_assert(sizeof(x280_tp_seat_t) == 48, "x280_tp_seat_t must be 48 B");
static_assert(sizeof(x280_tp_args_t) <= X280_TP_OFF_CTRL_PAGES, "x280_tp_args_t must fit in 4 KB");
static_assert(sizeof(x280_tp_ctrl_page_t) == 64, "x280_tp_ctrl_page_t must be 64 B");
static_assert(sizeof(x280_tp_hart_status_t) == 64, "x280_tp_hart_status_t must be 64 B");
static_assert(sizeof(x280_tp_req_t) == 448, "x280_tp_req_t must be 448 B (7 cache lines)");
static_assert(
    X280_TP_OFF_RING + X280_TP_RING_SLOTS * sizeof(x280_tp_req_t) <= X280_TP_TOTAL_LIM_BYTES, "LIM layout overflow");
#elif !defined(__ASSEMBLER__)
_Static_assert(sizeof(x280_tp_seat_t) == 48, "x280_tp_seat_t must be 48 B");
_Static_assert(sizeof(x280_tp_args_t) <= X280_TP_OFF_CTRL_PAGES, "x280_tp_args_t must fit in 4 KB");
_Static_assert(sizeof(x280_tp_ctrl_page_t) == 64, "x280_tp_ctrl_page_t must be 64 B");
_Static_assert(sizeof(x280_tp_hart_status_t) == 64, "x280_tp_hart_status_t must be 64 B");
_Static_assert(sizeof(x280_tp_req_t) == 448, "x280_tp_req_t must be 448 B (7 cache lines)");
_Static_assert(
    X280_TP_OFF_RING + X280_TP_RING_SLOTS * sizeof(x280_tp_req_t) <= X280_TP_TOTAL_LIM_BYTES, "LIM layout overflow");
#endif

#endif /* X280_TENSOR_PREFETCHER_ABI_H */
