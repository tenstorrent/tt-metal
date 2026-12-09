// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Shared C/C++ wire contract between host test_x280_drisc_bench_hw.cpp
 * and X280 active firmware src/x280_drisc_bench.c.
 */
#ifndef X280_DRISC_BENCH_ABI_H
#define X280_DRISC_BENCH_ABI_H

#include <stdint.h>

#define X280_DB_MAGIC 0xD15C2801u
#define X280_DB_MAX_SEATS 16u
#define X280_DB_MAX_RECV_PER_SEAT 8u
#define X280_DB_QUEUE_CAP 8u
#define X280_DB_BATCH_MAX_CMDS 64u
#define X280_DB_CMD_BYTES 24u
#define X280_DB_BATCH_SLOT_BYTES (X280_DB_BATCH_MAX_CMDS * X280_DB_CMD_BYTES) /* 1536 */

/* Benchmark modes */
#define X280_DB_MODE_SINGLE_LATENCY 1u /* 1 CMD_SINGLE at a time, measure cold round-trip */
#define X280_DB_MODE_BATCH_LATENCY 2u  /* 1 CMD_BATCH at a time, measure cold round-trip */
#define X280_DB_MODE_SINGLE_STREAM 3u  /* keep DRISC queue full with CMD_SINGLE */
#define X280_DB_MODE_BATCH_STREAM 4u   /* keep DRISC queue full with CMD_BATCH (dynamic fill) */
#define X280_DB_MODE_BATCH_PREBUILT 5u /* keep DRISC queue full with pre-built CMD_BATCH slots */
#define X280_DB_MODE_CREDIT_STREAM 6u  /* Path A: X280 in credit loop + CMD_BATCH */
#define X280_DB_MODE_PATH_B_STREAM 7u  /* Path B: X280 sends 1 CMD_STREAM; credits direct to DRISC */
#define X280_DB_MODE_MOE_STREAM 8u     /* Phase 3 Option 1: Unified CMD_STREAM + loads[] + scatter */

/* Status codes reported per hart */
#define X280_DB_STATUS_INIT 0u
#define X280_DB_STATUS_OK 1u
#define X280_DB_STATUS_STOPPED 2u
#define X280_DB_STATUS_BAD_ARGS 3u

/* Offsets relative to args_addr (all 64 B aligned) */
#define X280_DB_OFF_ARGS 0x0000u
#define X280_DB_OFF_CTRL_PAGES 0x1000u   /* 16 seats * 64 B = 1 KB */
#define X280_DB_OFF_RESULTS 0x1800u      /* 4 harts * 64 B = 256 B */
#define X280_DB_OFF_BATCH_SLOTS 0x2000u  /* 16 seats * 8 * 1536 B = 192 KB */
#define X280_DB_OFF_RECV_ACKS 0x34000u   /* 64 receivers * 64 B cache line = 4 KB */
#define X280_DB_TOTAL_LIM_BYTES 0x35000u /* 212 KB total */

/* Mirrors tt::tt_metal::internal::drisc_service::abi::KernelCommand */
typedef struct {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t size;
    uint16_t src_noc_xy_addr;
    uint16_t dst_noc_xy_addr;
} x280_db_kernel_cmd_t;

/* Per-seat configuration filled by host */
typedef struct {
    uint32_t drisc_tx;        /* TRANSLATED x of DRISC seat (for X280 TLB) */
    uint32_t drisc_ty;        /* TRANSLATED y of DRISC seat (for X280 TLB) */
    uint32_t slot;            /* Attached DRISC service client slot [0..7] */
    uint32_t noc;             /* 0 or 1 */
    uint32_t queue_l1_addr;   /* L1CommandBlockLayout::command_queue_addr(slot) */
    uint32_t doorbell_l1_addr;/* L1CommandBlockLayout::doorbell_addr(slot) */
    uint32_t bank_noc_xy;     /* (y << 6) | x of this seat's DRAM bank endpoint on seat's NoC */
    uint32_t l2cpu_noc_xy;    /* (y << 6) | x of this X280 L2CPU tile on seat's NoC */
    uint32_t num_receivers;   /* <= X280_DB_MAX_RECV_PER_SEAT */
    uint32_t hart_owner;      /* Which X280 hart [0..3] drives this seat */
    uint32_t initial_doorbell;/* Current doorbell value on this slot (0 after fresh attach) */
    uint32_t stream_desc_l1_addr; /* l1::stream_desc_addr(slot) for Path B CMD_STREAM */
    uint32_t recv_tx[X280_DB_MAX_RECV_PER_SEAT];     /* Receiver TRANSLATED x (for X280 TLB) */
    uint32_t recv_ty[X280_DB_MAX_RECV_PER_SEAT];     /* Receiver TRANSLATED y (for X280 TLB) */
    uint32_t recv_noc_xy[X280_DB_MAX_RECV_PER_SEAT]; /* Receiver (y << 6) | x on seat's NoC */
} x280_db_seat_t;

typedef struct {
    uint32_t magic;
    uint32_t mode;
    uint32_t num_seats;
    uint32_t num_harts;
    uint32_t block_bytes;
    uint32_t batch_size;        /* copies per CMD_BATCH (1..64) */
    uint32_t num_iters;         /* commands (single or batch) per seat */
    uint32_t send_credits;      /* 1 = X280 writes SENT word to receivers upon completion */
    uint32_t recv_ring_blocks;  /* ring depth in blocks per receiver */
    uint32_t recv_sent_l1_addr; /* Tensix L1 addr for SENT credit write */
    uint32_t posted_drisc_tlb;  /* 0 = non-posted strict, 1 = posted */
    uint32_t pad0;
    uint64_t dram_src_base;     /* DRAM bank-local source base (aligned 64B) */
    uint64_t dram_src_stride;   /* stride between blocks in DRAM */
    uint64_t recv_l1_base;      /* Tensix L1 ring base (aligned 64B) */
    uint64_t lim_base_addr;     /* X280 LIM addr of this BenchArgs block */
    uint32_t moe_per_e;         /* Phase 3 MoE: chunks per expert load */
    uint32_t moe_n_load;        /* Phase 3 MoE: loads per call (1..32) */
    uint32_t moe_scatter_fan;   /* Phase 3 MoE: scatter fan (1, 2, 4) */
    uint32_t moe_num_calls;     /* Phase 3 MoE: sequential MoE calls to run */
    uint32_t moe_loads[32];     /* Phase 3 MoE: (expert_id & 0xFF) | ((ring_region & 0xFF) << 8) */
    x280_db_seat_t seats[X280_DB_MAX_SEATS];
} x280_db_args_t;

/* 64-byte aligned ControlPage target in X280 LIM (written by DRISC service via NoC) */
typedef struct {
    uint32_t done_count;
    uint32_t heartbeat;
    uint32_t pad[14];
} x280_db_ctrl_page_t;

/* 64-byte aligned per-hart results (written by X280 hart, read by host) */
typedef struct {
    uint32_t status;
    uint32_t seats_driven;
    uint32_t total_cmds;
    uint32_t total_blocks;
    uint64_t total_bytes;
    uint64_t wall_ticks;       /* CLINT mtime ticks (50 MHz = 20 ns/tick) */
    uint64_t min_rt_ticks;     /* min single/batch round-trip ticks (latency modes) */
    uint64_t max_rt_ticks;     /* max single/batch round-trip ticks (latency modes) */
    uint64_t sum_rt_ticks;     /* sum round-trip ticks (latency modes) */
    uint32_t last_done_seen;
    uint32_t pad0;
} x280_db_hart_result_t;

/* Per-seat completion ticks at X280_DB_OFF_SEAT_TICKS (16 * 8 B = 128 B) */
#define X280_DB_OFF_SEAT_TICKS 0x1A00u
/* Per-hart prep+launch ticks at X280_DB_OFF_PREP_TICKS (4 * 8 B = 32 B) */
#define X280_DB_OFF_PREP_TICKS 0x1A80u
/* 4-hart inter-call barrier cache lines (4 * 64 B = 256 B) */
#define X280_DB_OFF_BARRIER 0x1B00u

#if defined(__cplusplus)
static_assert(sizeof(x280_db_kernel_cmd_t) == 24, "KernelCommand must be 24 B");
static_assert(sizeof(x280_db_ctrl_page_t) == 64, "ControlPage slot must be 64 B");
static_assert(sizeof(x280_db_hart_result_t) == 64, "HartResult must be 64 B");
static_assert(sizeof(x280_db_args_t) <= X280_DB_OFF_CTRL_PAGES, "BenchArgs must fit in 4 KB");
#elif !defined(__ASSEMBLER__)
_Static_assert(sizeof(x280_db_kernel_cmd_t) == 24, "KernelCommand must be 24 B");
_Static_assert(sizeof(x280_db_ctrl_page_t) == 64, "ControlPage slot must be 64 B");
_Static_assert(sizeof(x280_db_hart_result_t) == 64, "HartResult must be 64 B");
_Static_assert(sizeof(x280_db_args_t) <= X280_DB_OFF_CTRL_PAGES, "BenchArgs must fit in 4 KB");
#endif

#endif /* X280_DRISC_BENCH_ABI_H */
