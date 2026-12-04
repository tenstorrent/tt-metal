// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Layouts shared by the Ethernet offload benchmark's X280 image (src/eth_offload_bench.c), its ERISC
 * kernels (tests/device/kernels/eth_offload_*.cpp) and the host test (test_x280_eth_offload_hw.cpp).
 *
 * Every cross-tile pointer is published in its own 16-byte unit, after the data it covers has been
 * acknowledged (ERISC) or is local (X280): the NoC does not order writes to different addresses.
 */
#ifndef X280_ETH_OFFLOAD_ABI_H
#define X280_ETH_OFFLOAD_ABI_H

#include <stdint.h>

/* X280 LIM. */
#define EOB_LIM_CFG 0x08170000u
#define EOB_LIM_RESULT 0x08170100u
#define EOB_LIM_TX_CONSUMED 0x08170200u /* ERISC -> X280: frames read out of the TX ring */
#define EOB_LIM_RX_WPTR 0x08170210u     /* ERISC -> X280: bytes written into the RX ring */
#define EOB_LIM_PAYLOAD 0x08171000u     /* 8 KiB pattern the TX producer copies from */
#define EOB_LIM_RING 0x08180000u        /* TX slot ring or RX byte ring */
#define EOB_LIM_RING_MAX 0x40000u

/* ERISC L1 on the offloading Ethernet tile. */
#define EOB_L1_TX_PRODUCED 0x3FC00u /* X280 -> ERISC: frames written into the TX ring */
#define EOB_L1_RX_RPTR 0x3FC10u     /* X280 -> ERISC: bytes consumed from the RX ring */
#define EOB_L1_STOP 0x3FC20u        /* host -> ERISC */
#define EOB_L1_READY 0x3FC30u       /* ERISC -> host */
#define EOB_L1_STAGING 0x3FC40u     /* ERISC's source for pointer writes to LIM */
#define EOB_L1_RESULT 0x3FC80u
#define EOB_L1_DATA 0x40000u /* TX slots, RX ring, or generator buffers */
#define EOB_L1_DATA_MAX 0x10000u

#define EOB_READY_MAGIC 0x7e0b0001u
#define EOB_DONE_MAGIC 0x7e0bd0e5u
#define EOB_STOP_MAGIC 0x7e0b5709u

#define EOB_MODE_TX 0u
#define EOB_MODE_RX 1u

#define EOB_ERR_NONE 0u
#define EOB_ERR_BAD_ARGS 1u
#define EOB_ERR_WINDOW 2u
#define EOB_ERR_STOPPED 3u
#define EOB_ERR_TIMEOUT 4u
#define EOB_ERR_CORRUPT 5u
#define EOB_ERR_OVERFLOW 6u /* RX: RXQ2 dropped a frame, which can leave a truncated one in its ring */

/* The RX payload's first word is the generator's frame sequence number. */
#define EOB_ETH_HEADER_BYTES 14u

typedef struct {
    uint32_t ready;
    uint32_t mode;
    uint32_t frame_bytes; /* TX: payload bytes per frame; RX: expected payload bytes */
    uint32_t frames;
    uint32_t slots;      /* TX ring depth */
    uint32_t slot_bytes; /* TX slot stride, a multiple of 64 */
    uint32_t batch;      /* TX: frames per producer-index publish; RX: frames per read-pointer publish */
    uint32_t copy;       /* TX: payload source, 0 none, 1 LIM, 2 cached memory; RX: 1 copies the frame out */
    uint32_t ring_bytes; /* RX ring size, a power of two */
    uint32_t idle_ticks; /* RX: stop after this many mtime ticks without a frame */
    uint32_t eth_x;
    uint32_t eth_y;
    uint32_t reserved[4];
} eob_config_t;

typedef struct {
    uint32_t done;
    uint32_t error;
    uint32_t frames;
    uint32_t gaps;     /* RX: frames missing from the sequence */
    uint64_t mtime_ticks;
    uint64_t cycles;
    uint64_t stalls;   /* TX: polls waiting for ring space; RX: polls finding no new frame */
    uint64_t bytes;
    uint32_t last_seq;
    uint32_t misorder; /* RX: frames whose sequence number went backwards */
    uint32_t rx_rptr;  /* RX: final read pointer, and the last write pointer seen */
    uint32_t rx_wptr;
} eob_x280_result_t;

typedef struct {
    uint32_t done;
    uint32_t error;
    uint32_t frames;
    uint32_t batches;    /* TX: NoC read batches; RX: forwarded chunks */
    uint64_t t_first;    /* ERISC wall clock, in AICLK cycles */
    uint64_t t_last;
    uint64_t bytes;
    uint32_t drops;      /* RX: RXQ2 drop-counter delta */
    uint32_t max_batch;  /* TX: frames; RX: bytes */
    uint32_t busy_polls; /* TXQ busy polls */
    uint32_t stalls;     /* TX: polls with nothing to read; RX: polls with X280 ring full */
    uint32_t reserved[2];
} eob_erisc_result_t;

#ifdef __cplusplus
static_assert(sizeof(eob_config_t) == 64, "eob_config_t is one cache line");
static_assert(sizeof(eob_x280_result_t) == 64, "eob_x280_result_t is one cache line");
static_assert(sizeof(eob_erisc_result_t) == 64, "eob_erisc_result_t is one cache line");
#else
_Static_assert(sizeof(eob_config_t) == 64, "eob_config_t is one cache line");
_Static_assert(sizeof(eob_x280_result_t) == 64, "eob_x280_result_t is one cache line");
_Static_assert(sizeof(eob_erisc_result_t) == 64, "eob_erisc_result_t is one cache line");
#endif

#endif /* X280_ETH_OFFLOAD_ABI_H */
