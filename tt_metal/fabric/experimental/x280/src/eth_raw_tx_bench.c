// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

/*
 * eth_raw_tx_bench.c -- X280 harts drive an Ethernet tile's TX queue #2 in raw mode over the NoC.
 *
 * Each enabled hart owns one Ethernet tile, so no queue is shared. The host has already put the
 * tile's TX queues into raw mode and programmed TX header table entry `txhdr_id`; this image only
 * issues frames and times them with mtime.
 *
 * Modes (per frame):
 *   0  CMD, then poll ETH_TXQ_STATUS until the command is no longer ongoing.
 *   1  poll STATUS clear, CMD, then poll ETH_TXQ_TRANSFER_CNT until the command is counted.
 *   2  copy the payload from LIM into one of two Ethernet L1 slots with 64 B vector stores,
 *      poll STATUS clear, write START_ADDR and SIZE, CMD. The realistic per-frame cost.
 *   3  CMD only, no polling (how the TX queue treats commands written while one is ongoing).
 */
#include <stdint.h>

#include "noc.h"
#include "rt/x280_hw.h"
#include "rt/x280_idle.h"
#include "rt/x280_noc_map.h"
#include "x280.h"

#define ETB_CFG_BASE (X280_LIM_BASE + 0x00170000ull)
#define ETB_RESULT_BASE (ETB_CFG_BASE + 0x100ull)
#define ETB_PAYLOAD_BASE (ETB_CFG_BASE + 0x1000ull)
#define ETB_READY_MAGIC 0x7e7a0001u
#define ETB_DONE_MAGIC 0x7e7ad0e5u

#define ETB_ERR_NONE 0u
#define ETB_ERR_BAD_ARGS 1u
#define ETB_ERR_WINDOW 2u
#define ETB_ERR_STOPPED 3u
#define ETB_ERR_TIMEOUT 4u

#define ETH_TXQ_BASE(q) (0xFFB90000ull + (uint64_t)(q) * 0x1000ull)
#define ETH_TXQ_CMD 0x04u
#define ETH_TXQ_STATUS 0x08u
#define ETH_TXQ_TRANSFER_START_ADDR 0x14u
#define ETH_TXQ_TRANSFER_SIZE_BYTES 0x18u
#define ETH_TXQ_TRANSFER_CNT 0x30u
#define ETH_TXQ_TXPKT_CFG_SEL_SW 0x80u
#define ETH_TXQ_STATUS_CMD_ONGOING (1u << 16)
#define ETH_TXQ_CMD_RAW 1u
#define ETH_TXQ_MAX_FRAME_BYTES 4096u

/* One second at 50 MHz: no single poll should take anywhere near this long. */
#define ETB_POLL_TIMEOUT_TICKS X280_MTIME_HZ

typedef struct {
    uint32_t ready;
    uint32_t hart_mask;
    uint32_t mode;
    uint32_t frame_bytes;
    uint32_t frames;
    uint32_t tx_buf_addr;
    uint32_t txhdr_id;
    uint32_t reserved;
    uint32_t eth_x[4];
    uint32_t eth_y[4];
} etb_config_t;

typedef struct {
    uint32_t done;
    uint32_t error;
    uint64_t frames;
    uint64_t mtime_ticks;
    uint64_t polls;
    uint64_t cycles;
    uint64_t transfer_cnt_start;
    uint64_t transfer_cnt_end;
    uint64_t reserved;
} etb_result_t;

_Static_assert(sizeof(etb_config_t) == 64, "etb_config_t layout is shared with the host");
_Static_assert(sizeof(etb_result_t) == 64, "etb_result_t layout is shared with the host");

static inline volatile uint32_t* reg(volatile uint8_t* txq, uint32_t offset) {
    return (volatile uint32_t*)(txq + offset);
}

/* Bounded wait for (*r & mask) == want; returns the number of reads, or 0 on timeout or STOP. */
static inline uint64_t poll_masked(
    uint64_t hartid, uint64_t run, volatile uint32_t* r, uint32_t mask, uint32_t want, uint32_t* error) {
    uint64_t start = x280_mtime();
    for (uint64_t n = 1;; ++n) {
        if ((*r & mask) == want) {
            return n;
        }
        if ((n & 0xFFFu) == 0) {
            if (x280_hart_stop_requested(hartid, run)) {
                *error = ETB_ERR_STOPPED;
                return 0;
            }
            if (x280_mtime() - start > ETB_POLL_TIMEOUT_TICKS) {
                *error = ETB_ERR_TIMEOUT;
                return 0;
            }
        }
    }
}

static inline void copy_64b_vec(volatile void* dst, const void* src, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += 64) {
        __asm__ volatile(
            ".option push\n"
            ".option arch, +v\n"
            "vsetvli zero, %2, e32, m1, ta, ma\n"
            "vle32.v v0, (%1)\n"
            "vse32.v v0, (%0)\n"
            ".option pop\n"
            :
            : "r"((volatile uint8_t*)dst + off), "r"((const uint8_t*)src + off), "r"(16)
            : "memory");
    }
}

static void run_hart(uint64_t hartid, uint64_t run, const volatile etb_config_t* cfg, volatile etb_result_t* res) {
    const uint32_t mode = cfg->mode;
    const uint32_t frame_bytes = cfg->frame_bytes;
    const uint32_t frames = cfg->frames;
    const uint32_t tx_buf = cfg->tx_buf_addr;
    const uint32_t slot_bytes = (frame_bytes + 63u) & ~63u;
    uint32_t error = ETB_ERR_NONE;

    if (mode > 3 || frame_bytes == 0 || frame_bytes > ETH_TXQ_MAX_FRAME_BYTES || (tx_buf & 63u) != 0 ||
        cfg->txhdr_id > 9) {
        res->error = ETB_ERR_BAD_ARGS;
        return;
    }
    x280_noc_coord_t at = {.x = cfg->eth_x[hartid], .y = cfg->eth_y[hartid]};
    volatile void* regs_win = 0;
    volatile void* l1_win = 0;
    const uint32_t regs_slot = X280_TLB_PAIRED_BASE + (uint32_t)hartid;
    const uint32_t l1_slot = X280_TLB_PAIRED_BASE + 4u + (uint32_t)hartid;
    if (noc_open_window_2m(regs_slot, at, ETH_TXQ_BASE(2), NOC_ORDER_POSTED, &regs_win) != NOC_WINDOW_OPEN ||
        noc_open_window_2m(l1_slot, at, 0, NOC_ORDER_POSTED, &l1_win) != NOC_WINDOW_OPEN) {
        res->error = ETB_ERR_WINDOW;
        goto out;
    }
    volatile uint8_t* txq = (volatile uint8_t*)regs_win;
    volatile uint8_t* l1 = (volatile uint8_t*)l1_win;
    volatile uint32_t* cmd = reg(txq, ETH_TXQ_CMD);
    volatile uint32_t* status = reg(txq, ETH_TXQ_STATUS);
    volatile uint32_t* count = reg(txq, ETH_TXQ_TRANSFER_CNT);
    const uint8_t* payload = (const uint8_t*)(ETB_PAYLOAD_BASE + hartid * 2ull * ETH_TXQ_MAX_FRAME_BYTES);

    /* Seed both L1 slots, then point the queue at slot 0. */
    copy_64b_vec(l1 + tx_buf, payload, slot_bytes);
    copy_64b_vec(l1 + tx_buf + slot_bytes, payload + ETH_TXQ_MAX_FRAME_BYTES, slot_bytes);
    x280_fence_ow();
    if (poll_masked(hartid, run, status, ETH_TXQ_STATUS_CMD_ONGOING, 0, &error) == 0) {
        goto out;
    }
    *reg(txq, ETH_TXQ_TRANSFER_START_ADDR) = tx_buf;
    *reg(txq, ETH_TXQ_TRANSFER_SIZE_BYTES) = frame_bytes;
    *reg(txq, ETH_TXQ_TXPKT_CFG_SEL_SW) = cfg->txhdr_id;
    x280_fence_iorw();
    const uint32_t count_start = *count;
    res->transfer_cnt_start = count_start;

    uint64_t polls = 0;
    uint64_t sent = 0;
    const uint64_t c0 = x280_rdcycle();
    const uint64_t t0 = x280_mtime();
    for (uint32_t i = 0; i < frames; ++i) {
        uint64_t n = 1;
        switch (mode) {
            case 0:
                *cmd = ETH_TXQ_CMD_RAW;
                n = poll_masked(hartid, run, status, ETH_TXQ_STATUS_CMD_ONGOING, 0, &error);
                break;
            case 1:
                n = poll_masked(hartid, run, status, ETH_TXQ_STATUS_CMD_ONGOING, 0, &error);
                if (n != 0) {
                    *cmd = ETH_TXQ_CMD_RAW;
                    uint64_t m = poll_masked(hartid, run, count, ~0u, count_start + i + 1, &error);
                    n = m == 0 ? 0 : n + m;
                }
                break;
            case 2: {
                const uint32_t s = i & 1u;
                volatile uint8_t* slot = l1 + tx_buf + s * slot_bytes;
                /* The slot was last read by frame i-2, which completed before frame i-1 was issued. */
                *(volatile uint32_t*)(payload + s * ETH_TXQ_MAX_FRAME_BYTES) = i;
                copy_64b_vec(slot, payload + s * ETH_TXQ_MAX_FRAME_BYTES, slot_bytes);
                x280_fence_ow();
                n = poll_masked(hartid, run, status, ETH_TXQ_STATUS_CMD_ONGOING, 0, &error);
                if (n != 0) {
                    *reg(txq, ETH_TXQ_TRANSFER_START_ADDR) = tx_buf + s * slot_bytes;
                    *reg(txq, ETH_TXQ_TRANSFER_SIZE_BYTES) = frame_bytes;
                    *cmd = ETH_TXQ_CMD_RAW;
                }
                break;
            }
            default:
                *cmd = ETH_TXQ_CMD_RAW;
                break;
        }
        if (n == 0) {
            break;
        }
        polls += (mode == 3) ? 0 : n;
        ++sent;
    }
    x280_fence_iorw();
    if (error == ETB_ERR_NONE && mode != 3) {
        uint64_t n = poll_masked(hartid, run, status, ETH_TXQ_STATUS_CMD_ONGOING, 0, &error);
        polls += n;
    }
    const uint64_t t1 = x280_mtime();
    const uint64_t c1 = x280_rdcycle();
    res->frames = sent;
    res->mtime_ticks = t1 - t0;
    res->cycles = c1 - c0;
    res->polls = polls;
    res->transfer_cnt_end = *count;
    res->error = error;

out:
    if (regs_win) {
        (void)noc_clear_tlb_2m(regs_slot);
    }
    if (l1_win) {
        (void)noc_clear_tlb_2m(l1_slot);
    }
}

int main(uint64_t hartid) {
    const uint64_t run = x280_hart_control(hartid)->run_value;
    volatile etb_config_t* cfg = (volatile etb_config_t*)ETB_CFG_BASE;
    volatile etb_result_t* res = (volatile etb_result_t*)(ETB_RESULT_BASE + hartid * sizeof(etb_result_t));

    if (!x280_hart_wait_word_or_stop(hartid, run, &cfg->ready, ETB_READY_MAGIC)) {
        return 0;
    }
    x280_fence_ir();
    if (cfg->hart_mask & (1u << hartid)) {
        run_hart(hartid, run, cfg, res);
    }
    x280_fence_ow();
    res->done = ETB_DONE_MAGIC;
    x280_fence_ow();
    return 0;
}
