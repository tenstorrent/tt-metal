// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

/*
 * eth_offload_bench.c -- hart 0 exchanges raw Ethernet frames with an ERISC that owns TX/RX queue #2.
 *
 * The X280 never reads across the NoC on its per-frame path; it only posts stores to the ERISC.
 *
 * TX: frames go into a slot ring in LIM. Every `batch` frames the hart posts the produced count to
 *     the ERISC (EOB_L1_TX_PRODUCED), which reads the slots over the NoC, rings TXQ2 locally and
 *     writes the consumed count back into LIM (EOB_LIM_TX_CONSUMED). Timed until every frame has
 *     been read out of LIM.
 * RX: the ERISC forwards RXQ2's raw ring (4-byte big-endian metadata, then the frame, packed) into
 *     a byte ring in LIM and writes its write pointer to EOB_LIM_RX_WPTR. The hart parses frames,
 *     checks the generator's sequence numbers, and posts its read pointer to EOB_L1_RX_RPTR. Timed
 *     from the first frame to the last.
 */
#include <stdint.h>

#include "eth_offload_abi.h"
#include "noc.h"
#include "rt/x280_hw.h"
#include "rt/x280_idle.h"
#include "rt/x280_noc_map.h"
#include "x280.h"

/* Global bound on either loop: 10 s at 50 MHz. */
#define EOB_RUN_TIMEOUT_TICKS (10ull * X280_MTIME_HZ)

/* TX copy mode 2's source: the image's own data, in cached memory, unlike LIM. Initialised so it
 * is not BSS, which active images may not have. */
static uint8_t cached_payload[8192] = {1};

static inline void copy_vec(volatile uint8_t* dst, const volatile uint8_t* src, uint32_t bytes) {
    while (bytes != 0) {
        uint64_t vl;
        __asm__ volatile(
            ".option push\n"
            ".option arch, +v\n"
            "vsetvli %0, %3, e8, m4, ta, ma\n"
            "vle8.v v0, (%2)\n"
            "vse8.v v0, (%1)\n"
            ".option pop\n"
            : "=&r"(vl)
            : "r"(dst), "r"(src), "r"((uint64_t)bytes)
            : "memory");
        dst += vl;
        src += vl;
        bytes -= (uint32_t)vl;
    }
}

static inline uint8_t ring_byte(const volatile uint8_t* ring, uint32_t mask, uint32_t pos) {
    return ring[pos & mask];
}

static inline uint32_t ring_le32(const volatile uint8_t* ring, uint32_t mask, uint32_t pos) {
    return (uint32_t)ring_byte(ring, mask, pos) | ((uint32_t)ring_byte(ring, mask, pos + 1) << 8) |
           ((uint32_t)ring_byte(ring, mask, pos + 2) << 16) | ((uint32_t)ring_byte(ring, mask, pos + 3) << 24);
}

static inline uint32_t ring_be32(const volatile uint8_t* ring, uint32_t mask, uint32_t pos) {
    return ((uint32_t)ring_byte(ring, mask, pos) << 24) | ((uint32_t)ring_byte(ring, mask, pos + 1) << 16) |
           ((uint32_t)ring_byte(ring, mask, pos + 2) << 8) | (uint32_t)ring_byte(ring, mask, pos + 3);
}

static void run_tx(uint64_t hartid, uint64_t run, const volatile eob_config_t* cfg, volatile eob_x280_result_t* res,
                   volatile uint8_t* l1) {
    const uint32_t frame_bytes = cfg->frame_bytes;
    const uint32_t frames = cfg->frames;
    const uint32_t slots = cfg->slots;
    const uint32_t slot_bytes = cfg->slot_bytes;
    const uint32_t batch = cfg->batch;
    const uint32_t copy = cfg->copy;
    if (frame_bytes == 0 || frame_bytes > slot_bytes || (slot_bytes & 63u) != 0 || slots < 2 ||
        (uint64_t)slots * slot_bytes > EOB_LIM_RING_MAX || batch == 0 || batch >= slots) {
        res->error = EOB_ERR_BAD_ARGS;
        return;
    }
    volatile uint8_t* ring = (volatile uint8_t*)(uintptr_t)EOB_LIM_RING;
    const volatile uint8_t* payload = (const volatile uint8_t*)(uintptr_t)EOB_LIM_PAYLOAD;
    const volatile uint32_t* consumed = (const volatile uint32_t*)(uintptr_t)EOB_LIM_TX_CONSUMED;
    volatile uint32_t* produced = (volatile uint32_t*)(l1 + EOB_L1_TX_PRODUCED);

    for (uint32_t s = 0; s < slots; ++s) {
        copy_vec(ring + (uint64_t)s * slot_bytes, payload, frame_bytes);
    }
    for (uint32_t b = 0; b < sizeof(cached_payload); ++b) {
        cached_payload[b] = payload[b];
    }
    x280_fence_iorw();

    uint64_t stalls = 0;
    uint32_t published = 0;
    uint32_t limit = slots; /* frames that fit without rereading `consumed` from uncached LIM */
    uint32_t error = EOB_ERR_NONE;
    const uint64_t c0 = x280_rdcycle();
    const uint64_t t0 = x280_mtime();
    for (uint32_t i = 0; i < frames; ++i) {
        if (i == limit) {
            limit = *consumed + slots;
        }
        if (i == limit) {
            if (published != i) {
                x280_fence_iorw();
                *produced = i;
                published = i;
            }
            uint64_t n = 0;
            while (i == (limit = *consumed + slots)) {
                if ((++n & 0xFFFu) == 0) {
                    if (x280_hart_stop_requested(hartid, run)) {
                        error = EOB_ERR_STOPPED;
                    } else if (x280_mtime() - t0 > EOB_RUN_TIMEOUT_TICKS) {
                        error = EOB_ERR_TIMEOUT;
                    }
                    if (error != EOB_ERR_NONE) {
                        goto finish;
                    }
                }
            }
            stalls += n;
        }
        volatile uint8_t* slot = ring + (uint64_t)(i % slots) * slot_bytes;
        if (copy == 1) {
            copy_vec(slot, payload + ((i & 1u) << 12), frame_bytes);
        } else if (copy == 2) {
            copy_vec(slot, cached_payload + ((i & 1u) << 12), frame_bytes);
        }
        *(volatile uint32_t*)slot = i;
        if (i + 1 - published >= batch) {
            x280_fence_iorw();
            *produced = i + 1;
            published = i + 1;
        }
    }
    if (published != frames) {
        x280_fence_iorw();
        *produced = frames;
        published = frames;
    }
    while (*consumed != frames) {
        if (x280_mtime() - t0 > EOB_RUN_TIMEOUT_TICKS) {
            error = EOB_ERR_TIMEOUT;
            break;
        }
    }
finish:;
    const uint64_t t1 = x280_mtime();
    const uint64_t c1 = x280_rdcycle();
    res->frames = *consumed;
    res->mtime_ticks = t1 - t0;
    res->cycles = c1 - c0;
    res->stalls = stalls;
    res->bytes = (uint64_t)res->frames * frame_bytes;
    res->error = error;
}

static void run_rx(uint64_t hartid, uint64_t run, const volatile eob_config_t* cfg, volatile eob_x280_result_t* res,
                   volatile uint8_t* l1) {
    const uint32_t frames = cfg->frames;
    const uint32_t ring_bytes = cfg->ring_bytes;
    const uint32_t batch = cfg->batch;
    const uint32_t copy = cfg->copy;
    if (ring_bytes == 0 || (ring_bytes & (ring_bytes - 1)) != 0 || ring_bytes > EOB_LIM_RING_MAX || batch == 0) {
        res->error = EOB_ERR_BAD_ARGS;
        return;
    }
    const uint32_t mask = ring_bytes - 1;
    const volatile uint8_t* ring = (const volatile uint8_t*)(uintptr_t)EOB_LIM_RING;
    const volatile uint32_t* wptr = (const volatile uint32_t*)(uintptr_t)EOB_LIM_RX_WPTR;
    volatile uint32_t* rptr_out = (volatile uint32_t*)(l1 + EOB_L1_RX_RPTR);
    volatile uint8_t* scratch = (volatile uint8_t*)(uintptr_t)EOB_LIM_PAYLOAD;

    uint32_t r = 0;
    uint32_t unpublished = 0;
    uint32_t got = 0;
    uint32_t expect = 0;
    uint32_t gaps = 0;
    uint32_t misorder = 0;
    uint32_t last_seq = 0;
    uint64_t bytes = 0;
    uint64_t stalls = 0;
    uint32_t error = EOB_ERR_NONE;
    const uint64_t start = x280_mtime();
    uint64_t t_first = 0;
    uint64_t t_last = 0;
    uint64_t c_first = 0;
    uint64_t c_last = 0;
    uint32_t last_w = 0;
    uint32_t first_len = 0; /* every generated frame has the same length */
    uint32_t prev_r = 0;
    while (expect < frames) {
        const uint32_t w = *wptr;
        /* LIM is memory, not I/O: `fence ir, ir` would let the ring loads pass this one. */
        x280_fence_iorw();
        last_w = w;
        const uint32_t got_before = got;
        while (w - r >= 4) {
            const uint32_t info = ring_be32(ring, mask, r);
            const uint32_t len = info & 0x3fffu;
            if ((info & 0xe0880000u) != 0u || len < EOB_ETH_HEADER_BYTES + 4u ||
                (got != 0 && len != first_len)) {
                gaps = prev_r;
                last_seq = info;
                error = EOB_ERR_CORRUPT;
                goto finish;
            }
            if (w - r < 4u + len) {
                break;
            }
            const uint32_t seq = ring_le32(ring, mask, r + 4u + EOB_ETH_HEADER_BYTES);
            if (copy) {
                const uint32_t at = (r + 4u) & mask;
                const uint32_t first = len < ring_bytes - at ? len : ring_bytes - at;
                copy_vec(scratch, ring + at, first);
                if (first < len) {
                    copy_vec(scratch + first, ring, len - first);
                }
            }
            if (got == 0) {
                t_first = x280_mtime();
                c_first = x280_rdcycle();
            }
            if (seq >= expect) {
                gaps += seq - expect;
                expect = seq + 1;
            } else {
                ++misorder;
            }
            last_seq = seq;
            if (got == 0) {
                first_len = len;
            }
            prev_r = r;
            ++got;
            bytes += len;
            r += 4u + len;
            if (++unpublished >= batch) {
                x280_fence_iorw();
                *rptr_out = r;
                unpublished = 0;
            }
        }
        if (got != got_before) {
            t_last = x280_mtime();
            c_last = x280_rdcycle();
            continue;
        }
        if (unpublished) {
            *rptr_out = r;
            unpublished = 0;
        }
        if ((++stalls & 0xFFFu) == 0) {
            const uint64_t now = x280_mtime();
            if (x280_hart_stop_requested(hartid, run)) {
                error = EOB_ERR_STOPPED;
                break;
            }
            if ((got != 0 && now - t_last > cfg->idle_ticks) || now - start > EOB_RUN_TIMEOUT_TICKS) {
                error = got != 0 ? EOB_ERR_NONE : EOB_ERR_TIMEOUT;
                break;
            }
        }
    }
finish:
    if (unpublished) {
        *rptr_out = r;
    }
    res->frames = got;
    res->gaps = gaps;
    res->rx_rptr = r;
    res->rx_wptr = last_w;
    res->misorder = misorder;
    res->last_seq = last_seq;
    res->bytes = bytes;
    res->stalls = stalls;
    res->mtime_ticks = t_last - t_first;
    res->cycles = c_last - c_first;
    res->error = error;
}

int main(uint64_t hartid) {
    const uint64_t run = x280_hart_control(hartid)->run_value;
    if (hartid != 0) {
        return 0;
    }
    volatile eob_config_t* cfg = (volatile eob_config_t*)(uintptr_t)EOB_LIM_CFG;
    volatile eob_x280_result_t* res = (volatile eob_x280_result_t*)(uintptr_t)EOB_LIM_RESULT;
    if (!x280_hart_wait_word_or_stop(hartid, run, &cfg->ready, EOB_READY_MAGIC)) {
        return 0;
    }
    x280_fence_ir();
    x280_noc_coord_t at = {.x = cfg->eth_x, .y = cfg->eth_y};
    volatile void* win = 0;
    const uint32_t slot = X280_TLB_PAIRED_BASE;
    if (noc_open_window_2m(slot, at, 0, NOC_ORDER_POSTED, &win) != NOC_WINDOW_OPEN) {
        res->error = EOB_ERR_WINDOW;
    } else if (cfg->mode == EOB_MODE_TX) {
        run_tx(hartid, run, cfg, res, (volatile uint8_t*)win);
    } else if (cfg->mode == EOB_MODE_RX) {
        run_rx(hartid, run, cfg, res, (volatile uint8_t*)win);
    } else {
        res->error = EOB_ERR_BAD_ARGS;
    }
    x280_fence_iorw();
    if (win) {
        (void)noc_clear_tlb_2m(slot);
    }
    x280_fence_ow();
    res->done = EOB_DONE_MAGIC;
    x280_fence_ow();
    return 0;
}
