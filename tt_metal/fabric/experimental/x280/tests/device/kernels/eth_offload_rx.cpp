// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Active-ERISC side of the X280 RX offload: owns raw RX queue #2's ring in L1 and forwards whatever
// arrives, as a byte stream, into a ring of the same size in X280 LIM, so ring offsets match on both
// sides and every NoC write's source and destination stay congruent. The host has already pointed the
// RX classifier at queue #2 with hardware metadata prepended.
//
// Overrun handling follows ethdump (tt-isa-documentation, BlackholeA0/EthernetTile/Samples/ethdump):
// once the queue has wrapped its size is clamped below the consumer, so it never overwrites data that
// has not been forwarded; like ethdump, a drop ends the stream.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/ethernet/tunneling.h"
#include "../../../include/eth_offload_abi.h"

namespace {

constexpr uint32_t kRxq = 0xFFB96000u;
constexpr uint32_t kRxqCtrl = 0x00;
constexpr uint32_t kRxqBufPtr = 0x08;
constexpr uint32_t kRxqBufStartWordAddr = 0x0C;
constexpr uint32_t kRxqBufSizeWords = 0x10;
constexpr uint32_t kRxqHdrCtrl = 0x18;
constexpr uint32_t kRxqPacketDropCnt = 0x4C;
constexpr uint32_t kRxqOutstandingWrCnt = 0x50;
constexpr uint32_t kRxqCtrlWrap = 4;

inline volatile uint32_t* rxq(uint32_t offset) { return reinterpret_cast<volatile uint32_t*>(kRxq + offset); }
inline volatile uint32_t* l1_word(uint32_t addr) { return reinterpret_cast<volatile uint32_t*>(addr); }

}  // namespace

void kernel_main() {
    const uint32_t ring_bytes = get_arg_val<uint32_t>(0);
    const uint32_t max_chunk = get_arg_val<uint32_t>(1);
    const uint32_t x_noc_x = get_arg_val<uint32_t>(2);
    const uint32_t x_noc_y = get_arg_val<uint32_t>(3);

    auto* res = reinterpret_cast<volatile eob_erisc_result_t*>(EOB_L1_RESULT);
    volatile uint32_t* x_rptr = l1_word(EOB_L1_RX_RPTR);
    volatile uint32_t* stop = l1_word(EOB_L1_STOP);
    volatile uint32_t* staging = l1_word(EOB_L1_STAGING);
    const uint64_t lim_ring = get_noc_addr(x_noc_x, x_noc_y, EOB_LIM_RING);
    const uint64_t lim_wptr = get_noc_addr(x_noc_x, x_noc_y, EOB_LIM_RX_WPTR);
    const uint32_t half = ring_bytes >> 1;

    *rxq(kRxqCtrl) = 0;
    *rxq(kRxqBufStartWordAddr) = EOB_L1_DATA >> 4;
    *rxq(kRxqBufSizeWords) = ring_bytes >> 4;
    *rxq(kRxqHdrCtrl) = 0;
    *rxq(kRxqBufPtr) = 0;
    const uint32_t drops0 = *rxq(kRxqPacketDropCnt);
    *l1_word(EOB_L1_READY) = EOB_READY_MAGIC;

    // With wrapping off, a full ring keeps the head of the frame that hit its end and drops the rest,
    // so a counted drop means the stream may now hold a truncated frame: forwarding stops there and
    // the run is reported as an overflow. BUF_PTR only decreases when the queue wraps, so wraps are
    // seen directly rather than inferred from a signed delta (which would need a poll every half
    // ring, ~0.7 us at 400 Gb/s). The queue may wrap only while the consumer is in the ring's second
    // half, and once it has, it is clamped below the consumer and the clamp follows the consumer up.
    uint32_t consumed = 0;   // ring offset of the next byte to forward, in [0, ring_bytes)
    uint32_t x_next = 0;     // bytes forwarded to LIM, free-running (x_next % ring_bytes == consumed)
    uint32_t x_pub = 0;      // x_next as last published to the X280
    uint32_t last_raw = 0;   // BUF_PTR at the previous poll
    bool lap_ahead = false;  // the queue has wrapped and the consumer has not
    bool overflow = false;
    bool wrap_on = false;              // mirrors ETH_RXQ_CTRL_BUF_WRAP
    uint32_t size_bytes = ring_bytes;  // mirrors ETH_RXQ_BUF_SIZE_WORDS << 4
    uint32_t chunks = 0;
    uint32_t biggest = 0;
    uint32_t full_polls = 0;
    uint64_t bytes = 0;
    uint64_t t_first = 0;
    uint64_t t_last = 0;

    for (;;) {
        const uint32_t raw = *rxq(kRxqBufPtr);
        const uint32_t outstanding = *rxq(kRxqOutstandingWrCnt);
        // A frame that hits the end of the buffer with wrapping off is visible (BUF_PTR == size)
        // before its tail is dropped and counted.
        bool overflow_now = *rxq(kRxqPacketDropCnt) != drops0 || (!wrap_on && raw == size_bytes);
        if (raw < last_raw && !lap_ahead && !overflow) {
            // Seen late (a long barrier at a high rate), the queue may already have run past the
            // consumer and overwritten data not yet forwarded.
            if (consumed < 16 || raw + outstanding * 96 >= consumed) {
                overflow_now = true;
            } else {
                lap_ahead = true;
                wrap_on = false;
                *rxq(kRxqCtrl) = 0;
                size_bytes = (consumed - 1) & ~15u;
                *rxq(kRxqBufSizeWords) = size_bytes >> 4;
            }
        }
        last_raw = raw;
        if (overflow_now && !overflow) {
            // Freeze the queue where it is: it stops at the end of the buffer instead of wrapping
            // over anything, and its size never exceeds the ring.
            overflow = true;
            wrap_on = false;
            *rxq(kRxqCtrl) = 0;
        }
        // Software may read up to BUF_PTR - OUTSTANDING_WR_CNT * 96. While that could reach back across
        // a wrap the queue's position is ambiguous, so the poll forwards nothing.
        uint32_t avail = 0;
        if (!overflow && raw >= outstanding * 96) {
            const uint32_t produced = raw - outstanding * 96;
            if (lap_ahead) {
                avail = ring_bytes - consumed;
            } else if (produced > consumed) {
                avail = produced - consumed;
            }
        }
        if (avail != 0) {
            invalidate_l1_cache();
            const uint32_t x_free = ring_bytes - (x_next - *x_rptr);
            uint32_t n = avail < x_free ? avail : x_free;
            n = n < max_chunk ? n : max_chunk;
            if (n == 0) {
                ++full_polls;
            } else {
                if (t_first == 0) {
                    t_first = eth_read_wall_clock();
                }
                noc_async_write(EOB_L1_DATA + consumed, lim_ring + consumed, n);
                // Once the data has left L1 the queue may reuse it; the X280 sees it once acked.
                noc_async_writes_flushed();
                x_next += n;
                const uint32_t old = consumed;
                consumed += n;
                if (consumed == ring_bytes) {
                    // Without a wrap seen first, the queue (which never reports BUF_PTR == size while
                    // wrapping) wrapped and passed `last_raw` between two polls: an overrun.
                    if (!lap_ahead) {
                        overflow = true;
                        wrap_on = false;
                        *rxq(kRxqCtrl) = 0;
                    }
                    consumed = 0;
                    lap_ahead = false;
                    size_bytes = ring_bytes;
                    *rxq(kRxqBufSizeWords) = size_bytes >> 4;
                } else if (lap_ahead) {
                    size_bytes = (consumed - 1) & ~15u;
                    *rxq(kRxqBufSizeWords) = size_bytes >> 4;
                } else if (old < half && consumed >= half) {
                    wrap_on = true;
                    *rxq(kRxqCtrl) = kRxqCtrlWrap;
                }
                bytes += n;
                ++chunks;
                biggest = n > biggest ? n : biggest;
                t_last = eth_read_wall_clock();
            }
        }
        // The write pointer goes out only when every write before it has been acked (the NoC does
        // not order them); chunks keep streaming meanwhile, unless too much is waiting on acks.
        if (x_pub != x_next) {
            bool acked = ncrisc_noc_nonposted_writes_flushed(noc_index);
            if (!acked && x_next - x_pub >= max_chunk) {
                noc_async_write_barrier();
                acked = true;
            }
            if (acked) {
                staging[0] = x_next;
                noc_async_write(EOB_L1_STAGING, lim_wptr, 16);
                noc_async_writes_flushed();
                x_pub = x_next;
            }
        } else if (avail == 0) {
            invalidate_l1_cache();
            if (*stop == EOB_STOP_MAGIC) {
                break;
            }
        }
    }
    noc_async_write_barrier();

    res->frames = x_next;
    res->batches = chunks;
    res->max_batch = biggest;
    res->busy_polls = 0;
    res->stalls = full_polls;
    res->t_first = t_first;
    res->t_last = t_last;
    res->bytes = bytes;
    res->drops = *rxq(kRxqPacketDropCnt) - drops0;
    res->error = overflow ? EOB_ERR_OVERFLOW : EOB_ERR_NONE;
    res->done = EOB_DONE_MAGIC;
}
