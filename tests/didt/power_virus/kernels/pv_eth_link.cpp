// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Power-virus Ethernet link kernel (active ERISC0). The same kernel runs on
// both ends of every link that is up; each side sends
// payloads to its peer until the host sets the STOP word in this core's L1, and
// acks every payload it receives, so SerDes TX and RX toggle in both
// directions. Flow control and handshake follow the ethernet ubench kernels
// (tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/erisc/
//  ethernet_write_worker_latency_ubench_common.hpp).
//
// When STOP is seen a side stops sending and sends a FIN carrying its sent
// count. Both sides keep acking until the peer's
// FIN has arrived, all of the peer's payloads are received and all of their own
// payloads are acked. ETH packets are delivered in order, so FIN arrives after
// the last payload.
//
// Throttle: see pv_common.hpp. Partial load uses rate mode (one payload every
// a ticks); burst counts payloads. Incoming payloads are still acked while idle.
//
// L1 layout from runtime arg l1_base (unreserved ETH L1), see pv_common.hpp:
//   [0, 16)   handshake word (written by peer)
//   [32, 48)  FIN word (written by peer): [magic, peer_sent_lo, peer_sent_hi, 0]
//   [48, 64)  FIN staging (sent to the peer's FIN word)
//   [64, 80)  STOP word (written by the host)
//   [80, 144) timing + determinism record staging, persisted to DRAM at the end
//   [192, ...) region A: num_slots × (xfer_bytes + 16 B sync)
//   [...]     region B: same size
// Role 0 sends from region A and receives into region B; role 1 is mirrored,
// so a payload sent from slot i lands in the peer's receive slot i.
//
// Compile-time args:
//   0: num_slots     – ring depth per direction (power of two)
//   1: xfer_bytes    – payload bytes per message (multiple of 16)
//   2: startup_delay_ticks – optional wall-clock delay before the handshake
//   3: mode          – pv::kMode*
//   4: a
//   5: b
//   6: duty_period   – 0 = no duty cycle
//   7: duty_active
//   8: check_det     – 1 = periodic RX check + full RX/TX verification on exit
//
// Runtime args:
//   0: l1_base
//   1: role          – 0 or 1 (opposite on the peer)
//   2: dram_timing_bank_id
//   3: dram_timing_addr – DRAM address (in bank) for the 64 B timing+err record
//
// Timing+err record:
//   [elapsed_lo, elapsed_hi, sent_lo, sent_hi, received_lo, received_hi,
//    mismatches, checks_lo, first_iter, first_word, first_expected, first_actual, checks_hi, 0, 0, 0]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "internal/ethernet/dataflow_api.h"
#include "internal/ethernet/tt_eth_api.h"
#include "risc_common.h"
#include "pv_common.hpp"

namespace {

struct slot_sync_t {
    volatile uint32_t bytes_sent;
    volatile uint32_t receiver_ack;
    volatile uint32_t reserved_0;
    volatile uint32_t reserved_1;
};
static_assert(sizeof(slot_sync_t) == 16);

constexpr uint32_t kHeaderBytes = pv::kEthHeaderBytes;
constexpr uint32_t kStopCheckInterval = 256;
constexpr uint32_t kRoutingInterval = 4096;
constexpr uint32_t kFinMagic = 0xF1F1F1F1u;
constexpr uint32_t kEthCheckEvery = 509;  // prime (coprime to power-of-two num_slots), <2% BW overhead

constexpr uint32_t num_slots = get_compile_time_arg_val(0);
constexpr uint32_t xfer_bytes = get_compile_time_arg_val(1);
constexpr uint32_t startup_delay_ticks = get_compile_time_arg_val(2);
constexpr uint32_t mode = get_compile_time_arg_val(3);
constexpr uint32_t throttle_a = get_compile_time_arg_val(4);
constexpr uint32_t throttle_b = get_compile_time_arg_val(5);
using T = pv::Throttle<
    mode,
    throttle_a,
    throttle_b,
    get_compile_time_arg_val(6),   // duty_period
    get_compile_time_arg_val(7)>;  // duty_active
constexpr bool check_det = get_compile_time_arg_val(8) != 0;
constexpr uint32_t xfer_words = xfer_bytes / sizeof(uint32_t);
constexpr uint32_t kEthSliceWords = xfer_words < 32 ? xfer_words : 32;
constexpr uint32_t slot_stride = xfer_bytes + sizeof(slot_sync_t);
static_assert((num_slots & (num_slots - 1)) == 0 && num_slots >= 2, "num_slots must be a power of two >= 2");
static_assert(xfer_bytes % 16 == 0 && (xfer_words & (xfer_words - 1)) == 0, "xfer_bytes must be pow2 >= 16");

FORCE_INLINE uint32_t next(uint32_t p) { return (p + 1) & (num_slots - 1); }

// Only the low wall-clock word is read: if another ERISC kernel runs, its
// interleaved reads of the latched 64-bit clock could pair a stale high word.
FORCE_INLINE uint32_t wall_clock_l() { return eth_risc_reg_read(ETH_RISC_WALL_CLOCK_0); }

FORCE_INLINE volatile slot_sync_t* sync_of(uint32_t slot_addr) {
    return reinterpret_cast<volatile slot_sync_t*>(slot_addr + xfer_bytes);
}

}  // namespace

void kernel_main() {
    const uint32_t l1_base = get_arg_val<uint32_t>(0);
    const uint32_t role = get_arg_val<uint32_t>(1);
    const uint32_t dram_timing_bank_id = get_arg_val<uint32_t>(2);
    const uint32_t dram_timing_addr = get_arg_val<uint32_t>(3);

    const uint32_t handshake_addr = l1_base + pv::kEthHandshake;
    volatile tt_l1_ptr uint32_t* timing = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_base + pv::kEthTiming);
    const uint32_t fin_addr = l1_base + pv::kEthFinIn;
    volatile tt_l1_ptr uint32_t* fin_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fin_addr);
    volatile tt_l1_ptr uint32_t* fin_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_base + pv::kEthFinOut);
    volatile tt_l1_ptr uint32_t* stop = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_base + pv::kEthStop);
    const uint32_t region_a = l1_base + kHeaderBytes;
    const uint32_t region_b = region_a + num_slots * slot_stride;
    const uint32_t tx_base = role == 0 ? region_a : region_b;
    const uint32_t rx_base = role == 0 ? region_b : region_a;

    // TX slots start "busy" (bytes_sent != 0) until the peer acks by zeroing it;
    // a fresh slot is free, so mark them all acked (0). RX slots start empty.
    for (uint32_t i = 0; i < num_slots; i++) {
        const uint32_t tx_slot = tx_base + i * slot_stride;
        const uint32_t rx_slot = rx_base + i * slot_stride;
        volatile tt_l1_ptr uint32_t* tx_payload = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tx_slot);
        volatile tt_l1_ptr uint32_t* rx_payload = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx_slot);
        for (uint32_t w = 0; w < xfer_words; w++) {
            // Alternating bit-toggling pattern varies by slot and word index.
            tx_payload[w] = pv::eth_expected_word(i, w);
            if constexpr (check_det) {
                rx_payload[w] = pv::kSentinel;
            }
        }
        sync_of(tx_slot)->bytes_sent = 0;
        sync_of(rx_slot)->bytes_sent = 0;
    }
    // The peer only sends FIN after the handshake, so clearing it here is safe.
    for (uint32_t w = 0; w < 4; w++) {
        fin_in[w] = 0;
        fin_out[w] = 0;
    }

    if constexpr (startup_delay_ticks != 0) {
        eth_wait_cycles(startup_delay_ticks);
    }

    // Handshake (also runs base-FW routing while waiting).
    if (role == 0) {
        eth_send_bytes(handshake_addr, handshake_addr, 16);
        eth_wait_for_receiver_done();
    } else {
        eth_wait_for_bytes(16);
        eth_receiver_channel_done(0);
    }

    uint32_t prev_clk = wall_clock_l();
    uint64_t elapsed = 0;  // ticks since the handshake

    uint32_t tx_wr = 0;  // next TX slot to send
    uint32_t tx_rd = 0;  // oldest TX slot awaiting ack
    uint32_t tx_inflight = 0;
    uint64_t sent = 0;
    uint32_t rx_rd = 0;  // next RX slot expected
    uint64_t received = 0;

    bool sending = true;  // own send window still open
    bool fin_sent = false;
    uint32_t burst_left = throttle_a;
    bool idling = false;
    uint64_t idle_end = 0;
    uint64_t next_send = 0;  // rate mode: elapsed tick of the next payload
    uint32_t iter = 0;
    uint32_t stop_check = 0;
    uint32_t rx_check_countdown = 0;
    uint32_t rx_check_off = 0;
    uint32_t poisoned_mask = 0;
    pv::ErrTracker err;

    while (true) {
        const uint32_t now = wall_clock_l();
        elapsed += now - prev_clk;
        prev_clk = now;

        // --- host stop: announce FIN once the TX queue is free ---
        if (sending && ++stop_check == kStopCheckInterval) {
            stop_check = 0;
            invalidate_l1_cache();
            if (*stop != 0) {
                sending = false;
            }
        }
        if (!sending && !fin_sent && !eth_txq_is_busy()) {
            fin_out[0] = kFinMagic;
            fin_out[1] = static_cast<uint32_t>(sent);
            fin_out[2] = static_cast<uint32_t>(sent >> 32);
            fin_out[3] = 0;
            eth_send_bytes_over_channel_payload_only_unsafe_one_packet(
                reinterpret_cast<uint32_t>(fin_out), fin_addr, 16);
            fin_sent = true;
        }

        // --- TX: send next payload if a slot is free and we are not idling ---
        if (idling && elapsed >= idle_end) {
            idling = false;
            burst_left = throttle_a;
        }
        bool open = true;
        if constexpr (T::kGated) {
            open = T::open(now);
        }
        if constexpr (mode == pv::kModeRate) {
            open = open && elapsed >= next_send;
        }
        if (sending && open && !idling && tx_inflight < num_slots && !eth_txq_is_busy()) {
            const uint32_t slot = tx_base + tx_wr * slot_stride;
            sync_of(slot)->bytes_sent = xfer_bytes;
            eth_send_bytes_over_channel_payload_only_unsafe_one_packet(slot, slot, slot_stride);
            tx_wr = next(tx_wr);
            tx_inflight++;
            sent++;
            if constexpr (mode == pv::kModeBurst) {
                if (--burst_left == 0) {
                    idling = true;
                    idle_end = elapsed + T::pause_after(0);
                }
            } else if constexpr (mode == pv::kModeRate) {
                // Catch up after a stall, but by at most kRateMaxCatchUp payloads.
                constexpr uint64_t catch_up = static_cast<uint64_t>(pv::kRateMaxCatchUp) * throttle_a;
                const uint64_t floor = elapsed > catch_up ? elapsed - catch_up : 0;
                next_send = (next_send > floor ? next_send : floor) + throttle_a;
            }
        }

        // --- TX: retire acked slots (peer zeroes bytes_sent) ---
        if (tx_inflight != 0) {
            invalidate_l1_cache();
            if (sync_of(tx_base + tx_rd * slot_stride)->bytes_sent == 0) {
                tx_rd = next(tx_rd);
                tx_inflight--;
            }
        }

        // --- RX: ack incoming payload by zeroing its sync word on the peer ---
        invalidate_l1_cache();
        volatile slot_sync_t* rx_sync = sync_of(rx_base + rx_rd * slot_stride);
        if (rx_sync->bytes_sent != 0 && !eth_txq_is_busy()) {
            if constexpr (check_det) {
                const bool was_poisoned = ((poisoned_mask >> rx_rd) & 1u) != 0;
                const bool hit_interval = (++rx_check_countdown == kEthCheckEvery);
                if (hit_interval || was_poisoned) {
                    if (hit_interval) {
                        rx_check_countdown = 0;
                    }
                    invalidate_l1_cache();
                    volatile tt_l1_ptr uint32_t* rx_payload =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx_base + rx_rd * slot_stride);
                    if (was_poisoned) {
                        const uint32_t act0 = rx_payload[0];
                        const uint32_t exp0 = pv::eth_expected_word(rx_rd, 0);
                        if (__builtin_expect(act0 != exp0, 0)) {
                            err.record_mismatch(static_cast<uint32_t>(received), rx_rd * xfer_words, exp0, act0);
                        }
                        poisoned_mask &= ~(1u << rx_rd);
                    }
                    uint32_t diff = 0;
                    for (uint32_t w = 0; w < kEthSliceWords; w += 4) {
                        diff |= rx_payload[rx_check_off + w] ^ pv::eth_expected_word(rx_rd, rx_check_off + w);
                        diff |= rx_payload[rx_check_off + w + 1] ^ pv::eth_expected_word(rx_rd, rx_check_off + w + 1);
                        diff |= rx_payload[rx_check_off + w + 2] ^ pv::eth_expected_word(rx_rd, rx_check_off + w + 2);
                        diff |= rx_payload[rx_check_off + w + 3] ^ pv::eth_expected_word(rx_rd, rx_check_off + w + 3);
                    }
                    err.checks++;
                    if (__builtin_expect(diff != 0, 0)) {
                        for (uint32_t w = 0; w < kEthSliceWords; w++) {
                            const uint32_t idx = rx_check_off + w;
                            const uint32_t act = rx_payload[idx];
                            const uint32_t exp = pv::eth_expected_word(rx_rd, idx);
                            if (act != exp) {
                                err.record_mismatch(static_cast<uint32_t>(received), rx_rd * xfer_words + idx, exp, act);
                            }
                        }
                    }
                    rx_check_off = (rx_check_off + kEthSliceWords) & (xfer_words - 1);
                    if (hit_interval) {
                        rx_payload[0] = pv::kSentinel;
                        asm volatile("fence" ::: "memory");
                        poisoned_mask |= (1u << rx_rd);
                    }
                }
            }
            rx_sync->bytes_sent = 0;
            const uint32_t sync_addr = reinterpret_cast<uint32_t>(rx_sync);
            eth_send_bytes_over_channel_payload_only_unsafe_one_packet(sync_addr, sync_addr, sizeof(slot_sync_t));
            rx_rd = next(rx_rd);
            received++;
        }

        // --- done: own FIN out, own payloads all acked, peer finished and drained ---
        if (fin_sent && tx_inflight == 0 && fin_in[0] == kFinMagic) {
            const uint64_t peer_sent = (static_cast<uint64_t>(fin_in[2]) << 32) | fin_in[1];
            if (received == peer_sent) {
                break;
            }
        }

        if (++iter == kRoutingInterval) {
            iter = 0;
            run_routing();
        }
    }

    // Let the final ack leave the TX queue before reusing L1 / exiting.
    while (eth_txq_is_busy()) {
    }

    if constexpr (check_det) {
        invalidate_l1_cache();
        // Full end-of-run check of every received RX slot and every TX slot.
        const uint32_t filled_slots = received < num_slots ? static_cast<uint32_t>(received) : num_slots;
        for (uint32_t s = 0; s < filled_slots; s++) {
            volatile tt_l1_ptr uint32_t* rx_payload =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx_base + s * slot_stride);
            const uint32_t w_start = ((poisoned_mask >> s) & 1u) ? 1u : 0u;
            for (uint32_t w = w_start; w < xfer_words; w++) {
                const uint32_t act = rx_payload[w];
                const uint32_t exp = pv::eth_expected_word(s, w);
                if (act != exp) {
                    err.record_mismatch(static_cast<uint32_t>(received), s * xfer_words + w, exp, act);
                }
            }
            err.checks++;
        }
        for (uint32_t s = 0; s < num_slots; s++) {
            volatile tt_l1_ptr uint32_t* tx_payload =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tx_base + s * slot_stride);
            for (uint32_t w = 0; w < xfer_words; w++) {
                const uint32_t act = tx_payload[w];
                const uint32_t exp = pv::eth_expected_word(s, w);
                if (act != exp) {
                    err.record_mismatch(0xFFFFFFFFu, s * xfer_words + w, exp, act);
                }
            }
        }
    }

    // Persist timing + error record in DRAM; active-ETH L1 is reclaimed on exit.
    for (uint32_t w = 0; w < pv::kEthTimingBytes / sizeof(uint32_t); w++) {
        timing[w] = 0;
    }
    timing[0] = static_cast<uint32_t>(elapsed);
    timing[1] = static_cast<uint32_t>(elapsed >> 32);
    timing[2] = static_cast<uint32_t>(sent);
    timing[3] = static_cast<uint32_t>(sent >> 32);
    timing[4] = static_cast<uint32_t>(received);
    timing[5] = static_cast<uint32_t>(received >> 32);
    err.store(timing + 6);
    const uint64_t dst = get_noc_addr_from_bank_id<true>(dram_timing_bank_id, dram_timing_addr);
    noc_async_write(reinterpret_cast<uint32_t>(timing), dst, pv::kEthTimingBytes);
    eth_noc_async_write_barrier();
}
