// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "timeline.hpp"
#include "schedule.hpp"

constexpr uint32_t shared = 0, gate = 1, latent = 2, expert = 3;
constexpr uint32_t role = get_compile_time_arg_val(0);
template <uint32_t cb, uint32_t tiles, uint32_t bytes>
void pull(uint64_t src) {
    constexpr uint32_t packet = bytes == 2048 ? 4 * 2048 : expert_packet;
    cb_reserve_back(cb, tiles);
    const uint32_t dest = get_write_ptr(cb);
    uint32_t vc = (get_arg_val<uint32_t>(0) + get_arg_val<uint32_t>(1) + role) & 3;
    for (uint32_t offset = 0; offset < tiles * bytes; offset += packet) {
        if constexpr (rotate_vc) {
            noc_async_read_one_packet(src + offset, dest + offset, packet, noc_index, vc);
        } else {
            noc_async_read_one_packet(src + offset, dest + offset, packet);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb, tiles);
}

void kernel_main() {
#ifdef NEMO_NEXT_INPUT
    static_assert(role == shared);
    const auto now = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const auto begin = now();
#endif
    Timeline<28, role> tape;
    tape.mark(0);
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t offset = get_arg_val<uint32_t>(1);
    const uint32_t w = get_arg_val<uint32_t>(2);
#ifdef NEMO_WEIGHT_VC
    // Dedicated NoC fast reads reuse the VC field, even across programs.
    // Each subsequent ordinary packet still supplies its source and size.
    constexpr uint32_t mode = NEMO_WEIGHT_VC;
    constexpr uint32_t shift = role == latent ? (mode - 2) % 4 : role == gate ? 2 : 0;
    const uint32_t vc = mode == 1 ? 1 : (offset + shift + (mode < 6 ? bank : 0)) & 3;
    noc_async_read_one_packet_set_state<true>(
        get_noc_addr_from_bank_id<true>(bank, role == expert ? get_arg_val<uint32_t>(7) : w), expert_packet, vc);
#endif
#ifdef NEMO_PRIOR_INPUT
    if constexpr (role == shared) {
#else
    if constexpr (role != expert) {
#endif
        constexpr uint32_t count = role == shared ? 264 : 96;
        uint64_t src = get_noc_addr_from_bank_id<true>(bank, w) + offset * count * 2048;
        if constexpr ((role == shared && shared_on_input) || (role == latent && latent_on_input)) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
        }
#ifndef NEMO_PRIOR_INPUT
        if constexpr (role == shared && gate_before_shared) {
            if (!(eager_shared & (1u << offset))) {
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
            }
        }
#endif
#ifdef NEMO_SHARED_W1_BFP
        if constexpr (role == shared) {
            const uint64_t w1 = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(3));
            pull<1, 96, 1088>(w1 + offset * 96 * 1088);
        } else
#endif
        {
#ifdef NEMO_AHEAD
            static_assert(role == gate || role == latent);
            cb_reserve_back(8, NEMO_AHEAD);
            cb_push_back(8, NEMO_AHEAD);
            pull<1, 96 - NEMO_AHEAD, 2048>(src + NEMO_AHEAD * 2048);
#else
            pull<1, 96, 2048>(src);
#endif
        }
        if constexpr (role == gate && gate_before_shared) {
            for (uint32_t j = 0; j < 2; ++j) {
                if (eager_shared & (1u << (2 * offset + j))) {
                    continue;
                }
                const auto xy = get_arg_val<uint32_t>(7 + j);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(5)), 1);
            }
            noc_async_atomic_barrier();
        }
        tape.mark(1);
        if constexpr (role == shared) {
            for (uint32_t i = 0; i < 3; ++i) {
                pull<3, 32, 2048>(src + (96 + 32 * i) * 2048);
                tape.mark(2);
            }
            for (uint32_t i = 0; i < 3; ++i) {
                pull<5, 24, 2048>(src + (192 + 24 * i) * 2048);
                tape.mark(3);
            }
        }
    }
    if constexpr (role == expert || role == latent) {
        constexpr uint32_t kt = role == expert ? 24 : 32;
        constexpr uint32_t n = role == expert ? 4 : 3;
#ifndef NEMO_PRIOR_INPUT
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
#endif
        tape.mark(2);
        cb_reserve_back(6, 1);
        noc_async_read(
            get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6)),
            get_write_ptr(6),
            split_decision ? 64 : 128);
#ifndef NEMO_PRIOR_INPUT
        if constexpr (decision_tree == 2 || (decision_tree == 3 && role == expert)) {
            if (offset == 0) {
                constexpr uint32_t peers = decision_tree == 3 ? 6 : (role == expert ? 3 : 2);
                for (uint32_t i = 0; i < peers; ++i) {
                    auto xy = get_arg_val<uint32_t>(15 + i);
                    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(3)), 1);
                }
                noc_async_atomic_barrier();
            }
        }
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
        tape.mark(3);
        constexpr uint32_t weights = role == expert ? 1 : 3;
        auto address = [&](uint32_t i) {
            const uint32_t id = ids[i];
            auto base = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(7 + id / 64));
#ifdef NEMO_SPLIT_EXPERT
            return base + 96 * (id % 64) * 896;
#else
            return base + (n * (id % 64) + offset) * kt * 1088;
#endif
        };
        constexpr uint32_t ahead = role == expert ? up_ahead : down_ahead;
#ifdef NEMO_SPLIT_EXPERT
        // Split across separate queues so each operand is contiguous.
        // A single tag protects both components of one selected expert.
        cb_reserve_back(weights, 10 * kt);
        cb_reserve_back(10, 10 * kt);
        const auto high = get_write_ptr(weights);
        const auto low = get_write_ptr(10);
        constexpr auto packet = expert_packet / 1088;
        if constexpr (ahead) {
            reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        }
        auto tag = [](uint32_t i) { return 1 + (i & 3); };
        for (uint32_t i = 0; i < 10 + ahead; ++i) {
            if (i < 10) {
                const auto src = address(i);
                if constexpr (ahead) {
                    noc_async_read_set_trid(tag(i));
                }
                for (uint32_t j = 0; j < kt; j += packet) {
                    noc_async_read_one_packet(src + (offset * kt + j) * 576, high + (i * kt + j) * 576, packet * 576);
                }
                for (uint32_t j = 0; j < kt; j += packet) {
                    noc_async_read_one_packet(
                        src + 96 * 576 + (offset * kt + j) * 320, low + (i * kt + j) * 320, packet * 320);
                }
            }
            if (i >= ahead) {
                if constexpr (ahead) {
                    noc_async_read_barrier_with_trid(tag(i - ahead));
                } else {
                    noc_async_read_barrier();
                }
                cb_push_back(weights, kt);
                cb_push_back(10, kt);
                tape.mark(4 + i - ahead);
            }
        }
        if constexpr (ahead) {
            noc_async_read_set_trid(0);
            noc_async_read_barrier();
        }
#else
        if constexpr (ahead == 0) {
            for (uint32_t i = 0; i < 10; ++i) {
                pull<weights, kt, 1088>(address(i));
                tape.mark(4 + i);
            }
        } else {
            // The CB has exactly ten stripes and is unused at launch.
            // Reserve it once. Publish in order, before tag reuse.
            constexpr uint32_t bytes = kt * 1088;
            static_assert(bytes % expert_packet == 0);
            cb_reserve_back(weights, 10 * kt);
            const uint32_t begin = get_write_ptr(weights);
            reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
            auto tag = [](uint32_t i) { return 1 + (i & 3); };
            for (uint32_t i = 0; i < 10 + ahead; ++i) {
                if (i < 10) {
                    const auto src = address(i);
                    const uint32_t dst = begin + i * bytes;
                    noc_async_read_set_trid(tag(i));
                    for (uint32_t off = 0; off < bytes; off += expert_packet) {
                        noc_async_read_one_packet(src + off, dst + off, expert_packet);
                    }
                }
                if (i >= ahead) {
                    noc_async_read_barrier_with_trid(tag(i - ahead));
                    cb_push_back(weights, kt);
                    tape.mark(4 + i - ahead);
                }
            }
            noc_async_read_set_trid(0);
            noc_async_read_barrier();
        }
#endif
    }
#ifdef NEMO_NEXT_INPUT
    // Up to 6 BF16 or 12 BFP8_B chunks stay here until the next
    // program reads them. The delay only shapes DRAM traffic.
    const uint32_t dst = get_arg_val<uint32_t>(7);
    const auto stripe = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(8));
    uint32_t j = get_arg_val<uint32_t>(9);
    const bool high = get_arg_val<uint32_t>(10);
    const uint32_t delay = get_arg_val<uint32_t>(11);
    const uint32_t bytes = 12 * (high ? 2048 : 1088);
    const uint32_t packet = high ? bytes / 2 : bytes;
    constexpr uint32_t packets = 2 * NEMO_NEXT_INPUT;
    static_assert(packets * 12 * 1088 <= 80 * 2048);
    while (now() - begin < delay) {
    }
    for (uint32_t k = 0; k < packets; ++k) {
        uint32_t p = high ? k % 2 : 0;
        noc_async_read_one_packet(stripe + j * bytes + p * packet, dst + k * packet, packet, noc_index, offset);
        if (!high || p) {
            j = j == 39 ? 0 : j + 1;
        }
    }
    noc_async_read_barrier();
#endif
    tape.mark(15);
    tape.finish(
        get_arg_val<uint32_t>(4),
        get_arg_val<uint32_t>(5),
        bank * (role == gate     ? 2
                : role == latent ? 3
                                 : 4) +
            offset);
}
