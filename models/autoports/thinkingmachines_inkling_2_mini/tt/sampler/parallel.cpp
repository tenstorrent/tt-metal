// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "filter.hpp"
#ifndef COMPILE_FOR_TRISC
#include "api/core_local_mem.h"
#endif
#include "../kernels/fabric_worker.h"

namespace ink::sample {
struct Response {
    uint32_t prefix, reserved;
    uint64_t remaining;
};
constexpr uint32_t bins = 256, histogram_bytes = 2048;
inline bool enabled(uint32_t round, uint32_t flags) { return !round || (round <= 4 ? (flags & 1) : (flags & 2)); }
inline uint32_t shift(uint32_t round) { return ((8 - round) & 3) * 8; }

#if defined(TRISC_PACK) && defined(__riscv_vector)
void measure(uint64_t* mass_buffer, const uint32_t* data, uint32_t n, uint32_t peak, const Params& p) {
    auto bits = peak >> 31 ? peak ^ 0x80000000u : ~peak;
    uint32_t scratch[lanes];
    for (uint32_t j = 0; j < n; j += lanes) {
        probabilities(scratch, data + j, param(bits), param(p.reciprocal_temperature));
        for (uint32_t i = 0; i < lanes; ++i) {
            mass_buffer[j + i] = mass(scratch[i]);
        }
    }
}

void build_histogram(
    uint64_t* hist, const uint32_t* data, uint32_t count, const uint64_t* weights, uint32_t round, uint32_t prefix) {
    for (uint32_t b = 0; b < bins; ++b) {
        hist[b] = 0;
    }
    uint32_t s = shift(round), mask = ~(0xffffffffu >> (24 - s));
    for (uint32_t j = 0; j < count; ++j) {
        auto value = key(data[j]);
        if ((value & mask) == prefix) {
            hist[(value >> s) & 255] += round > 4 ? weights[j] : 1;
        }
    }
}
void truncate(uint32_t* data, uint32_t n, const uint64_t* weights, bool weighted, Response result) {
    for (uint32_t j = 0; j < n; ++j) {
        auto value = key(data[j]);
        if (value < result.prefix || (value == result.prefix && !result.remaining)) {
            data[j] = 0xff800000u;
        } else if (value == result.prefix) {
            auto w = weighted ? weights[j] : 1;
            result.remaining = result.remaining > w ? result.remaining - w : 0;
        }
    }
}
#endif
#ifdef COMPILE_FOR_BRISC
struct Cutoff {
    uint32_t prefix = 0;
    uint64_t remaining = 0;
    void combine(
        uint32_t round,
        uint32_t n,
        const volatile uint64_t* input,
        uint64_t* hist,
        Response* replies,
        const uint32_t k,
        const uint32_t p) {
        if (!round) {
            uint32_t maximum = 0;
            for (uint32_t c = 0; c < n; ++c) {
                uint32_t value = input[c * bins];
                if (value > maximum) {
                    maximum = value;
                }
            }
            for (uint32_t c = 0; c < n; ++c) {
                replies[c].prefix = maximum;
            }
            return;
        }
        for (uint32_t b = 0; b < bins; ++b) {
            hist[b] = 0;
        }
        for (uint32_t c = 0; c < n; ++c) {
            for (uint32_t b = 0; b < bins; ++b) {
                hist[b] += input[c * bins + b];
            }
        }
        if (round == 1 || round == 5) {
            prefix = 0;
            if (round == 1) {
                remaining = k;
            } else {
                uint64_t total = 0;
                for (uint32_t b = 0; b < bins; ++b) {
                    total += hist[b];
                }
                remaining = cumulative(total, p);
            }
        }
        int b = 255;
        for (; b > 0 && remaining > hist[b]; --b) {
            remaining -= hist[b];
        }
        prefix |= static_cast<uint32_t>(b) << shift(round);
        // Assign equal values to the earliest token ranges first.
        auto left = remaining;
        for (uint32_t c = 0; c < n; ++c) {
            replies[c] = {prefix, 0, left};
            auto part = input[c * bins + b];
            left = left > part ? left - part : 0;
        }
    }
};

void thresholds(uint32_t i, uint32_t n) {
    const Noc noc;
    DataflowBuffer tx(18), rx(19), mailbox(20), storage(21);
    mailbox.reserve_back(36);
    storage.reserve_back(1);
    auto* hist = reinterpret_cast<uint64_t*>(storage.get_write_ptr());
    auto* replies = reinterpret_cast<Response*>(hist + bins);
    Semaphore<> done(0), ready(1);
    const auto leader = get_arg_val<uint32_t>(12);
    const uint32_t x = leader & 255, y = leader >> 8;
    uint32_t flags = 0, k = 0, p = 0;
    Cutoff state;
    for (uint32_t round = 0; round <= 8; ++round) {
        tx.wait_front(1);
        rx.reserve_back(1);
        if (!round) {
            auto* info = reinterpret_cast<const volatile uint64_t*>(tx.get_read_ptr());
            flags = info[1];
            k = info[2];
            p = info[3];
        }
        if (enabled(round, flags)) {
            noc.async_write(
                tx,
                UnicastEndpoint{},
                round ? histogram_bytes : 32,
                {},
                {.noc_x = x, .noc_y = y, .addr = mailbox.get_write_ptr() + i * histogram_bytes});
            noc.async_write_barrier();
            done.up(noc, x, y, 1);
            noc.async_atomic_barrier();
            if (i == 0) {
                done.wait(n);
                done.set(0);
                state.combine(
                    round, n, reinterpret_cast<const volatile uint64_t*>(mailbox.get_write_ptr()), hist, replies, k, p);
                for (uint32_t c = 0; c < n; ++c) {
                    auto dst = get_arg_val<uint32_t>(12 + c);
                    noc.async_write(
                        CoreLocalMem<uint32_t>(reinterpret_cast<uint32_t>(replies + c)),
                        UnicastEndpoint{},
                        16,
                        {},
                        {.noc_x = dst & 255, .noc_y = dst >> 8, .addr = rx.get_write_ptr()});
                }
                noc.async_write_barrier();
                for (uint32_t c = 0; c < n; ++c) {
                    auto dst = get_arg_val<uint32_t>(12 + c);
                    ready.up(noc, dst & 255, dst >> 8, 1);
                }
                noc.async_atomic_barrier();
            }
            ready.wait(1);
            ready.set(0);
        }
        tx.pop_front(1);
        rx.push_back(1);
    }
}
#endif
}  // namespace ink::sample

void kernel_main() {
    using namespace ink::sample;
    const uint32_t i = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t rank = get_arg_val<uint32_t>(9);
#ifdef INKLING_SAMPLER_ROWS
    // B2 repeats each row on two ranks. Repeated votes have the same
    // global ID and Philox key, so reducing by max preserves the draw.
    constexpr uint32_t group = INKLING_SAMPLER_GROUP;
    constexpr uint32_t stride = INKLING_SAMPLER_STRIDE;
    const uint32_t index = i % group;
    const uint32_t row = (rank * (parts / group) + i / group) % INKLING_SAMPLER_ROWS;
#else
    const uint32_t group = rows == 1 ? 72 : 18;
    const uint32_t index = i % group;
    const uint32_t row = rows == 1 ? 0 : rank * 4 + i / group;
    const uint32_t stride = rows == 1 ? 2816 : 11136;
#endif
    const uint32_t offset = stride * index;
    const uint32_t count = index + 1 == group ? local * 4 - offset : stride;
#ifdef COMPILE_FOR_TRISC
    DataflowBuffer x(0), meta(1), weights(6), tx(18), rx(19), winners(16);
    meta.wait_front(1);
    x.wait_front(11);
    weights.reserve_back(22);
    const uint32_t addr = x.get_tile_address(0);
    const uint32_t controls = meta.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto data = reinterpret_cast<uint32_t*>(addr);
    auto masses = reinterpret_cast<uint64_t*>(weights.get_write_ptr() << 4);
    auto m = reinterpret_cast<const Meta*>(controls);
    auto p = m->params[row];
    auto pos = m->positions[row];
    bool sample = pos >= 0 && p.temperature && p.k != 1;
    uint32_t flags = sample ? ((p.k < vocab ? 1 : 0) | (p.p < 0x3f800000u ? 2 : 0)) : 0;
    uint32_t peak = 0, prefix = 0;
    for (unsigned j = 0; j < count; ++j) {
        if (offset + j >= vocab) {
            data[j] = 0xff800000u;
        }
        uint32_t value = key(data[j]);
        if (value > peak) {
            peak = value;
        }
    }
#endif
    for (uint32_t round = 0; round <= 8; ++round) {
        tx.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        auto* hist = reinterpret_cast<uint64_t*>(tx.get_write_ptr() << 4);
        if (round == 0) {
            hist[0] = peak;
            hist[1] = flags;
            hist[2] = p.k;
            hist[3] = p.p;
        } else if (enabled(round, flags)) {
            if (round == 5) {
                measure(masses, data, count, peak, p);
            }
            if (round == 1 || round == 5) {
                prefix = 0;
            }
            build_histogram(hist, data, count, masses, round, prefix);
        }
#endif
        tx.push_back(1);
        rx.wait_front(1);
        auto response = rx.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        if (enabled(round, flags)) {
            auto result = *reinterpret_cast<const Response*>(response);
            if (!round) {
                peak = result.prefix;
            }
            prefix = result.prefix;
            if (round == 4 || round == 8) {
                truncate(data, count, masses, round == 8, result);
            }
        }
#endif
        rx.pop_front(1);
    }
    winners.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    const auto out = winners.get_write_ptr() << 4;
    for (unsigned r = 0; r < rows; ++r) {
        *reinterpret_cast<Winner*>(out + r * 128) = Winner{0, inactive};
    }
    *reinterpret_cast<Winner*>(out + row * 128) = race(reinterpret_cast<const float*>(data), offset, count, p, pos);
#endif
    winners.push_back(1);
    x.pop_front(11);
    meta.pop_front(1);
#elif defined(COMPILE_FOR_BRISC)
    thresholds(index, group);
    ink::fabric_writer(6);
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(5));
    const Noc noc;
    DataflowBuffer all(4);
    all.wait_front(4);
    for (uint32_t dest = 0; dest < 4; ++dest) {
        noc.async_write(all, out, rows * 128, {.offset_bytes = dest * 4096}, {.page_id = dest * parts + i});
    }
    noc.async_write_barrier();
    all.pop_front(4);
#else
    const Noc noc;
    constexpr auto xa = TensorAccessorArgs<0>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto pos_arg = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(xa, get_arg_val<uint32_t>(2));
    const auto params = TensorAccessor(pa, get_arg_val<uint32_t>(3));
    const auto positions = TensorAccessor(pos_arg, get_arg_val<uint32_t>(4));
    metadata(params, positions);
    DataflowBuffer x(0);
    x.reserve_back(11);
    noc.async_read(logits, x, count * 4, {.page_id = row, .offset_bytes = offset * 4}, {});
    noc.async_read_barrier();
    x.push_back(11);
    ink::fabric_reader(6, 0);
#endif
}
