// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "lanes.hpp"
#include "markers.hpp"

namespace {
void clear_tiles(uint32_t base, uint32_t size) {
    for (uint32_t i = 0; i < size; i += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), base + i, MEM_ZEROS_SIZE);
    }
}
}  // namespace

#include "half_word.hpp"

void kernel_main() {
    Markers stamps;
    stamps.mark(0);
    const uint32_t rows = get_arg_val<uint32_t>(8);
    constexpr auto params_args = TensorAccessorArgs<1>();
    constexpr auto hist_args = TensorAccessorArgs<params_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto params = TensorAccessor(params_args, get_arg_val<uint32_t>(1), 5984);
    const auto hist = TensorAccessor(hist_args, get_arg_val<uint32_t>(2), 4224);
    const auto states = TensorAccessor(state_args, get_arg_val<uint32_t>(3), 4096);
    uint32_t head = get_arg_val<uint32_t>(0);
#ifdef NEMO_STATE_VC
    // Dedicated fast reads inherit the last VC in this command buffer.
    // Select it before metadata or parameters issue. No transfer here.
    constexpr uint32_t mode = NEMO_STATE_VC;
    const uint32_t row_pair = get_arg_val<uint32_t>(7) / 2;
    const uint32_t vc = mode < 4 ? mode : ((mode == 4 ? 6 * row_pair : row_pair) + head) % 4;
    noc_async_read_one_packet_set_state<true>(states.get_noc_addr(0), 4096, vc);
#endif
#ifndef NEMO_LOCAL_INPUT
    auto projected = get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(4));
#endif
    auto load_state = [&](Lane owner, uint32_t dest) {
        if (owner.position <= 0) {
            clear_tiles(dest, 8 * 4096);
            return;
        }
        for (uint32_t i = 0; i < 8; ++i) {
#ifdef NEMO_ROTATE_STATE
            // The eight interleaved pages cover each bank once. Preserve the
            // order in local memory while spreading the initial requests.
            const uint32_t tile = (i + owner.id) % 8;
#else
            const uint32_t tile = i;
#endif
            noc_async_read(states.get_noc_addr(owner.id * 8 + tile), dest + tile * 4096, 4096);
        }
    };
#ifdef NEMO_EARLY_STATE
    // The two lanes have private storage throughout this B16 invocation.
    // The first parameter barrier retires these requests too.
    load_lanes<40, 9>();
    cb_reserve_back(27, 16);
    for (uint32_t u = 0; u < 2; ++u) {
        const uint32_t item = head_item(get_arg_val<uint32_t>(7), head, u);
        load_state(lane_for<40>(item / 6, item % 6), get_write_ptr(27) + u * 8 * 4096);
    }
#endif
    cb_reserve_back(20, 3);  // Parameter staging, private to this RISC
    uint32_t base = get_write_ptr(20);
    cb_reserve_back(21, 4);
    uint32_t taps = get_write_ptr(21);
    cb_reserve_back(36, 1);
    uint32_t scale = get_write_ptr(36);
    noc_async_read(params.get_noc_addr(head_item(0, head, 0) % 6), base, 5984);
    clear_tiles(taps, 8192);
    clear_tiles(scale, 2048);
    noc_async_read_barrier();
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read(get_noc_addr(base + 1408 * t), taps + 2048 * t, 1408);
    }
    auto ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale);
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t i = 0; i < 8; ++i) {
            ones[face * 128 + i] = 0x3f803f80;
        }
    }
    cb_push_back(36, 1);
    // Gate has no temporal filtering. Apply its SiLU together with q,k,v.
    auto gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(taps + 3 * 2048 + 708 * 2);
    for (uint32_t i = 0; i < 32; ++i) {
#ifdef NEMO_GDP_HALF
        gate[i] = 0x78007800;  // Same 2^15 scale as the three temporal filters.
#else
        gate[i] = 0x3f803f80;
#endif
    }
    noc_async_read_barrier();
    cb_push_back(21, 4);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    auto w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
#ifndef NEMO_EARLY_STATE
    load_lanes<40, 9>();
#endif
    for (uint32_t u = 0; u < rows; ++u) {
        uint32_t item = head_item(get_arg_val<uint32_t>(7), head, u);
        const auto lane = lane_for<40>(item / 6, item % 6);
#ifdef NEMO_HEAD_WAVES
        if (u) {
            // The first convolution has released its taps. The second
            // head uses the same gate mask and the same padding.
            cb_reserve_back(21, 4);
            noc_async_read(params.get_noc_addr(item % 6), base, 5984);
            noc_async_read_barrier();
            for (uint32_t t = 0; t < 4; ++t) {
                noc_async_read(get_noc_addr(base + 1408 * t), taps + 2048 * t, 1408);
            }
            noc_async_read_barrier();
            cb_push_back(21, 4);
        }
#endif
#ifdef NEMO_PAIRED_CONV
        if (!u) {
            cb_reserve_back(22, 8);
        }
#elif defined(NEMO_EARLY_QK)
        cb_reserve_back(22, 5);
#else
        cb_reserve_back(22, 4);
#endif
#ifdef NEMO_PIPELINED
        // A second user can reuse the history and state slots as soon as
        // convolution finishes. The vectors are still in use by the solve.
        if (!u) {
#endif
            cb_reserve_back(24, 10);
            cb_reserve_back(39, 10);
#ifdef NEMO_BOTH_GATES
            cb_reserve_back(25, 12);
#ifndef NEMO_EARLY_STATE
            cb_reserve_back(27, 16);
#endif
#else
            cb_reserve_back(25, 6);
#endif
#ifdef NEMO_PIPELINED
        }
#endif
#ifndef NEMO_BOTH_GATES
        cb_reserve_back(27, 8);
#endif
        uint32_t src = get_write_ptr(22);
#ifdef NEMO_PAIRED_CONV
        // Both four-tile windows wrap CB22 in the first iteration.
        src += u * 8192;
#endif
        uint32_t vec = get_write_ptr(24);
#ifdef NEMO_PAIRED_SOLVE
        vec += u * 4 * 64;
#endif
        uint32_t scalar = get_write_ptr(25);
        auto sc = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scalar);
        if (!u) {
#ifdef NEMO_PAIRED_CONV
            clear_tiles(src, 16384);
#elif defined(NEMO_EARLY_QK)
            clear_tiles(src, 5 * 2048);
#else
            clear_tiles(src, 8192);
#endif
            clear_tiles(scalar, 6 * 2048);
            clear_tiles(vec, 10 * 4096);
            noc_async_read_barrier();
            // All views have single-slot CBs. Reuse these masks across lanes.

            for (uint32_t r = 0; r < 4; ++r) {
                for (uint32_t c = 0; c < r; ++c) {
                    sc[4 * 1024 + r * 16 + c] = 0xbf80;
#ifdef NEMO_PAIRED_SOLVE
                    // Strict lower triangle within each user, zero between users.
                    sc[4 * 1024 + (4 + r) * 16 + 4 + c] = 0xbf80;
#endif
                }
            }
            for (uint32_t r = 0; r < 3; ++r) {
                for (uint32_t c = 0; c < 16; ++c) {
                    sc[5 * 1024 + r * 16 + c] = 0x3f80;
                    sc[5 * 1024 + 256 + r * 16 + c] = 0x3f80;
                }
            }
        }
#ifdef NEMO_HEAD_WAVES
        if (u) {
            clear_tiles(src, 8192);
            noc_async_read_barrier();
        }
#endif
#ifndef NEMO_EARLY_STATE
#ifdef NEMO_BOTH_GATES
        if (!u) {
            load_state(lane, get_write_ptr(27));
            load_state(lane_for<40>(item / 6 + 1, head), get_write_ptr(27) + 8 * 4096);
        }
#else
        load_state(lane, get_write_ptr(27));
#endif
#endif
        auto load_history = [&](Lane owner, uint32_t dest) {
            if (owner.position <= 0) {
                clear_tiles(dest, 6144);
            } else {
                for (uint32_t t = 0; t < 3; ++t) {
                    noc_async_read(hist.get_noc_addr(owner.id) + 1408 * t, dest + 2048 * t, 1408);
                }
            }
        };
#ifdef NEMO_PAIRED_CONV
        if (!u) {
            load_history(lane, src);
            load_history(lane_for<40>(item / 6 + 1, head), src + 8192);
        }
#else
        load_history(lane, src);
#endif
        noc_async_read_barrier();
#ifdef NEMO_BOTH_GATES
        if (!u) {
            cb_push_back(27, 16);
        }
#else
        cb_push_back(27, 8);
#endif
#if defined(NEMO_PIPELINED) && !defined(NEMO_PAIRED_SOLVE)
        if (u) {
            cb_reserve_back(24, 10);
            cb_reserve_back(39, 10);
#ifndef NEMO_BOTH_GATES
            cb_reserve_back(25, 6);
#endif
        }
#endif
#ifndef NEMO_HEAD_WAVES
        if (!u)
#endif
        {
            sc[2048] = w[2880];
            sc[3072] = w[2881];
            // Gamma and gate occupy only the output row, the fourth row of each tile.
            for (uint32_t i = 0; i < 64; ++i) {
                uint32_t off = (6 + i / 32) * 4096 + 3 * 64 + (i / 16 % 2) * 1024 + (i % 16) * 4;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vec + off) = uint32_t(w[2816 + i]) << 16;
#ifdef NEMO_PAIRED_SOLVE
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vec + off + 4 * 64) = uint32_t(w[2816 + i]) << 16;
#endif
            }
        }
        stamps.mark(1 + u * 3);
#ifdef NEMO_LOCAL_INPUT
        const auto input = get_noc_addr(get_write_ptr(56) + 2048 * u);
#else
        const auto input = projected + item * 1568;
#endif
        auto publish_gates = [&](uint32_t from, uint32_t to) {
            auto x = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(from);
            auto decode = [](uint16_t value) {
#ifdef NEMO_GDP_HALF
                return half_control(value);
#else
                return value;
#endif
            };
            // beta[3] = 1 for the query. Fill two BF16 values per store.
            auto pair = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
#ifdef NEMO_PAIRED_SOLVE
            // The first sigmoid produces both users' betas. The second call
            // to gates() is still needed for its independent decay.
            auto other = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + 6016);
            for (uint32_t r = 0; r < (to == scalar ? 8u : 4u); ++r) {
                const uint32_t value = (r % 4 == 3 ? gdp_query_beta
                                        : r < 4    ? decode(x[r])
                                                   : decode(other[r - 4])) *
                                       0x10001u;
#else
            for (uint32_t r = 0; r < 4; ++r) {
                const uint32_t value = (r == 3 ? gdp_query_beta : decode(x[r])) * 0x10001u;
#endif
                for (uint32_t i = 0; i < 8; ++i) {
                    pair[r * 8 + i] = value;
                    pair[128 + r * 8 + i] = value;
                }
            }
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(to)[1024] = decode(x[3]);
            cb_push_back(25, 6);
        };
#ifdef NEMO_EARLY_GATE
        const bool early = get_compile_time_arg_val(0) == 1 || u == 0;
        if (early) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
            noc_async_read_one_packet(input + 1408, src + 3 * 2048 + 1408, 32);
#ifdef NEMO_BOTH_GATES
            // The 5984-byte parameter payload leaves space at the end of CB20.
            // Both users share the triangular masks, rate, and bias.
            noc_async_read_one_packet(input + 6 * 1568 + 1408, base + 6016, 32);
            noc_async_read(get_noc_addr(scalar), scalar + 6 * 2048, 6 * 2048);
#endif
            noc_async_read_barrier();
#ifdef NEMO_PAIRED_SOLVE
            // Only the second user's K rows contribute to its state update.
            auto mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scalar + 11 * 2048);
            for (uint32_t face = 0; face < 2; ++face) {
                for (uint32_t i = 0; i < 24; ++i) {
                    mask[face * 128 + i] = 0;
                    mask[face * 128 + 32 + i] = 0x3f803f80;
                }
            }
#endif
            publish_gates(src + 3 * 2048 + 1408, scalar);
#ifdef NEMO_BOTH_GATES
            publish_gates(base + 6016, scalar + 6 * 2048);
#endif
        }
#else
        constexpr bool early = false;
#endif
#ifdef NEMO_PIPELINED
        if (early) {
            cb_push_back(22, 3);
        }
#endif
#ifdef NEMO_HEAD_WAVES
        if (!u) {
            // Reader groups touching columns [0,24], [24,48], [49,73].
            const uint32_t producers = item % 6 == 0 ? 10 : 11;
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), producers);
        } else
#else
        if (!u)
#endif
        {
#ifdef NEMO_EARLY_QK
            static_assert(get_compile_time_arg_val(0) == 1);
            const uint32_t expected = (NEMO_QK_COUNTS >> (4 * head)) & 15;
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7)), expected);
#else
#ifdef NEMO_HEAD_NOTIFY
            static_assert(get_compile_time_arg_val(0) == 1);
            const auto producers = (head * 784 + 783) / 160 - head * 784 / 160 + 1;
            noc_semaphore_wait(ready, producers);
#else
            noc_semaphore_wait(ready, 1);
#endif
            noc_semaphore_set(ready, 0);
#endif
        }
        stamps.mark(2 + u * 3);
#ifdef NEMO_PAIRED_CONV
        if (!u) {
            noc_async_read(input, src + 3 * 2048, 1568);
            noc_async_read(input + 6 * 1568, src + 7 * 2048, 1568);
            noc_async_read_barrier();
            stamps.mark(7);
            stamps.mark(10);
            // The first three taps were already released with the gates.
            cb_push_back(22, 5);
        }
#else
#ifdef NEMO_EARLY_QK
        noc_async_read(input, src + 3 * 2048, 1024);
#else
        noc_async_read(input, src + 3 * 2048, 1568);
#endif
        noc_async_read_barrier();
        stamps.mark(7 + u * 3);
#ifdef NEMO_PIPELINED
        cb_push_back(22, early ? 1 : 4);
#else
        cb_push_back(22, 4);
#endif
#endif
#ifndef NEMO_BOTH_GATES
        if (!early) {
            publish_gates(src + 3 * 2048 + 1408, scalar);
        }
#endif
        auto write_history = [&](uint32_t from, Lane owner) {
            for (uint32_t t = 0; t < 3; ++t) {
                if (owner.position >= 0) {
#ifdef NEMO_EARLY_QK
                    // Page three only has Q,K. Commit the full latest row.
                    const uint32_t tile = t == 2 ? 4 : t + 1;
#else
                    const uint32_t tile = t + 1;
#endif
                    noc_async_write(from + tile * 2048, hist.get_noc_addr(owner.id) + 1408 * t, 1408);
                }
            }
        };
#if !defined(NEMO_HEAD_WAVES) && !defined(NEMO_PAIRED_CONV) && !defined(NEMO_EARLY_QK)
        write_history(src, lane);
        noc_async_write_barrier();
        stamps.mark(8 + u * 3);
#endif
        cb_wait_front(23, 1);
        stamps.mark(9 + u * 3);
        uint32_t act = get_read_ptr(23);
#ifdef NEMO_PIPELINED
        noc_async_read_one_packet_set_state(get_noc_addr(act), 64);
#endif
        auto scatter = [&](uint32_t src_addr, uint32_t dst_addr) {
#ifdef NEMO_PIPELINED
            noc_async_read_one_packet_with_state(src_addr, dst_addr);
#else
            noc_async_read(get_noc_addr(src_addr), dst_addr, 64);
#endif
        };
        // [K0; K1; K2; Q] in four tiles, [V0; V1; V2; 0] in two.
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t dest = vec + (i % 8 / 2) * 4096 + (i % 2) * 1024 + ((i / 8 + 3) % 4) * 64;
            scatter(act + i * 64, dest);
        }
#ifdef NEMO_EARLY_QK
        noc_async_read_barrier();
        cb_pop_front(23, 1);
        cb_push_back(39, 4);
        // W1 still joins on the boundary. Only this full release permits
        // reading the value and gate columns or writing the new history.
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
        noc_async_read(input, src + 4 * 2048, 1568);
        noc_async_read_barrier();
        cb_push_back(22, 1);
        write_history(src, lane);
        noc_async_write_barrier();
        stamps.mark(8);
        cb_wait_front(23, 1);
        act = get_read_ptr(23);
        noc_async_read_one_packet_set_state(get_noc_addr(act), 64);
#endif
        for (uint32_t i = 0; i < 12; ++i) {
            uint32_t dest = vec + (4 + i % 4 / 2) * 4096 + (i % 2) * 1024 + (i / 4) * 64;
            scatter(act + 2048 + i * 64, dest);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t dest = vec + (8 + i / 2) * 4096 + (i % 2) * 1024 + 3 * 64;
            scatter(act + 708 * 4 + i * 64, dest);
        }
        noc_async_read_barrier();
        cb_pop_front(23, 1);
#ifdef NEMO_PAIRED_SOLVE
        if (u)
#endif
        {
            cb_push_back(24, 10);
#ifdef NEMO_EARLY_QK
            cb_push_back(39, 6);
#else
            cb_push_back(39, 10);
#endif
        }
        stamps.mark(3 + u * 3);
#ifdef NEMO_PAIRED_CONV
        if (u) {
            // Each user may be inactive independently. Use its own lane
            // and position for history writeback, even for a mixed pair.
            write_history(src - 8192, lane_for<40>(item / 6 - 1, head));
            stamps.mark(8);
            write_history(src, lane);
            noc_async_write_barrier();
            stamps.mark(11);
        }
#elif defined(NEMO_HEAD_WAVES)
        // Each wave owns four CB22 tiles. Both heads have the same lane
        // and position. Defer all writes until W1 has completed.
        if (u) {
            write_history(src - 4 * 2048, Lane{lane.id - 3, lane.position});
            write_history(src, lane);
        }
#endif
    }
#ifdef NEMO_HEAD_WAVES
    noc_async_write_barrier();
    stamps.mark(8);
    stamps.mark(11);
#endif
#ifdef NEMO_RESET_VC
    noc_async_read_one_packet_set_state<true>(get_noc_addr(MEM_ZEROS_BASE), 64, 1);
#endif
    stamps.write(params_args, 32 + get_arg_val<uint32_t>(7) * 3 + head);
}
