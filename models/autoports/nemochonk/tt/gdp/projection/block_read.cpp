// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Stream W1 from the decode tensor's column-major layout. Each ring
// slot holds one contiguous K chunk for one output column.
template <bool protect>
void stream() {
    constexpr uint32_t dk = get_compile_time_arg_val(1), up = get_compile_time_arg_val(2);
    constexpr uint32_t down = get_compile_time_arg_val(3), chunk = get_compile_time_arg_val(6);
#ifdef NEMO_WAVE_W1
    static_assert(up == 4 && chunk == 12 && NEMO_GDP_K_BLOCK == 2);
    constexpr uint32_t depth = protect ? 17 : 32;
#elif defined(NEMO_SHORT_W1)
    constexpr uint32_t depth = NEMO_SHORT_W1;
    static_assert(up == 4 && depth >= 3 && depth <= 15);
#elif defined(NEMO_MIXED_W1)
    // Three slots per stream keep two reads outstanding and one
    // complete K chunk available to UNPACK on either worker type.
    constexpr uint32_t depth = 3;
#elif defined(NEMO_ORDERED_K)
    constexpr uint32_t depth = 4;
#else
    constexpr uint32_t depth = protect && NEMO_GDP_K_BLOCK == 4 ? 4 : 2 * up;
#endif
    constexpr uint32_t cb = protect ? 19 : 1;
#if defined(NEMO_CACHE_X) || defined(NEMO_SHORT_W1) || defined(NEMO_WAVE_W1)
    static_assert(chunk == 12 && (up == 4 || up == 5));
#else
    static_assert(chunk == 12 && up == 5);
#endif
#ifdef NEMO_BFP_UP
    constexpr uint32_t tile = protect ? 2048 : 1088, packet = protect ? 12288 : 13056;
#else
    constexpr uint32_t tile = 2048, packet = 12288;
#endif
    const uint32_t bank = get_arg_val<uint32_t>(1), rows = get_arg_val<uint32_t>(3);
    const auto src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
    const auto output = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5));
    const uint32_t offset = get_arg_val<uint32_t>(2);
    const uint32_t base = get_write_ptr(cb);
#ifdef NEMO_W1_REMOTE
    static_assert((up == 4 || up == 5) && chunk == 12 && depth == 4 && tile == 2048);
    constexpr uint32_t retained = 12, bytes = chunk * tile;
    const auto peer = get_arg_val<uint32_t>(8), begin = get_arg_val<uint32_t>(9);
    const uint64_t cache = get_noc_addr(peer >> 16, peer & 65535, get_write_ptr(52));
    // Fill the peer's scratch before publishing any weights to the
    // unpacker. Reuse the whole four-slice CB as one staging buffer.
    if (begin < up * (96 / chunk)) {
        cb_reserve_back(cb, depth * chunk);
        for (uint32_t part = 0; part < retained; part += depth) {
            for (uint32_t j = 0; j < depth; ++j) {
                const uint32_t pos = begin + part + j;
                const uint32_t col = pos < 32 ? 2 * (pos / 16) + pos % 2 : 4;
                const uint32_t group = pos < 32 ? pos / 2 % 8 : pos - 32;
                uint32_t at;
                if constexpr (up == 4) {
                    const uint32_t physical = offset + col;
                    at = (physical * 96 + (physical / 5) * 36 + group * chunk) * tile;
                } else {
                    at = offset + (96 * col + group * chunk) * tile;
                }
                noc_async_read(src + at, base + j * bytes, bytes);
            }
            noc_async_read_barrier();
            noc_async_write(base, cache + part * bytes, depth * bytes);
            noc_async_write_barrier();
        }
    }
#endif
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(src, packet, get_arg_val<uint32_t>(4));
#ifdef NEMO_W1_PREFETCH
    // Three in flight and one available to the unpacker.
    static_assert(depth == 4);
    uint32_t next = 1, head = 1, held = 0;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(head);
        cb_push_back(cb, chunk);
        head = head == depth ? 1 : head + 1;
        --held;
    };
#else
    uint32_t next = 1, previous = 0;
#endif
#ifdef NEMO_WAVE_W1
    // The transaction ID alternates independently of the ring slot.
    uint32_t slot = 0;
    const uint32_t streamed = protect ? rows : 64;
#else
    const uint32_t streamed = rows;
#endif
    for (uint32_t start = 0; start < streamed; start += 32 * NEMO_GDP_K_BLOCK) {
        for (uint32_t k = 0; k < 96; k += chunk) {
            for (uint32_t c = 0; c < up; ++c) {
#ifdef NEMO_W1_PREFETCH
                cb_reserve_back(cb, (held + 1) * chunk);
#else
                cb_reserve_back(cb, previous ? 2 * chunk : chunk);
#endif
                uint32_t address;
#ifdef NEMO_ORDERED_K
#if defined(NEMO_SHORT_W1) || defined(NEMO_WAVE_W1)
                // Keep four output columns live across every activation slice.
                const uint32_t column = c, group = k / chunk;
#else
                constexpr uint32_t steps = 96 / chunk;
                const uint32_t i = k / chunk * up + c;
#ifdef NEMO_PAIR_X
                // Interleave pairs across all K slices. The optional
                // unpaired column follows the last complete pair.
                const uint32_t column = i < 4 * steps ? 2 * (i / (2 * steps)) + i % 2 : 4;
                const uint32_t group = i < 4 * steps ? i / 2 % steps : i - 4 * steps;
#else
                const uint32_t column = i / steps, group = i % steps;
#endif
#endif
                if constexpr (up == 4) {
#ifdef NEMO_MIXED_W1
                    // Each group is homogeneous. The two groups using the
                    // protected stream wrap around its five-column prefix
                    // and three low-precision copies. The others are linear.
                    const uint32_t physical = protect ? (offset + column) % 8 : offset + column;
                    address = (physical * 96 + group * chunk) * tile;
#else
                    // Offset indexes the first column of this reader.
                    // Skip 36 down tiles after every five up columns.
                    const uint32_t physical = offset + column;
                    address = (physical * 96 + (physical / 5) * 36 + group * chunk) * tile;
#endif
                } else {
                    address = offset + (column * 96 + group * chunk) * tile;
                }
#else
                address = offset + (c * 96 + k) * tile;
#endif
#ifdef NEMO_W1_REMOTE
                const bool hit = (i - begin) < retained;
                if (i == begin) {
                    noc_async_read_one_packet_set_state(cache, packet);
                }
                if (i == begin + retained) {
                    noc_async_read_one_packet_set_state<true>(src, packet, get_arg_val<uint32_t>(4));
                }
                const uint32_t origin = hit ? cache : src;
                if (hit) {
                    address = (i - begin) * bytes;
                }
#else
                const uint32_t origin = src;
#endif
#ifdef NEMO_WAVE_W1
                const uint32_t buffer = slot;
                slot = slot + 1 == depth ? 0 : slot + 1;
#else
                const uint32_t buffer = next - 1;
#endif
                noc_async_read_set_trid(next);
                for (uint32_t b = 0; b < chunk * tile; b += packet) {
                    const uint32_t addr = address + b;
                    const uint32_t dst = base + buffer * chunk * tile + b;
                    noc_async_read_one_packet_with_state_with_trid(origin, addr, dst, next);
                }
#ifdef NEMO_W1_PREFETCH
                if (++held == 3) {
                    retire();
                }
#else
                if (previous) {
                    noc_async_read_barrier_with_trid(previous);
                    cb_push_back(cb, chunk);
                }
                previous = next;
#endif
#ifdef NEMO_WAVE_W1
                next = next == 2 ? 1 : 2;
#else
                next = next == depth ? 1 : next + 1;
#endif
            }
        }
    }
#ifdef NEMO_W1_PREFETCH
    while (held) {
        retire();
    }
#else
    noc_async_read_barrier_with_trid(previous);
    cb_push_back(cb, chunk);
#endif
    noc_async_read_set_trid(0);
#ifdef NEMO_WAVE_W1
    if constexpr (!protect) {
        static_assert(depth * chunk == up * 96);
#ifdef NEMO_WAVE_PULL_X
        // CB1 holds all 32 weight slices. Its read and write positions
        // stay fixed while the activation ring cycles independently.
        static_assert(get_compile_time_arg_val(5) == 1 && cb == 1);
        if (get_arg_val<uint32_t>(10)) {
            const auto index = get_arg_val<uint32_t>(11);
            auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(12)));
            const auto helper_base = get_write_ptr(52);
            for (uint32_t wave = 0; wave < rows / 64; ++wave) {
                noc_semaphore_wait_min(ready, wave + 1);
                for (uint32_t block = 0; block < 8; ++block) {
                    cb_reserve_back(2, 2 * chunk);
                    const auto dst = get_write_ptr(2);
                    for (uint32_t r = 0; r < 8; ++r) {
                        const auto i = (index + r) % 8;
                        const auto page = wave * 2 + i / 4;
                        const auto helper = (4 * block + i % 4 + 8 * page) % 32;
                        const auto xy = get_arg_val<uint32_t>(13 + helper);
                        const auto src = get_noc_addr(xy >> 16, xy & 65535, helper_base + (page % 16) * 6144);
                        noc_async_read(src, dst + i * 6144, 6144);
                    }
                    noc_async_read_barrier();
                    cb_push_back(2, 2 * chunk);
                }
            }
        }
#else
        // Reuse precisely the same read order on every 64-row wave.
        for (uint32_t start = 64; start < rows; start += 64) {
            for (uint32_t k = 0; k < up * 96; k += chunk) {
                cb_reserve_back(cb, chunk);
                cb_push_back(cb, chunk);
            }
        }
#endif
    }
#endif
    if constexpr (get_compile_time_arg_val(5) == 1) {
        return;
    }
    cb_reserve_back(19, down * dk);
    noc_async_read(output + get_arg_val<uint32_t>(6), get_write_ptr(19), down * dk * 2048);
    noc_async_read_barrier();
    cb_push_back(19, down * dk);
}

void kernel_main() {
#ifdef NEMO_PROTECT_V
    if (get_arg_val<uint32_t>(7)) {
        stream<true>();
        return;
    }
#endif
    stream<false>();
}
