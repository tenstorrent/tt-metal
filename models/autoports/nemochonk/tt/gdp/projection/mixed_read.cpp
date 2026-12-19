// SPDX-License-Identifier: Apache-2.0
// GDP uses separate banks of BFP8_B up weights and BF16 down weights.
// Each reader owns consecutive columns in one DRAM bank. A 12-tile BFP8_B
// packet fits under Blackhole's 16384-byte NoC burst limit.
#include "api/dataflow/dataflow_api.h"

#ifndef NEMO_BANK_SEM
#define NEMO_BANK_SEM 6
#endif

template <bool protect>
void stream() {
    constexpr uint32_t up_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t down_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
#ifdef NEMO_SPLIT_VALUE
    constexpr uint32_t depth = protect ? 8 : get_compile_time_arg_val(3);
    const bool aux = get_arg_val<uint32_t>(5) == 4;
#elif defined(NEMO_VALUE_DEPTH)
    // By default the high stream shares CB19 with W2. It must wrap exactly before
    // the entire 36-tile W2 stripe is read back into the same buffer.
    constexpr uint32_t depth = protect ? NEMO_VALUE_DEPTH : get_compile_time_arg_val(3);
    static_assert(!protect || (up_tiles % (chunk * depth) == 0 && chunk * depth >= down_tiles));
#else
    constexpr uint32_t depth = protect ? 4 : get_compile_time_arg_val(3);
#endif
#ifdef NEMO_BATCH_RING
    // Keep tags in [1, 15]. The larger W1 ring wraps independently.
    static_assert(depth >= 3 && depth <= 15 && chunk == 12 && up_tiles == 480 && down_tiles == 36);
    constexpr uint32_t slots = protect ? 17 : 32;
    uint32_t write_slot = 0;
#endif
    constexpr uint32_t panels = get_compile_time_arg_val(4);
    constexpr uint32_t cb = protect ? 19 : 1;
#ifdef NEMO_SHARED_WEIGHT_CB
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t stride = up_tiles + down_tiles;
#else
    constexpr uint32_t tile_bytes = protect ? 2048 : 1088;
    constexpr uint32_t stride = up_tiles;
#endif
    constexpr uint32_t bytes = chunk * tile_bytes;
    constexpr uint32_t half_packet = bytes / 2;
    constexpr uint32_t packet = tile_bytes == 2048 ? (half_packet > 16384 ? 16384 : half_packet) : bytes;
    static_assert(bytes % packet == 0);
    static_assert(packet <= 16384 && up_tiles % chunk == 0 && down_tiles % chunk == 0);
    const uint32_t bank = get_arg_val<uint32_t>(1), vc = get_arg_val<uint32_t>(2), slot = get_arg_val<uint32_t>(3);
    const auto up = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
#ifndef NEMO_SHARED_WEIGHT_CB
    const auto down = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(4));
#endif
#ifdef NEMO_REBALANCE
    const uint32_t active_up = get_arg_val<uint32_t>(8);
#ifdef NEMO_DSA_LOCAL_W2
    // Retain the packed stride. The writer fetches all W2 tiles.
    static_assert(panels == 1 && up_tiles == 288 && down_tiles == 128 && chunk == 32 && stride == 416);
    const uint32_t input_tiles = active_up;
#else
    const uint32_t input_tiles = active_up + stride - up_tiles;
#endif
#elif defined(NEMO_SPLIT_VALUE)
    const uint32_t input_tiles = protect ? 96 * (aux ? 2 : 3) : up_tiles;
#else
    constexpr uint32_t input_tiles = stride;
#endif
    const uint32_t base = get_write_ptr(cb);
    // Match stream_linear_reader: keep a second tagged request outstanding
    // while retiring the first. The stream spans every prompt panel.
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
#ifdef NEMO_STAGED
    static_assert(panels == 1 && chunk == 12 && up_tiles == 480);
#ifdef NEMO_STAGED_PAIR
    static_assert(NEMO_STAGED == 4 || NEMO_STAGED == 6);
    constexpr uint32_t fragment = chunk * (protect ? NEMO_STAGED : 3 * NEMO_STAGED / 2);
    constexpr uint32_t staged_count = fragment * 2;
#else
    constexpr uint32_t staged_count = chunk * NEMO_STAGED * (protect ? 1 : 2);
#endif
#ifdef NEMO_REBALANCE
    // The B1 replica reader has one extra argument, the active W1 length.
    constexpr uint32_t coord = protect ? 12 : 9;
#else
    constexpr uint32_t coord = protect ? 11 : 8;
#endif
    const uint32_t xy = get_arg_val<uint32_t>(coord);
    const auto peer = get_noc_addr(xy >> 16, xy & 65535, get_arg_val<uint32_t>(coord + 1));
    const uint32_t start = get_arg_val<uint32_t>(coord + 2);
#ifdef NEMO_STAGED_PAIR
    const uint32_t other = get_arg_val<uint32_t>(coord + 3);
    const auto partner = get_noc_addr(other >> 16, other & 65535, get_arg_val<uint32_t>(coord + 1));
#endif
#endif
#ifdef NEMO_DSA_STAGED
    static_assert(panels == 1 && chunk == 32 && up_tiles == 288 && down_tiles == 128 && stride == 416);
    const uint32_t first_local = get_arg_val<uint32_t>(12);
    const uint32_t end_local = get_arg_val<uint32_t>(13);
    uint64_t local = 0;
#endif
    noc_async_read_one_packet_set_state<true>(up, packet, vc);
#ifdef NEMO_GDP_INFLIGHT
    // A tag is also the destination slot plus one. Acknowledge in
    // issue order and include all unacknowledged slots in reserve_back.
    static_assert(NEMO_GDP_INFLIGHT <= depth);
    uint32_t next = 1, first = 1, held = 0;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(first);
        cb_push_back(cb, chunk);
        first = first == depth ? 1 : first + 1;
        --held;
    };
#else
    uint32_t next = 1, previous = 0;
#endif
    for (uint32_t panel = 0; panel < panels; ++panel) {
        for (uint32_t tile = 0; tile < input_tiles; tile += chunk) {
#ifdef NEMO_DEFER_W2
            if (tile == active_up) {
                // The last W1 reads can retire without waiting for W2.
#ifdef NEMO_GDP_INFLIGHT
                while (held) {
                    retire();
                }
#else
                noc_async_read_barrier_with_trid(previous);
                cb_push_back(cb, chunk);
                previous = 0;
#endif
                const uint32_t sem = get_semaphore(NEMO_BANK_SEM);
#ifdef NEMO_DSA_W2_GATE
                // B1 DSA starts its scan only after the global W1 join.
                // One scan worker releases each reader after its stripe.
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 1);
#else
                // All readers on this bank must finish their W1 columns
                // before a short reader can use its bandwidth for W2.
#ifdef NEMO_BANK_PEERS
                constexpr uint32_t peers = NEMO_BANK_PEERS;
#else
                constexpr uint32_t peers = 3;
#endif
                for (uint32_t i = 0; i < peers; ++i) {
                    const uint32_t xy = get_arg_val<uint32_t>(9 + i);
                    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, sem), 1);
                }
#ifdef NEMO_DSA_HANDOFF
                // All local W1 tags retired above. Release each relay that
                // will overwrite these sources before waiting on the bank.
                static_assert(NEMO_DSA_HANDOFF == NEMO_BANK_SEM && peers == 2);
                const auto relays = get_arg_val<uint32_t>(17);
                for (uint32_t i = 0; i < relays; ++i) {
                    const auto xy = get_arg_val<uint32_t>(18 + i);
                    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, sem), 1);
                }
#endif
                noc_async_atomic_barrier();
#ifdef NEMO_INDEX_PREFIX
                // The third increment can race either bank peer. It
                // follows the complete W1 join, so either order is safe.
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), peers);
#else
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), peers);
#endif
#endif
            }
#ifdef NEMO_INDEX_PREFIX
            static_assert(NEMO_BANK_PEERS == 2 && NEMO_GDP_INFLIGHT == 4 && panels == 1);
            static_assert(up_tiles == 288 && down_tiles == 128 && chunk == 32 && depth == 6);
            static_assert(NEMO_INDEX_PREFIX % chunk == 0 && NEMO_INDEX_PREFIX < down_tiles);
            static_assert(NEMO_INDEX_PACKET == 4096 || NEMO_INDEX_PACKET == packet);
            if (tile == active_up + NEMO_INDEX_PREFIX) {
                const auto sem = get_semaphore(NEMO_BANK_SEM);
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 3);
                noc_async_read_one_packet_set_state<true>(up, NEMO_INDEX_PACKET, vc);
            }
#endif
#endif
#ifdef NEMO_GDP_INFLIGHT
            cb_reserve_back(cb, (held + 1) * chunk);
#else
            cb_reserve_back(cb, previous ? 2 * chunk : chunk);
#endif
#ifdef NEMO_STAGED
            if (tile == start) {
                noc_async_read_one_packet_set_state<true>(peer, packet, vc);
#ifdef NEMO_STAGED_PAIR
            } else if (tile == start + fragment) {
                noc_async_read_one_packet_set_state<true>(partner, packet, vc);
#endif
            } else if (tile == start + staged_count) {
                noc_async_read_one_packet_set_state<true>(up, packet, vc);
            }
#endif
#ifdef NEMO_DSA_STAGED
            // Every 64-tile segment lives on one GDP worker. Program
            // completion makes all segments visible before the first tag.
            const bool staged = tile >= first_local && tile < end_local;
            if (staged && (tile - first_local) % 64 == 0) {
                const auto xy = get_arg_val<uint32_t>(14 + (tile - first_local) / 64);
                local = get_noc_addr(xy >> 16, xy & 65535, get_arg_val<uint32_t>(11));
                noc_async_read_one_packet_set_state<true>(local, packet, vc);
            } else if (tile == end_local && end_local) {
                noc_async_read_one_packet_set_state<true>(up, packet, vc);
            }
#endif
            noc_async_read_set_trid(next);
            uint32_t position = tile;
#ifdef NEMO_EARLY_GATE
#ifdef NEMO_REBALANCE
            // Skip the last column of each donor, keeping the W2 base
            // unchanged in a shared BF16 weight stream.
            if (tile >= active_up) {
                position += up_tiles - active_up;
            } else
#endif
                if (tile < up_tiles) {
                position += get_arg_val<uint32_t>(7);
                if (position >= up_tiles) {
                    position -= up_tiles;
                }
            }
#endif
#ifdef NEMO_HEAD_WAVES
            // Two adjacent stripe readers share a bank. Fetch the first
            // stripe as 3+2 columns, then the second as 2+3 columns.
            static_assert(up_tiles == 5 * 96 && down_tiles == 3 * 12);
            uint32_t owner = slot;
            if (slot % 2 && tile < 2 * 96) {
                --owner;
                position += 3 * 96;
            } else if (!(slot % 2) && tile >= 3 * 96 && tile < up_tiles) {
                ++owner;
                position -= 3 * 96;
            }
#else
            const uint32_t owner = slot;
#endif
            uint32_t src = (owner * stride + position) * tile_bytes;
            uint32_t addr = static_cast<uint32_t>(up);
#ifdef NEMO_DSA_STAGED
            if (staged) {
                src = ((tile - first_local) % 64) * tile_bytes;
                addr = static_cast<uint32_t>(local);
            }
#endif
#ifdef NEMO_STAGED
            if (tile - start < staged_count) {
                src = (tile - start) * tile_bytes;
#ifdef NEMO_STAGED_PAIR
                // Both immutable fragments start at the same L1 address.
                if (tile >= start + fragment) {
                    src -= fragment * tile_bytes;
                }
#endif
                addr = static_cast<uint32_t>(peer);
            }
#endif
#ifdef NEMO_BATCH_RING
            static_assert(panels == 1 && slots * bytes == 384 * 1088);
            const uint32_t dst = base + write_slot * bytes;
            write_slot = write_slot + 1 == slots ? 0 : write_slot + 1;
#else
            const uint32_t dst = base + (next - 1) * bytes;
#endif
#ifdef NEMO_INDEX_PREFIX
            const auto step = tile < active_up + NEMO_INDEX_PREFIX ? packet : NEMO_INDEX_PACKET;
#else
            constexpr auto step = packet;
#endif
            for (uint32_t off = 0; off < bytes; off += step) {
                noc_async_read_one_packet_with_state_with_trid(addr, src + off, dst + off, next);
            }
#ifdef NEMO_GDP_INFLIGHT
            if (++held == NEMO_GDP_INFLIGHT) {
                retire();
            }
#else
            if (previous) {
                noc_async_read_barrier_with_trid(previous);
                cb_push_back(cb, chunk);
            }
            previous = next;
#endif
            next = next == depth ? 1 : next + 1;
        }
    }
#ifdef NEMO_GDP_INFLIGHT
    while (held) {
        retire();
    }
#else
    noc_async_read_barrier_with_trid(previous);
    cb_push_back(cb, chunk);
#endif
    noc_async_read_set_trid(0);
#ifndef NEMO_SHARED_WEIGHT_CB
#ifdef NEMO_PACE_OUTPUT
    if constexpr (protect) {
        // All protected input reads on this core have retired. Release the
        // three lower-precision readers on this bank to fetch W2.
        for (uint32_t i = 0; i < 3; ++i) {
#ifdef NEMO_REBALANCE
            constexpr uint32_t peers = 9;
#else
            constexpr uint32_t peers = 8;
#endif
            const uint32_t xy = get_arg_val<uint32_t>(peers + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(NEMO_BANK_SEM)), 1);
        }
        noc_async_atomic_barrier();
    } else {
        noc_semaphore_wait(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(NEMO_BANK_SEM)), NEMO_PACE_OUTPUT);
    }
#endif
#ifdef NEMO_SPLIT_VALUE
    if (aux) {
        return;
    }
#endif
    // The whole down matrix fits in a single 72 KiB CB. Republish it for
    // every output panel without rereading DRAM.
#ifdef NEMO_BATCH_RING
    constexpr uint32_t down_cb = NEMO_BATCH_RING;
#else
    constexpr uint32_t down_cb = 19;
#endif
    cb_reserve_back(down_cb, down_tiles);
    noc_async_read(down + get_arg_val<uint32_t>(5) * down_tiles * 2048, get_write_ptr(down_cb), down_tiles * 2048);
    noc_async_read_barrier();
    cb_push_back(down_cb, down_tiles);
#ifndef NEMO_PROTECT_V
    for (uint32_t panel = 1; panel < panels; ++panel) {
        cb_reserve_back(19, down_tiles);
        cb_push_back(19, down_tiles);
    }
#endif
#endif
}

void kernel_main() {
#ifdef NEMO_PROTECT_V
    if (get_arg_val<uint32_t>(6)) {
        stream<true>();
    } else
#endif
    {
        stream<false>();
    }
#ifdef NEMO_RESET_VC
    // Reset only after the final W2 request has retired.
    noc_async_read_one_packet_set_state<true>(get_noc_addr(MEM_ZEROS_BASE), 64, 1);
#endif
}
