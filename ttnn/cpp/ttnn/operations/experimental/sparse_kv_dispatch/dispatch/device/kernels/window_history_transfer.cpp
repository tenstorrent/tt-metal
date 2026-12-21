// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include <algorithm>
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/persistent_counter.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

using namespace tt::tt_fabric::linear::experimental;
using dataflow_kernel_lib::addr_to_l1_ptr;

void kernel_main() {
    constexpr uint32_t chips = get_named_compile_time_arg_val("chips"), window = 128;
    constexpr uint32_t shard_rows = window / chips;
    constexpr bool paired = get_named_compile_time_arg_val("paired");
    constexpr bool first_save = get_named_compile_time_arg_val("save");
    constexpr uint32_t stripe = get_named_compile_time_arg_val("stripe");
    constexpr uint32_t chunk = chips * stripe;
    constexpr uint32_t stride = get_named_compile_time_arg_val("stride");
    constexpr uint32_t payload = get_named_compile_time_arg_val("payload");
    constexpr uint32_t layers = get_named_compile_time_arg_val("layers");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr auto ws_args = TensorAccessorArgs<0>();
    constexpr auto hist_args = TensorAccessorArgs<ws_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto ws = TensorAccessor(ws_args, get_common_arg_val<uint32_t>(0), stride);
    const auto hist = TensorAccessor(hist_args, get_common_arg_val<uint32_t>(1), stride);
    const uint32_t scalars = (get_write_ptr(0) + 63u) & ~63u;
    const uint32_t outgoing = scalars + 192;
    const uint32_t landing = outgoing + window * stride;
    for (uint32_t i = 0; i < 3; ++i) {
        const auto meta = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(2 + i));
        noc_async_read(meta.get_noc_addr(0), scalars + i * 64, 4);
    }
    const uint32_t me = get_arg_val<uint32_t>(0);
    // Replication only uses local DRAM. The all-gather already completed on this chip.
    if constexpr (get_named_compile_time_arg_val("replica")) {
        noc_async_read_barrier();
        const uint32_t slot = *addr_to_l1_ptr(scalars);
        const uint32_t start = *addr_to_l1_ptr(scalars + 64);
        const uint32_t end = *addr_to_l1_ptr(scalars + 128);
        if (slot >= slots || end < start || end - start > chunk) {
            return;
        }
        const uint32_t base = (slot * layers + get_common_arg_val<uint32_t>(5)) * window;
        const uint32_t n = first_save ? std::min(window, end - start) : std::min(window - 1, start);
        const uint32_t first = (first_save ? end : start) - n;
        if (!first_save && !start) {
            for (uint32_t i = 0; i < stride / 4; ++i) {
                addr_to_l1_ptr(outgoing)[i] = 0;
            }
            for (uint32_t i = 0; i < window; ++i) {
                noc_async_write(outgoing, hist.get_noc_addr(base + i), stride);
            }
        }
        constexpr uint32_t local = chunk / get_named_compile_time_arg_val("sp");
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pos = first + i;
            if constexpr (first_save) {
                const uint32_t rank = pos % chunk / local;
                const uint32_t offset = rank == start % chunk / local ? start % local : 0;
                const uint32_t page = rank * local + (pos + local - offset) % local;
                noc_async_read(ws.get_noc_addr(page), outgoing + i * stride, payload);
            } else if (pos % chunk / stripe == me) {
                noc_async_read(hist.get_noc_addr(base + pos % window), outgoing + i * stride, stride);
            }
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pos = first + i;
            if constexpr (first_save) {
                for (uint32_t j = payload / 4; j < stride / 4; ++j) {
                    addr_to_l1_ptr(outgoing + i * stride)[j] = 0;
                }
                noc_async_write(outgoing + i * stride, hist.get_noc_addr(base + pos % window), stride);
            } else if (pos % chunk / stripe == me) {
                const uint32_t page = (start % chunk < start - pos ? stripe : 0) + pos % stripe;
                noc_async_write(outgoing + i * stride, ws.get_noc_addr(page), stride);
            }
        }
        noc_async_write_barrier();
        return;
    }
    const uint32_t count = get_arg_val<uint32_t>(1);
    size_t routes = 2;
    tt::tt_fabric::RoutingPlaneConnectionManager connections;
    open_connections(connections, count, routes);
    auto* header = PacketHeaderPool::allocate_header();
    const auto route = [&](uint32_t peer) -> auto& {
        const auto base = routes + 3 * peer;
        fabric_set_unicast_route(header, get_arg_val<uint32_t>(base + 1), get_arg_val<uint32_t>(base + 2));
        return connections.get(get_arg_val<uint32_t>(base)).sender;
    };
    const auto bump = [&](uint32_t peer, uint32_t addr) {
        auto& sender = route(peer);
        fabric_unicast_noc_unicast_atomic_inc(
            &sender,
            header,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], addr, 0), 1, true},
            1);
        noc_async_writes_flushed();
    };
    // Only the upward gather can arrive before a peer starts. Release and
    // data notifications cannot arrive until that peer has joined the tree.
    // Reuse two aligned words in the staging CB, outside the metadata reads.
    const uint32_t release = scalars + 16;
    const uint32_t first_arrived = scalars + 32;
    const uint32_t second_arrived = scalars + 48;
    *addr_to_l1_ptr(release) = 0;
    *addr_to_l1_ptr(first_arrived) = 0;
    if constexpr (paired) {
        *addr_to_l1_ptr(second_arrived) = 0;
    }
    // Four-way reduction and broadcast tree. Each child sends exactly once
    // before waiting for its parent to release it. Thus a child cannot enter
    // the next gather until this gather consumed all its siblings' signals.
    const auto barrier = [&]() {
        constexpr uint32_t fanout = 4;
        const uint32_t gather = get_common_arg_val<uint32_t>(6);
        const uint32_t first_child = fanout * me + 1;
        const uint32_t last = std::min(chips, first_child + fanout);
        if (first_child < last) {
            kda_counter::wait_and_consume(gather, last - first_child);
        }
        if (me != 0) {
            bump((me - 1) / fanout, gather);
            kda_counter::wait_and_consume(release, 1);
        }
        for (uint32_t child = first_child; child < last; ++child) {
            bump(child, release);
        }
    };
    noc_async_read_barrier();
    const uint32_t slot = *addr_to_l1_ptr(scalars);
    const uint32_t start = *addr_to_l1_ptr(scalars + 64);
    const uint32_t end = *addr_to_l1_ptr(scalars + 128);
    // Metadata is replicated on every participant. Never derive an out-of-range
    // DRAM page, even in builds without Watcher assertions.
    if (slot >= slots || end < start || end - start > chunk) {
        barrier();
        barrier();
        close_connections(connections);
        return;
    }
    const uint32_t entry = slot * layers + get_common_arg_val<uint32_t>(5);
    // Both receivers must be ready at entry. A fast peer may send the restore
    // while the save owner is still waiting, even to that same owner.
    barrier();
    const auto transfer = [&](bool save, uint32_t index, uint32_t incoming, uint32_t arrived) {
        constexpr bool sharded = get_named_compile_time_arg_val("sharded");
        const uint32_t owner = index % chips;
        const uint32_t base = sharded ? index * shard_rows : index / chips * window;
        const uint32_t n = save ? std::min(window, end - start) : std::min(window - 1, start);
        const uint32_t first = (save ? end : start) - n;
        // Chunk, stripe, ring and history boundaries are multiples of 32, so
        // both physical spans share the low five bits of the absolute position.
        constexpr uint32_t packet = get_named_compile_time_arg_val("rows_per_packet");
        const auto span = [&](uint32_t i) {
            return std::min(
                packet, std::min(n - i, sharded ? shard_rows - (first + i) % shard_rows : 32u - (first + i) % 32u));
        };
        const uint32_t offset = (start % chunk + 2 * chunk + first - start) % (2 * chunk);
        const auto row = [&](uint32_t i) { return (offset + i) % (2 * chunk); };
        const auto chip = [&](uint32_t i) { return row(i) / stripe % chips; };
        const auto page = [&](uint32_t i) { return row(i) / chunk * stripe + row(i) % stripe; };
        const auto history = [&](uint32_t i) { return base + (first + i) % (sharded ? shard_rows : window); };
        const auto src = [&](uint32_t i) { return save ? chip(i) : owner; };
        const auto dst = [&](uint32_t i) {
            return sharded ? ((first + i) % window) / shard_rows : (save ? owner : chip(i));
        };
        // Without a RESTORE the first partial SAVE also initializes unused rows on slot reuse.
        constexpr bool save_direct = get_named_compile_time_arg_val("save_direct");
        if (!start && (!save || (save_direct && n < window)) && (sharded || me == owner)) {
            for (uint32_t i = 0; i < stride / 4; ++i) {
                addr_to_l1_ptr(outgoing)[i] = 0;
            }
            for (uint32_t i = save ? n : 0; i < window; ++i) {
                if (!sharded || i / shard_rows == me) {
                    noc_async_write(outgoing, hist.get_noc_addr(base + (sharded ? i % shard_rows : i)), stride);
                }
            }
            if constexpr (save_direct) {
                noc_async_write_barrier();  // SAVE may immediately refill outgoing.
            }
        }
        uint32_t expected = 0;
        for (uint32_t i = 0; i < n; i += span(i)) {
            if (src(i) == me) {
                noc_async_read(
                    save ? ws.get_noc_addr(page(i)) : hist.get_noc_addr(history(i)),
                    outgoing + i * stride,
                    span(i) * stride);
            } else if (dst(i) == me && (i == 0 || dst(i - 1) != me || src(i - 1) != src(i))) {
                ++expected;
            }
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; i += span(i)) {
            if (src(i) != me) {
                continue;
            }
            const uint32_t address = outgoing + i * stride;
            const uint32_t rows = span(i);
            if constexpr (stride > payload) {
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t j = payload / 4; j < stride / 4; ++j) {
                        addr_to_l1_ptr(address + r * stride)[j] = 0;
                    }
                }
            }
            if (dst(i) != me) {
                auto& sender = route(dst(i));
                fabric_unicast_noc_unicast_write(
                    &sender,
                    header,
                    address,
                    rows * stride,
                    tt::tt_fabric::NocUnicastCommandHeader{
                        safe_get_noc_addr(my_x[0], my_y[0], incoming + i * stride, 0)},
                    1);
                noc_async_writes_flushed();
                if (i + rows == n || dst(i + rows) != dst(i) || src(i + rows) != me) {
                    bump(dst(i), arrived);
                }
            }
        }
        if (expected) {
            kda_counter::wait_and_consume(arrived, expected);
        }
        for (uint32_t i = 0; i < n; i += span(i)) {
            if (dst(i) == me) {
                noc_async_write(
                    (src(i) == me ? outgoing : incoming) + i * stride,
                    save ? hist.get_noc_addr(history(i)) : ws.get_noc_addr(page(i)),
                    span(i) * stride);
            }
        }
        noc_async_write_barrier();
    };
    transfer(first_save, entry, landing, first_arrived);
    if constexpr (paired) {
        // The local write barrier drains reads of outgoing before reuse. History
        // entries differ, and the preceding rows restored to the two-chunk
        // workspace cannot alias any current row a slower peer is still saving.
        transfer(false, entry + 1, landing + window * stride, second_arrived);
    }
    barrier();  // No layer may publish readiness or reuse workspace before the DRAM writes land.
    close_connections(connections);
}
