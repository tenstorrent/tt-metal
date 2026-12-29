// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <type_traits>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "api/tile_constants.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/chronology.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/dataflow/relay_slab.hpp"

using namespace kda_relay;
using namespace kda_relay::config;

using namespace tt::tt_fabric;
using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t sp_size = get_named_compile_time_arg_val("sp_size");
constexpr uint32_t local_rows = get_named_compile_time_arg_val("local_rows");
constexpr uint32_t unit_bytes = kt * tt::constants::TILE_HW * sizeof(float);
constexpr uint32_t chunk_bytes = get_named_compile_time_arg_val("packet_bytes");
constexpr uint32_t slots = get_named_compile_time_arg_val("sender_slots");
constexpr uint32_t relay_heads = get_named_compile_time_arg_val("relay_heads");
// A multicast cannot follow an SP axis that turns. Send a unicast to each peer on its own route.
constexpr bool unicast_peers = get_named_compile_time_arg_val("unicast_peers");
constexpr auto start_args = TensorAccessorArgs<0>();
constexpr auto slab_index_args = TensorAccessorArgs<Slab::enabled ? start_args.next_compile_time_args_offset() : 0>();
constexpr auto entry_args = TensorAccessorArgs<Slab::enabled ? slab_index_args.next_compile_time_args_offset() : 0>();
constexpr uint32_t chunks = (unit_bytes + chunk_bytes - 1) / chunk_bytes;
// One packet header per packet of each slot, out of this RISC's share of the pool.
static_assert(
    slots * chunks <= MEM_PACKET_HEADER_POOL_SIZE / MaxDMProcessorsPerCoreType / PACKET_HEADER_MAX_SIZE,
    "the sender's packet headers exceed the packet header pool");

// On a line the send call encodes the hop count. Hybrid packets need the destination programmed first.
template <typename Header>
FORCE_INLINE void set_destination(volatile tt_l1_ptr Header* header, uint16_t chip, uint16_t mesh) {
    if constexpr (std::is_same_v<Header, HybridMeshPacketHeader>) {
        (void)fabric_set_unicast_route(header, chip, mesh);
    }
}

// Sender core: the relay's sender of a link reads each finished tile column out of its heads' relay cores and forwards
// it into the head's slot of the successor's landing buffer (the first rank's final-state slot, from the last rank)
// over the fabric. On the chronologically first rank, every sender then multicasts the final carry the relay cores
// form, carry_range ranks along its one connection (or unicasts it to each of them), into the head's final-state slot
// of every rank's relay core, which writes it out; together a link's senders reach every other rank once. With the
// SP-sharded slab the sender first sends the first rank this rank's heads of the entry state (unless it is the first
// rank), and the first rank's senders carry each head only to its rank.
void kernel_main() {
    enum Common : uint32_t { start_arg, landing_arg, index_arg, entry_arg };
    const uint32_t start_address = get_common_arg_val<uint32_t>(start_arg);
    // The landing buffer (same on every relay core): a slot per head of the successor's entry states, then of the
    // final states (the first rank's relayed final state, every other rank's carry).
    const uint32_t ein_landing = get_common_arg_val<uint32_t>(landing_arg);
    const uint32_t final_landing = ein_landing + State::final_begin(relay_heads) * unit_bytes;
    const uint32_t eout_address = get_write_ptr(cb_eout);
    const CoreLocalMem<const SenderArgs> args(get_arg_addr(0));
    const uint32_t sp_rank = args->sp_rank;
    const uint32_t num_heads = args->num_heads;
    ASSERT(num_heads <= relay_chunk_scan_max_heads_per_link);
    const uint32_t routes = args->routes;
    const uint8_t carry_range = args->carry_range;
    const bool relay = args->direction == 0;
    const CoreLocalMem<const SenderHead> heads(get_arg_addr(words<SenderArgs>));
    const uint32_t routes_begin = words<SenderArgs> + words<SenderHead> * num_heads;
    const CoreLocalMem<const Route> table(get_arg_addr(routes_begin));
    size_t arg = routes_begin + words<Route> * routes;

    cb_reserve_back(cb_stage, 1);
    const uint32_t stage = get_write_ptr(cb_stage);
    auto* stage_words = dataflow_kernel_lib::addr_to_l1_ptr(stage);
    noc_async_read(TensorAccessor(start_args, start_address).get_noc_addr(0), stage, sizeof(uint32_t));
    if constexpr (Slab::enabled) {
        noc_async_read(
            TensorAccessor(slab_index_args, get_common_arg_val<uint32_t>(index_arg)).get_noc_addr(0),
            stage + Slab::index_word * sizeof(uint32_t),
            sizeof(uint32_t));
    }
    noc_async_read_barrier();
    const uint32_t actual_start = stage_words[0];
    const uint32_t index = Slab::index(stage);
    const auto topology = kda_chronology::derive(actual_start, sp_rank, sp_size, local_rows);
    const uint32_t position = (topology.rank + sp_size - topology.first_rank) % sp_size;
    const bool last = position == sp_size - 1;
    // A request's head (or no slab entry): every rank starts from zeros and no entry state moves.
    const bool zero_entry = Slab::zero_entry(actual_start, index);

    RoutingPlaneConnectionManager fabric;
    open_connections(fabric, args->connections, arg);
    // The route table (watcher builds only): fewer routes than ranks, none without a connection, and each route a step
    // of 1..sp_size-1 on an opened connection.
    ASSERT(routes < sp_size && (args->connections != 0 || routes == 0));
    for (uint32_t route = 0; route < routes; ++route) {
        ASSERT(table[route].step - 1 < sp_size - 1 && table[route].connection < args->connections);
    }
    // The route to the rank `step` ranks on, or `routes` if this sender does not reach it.
    const auto find_route = [&](uint32_t step) {
        uint32_t route = 0;
        while (route < routes && table[route].step != step) {
            ++route;
        }
        return route;
    };
    const auto route_sender = [&](uint32_t route) { return &fabric.get(table[route].connection).sender; };
    const auto set_route = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint32_t route) {
        set_destination(hdr, table[route].chip, table[route].mesh);
    };
    // A unit is one tile column of a head's state (column-major storage): a relay core computes that column of the
    // next state as soon as it lands. Units go through `slots` buffers: unit u + slots - 1 is read out of its relay
    // core while earlier units' packets are on the link, and a slot (and its packet headers) is reused only after its
    // packets have left L1.
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[slots][chunks];
    for (uint32_t b = 0; b < slots; ++b) {
        for (uint32_t c = 0; c < chunks; ++c) {
            hdrs[b][c] = PacketHeaderPool::allocate_header();
        }
    }
    const auto head_xy = [&](uint32_t u) { return heads[u / vt].relay; };
    const auto head_slot = [&](uint32_t u) { return heads[u / vt].slot; };
    // Unit u's column in its head's slot (of cb_eout, and of a landing buffer's states).
    const auto column_offset = [&](uint32_t u) { return State::column_offset(head_slot(u), u % vt) * unit_bytes; };
    const auto release = [&](uint32_t u) {
        const auto xy = head_xy(u);
        noc_semaphore_inc(get_noc_addr(xy.x, xy.y, get_semaphore(first_ack_semaphore_id + head_slot(u))), 1);
    };
    // Streams the units of the heads `selected` picks through the slots: each once its relay core's writer has counted
    // it (its column, after `counted` earlier ones, in the head's count semaphore on this core), read under its slot's
    // transaction id so a unit waits only for its own read; send(u, buffer) puts it on the fabric. A head's slot is
    // released once its last column has been read.
    const auto stream = [&](uint32_t counted, const auto& selected, const auto& send) {
        uint32_t picked[relay_chunk_scan_max_heads_per_link];
        uint32_t picks = 0;
        for (uint32_t h = 0; h < num_heads; ++h) {
            if (selected(h)) {
                picked[picks++] = h;
            }
        }
        const uint32_t units = picks * vt;
        // The k-th streamed unit is column k % vt of the picked head k / vt.
        const auto unit = [&](uint32_t k) { return picked[k / vt] * vt + k % vt; };
        // Blackhole's data-movement RISCs cache L1: invalidate before each poll, as noc_semaphore_wait_min does.
        const auto ready = [&](uint32_t u) {
            invalidate_l1_cache();
            return dataflow_kernel_lib::addr_to_l1_ptr(get_semaphore(first_notify_semaphore_id + u / vt))[0] >=
                   counted + u % vt + 1;
        };
        uint32_t fetched = 0;
        for (uint32_t k = 0; k < units; ++k) {
            // Issue every read the free slots allow, waiting only for unit k itself.
            while (fetched < units && fetched < k + slots && (fetched == k || ready(unit(fetched)))) {
                while (!ready(unit(fetched))) {
                }
                if (fetched >= slots) {
                    // Unit fetched - slots last used this slot: its packets must have left L1.
                    noc_async_writes_flushed();
                }
                const uint32_t u = unit(fetched);
                const auto xy = head_xy(u);
                noc_async_read_set_trid(1 + fetched % slots);
                noc_async_read(
                    get_noc_addr(xy.x, xy.y, eout_address + column_offset(u)),
                    stage + (fetched % slots) * unit_bytes,
                    unit_bytes);
                ++fetched;
            }
            noc_async_read_barrier_with_trid(1 + k % slots);
            const uint32_t u = unit(k);
            if (u % vt == vt - 1) {
                release(u);
            }
            send(u, k % slots, stage + (k % slots) * unit_bytes);
        }
        noc_async_read_set_trid(0);
        noc_async_writes_flushed();
    };
    // A unit's packets, each `chunk_bytes` but the last.
    const auto chunk_size = [](uint32_t c) { return c + 1 == chunks ? unit_bytes - c * chunk_bytes : chunk_bytes; };
    // Unit u's column, `buffer`, into `column` on its head's relay core a fabric packet at a time (slot `slot`'s
    // headers), along `to` (1D: `hops` hops); the last packet increments `semaphore` there once the column has landed.
    const auto send_column =
        [&](auto* to, uint32_t u, uint32_t slot, uint32_t buffer, uint32_t column, uint32_t semaphore, uint32_t hops) {
            const auto xy = head_xy(u);
            for (uint32_t c = 0; c < chunks; ++c) {
                const uint64_t dst = get_noc_addr(xy.x, xy.y, column + c * chunk_bytes);
                if (c + 1 == chunks) {
                    fabric_unicast_noc_fused_unicast_with_atomic_inc(
                        to,
                        hdrs[slot][c],
                        buffer + c * chunk_bytes,
                        chunk_size(c),
                        NocUnicastAtomicIncFusedCommandHeader{dst, get_noc_addr(xy.x, xy.y, semaphore), 1, true},
                        hops);
                } else {
                    fabric_unicast_noc_unicast_write(
                        to, hdrs[slot][c], buffer + c * chunk_bytes, chunk_size(c), NocUnicastCommandHeader{dst}, hops);
                }
            }
        };
    const auto head_index = [&](uint32_t u) { return heads[u / vt].index; };

    if constexpr (Slab::enabled) {
        // This rank's heads of the slot's entry state, straight from the slab into their slots of the first rank's
        // landing buffer, a tile column per unit, counted in the arrival counter of the head's relay core there (the
        // first rank's reader waits for them as for a predecessor's columns). Nothing here waits on another rank; the
        // one sender of a link with a route to the first rank sends them.
        const uint32_t route = position != 0 && !zero_entry ? find_route(sp_size - position) : routes;
        if (route < routes) {
            const auto entry = TensorAccessor(entry_args, get_common_arg_val<uint32_t>(entry_arg));
            const uint32_t entry_base = Slab::entry_base(index);
            constexpr uint32_t tile_bytes = unit_bytes / kt;
            uint32_t sent = 0;
            for (uint32_t u = 0; u < num_heads * vt; ++u) {
                const uint32_t head = head_index(u);
                if (Slab::owner(head) != sp_rank) {
                    continue;
                }
                const uint32_t slot = sent % slots;
                if (sent >= slots) {
                    // The slot's previous packets must have left L1.
                    noc_async_writes_flushed();
                }
                const uint32_t buffer = stage + slot * unit_bytes;
                for (uint32_t r = 0; r < kt; ++r) {
                    noc_async_read_page(
                        entry_base + State::slab_tile(Slab::stored(head), r, u % vt), entry, buffer + r * tile_bytes);
                }
                noc_async_read_barrier();
                for (uint32_t c = 0; c < chunks; ++c) {
                    set_route(hdrs[slot][c], route);
                }
                send_column(
                    route_sender(route),
                    u,
                    slot,
                    buffer,
                    ein_landing + column_offset(u),
                    args->arrival_semaphore,
                    table[route].hops);
                ++sent;
            }
            noc_async_writes_flushed();
        }
    }

    if (relay) {
        auto* to_successor = &fabric.get(0).sender;
        for (uint32_t b = 0; b < slots; ++b) {
            for (uint32_t c = 0; c < chunks; ++c) {
                set_destination(hdrs[b][c], args->chip, args->mesh);
            }
        }
        const uint32_t landing = last ? final_landing : ein_landing;
        const uint32_t landed_semaphore = last ? args->final_semaphore : args->arrival_semaphore;
        // 1D routing: the connection leaves towards the successor's side of the line (2D ignores the hops).
        stream(
            0,
            [](uint32_t) { return true; },
            [&](uint32_t u, uint32_t slot, uint32_t buffer) {
                send_column(
                    to_successor, u, slot, buffer, landing + column_offset(u), landed_semaphore, args->successor_hops);
            });
    }

    const auto carries = [&](uint32_t h) { return (heads[h].carry_mask & (1u << args->direction)) != 0; };
    if (position == 0 && (Slab::enabled ? routes != 0 : carry_range != 0)) {
        // The final carry, a head's columns after its relay's on the relay's sender: each column into the head's
        // final-state slot of its relay core on every rank this sender reaches (the same core everywhere), counted
        // there in the final semaphore with the column's last packet.
        const auto destination = [&](uint32_t u, uint32_t c) {
            const auto xy = head_xy(u);
            return NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(xy.x, xy.y, final_landing + column_offset(u) + c * chunk_bytes),
                get_noc_addr(xy.x, xy.y, args->final_semaphore),
                1,
                true};
        };
        if constexpr (Slab::enabled) {
            // Each head's carry to the rank holding it only (the heads this sender carries are another rank's, on its
            // routes), one column per unit, along that rank's route.
            stream(relay ? vt : 0, carries, [&](uint32_t u, uint32_t slot, uint32_t buffer) {
                const uint32_t route = find_route((Slab::owner(head_index(u)) + sp_size - sp_rank) % sp_size);
                ASSERT(route < routes);
                for (uint32_t c = 0; c < chunks; ++c) {
                    set_route(hdrs[slot][c], route);
                }
                send_column(
                    route_sender(route),
                    u,
                    slot,
                    buffer,
                    final_landing + column_offset(u),
                    args->final_semaphore,
                    table[route].hops);
            });
        } else if constexpr (unicast_peers) {
            // Unicast: a slot's headers per unit and rank in flight, rerouted to the next rank once flushed.
            uint32_t group = 0;
            stream(relay ? vt : 0, carries, [&](uint32_t u, uint32_t slot, uint32_t buffer) {
                for (uint32_t peer = 0; peer < carry_range; ++peer) {
                    if (group != 0 && group % slots == 0) {
                        noc_async_writes_flushed();
                    }
                    auto* sender = route_sender(peer);
                    for (uint32_t c = 0; c < chunks; ++c) {
                        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[group % slots][c];
                        set_route(hdr, peer);
                        const auto command = destination(u, c);
                        if (c + 1 == chunks) {
                            fabric_unicast_noc_fused_unicast_with_atomic_inc(
                                sender, hdr, buffer + c * chunk_bytes, chunk_size(c), command, 1);
                        } else {
                            fabric_unicast_noc_unicast_write(
                                sender,
                                hdr,
                                buffer + c * chunk_bytes,
                                chunk_size(c),
                                NocUnicastCommandHeader{command.noc_address},
                                1);
                        }
                    }
                    ++group;
                }
            });
        } else {
            uint8_t range[1] = {carry_range};
            for (uint32_t b = 0; b < slots; ++b) {
                for (uint32_t c = 0; c < chunks; ++c) {
                    fabric_set_mcast_route(fabric, hdrs[b][c], range, 0);
                    if (c + 1 == chunks) {
                        fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<
                            UnicastFusedAtomicIncUpdateMask::Val | UnicastFusedAtomicIncUpdateMask::Flush |
                            UnicastFusedAtomicIncUpdateMask::PayloadSize>(
                            hdrs[b][c],
                            1,
                            range[0],
                            NocUnicastAtomicIncFusedCommandHeader{0, 0, 1, true},
                            chunk_size(c));
                    } else {
                        fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
                            hdrs[b][c], 1, range[0], nullptr, chunk_size(c));
                    }
                }
            }
            auto* sender = &fabric.get(0).sender;
            stream(relay ? vt : 0, carries, [&](uint32_t u, uint32_t slot, uint32_t buffer) {
                for (uint32_t c = 0; c < chunks; ++c) {
                    const auto command = destination(u, c);
                    if (c + 1 == chunks) {
                        fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<
                            UnicastFusedAtomicIncUpdateMask::WriteDstAddr |
                            UnicastFusedAtomicIncUpdateMask::SemaphoreAddr>(
                            sender, hdrs[slot][c], buffer + c * chunk_bytes, command);
                    } else {
                        fabric_multicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                            sender,
                            hdrs[slot][c],
                            buffer + c * chunk_bytes,
                            NocUnicastCommandHeader{command.noc_address});
                    }
                }
            });
        }
    }
    close_connections(fabric);
    noc_async_atomic_barrier();
}
