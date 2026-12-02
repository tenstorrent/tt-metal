// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The fabric router's runtime args, in the order they're packed. The order is written once, in
// walk_router_runtime_args. The walk moves no data itself: it calls a visitor once per field, and the visitor decides
// what to do with it. Each user passes its own visitor and its own storage (the struct holding the values):
//
// - the router kernel reads each word into its RuntimeArgs (router_init.hpp, read_runtime_args)
// - the builder packs words from a host struct (erisc_datamover_builder.cpp, get_runtime_args)
// - the fabric manifest labels each word
//
// A visitor has two functions, one for each shape a field can take. Each is given the label of its words:
//
//   word(label, value)           // one word, held in a scalar member
//   array(label, values, count)  // count words, values[0..count), all with this label
//
// Example. A walk over storage { mask; bases[2]; } that calls
//
//   visit.word(MASK, s.mask);
//   visit.array(BASE, s.bases, 2);
//
// covers three packed words: [mask, bases[0], bases[1]]. With the words [5, 100, 104]:
//
//   - the kernel's visitor reads them into storage:            s.mask = 5, s.bases = {100, 104}
//   - the builder's visitor writes storage out as words:       from s = { 5, {100, 104} }, packs [5, 100, 104]
//   - the manifest's visitor records labels, with no storage:  (MASK, 5), (BASE, 100), (BASE, 104)

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tt::tt_fabric {

enum class RouterRuntimeArg : uint8_t {
    SENDER_CONNECTION_SEMAPHORE,        // per sender channel: the semaphore a worker's connection request lands on
    SENDER_BUFFER_INDEX_SEMAPHORE,      // per sender channel: the semaphore holding the worker's buffer index
    DOWNSTREAM_MASK,                    // per VC: the downstream routers this router forwards to, one bit per direction
    DOWNSTREAM_BUFFER_BASE,             // per VC and downstream: the downstream channel's first slot
    DOWNSTREAM_NOC_X,                   // per VC
    DOWNSTREAM_NOC_Y,                   // per VC
    DOWNSTREAM_REGISTRATION_ADDR,       // per VC and downstream: the downstream channel's connection handshake word
    DOWNSTREAM_LOCATION_INFO_ADDR,      // per VC and downstream: the downstream channel's location-info block
    TEARDOWN_SEMAPHORE,                 // per sender channel: the downstream connection's teardown semaphore
    RELAY_PRESENT,                      // UDM: the host connected a relay
    RELAY_BUFFER_BASE,                  // UDM, with a relay: the relay's first slot
    RELAY_NOC_X,
    RELAY_NOC_Y,
    RELAY_REGISTRATION_ADDR,
    RELAY_LOCATION_INFO_ADDR,
    RELAY_FREE_SLOTS_STREAM_ID,
    RELAY_TEARDOWN_WORD,
};

// A word's label: what it is, and for the per-VC words which VC's block it's in (0 otherwise).
struct RouterRuntimeArgLabel {
    RouterRuntimeArg arg;
    uint8_t vc;
};

// What sizes the walk. The builder and the kernel must agree on every field.
struct RouterRuntimeArgCounts {
    uint32_t max_sender_channels;  // length of each per-sender-channel block
    uint32_t downstreams_vc0;      // N per VC: the size of that VC's downstream block (VC0's block is always packed)
    uint32_t downstreams_vc1;
    uint32_t downstreams_vc2;
    bool has_vc1;   // whether VC1's downstream block is packed
    bool has_vc2;   // whether VC2's downstream block is packed
    bool udm_mode;  // whether the relay block is packed
};

// One VC's downstream block: the connection to the downstream routers this router forwards to on that VC. Entries are
// dense, in the order of the mask's set bits; the arrays hold N entries.
template <size_t N>
struct RouterDownstreamBlock {
    uint32_t mask;                              // the connected downstream entries, one bit each
    std::array<uint32_t, N> first_slot_addrs;
    uint32_t noc_x;                             // the downstream routers' NoC x, 8 bits per dense entry
    uint32_t noc_y;                             // and y
    std::array<uint32_t, N> registration;
    std::array<uint32_t, N> location_info;
};

// The relay block (UDM): the connection to the relay, a Tensix kernel that does this chip's NoC work for packets the
// router delivers here.
struct RouterRelay {
    uint32_t present;            // the host connected a relay (every UDM router but a dispatch link's)
    uint32_t first_slot_addr;    // the relay's first slot
    uint32_t noc_x;
    uint32_t noc_y;
    uint32_t registration;       // the relay's connection handshake word
    uint32_t location_info;      // the relay's location-info block for this connection
    uint32_t free_slots_stream;  // the relay's free-slots register
    // A word on this router the host reserves for the relay connection (its buffer index; unused by a persistent
    // connection). It is the connection's teardown word: the open writes its address to the relay and zeroes it, and
    // the relay would ack a close there, which never comes.
    uint32_t teardown_word;
};

// The relay storage of a router that is never in UDM mode: no members, and the walk visits nothing for it.
struct RouterNoRelay {};

// All of a router's runtime args. MaxSenders sizes the per-sender-channel arrays, N0..N2 the VC downstream blocks
// (the VC1 and VC2 blocks are present even when the walk doesn't visit them), and HasRelay picks the relay storage.
template <size_t MaxSenders, size_t N0, size_t N1, size_t N2, bool HasRelay>
struct RouterRuntimeArgStorage {
    std::array<uint32_t, MaxSenders> connection_semaphores;
    std::array<uint32_t, MaxSenders> producer_cursors;
    RouterDownstreamBlock<N0> vc0_args;
    RouterDownstreamBlock<N1> vc1_args;
    RouterDownstreamBlock<N2> vc2_args;
    std::array<uint32_t, MaxSenders> teardown_sems;
    [[no_unique_address]] std::conditional_t<HasRelay, RouterRelay, RouterNoRelay> relay;
};

// Visits one VC's downstream block. `Block` is a RouterDownstreamBlock (const for a visitor that only reads values)
// whose arrays hold at least n.
template <typename Visitor, typename Block>
inline __attribute__((always_inline)) void walk_router_downstream_block(
    Visitor& visit, Block& b, uint8_t vc, uint32_t n) {
    visit.word({RouterRuntimeArg::DOWNSTREAM_MASK, vc}, b.mask);
    visit.array({RouterRuntimeArg::DOWNSTREAM_BUFFER_BASE, vc}, b.first_slot_addrs, n);
    visit.word({RouterRuntimeArg::DOWNSTREAM_NOC_X, vc}, b.noc_x);
    visit.word({RouterRuntimeArg::DOWNSTREAM_NOC_Y, vc}, b.noc_y);
    visit.array({RouterRuntimeArg::DOWNSTREAM_REGISTRATION_ADDR, vc}, b.registration, n);
    visit.array({RouterRuntimeArg::DOWNSTREAM_LOCATION_INFO_ADDR, vc}, b.location_info, n);
}

// Visits the relay block (UDM only). `Relay` is a RouterRelay, and RouterNoRelay picks the overload below, which visits
// nothing.
template <typename Visitor, typename Relay>
inline __attribute__((always_inline)) void walk_router_relay_block(Visitor& visit, Relay& r) {
    visit.word({RouterRuntimeArg::RELAY_PRESENT, 0}, r.present);
    if (r.present) {
        visit.word({RouterRuntimeArg::RELAY_BUFFER_BASE, 0}, r.first_slot_addr);
        visit.word({RouterRuntimeArg::RELAY_NOC_X, 0}, r.noc_x);
        visit.word({RouterRuntimeArg::RELAY_NOC_Y, 0}, r.noc_y);
        visit.word({RouterRuntimeArg::RELAY_REGISTRATION_ADDR, 0}, r.registration);
        visit.word({RouterRuntimeArg::RELAY_LOCATION_INFO_ADDR, 0}, r.location_info);
        visit.word({RouterRuntimeArg::RELAY_FREE_SLOTS_STREAM_ID, 0}, r.free_slots_stream);
        visit.word({RouterRuntimeArg::RELAY_TEARDOWN_WORD, 0}, r.teardown_word);
    }
}

template <typename Visitor>
inline __attribute__((always_inline)) void walk_router_relay_block(Visitor& /*visit*/, RouterNoRelay& /*r*/) {}

// Visits all of the router's runtime args, in the order they're packed. The counts size every block.
//
// `Args` is a RouterRuntimeArgStorage sized at least as large as the counts.
template <typename Visitor, typename Args>
inline __attribute__((always_inline)) void walk_router_runtime_args(
    Visitor& visit, Args& a, RouterRuntimeArgCounts counts) {
    // The per-sender-channel connection semaphores and buffer-index semaphores.
    visit.array(
        {RouterRuntimeArg::SENDER_CONNECTION_SEMAPHORE, 0}, a.connection_semaphores, counts.max_sender_channels);
    visit.array(
        {RouterRuntimeArg::SENDER_BUFFER_INDEX_SEMAPHORE, 0}, a.producer_cursors, counts.max_sender_channels);

    // VC downstream blocks. Always visit VC0's downstream block, and VC1's and VC2's when counts has them.
    walk_router_downstream_block(visit, a.vc0_args, 0, counts.downstreams_vc0);
    if (counts.has_vc1) {
        walk_router_downstream_block(visit, a.vc1_args, 1, counts.downstreams_vc1);
    }
    if (counts.has_vc2) {
        walk_router_downstream_block(visit, a.vc2_args, 2, counts.downstreams_vc2);
    }

    // The per-sender-channel teardown semaphores.
    visit.array({RouterRuntimeArg::TEARDOWN_SEMAPHORE, 0}, a.teardown_sems, counts.max_sender_channels);

    // The relay block (UDM only).
    if (counts.udm_mode) {
        walk_router_relay_block(visit, a.relay);
    }
}

}  // namespace tt::tt_fabric
