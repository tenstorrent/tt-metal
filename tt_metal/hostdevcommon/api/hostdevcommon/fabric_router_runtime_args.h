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
// A visitor has two functions, one for each form a field can take. Each is given the label of its words:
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

#include "hostdevcommon/fabric_router_shape.h"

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
    DOWNSTREAM_PRODUCER_CURSOR,         // per VC and downstream, without stream registers: the downstream channel's
                                        // producer-cursor block
    TEARDOWN_SEMAPHORE,                 // per sender channel: the downstream connection's teardown semaphore
    RELAY_PRESENT,                      // UDM: the host connected a relay
    RELAY_BUFFER_BASE,                  // UDM, with a relay: the relay's first slot
    RELAY_NOC_X,
    RELAY_NOC_Y,
    RELAY_REGISTRATION_ADDR,
    RELAY_LOCATION_INFO_ADDR,
    RELAY_FREE_SLOTS_STREAM_ID,
    RELAY_TEARDOWN_WORD,
    INTER_DOMAIN_RELAY_BUFFER_BASE,           // a relaying inter-domain router: the live router's relay sender's first slot
    INTER_DOMAIN_RELAY_NOC_X,                 // that router's NoC x
    INTER_DOMAIN_RELAY_NOC_Y,                 // and y
    INTER_DOMAIN_RELAY_REGISTRATION_ADDR,     // the relay sender's connection handshake word
    INTER_DOMAIN_RELAY_LOCATION_INFO_ADDR,    // the relay sender's location-info block for this connection
    INTER_DOMAIN_RELAY_TEARDOWN_WORD,         // the connection's teardown word on this router (never closed)
    INTER_DOMAIN_RX_RELAY_NOC_X,              // a receive relay: the other router's NoC x
    INTER_DOMAIN_RX_RELAY_NOC_Y,              // and y
    INTER_DOMAIN_RX_RELAY_FIRST_SLOT,         // on an aux router: the owner's receive relay's first slot (0 on an owner)
};

// A word's label: what it is, and for the per-VC words which VC's block it's in (0 otherwise).
struct RouterRuntimeArgLabel {
    RouterRuntimeArg arg;
    uint8_t vc;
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
    std::array<uint32_t, N> producer_cursors;  // visited without stream registers only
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

// The inter-domain relay block: an inter-domain router whose link is down relays all it sends over the NoC into the
// relay sender (VC0) of a same-side router whose link is live (routing plane mismatch, scenario 1).
struct RouterInterDomainRelay {
    uint32_t first_slot_addr;  // the relay sender's first slot
    uint32_t noc_x;            // the live router's NoC coordinate
    uint32_t noc_y;
    uint32_t registration;     // the relay sender's connection handshake word
    uint32_t location_info;    // the relay sender's location-info block for this connection
    // A word on this router the host reserves for the connection (the UDM relay's buffer-index word, which a non-UDM
    // router does not use). It is the connection's teardown word; the relay lasts the router's lifetime.
    uint32_t teardown_word;
};

// The inter-domain receive relay block (routing plane mismatch, scenario 4): an aux router (a live link on no routing
// plane) copies everything it receives over the NoC into the receive relay (the idle VC0 receiver channel) of a
// same-side router owning a plane, which credits it back.
struct RouterInterDomainReceiveRelay {
    uint32_t noc_x;            // the other router's NoC coordinate: the owner's on an aux router, the aux's on an owner
    uint32_t noc_y;
    uint32_t first_slot_addr;  // on an aux router, the owner's receive relay's first slot; 0 on an owner
};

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
    RouterInterDomainRelay inter_domain_relay{};  // visited on a relaying or splitting inter-domain router only
    RouterInterDomainReceiveRelay inter_domain_receive_relay{};  // visited on an aux router or its owner only
};

// Visits one VC's downstream block. `Block` is a RouterDownstreamBlock (const for a visitor that only reads values)
// whose arrays hold at least n. `software_credits` is the shape's.
template <typename Visitor, typename Block>
inline __attribute__((always_inline)) void walk_router_downstream_block(
    Visitor& visit, Block& b, uint8_t vc, uint32_t n, bool software_credits) {
    visit.word({RouterRuntimeArg::DOWNSTREAM_MASK, vc}, b.mask);
    visit.array({RouterRuntimeArg::DOWNSTREAM_BUFFER_BASE, vc}, b.first_slot_addrs, n);
    visit.word({RouterRuntimeArg::DOWNSTREAM_NOC_X, vc}, b.noc_x);
    visit.word({RouterRuntimeArg::DOWNSTREAM_NOC_Y, vc}, b.noc_y);
    visit.array({RouterRuntimeArg::DOWNSTREAM_REGISTRATION_ADDR, vc}, b.registration, n);
    visit.array({RouterRuntimeArg::DOWNSTREAM_LOCATION_INFO_ADDR, vc}, b.location_info, n);
    if (software_credits) {
        visit.array({RouterRuntimeArg::DOWNSTREAM_PRODUCER_CURSOR, vc}, b.producer_cursors, n);
    }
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

// Visits the inter-domain relay block. `Relay` is a RouterInterDomainRelay (const for a visitor that only reads).
template <typename Visitor, typename Relay>
inline __attribute__((always_inline)) void walk_router_inter_domain_relay_block(Visitor& visit, Relay& r) {
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RELAY_BUFFER_BASE, 0}, r.first_slot_addr);
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RELAY_NOC_X, 0}, r.noc_x);
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RELAY_NOC_Y, 0}, r.noc_y);
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RELAY_REGISTRATION_ADDR, 0}, r.registration);
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RELAY_LOCATION_INFO_ADDR, 0}, r.location_info);
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RELAY_TEARDOWN_WORD, 0}, r.teardown_word);
}

// Visits the inter-domain receive relay block. `Relay` is a RouterInterDomainReceiveRelay (const for a visitor that only
// reads).
template <typename Visitor, typename Relay>
inline __attribute__((always_inline)) void walk_router_inter_domain_receive_relay_block(Visitor& visit, Relay& r) {
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RX_RELAY_NOC_X, 0}, r.noc_x);
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RX_RELAY_NOC_Y, 0}, r.noc_y);
    visit.word({RouterRuntimeArg::INTER_DOMAIN_RX_RELAY_FIRST_SLOT, 0}, r.first_slot_addr);
}

// The roles of the ERISC the args go to (router_common.hpp is_sender_role / is_receiver_role). Each block goes only to
// an ERISC whose role reads it, so the router fits the ACTIVE_ETH kernel config buffer. A single-ERISC router has both
// roles; channel trimming may leave an ERISC neither, and it then gets no args.
struct RouterRoles {
    bool sender = true;
    bool receiver = true;
};

// Visits the router's runtime args for an ERISC with `roles`, in the order they're packed. The router's shape sizes
// every block.
//
// `Args` is a RouterRuntimeArgStorage sized at least as large as the shape.
template <typename Visitor, typename Args>
inline __attribute__((always_inline)) void walk_router_runtime_args(
    Visitor& visit, Args& a, RouterShape shape, RouterRoles roles = {}) {
    // Sender role: the per-sender-channel connection semaphores and buffer-index semaphores.
    if (roles.sender) {
        visit.array(
            {RouterRuntimeArg::SENDER_CONNECTION_SEMAPHORE, 0}, a.connection_semaphores, shape.max_sender_channels);
        visit.array(
            {RouterRuntimeArg::SENDER_BUFFER_INDEX_SEMAPHORE, 0}, a.producer_cursors, shape.max_sender_channels);
    }

    if (roles.receiver) {
        // VC downstream blocks. Always visit VC0's downstream block, and VC1's and VC2's when the shape has them.
        walk_router_downstream_block(visit, a.vc0_args, 0, shape.downstreams_vc0, shape.software_credits);
        if (shape.has_vc1) {
            walk_router_downstream_block(visit, a.vc1_args, 1, shape.downstreams_vc1, shape.software_credits);
        }
        if (shape.vc2_forwards) {
            walk_router_downstream_block(visit, a.vc2_args, 2, shape.downstreams_vc2, shape.software_credits);
        }

        // The per-sender-channel teardown semaphores.
        visit.array({RouterRuntimeArg::TEARDOWN_SEMAPHORE, 0}, a.teardown_sems, shape.max_sender_channels);

        // The relay block (UDM only).
        if (shape.udm_mode) {
            walk_router_relay_block(visit, a.relay);
        }
    }

    // Sender role: the inter-domain relay block (a relaying or splitting inter-domain router only).
    if (roles.sender && shape.inter_domain_relay) {
        walk_router_inter_domain_relay_block(visit, a.inter_domain_relay);
    }

    // Receiver role: the inter-domain receive relay block (an aux router or its owner only).
    if (roles.receiver && shape.inter_domain_receive_relay) {
        walk_router_inter_domain_receive_relay_block(visit, a.inter_domain_receive_relay);
    }
}

}  // namespace tt::tt_fabric
