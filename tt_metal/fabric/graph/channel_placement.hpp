// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Placement of one router's allocated channels in its buffer region, and an independent validator.
//
// place() lays the channels out contiguously from the region's base, in bank order:
//   1. senders, VC by VC (ascending), each VC's in channel_order() with dense indices from 0: the VC0
//      worker first (index 0: non-Tensix cores, mux mode and the connection table assume it), then host RDMA,
//      forwarding by origin in E, W, N, S, Z order, then send relays;
//   2. wire receivers by their fabric-wide wire position (ChannelInventory::wire), the index being that position. Only
//      receivers with storage are placed; an excluded receiver (a down link's placeholder, a non-VC2 receiver on an
//      inter-domain link) holds no bytes and does not shift any other receiver's position;
//   3. local queues (receive relays), in key order, indexed from 0.
// Each channel takes slots * slot_bytes.
//
// place() refuses a budget whose region start is not 32 B aligned or whose slot size is not a multiple of 16 B: the
// router config aligns its buffer region to FabricEriscDatamoverConfig::buffer_alignment (32 B), and the fabric's slot
// size keeps every base on the 16 B the device requires.
//
// validate() checks a layout against its budget and the inventory without trusting place() (empty: valid):
//   - addressing: the region start 32 B aligned; slot_bytes and every base 16 B aligned; the last slot's
//     address / 16 < 65536;
//   - bounds: every channel inside [buffer_base, buffer_end); no two overlap; the bytes used fit the region and
//     bytes_used / bytes_free account for it;
//   - protocol ceilings: router-local sender positions (VC0, VC1, VC2 order) < 16, at most 3 VCs (ids 0..2), at most 4
//   downstream entries per VC per receiver on its own plane and, on VC2, 4 more on the
//     partner plane (the inter-domain scatter bank) (downstream_entries()), slots in [2, 127];
//   - banks: each VC's sender indices are the senders' channel_order(), so dense from 0 with
//     the VC0 worker at 0; wire receivers at their wire position; each local queue's index is its rank in the router's
//     canonical queue order (ChannelInventory::queues, key order), so in range, unique and dense;
//   - coverage: every owned channel of the router with storage is placed exactly once; nothing else is placed; no
//     excluded channel holds bytes;
//   - exclusions: the layout records exactly the router's owned channels without storage, each once, with the
//     inventory's non-blank reason.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "channel_allocator.hpp"
#include "channel_inventory.hpp"
#include "router_limits.hpp"

namespace tt::tt_fabric::graph {

// A router's channel buffer region (the router config's), and the fabric's one slot size.
struct RouterBudget {
    uint32_t buffer_base = 0;
    uint32_t buffer_end = 0;  // exclusive
    uint32_t slot_bytes = 0;

    uint32_t slots() const { return slot_bytes == 0 ? 0 : (buffer_end - buffer_base) / slot_bytes; }
};

struct PlacedChannel {
    enum class Bank : uint8_t { Sender, Receiver, LocalQueue };

    ChannelKey key;
    Bank bank = Bank::Sender;
    uint32_t vc = 0;
    uint32_t index = 0;  // senders: canonical rank within the VC; receivers: the wire position; local queues: rank
    uint32_t base = 0;
    uint32_t slots = 0;
};

struct RouterLayout {
    RouterKey router;
    std::vector<PlacedChannel> channels;                       // in address order
    std::vector<std::pair<ChannelKey, std::string>> excluded;  // no storage, and why
    uint32_t bytes_used = 0;
    uint32_t bytes_free = 0;
};

RouterLayout place(const RouterAllocation& allocation, const ChannelInventory& inventory, const RouterBudget& budget);

// Lookups built once per inventory, so that validating a router walks only its own channels and a receiver's
// downstream entries only its actual edges: validating every router of a fabric is linear in the inventory. Build it
// again after changing the inventory; its use checks the channel count.
struct InventoryLookup {
    std::map<RouterKey, std::vector<size_t>> by_router;   // a router's positions in ChannelInventory::channels
    std::unordered_map<ChannelIndex, size_t> by_channel;  // graph channel index -> position in channels
    size_t size = 0;                                      // the inventory's channel count
};
InventoryLookup index_inventory(const ChannelInventory& inventory);

// A receiver's downstream entries: the channels on other routers of its chip that it forwards or relays into (its
// edges in the graph, NoC writes), grouped by the downstream channel's VC, each VC's in key order. Local delivery, the
// receiver's own router and a receive relay's queue (a relay, not an entry) are not entries. A down-plane scatter
// counts each plane's sender as its own entry.
std::map<uint32_t, std::vector<ChannelKey>> downstream_entries(
    const ChannelInventory& inventory, const InventoryLookup& lookup, const ChannelKey& receiver);

std::vector<std::string> validate(
    const RouterLayout& layout,
    const RouterBudget& budget,
    const ChannelInventory& inventory,
    const InventoryLookup& lookup);

// One-off forms that index the inventory on each call: for a single router or receiver. To validate many routers,
// build the lookup once.
std::map<uint32_t, std::vector<ChannelKey>> downstream_entries(
    const ChannelInventory& inventory, const ChannelKey& receiver);
std::vector<std::string> validate(
    const RouterLayout& layout, const RouterBudget& budget, const ChannelInventory& inventory);

}  // namespace tt::tt_fabric::graph
