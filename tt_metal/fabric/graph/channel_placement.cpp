// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_placement.hpp"

#include <algorithm>
#include <set>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

namespace placement_detail {  // named: the fabric library builds in unity batches

bool is_sender(ChannelRole role) {
    return role == ChannelRole::Injection || role == ChannelRole::Forwarding || role == ChannelRole::SendRelay;
}

std::string_view bank_name(PlacedChannel::Bank bank) {
    switch (bank) {
        case PlacedChannel::Bank::Sender: return "sender";
        case PlacedChannel::Bank::Receiver: return "receiver";
        case PlacedChannel::Bank::LocalQueue: return "local queue";
    }
    return "";
}

PlacedChannel::Bank bank_of(ChannelRole role) {
    if (is_sender(role)) {
        return PlacedChannel::Bank::Sender;
    }
    return role == ChannelRole::Receiver ? PlacedChannel::Bank::Receiver : PlacedChannel::Bank::LocalQueue;
}

bool is_vc0_worker(const ChannelKey& key) {
    return key.vc == 0 && key.role == ChannelRole::Injection && key.endpoint == InjectionEndpoint::Worker;
}

}  // namespace placement_detail

RouterLayout place(const RouterAllocation& allocation, const ChannelInventory& inventory, const RouterBudget& budget) {
    TT_FATAL(budget.buffer_end >= budget.buffer_base, "fabric graph: buffer region ends before it starts");
    TT_FATAL(
        budget.buffer_base % kRegionAlignment == 0,
        "fabric graph: buffer region start {:#x} is not {} B aligned",
        budget.buffer_base,
        kRegionAlignment);
    TT_FATAL(
        budget.slot_bytes > 0 && budget.slot_bytes % kSlotAlignment == 0,
        "fabric graph: slot size {} B is not a positive multiple of {} B",
        budget.slot_bytes,
        kSlotAlignment);
    std::vector<PlacedChannel> senders;
    std::vector<PlacedChannel> receivers;
    std::vector<PlacedChannel> queues;
    for (const auto& c : allocation.channels) {  // canonical order
        TT_FATAL(c.key.router == allocation.router, "fabric graph: {} allocated on another router", to_string(c.key));
        TT_FATAL(inventory.contains(c.key), "fabric graph: {} is not in the inventory", to_string(c.key));
        PlacedChannel p{.key = c.key, .bank = placement_detail::bank_of(c.key.role), .vc = c.key.vc, .slots = c.slots};
        switch (p.bank) {
            case PlacedChannel::Bank::Sender: senders.push_back(p); break;
            case PlacedChannel::Bank::Receiver: {
                const auto position =
                    c.key.vc < inventory.wire.by_vc.size() ? inventory.wire.by_vc[c.key.vc] : std::optional<uint32_t>{};
                TT_FATAL(position.has_value(), "fabric graph: {} has no wire position", to_string(c.key));
                p.index = *position;
                receivers.push_back(p);
                break;
            }
            case PlacedChannel::Bank::LocalQueue: queues.push_back(p); break;
        }
    }
    // senders: VC by VC, canonical order within a VC (the worker first), dense indices
    std::stable_sort(senders.begin(), senders.end(), [](const auto& a, const auto& b) { return a.vc < b.vc; });
    std::map<uint32_t, uint32_t> next;
    for (auto& s : senders) {
        s.index = next[s.vc]++;
    }
    std::sort(receivers.begin(), receivers.end(), [](const auto& a, const auto& b) { return a.index < b.index; });
    std::sort(queues.begin(), queues.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    for (uint32_t i = 0; i < queues.size(); ++i) {
        queues[i].index = i;
    }

    RouterLayout layout{.router = allocation.router, .excluded = allocation.excluded};
    uint32_t base = budget.buffer_base;
    for (auto* bank : {&senders, &receivers, &queues}) {
        for (auto& p : *bank) {
            p.base = base;
            base += p.slots * budget.slot_bytes;
            layout.channels.push_back(p);
        }
    }
    layout.bytes_used = base - budget.buffer_base;
    const uint32_t region = budget.buffer_end - budget.buffer_base;
    layout.bytes_free = layout.bytes_used <= region ? region - layout.bytes_used : 0;
    return layout;
}

InventoryLookup index_inventory(const ChannelInventory& inventory) {
    InventoryLookup lookup{.size = inventory.channels.size()};
    lookup.by_channel.reserve(inventory.channels.size());
    for (size_t i = 0; i < inventory.channels.size(); ++i) {
        const auto& f = inventory.channels[i];
        lookup.by_router[f.key.router].push_back(i);
        const auto [it, fresh] = lookup.by_channel.emplace(f.channel, i);
        TT_FATAL(
            fresh,
            "fabric graph: {} and {} share channel index {}",
            to_string(inventory.channels[it->second].key),
            to_string(f.key),
            f.channel);
    }
    return lookup;
}

std::map<uint32_t, std::vector<ChannelKey>> downstream_entries(
    const ChannelInventory& inventory, const InventoryLookup& lookup, const ChannelKey& receiver) {
    TT_FATAL(lookup.size == inventory.channels.size(), "fabric graph: the inventory lookup is stale");
    const auto& rx = inventory.at(receiver);
    std::map<uint32_t, std::set<ChannelKey>> entries;  // a repeated edge is one entry
    for (const ChannelIndex d : rx.downstream) {
        const auto it = lookup.by_channel.find(d);
        if (it == lookup.by_channel.end()) {
            continue;
        }
        const auto& f = inventory.channels[it->second];
        // a receive relay's queue is a relay, not a bank entry (channel_layout.hpp)
        if (!(f.key.router == receiver.router) && f.key.router.node == receiver.router.node &&
            f.key.role != ChannelRole::ReceiveRelay) {
            entries[f.key.vc].insert(f.key);
        }
    }
    std::map<uint32_t, std::vector<ChannelKey>> out;
    for (auto& [vc, keys] : entries) {
        out[vc].assign(keys.begin(), keys.end());  // key order
    }
    return out;
}

std::map<uint32_t, std::vector<ChannelKey>> downstream_entries(
    const ChannelInventory& inventory, const ChannelKey& receiver) {
    return downstream_entries(inventory, index_inventory(inventory), receiver);
}

std::vector<std::string> validate(
    const RouterLayout& layout, const RouterBudget& budget, const ChannelInventory& inventory) {
    return validate(layout, budget, inventory, index_inventory(inventory));
}

std::vector<std::string> validate(
    const RouterLayout& layout,
    const RouterBudget& budget,
    const ChannelInventory& inventory,
    const InventoryLookup& lookup) {
    TT_FATAL(lookup.size == inventory.channels.size(), "fabric graph: the inventory lookup is stale");
    std::vector<std::string> problems;
    const auto fail = [&](std::string message) { problems.push_back(to_string(layout.router) + ": " + message); };
    const uint64_t region = budget.buffer_end >= budget.buffer_base ? budget.buffer_end - budget.buffer_base : 0;

    // ---- addressing and bounds
    if (budget.buffer_base % kRegionAlignment != 0) {
        fail(fmt::format("buffer region start {:#x} is not {} B aligned", budget.buffer_base, kRegionAlignment));
    }
    if (budget.slot_bytes == 0 || budget.slot_bytes % kSlotAlignment != 0) {
        fail(fmt::format("slot size {} B is not a positive multiple of {} B", budget.slot_bytes, kSlotAlignment));
    }
    uint64_t used = 0;
    for (const auto& p : layout.channels) {
        const std::string id = to_string(p.key);
        const uint64_t bytes = uint64_t{p.slots} * budget.slot_bytes;
        used += bytes;
        if (p.base % kSlotAlignment != 0) {
            fail(fmt::format("{} base {:#x} is not {} B aligned", id, p.base, kSlotAlignment));
        }
        if (p.slots > 0) {
            const uint64_t last = p.base + uint64_t{p.slots - 1} * budget.slot_bytes;
            if (last / kSlotAlignment >= kMaxSlotAddressUnits) {
                fail(fmt::format("{} last slot address {:#x} / 16 does not fit 16 bits", id, last));
            }
        }
        if (p.base < budget.buffer_base || p.base + bytes > budget.buffer_end) {
            fail(fmt::format(
                "{} [{:#x}, {:#x}) is outside the buffer region [{:#x}, {:#x})",
                id,
                p.base,
                p.base + bytes,
                budget.buffer_base,
                budget.buffer_end));
        }
        if (p.slots < kMinChannelSlots || p.slots > kMaxChannelSlots) {
            fail(fmt::format("{} has {} slots, outside [{}, {}]", id, p.slots, kMinChannelSlots, kMaxChannelSlots));
        }
    }
    std::vector<const PlacedChannel*> by_base;
    for (const auto& p : layout.channels) {
        if (p.slots > 0) {
            by_base.push_back(&p);
        }
    }
    std::sort(by_base.begin(), by_base.end(), [](const auto* a, const auto* b) { return a->base < b->base; });
    for (size_t i = 1; i < by_base.size(); ++i) {
        const auto& a = *by_base[i - 1];
        if (uint64_t{a.base} + uint64_t{a.slots} * budget.slot_bytes > by_base[i]->base) {
            fail(fmt::format("{} overlaps {}", to_string(a.key), to_string(by_base[i]->key)));
        }
    }
    if (used > region) {
        fail(fmt::format("{} B used exceed the {} B region", used, region));
    }
    if (layout.bytes_used != used || uint64_t{layout.bytes_used} + layout.bytes_free != region) {
        fail(fmt::format(
            "bytes used {} and free {} do not account for {} B placed in a {} B region",
            layout.bytes_used,
            layout.bytes_free,
            used,
            region));
    }

    // ---- protocol ceilings and banks
    std::set<uint32_t> vcs;
    std::map<uint32_t, std::vector<const PlacedChannel*>> senders;  // by VC
    std::vector<const PlacedChannel*> queues;
    for (const auto& p : layout.channels) {
        const std::string id = to_string(p.key);
        vcs.insert(p.vc);
        if (p.vc != p.key.vc || p.vc >= kMaxVcs) {
            fail(fmt::format("{} is placed on VC {} (VC ids 0..{})", id, p.vc, kMaxVcs - 1));
        }
        if (p.bank != placement_detail::bank_of(p.key.role)) {
            fail(fmt::format("{} is placed in the {} bank", id, placement_detail::bank_name(p.bank)));
        }
        if (p.bank == PlacedChannel::Bank::Sender) {
            senders[p.vc].push_back(&p);
        } else if (p.bank == PlacedChannel::Bank::LocalQueue) {
            queues.push_back(&p);
        } else if (p.bank == PlacedChannel::Bank::Receiver) {
            const auto position =
                p.vc < inventory.wire.by_vc.size() ? inventory.wire.by_vc[p.vc] : std::optional<uint32_t>{};
            if (!position.has_value() || p.index != *position) {
                fail(fmt::format("{} is at receiver position {}, not its wire position", id, p.index));
            }
        }
        if (p.bank != PlacedChannel::Bank::Sender && inventory.contains(p.key)) {
            for (const auto& [vc, entries] : downstream_entries(inventory, lookup, p.key)) {
                // two banks of kMaxDownstreamPerVc: the VC's own (the receiver's plane) and, for VC2, the inter-domain
                // scatter bank (the partner plane: router_downstream.hpp vc2_scatter)
                const auto scatter =
                    static_cast<size_t>(std::count_if(entries.begin(), entries.end(), [&](const ChannelKey& k) {
                        return k.router.plane != p.key.router.plane;
                    }));
                const size_t own = entries.size() - scatter;
                if (own > kMaxDownstreamPerVc) {
                    fail(fmt::format(
                        "{} has {} downstream entries on VC {} (at most {})", id, own, vc, kMaxDownstreamPerVc));
                }
                if (scatter > 0 && vc != 2) {
                    fail(fmt::format(
                        "{} has {} downstream entries on another plane on VC {} (only VC2 scatters)", id, scatter, vc));
                } else if (scatter > kMaxDownstreamPerVc) {
                    fail(fmt::format(
                        "{} has {} scatter entries on VC 2 (at most {})", id, scatter, kMaxDownstreamPerVc));
                }
            }
        }
    }
    if (vcs.size() > kMaxVcs) {
        fail(fmt::format("{} VCs (at most {})", vcs.size(), kMaxVcs));
    }
    uint32_t prefix = 0;  // router-local flat position: VC0's senders, then VC1's, then VC2's
    for (const auto& [vc, list] : senders) {
        std::set<uint32_t> indices;
        for (const auto* s : list) {
            indices.insert(s->index);
            if (prefix + s->index >= kMaxSenderPositions) {
                fail(fmt::format(
                    "{} takes sender position {} (positions < {})",
                    to_string(s->key),
                    prefix + s->index,
                    kMaxSenderPositions));
            }
            if (placement_detail::is_vc0_worker(s->key) && s->index != 0) {
                fail(fmt::format("{} is at sender index {}, not 0", to_string(s->key), s->index));
            }
        }
        if (indices.size() != list.size() || (!indices.empty() && *indices.rbegin() != list.size() - 1)) {
            fail(fmt::format("VC {} sender indices are not dense from 0", vc));
        }
        // each sender's index is its rank in the VC's canonical order: producers address it by that index
        auto canonical = list;
        std::sort(canonical.begin(), canonical.end(), [](const auto* a, const auto* b) {
            return channel_order(a->key) < channel_order(b->key);
        });
        for (uint32_t rank = 0; rank < canonical.size(); ++rank) {
            if (canonical[rank]->index != rank) {
                fail(fmt::format(
                    "{} is at sender index {}, not its canonical index {}",
                    to_string(canonical[rank]->key),
                    canonical[rank]->index,
                    rank));
            }
        }
        prefix += static_cast<uint32_t>(list.size());
    }

    // local queues: the router's canonical queue order (the inventory's, key order), indices dense from 0
    std::map<ChannelKey, uint32_t> queue_rank;
    if (const auto it = inventory.queues.find(layout.router); it != inventory.queues.end()) {
        for (const auto& key : it->second) {
            if (inventory.contains(key) && holds_storage(inventory.at(key))) {
                queue_rank.emplace(key, static_cast<uint32_t>(queue_rank.size()));
            }
        }
    }
    std::set<uint32_t> queue_indices;
    for (const auto* q : queues) {
        const std::string id = to_string(q->key);
        if (!queue_indices.insert(q->index).second) {
            fail(fmt::format("{} shares local queue index {}", id, q->index));
        }
        if (q->index >= queue_rank.size()) {
            fail(fmt::format(
                "{} is at local queue index {} (the router has {} local queues)", id, q->index, queue_rank.size()));
        }
        const auto rank = queue_rank.find(q->key);
        if (rank == queue_rank.end()) {
            fail(fmt::format("{} is not one of the router's local queues", id));
        } else if (rank->second != q->index) {
            fail(fmt::format("{} is at local queue index {}, not its canonical index {}", id, q->index, rank->second));
        }
    }

    // ---- coverage
    std::map<ChannelKey, size_t> placed;
    for (const auto& p : layout.channels) {
        ++placed[p.key];
    }
    std::map<ChannelKey, std::vector<const std::string*>> excluded;  // key -> the reasons recorded for it
    for (const auto& [key, why] : layout.excluded) {
        excluded[key].push_back(&why);
    }
    static const std::vector<size_t> kNone;
    const auto mine = lookup.by_router.find(layout.router);
    for (const size_t i : mine == lookup.by_router.end() ? kNone : mine->second) {
        const auto& f = inventory.channels[i];
        const std::string id = to_string(f.key);
        const auto it = placed.find(f.key);
        const size_t n = it == placed.end() ? 0 : it->second;
        if (holds_storage(f) && n != 1) {
            fail(fmt::format("{} holds storage and is placed {} times", id, n));
        }
        // the exclusion records: exactly the owned channels without storage, each once, with the inventory's reason
        if (f.owned && !f.needs_storage) {
            const auto rec = excluded.find(f.key);
            if (rec == excluded.end()) {
                fail(fmt::format("{} holds no storage but has no exclusion record", id));
            } else if (rec->second.size() != 1) {
                fail(fmt::format("{} has {} exclusion records", id, rec->second.size()));
            } else if (rec->second[0]->find_first_not_of(" \t") == std::string::npos) {
                fail(fmt::format("{} is excluded without a reason", id));
            } else if (*rec->second[0] != f.no_storage_reason) {
                fail(fmt::format(
                    "{} is excluded for \"{}\", not the inventory's \"{}\"", id, *rec->second[0], f.no_storage_reason));
            }
        }
    }
    for (const auto& [key, reasons] : excluded) {
        if (!(key.router == layout.router) || !inventory.contains(key) || !inventory.at(key).owned ||
            inventory.at(key).needs_storage) {
            fail(fmt::format("{} has an exclusion record but is not an owned channel without storage", to_string(key)));
        }
    }
    for (const auto& [key, n] : placed) {
        if (excluded.contains(key) || (inventory.contains(key) && !inventory.at(key).needs_storage)) {
            fail(fmt::format("excluded channel {} holds bytes", to_string(key)));
        } else if (!(key.router == layout.router) || !inventory.contains(key) || !holds_storage(inventory.at(key))) {
            fail(fmt::format("{} is placed but is not a storage channel this router owns", to_string(key)));
        }
    }
    return problems;
}

}  // namespace tt::tt_fabric::graph
