// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/builder/router_channel_layouts.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt-metalium/mesh/multihost/distributed_context.hpp"

#include <algorithm>
#include <exception>
#include <iterator>
#include <map>

namespace tt::tt_fabric {

void assign_registers_by_position(RouterChannelLayout& layout, const StreamAssignment& registers) {
    uint32_t receiver_channel = 0;
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t i = 0; i < layout.senders[vc].size(); ++i) {
            layout.senders[vc][i].credit_register = registers.sender_free_slots(vc, i);
        }
        for (auto& receiver : layout.receivers[vc]) {
            receiver.credit_register = registers.receiver_packets_received(receiver_channel++);
        }
    }
    if (!layout.senders[0].empty()) {
        layout.worker_sender = 0;
    }
}

void RouterChannelLayouts::begin_launch() {
    std::lock_guard lock(mutex_);
    layouts_.clear();
    ++launch_generation_;
}

void RouterChannelLayouts::publish(FabricNodeId node, chan_id_t eth_chan, const RouterChannelLayout& layout) {
    std::lock_guard lock(mutex_);
    const bool inserted = layouts_.try_emplace({node, eth_chan}, layout).second;
    TT_FATAL(inserted, "Router {} channel {} published its channel layout twice", node, eth_chan);
}

std::vector<RouterChannelLayouts::Record> RouterChannelLayouts::pack(const Map& layouts) {
    std::vector<Record> records;
    for (const auto& [key, layout] : layouts) {
        Record record{.mesh_id = *key.first.mesh_id, .chip_id = key.first.chip_id, .eth_chan = key.second};
        for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            for (const auto& channel : layout.receivers[vc]) {
                TT_FATAL(record.num_receivers < record.receivers.size(), "Router {} has too many receivers", key.first);
                record.receivers[record.num_receivers++] = {
                    vc, channel.base_address, channel.num_slots, channel.credit_register};
            }
        }
        records.push_back(record);
    }
    return records;
}

void RouterChannelLayouts::merge(
    Map& layouts, const std::vector<Record>& gathered, const std::vector<uint32_t>& num_records, size_t this_rank) {
    const size_t stride = num_records.empty() ? 0 : gathered.size() / num_records.size();
    std::map<Key, size_t> built_by;
    for (const auto& entry : layouts) {
        built_by.emplace(entry.first, this_rank);
    }
    for (size_t rank = 0; rank < num_records.size(); ++rank) {
        if (rank == this_rank) {
            continue;  // already here, with senders
        }
        for (size_t i = 0; i < num_records[rank]; ++i) {
            const Record& record = gathered[(rank * stride) + i];
            const Key key{
                FabricNodeId(MeshId{record.mesh_id}, record.chip_id), static_cast<chan_id_t>(record.eth_chan)};
            const auto [it, first] = built_by.try_emplace(key, rank);
            TT_FATAL(
                first,
                "fabric launch: ranks {} and {} both built router {} channel {}",
                it->second,
                rank,
                key.first,
                record.eth_chan);
            RouterChannelLayout layout;
            for (uint32_t r = 0; r < record.num_receivers; ++r) {
                const auto& receiver = record.receivers[r];
                layout.receivers[receiver.vc].push_back(
                    {receiver.base_address, receiver.num_slots, receiver.credit_register});
            }
            layouts.emplace(key, std::move(layout));
        }
    }
}

void RouterChannelLayouts::exchange(
    const tt::tt_metal::distributed::multihost::DistributedContext& context,
    LaunchHeader header,
    const HeaderCheck& check) {
    const auto world_size = static_cast<size_t>(*context.size());
    std::vector<Record> local_records;
    {
        std::lock_guard lock(mutex_);
        header.launch_generation = launch_generation_;
    }
    if (header.status == 0) {
        try {
            std::lock_guard lock(mutex_);
            local_records = pack(layouts_);
        } catch (const std::exception& e) {
            if (world_size == 1) {
                throw;
            }
            // still go to the gather, so the other ranks don't hang
            log_error(tt::LogFabric, "fabric launch: {}", e.what());
            header.status = 1;
        }
    }
    header.num_records = static_cast<uint32_t>(local_records.size());
    if (world_size == 1) {
        check({header});
        return;
    }

    std::vector<LaunchHeader> headers(world_size);
    context.all_gather(
        ttsl::as_writable_bytes(ttsl::Span<LaunchHeader>{&header, 1}),
        ttsl::as_writable_bytes(ttsl::Span<LaunchHeader>{headers.data(), headers.size()}));
    check(headers);

    // ranks publish different numbers of routers: pad every rank's records to the largest count
    std::vector<uint32_t> num_records;
    num_records.reserve(headers.size());
    for (const auto& h : headers) {
        num_records.push_back(h.num_records);
    }
    const size_t stride = *std::max_element(num_records.begin(), num_records.end());
    if (stride == 0) {
        return;
    }
    local_records.resize(stride);
    std::vector<Record> gathered(stride * world_size);
    context.all_gather(
        ttsl::as_writable_bytes(ttsl::Span<Record>{local_records.data(), local_records.size()}),
        ttsl::as_writable_bytes(ttsl::Span<Record>{gathered.data(), gathered.size()}));

    std::lock_guard lock(mutex_);
    merge(layouts_, gathered, num_records, static_cast<size_t>(*context.rank()));
}

const RouterChannelLayout* RouterChannelLayouts::find(FabricNodeId node, chan_id_t eth_chan) const {
    std::lock_guard lock(mutex_);
    const auto it = layouts_.find({node, eth_chan});
    return it == layouts_.end() ? nullptr : &it->second;
}

PeerLayout RouterChannelLayouts::peer(FabricNodeId node, chan_id_t eth_chan) const {
    std::lock_guard lock(mutex_);
    if (const auto it = layouts_.find({node, eth_chan}); it != layouts_.end()) {
        return std::cref(it->second);
    }
    // a chip in the build publishes every router it has
    const auto first = layouts_.lower_bound({node, chan_id_t{0}});
    TT_FATAL(
        first == layouts_.end() || first->first.first != node,
        "No channel layout for the router at {} channel {}: its chip was built but this router wasn't",
        node,
        eth_chan);
    return NullPeerLayout{};
}

std::vector<std::string> RouterChannelLayouts::link_problems() const {
    std::map<Key, RouterChannelLayout> local;
    {
        std::lock_guard lock(mutex_);
        std::copy_if(layouts_.begin(), layouts_.end(), std::inserter(local, local.end()), [](const auto& entry) {
            return entry.second.link_peer.has_value();
        });
    }
    std::vector<std::string> problems;
    for (const auto& [key, layout] : local) {
        const auto& [peer_node, peer_chan] = *layout.link_peer;
        const auto* far = this->find(peer_node, peer_chan);
        const bool chip_built = far != nullptr || this->built(peer_node);
        for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS && chip_built; ++vc) {
            if (layout.senders[vc].empty()) {
                continue;
            }
            const auto fail = [&](const std::string& what) {
                problems.push_back(fmt::format(
                    "router {} channel {}: its VC{} senders write into {} channel {}, which {}",
                    key.first,
                    key.second,
                    vc,
                    peer_node,
                    peer_chan,
                    what));
            };
            if (far == nullptr) {
                fail("was not built, though its chip was");
            } else if (far->receivers[vc].size() != 1) {
                fail(fmt::format("has {} receivers of that VC", far->receivers[vc].size()));
            } else if (far->receivers[vc][0].num_slots == 0) {
                fail("gives that receiver no slots");
            } else if (far->receivers[vc][0].credit_register == k_unused_stream_id) {
                fail("gives that receiver no register");
            }
        }
    }
    return problems;
}

void RouterChannelLayouts::check_links(const tt::tt_metal::distributed::multihost::DistributedContext& context) const {
    const auto problems = this->link_problems();
    constexpr size_t max_logged = 8;
    for (size_t i = 0; i < std::min(problems.size(), max_logged); ++i) {
        log_error(tt::LogFabric, "fabric launch: {}", problems[i]);
    }
    const auto world_size = static_cast<size_t>(*context.size());
    uint32_t count = static_cast<uint32_t>(problems.size());
    std::vector<uint32_t> counts(world_size, count);
    if (world_size > 1) {
        context.all_gather(
            ttsl::as_writable_bytes(ttsl::Span<uint32_t>{&count, 1}),
            ttsl::as_writable_bytes(ttsl::Span<uint32_t>{counts.data(), counts.size()}));
    }
    std::string failed;
    for (size_t rank = 0; rank < world_size; ++rank) {
        if (counts[rank] != 0) {
            failed += fmt::format("{}rank {} has {}", failed.empty() ? "" : ", ", rank, counts[rank]);
        }
    }
    TT_FATAL(failed.empty(), "fabric launch: broken links between routers: {} (see its log)", failed);
}

bool RouterChannelLayouts::built(FabricNodeId node) const {
    std::lock_guard lock(mutex_);
    const auto first = layouts_.lower_bound({node, chan_id_t{0}});
    return first != layouts_.end() && first->first.first == node;
}

const RouterChannelLayout& RouterChannelLayouts::get(FabricNodeId node, chan_id_t eth_chan) const {
    const auto* layout = find(node, eth_chan);
    TT_FATAL(
        layout != nullptr,
        "No channel layout for the router at {} channel {}: its device's fabric build did not publish one",
        node,
        eth_chan);
    return *layout;
}

}  // namespace tt::tt_fabric
