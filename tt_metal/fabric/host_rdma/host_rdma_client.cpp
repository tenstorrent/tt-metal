// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>

#include <tt_stl/assert.hpp>
#include <tt-umd/driver_atomics.hpp>
#include <tt-umd-workload/cluster.hpp>

namespace tt::tt_fabric::host_rdma {

namespace {

constexpr std::chrono::seconds kServiceTimeout{10};

namespace sabi = tt::tt_fabric::host_rdma::service_abi;

}  // namespace

bool HostRdmaClient::is_dram_core(const tt_metal::CoreCoord& core) const {
    return core.x < dram_grid_width_ && core.y < dram_grid_height_ && dram_grid_[core.y * dram_grid_width_ + core.x];
}

CompletionRegion ServiceInfo::completions() const {
    return CompletionRegion{
        .virtual_core = virtual_core, .addr = layout_addr + static_cast<uint32_t>(offsetof(sabi::Layout, completions))};
}

CompletionRegion ServiceInfo::transfer_completions() const {
    return CompletionRegion{
        .virtual_core = virtual_core,
        .addr = layout_addr + static_cast<uint32_t>(offsetof(sabi::Layout, transfer_completions))};
}

UmdServiceL1::UmdServiceL1(tt::umd::Cluster& cluster, ChipId chip, const ServiceInfo& info) :
    cluster_(cluster),
    chip_(chip),
    x_(static_cast<uint32_t>(info.virtual_core.x)),
    y_(static_cast<uint32_t>(info.virtual_core.y)),
    on_dram_(info.on_dram),
    l1_noc_offset_(info.l1_noc_offset) {}

void UmdServiceL1::write(uint32_t addr, const void* src, size_t bytes) {
    const tt::umd::CoreCoord core(
        x_, y_, on_dram_ ? tt::CoreType::DRAM : tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED);
    cluster_.write_to_device(src, bytes, chip_, core, addr + l1_noc_offset_);
}

void UmdServiceL1::read(uint32_t addr, void* dst, size_t bytes) const {
    const tt::umd::CoreCoord core(
        x_, y_, on_dram_ ? tt::CoreType::DRAM : tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED);
    cluster_.read_from_device(dst, chip_, core, addr + l1_noc_offset_, bytes);
}

void UmdServiceL1::fence() { tt_driver_atomics::sfence(); }

HostRdmaClient::HostRdmaClient(std::unique_ptr<ServiceL1> l1, ServiceInfo info) :
    l1_(std::move(l1)), info_(std::move(info)) {
    TT_FATAL(l1_ != nullptr, "A host_rdma client needs the service core's L1");
    TT_FATAL(
        std::has_single_bit(info_.dram_read_alignment),
        "A host_rdma client needs the chip's DRAM read alignment, a power of two (got {})",
        info_.dram_read_alignment);
    TT_FATAL(!info_.dram_cores.empty(), "A host_rdma client needs the chip's DRAM cores");
    for (const auto& core : info_.dram_cores) {
        dram_grid_width_ = std::max<size_t>(dram_grid_width_, core.x + 1);
        dram_grid_height_ = std::max<size_t>(dram_grid_height_, core.y + 1);
    }
    dram_grid_.assign(dram_grid_width_ * dram_grid_height_, 0);
    for (const auto& core : info_.dram_cores) {
        dram_grid_[core.y * dram_grid_width_ + core.x] = 1;
    }
    for (const auto& [dst, entries] : info_.channels_toward) {
        for (const uint32_t entry : entries) {
            channel(entry);
        }
    }
}

void HostRdmaClient::add_channel(FabricNodeId dst, uint32_t entry) {
    auto& entries = info_.channels_toward[dst];
    if (std::find(entries.begin(), entries.end(), entry) == entries.end()) {
        entries.push_back(entry);
    }
    channel(entry);
}

uint32_t HostRdmaClient::channel_addr(uint32_t entry) const {
    return info_.layout_addr + offsetof(sabi::Layout, channels) +
           entry * static_cast<uint32_t>(sizeof(sabi::ChannelEntry));
}

uint32_t HostRdmaClient::posted_addr(uint32_t entry) const {
    return info_.layout_addr + offsetof(sabi::Layout, header) + offsetof(sabi::Header, posted) + entry;
}

HostRdmaClient::Channel& HostRdmaClient::channel(uint32_t entry) {
    TT_FATAL(
        entry < sabi::MAX_CHANNELS, "host_rdma channel entry {} is past the service's {}", entry, sabi::MAX_CHANNELS);
    auto [it, inserted] = channels_.try_emplace(entry);
    if (inserted) {
        uint32_t active = 0;
        l1_->read(
            info_.layout_addr + offsetof(sabi::Layout, header) + offsetof(sabi::Header, active_channels),
            &active,
            sizeof(active));
        TT_FATAL(
            ((active >> entry) & 1u) != 0, "host_rdma channel {} of the service on {} is not open", entry, info_.node);
        // `consumed` first: with at most QUEUE_DEPTH outstanding, the posted byte then gives the whole count.
        read_consumed(entry, it->second);
        uint8_t posted = 0;
        l1_->read(posted_addr(entry), &posted, sizeof(posted));
        it->second.produced = it->second.consumed + static_cast<uint8_t>(posted - it->second.consumed);
    }
    return it->second;
}

void HostRdmaClient::restart_transfers() { transfer_writes_.clear(); }

DomainCompletions HostRdmaClient::domain_completions(const WriteRequest& request) const {
    const DomainId domain = request.dst_domain.value_or(info_.domain);
    if (domain == info_.domain) {
        return DomainCompletions{.region = info_.completions(), .slot = OWN_DOMAIN_SLOT};
    }
    const auto it = info_.domains.find(domain);
    TT_FATAL(
        it != info_.domains.end(),
        "The host_rdma service on {} has no completion counters for domain {}",
        info_.node,
        domain);
    return it->second;
}

CompletionRegion HostRdmaClient::flow_counter(const WriteRequest& request) const {
    TT_FATAL(
        request.flow < sabi::FLOWS_PER_DOMAIN,
        "host_rdma flow {} is past the {} flows of a domain",
        request.flow,
        sabi::FLOWS_PER_DOMAIN);
    const DomainCompletions counters = domain_completions(request);
    return CompletionRegion{
        .virtual_core = counters.region.virtual_core,
        .addr = counters.region.addr + counters.slot * static_cast<uint32_t>(sizeof(sabi::CompletionRow)) +
                request.flow * static_cast<uint32_t>(sizeof(uint32_t))};
}

CompletionRegion HostRdmaClient::transfer_counter(const WriteRequest& write, uint32_t link) const {
    TT_FATAL(
        info_.transfer_row.has_value() && *info_.transfer_row < sabi::MAX_TRANSFER_ROWS,
        "The chips of a domain have {} rows for its transfers, none for {}",
        sabi::MAX_TRANSFER_ROWS,
        info_.node);
    TT_FATAL(
        write.flow == 0 && write.dst_domain.value_or(info_.domain) == info_.domain,
        "A host_rdma transfer stays in the service's domain {} and has no flow (got domain {}, flow {})",
        info_.domain,
        write.dst_domain.value_or(info_.domain),
        write.flow);
    CompletionRegion counter = info_.transfer_completions();
    counter.addr += (*info_.transfer_row * sabi::TRANSFER_LINKS + link) * static_cast<uint32_t>(sizeof(uint32_t));
    return counter;
}

const std::vector<uint32_t>& HostRdmaClient::channels_toward(FabricNodeId dst) const {
    const auto it = info_.channels_toward.find(dst);
    TT_FATAL(
        it != info_.channels_toward.end() && !it->second.empty(),
        "The host_rdma service on {} has no channel toward {}",
        info_.node,
        dst);
    return it->second;
}

namespace {

uint16_t encode_core(const tt_metal::CoreCoord& virtual_core) {
    TT_FATAL(virtual_core.x < 64 && virtual_core.y < 64, "{} is not a core a NoC address can name", virtual_core.str());
    return sabi::noc_core(static_cast<uint32_t>(virtual_core.x), static_cast<uint32_t>(virtual_core.y));
}

}  // namespace

sabi::Request HostRdmaClient::encode(const WriteRequest& request, const CompletionRegion& counter) const {
    TT_FATAL(request.size > 0, "A host_rdma write needs data");
    TT_FATAL(
        request.dst != info_.node || request.dst_domain.value_or(info_.domain) != info_.domain,
        "A host_rdma write goes to another chip (the destination is the source, {})",
        info_.node);
    TT_FATAL(
        request.src.addr % sabi::NOC_ALIGNMENT == 0 && request.dst_at.addr % sabi::NOC_ALIGNMENT == 0 &&
            request.size % sabi::NOC_ALIGNMENT == 0,
        "host_rdma write addresses and sizes are 16 B aligned (src 0x{:x}, dst 0x{:x}, {} B)",
        request.src.addr,
        request.dst_at.addr,
        request.size);
    TT_FATAL(
        (request.src.addr & (info_.dram_read_alignment - 1)) == 0 || !is_dram_core(request.src.virtual_core),
        "host_rdma write source 0x{:x} on DRAM core {} is not aligned to the DRAM read alignment of {} B",
        request.src.addr,
        request.src.virtual_core.str(),
        info_.dram_read_alignment);
    // The service's addresses have 32 bits: a range may end at 4 GiB but not cross it.
    TT_FATAL(
        uint64_t{request.src.addr} + request.size <= (uint64_t{1} << 32) &&
            uint64_t{request.dst_at.addr} + request.size <= (uint64_t{1} << 32),
        "host_rdma write crosses the 4 GiB address boundary (src 0x{:x}, dst 0x{:x}, {} B)",
        request.src.addr,
        request.dst_at.addr,
        request.size);
    sabi::Request r{};
    r.source = {.addr = request.src.addr, .core = encode_core(request.src.virtual_core), .size = request.size};
    r.target = {
        .addr = request.dst_at.addr,
        .node =
            sabi::fabric_node(static_cast<uint16_t>(*request.dst.mesh_id), static_cast<uint16_t>(request.dst.chip_id)),
        .core = encode_core(request.dst_at.virtual_core),
        .counter_core = encode_core(counter.virtual_core),
        .counter_addr = counter.addr,
        .increment = 1};
    return r;
}

namespace {

// Counts each run of consecutive writes to one chip and counter once, with its last. They share a channel, so they
// arrive in order, and the flushed increment waits for all of them.
void count_runs_once(std::span<sabi::Request> requests) {
    const auto same_counter = [](const sabi::Request& a, const sabi::Request& b) {
        return a.target.node == b.target.node && a.target.counter_core == b.target.counter_core &&
               a.target.counter_addr == b.target.counter_addr;
    };
    for (size_t first = 0; first < requests.size();) {
        size_t end = first + 1;
        while (end < requests.size() && same_counter(requests[first], requests[end])) {
            requests[end - 1].target.increment = 0;
            ++end;
        }
        requests[end - 1].target.increment = static_cast<uint32_t>(end - first);
        first = end;
    }
}

// The fence on `counter` of `dst`, added if missing.
LinkFence& fence_on(std::vector<LinkFence>& fences, FabricNodeId dst, uint32_t counter) {
    const auto it = std::find_if(fences.begin(), fences.end(), [&](const LinkFence& fence) {
        return fence.dst == dst && fence.counter == counter;
    });
    return it != fences.end() ? *it : fences.emplace_back(LinkFence{.dst = dst, .counter = counter});
}

}  // namespace

uint32_t HostRdmaClient::completions(DomainId source, uint32_t flow) const {
    const auto it = info_.sources.find(source);
    TT_FATAL(
        it != info_.sources.end(),
        "The chip of the host_rdma service on {} counts no writes from domain {}",
        info_.node,
        source);
    TT_FATAL(
        flow < sabi::FLOWS_PER_DOMAIN,
        "host_rdma flow {} is past the {} flows of a domain",
        flow,
        sabi::FLOWS_PER_DOMAIN);
    uint32_t count = 0;
    l1_->read(
        info_.completions().addr + it->second * static_cast<uint32_t>(sizeof(sabi::CompletionRow)) +
            flow * static_cast<uint32_t>(sizeof(uint32_t)),
        &count,
        sizeof(count));
    return count;
}

void HostRdmaClient::read_consumed(uint32_t entry, Channel& ch) const {
    l1_->read(channel_addr(entry) + offsetof(sabi::ChannelEntry, consumed), &ch.consumed, sizeof(ch.consumed));
}

size_t HostRdmaClient::split(
    std::span<const WriteRequest> requests, bool only_with_room, Shares& shares, std::vector<LinkFence>* transfer) {
    std::array<uint64_t, sabi::MAX_CHANNELS> bytes{};
    // At most one PCIe read per queue and call.
    std::array<bool, sabi::MAX_CHANNELS> asked{};
    const auto has_room = [&](uint32_t entry) {
        if (!only_with_room) {
            return true;
        }
        Channel& ch = channel(entry);
        if (shares[entry].size() >= ch.room() && !asked[entry]) {
            asked[entry] = true;
            read_consumed(entry, ch);
        }
        return shares[entry].size() < ch.room();
    };
    // Looked up when the destination changes.
    const std::vector<uint32_t>* toward = nullptr;
    uint32_t* next_link = nullptr;
    size_t taken = 0;
    for (const WriteRequest& request : requests) {
        if (toward == nullptr || request.dst != requests[taken - 1].dst) {
            toward = &channels_toward(request.dst);
            next_link = transfer == nullptr ? nullptr : &next_link_[request.dst];
        }
        const auto& entries = *toward;
        std::optional<uint32_t> link;  // in entries
        if (transfer == nullptr) {
            const uint32_t flow_link = request.flow % entries.size();
            link = has_room(entries[flow_link]) ? std::optional(flow_link) : std::nullopt;
        } else {
            const auto links = std::min<uint32_t>(entries.size(), sabi::TRANSFER_LINKS);
            const auto after = [&](uint32_t candidate) { return candidate + 1 < links ? candidate + 1 : 0; };
            uint32_t candidate = *next_link;
            for (uint32_t i = 0; i < links; ++i, candidate = after(candidate)) {
                if ((!link || bytes[entries[candidate]] < bytes[entries[*link]]) && has_room(entries[candidate])) {
                    link = candidate;
                    *next_link = after(candidate);
                }
            }
        }
        if (!link) {
            break;
        }
        const uint32_t entry = entries[*link];
        shares[entry].push_back(
            encode(request, transfer == nullptr ? flow_counter(request) : transfer_counter(request, *link)));
        bytes[entry] += request.size;
        ++taken;
        if (transfer != nullptr) {
            fence_on(*transfer, request.dst, *info_.transfer_row * sabi::TRANSFER_LINKS + *link).target++;
        }
    }
    return taken;
}

void HostRdmaClient::enqueue(uint32_t entry, std::span<const sabi::Request> requests) {
    Channel& ch = channel(entry);
    const uint32_t base = channel_addr(entry);
    while (!requests.empty()) {
        // Up to where the queue wraps.
        const uint32_t slot = ch.produced % sabi::QUEUE_DEPTH;
        const auto chunk = requests.first(std::min<size_t>(requests.size(), sabi::QUEUE_DEPTH - slot));
        l1_->write(
            base + offsetof(sabi::ChannelEntry, queue) + slot * static_cast<uint32_t>(sizeof(sabi::Request)),
            chunk.data(),
            chunk.size_bytes());
        ch.produced += static_cast<uint32_t>(chunk.size());
        requests = requests.subspan(chunk.size());
    }
}

void HostRdmaClient::publish(uint32_t entries) {
    if (entries == 0) {
        return;
    }
    l1_->fence();  // the requests before their counts
    for (uint32_t entry = 0; entry < sabi::MAX_CHANNELS; ++entry) {
        if ((entries >> entry & 1u) != 0) {
            const auto posted = static_cast<uint8_t>(channel(entry).produced);
            l1_->write(posted_addr(entry), &posted, sizeof(posted));
        }
    }
    l1_->fence();
}

void HostRdmaClient::post(Shares& shares) {
    uint32_t enqueued = 0;
    for (uint32_t entry = 0; entry < shares.size(); ++entry) {
        if (!shares[entry].empty()) {
            // Per call, so that a caller that stops part way leaves no write uncounted.
            count_runs_once(shares[entry]);
            enqueue(entry, shares[entry]);
            enqueued |= 1u << entry;
        }
    }
    publish(enqueued);
}

void HostRdmaClient::post_all(Shares& shares) {
    std::array<std::span<const sabi::Request>, sabi::MAX_CHANNELS> rest;
    size_t left = 0;
    for (uint32_t entry = 0; entry < shares.size(); ++entry) {
        // Over the whole share, however the queue takes it.
        count_runs_once(shares[entry]);
        rest[entry] = shares[entry];
        left += rest[entry].size();
    }
    auto deadline = std::chrono::steady_clock::now() + kServiceTimeout;
    while (left != 0) {
        size_t posted = 0;
        uint32_t enqueued = 0;
        for (uint32_t entry = 0; entry < rest.size(); ++entry) {
            if (rest[entry].empty()) {
                continue;
            }
            Channel& ch = channel(entry);
            if (ch.room() < std::min<size_t>(rest[entry].size(), sabi::QUEUE_DEPTH)) {
                read_consumed(entry, ch);
            }
            const size_t count = std::min<size_t>(rest[entry].size(), ch.room());
            if (count != 0) {
                enqueue(entry, rest[entry].first(count));
                enqueued |= 1u << entry;
                rest[entry] = rest[entry].subspan(count);
                posted += count;
            }
        }
        publish(enqueued);
        left -= posted;
        const auto now = std::chrono::steady_clock::now();
        if (posted != 0) {
            deadline = now + kServiceTimeout;
            continue;
        }
        TT_FATAL(
            now < deadline,
            "host_rdma: the service on {} took no request for {} s",
            info_.node,
            std::chrono::duration_cast<std::chrono::seconds>(kServiceTimeout).count());
    }
}

size_t HostRdmaClient::try_write_batch(std::span<const WriteRequest> requests) {
    Shares shares;
    const size_t taken = split(requests, /*only_with_room=*/true, shares);
    post(shares);
    return taken;
}

void HostRdmaClient::add_to_fences(std::span<const LinkFence> posting, std::vector<LinkFence>& fences) {
    if (posting.empty()) {
        return;
    }
    if (transfer_writes_.empty()) {
        // This client counts from 0, so the counters must too.
        const uint32_t begun_addr =
            info_.layout_addr + offsetof(sabi::Layout, header) + offsetof(sabi::Header, transfers_begun);
        uint32_t begun = 0;
        l1_->read(begun_addr, &begun, sizeof(begun));
        TT_FATAL(
            begun == 0,
            "Another client has posted transfers through the host_rdma service on {}: clear the counters first, on "
            "every chip (clear_transfers)",
            info_.node);
        begun = 1;
        l1_->write(begun_addr, &begun, sizeof(begun));
    }
    for (const LinkFence& link : posting) {
        uint32_t& total = transfer_writes_[link.dst][link.counter % sabi::TRANSFER_LINKS];
        total += link.target;
        fence_on(fences, link.dst, link.counter).target = total;
    }
}

size_t HostRdmaClient::try_write_transfer(std::span<const WriteRequest> writes, std::vector<LinkFence>& fences) {
    Shares shares;
    std::vector<LinkFence> posting;
    const size_t taken = split(writes, /*only_with_room=*/true, shares, &posting);
    add_to_fences(posting, fences);
    post(shares);
    return taken;
}

std::vector<LinkFence> HostRdmaClient::write_transfer(std::span<const WriteRequest> writes) {
    Shares shares;
    std::vector<LinkFence> posting;
    split(writes, /*only_with_room=*/false, shares, &posting);
    // Counted first: if posting throws, later fences wait too long, not too short.
    std::vector<LinkFence> fences;
    add_to_fences(posting, fences);
    post_all(shares);
    return fences;
}

bool HostRdmaClient::landed(const LinkFence& fence) const {
    TT_FATAL(fence.dst == info_.node, "A fence on {} is not for the chip of {}", fence.dst, info_.node);
    TT_FATAL(
        fence.counter < sabi::MAX_TRANSFER_ROWS * sabi::TRANSFER_LINKS,
        "Transfer counter {} is past the {} of a chip",
        fence.counter,
        sabi::MAX_TRANSFER_ROWS * sabi::TRANSFER_LINKS);
    uint32_t count = 0;
    l1_->read(
        info_.transfer_completions().addr + fence.counter * static_cast<uint32_t>(sizeof(uint32_t)),
        &count,
        sizeof(count));
    // The counters wrap: a fence holds until 2^31 later writes have landed over its link.
    return static_cast<int32_t>(count - fence.target) >= 0;
}

void HostRdmaClient::write_batch(std::span<const WriteRequest> requests) {
    Shares shares;
    split(requests, /*only_with_room=*/false, shares);
    post_all(shares);
}

bool HostRdmaClient::drained() {
    // Reads every channel, so that drain() sees progress on any of them.
    bool all = true;
    for (auto& [entry, ch] : channels_) {
        if (ch.consumed != ch.produced) {
            read_consumed(entry, ch);
            all &= ch.consumed == ch.produced;
        }
    }
    return all;
}

void HostRdmaClient::drain() {
    const auto taken = [&] {
        uint32_t sum = 0;
        for (const auto& [entry, ch] : channels_) {
            sum += ch.consumed;
        }
        return sum;
    };
    uint32_t last_taken = taken();
    auto deadline = std::chrono::steady_clock::now() + kServiceTimeout;
    while (!drained()) {
        if (const uint32_t now_taken = taken(); now_taken != last_taken) {
            last_taken = now_taken;
            deadline = std::chrono::steady_clock::now() + kServiceTimeout;
        }
        TT_FATAL(
            std::chrono::steady_clock::now() < deadline,
            "host_rdma: the service on {} took no request for {} s while draining",
            info_.node,
            std::chrono::duration_cast<std::chrono::seconds>(kServiceTimeout).count());
    }
}

}  // namespace tt::tt_fabric::host_rdma
