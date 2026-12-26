// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"

#include <algorithm>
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
    return info_.layout_addr + offsetof(sabi::Layout, channels) + entry * static_cast<uint32_t>(sizeof(sabi::Channel));
}

uint32_t HostRdmaClient::posted_addr(uint32_t entry) const {
    return info_.layout_addr + offsetof(sabi::Layout, header) + offsetof(sabi::Header, posted) + entry;
}

HostRdmaClient::Channel& HostRdmaClient::channel(uint32_t entry) {
    TT_FATAL(
        entry < sabi::MAX_CHANNELS, "host_rdma channel entry {} is past the service's {}", entry, sabi::MAX_CHANNELS);
    auto [it, inserted] = channels_.try_emplace(entry);
    if (inserted) {
        const uint32_t base = channel_addr(entry);
        uint32_t active = 0;
        l1_->read(
            info_.layout_addr + offsetof(sabi::Layout, header) + offsetof(sabi::Header, active_channels),
            &active,
            sizeof(active));
        TT_FATAL(
            ((active >> entry) & 1u) != 0, "host_rdma channel {} of the service on {} is not open", entry, info_.node);
        // The service only has the low byte of the posted count. At most QUEUE_DEPTH requests are outstanding, so with
        // `consumed` read before it the byte gives the whole count, even if the service takes some in between.
        l1_->read(base + offsetof(sabi::Channel, consumed), &it->second.consumed, sizeof(uint32_t));
        uint8_t posted = 0;
        l1_->read(posted_addr(entry), &posted, sizeof(posted));
        it->second.produced = it->second.consumed + static_cast<uint8_t>(posted - it->second.consumed);
    }
    return it->second;
}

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

uint32_t HostRdmaClient::channel_entry(const WriteRequest& request) const {
    const auto it = info_.channels_toward.find(request.dst);
    TT_FATAL(
        it != info_.channels_toward.end() && !it->second.empty(),
        "The host_rdma service on {} has no channel toward {}",
        info_.node,
        request.dst);
    return it->second[request.flow % it->second.size()];
}

namespace {

uint32_t encode_core(const tt_metal::CoreCoord& virtual_core) {
    TT_FATAL(virtual_core.x < 64 && virtual_core.y < 64, "{} is not a core a NoC address can name", virtual_core.str());
    return sabi::noc_core(static_cast<uint32_t>(virtual_core.x), static_cast<uint32_t>(virtual_core.y));
}

}  // namespace

sabi::Request HostRdmaClient::encode(const WriteRequest& request) const {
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
    // The service keeps a packet's addresses in 32 bits: a range may end at 4 GiB but not cross it.
    TT_FATAL(
        uint64_t{request.src.addr} + request.size <= (uint64_t{1} << 32) &&
            uint64_t{request.dst_at.addr} + request.size <= (uint64_t{1} << 32),
        "host_rdma write crosses the 4 GiB address boundary (src 0x{:x}, dst 0x{:x}, {} B)",
        request.src.addr,
        request.dst_at.addr,
        request.size);
    TT_FATAL(
        request.flow < sabi::FLOWS_PER_DOMAIN,
        "host_rdma flow {} is past the {} flows of a domain",
        request.flow,
        sabi::FLOWS_PER_DOMAIN);
    const DomainCompletions counters = domain_completions(request);
    sabi::Request r{};
    r.source = {.addr = request.src.addr, .core = encode_core(request.src.virtual_core), .size = request.size};
    r.target = {
        .addr = request.dst_at.addr,
        .node =
            sabi::fabric_node(static_cast<uint16_t>(*request.dst.mesh_id), static_cast<uint16_t>(request.dst.chip_id)),
        .core = encode_core(request.dst_at.virtual_core),
        .counter_core = encode_core(counters.region.virtual_core),
        .increment = 1,
        .counter_addr = counters.region.addr + counters.slot * static_cast<uint32_t>(sizeof(sabi::CompletionRow)) +
                        request.flow * static_cast<uint32_t>(sizeof(uint32_t))};
    return r;
}

namespace {

// One completion increment per run of consecutive writes to the same chip and counter: the run's last write adds
// the run's length and the others add nothing. A flow stays on one channel, so a run reaches the destination router in
// order, and the flushed increment there waits for every earlier write of the run.
void count_runs_once(std::span<sabi::Request> requests) {
    const auto same_counter = [](const sabi::Request& a, const sabi::Request& b) {
        return a.target.node == b.target.node && a.target.counter_core == b.target.counter_core &&
               a.target.counter_addr == b.target.counter_addr;
    };
    for (size_t first = 0; first < requests.size();) {
        size_t end = first + 1;
        while (end < requests.size() && end - first < sabi::MAX_INCREMENT &&
               same_counter(requests[first], requests[end])) {
            requests[end - 1].target.increment = 0;
            ++end;
        }
        requests[end - 1].target.increment = static_cast<uint32_t>(end - first);
        first = end;
    }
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

uint32_t HostRdmaClient::read_consumed(uint32_t entry, Channel& ch) const {
    l1_->read(channel_addr(entry) + offsetof(sabi::Channel, consumed), &ch.consumed, sizeof(ch.consumed));
    return ch.consumed;
}

size_t HostRdmaClient::post(
    std::span<const WriteRequest> requests, std::span<sabi::Request> encoded, bool count_per_chunk) {
    size_t done = 0;
    while (done < requests.size()) {
        const uint32_t entry = channel_entry(requests[done]);
        Channel& ch = channel(entry);
        if (sabi::QUEUE_DEPTH - (ch.produced - ch.consumed) == 0) {
            read_consumed(entry, ch);
        }
        const uint32_t room = sabi::QUEUE_DEPTH - (ch.produced - ch.consumed);
        if (room == 0) {
            break;
        }
        // The run of following requests on the same channel that fits before the queue wraps.
        const uint32_t slot = ch.produced % sabi::QUEUE_DEPTH;
        const uint32_t limit = std::min(room, sabi::QUEUE_DEPTH - slot);
        size_t count = 1;
        while (done + count < requests.size() && count < limit && channel_entry(requests[done + count]) == entry) {
            ++count;
        }
        const auto chunk = encoded.subspan(done, count);
        if (count_per_chunk) {
            count_runs_once(chunk);
        }
        const uint32_t base = channel_addr(entry);
        l1_->write(
            base + offsetof(sabi::Channel, queue) + slot * static_cast<uint32_t>(sizeof(sabi::Request)),
            chunk.data(),
            chunk.size_bytes());
        ch.produced += static_cast<uint32_t>(count);
        l1_->fence();
        const auto posted = static_cast<uint8_t>(ch.produced);
        l1_->write(posted_addr(entry), &posted, sizeof(posted));
        l1_->fence();
        done += count;
    }
    return done;
}

std::vector<sabi::Request> HostRdmaClient::encode_all(std::span<const WriteRequest> requests) const {
    std::vector<sabi::Request> encoded;
    encoded.reserve(requests.size());
    for (const auto& request : requests) {
        encoded.push_back(encode(request));
    }
    return encoded;
}

size_t HostRdmaClient::try_write_batch(std::span<const WriteRequest> requests) {
    // Runs count within what this call posts, so a caller that stops part way leaves no write uncounted.
    auto encoded = encode_all(requests);
    return post(requests, encoded, /*count_per_chunk=*/true);
}

void HostRdmaClient::write_batch(std::span<const WriteRequest> requests) {
    // Everything is posted, so runs count over the whole batch, however the queues take it.
    auto encoded = encode_all(requests);
    count_runs_once(encoded);
    std::span<sabi::Request> rest(encoded);
    auto deadline = std::chrono::steady_clock::now() + kServiceTimeout;
    while (!requests.empty()) {
        const size_t posted = post(requests, rest, /*count_per_chunk=*/false);
        if (posted != 0) {
            requests = requests.subspan(posted);
            rest = rest.subspan(posted);
            deadline = std::chrono::steady_clock::now() + kServiceTimeout;
            continue;
        }
        TT_FATAL(
            std::chrono::steady_clock::now() < deadline,
            "host_rdma: the service on {} took no request for {} s",
            info_.node,
            std::chrono::duration_cast<std::chrono::seconds>(kServiceTimeout).count());
    }
}

bool HostRdmaClient::drained() {
    for (auto& [entry, ch] : channels_) {
        if (ch.consumed != ch.produced && read_consumed(entry, ch) != ch.produced) {
            return false;
        }
    }
    return true;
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
