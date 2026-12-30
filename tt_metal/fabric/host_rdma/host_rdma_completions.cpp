// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/host_rdma/host_rdma_completions.hpp"

#include <algorithm>

#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::host_rdma {

CompletionSlots::CompletionSlots(DomainId own) { sources_[OWN_DOMAIN_SLOT] = own; }

uint32_t CompletionSlots::assign(DomainId source) {
    if (const auto slot = slot_of(source)) {
        return *slot;
    }
    auto* const free = std::find(sources_.begin(), sources_.end(), std::nullopt);
    TT_FATAL(free != sources_.end(), "No completion slot left for domain {}: {} are handed out", source, MAX_DOMAINS);
    *free = source;
    return static_cast<uint32_t>(free - sources_.begin());
}

std::optional<uint32_t> CompletionSlots::slot_of(DomainId source) const {
    const auto* const it = std::find(sources_.begin(), sources_.end(), std::optional<DomainId>(source));
    if (it == sources_.end()) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(it - sources_.begin());
}

std::optional<DomainId> CompletionSlots::source_of(uint32_t slot) const {
    return slot < sources_.size() ? sources_[slot] : std::nullopt;
}

std::optional<uint32_t> CompletionSlots::release(DomainId source) {
    const auto slot = slot_of(source);
    TT_FATAL(slot != OWN_DOMAIN_SLOT, "Domain {} can't release its own completion slot", source);
    if (slot) {
        sources_[*slot] = std::nullopt;
    }
    return slot;
}

FlowTracker::FlowTracker(uint32_t first_flow, uint32_t num_flows) : first_flow_(first_flow), num_flows_(num_flows) {
    TT_FATAL(
        first_flow < FLOWS_PER_DOMAIN && num_flows > 0 && num_flows <= FLOWS_PER_DOMAIN - first_flow,
        "{} flows from flow {} are not within the {} of a domain",
        num_flows,
        first_flow,
        FLOWS_PER_DOMAIN);
}

const FlowTracker::Flow* FlowTracker::find(DomainId domain, uint32_t flow) const {
    const auto it = flows_.find({domain, flow});
    return it == flows_.end() ? nullptr : &it->second;
}

uint32_t FlowTracker::pick_flow(DomainId domain) const {
    uint32_t best = first_flow_;
    size_t best_outstanding = SIZE_MAX;
    for (uint32_t f = first_flow_; f < first_flow_ + num_flows_; f++) {
        const size_t n = outstanding(domain, f);
        if (n < best_outstanding) {
            best = f;
            best_outstanding = n;
            if (n == 0) {
                break;
            }
        }
    }
    return best;
}

FlowTracker::TransferId FlowTracker::submit(DomainId domain, uint32_t flow, uint32_t writes) {
    TT_FATAL(
        flow >= first_flow_ && flow < first_flow_ + num_flows_,
        "Flow {} is not one of this host's [{}, {})",
        flow,
        first_flow_,
        first_flow_ + num_flows_);
    Flow& f = flows_[{domain, flow}];
    // Completion compares 32-bit counts by their signed difference, which holds while fewer than 2^31 are outstanding.
    const uint64_t outstanding = static_cast<uint32_t>(f.written - f.landed);
    TT_FATAL(
        outstanding + writes < (uint64_t{1} << 31),
        "Flow {} into domain {} would have {} writes outstanding, 2^31 or more",
        flow,
        domain,
        outstanding + writes);
    f.written += writes;
    const TransferId id = next_id_++;
    f.pending.push_back(id);
    return id;
}

std::vector<FlowTracker::TransferId> FlowTracker::on_landed(
    DomainId domain, uint32_t flow, uint32_t reporter, uint32_t landed) {
    const auto it = flows_.find({domain, flow});
    if (it == flows_.end()) {
        return {};
    }
    Flow& f = it->second;
    f.landed_by_reporter[reporter] = landed;
    uint32_t total = 0;
    for (const auto& [_, n] : f.landed_by_reporter) {
        total += n;
    }
    f.landed = total;
    if (f.pending.empty() || static_cast<int32_t>(total - f.written) < 0) {
        return {};
    }
    std::vector<TransferId> done(f.pending.begin(), f.pending.end());
    f.pending.clear();
    return done;
}

size_t FlowTracker::outstanding(DomainId domain, uint32_t flow) const {
    const Flow* f = find(domain, flow);
    return f == nullptr ? 0 : f->pending.size();
}

void FlowTracker::forget(DomainId domain) {
    std::erase_if(flows_, [domain](const auto& entry) { return entry.first.first == domain; });
}

}  // namespace tt::tt_fabric::host_rdma
