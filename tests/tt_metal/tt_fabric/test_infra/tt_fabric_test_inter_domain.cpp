// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_fabric_test_inter_domain.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <type_traits>

#include <enchantum/enchantum.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::fabric_tests {

using tt::tt_fabric::InterDomainState;
using tt::tt_fabric::internal::InterDomainPort;
using tt::tt_metal::distributed::multihost::DistributedContext;

static_assert(std::has_unique_object_representations_v<InterDomainSession::PortInfo>, "PortInfo is sent as bytes");

namespace {

// Variable-length all-gather of trivially copyable records over `world`: one vector per world rank.
template <class T>
std::vector<std::vector<T>> all_gather_records(const DistributedContext& world, const std::vector<T>& mine) {
    const int n = *world.size();
    int my_count = static_cast<int>(mine.size());
    std::vector<int> counts(n, 0);
    world.all_gather(
        ttsl::as_writable_bytes(ttsl::Span<int>(&my_count, 1)),
        ttsl::as_writable_bytes(ttsl::Span<int>(counts.data(), counts.size())));
    const int max_count = *std::max_element(counts.begin(), counts.end());
    std::vector<std::vector<T>> out(n);
    if (max_count == 0) {
        return out;
    }
    const size_t stride = static_cast<size_t>(max_count) * sizeof(T);
    std::vector<std::byte> send(stride, std::byte{0});
    if (!mine.empty()) {
        std::memcpy(send.data(), mine.data(), mine.size() * sizeof(T));
    }
    std::vector<std::byte> recv(static_cast<size_t>(n) * stride, std::byte{0});
    world.all_gather(ttsl::Span<std::byte>(send), ttsl::Span<std::byte>(recv));
    for (int r = 0; r < n; ++r) {
        out[r].resize(counts[r]);
        if (counts[r] > 0) {
            std::memcpy(out[r].data(), recv.data() + static_cast<size_t>(r) * stride, counts[r] * sizeof(T));
        }
    }
    return out;
}

// Cable selection items: "<d0 chip>:<plane>" (the domain-0 end's mesh chip id) or "u<asic id>:<plane>" (its unique ASIC
// id, stable across processes and the domains' own coordinate mappings; exp 14 G1 names Galaxy cables this way).
struct CableSelection {
    std::set<std::pair<uint64_t, uint32_t>> by_chip;
    std::set<std::pair<uint64_t, uint32_t>> by_asic;
    size_t size() const { return by_chip.size() + by_asic.size(); }
};

CableSelection parse_selection(const std::string& s) {
    CableSelection out;
    std::stringstream in(s);
    std::string item;
    while (std::getline(in, item, ',')) {
        const auto colon = item.find(':');
        TT_FATAL(
            colon != std::string::npos,
            "inter-domain cable selection item '{}' is not <d0 chip>:<plane> or u<asic>:<plane>",
            item);
        const uint32_t plane = std::stoul(item.substr(colon + 1));
        if (item[0] == 'u') {
            out.by_asic.emplace(std::stoull(item.substr(1, colon - 1)), plane);
        } else {
            out.by_chip.emplace(std::stoull(item.substr(0, colon)), plane);
        }
    }
    return out;
}

}  // namespace

std::vector<std::byte> detail::all_gather_bytes(
    const DistributedContext& world, const std::vector<std::byte>& mine, size_t record_size) {
    std::vector<std::byte> out;
    const int n = *world.size();
    int my_count = static_cast<int>(mine.size() / record_size);
    std::vector<int> counts(n, 0);
    world.all_gather(
        ttsl::as_writable_bytes(ttsl::Span<int>(&my_count, 1)),
        ttsl::as_writable_bytes(ttsl::Span<int>(counts.data(), counts.size())));
    const int max_count = *std::max_element(counts.begin(), counts.end());
    if (max_count == 0) {
        return out;
    }
    const size_t stride = static_cast<size_t>(max_count) * record_size;
    std::vector<std::byte> send(stride, std::byte{0});
    std::memcpy(send.data(), mine.data(), mine.size());
    std::vector<std::byte> recv(static_cast<size_t>(n) * stride, std::byte{0});
    world.all_gather(ttsl::Span<std::byte>(send), ttsl::Span<std::byte>(recv));
    for (int r = 0; r < n; ++r) {
        const auto* p = recv.data() + static_cast<size_t>(r) * stride;
        out.insert(out.end(), p, p + static_cast<size_t>(counts[r]) * record_size);
    }
    return out;
}

bool InterDomainSession::enabled() { return DistributedContext::get_world_context()->subcontext_count() == 2; }

InterDomainSession::InterDomainSession() : world_(DistributedContext::get_world_context()) {
    TT_FATAL(world_->subcontext_count() == 2, "an inter-domain run needs two MPI sub-contexts (tools/run_xdomain.sh)");
    const auto id = world_->subcontext_id();
    TT_FATAL(id.has_value(), "this rank has no sub-context id");
    domain_ = static_cast<uint32_t>(**id);
    TT_FATAL(domain_ < 2, "sub-context id {} is not a domain 0 or 1", domain_);
    peer_domain_ = 1u - domain_;
    log_info(tt::LogTest, "inter-domain: world rank {} is domain {} (peer {})", *world_->rank(), domain_, peer_domain_);
}

void InterDomainSession::barrier() const { world_->barrier(); }

std::vector<InterDomainSession::PortInfo> InterDomainSession::gather_ports(const std::vector<PortInfo>& mine) const {
    std::vector<PortInfo> all;
    for (const auto& v : all_gather_records(*world_, mine)) {
        all.insert(all.end(), v.begin(), v.end());
    }
    return all;
}

void InterDomainSession::connect(tt::tt_metal::distributed::MeshDevice& mesh, const std::string& selection) {
    TT_FATAL(connected_.empty(), "inter-domain cables already connected");
    local_ports_.clear();
    std::vector<PortInfo> mine;
    for (const auto& port : tt::tt_fabric::internal::get_inter_domain_ports(mesh)) {
        const auto state = tt::tt_fabric::internal::get_inter_domain_state(port);
        log_info(
            tt::LogTest,
            "inter-domain: domain {} port {} chan {} {} plane {} router={} trained={} state={}",
            domain_,
            port.node,
            port.eth_chan,
            enchantum::to_string(port.direction),
            port.plane,
            port.has_router,
            port.link_trained,
            enchantum::to_string(state));
        if (!port.has_router || !port.link_trained) {
            continue;  // a port whose link is down relays and never connects
        }
        local_ports_.push_back(port);
        mine.push_back(PortInfo{
            .asic = tt::tt_fabric::internal::get_inter_domain_port_asic(port),
            .peer_asic = port.peer_asic,
            .chan = port.eth_chan,
            .peer_chan = port.peer_chan,
            .mesh = *port.node.mesh_id,
            .chip = port.node.chip_id,
            .plane = port.plane,
            .domain = domain_,
            .md = tt::tt_fabric::internal::get_inter_domain_metadata(port, domain_)});
    }
    const auto all = gather_ports(mine);

    // Pair every local port with the peer port on the other end of its link.
    std::vector<Cable> cables;
    for (size_t i = 0; i < mine.size(); ++i) {
        const auto& p = mine[i];
        for (const auto& q : all) {
            if (q.domain != peer_domain_ || q.asic != p.peer_asic || q.chan != p.peer_chan || q.peer_asic != p.asic ||
                q.peer_chan != p.chan) {
                continue;
            }
            const auto& d0 = domain_ == 0 ? p : q;
            cables.push_back(Cable{
                .mine = p,
                .peer = q,
                .port = local_ports_[i],
                .d0_chip = d0.chip,
                .d0_plane = d0.plane,
                .d0_asic = d0.asic,
                .d0_chan = d0.chan});
        }
    }
    // Both domains see the same cables; order them alike so that each connects (which waits for the peer's end) in
    // the same order.
    std::sort(cables.begin(), cables.end(), [](const Cable& a, const Cable& b) {
        return std::pair{a.d0_asic, a.d0_chan} < std::pair{b.d0_asic, b.d0_chan};
    });
    log_info(
        tt::LogTest,
        "inter-domain: domain {}: {} perimeter ports, {} cables to domain {}",
        domain_,
        mine.size(),
        cables.size(),
        peer_domain_);
    TT_FATAL(!cables.empty(), "no cable between domain {} and domain {}", domain_, peer_domain_);
    // Every cable with both ends, domain-local chip ids and ASIC ids, for a job that names cables and senders from a
    // bring-up (exp 14 G1, fabric_domains_perf tools/xd_rows.py).
    if (domain_ == 0) {
        for (const auto& c : cables) {
            log_info(
                tt::LogTest,
                "XD cable: d0 chip {} asic {} chan {} plane {} | d1 chip {} asic {} chan {} plane {} | mesh {} {}",
                c.mine.chip,
                c.mine.asic,
                c.mine.chan,
                c.mine.plane,
                c.peer.chip,
                c.peer.asic,
                c.peer.chan,
                c.peer.plane,
                c.mine.mesh,
                c.peer.mesh);
        }
    }

    std::vector<Cable> chosen;
    if (selection == "all") {
        chosen = cables;
    } else if (selection == "one-per-pair") {
        std::map<std::pair<uint64_t, uint64_t>, Cable> best;  // keyed by (d0 asic, d1 asic)
        for (const auto& c : cables) {
            const uint64_t d1_asic = domain_ == 0 ? c.peer.asic : c.mine.asic;
            const auto key = std::pair{c.d0_asic, d1_asic};
            auto it = best.find(key);
            if (it == best.end() || c.d0_chan < it->second.d0_chan) {
                best[key] = c;
            }
        }
        for (const auto& c : cables) {
            const uint64_t d1_asic = domain_ == 0 ? c.peer.asic : c.mine.asic;
            if (best.at({c.d0_asic, d1_asic}).d0_chan == c.d0_chan) {
                chosen.push_back(c);
            }
        }
    } else {
        const auto want = parse_selection(selection);
        for (const auto& c : cables) {
            if (want.by_chip.contains({c.d0_chip, c.d0_plane}) || want.by_asic.contains({c.d0_asic, c.d0_plane})) {
                chosen.push_back(c);
            }
        }
        // exp 24: in a domain of several meshes each rank has only its own mesh's cables, so a selection by ASIC is
        // checked against the domain-0 ends of every rank's ports (all), and each rank keeps its own matches.
        std::set<std::pair<uint64_t, uint32_t>> exist;
        for (const auto& q : all) {
            if (q.domain == 0 && want.by_asic.contains({q.asic, q.plane})) {
                exist.insert({q.asic, q.plane});
            }
        }
        size_t named_here = 0;
        for (const auto& c : chosen) {
            named_here += want.by_chip.contains({c.d0_chip, c.d0_plane}) ? 1 : 0;
        }
        TT_FATAL(
            exist.size() + named_here == want.size(),
            "cable selection '{}' names {} cables, {} exist",
            selection,
            want.size(),
            exist.size() + named_here);
    }

    for (const auto& c : chosen) {
        log_info(
            tt::LogTest,
            "inter-domain: domain {} connects cable d0 chip {} plane {}: {} chan {} -> domain {} asic {} chan {} (peer "
            "VC2 receiver: {} slots at 0x{:x}, max packet {} B, credit slot {}, flows/domain {})",
            domain_,
            c.d0_chip,
            c.d0_plane,
            c.port.node,
            c.mine.chan,
            peer_domain_,
            c.peer.asic,
            c.peer.chan,
            c.peer.md.vc2_receiver_channel_slots,
            c.peer.md.vc2_receiver_channel_addr,
            c.peer.md.max_packet_size_bytes,
            c.peer.md.assigned_domain_credit_slot,
            c.peer.md.flows_per_domain);
        tt::tt_fabric::internal::connect_inter_domain(c.port, domain_, c.peer.md);
    }
    barrier();
    connected_ = chosen;

    // Every chosen cable carries traffic; every other perimeter port stays in DRAIN.
    uint32_t bad = 0;
    for (const auto& port : local_ports_) {
        const bool is_chosen = std::any_of(chosen.begin(), chosen.end(), [&](const Cable& c) {
            return c.port.node == port.node && c.port.eth_chan == port.eth_chan;
        });
        const auto state = tt::tt_fabric::internal::get_inter_domain_state(port);
        const auto want = is_chosen ? InterDomainState::SERVICE_TRAFFIC : InterDomainState::DRAIN;
        if (state != want) {
            ++bad;
            log_error(
                tt::LogTest,
                "inter-domain: domain {} port {} chan {} is {}, expected {}",
                domain_,
                port.node,
                port.eth_chan,
                enchantum::to_string(state),
                enchantum::to_string(want));
        }
    }
    TT_FATAL(bad == 0, "inter-domain: {} ports in the wrong state after connect", bad);
    log_info(
        tt::LogTest,
        "inter-domain: domain {}: {} of {} cables connected ({}), {} ports left in DRAIN",
        domain_,
        chosen.size(),
        cables.size(),
        selection,
        local_ports_.size() - chosen.size());
}

void InterDomainSession::disconnect() {
    if (connected_.empty()) {
        return;
    }
    for (const auto& c : connected_) {
        tt::tt_fabric::internal::disconnect_inter_domain(c.port);
    }
    barrier();
    uint32_t bad = 0;
    for (const auto& c : connected_) {
        const auto state = tt::tt_fabric::internal::get_inter_domain_state(c.port);
        if (state != InterDomainState::DRAIN) {
            ++bad;
            log_error(
                tt::LogTest,
                "inter-domain: domain {} port {} chan {} is {} after disconnect",
                domain_,
                c.port.node,
                c.port.eth_chan,
                enchantum::to_string(state));
        }
    }
    log_info(tt::LogTest, "inter-domain: domain {}: {} cables disconnected", domain_, connected_.size());
    connected_.clear();
    TT_FATAL(bad == 0, "inter-domain: {} ports not in DRAIN after disconnect", bad);
}

}  // namespace tt::tt_fabric::fabric_tests
