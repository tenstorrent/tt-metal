// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <internal/fabric/inter_domain.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace tt::tt_fabric::fabric_tests {

// Two fabric domains in one test_tt_fabric run (exp 14, measurement only): one MPI sub-context per domain, launched by
// tt-run with a rank-bindings mapping (fabric_domains_perf tools/run_xdomain.sh). Everything the test infra does per
// process stays per domain (get_current_world() is the sub-context); this session talks to the peer domain over the
// launcher's world context: it exchanges perimeter ports, connects the chosen cables and checks every port's state.
class InterDomainSession {
public:
    // A cable: this domain's perimeter port and the peer's port on the other end of the same ethernet link.
    struct PortInfo {
        uint64_t asic = 0;
        uint64_t peer_asic = 0;
        uint32_t chan = 0;
        uint32_t peer_chan = 0;
        uint32_t mesh = 0;
        uint32_t chip = 0;
        uint32_t plane = 0;
        uint32_t domain = 0;
        tt::tt_fabric::internal::InterDomainMetadata md;
    };
    struct Cable {
        PortInfo mine;
        PortInfo peer;
        tt::tt_fabric::internal::InterDomainPort port;
        // the domain-0 end, which names the cable in a selection: "<d0 chip>:<d0 plane>"
        uint32_t d0_chip = 0;
        uint32_t d0_plane = 0;
        uint64_t d0_asic = 0;
        uint32_t d0_chan = 0;
    };

    // True when the launcher world has exactly two sub-contexts (one per domain).
    static bool enabled();

    InterDomainSession();

    uint32_t domain() const { return domain_; }
    uint32_t peer_domain() const { return peer_domain_; }
    bool connected() const { return !connected_.empty(); }
    const std::vector<Cable>& cables() const { return connected_; }

    // Collective over the launcher world (both domains call it in the same order). Exchanges the perimeter ports of
    // both domains, pairs them into cables and connects the ones `selection` names:
    //   "all"           every cable between the domains
    //   "one-per-pair"  per chip pair, the lowest channel of the lower domain's end (the InterDomain gtest's choice)
    //   "c:p,c:p,..."   cables by their domain-0 end: chip id and routing plane
    // Every other perimeter port must stay in DRAIN; checked and logged.
    void connect(tt::tt_metal::distributed::MeshDevice& mesh, const std::string& selection);

    // Collective: disconnects the connected cables and checks they are back in DRAIN.
    void disconnect();

    // Collective barrier over the launcher world (both domains).
    void barrier() const;

    const tt::tt_metal::distributed::multihost::DistributedContext& world() const { return *world_; }

private:
    std::vector<PortInfo> gather_ports(const std::vector<PortInfo>& mine) const;

    tt::tt_metal::distributed::multihost::ContextPtr world_;
    uint32_t domain_ = 0;
    uint32_t peer_domain_ = 1;
    std::vector<tt::tt_fabric::internal::InterDomainPort> local_ports_;
    std::vector<Cable> connected_;
};

}  // namespace tt::tt_fabric::fabric_tests
