// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <memory>
#include <filesystem>
#include <tt-metalium/experimental/fabric/physical_system_descriptor.hpp>
#include "tt_metal/impl/context/metal_context.hpp"
#include "tools/scaleout/validation/utils/ethernet_link_metrics.hpp"
#include <board/board.hpp>
#include <factory_system_descriptor/utils.hpp>

// Forward declarations for in-memory validation
namespace YAML {
class Node;
}

namespace tt::scaleout_tools::fsd::proto {
class FactorySystemDescriptor;
}

namespace tt::scaleout_tools {

using tt::ChipId;
using tt::CoordSystem;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::PhysicalSystemDescriptor;

struct ConnectivityValidationConfig {
    std::filesystem::path output_path;
    std::optional<std::string> cabling_descriptor_path = std::nullopt;
    std::optional<std::string> deployment_descriptor_path = std::nullopt;
    std::optional<std::string> fsd_path = std::nullopt;
    bool fail_on_warning = false;
};

// Host-side QSFP-DD module reset of missing links, run on every retrain iteration before the
// ERISC link reset. Each MPI rank resets only the cages on its own host, through the tt-qsfp
// tool from the tt-syseng-diag package (>= 0.2.0; IPMI I2C, needs passwordless sudo for ipmitool).
struct QsfpModuleResetConfig {
    bool enabled = false;
    std::string tool_path = "tt-qsfp";    // bare name is resolved through PATH
    uint32_t settle_seconds = 1;          // cluster-wide wait after all hosts reset their modules
    uint32_t tool_timeout_seconds = 120;  // per tool invocation (one per UBB)
    bool dry_run = false;                 // forwards --dry-run to the tool
    // Run the tool through `ssh <this host>` instead of directly. Needed when this process runs
    // inside a container as an unprivileged uid: the host's sudo rules (often from SSSD/LDAP) are
    // not visible in there, but passwordless ssh to every host already is an mpirun precondition.
    bool via_ssh = false;
};

// One QSFP-DD cage on the local host: UBB (tray) 1..4 and port 1..14.
struct QsfpCage {
    uint32_t tray_id = 0;
    uint32_t port_id = 0;
    auto operator<=>(const QsfpCage&) const = default;
};

// Outcome of one module reset on one cage. The first seven mirror tt-qsfp's per-port error_code
// (ok, failed, not_present, bus_fault, bmc_timeout, ipmi_unavail, not_supported) and its exit
// status 0..7; the rest describe the tool invocation itself.
enum class QsfpResetResult {
    Ok,               // module reset and confirmed back (exit 0 / "ok")
    Failed,           // port answered but the reset did not take (exit 1 / "failed")
    NotPresent,       // cage is empty (exit 3 / "not_present")
    BusFault,         // board or bus fault (exit 4 / "bus_fault")
    BmcTimeout,       // BMC did not answer (exit 5 / "bmc_timeout")
    IpmiUnavailable,  // ipmitool or passwordless sudo missing on the host (exit 6 / "ipmi_unavail")
    NotSupported,     // module does not advertise the feature (exit 7 / "not_supported")
    UsageError,       // bad argument (exit 2)
    TimedOut,         // the invocation hit --qsfp-reset-timeout-s (exit 124 from timeout(1))
    SshFailed,        // --qsfp-reset-via-ssh and ssh itself failed (exit 255)
    ToolError,        // could not start the tool, no parsable output, or an unknown exit code
};

const char* to_string(QsfpResetResult result);

// True for outcomes that will not change within a run (tool missing, sudo/ipmitool missing, bad
// arguments): the caller stops invoking the tool on this host instead of repeating the failure.
bool is_permanent_qsfp_reset_failure(QsfpResetResult result);

// Per-cage tally across the retrain iterations of one run.
struct QsfpCageResetStats {
    uint32_t attempts = 0;
    uint32_t ok = 0;
    QsfpResetResult last = QsfpResetResult::ToolError;
    std::string last_detail;  // tool's "detail" for the last non-ok outcome, empty when last == Ok
};

// ============================================================================
// Utility Functions
// ============================================================================

template <typename T1, typename T2>
constexpr std::common_type_t<T1, T2> align_down(T1 value, T2 alignment) {
    static_assert(std::is_integral_v<T1>, "align_down() requires integral types");
    static_assert(std::is_integral_v<T2>, "align_down() requires integral types");
    using T = std::common_type_t<T1, T2>;
    return static_cast<T>(value) & ~(static_cast<T>(alignment) - 1);
}

void log_output_rank0(const std::string& message);

// ============================================================================
// Logging Functions (Metrics and Connectivity)
// ============================================================================

void print_ethernet_connectivity(
    bool print_connectivity, const tt::tt_metal::PhysicalSystemDescriptor& physical_system_descriptor);

// ============================================================================
// Link Metrics Generation
// ============================================================================

bool generate_link_metrics(
    PhysicalSystemDescriptor& physical_system_descriptor,
    uint32_t num_iterations,
    bool log_ethernet_metrics,
    bool send_traffic,
    bool sweep_traffic_configs,
    uint32_t packet_size_bytes,
    uint32_t data_size,
    const ConnectivityValidationConfig& validation_config);

// Returns false if the ethernet firmware on any local link did not process a reset message in time.
bool reset_ethernet_links(
    const PhysicalSystemDescriptor& physical_system_descriptor, const tt_metal::AsicTopology& asic_topology);

// Returns false if any local cross-host endpoint did not go down.
bool bring_down_cross_host_ethernet_ports(
    const fsd::proto::FactorySystemDescriptor& fsd_proto, PhysicalSystemDescriptor& physical_system_descriptor);

std::vector<EthChannelIdentifier> collect_retrained_link_identifiers(
    const tt_metal::AsicTopology& missing_topology, const PhysicalSystemDescriptor& physical_system_descriptor);

void log_link_retrain_summary(
    const std::unordered_map<EthChannelIdentifier, uint32_t>& link_retrain_counts,
    uint32_t total_retrain_iterations,
    const std::filesystem::path& output_path);

// QSFP-DD cages on this host that carry a local endpoint of a missing link. On-board (TRACE) and
// unknown ports have no module and are skipped. Sorted, deduplicated.
std::vector<QsfpCage> collect_local_qsfp_cages(
    const tt_metal::AsicTopology& missing_topology, const PhysicalSystemDescriptor& physical_system_descriptor);

// Outcome and the tool's detail string for one cage.
struct QsfpCageResetOutcome {
    QsfpResetResult result = QsfpResetResult::ToolError;
    std::string detail;
};

// Resets the given cages on this host with tt-qsfp, one invocation per UBB (`reset --format json`),
// and returns one outcome per requested cage from the tool's per-port error codes, falling back to
// its exit status when the JSON cannot be used. Never throws; the caller is expected to carry on
// with the ERISC link reset regardless of the outcomes.
std::map<QsfpCage, QsfpCageResetOutcome> reset_local_qsfp_modules(
    const std::vector<QsfpCage>& cages, const QsfpModuleResetConfig& config, const std::string& hostname);

// Prints the per-cage QSFP module reset tallies for this host and writes them to
// <output_path>/qsfp_module_reset_report_<hostname>.csv (one file per host, so ranks never share a file).
void log_qsfp_module_reset_summary(
    const std::map<QsfpCage, QsfpCageResetStats>& qsfp_reset_stats,
    const std::string& hostname,
    const std::filesystem::path& output_path);

void log_unretrainable_channels(
    const tt_metal::AsicTopology& missing_topology,
    const PhysicalSystemDescriptor& physical_system_descriptor,
    uint32_t total_retrain_iterations,
    const std::filesystem::path& output_path);

tt_metal::AsicTopology build_reset_topology(
    const std::string& reset_host,
    uint32_t reset_tray_id,
    uint32_t reset_asic_location,
    uint32_t reset_channel,
    PhysicalSystemDescriptor& physical_system_descriptor);

bool perform_link_reset(
    const std::string& reset_host,
    uint32_t reset_tray_id,
    uint32_t reset_asic_location,
    uint32_t reset_channel,
    PhysicalSystemDescriptor& physical_system_descriptor);

tt_metal::AsicTopology generate_asic_topology_from_connections(
    const std::set<PhysicalChannelConnection>& physical_connections,
    PhysicalSystemDescriptor& physical_system_descriptor);

fsd::proto::FactorySystemDescriptor get_factory_system_descriptor(
    const std::optional<std::string>& cabling_descriptor_path,
    const std::optional<std::string>& deployment_descriptor_path,
    const std::optional<std::string>& fsd_path,
    const std::vector<std::string>& hostnames);

tt_metal::AsicTopology validate_connectivity(
    const fsd::proto::FactorySystemDescriptor& fsd_proto,
    const YAML::Node& gsd_yaml_node,
    bool fail_on_warning,
    PhysicalSystemDescriptor& physical_system_descriptor,
    std::optional<uint32_t> min_connections = std::nullopt);

}  // namespace tt::scaleout_tools
