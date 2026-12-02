// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <iostream>
#include <string>
#include <string_view>
#include <optional>
#include <chrono>
#include <sstream>
#include <map>
#include <thread>
#include <unordered_map>

#include <cxxopts.hpp>
#include <factory_system_descriptor/utils.hpp>
#include <tt-metalium/experimental/fabric/physical_system_descriptor.hpp>
#include "tt_metal/fabric/physical_system_discovery.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "tt_metal/impl/context/metal_context.hpp"
#include <cabling_generator/cabling_generator.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tools/scaleout/validation/utils/cluster_validation_utils.hpp"
#include <yaml-cpp/yaml.h>
#include "protobuf/factory_system_descriptor.pb.h"
#include <llrt/tt_cluster.hpp>

namespace tt::scaleout_tools {

using tt::tt_metal::AsicTopology;
using tt::tt_metal::PhysicalSystemDescriptor;

enum class CommandMode {
    VALIDATE,
    LINK_RETRAIN,
};

// Captures current list of supported input args
struct InputArgs {
    CommandMode mode = CommandMode::VALIDATE;
    std::optional<std::string> cabling_descriptor_path = std::nullopt;
    std::optional<std::string> deployment_descriptor_path = std::nullopt;
    std::optional<std::string> fsd_path = std::nullopt;
    std::optional<std::string> gsd_path = std::nullopt;
    std::filesystem::path output_path = "";
    bool fail_on_warning = false;
    bool log_ethernet_metrics = false;
    bool print_connectivity = false;
    bool help = false;
    bool send_traffic = false;
    uint32_t data_size = 0;
    uint32_t packet_size_bytes = 64;
    uint32_t num_iterations = 50;
    uint32_t max_retrains = 5;
    bool sweep_traffic_configs = false;
    bool validate_connectivity = true;
    std::optional<uint32_t> min_connections = std::nullopt;  // Relaxed validation mode
    bool skip_retrain = false;                               // Report missing links without reset_ethernet_links
    bool cross_host_port_down = false;
    QsfpModuleResetConfig qsfp_reset;  // Host-side module reset of missing links on every retrain iteration

    // link_reset subcommand args
    std::optional<std::string> reset_host = std::nullopt;
    std::optional<uint32_t> reset_tray_id = std::nullopt;
    std::optional<uint32_t> reset_asic_location = std::nullopt;
    std::optional<uint32_t> reset_channel = std::nullopt;
};

std::filesystem::path generate_output_dir() {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);

    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S");
    std::string dir_name = ss.str();
    const auto& rt_options = tt::tt_metal::MetalContext::instance().rtoptions();
    std::filesystem::path output_dir_path = rt_options.get_root_dir() + "cluster_validation_logs/" + dir_name;
    std::filesystem::create_directories(output_dir_path);
    return output_dir_path;
}

cxxopts::Options create_validation_options() {
    cxxopts::Options options(
        "run_cluster_validation",
        "Utility to validate Ethernet Links and Connections for a Multi-Node TT Cluster.\n"
        "Compares live system state against the requested Cabling and Deployment Specifications.\n\n"
        "Usage:\n"
        "  run_cluster_validation [OPTIONS]                # Run validation (default)\n"
        "  run_cluster_validation link_reset [OPTIONS]     # Restart a specific cable/link\n\n"
        "The cabling-descriptor-path can be a single .textproto file or a directory containing\n"
        "multiple .textproto files that will be merged together.\n\n"
        "To run on a multi-node cluster, use mpirun with a --hostfile option.");

    options.add_options()(
        "cabling-descriptor-path",
        "Path to cabling descriptor file or directory containing multiple descriptors",
        cxxopts::value<std::string>())(
        "deployment-descriptor-path", "Path to deployment descriptor", cxxopts::value<std::string>())(
        "factory-descriptor-path", "Path to factory descriptor", cxxopts::value<std::string>())(
        "global-descriptor-path", "Path to global descriptor", cxxopts::value<std::string>())(
        "output-path", "Path to output directory", cxxopts::value<std::string>())(
        "hard-fail", "Fail on warning", cxxopts::value<bool>()->default_value("false"))(
        "log-ethernet-metrics", "Log live ethernet statistics", cxxopts::value<bool>()->default_value("false"))(
        "print-connectivity",
        "Print Ethernet Connectivity between ASICs",
        cxxopts::value<bool>()->default_value("false"))(
        "send-traffic", "Send traffic across detected links", cxxopts::value<bool>()->default_value("false"))(
        "num-iterations", "Number of iterations to send traffic", cxxopts::value<uint32_t>()->default_value("50"))(
        "max-retrains",
        "Number of times a missing link is retrained before it is reported as unretrainable",
        cxxopts::value<uint32_t>()->default_value("5"))(
        "data-size", "Data size (bytes) sent across each link per iteration", cxxopts::value<uint32_t>())(
        "packet-size-bytes",
        "Packet size (bytes) sent across each link",
        cxxopts::value<uint32_t>()->default_value("64"))(
        "sweep-traffic-configs",
        "Sweep pre-generated traffic configurations across detected links (stress testing)",
        cxxopts::value<bool>()->default_value("false"))(
        "min-connections",
        "Minimum connections per ASIC pair required for relaxed validation mode",
        cxxopts::value<uint32_t>())(
        "skip-retrain",
        "Do not retrain or reset missing Ethernet links; report them and continue",
        cxxopts::value<bool>()->default_value("false"))(
        "cross-host-port-down",
        "Bring down all cross-host Ethernet ports (from golden connectivity) and exit; requires "
        "--cabling-descriptor-path/--deployment-descriptor-path or --factory-descriptor-path",
        cxxopts::value<bool>()->default_value("false"))(
        "qsfp-module-reset",
        "On every link retrain iteration, each host first resets the QSFP-DD modules on its own side of the "
        "missing links (tt-qsfp reset over IPMI, from the tt-syseng-diag package >= 0.2.0; needs passwordless "
        "sudo for ipmitool on each host). The tool's per-cage result codes are logged and written to "
        "qsfp_module_reset_report_<host>.csv; a failed reset never stops the Ethernet link retrain. On-board "
        "links are not touched. Cannot be combined with --skip-retrain",
        cxxopts::value<bool>()->default_value("false"))(
        "qsfp-reset-tool",
        "Path to the tt-qsfp binary used by --qsfp-module-reset (bare name is resolved via PATH)",
        cxxopts::value<std::string>()->default_value("tt-qsfp"))(
        "qsfp-reset-settle-s",
        "Seconds to wait after all hosts have reset their modules, before the Ethernet link reset",
        cxxopts::value<uint32_t>()->default_value("1"))(
        "qsfp-reset-timeout-s",
        "Timeout in seconds for each tt-qsfp invocation (one per UBB)",
        cxxopts::value<uint32_t>()->default_value("120"))(
        "qsfp-reset-dry-run",
        "Pass --dry-run to tt-qsfp: print the module resets that would be issued without touching the modules",
        cxxopts::value<bool>()->default_value("false"))(
        "qsfp-reset-via-ssh",
        "Run tt-qsfp through 'ssh <this host>' rather than directly. Use when this tool runs inside a "
        "container as an unprivileged user (the host's sudo rules are not visible in there); passwordless ssh "
        "to every host is already required by mpirun",
        cxxopts::value<bool>()->default_value("false"))("h,help", "Print usage information");

    return options;
}

cxxopts::Options create_link_reset_options() {
    cxxopts::Options options("run_cluster_validation link_reset", "Restart a specific cable/link on the cluster.");

    options.add_options()("host", "Host name of the source ASIC", cxxopts::value<std::string>())(
        "tray-id", "Tray ID of the source ASIC", cxxopts::value<uint32_t>())(
        "asic-location", "ASIC location of the source ASIC", cxxopts::value<uint32_t>())(
        "channel", "Channel ID to reset", cxxopts::value<uint32_t>())("h,help", "Print usage information");

    return options;
}

void parse_link_reset_args(int argc, char* argv[], InputArgs& input_args) {
    input_args.mode = CommandMode::LINK_RETRAIN;
    auto options = create_link_reset_options();

    try {
        // Skip the first two args (program name and "link_reset" subcommand)
        auto result = options.parse(argc - 1, argv + 1);

        if (result.contains("help")) {
            input_args.help = true;
            return;
        }

        // Validate that all required parameters are provided
        if (result.contains("host") && result.contains("tray-id") && result.contains("asic-location") &&
            result.contains("channel")) {
            input_args.reset_host = result["host"].as<std::string>();
            input_args.reset_tray_id = result["tray-id"].as<uint32_t>();
            input_args.reset_asic_location = result["asic-location"].as<uint32_t>();
            input_args.reset_channel = result["channel"].as<uint32_t>();
        } else {
            TT_FATAL(
                false, "All link_reset parameters must be specified: --host, --tray-id, --asic-location, --channel");
        }
    } catch (const cxxopts::exceptions::exception& e) {
        std::cerr << "Error parsing link_reset arguments: " << e.what() << std::endl;
        std::cerr << options.help() << std::endl;
        exit(1);
    }
}

void parse_validation_args(int argc, char* argv[], InputArgs& input_args) {
    input_args.mode = CommandMode::VALIDATE;
    auto options = create_validation_options();

    try {
        auto result = options.parse(argc, argv);

        if (result.contains("help")) {
            input_args.help = true;
            return;
        }

        // Parse cabling descriptor path
        if (result.contains("cabling-descriptor-path")) {
            input_args.cabling_descriptor_path = result["cabling-descriptor-path"].as<std::string>();
        }

        // Parse deployment descriptor path
        if (result.contains("deployment-descriptor-path")) {
            TT_FATAL(
                input_args.cabling_descriptor_path.has_value(),
                "Cabling Descriptor Path is required when Deployment Descriptor Path is provided.");
            input_args.deployment_descriptor_path = result["deployment-descriptor-path"].as<std::string>();
        }

        // Parse factory descriptor path
        if (result.contains("factory-descriptor-path")) {
            TT_FATAL(
                !(input_args.cabling_descriptor_path.has_value() || input_args.deployment_descriptor_path.has_value()),
                "Pass in either Cabling Spec + Deployment Spec or just Factory System Descriptor.");
            input_args.fsd_path = result["factory-descriptor-path"].as<std::string>();
        }

        // Parse global descriptor path
        if (result.contains("global-descriptor-path")) {
            input_args.gsd_path = result["global-descriptor-path"].as<std::string>();
        }

        // Parse output path
        if (result.contains("output-path")) {
            input_args.output_path = std::filesystem::path(result["output-path"].as<std::string>());
        } else {
            input_args.output_path = generate_output_dir();
        }

        // Parse num iterations
        input_args.num_iterations = result["num-iterations"].as<uint32_t>();

        // Parse retrain budget
        input_args.max_retrains = result["max-retrains"].as<uint32_t>();
        TT_FATAL(input_args.max_retrains > 0, "Maximum retrains must be a positive integer.");

        // Parse data size
        if (result.contains("data-size")) {
            input_args.data_size = result["data-size"].as<uint32_t>();
            TT_FATAL(
                input_args.data_size <= tt::tt_metal::hal::get_erisc_l1_unreserved_size(),
                "Data size must be less than or equal to the L1 unreserved size: {} bytes",
                tt::tt_metal::hal::get_erisc_l1_unreserved_size());
        } else {
            input_args.data_size = align_down(tt::tt_metal::hal::get_erisc_l1_unreserved_size(), 64);
        }

        // Parse packet size
        input_args.packet_size_bytes = result["packet-size-bytes"].as<uint32_t>();
        TT_FATAL(
            input_args.data_size % input_args.packet_size_bytes == 0, "Data size must be divisible by packet size");
        TT_FATAL(input_args.packet_size_bytes % 16 == 0, "Packet size must be divisible by 16");

        log_output_rank0("Generating System Validation Logs in " + input_args.output_path.string());

        // Parse boolean flags
        input_args.fail_on_warning = result["hard-fail"].as<bool>();
        input_args.log_ethernet_metrics = result["log-ethernet-metrics"].as<bool>();
        input_args.print_connectivity = result["print-connectivity"].as<bool>();
        input_args.send_traffic = result["send-traffic"].as<bool>();
        input_args.sweep_traffic_configs = result["sweep-traffic-configs"].as<bool>();
        input_args.skip_retrain = result["skip-retrain"].as<bool>();
        input_args.cross_host_port_down = result["cross-host-port-down"].as<bool>();
        input_args.validate_connectivity =
            input_args.cabling_descriptor_path.has_value() || input_args.fsd_path.has_value();
        if (input_args.skip_retrain) {
            log_output_rank0(
                "Link retrain disabled (--skip-retrain). Missing connections will be reported and left as-is.");
        }

        // Parse QSFP module reset options
        input_args.qsfp_reset.enabled = result["qsfp-module-reset"].as<bool>();
        input_args.qsfp_reset.tool_path = result["qsfp-reset-tool"].as<std::string>();
        input_args.qsfp_reset.settle_seconds = result["qsfp-reset-settle-s"].as<uint32_t>();
        input_args.qsfp_reset.tool_timeout_seconds = result["qsfp-reset-timeout-s"].as<uint32_t>();
        input_args.qsfp_reset.dry_run = result["qsfp-reset-dry-run"].as<bool>();
        input_args.qsfp_reset.via_ssh = result["qsfp-reset-via-ssh"].as<bool>();
        if (input_args.qsfp_reset.enabled) {
            TT_FATAL(
                !input_args.skip_retrain,
                "--qsfp-module-reset runs inside the link retrain loop and cannot be combined with --skip-retrain");
            TT_FATAL(input_args.qsfp_reset.tool_timeout_seconds > 0, "--qsfp-reset-timeout-s must be positive");
            log_output_rank0(
                "QSFP module reset enabled" + std::string(input_args.qsfp_reset.dry_run ? " (dry run)" : "") +
                std::string(input_args.qsfp_reset.via_ssh ? " (via ssh to each host)" : "") + ": tool " +
                input_args.qsfp_reset.tool_path + ", settle " + std::to_string(input_args.qsfp_reset.settle_seconds) +
                " s, timeout " + std::to_string(input_args.qsfp_reset.tool_timeout_seconds) + " s per UBB");
        }

        // Parse min-connections
        if (result.contains("min-connections")) {
            uint32_t min_conn_value = result["min-connections"].as<uint32_t>();
            TT_FATAL(min_conn_value > 0, "Minimum connections must be a positive integer.");
            input_args.min_connections = min_conn_value;
            log_output_rank0(
                "Relaxed validation mode enabled. Minimum connections per ASIC pair: " +
                std::to_string(input_args.min_connections.value()));
        }

    } catch (const cxxopts::exceptions::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << std::endl;
        std::cerr << options.help() << std::endl;
        exit(1);
    }
}

InputArgs parse_input_args(int argc, char* argv[]) {
    InputArgs input_args;

    // Check for top-level help first
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        input_args.help = true;
        return input_args;
    }

    // Check for subcommand and dispatch to appropriate parser
    if (argc > 1 && std::string(argv[1]) == "link_reset") {
        parse_link_reset_args(argc, argv, input_args);
    } else {
        parse_validation_args(argc, argv, input_args);
    }

    return input_args;
}

PhysicalSystemDescriptor generate_physical_system_descriptor(const InputArgs& input_args) {
    auto log_hostnames = [&](const std::vector<std::string>& hostnames) {
        std::stringstream ss;
        for (const auto& hostname : hostnames) {
            ss << hostname << ", ";
        }
        return ss.str();
    };

    if (input_args.gsd_path.has_value()) {
        auto physical_system_descriptor = tt::tt_metal::PhysicalSystemDescriptor(input_args.gsd_path.value());
        log_output_rank0("Detected Hosts: " + log_hostnames(physical_system_descriptor.get_all_hostnames()));
        return physical_system_descriptor;
    }
    log_output_rank0("Running Physical Discovery");
    auto& context = tt::tt_metal::MetalContext::instance();
    auto physical_system_descriptor = tt::tt_metal::run_physical_system_discovery(
        *context.get_cluster().get_cluster_desc(),
        context.get_distributed_context_ptr(),
        context.rtoptions().get_target_device());
    log_output_rank0("Physical Discovery Complete");
    log_output_rank0("Detected Hosts: " + log_hostnames(physical_system_descriptor.get_all_hostnames()));
    return physical_system_descriptor;
}

AsicTopology run_connectivity_validation(
    const InputArgs& input_args, PhysicalSystemDescriptor& physical_system_descriptor) {
    if (!input_args.validate_connectivity) {
        return {};
    }
    YAML::Node gsd_yaml_node = physical_system_descriptor.generate_yaml_node();
    auto fsd_proto = get_factory_system_descriptor(
        input_args.cabling_descriptor_path,
        input_args.deployment_descriptor_path,
        input_args.fsd_path,
        physical_system_descriptor.get_all_hostnames());
    auto missing_topology = validate_connectivity(
        fsd_proto, gsd_yaml_node, input_args.fail_on_warning, physical_system_descriptor, input_args.min_connections);

    return missing_topology;
}

void print_usage_info(CommandMode mode = CommandMode::VALIDATE) {
    if (mode == CommandMode::LINK_RETRAIN) {
        auto options = create_link_reset_options();
        std::cout << options.help() << std::endl;
    } else {
        auto options = create_validation_options();
        std::cout << options.help() << std::endl;
        std::cout << "link_reset Subcommand:" << std::endl;
        std::cout << "  Use 'run_cluster_validation link_reset --help' for link_reset options." << std::endl;
    }
}

void set_config_vars() {
    // This tool must be run with slow dispatch mode, since
    // it writes custom kernels to ethernet cores, which shouldn't
    // be running fabric routers
    setenv("TT_METAL_SLOW_DISPATCH_MODE", "1", 1);

    // Only set these if they are not already set
    if (getenv("TT_MESH_HOST_RANK") == nullptr) {
        setenv("TT_MESH_HOST_RANK", "0", 1);
    }
    if (getenv("TT_MESH_ID") == nullptr) {
        setenv("TT_MESH_ID", "0", 1);
    }
    // Disable 2-ERISC mode for Blackhole
    if (getenv("TT_METAL_DISABLE_MULTI_AERISC") == nullptr) {
        setenv("TT_METAL_DISABLE_MULTI_AERISC", "1", 1);
    }
}

}  // namespace tt::scaleout_tools

int main(int argc, char* argv[]) {
    using namespace tt::scaleout_tools;

    set_config_vars();

    auto input_args = parse_input_args(argc, argv);
    if (input_args.help) {
        print_usage_info(input_args.mode);
        return 0;
    }
    bool eth_connections_healthy = true;
    const auto& distributed_context = tt::tt_metal::MetalContext::instance().global_distributed_context();

    // Create physical system descriptor and discover the system
    auto physical_system_descriptor = generate_physical_system_descriptor(input_args);

    if (input_args.cross_host_port_down) {
        TT_FATAL(
            input_args.cabling_descriptor_path.has_value() || input_args.fsd_path.has_value(),
            "--cross-host-port-down requires a golden reference: pass --cabling-descriptor-path (with "
            "--deployment-descriptor-path for multi-host) or --factory-descriptor-path");
        auto fsd_proto = get_factory_system_descriptor(
            input_args.cabling_descriptor_path,
            input_args.deployment_descriptor_path,
            input_args.fsd_path,
            physical_system_descriptor.get_all_hostnames());
        return bring_down_cross_host_ethernet_ports(fsd_proto, physical_system_descriptor) ? 0 : 1;
    }

    // Handle link_reset subcommand
    if (input_args.mode == CommandMode::LINK_RETRAIN) {
        const bool reset_ok = perform_link_reset(
            input_args.reset_host.value(),
            input_args.reset_tray_id.value(),
            input_args.reset_asic_location.value(),
            input_args.reset_channel.value(),
            physical_system_descriptor);
        return reset_ok ? 0 : 1;
    }

    AsicTopology missing_asic_topology = run_connectivity_validation(input_args, physical_system_descriptor);

    bool links_reset = false;
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const bool link_retrain_supported = cluster.supports_ethernet_link_retraining();
    uint32_t num_retrains = 0;
    std::unordered_map<EthChannelIdentifier, uint32_t> link_retrain_counts;
    std::map<QsfpCage, QsfpCageResetStats> qsfp_reset_stats;
    // Set once tt-qsfp reports something that cannot change within this run on this host (tool
    // missing, no ipmitool/sudo, bad arguments); later iterations then skip the tool here.
    bool qsfp_reset_disabled_on_host = false;
    const std::string local_hostname = physical_system_descriptor.my_host_name();
    if (input_args.skip_retrain && !missing_asic_topology.empty()) {
        log_output_rank0("Skipping link retrain (--skip-retrain); leaving post-reset missing links in place.");
    }
    while (!missing_asic_topology.empty() && link_retrain_supported && !input_args.skip_retrain &&
           num_retrains < input_args.max_retrains) {
        auto retrained_links = collect_retrained_link_identifiers(missing_asic_topology, physical_system_descriptor);
        for (const auto& link_id : retrained_links) {
            link_retrain_counts[link_id]++;
        }
        log_output_rank0(
            "Link Retrain Iteration " + std::to_string(num_retrains + 1) + ": Retraining " +
            std::to_string(retrained_links.size()) + " link endpoints");

        if (input_args.qsfp_reset.enabled) {
            // Each host resets the modules on its own side of the missing links. Both ends of a
            // cross-host cable are covered because the missing topology holds both directions.
            // A failed reset is recorded per cage and warned about: the ERISC link reset below still runs.
            auto cages = collect_local_qsfp_cages(missing_asic_topology, physical_system_descriptor);
            if (!cages.empty() && !qsfp_reset_disabled_on_host) {
                const auto outcomes = reset_local_qsfp_modules(cages, input_args.qsfp_reset, local_hostname);
                std::string not_ok;
                for (const auto& [cage, outcome] : outcomes) {
                    auto& stats = qsfp_reset_stats[cage];
                    stats.attempts++;
                    stats.last = outcome.result;
                    stats.last_detail = outcome.detail;
                    if (outcome.result == QsfpResetResult::Ok) {
                        stats.ok++;
                    } else {
                        not_ok += (not_ok.empty() ? "" : ", ") + std::string("ubb") + std::to_string(cage.tray_id) +
                                  " qsfp" + std::to_string(cage.port_id) + " " + to_string(outcome.result);
                        if (is_permanent_qsfp_reset_failure(outcome.result)) {
                            qsfp_reset_disabled_on_host = true;
                        }
                    }
                }
                if (!not_ok.empty()) {
                    log_warning(
                        tt::LogDistributed,
                        "[{}] QSFP module reset did not succeed on {}; continuing with the link retrain{}",
                        local_hostname,
                        not_ok,
                        qsfp_reset_disabled_on_host ? " and skipping module resets on this host for the rest of the run"
                                                    : "");
                }
            } else if (!cages.empty()) {
                log_debug(
                    tt::LogDistributed,
                    "[{}] QSFP module reset skipped on this host (disabled earlier in this run)",
                    local_hostname);
            }
            // All hosts' modules are back through MgmtInit before any ERISC reset, then one
            // cluster-wide settle.
            distributed_context.barrier();
            std::this_thread::sleep_for(std::chrono::seconds(input_args.qsfp_reset.settle_seconds));
        }

        reset_ethernet_links(physical_system_descriptor, missing_asic_topology);
        links_reset = true;
        num_retrains++;
        // Refresh the cluster descriptor from hardware so the retrained links are reflected in the
        // re-discovery below. run_physical_system_discovery() derives its entire ethernet topology from
        // cluster_desc.get_ethernet_connections(), which is only rebuilt by rediscover_ethernet_links().
        // Without this, re-discovery returns the stale (pre-reset) topology, missing_asic_topology never
        // shrinks, and the loop always exhausts the retrain budget even when the retrain succeeded.
        cluster.rediscover_ethernet_links();
        // Re-run discovery
        auto& context_ref = tt::tt_metal::MetalContext::instance();
        physical_system_descriptor.clear();
        auto new_psd = tt::tt_metal::run_physical_system_discovery(
            *context_ref.get_cluster().get_cluster_desc(),
            context_ref.get_distributed_context_ptr(),
            context_ref.rtoptions().get_target_device(),
            true,
            true);
        physical_system_descriptor.merge(std::move(new_psd));
        missing_asic_topology = run_connectivity_validation(input_args, physical_system_descriptor);
    }

    distributed_context.barrier();
    if (num_retrains >= input_args.max_retrains && !missing_asic_topology.empty()) {
        log_link_retrain_summary(link_retrain_counts, num_retrains, input_args.output_path);
        log_qsfp_module_reset_summary(qsfp_reset_stats, local_hostname, input_args.output_path);
        log_unretrainable_channels(
            missing_asic_topology, physical_system_descriptor, num_retrains, input_args.output_path);
        log_output_rank0("Encountered unrecoverable state. Please check the system and try again.");
        return -1;
    }
    if (links_reset) {
        log_link_retrain_summary(link_retrain_counts, num_retrains, input_args.output_path);
        log_qsfp_module_reset_summary(qsfp_reset_stats, local_hostname, input_args.output_path);
        log_output_rank0("Rediscovering ethernet links after successful link retraining");
        cluster.rediscover_ethernet_links();
    }

    ConnectivityValidationConfig validation_config{
        .output_path = input_args.output_path,
        .cabling_descriptor_path = input_args.cabling_descriptor_path,
        .deployment_descriptor_path = input_args.deployment_descriptor_path,
        .fsd_path = input_args.fsd_path,
        .fail_on_warning = input_args.fail_on_warning};

    eth_connections_healthy = generate_link_metrics(
        physical_system_descriptor,
        input_args.num_iterations,
        input_args.log_ethernet_metrics,
        input_args.send_traffic,
        input_args.sweep_traffic_configs,
        input_args.packet_size_bytes,
        input_args.data_size,
        validation_config);

    if (*distributed_context.rank() == 0 && input_args.print_connectivity) {
        print_ethernet_connectivity(input_args.print_connectivity, physical_system_descriptor);
    }
    distributed_context.barrier();
    if (input_args.fail_on_warning && !eth_connections_healthy) {
        log_output_rank0("Encountered unhealthy ethernet connections, listed above");
        return -1;
    }
    return 0;
}
