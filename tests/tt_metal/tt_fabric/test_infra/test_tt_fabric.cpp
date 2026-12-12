// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <random>
#include <filesystem>
#include <optional>
#include <iomanip>
#include <sstream>
#include <memory>

#include "tt_fabric_test_context.hpp"
#include "tt_fabric_test_constants.hpp"
#include "tt_fabric_test_perf_breakdown.hpp"

using tt::tt_fabric::fabric_tests::DEFAULT_BUILT_TESTS_DUMP_FILE;
using tt::tt_fabric::fabric_tests::OUTPUT_DIR;
namespace perf_bd = tt::tt_fabric::fabric_tests::perf_breakdown;
using perf_bd::ScopedPhase;

const std::unordered_map<Topology, FabricConfig> TestFixture::topology_to_fabric_config_map = {
    {Topology::NeighborExchange, FabricConfig::FABRIC_1D_NEIGHBOR_EXCHANGE},
    {Topology::Linear, FabricConfig::FABRIC_1D},
    {Topology::Ring, FabricConfig::FABRIC_1D_RING},
    {Topology::Mesh, FabricConfig::FABRIC_2D},
};

const std::unordered_map<std::pair<Topology, std::string>, FabricConfig, tt::tt_fabric::fabric_tests::pair_hash>
    TestFixture::torus_topology_to_fabric_config_map = {
        {{Topology::Torus, "X"}, FabricConfig::FABRIC_2D_TORUS_X},
        {{Topology::Torus, "Y"}, FabricConfig::FABRIC_2D_TORUS_Y},
        {{Topology::Torus, "XY"}, FabricConfig::FABRIC_2D_TORUS_XY},
};

int main(int argc, char** argv) {
    std::vector<std::string> input_args(argv, argv + argc);

    auto fixture = std::make_shared<TestFixture>();

    // Parse command line and YAML configurations
    CmdlineParser cmdline_parser(input_args);

    if (cmdline_parser.has_help_option()) {
        cmdline_parser.print_help();
        return 0;
    }
    std::vector<ParsedTestConfig> raw_test_configs;
    tt::tt_fabric::fabric_tests::AllocatorPolicies allocation_policies;
    std::optional<tt::tt_fabric::fabric_tests::PhysicalMeshConfig> physical_mesh_config = std::nullopt;
    bool use_dynamic_policies = true;  // Default to dynamic

    if (auto yaml_path = cmdline_parser.get_yaml_config_path()) {
        YamlConfigParser yaml_parser;
        auto parsed_yaml = yaml_parser.parse_file(yaml_path.value());
        raw_test_configs = std::move(parsed_yaml.test_configs);

        // Check if YAML explicitly provided allocation_policies
        if (parsed_yaml.allocation_policies.has_value()) {
            allocation_policies = parsed_yaml.allocation_policies.value();
            use_dynamic_policies = false;  // User provided explicit policies
        }

        if (parsed_yaml.physical_mesh_config.has_value()) {
            physical_mesh_config = parsed_yaml.physical_mesh_config;
        }
    } else {
        log_error(
            tt::LogTest,
            "No YAML config file path specified. Please use --test_config <file_path> to specify the test config. Use "
            "--help for more information.");
        return 1;
    }

    log_info(tt::LogTest, "Starting Test");

    fixture->init(physical_mesh_config);

    TestContext test_context;
    test_context.init(fixture, allocation_policies, use_dynamic_policies);

    test_context.set_show_workers(cmdline_parser.show_workers());

    // Configure progress monitoring from cmdline flags
    if (cmdline_parser.show_progress()) {
        ProgressMonitorConfig progress_config;
        progress_config.enabled = true;
        progress_config.granular = cmdline_parser.show_progress_detail();
        progress_config.poll_interval_seconds = cmdline_parser.get_progress_interval();
        progress_config.hung_threshold_seconds = cmdline_parser.get_hung_threshold();
        progress_config.hung_confirmation_rounds = cmdline_parser.get_hung_confirmation_rounds();
        progress_config.wait_on_hang = cmdline_parser.wait_on_hang();
        progress_config.summary_file = cmdline_parser.get_validation_summary_file();
        progress_config.detail_file = cmdline_parser.get_validation_detail_file();

        test_context.enable_progress_monitoring(progress_config);
    }

    bool has_bandwidth_tests = std::any_of(raw_test_configs.begin(), raw_test_configs.end(), [](const auto& config) {
        return config.performance_test_mode == PerformanceTestMode::BANDWIDTH;
    });

    // Initialize CSV file for bandwidth results if any of the configs have bandwidth test mode set
    if (has_bandwidth_tests) {
        test_context.initialize_bandwidth_results_csv_file();
    }

    bool has_latency_tests = std::any_of(raw_test_configs.begin(), raw_test_configs.end(), [](const auto& config) {
        return config.performance_test_mode == PerformanceTestMode::LATENCY;
    });

    // Initialize CSV file for latency results if any of the configs have latency test mode set
    if (has_latency_tests) {
        test_context.initialize_latency_results_csv_file();
    }

    cmdline_parser.apply_overrides(raw_test_configs);

    raw_test_configs = tt::tt_fabric::fabric_tests::expand_channel_trimming(std::move(raw_test_configs));

    if (raw_test_configs.empty()) {
        log_fatal(tt::LogTest, "No test configurations loaded or generated. Exiting.");
        return 1;
    }

    std::optional<uint32_t> master_seed = cmdline_parser.get_master_seed();
    if (!master_seed.has_value()) {
        master_seed = test_context.get_randomized_master_seed();
    }

    std::mt19937 gen(master_seed.value());

    // fixture is passed twice since it implements both interfaces
    // the builder object does the initial processing of the tests parsed from yaml/cmd line and tries to fill
    // any gaps/optionals/missing values
    TestConfigBuilder builder(*fixture, *fixture, gen);

    std::ofstream output_stream;
    bool dump_built_tests = cmdline_parser.dump_built_tests();
    if (dump_built_tests) {
        std::filesystem::path dump_file_dir =
            std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
            std::string(OUTPUT_DIR);
        if (!std::filesystem::exists(dump_file_dir)) {
            std::filesystem::create_directory(dump_file_dir);
        }

        std::string dump_file = cmdline_parser.get_built_tests_dump_file_name(DEFAULT_BUILT_TESTS_DUMP_FILE);
        std::filesystem::path dump_file_path = dump_file_dir / dump_file;
        output_stream.open(dump_file_path, std::ios::out | std::ios::trunc);

        // dump physical mesh first
        if (physical_mesh_config.has_value()) {
            YamlTestConfigSerializer::dump(physical_mesh_config.value(), output_stream);
        }

        // dump allocation policies second
        YamlTestConfigSerializer::dump(allocation_policies, output_stream);
    }

    bool device_opened = false;
    uint32_t tests_ran = 0;
    const bool host_rdma_from_environment =
        tt::tt_metal::MetalContext::instance().rtoptions().get_enable_fabric_host_rdma();
    // Skip/execution accounting so the end-of-run summary can explain what actually executed
    // instead of only emitting a single "completed" line on success. See #48783.
    uint32_t groups_skipped_filter = 0;
    uint32_t groups_skipped_platform = 0;
    uint32_t groups_skipped_mesh_passthrough = 0;
    uint32_t groups_skipped_unsupported = 0;
    uint32_t groups_skipped_topology = 0;
    uint32_t groups_skipped_no_inter_mesh_pairs = 0;
    // Inter-mesh-only groups that found no inter-mesh pairs on a multi-mesh system. They would
    // otherwise run with no traffic and pass, so they fail the run instead.
    std::vector<std::string> groups_failed_no_inter_mesh_pairs;
    uint32_t tests_executed = 0;
    // Per-group outcome (name, status) for the end-of-run report, in execution order.
    std::vector<std::pair<std::string, std::string>> group_results;
    group_results.reserve(raw_test_configs.size());
    for (auto& test_config : raw_test_configs) {
        if (!cmdline_parser.check_filter(test_config, true)) {
            log_info(tt::LogTest, "Skipping Test Group: {} due to filter policy", test_config.name);
            groups_skipped_filter++;
            group_results.emplace_back(test_config.name, "SKIP:filter");
            continue;
        }
        if (builder.should_skip_test_on_platform(test_config)) {
            log_info(tt::LogTest, "Skipping Test Group: {} due to platform skip policy", test_config.name);
            groups_skipped_platform++;
            group_results.emplace_back(test_config.name, "SKIP:platform");
            continue;
        }
        if (builder.should_skip_test_for_disabled_mesh_passthrough(test_config)) {
            log_info(
                tt::LogTest,
                "Skipping Test Group: {} because sequential_mesh_passthrough requires "
                "TT_METAL_ENABLE_FABRIC_MESH_PASS_THROUGH=1",
                test_config.name);
            groups_skipped_mesh_passthrough++;
            group_results.emplace_back(test_config.name, "SKIP:mesh_passthrough");
            continue;
        }
        if (builder.should_skip_test_for_no_inter_mesh_pairs(test_config)) {
            log_warning(
                tt::LogTest,
                "Skipping Test Group: {} because every pattern is mesh_scope: inter_mesh and this is a "
                "single-mesh system, so there are no inter-mesh pairs to test",
                test_config.name);
            groups_skipped_no_inter_mesh_pairs++;
            group_results.emplace_back(test_config.name, "SKIP:no_inter_mesh_pairs");
            continue;
        }
        log_info(tt::LogTest, "Running Test Group: {}", test_config.name);

        const auto& topology = test_config.fabric_setup.topology;
        const auto& fabric_tensix_config = test_config.fabric_setup.fabric_tensix_config.value();
        if (test_config.performance_test_mode != PerformanceTestMode::NONE || perf_bd::router_telemetry()) {
            tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_bw_telemetry(true);
        }

        if (test_config.fabric_setup.use_vc2) {
            tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_vc2(true);
        }

        // The routers of a group are built with the host_rdma channel when the group or the environment asks for it.
        if (test_config.fabric_setup.host_rdma) {
            const bool has_host_rdma_traffic = tt::tt_fabric::fabric_tests::has_host_rdma_traffic(test_config);
            // A group that takes its fabric config from the mesh graph descriptor has no topology yet: the fabric
            // build decides for it.
            const auto checked_topology =
                test_config.fabric_setup.fabric_config_from_mgd ? tt::tt_fabric::Topology::Mesh : topology;
            if (const auto reason = tt::tt_fabric::fabric_tests::host_rdma_unsupported_reason(
                    checked_topology, fabric_tensix_config, has_host_rdma_traffic)) {
                log_warning(tt::LogTest, "Skipping Test Group: {} because {}", test_config.name, *reason);
                groups_skipped_unsupported++;
                group_results.emplace_back(test_config.name, "SKIP:host_rdma_unsupported");
                continue;
            }
        }
        tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(
            host_rdma_from_environment || test_config.fabric_setup.host_rdma);

        log_info(
            tt::LogTest,
            "Opening devices with topology: {} and fabric_tensix_config: {}",
            topology,
            fabric_tensix_config);

        bool open_devices_success = false;
        {
            ScopedPhase phase("open_devices");
            open_devices_success =
                test_context.open_devices(test_config.fabric_setup, test_config.channel_trimming_mode);
        }
        if (!open_devices_success) {
            log_warning(
                tt::LogTest, "Skipping Test Group: {} due to unsupported fabric configuration", test_config.name);
            groups_skipped_unsupported++;
            group_results.emplace_back(test_config.name, "SKIP:unsupported_config");
            continue;
        }

        // MGD-default (no topology): open_devices passed MGD_DEFAULT and the control plane resolved this rank's
        // concrete config, which open_devices read back into the fixture's topology. Mirror it into test_config so the
        // build/skip phase below (which reads fabric_setup.topology for sync/traffic generation) matches the live
        // fabric.
        if (test_config.fabric_setup.fabric_config_from_mgd) {
            test_config.fabric_setup.topology = fixture->get_topology();
        }

        // Validate device frequencies for performance tests. Validation runs only once
        // since device frequencies are cached in TestFixture for its lifetime.
        if (test_config.performance_test_mode != PerformanceTestMode::NONE) {
            if (!fixture->validate_device_frequencies_for_performance_tests()) {
                test_context.close_devices();
                return 1;  // Hard exit - cannot run performance benchmarks with invalid frequencies
            }
        }

        // Check topology-based skip conditions after devices are opened
        if (builder.should_skip_test_on_topology(test_config)) {
            log_info(tt::LogTest, "Skipping Test Group: {} due to topology skip policy", test_config.name);
            test_context.close_devices();
            groups_skipped_topology++;
            group_results.emplace_back(test_config.name, "SKIP:topology");
            continue;
        }
        tests_ran++;
        device_opened = true;
        group_results.emplace_back(test_config.name, "RAN");

        for (uint32_t iter = 0; iter < test_config.num_top_level_iterations; ++iter) {
            log_info(tt::LogTest, "Starting top-level iteration {}/{}", iter + 1, test_config.num_top_level_iterations);

            log_info(tt::LogTest, "Building tests");
            auto build_t0 = perf_bd::Clock::now();
            auto built_tests = builder.build_tests({test_config}, cmdline_parser);
            for (auto& built_test : built_tests) {
                test_context.split_senders_to_fit_core_limits(built_test);
            }
            if (perf_bd::enabled()) {
                perf_bd::Collector::get().add_phase("build_tests", perf_bd::ms_since(build_t0));
            }

            // A multi-mesh system where an inter-mesh-only group found no inter-mesh pairs: no inter-mesh
            // links are live (or the meshes are not adjacent). Fail the group rather than run it with no
            // traffic. Senders are built from the global pair lists, so every rank takes this branch.
            // built_tests can be empty when a fine-grained --filter (e.g. size.1024) drops every case;
            // that is not a missing-pairs problem, so it is left alone.
            if (TestConfigBuilder::is_inter_mesh_only(test_config) && !built_tests.empty() &&
                std::all_of(built_tests.begin(), built_tests.end(), [](const auto& built_test) {
                    return built_test.senders.empty();
                })) {
                log_error(
                    tt::LogTest,
                    "Test Group: {} found no inter-mesh pairs on a multi-mesh system. Every pattern is "
                    "mesh_scope: inter_mesh, but no inter-mesh links are live between adjacent meshes.",
                    test_config.name);
                groups_failed_no_inter_mesh_pairs.push_back(test_config.name);
                group_results.back().second = "FAIL:no_inter_mesh_pairs";
                break;
            }

            // Enable telemetry for both benchmark and latency modes to ensure buffer clearing
            test_context.set_telemetry_enabled(
                test_config.performance_test_mode != PerformanceTestMode::NONE || perf_bd::router_telemetry());
            // Set skip_packet_validation flag
            test_context.set_skip_packet_validation(test_config.skip_packet_validation);

            // Set code profiling enabled based on rtoptions
            auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
            test_context.set_code_profiling_enabled(rtoptions.get_enable_fabric_code_profiling_rx_ch_fwd());

            for (auto& built_test : built_tests) {
                log_info(tt::LogTest, "Running Test: {}", built_test.parametrized_name);
                tests_executed++;

                {
                    ScopedPhase phase("prepare");
                    // Prepare allocator and memory maps for this specific test
                    test_context.prepare_for_test(built_test);

                    // Set performance test mode for each iteration
                    test_context.set_performance_test_mode(built_test.performance_test_mode);

                    test_context.setup_devices();
                }
                log_info(tt::LogTest, "Device setup complete");

                {
                    ScopedPhase phase("traffic_config");
                    test_context.process_traffic_config(built_test);
                }
                log_info(tt::LogTest, "Traffic config processed");

                // Setup latency test mode AFTER process_traffic_config so that senders_/receivers_ maps are populated
                if (built_test.performance_test_mode == PerformanceTestMode::LATENCY) {
                    test_context.setup_latency_test_mode(built_test);
                }

                // Clear code profiling buffers before test execution
                if (test_context.get_code_profiling_enabled()) {
                    test_context.clear_code_profiling_buffers();
                }

                if (dump_built_tests) {
                    YamlTestConfigSerializer::dump({built_test}, output_stream);
                }

                log_info(tt::LogTest, "Compiling programs");
                {
                    ScopedPhase phase("create_kernels");
                    test_context.compile_programs();
                }

                {
                    ScopedPhase phase("barrier_pre");
                    // multi-host barrier to synchronize before starting the test (as we could be clearing out
                    // addresses)
                    fixture->barrier();
                }

                test_context.start_host_traffic_services();

                log_info(tt::LogTest, "Launching programs");
                {
                    ScopedPhase phase("enqueue_workload");
                    test_context.launch_programs();
                }

                // Returns once every host RDMA request has completed; does nothing for a test without host RDMA flows.
                test_context.drive_host_traffic();

                log_info(tt::LogTest, "Waiting for programs");
                {
                    ScopedPhase phase("wait");
                    test_context.wait_for_programs_with_progress();
                }

                if (test_context.did_last_test_hang()) {
                    log_error(
                        tt::LogTest,
                        "Test {} HUNG - aborting test suite. System may be in a bad state.",
                        built_test.parametrized_name);
                    test_context.record_hung_test(built_test.parametrized_name);
                    test_context.reset_devices();
                    break;
                }

                log_info(tt::LogTest, "Test {} Finished.", built_test.parametrized_name);

                auto post_t0 = perf_bd::Clock::now();
                test_context.process_telemetry_data(built_test);

                // Read and report code profiling results
                if (test_context.get_code_profiling_enabled()) {
                    test_context.read_code_profiling_results();
                    test_context.report_code_profiling_results();
                }

                if (perf_bd::enabled()) {
                    perf_bd::Collector::get().add_phase("telemetry_prof", perf_bd::ms_since(post_t0));
                }
                {
                    ScopedPhase phase("validate_readback");
                    test_context.validate_results();
                }
                post_t0 = perf_bd::Clock::now();

                // Performance profiling (bandwidth mode)
                if (test_context.get_performance_test_mode() == PerformanceTestMode::BANDWIDTH) {
                    test_context.profile_results(built_test);
                }

                // Latency measurement (latency test mode)
                if (test_context.get_performance_test_mode() == PerformanceTestMode::LATENCY) {
                    test_context.collect_latency_results();
                    test_context.report_latency_results(built_test);
                }

                if (test_context.get_telemetry_enabled()) {
                    test_context.clear_telemetry();
                }
                // Synchronize across all hosts after running the current test variant
                fixture->barrier();
                test_context.reset_devices();
                if (perf_bd::enabled()) {
                    perf_bd::Collector::get().add_phase("teardown", perf_bd::ms_since(post_t0));
                    perf_bd::Collector::get().end_test(built_test.parametrized_name);
                }
            }
            if (test_context.did_last_test_hang()) {
                break;
            }
        }
        if (test_context.did_last_test_hang()) {
            break;
        }
    }

    test_context.close_devices();

    if (perf_bd::enabled()) {
        perf_bd::Collector::get().report_run();
    }

    tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_bw_telemetry(false);

    // Generate summaries after all tests have run
    if (has_bandwidth_tests) {
        test_context.generate_bandwidth_summary();
    }
    if (has_latency_tests) {
        test_context.generate_latency_summary();
    }

    // Setup CSV files for CI to upload (handles both bandwidth and latency)
    if (has_bandwidth_tests || has_latency_tests) {
        test_context.setup_ci_artifacts();
    }

    // Always emit a run summary so a successful run is auditable -- how many groups ran, how
    // many were skipped and why, and how many individual tests executed -- rather than only a
    // single "completed" line. This also makes a run that executed nothing obvious. See #48783.
    const auto total_groups = raw_test_configs.size();
    const auto groups_skipped_total = groups_skipped_filter + groups_skipped_platform +
                                      groups_skipped_mesh_passthrough + groups_skipped_unsupported +
                                      groups_skipped_topology + groups_skipped_no_inter_mesh_pairs;
    const auto& failed_tests = test_context.get_all_failed_tests();
    const bool has_no_inter_mesh_pair_failures = !groups_failed_no_inter_mesh_pairs.empty();

    log_info(tt::LogTest, "=========== TEST RUN SUMMARY ===========");
    log_info(tt::LogTest, "Test groups: {} total, {} ran, {} skipped", total_groups, tests_ran, groups_skipped_total);
    if (groups_skipped_total > 0) {
        log_info(
            tt::LogTest,
            "  skipped breakdown: filter={}, platform={}, mesh_passthrough={}, unsupported_config={}, topology={}, "
            "no_inter_mesh_pairs={}",
            groups_skipped_filter,
            groups_skipped_platform,
            groups_skipped_mesh_passthrough,
            groups_skipped_unsupported,
            groups_skipped_topology,
            groups_skipped_no_inter_mesh_pairs);
    }
    log_info(tt::LogTest, "Per-group results:");
    for (const auto& [group_name, group_status] : group_results) {
        log_info(tt::LogTest, "  [{}] {}", group_status, group_name);
    }
    log_info(tt::LogTest, "Tests: {} executed, {} failed", tests_executed, failed_tests.size());
    if (!failed_tests.empty()) {
        log_error(tt::LogTest, "Failed tests:");
        for (const auto& failed_test : failed_tests) {
            log_error(tt::LogTest, "  - {}", failed_test);
        }
    }
    if (has_no_inter_mesh_pair_failures) {
        log_error(tt::LogTest, "Groups with no inter-mesh pairs on a multi-mesh system:");
        for (const auto& group_name : groups_failed_no_inter_mesh_pairs) {
            log_error(tt::LogTest, "  - {}", group_name);
        }
    }
    if (test_context.has_test_failures()) {
        log_error(tt::LogTest, "Result: FAILED - some tests failed golden comparison validation");
    } else if (has_no_inter_mesh_pair_failures) {
        // Keep the success marker out of the log: run_fabric_tests.sh counts it as a pass.
        log_error(tt::LogTest, "Result: FAILED - inter-mesh-only test group(s) found no inter-mesh pairs");
    } else if (device_opened) {
        // NOTE: keep this exact phrase. External harnesses (tools/scaleout/exabox/
        // run_fabric_tests.sh and analyze_fabric_results.py) count occurrences of
        // "All tests completed successfully" as the per-rank success marker.
        log_info(tt::LogTest, "All tests completed successfully");
    } else {
        log_warning(
            tt::LogTest, "Result: no test groups executed (all {} filtered, skipped, or unsupported)", total_groups);
        // Fail if every group was excluded solely by the filter – guards against a vacuous
        // run caused by a non-matching --filter expression (e.g. a typo or an unresolved
        // wildcard like 'name.*_short' that silently matches nothing).
        if (total_groups > 0 && groups_skipped_filter == total_groups) {
            TT_THROW(
                "No tests ran: all {} group(s) were excluded by the --filter expression. "
                "Check that the filter matches at least one test name.",
                total_groups);
        }
        // Same guard when the filter kept only inter-mesh-only groups and they were skipped for lack
        // of inter-mesh pairs, e.g. --filter 'name.CrossQuad*' on a single-mesh 4x32 run.
        if (total_groups > 0 && groups_skipped_no_inter_mesh_pairs > 0 &&
            groups_skipped_filter + groups_skipped_no_inter_mesh_pairs == total_groups) {
            TT_THROW(
                "No tests ran: the {} group(s) left after the --filter expression only send inter-mesh traffic, "
                "and this is a single-mesh system. Run them on a multi-mesh config (e.g. <N>x32x4).",
                groups_skipped_no_inter_mesh_pairs);
        }
    }
    log_info(tt::LogTest, "========================================");

    // Fail the run (non-zero exit) if any tests failed validation.
    if (test_context.has_test_failures()) {
        TT_THROW("Some tests failed golden comparison validation. See summary above.");
    }
    if (has_no_inter_mesh_pair_failures) {
        TT_THROW(
            "{} inter-mesh-only test group(s) found no inter-mesh pairs on a multi-mesh system. See summary above.",
            groups_failed_no_inter_mesh_pairs.size());
    }
    return 0;
}
