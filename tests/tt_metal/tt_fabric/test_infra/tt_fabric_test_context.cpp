// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/host_rdma/host_rdma.hpp"
#include <tt_stl/reflection.hpp>
#include "tests/tt_metal/tt_fabric/test_infra/tt_fabric_test_context.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <thread>

#include "impl/context/metal_context.hpp"
#include "tt_fabric_test_constants.hpp"
#include "tt_fabric_test_perf_breakdown.hpp"
#include "kernels/tt_fabric_test_pattern.hpp"
#include <llrt/tt_cluster.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

void TestContext::add_sync_traffic_to_devices(const TestConfig& config) {
    for (const auto& sync_config : config.sync_configs) {
        // currently initializing our sync configs to be on senders local to the current host
        const auto& sync_sender = sync_config.sender_config;
        if (fixture_->is_local_fabric_node_id(sync_sender.device)) {
            CoreCoord sync_core = sync_sender.core.value();
            const auto& device_coord = this->fixture_->get_device_coord(sync_sender.device);

            // Track global sync core for this device
            device_global_sync_cores_[sync_sender.device] = sync_core;

            // Process each already-split sync pattern for this device
            for (const auto& sync_pattern : sync_sender.patterns) {
                // Convert sync pattern to TestTrafficSenderConfig format
                const auto& dest = sync_pattern.destination.value();

                TrafficParameters sync_traffic_parameters = {
                    .chip_send_type = sync_pattern.ftype.value(),
                    .noc_send_type = sync_pattern.ntype.value(),
                    .payload_size_bytes = sync_pattern.size.value(),
                    .num_packets = sync_pattern.num_packets.value(),
                    .atomic_inc_val = sync_pattern.atomic_inc_val,
                    .mcast_start_hops = sync_pattern.mcast_start_hops,
                    .seed = config.seed,
                    .is_2D_routing_enabled = fixture_->is_2D_routing_enabled(),
                    .mesh_shape = this->fixture_->get_mesh_shape(),
                    .topology = this->fixture_->get_topology()};

                // For sync patterns, we use a dummy destination core and fixed sync address
                // The actual sync will be handled by atomic operations
                CoreCoord dummy_dst_core = {0, 0};  // Sync doesn't need specific dst core
                uint32_t sync_address = this->sender_memory_map_.get_global_sync_address();  // Hard-coded sync address
                uint32_t dst_noc_encoding =
                    this->fixture_->get_worker_noc_encoding(sync_core);  // populate the master coord

                TestTrafficSenderConfig sync_traffic_sender_config = {
                    .parameters = sync_traffic_parameters,
                    .src_node_id = sync_sender.device,
                    .dst_logical_core = dummy_dst_core,
                    .target_address = sync_address,
                    .atomic_inc_address = sync_address,
                    .dst_noc_encoding = dst_noc_encoding,
                    .link_id = sync_sender.link_id};  // Derive from SenderConfig (always 0 for sync)

                // Determine destination node IDs
                auto single_direction_hops = dest.hops.value();
                sync_traffic_sender_config.hops = single_direction_hops;
                // for 2d mcast case
                sync_traffic_sender_config.dst_node_ids = this->fixture_->get_dst_node_ids_from_hops(
                    sync_sender.device, single_direction_hops, sync_traffic_parameters.chip_send_type);
                // for 2d, we need to specify the mcast start node id
                if (fixture_->is_2D_routing_enabled() &&
                    sync_traffic_parameters.chip_send_type == ChipSendType::CHIP_MULTICAST) {
                    sync_traffic_sender_config.mcast_start_node_id =
                        fixture_->get_mcast_start_node_id(sync_sender.device, single_direction_hops);
                } else {
                    sync_traffic_sender_config.mcast_start_node_id = std::nullopt;
                }

                // Add sync config to the master sender on this device
                TestTrafficSyncConfig sync_traffic_sync_config = {
                    .sync_val = sync_config.sync_val, .sender_config = std::move(sync_traffic_sender_config)};

                this->test_devices_.at(device_coord)
                    .add_sender_sync_config(sync_core, std::move(sync_traffic_sync_config));
            }
        }
    }
}

// A receiver that starts after its sender has sent more packets than its buffer holds finds its first packets
// overwritten and waits for them forever. The global sync spans only one mesh, so across meshes (and hosts) it does not
// order a receiver's start before its senders'. In a sync test each receiver counts itself in its chip's sync core on
// entry, and the sync cores wait for a release that the host gives only once every receiver, on every host, has.
void TestContext::launch_programs() {
    fixture_->run_programs();

    // Latency tests run no sync kernel, and a mock cluster runs no kernels. The test config and the cluster decide
    // this, so every host takes the same branch and all of them reach the barrier.
    if (!global_sync_ || performance_test_mode_ == PerformanceTestMode::LATENCY ||
        tt::tt_metal::MetalContext::instance().get_cluster().is_mock_or_emulated()) {
        return;
    }
    wait_for_local_receivers_to_start();
    fixture_->barrier();
    release_local_sync_cores();
}

// Each receiver kernel counts itself in its chip's sync core on entry (SIGNAL_READY), so a chip's receivers are all
// running once that count reaches the chip's receiver count: one read per chip.
void TestContext::wait_for_local_receivers_to_start() const {
    constexpr auto timeout = std::chrono::seconds(30);
    constexpr auto poll_interval = std::chrono::microseconds(100);

    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const uint32_t ready_address = sender_memory_map_.get_sync_receivers_ready_address();

    struct PendingChip {
        FabricNodeId node_id;
        tt::ChipId physical_chip_id;
        CoreCoord sync_core;  // virtual
        uint32_t receivers;
    };
    std::vector<PendingChip> pending;
    for (const auto& [coord, test_device] : test_devices_) {
        const auto num_receivers = static_cast<uint32_t>(test_device.get_receivers().size());
        if (num_receivers == 0) {
            continue;
        }
        const auto sync_cores = test_device.get_sync_kernel_cores();
        TT_FATAL(
            sync_cores.size() == 1,
            "Sync test: device {} has receivers but {} sync cores (expected 1)",
            test_device.get_node_id(),
            sync_cores.size());
        const auto& node_id = test_device.get_node_id();
        pending.push_back(
            {node_id,
             control_plane.get_physical_chip_id_from_fabric_node_id(node_id),
             fixture_->get_virtual_core_from_logical_core(sync_cores.front()),
             num_receivers});
    }

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
        std::erase_if(pending, [&](const PendingChip& chip) {
            const auto ready =
                cluster.read_core<uint32_t>(chip.physical_chip_id, chip.sync_core, ready_address, sizeof(uint32_t));
            return ready.at(0) >= chip.receivers;
        });
        if (pending.empty()) {
            return;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            // Release anyway: the test then runs as it did without the start gate, and the hang detection sees a
            // receiver that never runs.
            log_warning(
                tt::LogTest,
                "{} chip(s) have receivers not started after {}s (first: device {}); releasing the senders anyway",
                pending.size(),
                timeout.count(),
                pending.front().node_id);
            return;
        }
        std::this_thread::sleep_for(poll_interval);
    }
}

void TestContext::release_local_sync_cores() const {
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const uint32_t release_address = sender_memory_map_.get_sync_start_release_address();
    const uint32_t release = 1;

    for (const auto& [coord, test_device] : test_devices_) {
        const auto physical_chip_id = control_plane.get_physical_chip_id_from_fabric_node_id(test_device.get_node_id());
        for (const auto& core : test_device.get_sync_kernel_cores()) {
            cluster.write_core(
                &release,
                sizeof(release),
                tt_cxy_pair(physical_chip_id, fixture_->get_virtual_core_from_logical_core(core)),
                release_address);
        }
    }
}

void TestContext::wait_for_programs_with_progress() {
    last_test_hung_ = false;

    if (!progress_config_.enabled) {
        fixture_->wait_for_programs();
        return;
    }

    progress_config_.show_workers = show_workers_;
    TestProgressMonitor monitor(this, progress_config_);

    if (progress_config_.granular) {
        fixture_->barrier();

        log_info(
            tt::LogTest,
            "Granular progress monitoring started (poll interval: {}s, hung threshold: {}s, "
            "confirmation rounds: {})",
            progress_config_.poll_interval_seconds,
            progress_config_.hung_threshold_seconds,
            progress_config_.hung_confirmation_rounds);

        auto result = monitor.poll_until_complete_or_hung();

        // Globally agree on whether ANY rank saw a hang. We can't make this decision
        // locally because exchange_hung_records() / write_*_report() involve
        // collective MPI ops that must be entered by every rank. If ranks made the
        // decision based only on local state, ranks with all-complete endpoints
        // would skip the collective and the hung ranks would deadlock waiting.
        using namespace tt::tt_metal::distributed::multihost;
        const auto& dist_ctx = DistributedContext::get_current_world();
        int my_rank = *dist_ctx->rank();
        const auto& records = monitor.get_hung_records();
        uint32_t local_hung = (result == MonitorResult::HUNG_DETECTED) ? static_cast<uint32_t>(records.size()) : 0;
        uint32_t global_hung = local_hung;
        if (*dist_ctx->size() > 1) {
            dist_ctx->all_reduce(
                ttsl::Span<uint32_t>(&local_hung, 1), ttsl::Span<uint32_t>(&global_hung, 1), ReduceOp::SUM);
        }

        if (global_hung > 0) {
            if (local_hung > 0) {
                log_warning(tt::LogTest, "Hang detected: {} endpoint(s) confirmed hung on this host", local_hung);
            } else {
                log_warning(
                    tt::LogTest,
                    "Hang detected on a peer rank ({} total endpoint(s) confirmed hung); participating in report "
                    "exchange",
                    global_hung);
            }

            // Phase 4: MPI exchange and report generation. Every rank must call
            // exchange_hung_records (it gathers per-rank counts internally); ranks
            // with zero local records simply contribute nothing.
            auto all_wire_records = monitor.exchange_hung_records(flow_descriptors_);

            if (my_rank == 0 && !all_wire_records.empty()) {
                monitor.write_summary_report(all_wire_records, flow_descriptors_);
                monitor.write_detailed_report(all_wire_records, flow_descriptors_);
            }

            if (progress_config_.wait_on_hang) {
                log_warning(tt::LogTest, "--wait-on-hang is set: blocking indefinitely. Ctrl-C to abort.");
                while (true) {
                    std::this_thread::sleep_for(std::chrono::seconds(60));
                }
            }

            TT_THROW(
                "Test aborted: {} endpoint(s) confirmed hung cluster-wide ({} on this host). "
                "Reports written to: {}  {}",
                global_hung,
                local_hung,
                monitor.get_summary_report_path().string(),
                monitor.get_detail_report_path().string());
        }

        log_info(tt::LogTest, "All endpoints complete, waiting for programs to finish...");
    } else {
        log_info(
            tt::LogTest,
            "Progress monitoring started (poll interval: {}s, hung threshold: {}s)",
            progress_config_.poll_interval_seconds,
            progress_config_.hung_threshold_seconds);

        bool completed = monitor.poll_until_complete();

        if (!completed) {
            last_test_hung_ = true;
            has_test_failures_ = true;
            log_error(tt::LogTest, "Skipping remaining steps for this test due to hang.");
            return;
        }
        log_info(tt::LogTest, "Progress monitoring complete, waiting for programs to finish...");
    }

    fixture_->wait_for_programs();
}

void TestContext::read_telemetry() {
    auto& telemetry_manager = get_telemetry_manager();
    telemetry_manager.read_telemetry();
}

void TestContext::clear_telemetry() {
    if (telemetry_manager_) {
        telemetry_manager_->clear_telemetry();
        telemetry_manager_->reset();
    }
    telemetry_entries_.clear();
}

void TestContext::clear_code_profiling_buffers() { get_code_profiler().clear_code_profiling_buffers(); }

void TestContext::read_code_profiling_results() { get_code_profiler().read_code_profiling_results(); }

void TestContext::report_code_profiling_results() { get_code_profiler().report_code_profiling_results(); }

void TestContext::process_telemetry_for_golden() {
    auto& telemetry_manager = get_telemetry_manager();
    telemetry_manager.process_telemetry_for_golden();
}

void TestContext::dump_raw_telemetry_csv(const TestConfig& config) {
    get_telemetry_manager().dump_raw_telemetry_csv(config);
}

void TestContext::collect_latency_results() {
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    latency_test_manager_->collect_latency_results(test_devices_);
}

void TestContext::report_latency_results(const TestConfig& config) {
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    latency_test_manager_->report_latency_results(config, test_devices_);
}

// Setup latency test workers with latency-specific configurations
void TestContext::setup_latency_test_workers(TestConfig& config) {
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    latency_test_manager_->setup_latency_test_workers(config, test_devices_);
}

// Configures latency test mode - validates config and sets performance_test_mode flag
void TestContext::setup_latency_test_mode(const TestConfig& config) {
    TT_FATAL(
        config.performance_test_mode == PerformanceTestMode::LATENCY,
        "setup_latency_test_mode called when latency test mode is not enabled");

    this->set_performance_test_mode(PerformanceTestMode::LATENCY);
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    latency_test_manager_->setup_latency_test_mode(config);
}

LatencyResultsManager::LatencyWorkerLocation TestContext::get_latency_sender_location() {
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    return latency_test_manager_->get_latency_sender_location(test_devices_);
}

LatencyResultsManager::LatencyWorkerLocation TestContext::get_latency_receiver_location() {
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    return latency_test_manager_->get_latency_receiver_location(test_devices_);
}

void TestContext::initialize_latency_results_csv_file() {
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    latency_test_manager_->initialize_results_csv_file(true);
}

void TestContext::generate_latency_summary() {
    TT_FATAL(latency_test_manager_, "Latency manager not initialized");
    latency_test_manager_->load_golden_csv();
    latency_test_manager_->generate_summary();
    if (latency_test_manager_->has_failures()) {
        has_test_failures_ = true;
    }
}

std::vector<std::string> TestContext::get_all_failed_tests() const {
    std::vector<std::string> combined;
    combined.insert(combined.end(), all_failed_bandwidth_tests_.begin(), all_failed_bandwidth_tests_.end());
    combined.insert(combined.end(), hung_tests_.begin(), hung_tests_.end());
    if (latency_test_manager_) {
        const auto failed = latency_test_manager_->get_failed_tests();
        combined.insert(combined.end(), failed.begin(), failed.end());
    }
    return combined;
}

void TestContext::init(
    std::shared_ptr<TestFixture> fixture,
    const tt::tt_fabric::fabric_tests::AllocatorPolicies& policies,
    bool use_dynamic_policies) {
    fixture_ = std::move(fixture);
    allocation_policies_ = size_receiver_rings_to_fill_l1(policies);
    use_dynamic_policies_ = use_dynamic_policies;

    initialize_memory_maps();

    if (use_dynamic_policies_) {
        policy_manager_ =
            std::make_unique<tt::tt_fabric::fabric_tests::DynamicPolicyManager>(*this->fixture_, *this->fixture_);
    }

    this->allocator_ = std::make_unique<tt::tt_fabric::fabric_tests::GlobalAllocator>(
        *this->fixture_, *this->fixture_, allocation_policies_, sender_memory_map_, receiver_memory_map_);

    bandwidth_profiler_ = std::make_unique<BandwidthProfiler>(*fixture_, *fixture_, *fixture_);
    bandwidth_results_manager_ = std::make_unique<BandwidthResultsManager>();
    latency_test_manager_ = std::make_unique<LatencyResultsManager>(*fixture_, sender_memory_map_);
}

void TestContext::split_senders_to_fit_core_limits(TestConfig& config) const {
    const std::optional<uint32_t> fixed_receiver_configs_per_core =
        use_dynamic_policies_ ? std::nullopt
                              : std::optional<uint32_t>(allocation_policies_.receiver_config.max_configs_per_core);
    tt::tt_fabric::fabric_tests::DynamicPolicyManager::split_senders_to_fit_core_limits(
        config, *fixture_, *fixture_, fixed_receiver_configs_per_core);
}

void TestContext::prepare_for_test(const TestConfig& config) {
    if (!use_dynamic_policies_) {
        return;
    }

    auto new_policy = policy_manager_->get_new_policy_for_test(config);

    if (new_policy.has_value()) {
        new_policy = size_receiver_rings_to_fill_l1(new_policy.value());
        update_memory_maps(new_policy.value());

        allocator_.reset();
        allocator_ = std::make_unique<tt::tt_fabric::fabric_tests::GlobalAllocator>(
            *fixture_, *fixture_, new_policy.value(), sender_memory_map_, receiver_memory_map_);
    }

    validate_packet_sizes_for_policy(config, receiver_memory_map_.get_payload_chunk_size());
}

void TestContext::setup_devices() {
    const auto& available_coords = this->fixture_->get_host_local_device_coordinates();
    for (const auto& coord : available_coords) {
        test_devices_.emplace(
            coord,
            TestDevice(
                coord,
                this->fixture_->get_mesh_device(),
                this->fixture_,
                this->fixture_,
                &sender_memory_map_,
                &receiver_memory_map_));
    }
}

void TestContext::reset_devices() {
    test_devices_.clear();
    device_global_sync_cores_.clear();
    device_local_sync_cores_.clear();
    flow_descriptors_.clear();
    host_rdma_driver_.reset();
    pending_host_rdma_flows_.clear();
    this->allocator_->reset();

    code_profiler_.reset();
    telemetry_manager_.reset();
    eth_readback_.reset();

    reset_local_variables();
}

void TestContext::reset_local_variables() {
    performance_test_mode_ = PerformanceTestMode::NONE;
    skip_packet_validation_ = false;
    global_sync_ = false;
}

void TestContext::report_delivery_stamps() {
    // exp 09: each Tensix poster's per-burst post times (its own clock), keyed by the flow id the receiver's DLOGR
    // carries.
    for (const auto& [device_coord, test_device] : test_devices_) {
        for (const auto& [core, stimulus] : test_device.get_stimuli()) {
            if (stimulus.flows_.size() != 1 || !stimulus.flows_[0].schedule.has_value() ||
                stimulus.flows_[0].schedule->poster != tt::tt_fabric::fabric_tests::RdmaPoster::Tensix) {
                continue;
            }
            const auto data = fixture_->read_buffer_from_cores(
                device_coord,
                {core},
                sender_memory_map_.get_result_buffer_address(),
                sender_memory_map_.get_result_buffer_size());
            const auto& words = data.at(core);
            const uint32_t bursts = words[tt::tt_fabric::fabric_tests::DLOG_BASE_WORD_INDEX];
            const uint32_t markers = words[tt::tt_fabric::fabric_tests::DLOG_BASE_WORD_INDEX + 1];
            std::string posts;
            std::string marker_bursts;
            for (uint32_t k = 0; k < std::min(bursts, tt::tt_fabric::fabric_tests::POSTER_MARKER_FLAGS_OFFSET); k++) {
                const uint32_t data = tt::tt_fabric::fabric_tests::DLOG_DATA_WORD_INDEX + k;
                posts += (k == 0 ? "" : ",") + std::to_string(words[data]);
                if (words[data + tt::tt_fabric::fabric_tests::POSTER_MARKER_FLAGS_OFFSET] != 0) {
                    marker_bursts += (marker_bursts.empty() ? "" : ",") + std::to_string(k);
                }
            }
            log_info(
                tt::LogTest,
                "PLOGT device={} core={} flow={} bursts={} burst={} posted={} post={} markers={} marker_bursts={} "
                "phases={}",
                test_device.get_node_id(),
                core,
                stimulus.flows_[0].flow_uid,
                bursts,
                stimulus.flows_[0].schedule->burst,
                words[TT_FABRIC_WORD_CNT_INDEX],
                posts,
                markers,
                marker_bursts,
                stimulus.flows_[0].schedule->phases);
        }
    }
    for (const auto& [device_coord, test_device] : test_devices_) {
        std::vector<CoreCoord> cores;
        for (const auto& [core, receiver] : test_device.get_receivers()) {
            if (std::any_of(receiver.configs_.begin(), receiver.configs_.end(), [](const auto& entry) {
                    return entry.first.monitor.has_value();
                })) {
                cores.push_back(core);
            }
        }
        if (cores.empty()) {
            continue;
        }
        const auto data = fixture_->read_buffer_from_cores(
            device_coord,
            cores,
            receiver_memory_map_.get_result_buffer_address(),
            receiver_memory_map_.get_result_buffer_size());
        for (const auto& [core, words] : data) {
            // Same order as create_receiver_kernels packs them: monitored configs in config order.
            uint32_t m = 0;
            uint32_t offset = 0;
            for (const auto& [config, _] : test_device.get_receivers().at(core).configs_) {
                if (!config.monitor.has_value()) {
                    continue;
                }
                const uint32_t laps = config.monitor->laps;
                const uint32_t stamped = words[tt::tt_fabric::fabric_tests::DLOG_BASE_WORD_INDEX + (2 * m)];
                const uint32_t max_overshoot = words[tt::tt_fabric::fabric_tests::DLOG_BASE_WORD_INDEX + (2 * m) + 1];
                std::string recv;
                recv.reserve(static_cast<size_t>(laps) * 11);
                for (uint32_t k = 0; k < std::min(stamped, laps); k++) {
                    if (k != 0) {
                        recv += ',';
                    }
                    recv += std::to_string(words[tt::tt_fabric::fabric_tests::DLOG_DATA_WORD_INDEX + offset + k]);
                }
                log_info(
                    tt::LogTest,
                    "DLOGR device={} core={} flow={} laps={} stamped={} max_overshoot={} inject={} inject_block={} "
                    "recv={}",
                    test_device.get_node_id(),
                    core,
                    config.flow_uid,
                    laps,
                    stamped,
                    max_overshoot,
                    config.monitor->inject_cycles,
                    config.monitor->inject_block,
                    recv);
                m++;
                offset += laps;
            }
        }
    }
}

void TestContext::profile_results(const TestConfig& config) {
    TT_FATAL(bandwidth_profiler_ && bandwidth_results_manager_, "Bandwidth managers not initialized");

    bandwidth_profiler_->profile_results(config, test_devices_, sender_memory_map_);
    report_delivery_stamps();

    if (telemetry_enabled_) {
        auto& telemetry_manager = get_telemetry_manager();
        bandwidth_profiler_->set_telemetry_bandwidth(
            telemetry_manager.get_measured_bw_min(),
            telemetry_manager.get_measured_bw_avg(),
            telemetry_manager.get_measured_bw_max());
    }

    const auto& latest_results = bandwidth_profiler_->get_latest_results();
    for (const auto& result : latest_results) {
        bandwidth_results_manager_->add_result(config, result);
    }
    bandwidth_results_manager_->add_summary(config, bandwidth_profiler_->get_latest_summary());

    if (!latest_results.empty()) {
        bandwidth_results_manager_->append_to_csv(config, latest_results.back());
    }
}

void TestContext::generate_bandwidth_summary() {
    TT_FATAL(bandwidth_results_manager_, "Bandwidth results manager not initialized");
    bandwidth_results_manager_->load_golden_csv();
    bandwidth_results_manager_->generate_summary();
    bandwidth_results_manager_->validate_against_golden();
    if (bandwidth_results_manager_->has_failures()) {
        const auto failed = bandwidth_results_manager_->get_failed_tests();
        all_failed_bandwidth_tests_.insert(all_failed_bandwidth_tests_.end(), failed.begin(), failed.end());
        has_test_failures_ = true;
    }
}

void TestContext::initialize_bandwidth_results_csv_file() {
    TT_FATAL(bandwidth_results_manager_, "Bandwidth results manager not initialized");
    bandwidth_results_manager_->initialize_results_csv_file(this->telemetry_enabled_);
}

void TestContext::prepare_in_program_host_rdma_services() {
    std::map<tt::ChipId, std::pair<uint32_t, uint32_t>> chosen;
    for (const PendingHostRdmaFlow& pending : pending_host_rdma_flows_) {
        const auto& schedule = pending.flow.schedule;
        if (!schedule.has_value() || !schedule->service_core.has_value()) {
            continue;
        }
        const auto xy = schedule->service_core.value();
        const auto [it, inserted] = chosen.emplace(pending.flow.src_chip, xy);
        TT_FATAL(it->second == xy, "Chip {}: its host_rdma flows name different service cores", pending.flow.src_chip);
        if (!inserted) {
            continue;
        }
        const CoreCoord core{xy.first, xy.second};
        auto& device = test_devices_.at(pending.flow.src_coord);
        TT_FATAL(
            !device.get_senders().contains(core) && !device.get_receivers().contains(core) &&
                !device.get_stimuli().contains(core),
            "Chip {}: host_rdma service core {} is already a test worker",
            pending.flow.src_chip,
            core.str());
        const uint32_t layout = host_rdma_driver_.create_in_program_service(
            fixture_->get_mesh_device(), pending.flow.src_chip, pending.flow.src_coord, core);
        device.add_shared_kernel_core(
            {.src = tt::tt_fabric::host_rdma::service_kernel_source(),
             .defines = tt::tt_fabric::host_rdma::service_kernel_extra_defines()},
            core,
            {layout});
    }
}

void TestContext::compile_programs() {
    namespace perf_bd = tt::tt_fabric::fabric_tests::perf_breakdown;
    fixture_->setup_workload();
    prepare_in_program_host_rdma_services();
    const bool latency_mode = performance_test_mode_ == PerformanceTestMode::LATENCY;
    const bool enable_kernel_benchmark =
        skip_packet_validation_ || (performance_test_mode_ == PerformanceTestMode::BANDWIDTH);
    std::vector<TestDevice*> devices;
    devices.reserve(test_devices_.size());
    for (auto& [coord, test_device] : test_devices_) {
        test_device.set_benchmark_mode(enable_kernel_benchmark);
        test_device.set_global_sync(global_sync_);
        test_device.set_progress_monitoring_enabled(progress_config_.enabled);

        auto device_id = test_device.get_node_id();
        test_device.set_sync_core(device_global_sync_cores_[device_id]);
        devices.push_back(&test_device);
    }

    auto build_device = [&](TestDevice& test_device) {
        const auto device_t0 = perf_bd::Clock::now();
        test_device.create_kernels();
        if (perf_bd::host_detail()) {
            perf_bd::Collector::get().add_device_build(perf_bd::ms_since(device_t0));
        }
    };

    // Each device's program is built from that device's own state, so the devices can be built on parallel threads.
    // Host writes go through the shared command queue: they are recorded during the build and issued afterwards in
    // device order, the same order as a serial build. The dispatch data collection / inspector mesh-buffer logging
    // debug options mutate shared state without a lock, which is why they cannot run in a parallel build.
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const bool parallel = devices.size() > 1 && !rtoptions.get_dispatch_data_collection_enabled() &&
                          !(rtoptions.get_inspector_enabled() && rtoptions.get_inspector_log_mesh_buffers());
    std::optional<perf_bd::ScopedDetail> devices_phase(std::in_place, "sub_ck_devices");
    if (parallel) {
        for (auto* test_device : devices) {
            test_device->set_defer_host_writes(true);
        }
        const size_t num_threads = std::min<size_t>(devices.size(), std::max(1u, std::thread::hardware_concurrency()));
        std::atomic<size_t> next_device{0};
        {
            std::vector<std::future<void>> workers;
            workers.reserve(num_threads);
            for (size_t t = 0; t < num_threads; t++) {
                workers.push_back(std::async(std::launch::async, [&] {
                    for (size_t i = next_device++; i < devices.size(); i = next_device++) {
                        build_device(*devices[i]);
                    }
                }));
            }
            // get() rethrows a build failure; the remaining futures join their threads when destroyed.
            for (auto& worker : workers) {
                worker.get();
            }
        }
        perf_bd::ScopedDetail flush_phase("sub_ck_deferred_writes");
        for (auto* test_device : devices) {
            test_device->set_defer_host_writes(false);
            test_device->flush_deferred_host_writes();
        }
    } else {  // serial build
        for (auto* test_device : devices) {
            build_device(*test_device);
        }
    }
    devices_phase.reset();

    // Benchmark runs generate and check no payloads, so there is nothing to report.
    if (!latency_mode && !enable_kernel_benchmark) {
        TestDevice::SfpuCoverage total;
        for (const auto* test_device : devices) {
            const auto& coverage = test_device->get_sfpu_coverage();
            total.sender_configs += coverage.sender_configs;
            total.generated += coverage.generated;
            total.receiver_configs += coverage.receiver_configs;
            total.verified += coverage.verified;
        }
        log_info(
            tt::LogTest,
            "SFPU coverage: payloads generated for {}/{} sender configs, checked for {}/{} receiver configs",
            total.generated,
            total.sender_configs,
            total.verified,
            total.receiver_configs);
    }

    if (show_workers_) {
        for (const auto& [coord, test_device] : test_devices_) {
            const auto& node_id = test_device.get_node_id();
            const auto& senders = test_device.get_senders();
            const auto& receivers = test_device.get_receivers();
            if (senders.empty() && receivers.empty()) {
                continue;
            }

            std::string eth_info;
            for (const auto& [core, sender] : senders) {
                for (const auto& [cfg, keys] : sender.get_configs()) {
                    for (const auto& key : keys) {
                        if (!eth_info.empty()) {
                            eth_info += ", ";
                        }
                        eth_info +=
                            std::string(enchantum::to_string(key.direction)) + "[" + std::to_string(key.link_idx) +
                            "]=ch" + std::to_string(static_cast<uint32_t>(key.eth_chan)) + "->D" +
                            (cfg.dst_node_ids.empty() ? std::string("?") : std::to_string(cfg.dst_node_ids[0].chip_id));
                    }
                }
            }

            log_info(
                tt::LogTest,
                "Device {}: {} sender(s), {} receiver(s){}",
                tt::tt_fabric::fabric_tests::format_device_label(node_id),
                senders.size(),
                receivers.size(),
                eth_info.empty() ? "" : "; sender eth channels: " + eth_info);
        }
    }

    // Host writes were issued non-blocking; make sure they have landed before the programs run.
    {
        perf_bd::ScopedPhase phase("sub_write_flush");  // nested inside create_kernels
        fixture_->barrier_reads();
    }

    // Enqueue all programs
    perf_bd::ScopedDetail add_programs_phase("sub_ck_add_programs");
    for (auto& [coord, test_device] : test_devices_) {
        auto& program_handle = test_device.get_program_handle();
        if (program_handle.impl().num_kernels()) {
            fixture_->enqueue_program(coord, std::move(program_handle));
        }
    }
}

void TestContext::enable_progress_monitoring(const ProgressMonitorConfig& config) {
    progress_config_ = config;
    progress_config_.enabled = true;
}

void TestContext::process_telemetry_data(TestConfig& built_test_config) {
    if (this->get_telemetry_enabled() && performance_test_mode_ != PerformanceTestMode::LATENCY) {
        this->read_telemetry();
        this->process_telemetry_for_golden();
        this->dump_raw_telemetry_csv(built_test_config);
    }
}

void TestContext::validate_results() {
    if (performance_test_mode_ != PerformanceTestMode::NONE) {
        log_info(
            tt::LogTest,
            "Skipping validation (performance_test_mode: {})",
            enchantum::to_string(performance_test_mode_));
        return;
    }

    constexpr uint32_t MAX_CONCURRENT_DEVICES = 16;

    std::vector<std::pair<MeshCoordinate, const TestDevice*>> devices;
    devices.reserve(test_devices_.size());
    for (const auto& [coord, device] : test_devices_) {
        devices.push_back({coord, &device});
    }

    for (size_t i = 0; i < devices.size(); i += MAX_CONCURRENT_DEVICES) {
        size_t group_end = std::min(i + MAX_CONCURRENT_DEVICES, devices.size());

        std::vector<TestDevice::ValidationReadOps> read_ops;
        read_ops.reserve(group_end - i);
        for (size_t j = i; j < group_end; ++j) {
            read_ops.push_back(devices[j].second->initiate_results_readback());
        }

        fixture_->barrier_reads();

        for (size_t j = i; j < group_end; ++j) {
            devices[j].second->validate_results_after_readback(read_ops[j - i]);
        }
    }
}

void TestContext::set_code_profiling_enabled(bool enabled) {
    code_profiling_enabled_ = enabled;
    if (code_profiler_) {
        code_profiler_->set_enabled(enabled);
    }
}

void TestContext::setup_ci_artifacts() {
    std::filesystem::path tt_metal_home =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir());
    std::filesystem::path ci_artifacts_path = tt_metal_home / std::string(CI_ARTIFACTS_DIR);
    if (!std::filesystem::exists(ci_artifacts_path)) {
        try {
            std::filesystem::create_directories(ci_artifacts_path);
        } catch (const std::filesystem::filesystem_error& e) {
            log_error(
                tt::LogTest, "Failed to create CI artifacts directory, skipping CI artifacts creation: {}", e.what());
            return;
        }
    }

    if (bandwidth_results_manager_) {
        bandwidth_results_manager_->setup_ci_artifacts();
    }
    if (latency_test_manager_) {
        latency_test_manager_->setup_ci_artifacts();
    }
    log_trace(tt::LogTest, "Copied CSV files to CI artifacts directory: {}", ci_artifacts_path.string());
}

void TestContext::initialize_memory_maps() { update_memory_maps(allocation_policies_); }

// Each receiver config's ring is as large as the receiver core's L1 allows: the receiver core's L1 from the end of
// its fixed regions up to the compute verifier's request and flag pages at the top, split evenly over
// max_configs_per_core. The rings are the last region of the receiver layout (ReceiverMemoryMap), so nothing follows
// them. The chunk size also sets each flow's credits (calculate_credit_config), so deeper rings mean more credits per
// flow. A default_payload_chunk_size set in the yaml is kept as is.
tt::tt_fabric::fabric_tests::AllocatorPolicies TestContext::size_receiver_rings_to_fill_l1(
    tt::tt_fabric::fabric_tests::AllocatorPolicies policies) const {
    if (policies.payload_chunk_size_from_yaml) {
        return policies;
    }

    const uint32_t num_configs = std::max<uint32_t>(policies.receiver_config.max_configs_per_core, 1);
    // The rings end where the compute verifier's request and flag pages begin.
    const uint32_t rings_end = tt::tt_fabric::fabric_tests::sfpu_verify_control_base();
    // Where the rings start: the receiver layout with empty rings.
    const tt::tt_fabric::fabric_tests::ReceiverMemoryMap layout_without_rings(
        fixture_->get_l1_unreserved_base(),
        fixture_->get_l1_unreserved_size(),
        fixture_->get_l1_alignment(),
        0,
        num_configs);
    const uint32_t rings_base = layout_without_rings.payload_chunks.start;
    TT_FATAL(rings_base < rings_end, "Receiver rings start at {:#x}, past the usable end {:#x}", rings_base, rings_end);
    const uint32_t ring_bytes = ((rings_end - rings_base) / num_configs) & ~uint32_t{63};
    log_info(
        tt::LogTest,
        "Receiver rings fill L1: {} B per config, {} configs per core from {:#x} to {:#x}",
        ring_bytes,
        num_configs,
        rings_base,
        rings_end);
    policies.default_payload_chunk_size = ring_bytes;
    return policies;
}

void TestContext::update_memory_maps(const tt::tt_fabric::fabric_tests::AllocatorPolicies& policies) {
    auto l1_unreserved_base = fixture_->get_l1_unreserved_base();
    auto l1_unreserved_size = fixture_->get_l1_unreserved_size();
    auto l1_alignment = fixture_->get_l1_alignment();

    sender_memory_map_ =
        tt::tt_fabric::fabric_tests::SenderMemoryMap(l1_unreserved_base, l1_unreserved_size, l1_alignment);

    receiver_memory_map_ = tt::tt_fabric::fabric_tests::ReceiverMemoryMap(
        l1_unreserved_base,
        l1_unreserved_size,
        l1_alignment,
        policies.default_payload_chunk_size,
        policies.receiver_config.max_configs_per_core);

    if (!sender_memory_map_.is_valid() || !receiver_memory_map_.is_valid()) {
        TT_THROW("Invalid memory map configuration");
    }
}

void TestContext::validate_packet_sizes_for_policy(const TestConfig& config, uint32_t payload_chunk_size) {
    uint32_t max_packet_size = 0;
    for (const auto& sender : config.senders) {
        for (const auto& pattern : sender.patterns) {
            if (pattern.size.has_value()) {
                max_packet_size = std::max(max_packet_size, pattern.size.value());
            }
        }
    }

    if (max_packet_size > payload_chunk_size) {
        TT_FATAL(
            false,
            "Test '{}' configuration is INVALID!\n"
            "  Max packet size: {} bytes\n"
            "  Computed buffer size: {} bytes\n"
            "  The packet size exceeds buffer capacity.\n"
            "  Fix: Reduce packet size to <= {} bytes or adjust parametrization.",
            config.parametrized_name,
            max_packet_size,
            payload_chunk_size,
            payload_chunk_size);
    }
}

void TestContext::process_traffic_config(TestConfig& config) {
    // Latency test mode: manually populate senders_ and receivers_ maps
    // with latency-specific kernels and configurations
    if (config.performance_test_mode == PerformanceTestMode::LATENCY) {
        setup_latency_test_workers(config);
        return;
    }

    if (inter_domain_) {
        split_by_domain(config);
    }

    log_debug(tt::LogTest, "Allocating resources for test config");
    this->allocator_->allocate_resources(config);
    log_debug(tt::LogTest, "Resource allocation complete");

    if (inter_domain_) {
        exchange_peer_receivers(config);
        host_rdma_driver_.set_peer_barrier([this] { inter_domain_->barrier(); });
    }

    // With sync, a device uses the unified connection manager whenever its sync core can share a link with another
    // client that needs a mux there, so the sync core goes through that mux rather than claiming the router channel the
    // mux holds:
    // - flow control: receivers return credits over the senders' links (every device)
    // - senders sharing a link (e.g. the pieces of a split sender): they reach that link through a mux (only the
    //   devices where this happens)
    // The other devices keep separate managers, which avoid the mux overhead.
    if (config.global_sync) {
        const auto links_shared_by_senders =
            tt::tt_fabric::fabric_tests::DynamicPolicyManager::find_links_shared_by_senders(
                config, *this->fixture_, *this->fixture_);
        for (auto& [_, device] : test_devices_) {
            if (config.enable_flow_control || links_shared_by_senders.contains(device.get_node_id())) {
                device.set_use_unified_connection_manager(true);
            }
        }
    }

    // Transfer pristine cores from allocator to each device
    for (auto& [coord, device] : test_devices_) {
        auto node_id = device.get_node_id();
        auto pristine_cores = allocator_->get_pristine_cores_for_device(node_id);
        device.set_pristine_cores(std::move(pristine_cores));
    }

    if (config.global_sync) {
        // set it only after the test_config is built since it needs set the sync value during expand the high-level
        // patterns.
        this->set_global_sync(config.global_sync);
        this->set_performance_test_mode(config.performance_test_mode);
        this->set_skip_packet_validation(config.skip_packet_validation);

        // Convert sync configs to traffic configs recognized by the test devuces
        this->add_sync_traffic_to_devices(config);

        log_debug(tt::LogTest, "Enabled sync and created sync configs");
        log_debug(tt::LogTest, "Set performance test mode to: {}", performance_test_mode_);

        if (!device_global_sync_cores_.empty()) {
            CoreCoord reference_sync_core = device_global_sync_cores_.begin()->second;
            for (const auto& [device_id, sync_core] : device_global_sync_cores_) {
                if (sync_core.x != reference_sync_core.x || sync_core.y != reference_sync_core.y) {
                    TT_THROW(
                        "Global sync requires all devices to use the same sync core coordinate. "
                        "Device {} uses sync core ({}, {}) but expected ({}, {}) based on first device.",
                        device_id.chip_id,
                        sync_core.x,
                        sync_core.y,
                        reference_sync_core.x,
                        reference_sync_core.y);
                }
            }
            log_debug(
                tt::LogTest,
                "Validated sync core consistency: all {} devices use sync core ({}, {})",
                device_global_sync_cores_.size(),
                reference_sync_core.x,
                reference_sync_core.y);
        }
    }

    for (const auto& sender : config.senders) {
        for (const auto& pattern : sender.patterns) {
            // Track local sync core for this device
            device_local_sync_cores_[sender.device].push_back(sender.core.value());

            // The allocator has already filled in all the necessary details.
            // We just need to construct the TrafficConfig and pass it to add_traffic_config.
            const auto& dest = pattern.destination.value();

            TrafficParameters traffic_parameters = {
                .chip_send_type = pattern.ftype.value(),
                .noc_send_type = pattern.ntype.value(),
                .payload_size_bytes = pattern.size.value(),
                .num_packets = pattern.num_packets.value(),
                .atomic_inc_val = pattern.atomic_inc_val,
                .flush = pattern.flush,
                .mcast_start_hops = pattern.mcast_start_hops,
                .enable_flow_control = config.enable_flow_control,
                .seed = config.seed,
                .is_2D_routing_enabled = fixture_->is_2D_routing_enabled(),
                .mesh_shape = this->fixture_->get_mesh_shape(),
                .topology = this->fixture_->get_topology()};
            if (pattern.ntype->type == NocSendType::NOC_UNICAST_SCATTER_WRITE) {
                traffic_parameters.scatter_chunk_sizes = scatter_chunk_sizes(
                    pattern.ntype->options_or_default<ScatterWriteOptions>(),
                    pattern.size.value(),
                    fixture_->get_l1_alignment());
            }

            TestTrafficConfig traffic_config = {
                .parameters = traffic_parameters,
                .src_node_id = sender.device,
                .src_logical_core = sender.core,
                .dst_logical_core = dest.core,
                .target_address = dest.target_address,
                .atomic_inc_address = dest.atomic_inc_address,
                .link_id = sender.link_id,
                .noc_id = sender.noc_id,
                .vc_id = sender.vc_id.value_or(tt::tt_fabric::fabric_tests::default_worker_vc_id),
                .host_rdma = sender.is_host_rdma(),
                .rdma_schedule = pattern.rdma_schedule,
                .sender_credit_info = pattern.sender_credit_info,
                .credit_return_batch_size = pattern.credit_return_batch_size,
            };

            if (dest.device.has_value()) {
                traffic_config.dst_node_ids = {dest.device.value()};
            }
            if (dest.hops.has_value()) {
                traffic_config.hops = dest.hops;
            }
            // D1: the stream's patterns are its packet segments in order, so the monitored segment's index is this
            // pattern's.
            const auto pattern_index = static_cast<uint32_t>(&pattern - sender.patterns.data());
            if (sender.stream.has_value() && sender.stream->monitor_segment == pattern_index) {
                traffic_config.monitor = tt::tt_fabric::fabric_tests::DeliveryMonitor{
                    .laps = sender.stream->repeat,
                    .inject_cycles = sender.stream->monitor_inject,
                    .inject_block = sender.stream->monitor_block};
            }
            if (inter_domain_) {
                if (sender.is_host_rdma() && !keeps_host_rdma_flow(sender, pattern)) {
                    continue;
                }
                set_cross_domain_role(sender, pattern, traffic_config);
            }
            this->add_traffic_config(traffic_config);
        }

        // The sender core's traffic configs are this sender's patterns, in order, so the stream
        // program indexes them directly.
        if (sender.stream.has_value() && fixture_->is_local_fabric_node_id(sender.device)) {
            const auto& src_coord = this->fixture_->get_device_coord(sender.device);
            this->test_devices_.at(src_coord).set_sender_stream(sender.core.value(), sender.stream.value());
        }
    }
}

void TestContext::add_traffic_config(const TestTrafficConfig& traffic_config) {
    const auto& src_node_id = traffic_config.src_node_id;

    CoreCoord src_logical_core = traffic_config.src_logical_core.value();
    CoreCoord dst_logical_core = traffic_config.dst_logical_core.value();
    uint32_t target_address = traffic_config.target_address.value_or(0);
    uint32_t atomic_inc_address = traffic_config.atomic_inc_address.value_or(0);

    std::vector<FabricNodeId> dst_node_ids;
    std::optional<std::unordered_map<RoutingDirection, uint32_t>> hops = std::nullopt;

    if (traffic_config.hops.has_value()) {
        hops = traffic_config.hops;
        dst_node_ids = this->fixture_->get_dst_node_ids_from_hops(
            traffic_config.src_node_id, hops.value(), traffic_config.parameters.chip_send_type);
    } else {
        dst_node_ids = traffic_config.dst_node_ids.value();

        if (src_node_id.mesh_id == dst_node_ids[0].mesh_id) {
            hops = this->fixture_->get_hops_to_chip(src_node_id, dst_node_ids[0]);
        }
    }

    std::optional<FabricNodeId> mcast_start_node_id = std::nullopt;
    if (fixture_->is_2D_routing_enabled() && traffic_config.parameters.chip_send_type == ChipSendType::CHIP_MULTICAST) {
        mcast_start_node_id = fixture_->get_mcast_start_node_id(src_node_id, hops.value());
    }

    uint32_t dst_noc_encoding = this->fixture_->get_worker_noc_encoding(dst_logical_core);
    uint32_t sender_id = fixture_->get_worker_id(traffic_config.src_node_id, src_logical_core);

    uint32_t payload_buffer_size = receiver_memory_map_.get_payload_chunk_size();

    // Build flow descriptor before local ownership checks so every host
    // assigns the same deterministic flow_uid for cross-host collation.
    std::vector<FabricNodeId> descriptor_dsts = dst_node_ids;
    std::sort(descriptor_dsts.begin(), descriptor_dsts.end());

    FlowUid flow_uid = static_cast<FlowUid>(flow_descriptors_.size());
    flow_descriptors_.push_back(FlowDescriptor{
        .src_node_id = src_node_id,
        .src_logical_core = src_logical_core,
        .dst_node_ids = std::move(descriptor_dsts),
        .dst_logical_core = dst_logical_core,
        .link_id = traffic_config.link_id,
        .vc_id = traffic_config.vc_id,
        .chip_send_type = traffic_config.parameters.chip_send_type,
        .noc_send_type = traffic_config.parameters.noc_send_type.type,
        .num_packets = traffic_config.parameters.num_packets,
        .payload_size_bytes = traffic_config.parameters.payload_size_bytes,
    });

    TestTrafficSenderConfig sender_config = {
        .parameters = traffic_config.parameters,
        .src_node_id = traffic_config.src_node_id,
        .dst_node_ids = dst_node_ids,
        .hops = hops,
        .mcast_start_node_id = mcast_start_node_id,
        .dst_logical_core = dst_logical_core,
        .target_address = target_address,
        .atomic_inc_address = atomic_inc_address,
        .dst_noc_encoding = dst_noc_encoding,
        .payload_buffer_size = payload_buffer_size,
        .link_id = traffic_config.link_id,
        .noc_id = traffic_config.noc_id,
        .vc_id = traffic_config.vc_id,
        .flow_uid = flow_uid};

    TestTrafficReceiverConfig receiver_config = {
        .parameters = traffic_config.parameters,
        .sender_id = sender_id,
        .target_address = target_address,
        .atomic_inc_address = atomic_inc_address,
        .payload_buffer_size = payload_buffer_size,
        .link_id = traffic_config.link_id,
        .flow_uid = flow_uid,
        .monitor = traffic_config.monitor};

    if (traffic_config.host_rdma) {
        TT_FATAL(dst_node_ids.size() == 1, "A host_rdma flow has one destination, got {}", dst_node_ids.size());
        add_host_rdma_traffic_config(traffic_config, dst_node_ids[0], std::move(receiver_config));
        return;
    }

    if (traffic_config.parameters.enable_flow_control) {
        TT_FATAL(
            traffic_config.sender_credit_info.has_value(),
            "Sender credit info not allocated for sender {} with flow control enabled",
            traffic_config.src_node_id);

        sender_config.sender_credit_info = traffic_config.sender_credit_info.value();

        TT_FATAL(
            traffic_config.credit_return_batch_size.has_value(),
            "Credit batch size not calculated for sender {} with flow control enabled",
            traffic_config.src_node_id);
        uint32_t credit_return_batch_size = traffic_config.credit_return_batch_size.value();

        receiver_config.receiver_credit_info = ReceiverCreditInfo{
            .receiver_node_id = FabricNodeId(MeshId{0}, 0),
            .sender_node_id = traffic_config.src_node_id,
            .sender_logical_core = src_logical_core,
            .sender_noc_encoding = fixture_->get_worker_noc_encoding(src_logical_core),
            .credit_return_address = 0,
            .credit_return_batch_size = credit_return_batch_size,
            .hops = std::nullopt};
    } else {
        sender_config.sender_credit_info = std::nullopt;
        receiver_config.receiver_credit_info = std::nullopt;
    }

    uint32_t receiver_idx = 0;
    for (const auto& dst_node_id : dst_node_ids) {
        if (fixture_->is_local_fabric_node_id(dst_node_id)) {
            const auto& dst_coord = this->fixture_->get_device_coord(dst_node_id);
            TestTrafficReceiverConfig per_receiver_config = receiver_config;

            if (traffic_config.parameters.enable_flow_control) {
                TT_FATAL(
                    per_receiver_config.receiver_credit_info.has_value(),
                    "Receiver credit info not allocated for receiver with flow control enabled");

                uint32_t credit_chunk_base = sender_config.sender_credit_info->credit_reception_address_base;
                uint32_t credit_return_address =
                    SenderMemoryMap::get_receiver_credit_address(credit_chunk_base, receiver_idx);

                per_receiver_config.receiver_credit_info->receiver_node_id = dst_node_id;
                per_receiver_config.receiver_credit_info->credit_return_address = credit_return_address;

                std::optional<std::unordered_map<RoutingDirection, uint32_t>> reverse_hops = std::nullopt;
                if (src_node_id.mesh_id == dst_node_id.mesh_id) {
                    reverse_hops = fixture_->get_hops_to_chip(dst_node_id, src_node_id);
                }
                per_receiver_config.receiver_credit_info->hops = reverse_hops;
            }

            this->test_devices_.at(dst_coord).add_receiver_traffic_config(dst_logical_core, per_receiver_config);
        }

        receiver_idx++;
    }

    if (fixture_->is_local_fabric_node_id(src_node_id)) {
        const auto& src_coord = this->fixture_->get_device_coord(src_node_id);
        auto& src_test_device = this->test_devices_.at(src_coord);
        src_test_device.add_sender_traffic_config(src_logical_core, std::move(sender_config));
    }
}

namespace {
using tt::tt_fabric::fabric_tests::XdRole;

uint32_t sender_domain(const tt::tt_fabric::fabric_tests::SenderConfig& sender) { return sender.domain.value_or(0); }

uint32_t dest_domain(
    const tt::tt_fabric::fabric_tests::SenderConfig& sender,
    const tt::tt_fabric::fabric_tests::TrafficPatternConfig& pattern) {
    return pattern.destination.has_value() ? pattern.destination->domain.value_or(sender_domain(sender))
                                           : sender_domain(sender);
}

uint32_t flow_key(uint32_t sender_index, uint32_t pattern_index) { return (sender_index << 16) | pattern_index; }

// A receiver of an In flow, published to the domain that sends it.
struct XdReceiverRecord {
    uint32_t key = 0;
    uint32_t domain = 0;
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t target_address = 0;
    uint32_t atomic_inc_address = 0;
    uint32_t mesh = 0;
    uint32_t chip = 0;
    uint32_t ring_bytes = 0;
};
}  // namespace

// exp 14: keep the patterns that touch this domain: its own (Local or Out) and the peer's into it (In). Both domains
// built the same test from the same YAML, so a flow's key (its sender's and pattern's index before this filter) names
// it alike on both sides. The device coordinates in the YAML are each domain's own.
void TestContext::split_by_domain(TestConfig& config) {
    TT_FATAL(!config.global_sync, "exp 14: global sync is not supported across domains");
    const uint32_t mine = inter_domain_->domain();
    std::vector<tt::tt_fabric::fabric_tests::SenderConfig> kept;
    uint32_t local = 0, out = 0, in = 0;
    for (uint32_t i = 0; i < config.senders.size(); ++i) {
        auto sender = config.senders[i];
        sender.xd_index = i;
        const uint32_t sd = sender_domain(sender);
        TT_FATAL(sd < 2, "sender {}: domain {} (a two-domain run has domains 0 and 1)", i, sd);
        std::vector<tt::tt_fabric::fabric_tests::TrafficPatternConfig> patterns;
        for (uint32_t j = 0; j < sender.patterns.size(); ++j) {
            auto pattern = sender.patterns[j];
            pattern.xd_pattern_index = j;
            const uint32_t dd = dest_domain(sender, pattern);
            TT_FATAL(
                dd == sd || sender.is_host_rdma(),
                "sender {} pattern {}: only host_rdma flows cross domains (exp 14)",
                i,
                j);
            if (sd == mine || dd == mine) {
                local += (sd == dd);
                out += (sd == mine && dd != mine);
                in += (sd != mine && dd == mine);
                patterns.push_back(std::move(pattern));
            }
        }
        if (!patterns.empty()) {
            sender.patterns = std::move(patterns);
            kept.push_back(std::move(sender));
        }
    }
    log_info(
        tt::LogTest,
        "inter-domain: domain {} keeps {} of {} senders: {} local, {} outgoing, {} incoming flows",
        mine,
        kept.size(),
        config.senders.size(),
        local,
        out,
        in);
    config.senders = std::move(kept);
}

// exp 14: publish the receivers of this domain's In flows (allocated here) to the peer, and keep the peer's receivers
// of this domain's Out flows. Collective: both domains call it once per test, after allocation.
void TestContext::exchange_peer_receivers(const TestConfig& config) {
    const uint32_t mine = inter_domain_->domain();
    std::vector<XdReceiverRecord> records;
    for (const auto& sender : config.senders) {
        if (sender_domain(sender) == mine) {
            continue;
        }
        for (const auto& pattern : sender.patterns) {
            const auto& dest = pattern.destination.value();
            // exp 24: in a domain of several meshes only the rank that owns the destination publishes its receiver.
            if (!fixture_->is_local_fabric_node_id(dest.device.value())) {
                continue;
            }
            const auto core = fixture_->get_virtual_core_from_logical_core(dest.core.value());
            records.push_back(XdReceiverRecord{
                .key = flow_key(sender.xd_index, pattern.xd_pattern_index),
                .domain = mine,
                .x = static_cast<uint32_t>(core.x),
                .y = static_cast<uint32_t>(core.y),
                .target_address = dest.target_address.value(),
                .atomic_inc_address = dest.atomic_inc_address.value(),
                .mesh = *dest.device->mesh_id,
                .chip = dest.device->chip_id,
                .ring_bytes = receiver_memory_map_.get_payload_chunk_size()});
        }
    }
    xd_peer_rx_.clear();
    for (const auto& r : inter_domain_->all_gather(records)) {
        if (r.domain == mine) {
            continue;
        }
        xd_peer_rx_[r.key] = tt::tt_fabric::fabric_tests::TestTrafficConfig::PeerReceiver{
            .node = FabricNodeId(MeshId{r.mesh}, r.chip),
            .virtual_core = CoreCoord(r.x, r.y),
            .target_address = r.target_address,
            .atomic_inc_address = r.atomic_inc_address,
            .ring_bytes = r.ring_bytes};
        log_info(
            tt::LogTest,
            "inter-domain: flow {:#x} lands on domain {} {} core {} ring 0x{:x} counter 0x{:x}",
            r.key,
            r.domain,
            FabricNodeId(MeshId{r.mesh}, r.chip),
            CoreCoord(r.x, r.y).str(),
            r.target_address,
            r.atomic_inc_address);
    }
}

bool TestContext::keeps_host_rdma_flow(
    const tt::tt_fabric::fabric_tests::SenderConfig& sender,
    const tt::tt_fabric::fabric_tests::TrafficPatternConfig& pattern) const {
    const uint32_t mine = inter_domain_->domain();
    const uint32_t sd = sender_domain(sender);
    const uint32_t dd = dest_domain(sender, pattern);
    const bool src_here = sd == mine && fixture_->is_local_fabric_node_id(sender.device);
    const bool dst_here = dd == mine && fixture_->is_local_fabric_node_id(pattern.destination->device.value());
    if (sd != dd) {
        return src_here || dst_here;
    }
    TT_FATAL(
        src_here == dst_here,
        "exp 24: host_rdma flow from {} to {} crosses meshes of one domain; this rank owns only one end",
        sender.device,
        pattern.destination->device.value());
    return src_here;
}

// exp 14: Out flows get the peer's receiver and the cable they leave by (the sender chip's cable on the pattern's
// exit_plane); In flows only mark the role.
void TestContext::set_cross_domain_role(
    const tt::tt_fabric::fabric_tests::SenderConfig& sender,
    const tt::tt_fabric::fabric_tests::TrafficPatternConfig& pattern,
    tt::tt_fabric::fabric_tests::TestTrafficConfig& traffic_config) const {
    const uint32_t mine = inter_domain_->domain();
    const uint32_t sd = sender_domain(sender);
    const uint32_t dd = dest_domain(sender, pattern);
    if (sd == dd) {
        return;
    }
    if (dd == mine) {
        traffic_config.xd_role = XdRole::In;
        return;
    }
    traffic_config.xd_role = XdRole::Out;
    const uint32_t key = flow_key(sender.xd_index, pattern.xd_pattern_index);
    const auto it = xd_peer_rx_.find(key);
    TT_FATAL(it != xd_peer_rx_.end(), "inter-domain: no receiver from domain {} for flow {:#x}", dd, key);
    traffic_config.xd_peer_rx = it->second;
    const uint32_t plane = pattern.destination->exit_plane.value_or(0);
    // exp 22: a sender may leave by another chip's cable (exit_chip); the host_rdma service then sends toward that
    // chip on the cable's plane (HostRdmaService::channel_out_by).
    const FabricNodeId exit_node = pattern.destination->exit_chip.has_value()
                                       ? FabricNodeId(sender.device.mesh_id, pattern.destination->exit_chip.value())
                                       : sender.device;
    for (const auto& cable : inter_domain_->cables()) {
        if (cable.port.node == exit_node && cable.mine.plane == plane) {
            traffic_config.xd_exit = cable.port;
        }
    }
    TT_FATAL(
        traffic_config.xd_exit.has_value(),
        "inter-domain: flow {:#x} from {}: no connected cable on {} with plane {}",
        key,
        sender.device,
        exit_node,
        plane);
}

// A host RDMA flow keeps the receiver side of a device flow and replaces the sender: a stimulus kernel generates the
// payloads on the sender core, and the host has the host_rdma service of the source chip send them.
void TestContext::add_host_rdma_traffic_config(
    const TestTrafficConfig& traffic_config,
    const FabricNodeId& dst_node_id,
    tt::tt_fabric::fabric_tests::TestTrafficReceiverConfig receiver_config) {
    const auto& src_node_id = traffic_config.src_node_id;
    const auto& parameters = traffic_config.parameters;
    const CoreCoord src_logical_core = traffic_config.src_logical_core.value();
    const CoreCoord dst_logical_core = traffic_config.dst_logical_core.value();

    // The host reads the stimulus core's pointers and the receiver's counter directly; exp 14: across domains, only the
    // end in this domain (XdRole).
    const auto role = traffic_config.xd_role;
    TT_FATAL(
        (role == XdRole::In || fixture_->is_local_fabric_node_id(src_node_id)) &&
            (role == XdRole::Out || fixture_->is_local_fabric_node_id(dst_node_id)),
        "A host_rdma flow from {} to {} needs both devices on this host",
        src_node_id,
        dst_node_id);
    TT_FATAL(
        traffic_config.target_address.has_value() && traffic_config.atomic_inc_address.has_value(),
        "A host_rdma flow from {} to {} has no receiver ring or counter allocated",
        src_node_id,
        dst_node_id);

    const auto request_bytes = static_cast<uint32_t>(parameters.payload_size_bytes);
    const auto num_requests = static_cast<uint32_t>(parameters.num_packets);
    TT_FATAL(
        request_bytes > 0 && request_bytes <= receiver_config.payload_buffer_size,
        "A host_rdma request of {} B from {} to {} does not fit the receiver's {} B ring",
        request_bytes,
        src_node_id,
        dst_node_id,
        receiver_config.payload_buffer_size);

    // The service returns no credits to anyone.
    receiver_config.parameters.enable_flow_control = false;
    receiver_config.receiver_credit_info = std::nullopt;

    // The host paces the flow on the receiver's count of checked packets for this config.
    receiver_config.host_rdma = true;
    // exp 09: a scheduled flow's receiver stamps each burst's completion (its counter reaching the burst's target).
    const auto& schedule = traffic_config.rdma_schedule;
    if (schedule.has_value()) {
        // exp 105: every stamp_every-th burst (the per-stamp increment follows from num_packets / laps)
        receiver_config.monitor =
            tt::tt_fabric::fabric_tests::DeliveryMonitor{.laps = schedule->bursts() / schedule->stamp_every};
    }

    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto counter_increment = parameters.atomic_inc_val.value_or(
        tt::tt_fabric::fabric_tests::NocUnicastAtomicIncFields::default_atomic_inc_val);
    auto validated_addr = [&](uint32_t receiver_config_idx) {
        return static_cast<uint32_t>(
            receiver_memory_map_.get_result_buffer_address() +
            (tt::tt_fabric::fabric_tests::PER_CONFIG_RESULT_BASE_WORD_INDEX * sizeof(uint32_t)) +
            (receiver_config_idx * sizeof(tt::tt_fabric::fabric_tests::PerConfigResult)));
    };

    // exp 14: the peer domain's flow into this one: only its receiver is here; the host watches its counter.
    if (role == XdRole::In) {
        const auto& dst_coord = fixture_->get_device_coord(dst_node_id);
        const uint32_t idx = test_devices_.at(dst_coord).add_receiver_traffic_config(dst_logical_core, receiver_config);
        host_rdma_driver_.add_flow(tt::tt_fabric::fabric_tests::HostRdmaFlow{
            .role = XdRole::In,
            .dst_node = dst_node_id,
            .dst_chip = control_plane.get_physical_chip_id_from_fabric_node_id(dst_node_id),
            .receiver_core = fixture_->get_virtual_core_from_logical_core(dst_logical_core),
            .receiver_ring_base = static_cast<uint32_t>(receiver_config.target_address),
            .receiver_ring_bytes = receiver_config.payload_buffer_size,
            .counter_addr = static_cast<uint32_t>(receiver_config.atomic_inc_address.value()),
            .counter_increment = counter_increment,
            .validated_addr = validated_addr(idx),
            .request_bytes = request_bytes,
            .num_requests = num_requests,
            .schedule = schedule,
            .flow_uid = static_cast<uint32_t>(receiver_config.flow_uid)});
        log_info(
            tt::LogTest,
            "inter-domain: incoming flow {} into {} core {}",
            receiver_config.flow_uid,
            dst_node_id,
            dst_logical_core.str());
        return;
    }

    const auto& src_coord = fixture_->get_device_coord(src_node_id);
    uint32_t receiver_config_idx = 0;
    if (role == XdRole::Local) {
        const auto& dst_coord = fixture_->get_device_coord(dst_node_id);
        receiver_config_idx =
            test_devices_.at(dst_coord).add_receiver_traffic_config(dst_logical_core, receiver_config);
    }
    const uint32_t stimulus_flow_idx = test_devices_.at(src_coord).add_stimulus_flow(
        src_logical_core,
        {.num_requests = num_requests,
         .seed = parameters.seed,
         .request_bytes = request_bytes,
         .schedule = schedule,
         .flow_uid = static_cast<uint32_t>(receiver_config.flow_uid)});

    // The stimulus side of the flow is filled in by start_host_traffic_services, once the core has all its flows.
    tt::tt_fabric::fabric_tests::HostRdmaFlow flow{
        .src_chip = control_plane.get_physical_chip_id_from_fabric_node_id(src_node_id),
        .src_coord = src_coord,
        .stimulus_core = fixture_->get_virtual_core_from_logical_core(src_logical_core),
        .dst_node = dst_node_id,
        .receiver_core = fixture_->get_virtual_core_from_logical_core(dst_logical_core),
        .receiver_ring_base = static_cast<uint32_t>(receiver_config.target_address),
        .receiver_ring_bytes = receiver_config.payload_buffer_size,
        .counter_addr = static_cast<uint32_t>(receiver_config.atomic_inc_address.value()),
        .counter_increment = counter_increment,
        .request_bytes = request_bytes,
        .num_requests = num_requests,
        .schedule = schedule,
        .flow_uid = static_cast<uint32_t>(receiver_config.flow_uid)};
    if (role == XdRole::Local) {
        flow.dst_chip = control_plane.get_physical_chip_id_from_fabric_node_id(dst_node_id);
        flow.validated_addr = validated_addr(receiver_config_idx);
    } else {
        // exp 14: into the peer domain, at the receiver it allocated, out by the chosen cable.
        const auto& peer = traffic_config.xd_peer_rx.value();
        flow.role = XdRole::Out;
        flow.exit = traffic_config.xd_exit.value();
        flow.dst_node = peer.node;
        flow.receiver_core = peer.virtual_core;
        flow.receiver_ring_base = peer.target_address;
        flow.receiver_ring_bytes = peer.ring_bytes;
        flow.counter_addr = peer.atomic_inc_address;
        log_info(
            tt::LogTest,
            "inter-domain: outgoing flow {} from {} to peer {} core {} via {} chan {}",
            flow.flow_uid,
            src_node_id,
            peer.node,
            peer.virtual_core.str(),
            flow.exit->node,
            flow.exit->eth_chan);
    }
    pending_host_rdma_flows_.push_back(PendingHostRdmaFlow{
        .flow = flow, .src_logical_core = src_logical_core, .stimulus_flow_idx = stimulus_flow_idx});
}

void TestContext::start_host_traffic_services() {
    for (PendingHostRdmaFlow& pending : pending_host_rdma_flows_) {
        const auto layout = test_devices_.at(pending.flow.src_coord)
                                .get_stimulus_flow_layout(pending.src_logical_core, pending.stimulus_flow_idx);
        pending.flow.stimulus_ring_base = layout.ring_base;
        pending.flow.stimulus_ring_bytes = layout.ring_bytes;
        pending.flow.wrptr_addr = layout.wrptr_addr;
        pending.flow.rdptr_addr = layout.rdptr_addr;
        // Matches the receiver kernel compile_programs has just built.
        pending.flow.receiver_checks = !skip_packet_validation_;
        if (pending.flow.schedule.has_value()) {
            // exp 09: the beacon is the paced stream sender with the lowest core on the source chip, if any (exp 103:
            // unless the schedule turns it off; the poster then keeps its own clock).
            std::optional<CoreCoord> beacon;
            for (const auto& [core, sender] : test_devices_.at(pending.flow.src_coord).get_senders()) {
                if (pending.flow.schedule->beacon && sender.stream_.has_value() && sender.stream_->lap_period > 0 &&
                    (!beacon.has_value() || core < beacon.value())) {
                    beacon = core;
                }
            }
            if (beacon.has_value()) {
                const uint32_t beacon_period =
                    test_devices_.at(pending.flow.src_coord).get_senders().at(beacon.value()).stream_->lap_period;
                TT_FATAL(
                    beacon_period == pending.flow.schedule->lap_period,
                    "host_rdma flow {}: schedule lap_period {} differs from its beacon sender's {} (the poster's lap "
                    "grid and phase offsets assume the model's period)",
                    pending.flow.flow_uid,
                    pending.flow.schedule->lap_period,
                    beacon_period);
                log_info(
                    tt::LogTest,
                    "host_rdma flow {}: follows the lap beacon of stream sender {} on its source chip (period {} "
                    "cycles, "
                    "{} phases)",
                    pending.flow.flow_uid,
                    beacon.value().str(),
                    beacon_period,
                    pending.flow.schedule->phases);
                pending.flow.beacon_core = fixture_->get_virtual_core_from_logical_core(beacon.value());
                pending.flow.beacon_addr = sender_memory_map_.get_result_buffer_address() +
                                           (tt::tt_fabric::fabric_tests::LAP_HIST_BASE_WORD_INDEX * sizeof(uint32_t));
            }
            pending.flow.poster_args_addr = sender_memory_map_.get_local_args_address();
        }
        host_rdma_driver_.add_flow(pending.flow);
    }
    pending_host_rdma_flows_.clear();
    host_rdma_driver_.start_services(fixture_->get_mesh_device());
}
