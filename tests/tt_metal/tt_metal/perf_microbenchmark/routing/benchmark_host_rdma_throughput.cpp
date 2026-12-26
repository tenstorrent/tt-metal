// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// How fast the host_rdma service, on a DRAM core, injects whole writes into one to three fabric channels. Each channel
// ends on a local Tensix sink that returns credits (fabric_ubench_drainer), so this times injection only; the fabric
// unit tests cover real delivery and completion order. Run it through
// tests/tt_metal/microbenchmarks/ethernet/test_host_rdma_throughput.py, which runs both packet sizes and checks the
// system's golden.
//
// Timing: each sink timestamps its first measured packet and its last, after returning the last credit, or when the
// last packet arrives if it holds credits. A case spans the earliest start to the latest end, without the first
// packet per sink, which has already arrived when timing starts. Bytes/cycle counts payload only.
//
// Every case also checks that the service retired every request, the sinks' counts, cursors and teardown, and the
// route, command, completion and payload of every packet left in each sink.
//
// A closed loop between poster, service and sinks settles into one alignment, where a few cycles' change anywhere can
// move a latency-bound case by a NoC read round trip. Two pseudo-random waits with a fixed seed spread each case over
// many alignments: a device poster that finds its queue full waits 0-255 cycles before polling again, and a held
// credit varies by up to 128 cycles either way. HOST_RDMA_DITHER_SEED changes the draws; a case that moves by more
// than about 1% with it depends on alignment. The host thread is pinned to the chip's NUMA node: on a two-socket host
// the far socket was 24-31% slower on small host-posted requests.

#include "host_rdma_benchmark_program.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"

#include <benchmark/benchmark.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/reflection.hpp>
#include <utility>
#include <vector>

#include "context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_fabric::bench {
namespace {

// Compare the same total work and a fixed source bank across connection counts.
constexpr uint32_t kWrites = 6144;
constexpr uint32_t kWarmup = 384;
constexpr uint32_t kMiB = 1u << 20;
// RTT cases hold each credit for a pseudo-random time within +/- half this range of the requested delay.
constexpr uint32_t kCreditDitherCycles = 256;

void measure(benchmark::State& state, HostRdmaBenchmark& program, const InjectionCase& test) {
    const auto channels = test.writes_per_sink.size();
    const uint64_t writes = std::accumulate(test.writes_per_sink.begin(), test.writes_per_sink.end(), uint64_t{0});
    const auto payload = program.packet_payload();
    const auto parts = tt::div_up(test.request_bytes, payload);
    // A sink starts its timer on the first notification. Its first packet has
    // already arrived. Exclude exactly that packet from both rate numerators.
    const auto packets = writes * parts - channels;
    const auto first_bytes = std::min(test.request_bytes, payload);
    const auto bytes = writes * test.request_bytes - channels * first_bytes;
    for ([[maybe_unused]] auto _ : state) {
        const auto result = program.run(test);
        const double hz = result.clock_mhz * 1e6;
        const double seconds = result.elapsed_cycles / hz;
        state.SetIterationTime(seconds);
        auto& out = state.counters;
        out["service_x"] = result.service_core.x;
        out["service_y"] = result.service_core.y;
        out["noc"] = result.noc;
        out["slot_bytes"] = result.slot_bytes;
        out["clock_mhz"] = result.clock_mhz;
        out["elapsed_cycles"] = result.elapsed_cycles;
        out["bytes_per_cycle"] = static_cast<double>(bytes) / result.elapsed_cycles;
        out["payload_GB_s"] = bytes / seconds / 1e9;
        out["packets_s"] = packets / seconds;
        out["cycles_per_packet"] = static_cast<double>(result.elapsed_cycles) / packets;
        out["writes_s"] = bytes / static_cast<double>(test.request_bytes) / seconds;
        out["staging_slots"] = result.staging_slots;
        out["staging_stride"] = result.staging_stride;
        out["host_numa_node"] = result.host_numa_node;
        for (size_t i = 0; i < channels; ++i) {
            const auto sink_bytes = uint64_t{test.writes_per_sink[i]} * test.request_bytes - first_bytes;
            const auto prefix = "sink" + std::to_string(i);
            const auto interval = result.sinks[i];
            const auto cycles = interval.end - interval.start;
            out[prefix + "_start"] = interval.start;
            out[prefix + "_end"] = interval.end;
            out[prefix + "_cycles"] = cycles;
            out[prefix + "_GB_s"] = sink_bytes * hz / cycles / 1e9;
            out[prefix + "_credit_hold"] = i < test.credit_rtt_per_sink.size() ? test.credit_rtt_per_sink[i] : 0;
        }
        if (test.poster == Poster::Host) {
            out["host_issue_us"] = result.host_issue_us;
            out["host_retire_us"] = result.host_retire_us;
            out["host_GB_s"] = writes * test.request_bytes / result.host_retire_us / 1e3;
        }
    }
    state.counters["host_posted"] = test.poster == Poster::Host;
    state.counters["l1_source"] = test.source == Source::L1;
    state.counters["window"] = host_rdma::service_abi::WINDOW;
    state.counters["queue_depth"] = host_rdma::service_abi::QUEUE_DEPTH;
    state.counters["sinks"] = channels;
    state.counters["idle_channels"] = test.idle_channels;
    state.counters["slot_depth"] = test.depth;
    state.counters["batch"] = test.batch_size;
    state.counters["outstanding"] = test.outstanding;
    state.counters["max_payload"] = payload;
    state.counters["packets_per_write"] = parts;
    state.counters["request_bytes"] = test.request_bytes;
    state.counters["writes"] = writes;
    state.counters["warmup_writes"] = test.warmup_per_sink * channels;
    state.counters["delay_cycles"] = test.calibration_delay;
    state.counters["poster_dither_cycles"] = test.poster == Poster::Tensix ? test.poster_dither_cycles : 0;
    state.counters["credit_dither_cycles"] = test.credit_dither_cycles;
    state.counters["dither_seed"] = test.dither_seed;
    // 0 none, 1 per batch, 2 per write; host posting always counts per batch.
    state.counters["completion"] = static_cast<int>(test.poster == Poster::Host ? Completion::Batch : test.completion);
}

void register_cases(HostRdmaBenchmark& program) {
    // A different seed checks that a dithered result does not depend on one particular draw.
    const char* seed = std::getenv("HOST_RDMA_DITHER_SEED");
    const uint32_t dither_seed = seed ? static_cast<uint32_t>(std::stoul(seed)) : 1;
    const auto add = [&](const std::string& name, InjectionCase test, uint32_t channels = 1) {
        test.dither_seed = dither_seed;
        // Match the 64 KiB and 1 MiB cases at 384 MiB of measured data and 24 MiB of warmup.
        const uint32_t scale = test.request_bytes == kMiB ? 16 : 1;
        // Whole descriptor rings of warmup per channel, at least one.
        test.warmup_per_sink = std::max<uint32_t>(8u, (kWarmup / scale / channels) / 8u * 8u);
        test.writes_per_sink.assign(channels, kWrites / scale / channels);
        benchmark::RegisterBenchmark(
            ("host_rdma/" + name).c_str(), [&program, test](benchmark::State& state) { measure(state, program, test); })
            ->UseManualTime()
            ->Iterations(1);
    };
    // Device-posted from DRAM, one channel, batches of 8, 64 requests in flight and 16 credits, so the service sets
    // the pace. Channel c reads from DRAM bank c.
    const InjectionCase base{.source = Source::Dram, .request_bytes = 4096};
    const auto with = [&](auto&& change) {
        InjectionCase test = base;
        change(test);
        return test;
    };
    const auto bytes = [](uint32_t b) { return std::to_string(b) + "B"; };

    // Per-request and per-packet cost: single-packet requests, a 256 B tail, multi-packet and large requests.
    for (uint32_t size : {4096u, 4352u, 8192u, 36864u, 65536u, kMiB}) {
        add("size/" + bytes(size), with([&](auto& t) { t.request_bytes = size; }));
    }
    // Scheduling across channels and their shared staging buffer.
    for (uint32_t size : {36864u, kMiB}) {
        for (uint32_t channels : {2u, 3u}) {
            add("channels/" + std::to_string(channels) + "ch/" + bytes(size),
                with([&](auto& t) { t.request_bytes = size; }),
                channels);
        }
    }
    // Channels open but without requests, as most of a service's are: they must not slow the busy one. Compare with
    // size/36864B, and with the credit case of the same hold.
    for (uint32_t idle : {1u, 5u}) {
        add("idle_channels/" + std::to_string(idle) + "/" + bytes(36864), with([&](auto& t) {
                t.request_bytes = 36864;
                t.idle_channels = idle;
            }));
    }
    // Closed loop: the poster waits for the service to consume one request before posting the next.
    for (uint32_t limit : {1u, 2u, 4u}) {
        add("in_flight/" + std::to_string(limit), with([&](auto& t) {
                t.batch_size = 1;
                t.outstanding = limit;
            }));
    }
    // Credits held for a while, as a router's are: at the real router's depth and at two slots, on one and two
    // channels, plus a slow channel beside a fast one. Each hold varies by up to 128 cycles either way.
    const auto credit = [&](uint8_t depth, std::vector<uint32_t> holds) {
        std::string name = "credit/d" + std::to_string(depth) + "/hold";
        for (size_t i = 0; i < holds.size(); ++i) {
            name += (i ? "_" : "") + std::to_string(holds[i]);
        }
        const auto channels = static_cast<uint32_t>(holds.size());
        add(name + "/" + std::to_string(channels) + "ch",
            with([&](auto& t) {
                t.request_bytes = 36864;
                t.depth = depth;
                t.credit_rtt_per_sink = holds;
                t.credit_dither_cycles = kCreditDitherCycles;
            }),
            channels);
    };
    const auto router_depth = static_cast<uint8_t>(program.router_slots());
    for (uint8_t depth : {router_depth, uint8_t{2}}) {
        for (uint32_t hold : {400u, 2000u}) {
            credit(depth, {hold});
            credit(depth, {hold, hold});
        }
    }
    credit(router_depth, {400, 2000});
    // Reads that run ahead of late credits must not be held back by idle channels.
    add("idle_channels/5/hold2000", with([&](auto& t) {
            t.request_bytes = 36864;
            t.idle_channels = 5;
            t.depth = router_depth;
            t.credit_rtt_per_sink = {2000};
            t.credit_dither_cycles = kCreditDitherCycles;
        }));
    // Report only: with one credit the service waits for every return, and its result switches between two regimes.
    credit(1, {400});
    // Route copies: the destination alternates so that a reused staging slot needs another route. Same requests as
    // the size cases otherwise, which are the fixed-route baseline.
    if (program.has_two_neighbors()) {
        for (uint32_t size : {4096u, 36864u}) {
            add("route_change/" + bytes(size), with([&](auto& t) {
                    t.request_bytes = size;
                    t.change_routes = true;
                }));
        }
    }
    // What a write's completion costs: none, or one per batch, where the batch's writes to one counter add their count
    // with the last of them, as the host client does. Every other device-posted case counts each write.
    add("completion/none/" + bytes(4096), with([](auto& t) { t.completion = Completion::None; }));
    add("completion/batch/" + bytes(4096), with([](auto& t) { t.completion = Completion::Batch; }));
    // The service's ceiling without a DRAM bank behind it.
    add("l1_source/" + bytes(kMiB), with([&](auto& t) {
            t.source = Source::L1;
            t.request_bytes = kMiB;
        }));
    // Report only: host posting depends on the host. One request per batch shows the client's own cost.
    for (auto [batch, size] : {std::pair{1u, 4096u}, std::pair{8u, 4096u}, std::pair{8u, kMiB}}) {
        add("host/batch" + std::to_string(batch) + "/" + bytes(size), with([&](auto& t) {
                t.poster = Poster::Host;
                t.batch_size = batch;
                t.request_bytes = size;
            }));
    }
    // Report only: the poster drains to the midpoint and pauses, so only the pause changes the elapsed time.
    for (uint32_t delay : {1u, 320001u, 2000001u}) {
        add("calibration/pause" + std::to_string(delay), with([&](auto& t) { t.calibration_delay = delay; }));
    }
}
}  // namespace
}  // namespace tt::tt_fabric::bench

int main(int argc, char** argv) {
    // Where a skipped run still writes its JSON, so the checker can tell a skip from a missing run.
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg.starts_with("--benchmark_out=")) {
            out_path = arg.substr(std::string_view("--benchmark_out=").size());
        }
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    // One binary measures either fabric packet size: HOST_RDMA_PACKET_PAYLOAD=8192 opens the fabric with 8 KiB packets.
    const char* payload = std::getenv("HOST_RDMA_PACKET_PAYLOAD");
    const uint32_t packet_payload =
        payload ? static_cast<uint32_t>(std::stoul(payload)) : tt::tt_fabric::bench::kDefaultPacketPayload;
    if (const auto reason = tt::tt_fabric::bench::unsupported_reason()) {
        std::cout << "SKIPPED: " << *reason << std::endl;
        if (!out_path.empty()) {
            std::ofstream(out_path) << R"({"context": {"host_rdma_skipped": ")" << *reason
                                    << R"(", "packet_payload": ")" << packet_payload << R"("}, "benchmarks": []})"
                                    << std::endl;
        }
        return 0;
    }
    tt::tt_fabric::bench::HostRdmaBenchmark program(packet_payload);
    // The checker picks the golden by arch and cluster type, as test_tt_fabric does.
    std::string cluster(enchantum::to_string(tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type()));
    std::transform(cluster.begin(), cluster.end(), cluster.begin(), ::tolower);
    benchmark::AddCustomContext("arch", "blackhole");
    benchmark::AddCustomContext("cluster", cluster);
    benchmark::AddCustomContext("packet_payload", std::to_string(packet_payload));
    benchmark::AddCustomContext("router_slots", std::to_string(program.router_slots()));
    tt::tt_fabric::bench::register_cases(program);
    const auto count = benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return count == 0 ? 1 : 0;
}
