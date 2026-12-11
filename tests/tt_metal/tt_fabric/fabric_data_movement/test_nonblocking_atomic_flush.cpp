// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_vc2_connection.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

using tt::tt_metal::CoreCoord;

constexpr uint32_t kPageBytes = 4096;
constexpr uint32_t kPagesPerRound = 4;
constexpr uint32_t kOrderingRounds = 128;
constexpr uint32_t kNumDramContenders = 8;

// L1 scratch layout on worker cores (well above firmware base, fits comfortably in Blackhole 1.5 MiB L1).
constexpr uint32_t kL1SyncAddr = 256 * 1024;
constexpr uint32_t kL1SemAddr = 260 * 1024;
constexpr uint32_t kL1ResultAddr = 264 * 1024;
constexpr uint32_t kL1BufAddr = 320 * 1024;

// Non-overlapping DRAM regions on bank 0: test payload at +0 MiB, contender scratch at +8 MiB.
constexpr uint32_t kDramContenderOffset = 8 * 1024 * 1024;

class NonBlockingAtomicFlushFixture : public BaseFabricFixture {
protected:
    static inline bool prev_vc2_ = false;

    static void SetUpTestSuite() {
        auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
        prev_vc2_ = rtoptions.get_enable_fabric_vc2();
        rtoptions.set_enable_fabric_vc2(true);
        DoSetUpTestSuite(tt_fabric::FabricConfig::FABRIC_2D);
    }

    static void TearDownTestSuite() {
        DoTearDownTestSuite();
        tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_vc2(prev_vc2_);
    }

    void SetUp() override {
        BaseFabricFixture::SetUp();
        if (arch_ != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "Non-blocking per-TRID flushed atomics are Blackhole-only";
        }
    }

    struct NeighborPair {
        std::shared_ptr<tt::tt_metal::distributed::MeshDevice> src_dev;
        std::shared_ptr<tt::tt_metal::distributed::MeshDevice> dst_dev;
        FabricNodeId src_node{MeshId{0}, 0};
        FabricNodeId dst_node{MeshId{0}, 0};
        uint32_t link_idx = 0;
    };

    NeighborPair find_neighbor_pair() {
        const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
        for (const auto& src : get_devices()) {
            const ChipId src_id = src->get_device_ids()[0];
            const auto src_node = control_plane.get_fabric_node_id_from_physical_chip_id(src_id);
            const auto neighbors = control_plane.get_intra_chip_neighbors(src_node, RoutingDirection::E);
            if (neighbors.empty()) {
                continue;
            }
            const FabricNodeId dst_node(src_node.mesh_id, neighbors[0]);
            const ChipId dst_id = control_plane.get_physical_chip_id_from_fabric_node_id(dst_node);
            const auto links = get_forwarding_link_indices(*src, src_node, dst_node);
            if (!links.empty()) {
                return NeighborPair{src, get_device(dst_id), src_node, dst_node, links[0]};
            }
        }
        TT_THROW("No East neighbor pair with active fabric link found");
    }

    static CoreCoord dram_bank0_noc0(const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev) {
        const CoreCoord logical = dev->logical_core_from_dram_channel(0);
        return dev->virtual_core_from_logical_core(logical, CoreType::DRAM);
    }

    static uint32_t dram_base_addr(const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev) {
        return static_cast<uint32_t>(dev->allocator()->get_base_allocator_addr(tt_metal::HalMemType::DRAM));
    }

    static void zero_l1(
        const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
        CoreCoord core,
        uint32_t addr,
        uint32_t words) {
        std::vector<uint32_t> zeros(words, 0);
        tt_metal::slow_dispatch::WriteToL1(*dev, core, addr, zeros, CoreType::WORKER);
    }

    uint32_t run_cross_core_dram_ordering(bool use_flush, bool use_fused) {
        const auto pair = find_neighbor_pair();
        const CoreCoord sender_core{0, 0};
        const CoreCoord receiver_core{0, 0};
        const CoreCoord receiver_noc = pair.dst_dev->worker_core_from_logical_core(receiver_core);
        const CoreCoord dram_noc = dram_bank0_noc0(pair.dst_dev);
        const uint32_t dram_base = dram_base_addr(pair.dst_dev);

        // Zero 2 MiB DRAM region (128 rounds * 4 pages * 4 KiB) so stale reads observe 0.
        const uint32_t total_dram_bytes = kOrderingRounds * kPagesPerRound * kPageBytes;
        std::vector<uint32_t> dram_zeros(total_dram_bytes / sizeof(uint32_t), 0);
        tt_metal::slow_dispatch::WriteToDRAMChannel(*pair.dst_dev, 0, dram_base, dram_zeros);

        zero_l1(pair.dst_dev, receiver_core, kL1SemAddr, 16);
        zero_l1(pair.dst_dev, receiver_core, kL1ResultAddr, 16);
        std::vector<CoreCoord> contender_cores;
        for (uint32_t c = 0; c < kNumDramContenders; ++c) {
            const CoreCoord cc{1 + (c % 4), c / 4};
            contender_cores.push_back(cc);
            zero_l1(pair.dst_dev, cc, kL1SemAddr, 16);
        }
        tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(pair.dst_dev->get_device_ids()[0]);

        // Receiver + DRAM contender program on dst chip.
        auto rx_prog = tt_metal::CreateProgram(*pair.dst_dev);
        auto rx_kernel = tt_metal::CreateKernel(
            rx_prog,
            "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_nonblocking_flush_receiver.cpp",
            {receiver_core},
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt_metal::NOC::RISCV_0_default,
                .compile_args = {0u /* ROLE=verifier */}});

        std::vector<uint32_t> rx_args = {
            dram_noc.x,
            dram_noc.y,
            dram_base,
            kL1BufAddr,
            kPageBytes,
            kPagesPerRound,
            kOrderingRounds,
            kL1SemAddr,
            kL1ResultAddr,
            kNumDramContenders};
        for (const auto& cc : contender_cores) {
            const CoreCoord cn = pair.dst_dev->worker_core_from_logical_core(cc);
            rx_args.push_back(cn.x);
            rx_args.push_back(cn.y);
        }
        tt_metal::SetRuntimeArgs(rx_prog, rx_kernel, receiver_core, rx_args);

        for (uint32_t c = 0; c < kNumDramContenders; ++c) {
            auto cont_kernel = tt_metal::CreateKernel(
                rx_prog,
                "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_nonblocking_flush_receiver.cpp",
                {contender_cores[c]},
                tt_metal::DataMovementConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                    .compile_args = {1u /* ROLE=contender */}});
            std::vector<uint32_t> cont_args = {
                dram_noc.x,
                dram_noc.y,
                dram_base + kDramContenderOffset + c * 32 * kPageBytes,
                kL1BufAddr,
                kPageBytes,
                1u,
                0u,
                kL1SemAddr,
                kL1ResultAddr};
            tt_metal::SetRuntimeArgs(rx_prog, cont_kernel, contender_cores[c], cont_args);
        }

        // Sender program on src chip (VC0).
        auto tx_prog = tt_metal::CreateProgram(*pair.src_dev);
        auto tx_kernel = tt_metal::CreateKernel(
            tx_prog,
            "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_nonblocking_flush_sender.cpp",
            {sender_core},
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt_metal::NOC::RISCV_0_default,
                .compile_args = {0u /* VC_ID=0 */, 0u /* MODE_ORDERING_STRESS */}});
        std::vector<uint32_t> tx_args = {
            pair.dst_node.chip_id,
            *pair.dst_node.mesh_id,
            kL1BufAddr,
            kPageBytes,
            kPagesPerRound,
            kOrderingRounds,
            use_flush ? 1u : 0u,
            use_fused ? 1u : 0u,
            dram_noc.x,
            dram_noc.y,
            dram_base,
            receiver_noc.x,
            receiver_noc.y,
            kL1SemAddr,
            kL1SyncAddr};
        append_fabric_connection_rt_args(
            *pair.src_dev, pair.src_node, pair.dst_node, pair.link_idx, tx_prog, {sender_core}, tx_args);
        tt_metal::SetRuntimeArgs(tx_prog, tx_kernel, sender_core, tx_args);

        RunProgramNonblocking(pair.dst_dev, std::move(rx_prog));
        tt_metal::LaunchProgram(*pair.src_dev, std::move(tx_prog));
        WaitForSingleProgramDone(pair.dst_dev);

        std::vector<uint32_t> results;
        tt_metal::slow_dispatch::ReadFromL1(*pair.dst_dev, receiver_core, kL1ResultAddr, 5 * sizeof(uint32_t), results);
        EXPECT_EQ(results[0], kOrderingRounds);
        log_info(
            tt::LogTest,
            "CrossCoreDramToTensixOrdering(flush={}, fused={}): rounds={}, mismatches={}, first_bad=(r={}, got=0x{:x}, exp=0x{:x})",
            use_flush,
            use_fused,
            results[0],
            results[1],
            results[2],
            results[3],
            results[4]);
        return results[1];
    }

    struct IsolationResult {
        uint64_t vc0_cycles = 0;
        uint32_t vc2_packets = 0;
    };

    IsolationResult run_vc0_with_optional_vc2_dram_hog(bool enable_vc2_hog, uint32_t vc0_flush_every, uint32_t vc0_pkts) {
        const auto pair = find_neighbor_pair();
        const CoreCoord vc0_core{0, 0};
        const CoreCoord vc2_core{1, 0};
        const CoreCoord vc0_noc = pair.src_dev->worker_core_from_logical_core(vc0_core);
        const CoreCoord vc2_noc = pair.src_dev->worker_core_from_logical_core(vc2_core);
        const CoreCoord dst_l1_core{0, 0};
        const CoreCoord dst_l1_noc = pair.dst_dev->worker_core_from_logical_core(dst_l1_core);
        const CoreCoord dram_noc = dram_bank0_noc0(pair.dst_dev);
        const uint32_t dram_base = dram_base_addr(pair.dst_dev);

        zero_l1(pair.src_dev, vc0_core, kL1SyncAddr, 16);
        zero_l1(pair.src_dev, vc2_core, kL1SyncAddr, 16);
        zero_l1(pair.dst_dev, dst_l1_core, kL1SemAddr, 16);
        zero_l1(pair.dst_dev, dst_l1_core, kL1SemAddr + 64, 16);
        tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(pair.src_dev->get_device_ids()[0]);
        tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(pair.dst_dev->get_device_ids()[0]);

        auto tx_prog = tt_metal::CreateProgram(*pair.src_dev);

        // VC0 measurer kernel on vc0_core.
        auto vc0_kernel = tt_metal::CreateKernel(
            tx_prog,
            "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_nonblocking_flush_sender.cpp",
            {vc0_core},
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt_metal::NOC::RISCV_0_default,
                .compile_args = {0u /* VC_ID=0 */, 2u /* MODE_VC0_MEASURE */}});
        std::vector<uint32_t> vc0_args = {
            pair.dst_node.chip_id,
            *pair.dst_node.mesh_id,
            kL1BufAddr,
            512u,
            enable_vc2_hog ? 1u : 0u,  // wait for VC2 hog ready
            vc0_pkts,
            vc0_flush_every != 0 ? 1u : 0u,  // use_flush
            vc0_flush_every,                 // flush_every (0 = plain writes + 1 final flush)
            dst_l1_noc.x,
            dst_l1_noc.y,
            kL1BufAddr,
            dst_l1_noc.x,
            dst_l1_noc.y,
            kL1SemAddr,
            kL1SyncAddr};
        append_fabric_connection_rt_args(
            *pair.src_dev, pair.src_node, pair.dst_node, pair.link_idx, tx_prog, {vc0_core}, vc0_args);
        if (enable_vc2_hog) {
            vc0_args.push_back(vc2_noc.x);
            vc0_args.push_back(vc2_noc.y);
        }
        tt_metal::SetRuntimeArgs(tx_prog, vc0_kernel, vc0_core, vc0_args);

        // Optional VC2 DRAM flush hog on vc2_core (same link!).
        if (enable_vc2_hog) {
            const auto& fabric_context =
                tt::tt_metal::MetalContext::instance().get_control_plane().get_fabric_context();
            auto vc2_kernel = tt_metal::CreateKernel(
                tx_prog,
                "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_nonblocking_flush_sender.cpp",
                {vc2_core},
                tt_metal::DataMovementConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                    .compile_args = {2u /* VC_ID=2 */, 1u /* MODE_VC2_DRAM_HOG */}});
            std::vector<uint32_t> vc2_args = {
                pair.dst_node.chip_id,
                *pair.dst_node.mesh_id,
                kL1BufAddr,
                kPageBytes,
                1u,
                0u,
                1u /* use_flush=true */,
                1u /* use_fused=true */,
                dram_noc.x,
                dram_noc.y,
                dram_base,
                vc0_noc.x,  // sync_ready target on src chip (used once at start), while sem goes to dst_l1_noc
                vc0_noc.y,
                kL1SemAddr + 64u,
                kL1SyncAddr};
            // Note: in MODE_VC2_DRAM_HOG, sem_noc_addr uses dst_sem_noc_x/y; use dst_l1_noc for sem, and pass vc0_noc via sync!
            // Actually reuse dst_l1_noc for sem_noc_addr and fix sync_ready to write local vc0_core!
            vc2_args[11] = dst_l1_noc.x;
            vc2_args[12] = dst_l1_noc.y;
            append_fabric_vc2_connection_rt_args(
                fabric_context, pair.src_node, pair.dst_node, pair.link_idx, tx_prog, vc2_core, vc2_args);
            vc2_args.push_back(vc0_noc.x);
            vc2_args.push_back(vc0_noc.y);
            tt_metal::SetRuntimeArgs(tx_prog, vc2_kernel, vc2_core, vc2_args);
        }

        // Launch DRAM contenders on dst chip when VC2 hog is active so DRAM bank ACKs have realistic contention.
        if (enable_vc2_hog) {
            std::vector<CoreCoord> contender_cores;
            auto rx_prog = tt_metal::CreateProgram(*pair.dst_dev);
            for (uint32_t c = 0; c < kNumDramContenders; ++c) {
                const CoreCoord cc{1 + (c % 4), c / 4};
                contender_cores.push_back(cc);
                zero_l1(pair.dst_dev, cc, kL1SemAddr, 16);
                auto cont_kernel = tt_metal::CreateKernel(
                    rx_prog,
                    "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_nonblocking_flush_receiver.cpp",
                    {cc},
                    tt_metal::DataMovementConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_0,
                        .noc = tt_metal::NOC::RISCV_0_default,
                        .compile_args = {1u /* ROLE=contender */}});
                std::vector<uint32_t> cont_args = {
                    dram_noc.x,
                    dram_noc.y,
                    dram_base + kDramContenderOffset + c * 32 * kPageBytes,
                    kL1BufAddr,
                    kPageBytes,
                    1u,
                    0u,
                    kL1SemAddr,
                    kL1ResultAddr};
                tt_metal::SetRuntimeArgs(rx_prog, cont_kernel, cc, cont_args);
            }
            tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(pair.dst_dev->get_device_ids()[0]);
            RunProgramNonblocking(pair.dst_dev, std::move(rx_prog));
            struct ContenderStopper {
                const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev;
                const std::vector<CoreCoord>& cores;
                NonBlockingAtomicFlushFixture* self;
                ~ContenderStopper() {
                    std::vector<uint32_t> one(1, 1u);
                    for (const auto& cc : cores) {
                        tt_metal::slow_dispatch::WriteToL1(*dev, cc, kL1SemAddr, one, CoreType::WORKER);
                    }
                    self->WaitForSingleProgramDone(dev);
                }
            } stopper{pair.dst_dev, contender_cores, this};
            tt_metal::LaunchProgram(*pair.src_dev, std::move(tx_prog));
        } else {
            tt_metal::LaunchProgram(*pair.src_dev, std::move(tx_prog));
        }

        std::vector<uint32_t> vc0_sync;
        tt_metal::slow_dispatch::ReadFromL1(*pair.src_dev, vc0_core, kL1SyncAddr, 5 * sizeof(uint32_t), vc0_sync);
        const uint64_t cycles = static_cast<uint64_t>(vc0_sync[2]) | (static_cast<uint64_t>(vc0_sync[3]) << 32);
        uint32_t vc2_pkts = 0;
        if (enable_vc2_hog) {
            std::vector<uint32_t> vc2_sync;
            tt_metal::slow_dispatch::ReadFromL1(*pair.src_dev, vc2_core, kL1SyncAddr, 5 * sizeof(uint32_t), vc2_sync);
            vc2_pkts = vc2_sync[4];
        }
        return IsolationResult{cycles, vc2_pkts};
    }
};

TEST_F(NonBlockingAtomicFlushFixture, CrossCoreDramToTensixOrderingFlushTrue) {
    // Both standalone flushed atomic and fused flushed atomic must observe 0 stale DRAM reads.
    EXPECT_EQ(run_cross_core_dram_ordering(/*use_flush=*/true, /*use_fused=*/false), 0u);
    EXPECT_EQ(run_cross_core_dram_ordering(/*use_flush=*/true, /*use_fused=*/true), 0u);
}

TEST_F(NonBlockingAtomicFlushFixture, CrossCoreDramToTensixOrderingFlushFalseControl) {
    // Control: with fused=true and flush=false, the near-Tensix L1 atomic is issued immediately after the 4 KiB DRAM
    // write in the same packet and can overtake it under DRAM bank contention.
    const uint32_t mismatches = run_cross_core_dram_ordering(/*use_flush=*/false, /*use_fused=*/true);
    log_info(tt::LogTest, "CrossCoreDramToTensixOrderingFlushFalseControl observed {} mismatches", mismatches);
    EXPECT_GT(mismatches, 0u) << "Control test with flush=false did not expose DRAM/Tensix reordering";
}

TEST_F(NonBlockingAtomicFlushFixture, CrossVcDramFlushIsolation) {
    constexpr uint32_t kPkts = 2048;
    constexpr uint32_t kFlushCadences[] = {0u, 32u, 16u, 8u, 4u, 2u, 1u};
    const uint32_t mode =
        tt::tt_metal::MetalContext::instance().rtoptions().get_fabric_nonblocking_atomic_flush_mode();

    for (uint32_t flush_every : kFlushCadences) {
        const auto iso = run_vc0_with_optional_vc2_dram_hog(/*enable_vc2_hog=*/false, flush_every, kPkts);
        const auto hog = run_vc0_with_optional_vc2_dram_hog(/*enable_vc2_hog=*/true, flush_every, kPkts);

        const double iso_cyc = static_cast<double>(iso.vc0_cycles) / kPkts;
        const double hog_cyc = static_cast<double>(hog.vc0_cycles) / kPkts;
        const double vc2_cyc =
            hog.vc2_packets > 0 ? static_cast<double>(hog.vc0_cycles) / hog.vc2_packets : 0.0;
        log_info(
            tt::LogTest,
            "CrossVcDramFlushIsolation (mode={}, flush_every={}): VC0 iso={:.1f} cyc/pkt, with VC2={:.1f} cyc/pkt ({:.2f}x), "
            "VC2 pkts={} ({:.1f} cyc/pkt)",
            mode,
            flush_every,
            iso_cyc,
            hog_cyc,
            hog_cyc / iso_cyc,
            hog.vc2_packets,
            vc2_cyc);
        EXPECT_GT(hog.vc2_packets, 0u);
    }
}

}  // namespace
}  // namespace tt::tt_fabric::fabric_router_tests
