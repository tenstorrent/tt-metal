// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The header-less a2a fabric API (tt_metal/fabric/hw/inc/a2a/api.h) on Saturn, over the Saturn router on the Quasar
// TT-sim: mocked modules (one per tensix column or row), each with a pretend DE running the router and the mock DMA
// engine (saturn_router_builder.hpp). Requires TT_METAL_SIMULATOR; skipped otherwise.
//
// TT-sim v1.17.1's SoC descriptor reports the GRENDEL IP variant, but the Saturn fabric API is selected by
// IP_VARIANT_SATURN. Until TT-sim ships a Saturn descriptor these tests need the temporary override
// TT_METAL_QUASAR_IP_VARIANT=saturn (see rtoptions.cpp); they fail fast without it. Run serially:
//
//   TT_METAL_SIMULATOR=<ttsim>/quasar-v1.17.1/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
//   TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_IP_VARIANT=saturn TT_METAL_HOME=$PWD \
//   ./build_Release/test/tt_metal/tt_fabric/test_saturn_a2a_sim

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>

#include "tt_metal/tt_metal/common/device_fixture.hpp"
#include "tt_metal/fabric/saturn/saturn_router_builder.hpp"

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::saturn;

constexpr const char* kSenderKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_a2a_test_sender.cpp";

// Sender modes and layout; must match kernels/saturn_a2a_test_sender.cpp.
constexpr uint32_t kModeWrite = 0;
constexpr uint32_t kModeWriteAtomic = 1;
constexpr uint32_t kModeMixed = 2;
constexpr uint32_t kModeMulticast = 3;
constexpr uint32_t kBytes = 4096;
constexpr uint32_t kPitch = 2048;
constexpr uint32_t kScatterBase = 3 * 4096;
constexpr uint32_t kFusedScatterBase = kScatterBase + 4 * kPitch;
constexpr uint32_t kScatterSizes[4] = {1024, 512, 1536, kBytes - 3072};
constexpr uint32_t kFusedScatterSizes[2] = {2048, kBytes - 2048};
constexpr uint32_t kFusedInc = 5;
constexpr uint32_t kInlineValue = 0xC0FFEE01u;

class SaturnA2aSim : public QuasarMeshDeviceSingleCardFixture, public ::testing::WithParamInterface<MockModuleAxis> {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_SIMULATOR") == nullptr) {
            GTEST_SKIP() << "Saturn a2a sim tests run only on TT-sim (set TT_METAL_SIMULATOR)";
        }
        // TODO: drop with the TT_METAL_QUASAR_IP_VARIANT sim hack once TT-sim ships a Saturn SoC descriptor.
        const char* variant = std::getenv("TT_METAL_QUASAR_IP_VARIANT");
        if (variant == nullptr || std::string(variant) != "saturn") {
            GTEST_FAIL() << "Saturn a2a sim tests need TT_METAL_QUASAR_IP_VARIANT=saturn (TT-sim reports GRENDEL)";
        }
        QuasarMeshDeviceSingleCardFixture::SetUp();
    }
};

std::vector<uint32_t> read_words(IDevice* dev, const CoreCoord& core, uint32_t addr, uint32_t bytes) {
    std::vector<uint32_t> out(bytes / sizeof(uint32_t));
    EXPECT_TRUE(
        detail::ReadFromDeviceL1(dev, core, addr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(out.data()), bytes)));
    return out;
}

void write_words(IDevice* dev, const CoreCoord& core, uint32_t addr, const std::vector<uint32_t>& words) {
    ASSERT_TRUE(detail::WriteToDeviceL1(
        dev,
        core,
        addr,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()), words.size() * sizeof(uint32_t))));
}

void clear_words(IDevice* dev, const CoreCoord& core, uint32_t addr, uint32_t bytes) {
    write_words(dev, core, addr, std::vector<uint32_t>(bytes / sizeof(uint32_t), 0));
}

uint32_t pattern_word(uint32_t i) { return 0xA2A00000u | i; }

std::vector<uint32_t> pattern_words(uint32_t first_byte, uint32_t bytes) {
    std::vector<uint32_t> out(bytes / sizeof(uint32_t));
    for (uint32_t i = 0; i < out.size(); i++) {
        out[i] = pattern_word(first_byte / sizeof(uint32_t) + i);
    }
    return out;
}

// Host polls before giving up on the done word (every host read also advances the simulator).
constexpr uint32_t kDonePollLimit = 20000000;

struct A2aConfig {
    MockModuleAxis axis = MockModuleAxis::Column;
    uint32_t num_modules = 2;
    uint32_t mode = kModeWrite;
    uint32_t num_bytes = kBytes;
    uint32_t dst_dev = 1;
    uint32_t dst_module = 1;  // the destination core is worker dst_worker of this module
    uint32_t dst_worker = 0;
    uint32_t mcast_mask = 0;
    bool module_relative_cores = false;
};

// One program: the routers of the mocked system plus saturn_a2a_test_sender.cpp on worker 0 of module 0 (node 0),
// whose payload is pattern_words(0, num_bytes) at the first user address. Waits for the sender's done word, raises
// router teardown from the host and waits for the program, then checks every router and mock DMA is healthy.
class A2aRun {
public:
    A2aRun(const std::shared_ptr<distributed::MeshDevice>& mesh, const A2aConfig& c) :
        mesh_(mesh), dev_(mesh->get_devices()[0]), build_(build_saturn_router(dev_, c.axis, c.num_modules, false)) {
        for (uint32_t m = 0; m < c.num_modules; m++) {
            set_saturn_mock_options(dev_, build_, m, {.module_relative_cores = c.module_relative_cores});
        }
        dst_addr_ = build_.worker_user_base;
        src_addr_ = build_.worker_user_base;
        done_addr_ = dev_->l1_size_per_core() - 60 * 1024;
        const CoreCoord sender = worker(0, 0).logical;
        // The a2a API counts its payload requests under the sender's own transaction id in the sender DM's bank.
        clear_words(dev_, sender, build_.worker_txn_counters_addr, build_.worker_txn_counters_bytes);
        clear_words(dev_, sender, done_addr_, 16);
        write_words(dev_, sender, src_addr_, pattern_words(0, c.num_bytes));
        for (uint32_t m = 0; m < c.num_modules; m++) {
            for (uint32_t w = 0; w < build_.modules.at(m).workers.size(); w++) {
                if (m != 0 || w != 0) {
                    clear_words(dev_, worker(m, w).logical, dst_addr_, std::max(kDstBytes, c.num_bytes + 64));
                }
            }
        }

        const SaturnWorkerConnection& dst = worker(c.dst_module, c.dst_worker);
        KernelSpec k{
            .unique_id = KernelSpecName{"saturn_a2a_test_sender"},
            .source = std::filesystem::path(kSenderKernel),
            .num_threads = 1,
            .hw_config = DataMovementHardwareConfig{},
        };
        k.compile_time_args = {{"mode", c.mode}, {"num_bytes", c.num_bytes}};
        for (const auto& [name, value] : saturn_worker_defines()) {
            k.compiler_options.defines[name] = value;
        }
        const std::vector<uint32_t> args = {
            c.dst_dev,
            static_cast<uint32_t>(dst.noc.x),
            static_cast<uint32_t>(dst.noc.y),
            dst_addr_,
            src_addr_,
            done_addr_,
            c.mcast_mask,
        };
        k.advanced_options.num_runtime_varargs = args.size();
        KernelRunArgs run{.kernel = k.unique_id};
        run.advanced_options.runtime_varargs[sender] = args;

        ProgramSpec spec;
        spec.name = "saturn_a2a_sim";
        spec.kernels = build_.kernels;
        spec.work_units = build_.work_units;
        spec.work_units.push_back(
            WorkUnitSpec{.name = "a2a_sender", .kernels = {k.unique_id}, .target_nodes = CoreRangeSet(sender)});
        spec.kernels.push_back(std::move(k));
        ProgramRunArgs params;
        params.kernel_run_args = build_.run_args;
        params.kernel_run_args.push_back(std::move(run));

        Program program(*mesh_, spec);
        program.set_program_run_args(params);
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, /*blocking=*/false);

        bool done = false;
        for (uint32_t i = 0; i < kDonePollLimit && !done; i++) {
            done = read_words(dev_, sender, done_addr_, sizeof(uint32_t))[0] == 1;
        }
        // On a timeout, still raise teardown so whatever was published drains.
        EXPECT_TRUE(done) << "the a2a sender never reported done";
        raise_saturn_router_teardown(dev_, build_);
        distributed::Finish(mesh_->mesh_command_queue());
        for (uint32_t m = 0; m < c.num_modules; m++) {
            EXPECT_EQ(read_saturn_router_status(dev_, build_, m), RouterStatus::Ok) << "module " << m;
            EXPECT_EQ(read_saturn_mock_fault(dev_, build_, m), 0u) << "module " << m;
        }
        // Every source read the calls armed was completed (the a2a calls use the sender's own transaction id).
        const auto counters =
            read_words(dev_, sender, build_.worker_txn_counters_addr, build_.worker_txn_counters_bytes);
        for (size_t i = 0; i < counters.size(); i++) {
            EXPECT_EQ(counters[i], 0u) << "transaction counter word " << i;
        }
    }

    const SaturnWorkerConnection& worker(uint32_t module, uint32_t index) const {
        return build_.modules.at(module).workers.at(index);
    }
    // Destination words at offset bytes past the destination base, on worker `index` of `module`.
    std::vector<uint32_t> dst_words(uint32_t module, uint32_t index, uint32_t offset, uint32_t bytes) const {
        return read_words(dev_, worker(module, index).logical, dst_addr_ + offset, bytes);
    }

    // Destination bytes cleared on every worker before the run: covers every mode's layout.
    static constexpr uint32_t kDstBytes = kFusedScatterBase + 2 * kPitch + 64;

private:
    std::shared_ptr<distributed::MeshDevice> mesh_;
    IDevice* dev_;
    SaturnRouterBuildResult build_;
    uint32_t dst_addr_ = 0;
    uint32_t src_addr_ = 0;
    uint32_t done_addr_ = 0;
};

TEST_P(SaturnA2aSim, UnicastWrite) {
    A2aConfig c;
    c.axis = GetParam();
    A2aRun run(devices_[0], c);
    EXPECT_EQ(run.dst_words(1, 0, 0, kBytes), pattern_words(0, kBytes));
    EXPECT_EQ(run.dst_words(1, 0, kBytes, 64), std::vector<uint32_t>(16, 0)) << "overrun";
}

// More than one request's worth of payload: the write is split into 32 KiB requests, all counted under one transaction.
TEST_P(SaturnA2aSim, UnicastLargeWrite) {
    constexpr uint32_t kLarge = 40 * 1024;
    A2aConfig c;
    c.axis = GetParam();
    c.num_bytes = kLarge;
    A2aRun run(devices_[0], c);
    EXPECT_EQ(run.dst_words(1, 0, 0, kLarge), pattern_words(0, kLarge));
    EXPECT_EQ(run.dst_words(1, 0, kLarge, 64), std::vector<uint32_t>(16, 0)) << "overrun";
}

// The increment is published right behind the write; the router lands it after the data.
TEST_P(SaturnA2aSim, WriteThenAtomicInc) {
    A2aConfig c;
    c.axis = GetParam();
    c.mode = kModeWriteAtomic;
    A2aRun run(devices_[0], c);
    EXPECT_EQ(run.dst_words(1, 0, 0, kBytes), pattern_words(0, kBytes));
    EXPECT_EQ(run.dst_words(1, 0, kBytes, 16)[0], 1u) << "semaphore";
}

// A destination on this core's own node never goes through the router: the core writes it over the NoC itself.
TEST_P(SaturnA2aSim, UnicastWriteToOwnNode) {
    A2aConfig c;
    c.axis = GetParam();
    c.mode = kModeWriteAtomic;
    c.dst_dev = 0;
    c.dst_module = 0;
    c.dst_worker = 1;
    A2aRun run(devices_[0], c);
    EXPECT_EQ(run.dst_words(0, 1, 0, kBytes), pattern_words(0, kBytes));
    EXPECT_EQ(run.dst_words(0, 1, kBytes, 16)[0], 1u) << "semaphore";
    EXPECT_EQ(run.dst_words(1, 0, 0, kBytes), std::vector<uint32_t>(kBytes / 4, 0)) << "module 1 is not a destination";
}

// Fused write + atomic inc, inline write, scatter write and fused scatter write + atomic inc (published as a scatter
// write and an increment), back to back.
TEST_P(SaturnA2aSim, MixedOps) {
    A2aConfig c;
    c.axis = GetParam();
    c.mode = kModeMixed;
    A2aRun run(devices_[0], c);
    EXPECT_EQ(run.dst_words(1, 0, 0, kBytes), pattern_words(0, kBytes)) << "fused write";
    EXPECT_EQ(run.dst_words(1, 0, kBytes, 16)[0], kFusedInc) << "fused semaphore";
    EXPECT_EQ(run.dst_words(1, 0, kBytes + 16, 16)[0], kInlineValue) << "inline write";
    uint32_t offset = 0;
    for (uint32_t i = 0; i < 4; i++) {
        EXPECT_EQ(
            run.dst_words(1, 0, kScatterBase + i * kPitch, kScatterSizes[i]), pattern_words(offset, kScatterSizes[i]))
            << "scatter chunk " << i;
        offset += kScatterSizes[i];
    }
    offset = 0;
    for (uint32_t i = 0; i < 2; i++) {
        EXPECT_EQ(
            run.dst_words(1, 0, kFusedScatterBase + i * kPitch, kFusedScatterSizes[i]),
            pattern_words(offset, kFusedScatterSizes[i]))
            << "fused scatter chunk " << i;
        offset += kFusedScatterSizes[i];
    }
    EXPECT_EQ(run.dst_words(1, 0, kFusedScatterBase + 2 * kPitch, 16)[0], kFusedInc) << "fused scatter semaphore";
}

// Multicast to nodes {0, 1, 2}: one router request for the two remote nodes, a direct NoC write for this core's own
// node. With module-relative cores, one NoC address names the same core in every module.
TEST_P(SaturnA2aSim, MulticastIncludingOwnNode) {
    A2aConfig c;
    c.axis = GetParam();
    c.num_modules = 3;
    c.mode = kModeMulticast;
    c.dst_module = 0;
    c.dst_worker = 1;
    c.mcast_mask = 0b111;
    c.module_relative_cores = true;
    A2aRun run(devices_[0], c);
    for (uint32_t m = 0; m < 3; m++) {
        EXPECT_EQ(run.dst_words(m, 1, 0, kBytes), pattern_words(0, kBytes)) << "module " << m;
        EXPECT_EQ(run.dst_words(m, 1, kBytes, 16)[0], 1u) << "semaphore, module " << m;
        EXPECT_EQ(run.dst_words(m, 1, kBytes + 16, 16)[0], m == 0 ? 0u : kInlineValue) << "inline write, module " << m;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Axis,
    SaturnA2aSim,
    ::testing::Values(MockModuleAxis::Column, MockModuleAxis::Row),
    [](const ::testing::TestParamInfo<MockModuleAxis>& info) {
        return info.param == MockModuleAxis::Column ? std::string("Column") : std::string("Row");
    });

}  // namespace
