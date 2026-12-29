// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

#include "context/context_descriptor.hpp"
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/device/device_impl.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include "tt_cluster.hpp"
#include "impl/device/mock_device_util.hpp"

namespace tt::tt_metal {

class MetalContextTest : public ::testing::Test {
protected:
    void TearDown() override { MetalContext::destroy_all_instances(); }
};

TEST_F(MetalContextTest, UnresolvedDispatchCoreAxisThrowsWithoutCreatingDefaultContext) {
    ASSERT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

    const DispatchCoreConfig config;
    EXPECT_THROW(config.get_dispatch_core_axis(), std::runtime_error);

    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));
}

TEST(DispatchCoreConfigTest, ResolvesPlatformDefaults) {
    EXPECT_EQ(
        resolve_dispatch_core_config(tt::ARCH::WORMHOLE_B0, tt_fabric::FabricTensixConfig::DISABLED),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW));
    EXPECT_EQ(
        resolve_dispatch_core_config(tt::ARCH::BLACKHOLE, tt_fabric::FabricTensixConfig::DISABLED),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::COL));
    EXPECT_EQ(
        resolve_dispatch_core_config(tt::ARCH::BLACKHOLE, tt_fabric::FabricTensixConfig::MUX),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW));
}

TEST(DispatchCoreConfigTest, PreservesExplicitPreferences) {
    EXPECT_EQ(
        resolve_dispatch_core_config(
            tt::ARCH::BLACKHOLE, tt_fabric::FabricTensixConfig::DISABLED, DispatchCoreType::ETH, DispatchCoreAxis::ROW),
        DispatchCoreConfig(DispatchCoreType::ETH, DispatchCoreAxis::ROW));
}

namespace {

DispatchCoreConfig resolve_for_board(
    tt::ARCH arch,
    ClusterType cluster_type,
    tt_fabric::FabricTensixConfig fabric_tensix_config = tt_fabric::FabricTensixConfig::DISABLED,
    std::optional<DispatchCoreType> type = std::nullopt,
    std::optional<DispatchCoreAxis> axis = std::nullopt) {
    return resolve_board_dispatch_core_config(arch, cluster_type, fabric_tensix_config, type, axis);
}

}  // namespace

TEST(DispatchCoreConfigTest, BoardDefaultIsEthOnIdleEthernetBoards) {
    for (const auto cluster_type : {ClusterType::N300, ClusterType::T3K, ClusterType::N300_2x2}) {
        EXPECT_EQ(
            resolve_for_board(tt::ARCH::WORMHOLE_B0, cluster_type),
            DispatchCoreConfig(DispatchCoreType::ETH, DispatchCoreAxis::ROW))
            << "cluster type " << static_cast<int>(cluster_type);
    }
}

TEST(DispatchCoreConfigTest, BoardDefaultIsWorkerOnOtherBoards) {
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::WORMHOLE_B0, ClusterType::N150),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW));
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::WORMHOLE_B0, ClusterType::GALAXY),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW));
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::BLACKHOLE, ClusterType::P150),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::COL));
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::BLACKHOLE, ClusterType::P150, tt_fabric::FabricTensixConfig::MUX),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW));
}

TEST(DispatchCoreConfigTest, BoardDefaultNeverPairsEthWithColAxis) {
    // An ETH board whose axis resolves to COL still gets WORKER, because COL is valid only for WORKER dispatch.
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::BLACKHOLE, ClusterType::N300),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::COL));
}

TEST(DispatchCoreConfigTest, BoardDefaultIsWorkerWhenFabricTensixEnabled) {
    // Fabric tensix extensions (MUX/UDM) require WORKER dispatch core descriptors with fabric_mux_cores.
    for (const auto cluster_type : {ClusterType::N300, ClusterType::T3K, ClusterType::N300_2x2}) {
        for (const auto tensix_cfg : {tt_fabric::FabricTensixConfig::MUX, tt_fabric::FabricTensixConfig::UDM}) {
            EXPECT_EQ(
                resolve_for_board(tt::ARCH::WORMHOLE_B0, cluster_type, tensix_cfg),
                DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW))
                << "cluster type " << static_cast<int>(cluster_type);
        }
    }
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::BLACKHOLE, ClusterType::N300, tt_fabric::FabricTensixConfig::MUX),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW));
}

TEST(DispatchCoreConfigTest, BoardResolutionKeepsRequestedFields) {
    const auto disabled = tt_fabric::FabricTensixConfig::DISABLED;
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::WORMHOLE_B0, ClusterType::N300, disabled, DispatchCoreType::WORKER),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::ROW));
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::WORMHOLE_B0, ClusterType::N300, disabled, std::nullopt, DispatchCoreAxis::COL),
        DispatchCoreConfig(DispatchCoreType::WORKER, DispatchCoreAxis::COL));
    // ETH needs ROW, so an unset axis is ROW even where the architecture default is COL.
    EXPECT_EQ(
        resolve_for_board(tt::ARCH::BLACKHOLE, ClusterType::P150, disabled, DispatchCoreType::ETH),
        DispatchCoreConfig(DispatchCoreType::ETH, DispatchCoreAxis::ROW));
}

TEST(DispatchCoreConfigTest, BoardResolutionRejectsEthWithCol) {
    EXPECT_THROW(
        resolve_for_board(
            tt::ARCH::WORMHOLE_B0,
            ClusterType::N300,
            tt_fabric::FabricTensixConfig::DISABLED,
            DispatchCoreType::ETH,
            DispatchCoreAxis::COL),
        std::runtime_error);
}

TEST_F(MetalContextTest, CreateSiliconInstance) {
    MetalEnv env;
    ContextId context_id = MetalContext::create_instance(env);
    EXPECT_EQ(context_id, DEFAULT_CONTEXT_ID);
    MetalContext::destroy_instance(false, context_id);
}

TEST_F(MetalContextTest, AccessInvalidContextId) {
    EXPECT_THROW(MetalContext::instance(ContextId{-1}), std::runtime_error);
    EXPECT_THROW(MetalContext::instance(ContextId{MAX_CONTEXT_COUNT}), std::runtime_error);
}

TEST_F(MetalContextTest, MultipleSiliconInstancesSameEnv) {
    MetalEnv env;
    ContextId context_id = MetalContext::create_instance(env);
    EXPECT_EQ(context_id, DEFAULT_CONTEXT_ID);
    EXPECT_THROW(MetalContext::create_instance(env), std::runtime_error);
    MetalContext::destroy_instance(false, context_id);
}

TEST_F(MetalContextTest, LegacyImplicitSiliconInstance) {
    // Implicit init to support legacy behaviour
    auto& context = MetalContext::instance();
    EXPECT_FALSE(context.rtoptions().get_mock_enabled());
}

TEST_F(MetalContextTest, CreateMockInstances) {
    MetalEnv env_wh({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    ContextId context_id_wh = MetalContext::create_instance(env_wh);
    EXPECT_EQ(context_id_wh, ContextId{1});

    MetalEnv env_bh({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    ContextId context_id_bh = MetalContext::create_instance(env_bh);
    EXPECT_EQ(context_id_bh, ContextId{2});

    MetalContext::destroy_instance(false, context_id_wh);
    MetalContext::destroy_instance(false, context_id_bh);
}

TEST_F(MetalContextTest, CircularBufferIndexLimitFollowsProgramEnv) {
    MetalEnv env_wh({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    ContextId context_id_wh = MetalContext::create_instance(env_wh);
    MetalEnv env_bh({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    ContextId context_id_bh = MetalContext::create_instance(env_bh);

    // Within the config's storage on every architecture, but beyond the Wormhole limit.
    constexpr uint8_t buffer_index = 40;
    constexpr uint32_t page_size = 2048;
    CircularBufferConfig config(page_size, {{buffer_index, tt::DataFormat::Float16_b}});
    config.set_page_size(buffer_index, page_size);
    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

    {
        Program program_wh(std::make_shared<detail::ProgramImpl>(context_id_wh));
        EXPECT_THROW(CreateCircularBuffer(program_wh, CoreCoord(0, 0), config), std::runtime_error);

        Program program_bh(std::make_shared<detail::ProgramImpl>(context_id_bh));
        EXPECT_NO_THROW(CreateCircularBuffer(program_bh, CoreCoord(0, 0), config));
    }

    MetalContext::destroy_instance(false, context_id_wh);
    MetalContext::destroy_instance(false, context_id_bh);
}

TEST_F(MetalContextTest, CreateSiliconInstanceWithMockInstances) {
    MetalEnv env;
    ContextId context_id = MetalContext::create_instance(env);
    EXPECT_EQ(context_id, DEFAULT_CONTEXT_ID);

    MetalEnv env_wh({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    ContextId context_id_wh = MetalContext::create_instance(env_wh);

    MetalEnv env_bh({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    ContextId context_id_bh = MetalContext::create_instance(env_bh);

    ASSERT_EQ(MetalContext::instance(context_id_wh).get_cluster().arch(), tt::ARCH::WORMHOLE_B0);
    ASSERT_EQ(MetalContext::instance(context_id_bh).get_cluster().arch(), tt::ARCH::BLACKHOLE);

    MetalContext::destroy_instance(false, context_id);
    MetalContext::destroy_instance(false, context_id_wh);
    MetalContext::destroy_instance(false, context_id_bh);
}

TEST_F(MetalContextTest, DestroyInstanceExplicit) {
    // Instance should not exist after being destroyed
    MetalEnv env_wh({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    ContextId context_id_wh = MetalContext::create_instance(env_wh);
    ASSERT_EQ(MetalContext::instance(context_id_wh).get_cluster().arch(), tt::ARCH::WORMHOLE_B0);
    MetalContext::destroy_instance(false, context_id_wh);
    EXPECT_THROW(MetalContext::instance(context_id_wh), std::runtime_error);
}

TEST_F(MetalContextTest, CreateImplicitAfterDestroy) {
    ContextId context_id;
    {
        MetalEnv env;
        context_id = MetalContext::create_instance(env);
        MetalContext::destroy_instance(false, context_id);
    }
    EXPECT_EQ(context_id, DEFAULT_CONTEXT_ID);
    auto& context = MetalContext::instance(context_id);
    EXPECT_EQ(context.rtoptions().get_mock_enabled(), false);
}

TEST_F(MetalContextTest, ThreadIsolation) {
    ContextId mock_context_id{};
    ContextId phy_context_id{};
    bool mock_ok{false};
    bool silicon_ok{false};

    std::thread mock_thread([&]() {
        MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
        ContextId id = MetalContext::create_instance(env);
        mock_context_id = id;
        mock_ok = MetalContext::instance(id).rtoptions().get_mock_enabled() &&
                  MetalContext::instance(id).get_cluster().arch() == tt::ARCH::WORMHOLE_B0;
        MetalContext::destroy_instance(false, id);
    });
    std::thread silicon_thread([&]() {
        MetalEnv env;
        ContextId id = MetalContext::create_instance(env);
        phy_context_id = id;
        silicon_ok = (id == DEFAULT_CONTEXT_ID) && !MetalContext::instance(id).rtoptions().get_mock_enabled();
        MetalContext::destroy_instance(false, id);
    });

    mock_thread.join();
    silicon_thread.join();

    EXPECT_TRUE(mock_ok);
    EXPECT_TRUE(silicon_ok);
    EXPECT_EQ(phy_context_id, DEFAULT_CONTEXT_ID);
    EXPECT_GE(mock_context_id, ContextId{1});
}

TEST_F(MetalContextTest, ForkIsolation) {
    // Try to open a mock cluster on the parent process while the child process as a mock cluster open.
    int pipe_fd[2];
    ASSERT_EQ(pipe(pipe_fd), 0) << "pipe() failed";

    pid_t pid = fork();
    if (pid == -1) {
        close(pipe_fd[0]);
        close(pipe_fd[1]);
        FAIL() << "Failed to fork";
    }
    if (pid == 0) {
        close(pipe_fd[1]);
        MetalEnv child_mock_env(
            {.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
        ContextId child_mock_id = MetalContext::create_instance(child_mock_env);
        if (child_mock_id.get() < 1 || !MetalContext::instance(child_mock_id).rtoptions().get_mock_enabled()) {
            MetalContext::destroy_all_instances(false);
            _exit(1);
        }
        char byte = 0;
        if (read(pipe_fd[0], &byte, 1) != 1) {
            MetalContext::destroy_all_instances(false);
            _exit(1);
        }
        close(pipe_fd[0]);
        MetalContext::destroy_instance(false, child_mock_id);
        _exit(0);
    }

    close(pipe_fd[0]);
    MetalEnv parent_mock_env(
        {.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    ContextId parent_mock_id = MetalContext::create_instance(parent_mock_env);
    ASSERT_GT(parent_mock_id, DEFAULT_CONTEXT_ID);
    ASSERT_TRUE(MetalContext::instance(parent_mock_id).rtoptions().get_mock_enabled());

    // Signal child to exit
    char byte = 1;
    ASSERT_EQ(write(pipe_fd[1], &byte, 1), 1) << "write(pipe) failed";
    close(pipe_fd[1]);

    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);

    EXPECT_TRUE(MetalContext::instance(parent_mock_id).rtoptions().get_mock_enabled());
    EXPECT_EQ(MetalContext::instance(parent_mock_id).get_cluster().arch(), tt::ARCH::WORMHOLE_B0);

    MetalContext::destroy_instance(false, parent_mock_id);
}

TEST_F(MetalContextTest, MaxContexts) {
    std::vector<ContextId> context_ids;
    context_ids.reserve(MAX_CONTEXT_COUNT - 1);

    const MetalEnvDescriptor mock_desc{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)};
    std::vector<std::unique_ptr<MetalEnv>> envs;
    envs.reserve(MAX_CONTEXT_COUNT);
    for (int i = 0; i < MAX_CONTEXT_COUNT - 1; ++i) {
        envs.push_back(std::make_unique<MetalEnv>(mock_desc));
        context_ids.push_back(MetalContext::create_instance(*envs.back()));
    }
    envs.push_back(std::make_unique<MetalEnv>(mock_desc));
    EXPECT_THROW(MetalContext::create_instance(*envs.back()), std::runtime_error);

    for (auto id : context_ids) {
        MetalContext::destroy_instance(false, id);
    }
}

// Stands in for UMD's TLB tables: built by the silicon open, used by ~Cluster.
struct StaticBuiltBySiliconOpen {
    ~StaticBuiltBySiliconOpen() {
        if (MetalContext::instance_exists(DEFAULT_CONTEXT_ID)) {
            std::fputs("silicon MetalContext outlived a static built when its cluster opened\n", stderr);
            std::_Exit(3);
        }
    }
};

TEST_F(MetalContextTest, ExitTeardownRunsBeforeStaticsBuiltBySiliconOpenAfterMock) {
    if (std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") != nullptr) {
        GTEST_SKIP() << "Needs a silicon or simulator cluster; the default MetalEnv is mock in this process";
    }
    // Fresh process: exit handlers register once per process.
    const auto death_test_style = GTEST_FLAG_GET(death_test_style);
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto mock_then_silicon_then_exit = []() {
        MetalEnv mock_env(
            {.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
        MetalContext::destroy_instance(false, MetalContext::create_instance(mock_env));

        // Static, so ~Cluster runs at exit.
        static const auto silicon_env = std::make_unique<MetalEnv>();
        [[maybe_unused]] static const StaticBuiltBySiliconOpen built_by_silicon_open;
        MetalContext::create_instance(*silicon_env);
        std::exit(0);
    };
    EXPECT_EXIT(mock_then_silicon_then_exit(), ::testing::ExitedWithCode(0), "");
    GTEST_FLAG_SET(death_test_style, death_test_style);
}

TEST_F(MetalContextTest, ReuseEnvAfterDestroy) {
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    ContextId id = MetalContext::create_instance(env);
    MetalContext::destroy_instance(false, id);
    ContextId id2 = MetalContext::create_instance(env);
    EXPECT_EQ(MetalContext::instance(id2).get_cluster().arch(), tt::ARCH::WORMHOLE_B0);
    MetalContext::destroy_instance(false, id2);
}

TEST(DeviceLifetimeTest, CloseWaitsForOtherThreadPinAndRejectsNewPins) {
    auto lifetime = std::make_shared<DeviceLifetime>();
    std::promise<void> pinned;
    std::promise<void> release;
    auto pinned_future = pinned.get_future();
    auto release_future = release.get_future();

    std::thread holder([&]() {
        auto pin = DeviceLifetime::try_pin(lifetime);
        ASSERT_TRUE(pin);
        pinned.set_value();
        EXPECT_EQ(release_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    });

    ASSERT_EQ(pinned_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    std::promise<void> closed;
    auto closed_future = closed.get_future();
    std::thread closer([&]() {
        lifetime->close_and_wait();
        closed.set_value();
    });

    // Wait until close_and_wait() has marked the lifetime closed and started rejecting new pins.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool rejected = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (!DeviceLifetime::try_pin(lifetime)) {
            rejected = true;
            break;
        }
        std::this_thread::yield();
    }
    ASSERT_TRUE(rejected) << "close_and_wait() did not reject new pins within 5s";

    // Closer must still be blocked while holder retains its pin.
    EXPECT_EQ(closed_future.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    release.set_value();
    EXPECT_EQ(closed_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_FALSE(DeviceLifetime::try_pin(lifetime));

    holder.join();
    closer.join();
}

TEST(DeviceLifetimeTest, ClosePermitsClosingThreadsOwnPin) {
    auto lifetime = std::make_shared<DeviceLifetime>();
    std::promise<void> done;
    auto done_future = done.get_future();

    std::thread runner([&]() {
        auto self_pin = DeviceLifetime::try_pin(lifetime);
        ASSERT_TRUE(self_pin);
        lifetime->close_and_wait();
        EXPECT_FALSE(DeviceLifetime::try_pin(lifetime));
        done.set_value();
    });

    ASSERT_EQ(done_future.wait_for(std::chrono::seconds(5)), std::future_status::ready)
        << "close_and_wait() deadlocked on the closing thread's own pin";
    runner.join();
    EXPECT_FALSE(DeviceLifetime::try_pin(lifetime));
}

TEST(DeviceLifetimeTest, CloseWithOwnPinStillWaitsForOtherThreadPin) {
    auto lifetime = std::make_shared<DeviceLifetime>();
    std::promise<void> other_pinned;
    std::promise<void> release_other;
    auto other_pinned_future = other_pinned.get_future();
    auto release_other_future = release_other.get_future();

    std::thread other([&]() {
        auto pin = DeviceLifetime::try_pin(lifetime);
        ASSERT_TRUE(pin);
        other_pinned.set_value();
        EXPECT_EQ(release_other_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    });

    ASSERT_EQ(other_pinned_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    std::promise<void> closed;
    auto closed_future = closed.get_future();
    std::thread closer([&]() {
        auto self_pin = DeviceLifetime::try_pin(lifetime);
        ASSERT_TRUE(self_pin);
        lifetime->close_and_wait();
        closed.set_value();
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool rejected = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (!DeviceLifetime::try_pin(lifetime)) {
            rejected = true;
            break;
        }
        std::this_thread::yield();
    }
    ASSERT_TRUE(rejected);
    EXPECT_EQ(closed_future.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    release_other.set_value();
    EXPECT_EQ(closed_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    other.join();
    closer.join();
}

TEST_F(MetalContextTest, DeallocateCircularBuffersSkipsLaterProcessorsAfterCallbackClosesDevice) {
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    auto mesh = distributed::MeshDevice::open_unit_mesh(env, 0);
    IDevice* device = mesh->get_device(0, 0);
    ASSERT_NE(device, nullptr);

    Program program;
    constexpr uint32_t page_size = 2048;
    CircularBufferConfig cb_config(page_size, {{0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(0, page_size);
    CreateCircularBuffer(program, CoreCoord(0, 0), cb_config);
    program.impl().prepare_ephemeral_allocation(device);
    program.impl().allocate_circular_buffers(device);

    struct ClosingProcessor : public IGraphProcessor {
        std::shared_ptr<distributed::MeshDevice>* mesh_ptr;
        int* calls;
        ClosingProcessor(std::shared_ptr<distributed::MeshDevice>* m, int* c) : mesh_ptr(m), calls(c) {}
        void track_deallocate_cb(const IDevice* /*device*/) override {
            ++(*calls);
            (*mesh_ptr)->close();
            mesh_ptr->reset();
        }
    };
    struct CountingProcessor : public IGraphProcessor {
        int* calls;
        explicit CountingProcessor(int* c) : calls(c) {}
        void track_deallocate_cb(const IDevice* /*device*/) override { ++(*calls); }
    };

    int first_calls = 0;
    int second_calls = 0;
    auto first = std::make_shared<ClosingProcessor>(&mesh, &first_calls);
    auto second = std::make_shared<CountingProcessor>(&second_calls);

    std::promise<void> done;
    auto done_future = done.get_future();
    std::thread runner([&]() {
        auto& tracker = GraphTracker::instance();
        tracker.push_processor(first);
        tracker.push_processor(second);
        struct ProcessorGuard {
            GraphTracker& tracker;
            ~ProcessorGuard() {
                tracker.pop_processor();
                tracker.pop_processor();
            }
        } guard{tracker};
        program.impl().deallocate_circular_buffers();
        done.set_value();
    });
    ASSERT_EQ(done_future.wait_for(std::chrono::seconds(5)), std::future_status::ready)
        << "deallocate_circular_buffers() deadlocked when a GraphTracker callback closed the device";
    runner.join();

    EXPECT_EQ(first_calls, 1);
    EXPECT_EQ(second_calls, 0);
}

TEST_F(MetalContextTest, AllocateCircularBuffersRenewsAccountingAfterDeviceReopen) {
    // Calling get_system_mesh() registers the env-owned MetalContext so open_unit_mesh() reuses it instead of
    // creating separate mesh-owned contexts, keeping the DeviceManager alive across close/reopen.
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    (void)env.get_system_mesh();
    auto mesh = distributed::MeshDevice::open_unit_mesh(env, 0);
    auto* dev_first = dynamic_cast<Device*>(mesh->get_device(0, 0));
    ASSERT_NE(dev_first, nullptr);
    const ContextId ctx_first = dev_first->get_context_id();

    struct RecordingProcessor : public IGraphProcessor {
        int alloc_calls = 0;
        int dealloc_calls = 0;
        const IDevice* last_alloc_device = nullptr;
        uint64_t last_alloc_size = 0;
        const IDevice* last_dealloc_device = nullptr;

        void track_allocate_cb(
            const CoreRangeSet& /*core_range_set*/,
            uint64_t /*addr*/,
            uint64_t size,
            bool /*is_globally_allocated*/,
            const IDevice* device) override {
            ++alloc_calls;
            last_alloc_device = device;
            last_alloc_size = size;
        }
        void track_deallocate_cb(const IDevice* device) override {
            ++dealloc_calls;
            last_dealloc_device = device;
        }
    };

    auto recorder = std::make_shared<RecordingProcessor>();
    auto& tracker = GraphTracker::instance();
    tracker.push_processor(recorder);
    struct ProcessorGuard {
        GraphTracker& tracker;
        ~ProcessorGuard() { tracker.pop_processor(); }
    } guard{tracker};

    Program program = CreateProgram(*mesh);
    constexpr uint32_t page_size = 2048;
    CircularBufferConfig cb_config(page_size, {{0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(0, page_size);
    CreateCircularBuffer(program, CoreCoord(0, 0), cb_config);

    program.impl().prepare_ephemeral_allocation(dev_first);
    program.impl().allocate_circular_buffers(dev_first);
    EXPECT_EQ(recorder->alloc_calls, 1);
    EXPECT_EQ(recorder->last_alloc_device, dev_first);
    EXPECT_EQ(recorder->last_alloc_size, page_size);
    EXPECT_EQ(dev_first->get_total_cb_allocated(), page_size);

    // Close chip 0 while retaining the Program; active_programs_ is cleared and the old DeviceLifetime expires.
    mesh->close();
    mesh.reset();

    // Reopen chip 0 on the same env-owned context, reusing the same Device* with a fresh DeviceLifetime.
    mesh = distributed::MeshDevice::open_unit_mesh(env, 0);
    auto* dev_reopened = dynamic_cast<Device*>(mesh->get_device(0, 0));
    ASSERT_NE(dev_reopened, nullptr);
    ASSERT_EQ(dev_reopened->get_context_id(), ctx_first);
    ASSERT_EQ(dev_reopened, dev_first);
    EXPECT_EQ(dev_reopened->get_total_cb_allocated(), 0u);

    // Re-allocating the retained Program's CBs must detect the new DeviceLifetime and renew reporting and accounting.
    program.impl().allocate_circular_buffers(dev_reopened);
    EXPECT_EQ(recorder->alloc_calls, 2);
    EXPECT_EQ(recorder->last_alloc_device, dev_reopened);
    EXPECT_EQ(recorder->last_alloc_size, page_size);
    EXPECT_EQ(dev_reopened->get_total_cb_allocated(), page_size);

    // Cleanup must report deallocation and unregister the Program from the reopened device.
    program.impl().deallocate_circular_buffers();
    EXPECT_EQ(recorder->dealloc_calls, 1);
    EXPECT_EQ(recorder->last_dealloc_device, dev_reopened);
    EXPECT_EQ(dev_reopened->get_total_cb_allocated(), 0u);
}

TEST_F(MetalContextTest, ClearProgramCacheAllowsReentrantMeshCloseFromGraphCallback) {
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    auto mesh = distributed::MeshDevice::open_unit_mesh(env, 0);
    auto* dev = dynamic_cast<Device*>(mesh->get_device(0, 0));
    ASSERT_NE(dev, nullptr);

    Program program = CreateProgram();
    const CoreRangeSet cores({CoreRange({0, 0}, {0, 0})});
    CircularBufferConfig cb_cfg(1024, {{0, tt::DataFormat::Float16_b}});
    cb_cfg.set_page_size(0, 1024);
    CreateCircularBuffer(program, cores, cb_cfg);
    program.impl().prepare_ephemeral_allocation(dev);
    program.impl().allocate_circular_buffers(dev);

    mesh->get_program_cache().insert(
        program_cache::detail::ProgramCacheKey{1, "reentrant_close_test"},
        program_cache::detail::CachedProgramFactory(
            program_cache::detail::CachedProgram<int>(std::move(program), 0), 0));

    struct ClosingProcessor : public IGraphProcessor {
        distributed::MeshDevice* mesh_ptr;
        int* calls;
        ClosingProcessor(distributed::MeshDevice* m, int* c) : mesh_ptr(m), calls(c) {}
        void track_deallocate_cb(const IDevice* /*device*/) override {
            ++(*calls);
            mesh_ptr->close();
        }
    };

    int calls = 0;
    auto processor = std::make_shared<ClosingProcessor>(mesh.get(), &calls);
    auto& tracker = GraphTracker::instance();
    tracker.push_processor(processor);
    struct ProcessorGuard {
        GraphTracker& tracker;
        ~ProcessorGuard() { tracker.pop_processor(); }
    } guard{tracker};

    // Destroying the cached program invokes track_deallocate_cb, which synchronously closes the mesh
    // and calls ProgramCache::clear() reentrantly via release_programs_after_close().
    mesh->clear_program_cache();
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(mesh->num_program_cache_entries(), 0u);
}

}  // namespace tt::tt_metal
