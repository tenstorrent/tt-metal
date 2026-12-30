// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "tt_metal/impl/threading/thread_binding.hpp"
#include "tt_metal/impl/threading/thread_pool.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/context_types.hpp"
#include <llrt/tt_cluster.hpp>

namespace tt::tt_metal::distributed::test {
namespace {

// Stress test for thread pool used by TT-Mesh
TEST(ThreadPoolTest, StressDeviceBound) {
    // Enqueue enough tasks to saturate the thread pool.
    uint64_t NUM_ITERS = 1 << 18;
    uint32_t num_threads = MetalContext::instance().get_cluster().number_of_user_devices();
    auto thread_pool = create_device_bound_thread_pool(
        DEFAULT_CONTEXT_ID, MetalContext::instance(DEFAULT_CONTEXT_ID).get_cluster().number_of_user_devices());
    // Increment this once for each task in the thread pool.
    // Use this to verify that tasks actually executed.
    std::atomic<uint64_t> counter = 0;
    auto incrementer_fn = [&counter]() {
        counter++;
        // Sleep every 10 iterations to slow down the workers - allows
        // the thread pool to get saturated
        if (counter.load() % 10 == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(1000));
        }
    };
    // Rely on thread-pool to automatically distribute tasks across workers
    for (std::size_t iter = 0; iter < NUM_ITERS; iter++) {
        thread_pool->enqueue([&incrementer_fn]() mutable { incrementer_fn(); });
    }

    // Explicitly specify the thread each task will go to.
    for (std::size_t iter = 0; iter < NUM_ITERS; iter++) {
        thread_pool->enqueue([&incrementer_fn]() mutable { incrementer_fn(); }, iter % num_threads);
    }

    thread_pool->wait();
    EXPECT_EQ(counter.load(), 2 * NUM_ITERS);
}

// Test that an exception generated in the thread pool is propagated to the main thread
TEST(ThreadPoolTest, Exception) {
    auto thread_pool = create_device_bound_thread_pool(
        DEFAULT_CONTEXT_ID, MetalContext::instance(DEFAULT_CONTEXT_ID).get_cluster().number_of_user_devices());
    auto exception_fn = []() { TT_THROW("Failed"); };
    thread_pool->enqueue(exception_fn);
    EXPECT_THROW(thread_pool->wait(), std::exception);
}

// Two threads can wait on the pool at the same time; both return once the tasks have finished.
TEST(ThreadPoolTest, ConcurrentWait) {
    const uint32_t num_threads = MetalContext::instance().get_cluster().number_of_user_devices();
    auto thread_pool = create_device_bound_thread_pool(DEFAULT_CONTEXT_ID, num_threads);
    std::atomic<uint64_t> counter = 0;
    for (int iter = 0; iter < 200; iter++) {
        // Long enough that both waiters park.
        for (uint32_t i = 0; i < num_threads; i++) {
            thread_pool->enqueue([&counter]() {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                counter++;
            });
        }
        std::thread other([&] { thread_pool->wait(); });
        thread_pool->wait();
        other.join();
        EXPECT_EQ(counter.load(), (iter + 1) * num_threads);
    }
}

std::shared_ptr<ThreadPool> create_pool_per_device() {
    return create_device_bound_thread_pool(
        DEFAULT_CONTEXT_ID, MetalContext::instance(DEFAULT_CONTEXT_ID).get_cluster().number_of_user_devices());
}

std::vector<uint32_t> one_call_per_device(uint32_t calls_per_device) {
    uint32_t num_devices = MetalContext::instance(DEFAULT_CONTEXT_ID).get_cluster().number_of_user_devices();
    std::vector<uint32_t> device_ids;
    for (uint32_t round = 0; round < calls_per_device; round++) {
        for (uint32_t device = 0; device < num_devices; device++) {
            device_ids.push_back(device);
        }
    }
    return device_ids;
}

// Every call runs exactly once, including when several calls map to the same device, and across many
// back-to-back fan-outs whose tasks may still be in flight on the workers when the next one starts.
TEST(ThreadPoolTest, ParallelForRunsEachCallOnce) {
    auto thread_pool = create_pool_per_device();
    for (uint32_t calls_per_device : {1u, 3u}) {
        auto device_ids = one_call_per_device(calls_per_device);
        std::vector<std::atomic<uint32_t>> runs(device_ids.size());
        constexpr uint32_t NUM_FAN_OUTS = 10000;
        for (uint32_t iter = 0; iter < NUM_FAN_OUTS; iter++) {
            thread_pool->parallel_for(device_ids, [&runs](size_t call) { runs[call]++; });
        }
        for (const auto& count : runs) {
            EXPECT_EQ(count.load(), NUM_FAN_OUTS);
        }
    }
}

// A call that takes long enough for the workers to wake up runs on them, not only on the caller.
TEST(ThreadPoolTest, ParallelForUsesWorkers) {
    // Two workers on any host: the caller can run all calls of a single worker before it wakes.
    auto thread_pool = create_device_bound_thread_pool(DEFAULT_CONTEXT_ID, 2);
    std::vector<uint32_t> device_ids = {0, 1};
    std::vector<std::thread::id> ran_on(device_ids.size());
    thread_pool->parallel_for(device_ids, [&ran_on](size_t call) {
        ran_on[call] = std::this_thread::get_id();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    });
    auto on_caller = std::count(ran_on.begin(), ran_on.end(), std::this_thread::get_id());
    EXPECT_LT(on_caller, static_cast<int64_t>(ran_on.size()));
}

// A pool sized by thread count, like the profiler's, has no device per worker: its workers spread over the
// allowed CPUs, one each, instead of crowding into the first devices' CPU blocks.
TEST(ThreadPoolTest, ThreadCountPoolSpreadsWorkers) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    ASSERT_EQ(sched_getaffinity(0, sizeof(allowed), &allowed), 0);
    const uint32_t num_threads = std::min<uint32_t>(4, CPU_COUNT(&allowed));
    auto thread_pool = create_device_bound_thread_pool(DEFAULT_CONTEXT_ID, num_threads);
    std::vector<std::vector<uint32_t>> worker_cpus(num_threads);
    for (uint32_t worker = 0; worker < num_threads; worker++) {
        thread_pool->enqueue(
            [&worker_cpus, worker]() {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                sched_getaffinity(0, sizeof(mask), &mask);
                for (uint32_t cpu = 0; cpu < CPU_SETSIZE; cpu++) {
                    if (CPU_ISSET(cpu, &mask)) {
                        worker_cpus[worker].push_back(cpu);
                    }
                }
            },
            worker);
    }
    thread_pool->wait();
    std::vector<uint32_t> cpus;
    for (const auto& worker : worker_cpus) {
        ASSERT_EQ(worker.size(), 1u);
        cpus.push_back(worker.front());
    }
    std::sort(cpus.begin(), cpus.end());
    EXPECT_EQ(std::unique(cpus.begin(), cpus.end()), cpus.end());
}

// Worker placement over explicit per-node CPU lists, as thread_binding::pick_cpu sees them.
struct ExplicitTopology {
    std::vector<std::vector<uint32_t>> node_cpus;
    std::unordered_map<uint32_t, uint32_t> workers_per_cpu;
    std::unordered_map<int, size_t> next;

    // CPUs of a pool with one worker per entry of worker_nodes.
    std::vector<uint32_t> place(const std::vector<int>& worker_nodes) {
        std::vector<uint32_t> pool;
        pool.reserve(worker_nodes.size());
        for (const int node : worker_nodes) {
            pool.push_back(thread_binding::pick_cpu(node_cpus[node], pool, workers_per_cpu, next[node]));
        }
        return pool;
    }
    void release(const std::vector<uint32_t>& pool) { thread_binding::release_cpus(pool, workers_per_cpu, next); }
};

size_t distinct(std::vector<uint32_t> cpus) {
    std::sort(cpus.begin(), cpus.end());
    return std::unique(cpus.begin(), cpus.end()) - cpus.begin();
}

// A node with no allowed CPU gets the allowed list, which the other node holds too: workers of both still spread.
TEST(ThreadPoolTest, PickCpuNodesSharingCpus) {
    const std::vector<uint32_t> allowed = {0, 1, 2, 3, 4, 5, 6, 7};
    ExplicitTopology placement{.node_cpus = {allowed, allowed}};
    EXPECT_EQ(distinct(placement.place({0, 0, 0, 0, 1, 1, 1, 1})), 8);
}

// A pool created after others are destroyed gets distinct CPUs again.
TEST(ThreadPoolTest, PickCpuRecreatedPool) {
    const std::vector<uint32_t> allowed = {0, 1, 2};
    ExplicitTopology placement{.node_cpus = {allowed, allowed}};
    for (int pool = 0; pool < 6; pool++) {
        const auto cpus = placement.place({0, 1});
        EXPECT_EQ(distinct(cpus), 2) << "pool " << pool;
        placement.release(cpus);
    }
}

// Live pools spread over the least-used CPUs, and a pool created next to them keeps its own workers apart.
TEST(ThreadPoolTest, PickCpuNextToLivePools) {
    ExplicitTopology placement{.node_cpus = {{0, 1, 2, 3}}};
    const auto first = placement.place({0, 0});
    const auto second = placement.place({0, 0});
    EXPECT_EQ(distinct(first), 2);
    EXPECT_EQ(distinct(second), 2);
    EXPECT_EQ(distinct({first[0], first[1], second[0], second[1]}), 4);
    placement.place({0, 0});
    placement.release(second);
    EXPECT_EQ(distinct(placement.place({0, 0, 0, 0})), 4);
}

// Once every pool is destroyed, the next one starts at the front of the node's CPUs again.
TEST(ThreadPoolTest, PickCpuRestartsAfterAllPoolsDestroyed) {
    ExplicitTopology placement{.node_cpus = {{0, 1, 2, 3}}};
    placement.release(placement.place({0, 0}));
    placement.release(placement.place({0}));
    EXPECT_EQ(placement.place({0, 0}), (std::vector<uint32_t>{0, 1}));
}

// Workers beyond the devices pick from the allowed list around the node picks.
TEST(ThreadPoolTest, PickCpuFallbackAfterNodePicks) {
    ExplicitTopology placement{.node_cpus = {{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}}};
    EXPECT_EQ(distinct(placement.place({0, 0, 1, 1, 2, 2, 2, 2})), 8);
}

// Devices are numbered per NUMA node in PCIe order; a device with no known node gets no slot.
TEST(ThreadPoolTest, DeviceSlotsPerNumaNode) {
    const auto slots = thread_binding::device_slots(
        {{"0000:01:00.0", 0},
         {"0000:02:00.0", 1},
         {"0000:03:00.0", 0},
         {"0000:04:00.0", 1},
         {"0000:05:00.0", -1},
         {"0000:a1:00.0", 0}});
    EXPECT_FALSE(slots.contains("0000:05:00.0"));
    for (const auto& [device, slot, count] : std::vector<std::tuple<std::string, size_t, size_t>>{
             {"0000:01:00.0", 0, 3},
             {"0000:03:00.0", 1, 3},
             {"0000:a1:00.0", 2, 3},
             {"0000:02:00.0", 0, 2},
             {"0000:04:00.0", 1, 2}}) {
        EXPECT_EQ(slots.at(device).slot, slot) << "device " << device;
        EXPECT_EQ(slots.at(device).num_slots, count) << "device " << device;
    }
}

// A node's CPUs split into equal blocks in device order, and wrap when there are more devices than CPUs.
TEST(ThreadPoolTest, DeviceCpuBlock) {
    const std::vector<uint32_t> cpus = {10, 11, 12, 13, 14, 15, 16, 17, 18};
    EXPECT_EQ(thread_binding::device_cpu_block(cpus, 0, 4), (std::vector<uint32_t>{10, 11}));
    EXPECT_EQ(thread_binding::device_cpu_block(cpus, 3, 4), (std::vector<uint32_t>{16, 17}));
    EXPECT_EQ(thread_binding::device_cpu_block({0, 1}, 3, 4), (std::vector<uint32_t>{1}));
}

// A host's PCI devices in sysfs: each is a directory with a numa_node file, and the Tenstorrent driver adds a
// tenstorrent directory to the devices it manages.
class FakePciDevices {
public:
    FakePciDevices() :
        dir_(
            std::filesystem::temp_directory_path() /
            ("tt_thread_pool_pci_" + std::to_string(getpid()) + "_" + std::to_string(next_id_++))) {
        std::filesystem::create_directories(dir_);
    }
    ~FakePciDevices() {
        std::error_code error;
        std::filesystem::remove_all(dir_, error);
    }
    FakePciDevices(const FakePciDevices&) = delete;
    FakePciDevices& operator=(const FakePciDevices&) = delete;

    void add(const std::string& address, int numa_node, bool tenstorrent = true) {
        std::filesystem::create_directories(dir_ / address);
        std::ofstream(dir_ / address / "numa_node") << numa_node << "\n";
        if (tenstorrent) {
            std::filesystem::create_directories(dir_ / address / "tenstorrent");
        }
    }
    const std::filesystem::path& dir() const { return dir_; }

private:
    static inline int next_id_ = 0;
    std::filesystem::path dir_;
};

// Only devices the Tenstorrent driver manages count, and a one-node host's unknown nodes become node 0.
TEST(ThreadPoolTest, HostPcieDevicesFromSysfs) {
    FakePciDevices pci;
    pci.add("0000:01:00.0", 0);
    pci.add("0000:02:00.0", -1);
    pci.add("0000:03:00.0", 0, /*tenstorrent=*/false);
    EXPECT_EQ(
        thread_binding::host_pcie_device_numa_nodes(pci.dir(), /*one_numa_node=*/false),
        (std::map<std::string, int>{{"0000:01:00.0", 0}, {"0000:02:00.0", -1}}));
    EXPECT_EQ(
        thread_binding::host_pcie_device_numa_nodes(pci.dir(), /*one_numa_node=*/true),
        (std::map<std::string, int>{{"0000:01:00.0", 0}, {"0000:02:00.0", 0}}));
}

// Two processes on one host, each with a read and a write pool over only its own two devices, as MPI ranks under
// TT_VISIBLE_DEVICES or in containers that map only their own devices: every worker of every pool lands on its own
// CPU, in its device's block on the device's node. Each process builds its slots from the host's sysfs, which lists
// every device whichever ones the process may open.
TEST(ThreadPoolTest, DeviceBlocksKeepProcessesApart) {
    const std::vector<std::vector<uint32_t>> node_cpus = {{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}};
    FakePciDevices pci;
    pci.add("0000:01:00.0", 0);
    pci.add("0000:41:00.0", 0);
    pci.add("0000:81:00.0", 1);
    pci.add("0000:c1:00.0", 1);
    std::vector<uint32_t> all;
    for (const std::vector<std::string>& process_devices :
         {std::vector<std::string>{"0000:01:00.0", "0000:81:00.0"},
          std::vector<std::string>{"0000:41:00.0", "0000:c1:00.0"}}) {
        const auto slots = thread_binding::device_slots(thread_binding::host_pcie_device_numa_nodes(pci.dir(), false));
        // Each process counts only its own workers, as cpu_placement() does.
        std::unordered_map<uint32_t, uint32_t> workers_per_cpu;
        for (int pool_index = 0; pool_index < 2; pool_index++) {
            std::vector<uint32_t> pool;
            for (const std::string& device : process_devices) {
                const auto& slot = slots.at(device);
                const auto block =
                    thread_binding::device_cpu_block(node_cpus[slot.numa_node], slot.slot, slot.num_slots);
                size_t next = 0;
                const uint32_t cpu = thread_binding::pick_cpu(block, pool, workers_per_cpu, next);
                EXPECT_NE(std::find(block.begin(), block.end(), cpu), block.end()) << "device " << device;
                pool.push_back(cpu);
            }
            all.insert(all.end(), pool.begin(), pool.end());
        }
    }
    EXPECT_EQ(all.size(), 8);
    EXPECT_EQ(distinct(all), 8);
}

TEST(ThreadPoolTest, ParallelForOneWorkerRunsOnCaller) {
    auto thread_pool = create_device_bound_thread_pool(DEFAULT_CONTEXT_ID, 2);
    const auto caller_id = std::this_thread::get_id();
    for (const std::vector<uint32_t>& device_ids : {std::vector<uint32_t>{1}, std::vector<uint32_t>{0, 0, 0}}) {
        std::vector<size_t> calls;
        thread_pool->parallel_for(device_ids, [&calls, caller_id](size_t call) {
            EXPECT_EQ(std::this_thread::get_id(), caller_id);
            calls.push_back(call);
        });
        EXPECT_EQ(calls.size(), device_ids.size());
        EXPECT_TRUE(std::is_sorted(calls.begin(), calls.end()));
    }
    std::vector<uint32_t> device_ids = {0, 0, 0};
    std::vector<size_t> calls;
    EXPECT_THROW(
        thread_pool->parallel_for(
            device_ids,
            [&calls](size_t call) {
                calls.push_back(call);
                TT_THROW("Failed");
            }),
        std::exception);
    EXPECT_EQ(calls, (std::vector<size_t>{0, 1, 2}));
}

// Calls for the same device never overlap and run in index order.
TEST(ThreadPoolTest, ParallelForSameDeviceInOrder) {
    auto thread_pool = create_pool_per_device();
    auto device_ids = one_call_per_device(4);
    uint32_t num_devices = device_ids.size() / 4;
    std::vector<std::atomic<bool>> busy(num_devices);
    std::vector<int64_t> last_call(num_devices);
    std::atomic<uint32_t> violations = 0;
    for (uint32_t iter = 0; iter < 1000; iter++) {
        std::fill(last_call.begin(), last_call.end(), -1);
        thread_pool->parallel_for(device_ids, [&](size_t call) {
            uint32_t device = device_ids[call];
            if (busy[device].exchange(true) || last_call[device] >= static_cast<int64_t>(call)) {
                violations++;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(10));
            last_call[device] = static_cast<int64_t>(call);
            busy[device] = false;
        });
    }
    EXPECT_EQ(violations.load(), 0u);
}

TEST(ThreadPoolTest, ParallelForException) {
    auto thread_pool = create_pool_per_device();
    auto device_ids = one_call_per_device(2);
    std::atomic<uint32_t> runs = 0;
    EXPECT_THROW(
        thread_pool->parallel_for(
            device_ids,
            [&runs](size_t call) {
                runs++;
                if (call == 1) {
                    TT_THROW("Failed");
                }
            }),
        std::exception);
    // The other calls still ran, and the pool is usable afterwards.
    EXPECT_EQ(runs.load(), device_ids.size());
    thread_pool->parallel_for(device_ids, [](size_t) {});
}

// An unknown device id throws before any call runs, and the pool stays usable.
TEST(ThreadPoolTest, ParallelForUnknownDevice) {
    auto thread_pool = create_pool_per_device();
    std::atomic<uint32_t> runs = 0;
    std::vector<uint32_t> unknown = {0, std::numeric_limits<uint32_t>::max()};
    EXPECT_THROW(thread_pool->parallel_for(unknown, [&runs](size_t) { runs++; }), std::out_of_range);
    EXPECT_EQ(runs.load(), 0u);
    auto device_ids = one_call_per_device(1);
    thread_pool->parallel_for(device_ids, [&runs](size_t) { runs++; });
    EXPECT_EQ(runs.load(), device_ids.size());
}

TEST(ThreadPoolTest, ParallelForEmpty) {
    auto thread_pool = create_pool_per_device();
    thread_pool->parallel_for({}, [](size_t) { FAIL(); });
}

// parallel_for waits only for its own calls, and tasks from enqueue() are still joined by wait().
TEST(ThreadPoolTest, ParallelForWithEnqueue) {
    auto thread_pool = create_pool_per_device();
    auto device_ids = one_call_per_device(1);
    std::atomic<uint32_t> enqueued_runs = 0, parallel_runs = 0;
    for (uint32_t iter = 0; iter < 1000; iter++) {
        thread_pool->enqueue([&enqueued_runs] { enqueued_runs++; }, iter % device_ids.size());
        thread_pool->parallel_for(device_ids, [&parallel_runs](size_t) { parallel_runs++; });
        EXPECT_EQ(parallel_runs.load(), (iter + 1) * device_ids.size());
    }
    thread_pool->wait();
    EXPECT_EQ(enqueued_runs.load(), 1000u);
}

// Several threads fanning out on one pool at once: every call of every fan-out still runs exactly once.
TEST(ThreadPoolTest, ParallelForConcurrentCallers) {
    auto thread_pool = create_pool_per_device();
    auto device_ids = one_call_per_device(2);
    constexpr uint32_t NUM_CALLERS = 4;
    constexpr uint32_t NUM_FAN_OUTS = 2000;
    std::vector<std::vector<std::atomic<uint32_t>>> runs;
    runs.reserve(NUM_CALLERS);
    for (uint32_t caller = 0; caller < NUM_CALLERS; caller++) {
        runs.emplace_back(device_ids.size());
    }
    std::vector<std::thread> callers;
    callers.reserve(NUM_CALLERS);
    for (uint32_t caller = 0; caller < NUM_CALLERS; caller++) {
        callers.emplace_back([&, caller] {
            for (uint32_t iter = 0; iter < NUM_FAN_OUTS; iter++) {
                thread_pool->parallel_for(device_ids, [&runs, caller](size_t call) { runs[caller][call]++; });
            }
        });
    }
    for (auto& caller : callers) {
        caller.join();
    }
    for (const auto& caller_runs : runs) {
        for (const auto& count : caller_runs) {
            EXPECT_EQ(count.load(), NUM_FAN_OUTS);
        }
    }
}

// Back-to-back fan-outs over different device lists of the same length each follow their own list: calls for one
// device never overlap and run in index order.
TEST(ThreadPoolTest, ParallelForChangingDevices) {
    auto thread_pool = create_pool_per_device();
    const auto forward = one_call_per_device(2);
    const std::vector<uint32_t> backward(forward.rbegin(), forward.rend());
    const std::vector<uint32_t> first_device(forward.size(), 0);
    const std::array<const std::vector<uint32_t>*, 3> device_lists = {&forward, &backward, &first_device};
    uint32_t num_devices = forward.size() / 2;
    std::vector<std::atomic<bool>> busy(num_devices);
    std::atomic<uint32_t> violations = 0;
    std::atomic<uint32_t> runs = 0;
    constexpr uint32_t NUM_FAN_OUTS = 3000;
    for (uint32_t iter = 0; iter < NUM_FAN_OUTS; iter++) {
        const auto& device_ids = *device_lists[iter % device_lists.size()];
        std::vector<int64_t> last_call(num_devices, -1);
        thread_pool->parallel_for(device_ids, [&](size_t call) {
            uint32_t device = device_ids[call];
            if (busy[device].exchange(true) || last_call[device] >= static_cast<int64_t>(call)) {
                violations++;
            }
            last_call[device] = static_cast<int64_t>(call);
            runs++;
            busy[device] = false;
        });
    }
    EXPECT_EQ(violations.load(), 0u);
    EXPECT_EQ(runs.load(), NUM_FAN_OUTS * forward.size());
}

// parallel_for nested in its own callbacks, deeper than the pool keeps jobs for, still runs every call.
TEST(ThreadPoolTest, ParallelForNested) {
    auto thread_pool = create_device_bound_thread_pool(DEFAULT_CONTEXT_ID, 2);
    const std::vector<uint32_t> device_ids = {0, 1};
    constexpr uint32_t DEPTH = 8;
    std::atomic<uint32_t> leaves = 0;
    std::function<void(uint32_t)> nest = [&](uint32_t depth) {
        if (depth == 0) {
            leaves++;
            return;
        }
        thread_pool->parallel_for(device_ids, [&nest, depth](size_t) { nest(depth - 1); });
    };
    nest(DEPTH);
    EXPECT_EQ(leaves.load(), 1u << DEPTH);
}

// AfterFanOut::Park on every path (nothing to run, one participant, a full fan-out) still runs every call, and later
// fan-outs run as before.
TEST(ThreadPoolTest, ParallelForParkAfter) {
    auto thread_pool = create_pool_per_device();
    const auto device_ids = one_call_per_device(2);
    const std::vector<uint32_t> one_device(4, 0);
    std::atomic<uint32_t> runs = 0;
    for (uint32_t iter = 0; iter < 200; iter++) {
        thread_pool->parallel_for({}, [&runs](size_t) { runs++; }, ThreadPool::AfterFanOut::Park);
        thread_pool->parallel_for(one_device, [&runs](size_t) { runs++; }, ThreadPool::AfterFanOut::Park);
        thread_pool->parallel_for(device_ids, [&runs](size_t) { runs++; }, ThreadPool::AfterFanOut::Park);
        thread_pool->parallel_for(device_ids, [&runs](size_t) { runs++; });
    }
    EXPECT_EQ(runs.load(), 200 * (one_device.size() + 2 * device_ids.size()));
}

// Destroying the pool right after a fan-out, while workers may still hold the job, is safe.
TEST(ThreadPoolTest, ParallelForThenDestroy) {
    auto device_ids = one_call_per_device(1);
    for (uint32_t iter = 0; iter < 50; iter++) {
        auto thread_pool = create_pool_per_device();
        std::atomic<uint32_t> runs = 0;
        thread_pool->parallel_for(device_ids, [&runs](size_t) { runs++; });
        EXPECT_EQ(runs.load(), device_ids.size());
    }
}

TEST(ThreadPoolTest, ParallelForPassThrough) {
    auto thread_pool = create_passthrough_thread_pool(DEFAULT_CONTEXT_ID);
    std::vector<uint32_t> device_ids = {0, 0, 0};
    std::vector<size_t> calls;
    thread_pool->parallel_for(device_ids, [&calls](size_t call) { calls.push_back(call); });
    EXPECT_EQ(calls, (std::vector<size_t>{0, 1, 2}));
    // Like the other pools, runs every call before rethrowing the first exception.
    calls.clear();
    EXPECT_THROW(
        thread_pool->parallel_for(
            device_ids,
            [&calls](size_t call) {
                calls.push_back(call);
                TT_THROW("Failed");
            }),
        std::exception);
    EXPECT_EQ(calls, (std::vector<size_t>{0, 1, 2}));
}

// Owned by a job's capture; counts its own destruction so a test can check the job was destroyed exactly once.
class DestructionCounter {
public:
    explicit DestructionCounter(std::atomic<uint32_t>& destroyed) : destroyed_(destroyed) {}
    DestructionCounter(const DestructionCounter&) = delete;
    DestructionCounter& operator=(const DestructionCounter&) = delete;
    DestructionCounter(DestructionCounter&&) = delete;
    DestructionCounter& operator=(DestructionCounter&&) = delete;
    ~DestructionCounter() { destroyed_++; }

private:
    std::atomic<uint32_t>& destroyed_;
};

struct MoveOnlyJob {
    std::unique_ptr<int> owned;
    void operator()() {}
};
static_assert(!std::is_copy_constructible_v<MoveOnlyJob>);

// Compiles only if MeshDevice's forwarder takes move-only jobs; it needs a device to run, so it is never called.
[[maybe_unused]] void enqueue_move_only_job(MeshDevice& mesh_device) {
    mesh_device.enqueue_to_thread_pool(MoveOnlyJob{});
}

// Jobs are run once and never copied, so both pools take move-only jobs, and destroy each one once.
TEST(ThreadPoolTest, EnqueueMoveOnlyJobs) {
    constexpr uint32_t num_jobs = 64;
    std::vector<std::shared_ptr<ThreadPool>> pools = {
        create_pool_per_device(), create_passthrough_thread_pool(DEFAULT_CONTEXT_ID)};
    for (auto& thread_pool : pools) {
        std::atomic<uint32_t> runs = 0;
        std::atomic<uint32_t> destroyed = 0;
        for (uint32_t job = 0; job < num_jobs; job++) {
            thread_pool->enqueue([&runs, owned = std::make_unique<DestructionCounter>(destroyed)]() { runs++; });
        }
        thread_pool->wait();
        EXPECT_EQ(runs.load(), num_jobs);
        // A worker destroys a job before reporting it done.
        EXPECT_EQ(destroyed.load(), num_jobs);
    }
}

TEST(ThreadPoolTest, ParallelForMoveOnlyFunction) {
    auto device_ids = one_call_per_device(2);
    std::vector<std::shared_ptr<ThreadPool>> pools = {
        create_pool_per_device(), create_passthrough_thread_pool(DEFAULT_CONTEXT_ID)};
    for (auto& thread_pool : pools) {
        std::atomic<uint32_t> runs = 0;
        std::atomic<uint32_t> destroyed = 0;
        thread_pool->parallel_for(
            device_ids, [&runs, owned = std::make_unique<DestructionCounter>(destroyed)](size_t) { runs++; });
        EXPECT_EQ(runs.load(), device_ids.size());
        EXPECT_EQ(destroyed.load(), 1u);
    }
}

}  // namespace

}  // namespace tt::tt_metal::distributed::test
