// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <sys/resource.h>
#include <numa.h>
#include <fmt/format.h>
#include <tt-umd/pcie/pci_device.hpp>
#include "impl/device/device_impl.hpp"
#include <tt_stl/indestructible.hpp>
#include <tt_stl/small_vector.hpp>
#include <tt_stl/tt_pause.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/context/context_types.hpp"
#include "impl/threading/thread_pool.hpp"
#include "impl/threading/thread_binding.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

namespace tt::tt_metal {

namespace thread_binding {

// CPUs the process may run on: the main thread's affinity mask (what taskset or a cpuset sets for the process), read
// with a dynamically sized set. Empty if it cannot be read. Callers snapshot it on first use.
std::vector<uint32_t> get_allowed_cpus() {
    constexpr long max_cpus = 1L << 16;
    const long configured = sysconf(_SC_NPROCESSORS_CONF);
    for (long n = std::min(std::max<long>(configured, CPU_SETSIZE), max_cpus);; n = std::min(n * 2, max_cpus)) {
        cpu_set_t* set = CPU_ALLOC(n);
        if (set == nullptr) {
            return {};
        }
        const size_t size = CPU_ALLOC_SIZE(n);
        CPU_ZERO_S(size, set);
        if (sched_getaffinity(getpid(), size, set) == 0) {
            std::vector<uint32_t> cpus;
            for (long cpu = 0; cpu < n; ++cpu) {
                if (CPU_ISSET_S(cpu, size, set)) {
                    cpus.push_back(static_cast<uint32_t>(cpu));
                }
            }
            CPU_FREE(set);
            return cpus;
        }
        const int err = errno;
        CPU_FREE(set);
        if (err != EINVAL || n == max_cpus) {
            return {};
        }
    }
}

// CPUs per NUMA node that worker threads may be pinned to, limited to the process's allowed CPUs so a process kept off
// some CPUs (e.g. ones another process busy-polls) keeps its workers off them too. A node with no allowed CPU gets all
// allowed CPUs; only if none can be determined does a node keep all of its own. A narrow binding (e.g. an MPI rank on
// one core) therefore puts all of that process's workers on those few CPUs; reserve_cpu_for_physical_device warns.
std::unordered_map<int, std::vector<uint32_t>> get_cpu_cores_per_numa_node(const std::vector<uint32_t>& allowed) {
    std::unordered_map<int, std::vector<uint32_t>> cpu_cores_per_numa_node = {};
    if (numa_available() == -1) {
        return cpu_cores_per_numa_node;
    }
    const std::unordered_set<uint32_t> allowed_set(allowed.begin(), allowed.end());
    std::unordered_map<int, std::vector<uint32_t>> all_cores = {};
    for (int cpu = 0; cpu < numa_num_configured_cpus(); ++cpu) {
        int node = numa_node_of_cpu(cpu);
        all_cores[node].push_back(cpu);
        if (allowed_set.contains(cpu)) {
            cpu_cores_per_numa_node[node].push_back(cpu);
        }
    }
    for (auto& [node, cores] : all_cores) {
        auto& chosen = cpu_cores_per_numa_node[node];
        if (!chosen.empty()) {
            continue;
        }
        if (allowed.empty()) {
            chosen = std::move(cores);
        } else {
            chosen = allowed;
        }
    }
    return cpu_cores_per_numa_node;
}

// NUMA nodes whose online CPUs the process may all run on. Only on those may a device take its block of the node's
// CPUs: a process held to part of a node picks among the CPUs it has instead.
std::unordered_set<int> fully_allowed_numa_nodes(const std::vector<uint32_t>& allowed) {
    std::unordered_set<int> nodes;
    if (numa_available() == -1) {
        return nodes;
    }
    const std::unordered_set<uint32_t> allowed_set(allowed.begin(), allowed.end());
    // A node's online CPUs: an offline one (SMT off, a CPU taken offline) is in no affinity mask.
    bitmask* node_cpus = numa_allocate_cpumask();
    for (int node = 0; node <= numa_max_node(); ++node) {
        if (numa_node_to_cpus(node, node_cpus) != 0) {
            continue;
        }
        bool any = false;
        bool all = true;
        for (unsigned cpu = 0; cpu < node_cpus->size; ++cpu) {
            if (numa_bitmask_isbitset(node_cpus, cpu)) {
                any = true;
                all = all && (allowed.empty() || allowed_set.contains(cpu));
            }
        }
        if (any && all) {
            nodes.insert(node);
        }
    }
    numa_free_cpumask(node_cpus);
    return nodes;
}

std::map<std::string, int> host_pcie_device_numa_nodes(
    const std::filesystem::path& pci_devices_dir, bool one_numa_node) {
    std::map<std::string, int> nodes;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(pci_devices_dir, error)) {
        // The Tenstorrent driver adds a tenstorrent directory to each device it manages.
        if (!std::filesystem::is_directory(entry.path() / "tenstorrent", error)) {
            continue;
        }
        int node = -1;
        std::ifstream file(entry.path() / "numa_node");
        if (!(file >> node)) {
            node = -1;
        }
        nodes[entry.path().filename().string()] = (node < 0 && one_numa_node) ? 0 : node;
    }
    return nodes;
}

// The PCIe address of the device at /dev/tenstorrent/<pcie_device>, or nothing if it cannot be read.
std::optional<std::string> pcie_device_address(int pcie_device) {
    try {
        return tt::umd::PCIDevice::read_device_info(fmt::format("/dev/tenstorrent/{}", pcie_device)).pci_bdf;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::unordered_map<std::string, DeviceSlot> device_slots(const std::map<std::string, int>& numa_node_per_pcie_device) {
    std::unordered_map<int, size_t> devices_per_node;
    for (const auto& [device, node] : numa_node_per_pcie_device) {
        if (node >= 0) {
            devices_per_node[node]++;
        }
    }
    std::unordered_map<std::string, DeviceSlot> slots;
    std::unordered_map<int, size_t> next_slot;
    for (const auto& [device, node] : numa_node_per_pcie_device) {
        if (node >= 0) {
            slots[device] = {.numa_node = node, .slot = next_slot[node]++, .num_slots = devices_per_node[node]};
        }
    }
    return slots;
}

std::vector<uint32_t> device_cpu_block(const std::vector<uint32_t>& node_cpus, size_t slot, size_t num_slots) {
    const size_t width = node_cpus.size() / num_slots;
    if (width == 0) {
        return {node_cpus[slot % node_cpus.size()]};
    }
    const auto begin = node_cpus.begin() + static_cast<std::ptrdiff_t>(slot * width);
    return {begin, begin + static_cast<std::ptrdiff_t>(width)};
}

// Worker placement shared by all pools. Indestructible: pools may be destroyed during static destruction.
struct CpuPlacement {
    std::mutex mutex;
    std::unordered_map<int, size_t> next_cpu_per_numa_node;
    // Live workers per CPU: nodes with no allowed CPU share the allowed list, so picks prefer the least-used.
    std::unordered_map<uint32_t, uint32_t> workers_per_cpu;
};

CpuPlacement& cpu_placement() {
    static ttsl::Indestructible<CpuPlacement> placement;
    return placement.get();
}

uint32_t pick_cpu(
    const std::vector<uint32_t>& node_cpus,
    const std::vector<uint32_t>& pool_cpus,
    std::unordered_map<uint32_t, uint32_t>& workers_per_cpu,
    size_t& next) {
    // CPUs outside the pool first, so its workers keep their spin window; then the least-used.
    const auto rank = [&](uint32_t cpu) {
        return std::pair{std::find(pool_cpus.begin(), pool_cpus.end(), cpu) != pool_cpus.end(), workers_per_cpu[cpu]};
    };
    auto best = rank(node_cpus.front());
    for (const uint32_t cpu : node_cpus) {
        best = std::min(best, rank(cpu));
    }
    for (size_t i = 0;; i++) {
        const size_t index = (next + i) % node_cpus.size();
        const uint32_t cpu = node_cpus[index];
        if (rank(cpu) == best) {
            next = index + 1;
            workers_per_cpu[cpu]++;
            return cpu;
        }
    }
}

void release_cpus(
    const std::vector<uint32_t>& cpus,
    std::unordered_map<uint32_t, uint32_t>& workers_per_cpu,
    std::unordered_map<int, size_t>& next_per_node) {
    for (const uint32_t cpu : cpus) {
        workers_per_cpu[cpu]--;
    }
    if (std::all_of(
            workers_per_cpu.begin(), workers_per_cpu.end(), [](const auto& entry) { return entry.second == 0; })) {
        next_per_node.clear();
    }
}

// Picks a CPU for the pool's next worker and counts it as taken; pool_cpus: the CPUs the pool holds so far.
// Sets affinity to the CPUs the worker may run on: the device's whole block when it has one, else the picked CPU.
// A worker with no device, as in a pool sized by thread count, takes the least-used allowed CPU.
uint32_t reserve_cpu_for_physical_device(
    ContextId context_id,
    std::optional<uint32_t> physical_device_id,
    const std::vector<uint32_t>& pool_cpus,
    std::vector<uint32_t>& affinity) {
    auto& placement = cpu_placement();
    const std::lock_guard<std::mutex> lock(placement.mutex);
    // One snapshot of the allowed CPUs, taken on first use, feeds both the NUMA map and the fallback.
    static const std::vector<uint32_t> allowed_cpus = get_allowed_cpus();
    static std::unordered_map<int, std::vector<uint32_t>> cpu_cores_per_numa_node =
        get_cpu_cores_per_numa_node(allowed_cpus);
    static std::once_flag narrow_warning;
    const uint32_t num_devices = MetalContext::instance(context_id).get_cluster().number_of_devices();
    if (!allowed_cpus.empty() && allowed_cpus.size() < num_devices) {
        std::call_once(narrow_warning, [&] {
            log_warning(
                tt::LogMetal,
                "The process may run on {} CPUs, fewer than the cluster's {} devices: device worker threads may "
                "share CPUs. Widen the CPU binding (taskset, MPI --bind-to) for full host throughput.",
                allowed_cpus.size(),
                num_devices);
        });
    }
    auto& workers_per_cpu = placement.workers_per_cpu;
    static const std::unordered_set<int> whole_nodes = fully_allowed_numa_nodes(allowed_cpus);
    // The device's NUMA node and its slot among the host's devices there, from the PCIe device that reaches it.
    // Unknown (-1) off silicon, for a device the cluster does not have, or where sysfs has no node.
    int numa_node = -1;
    std::optional<DeviceSlot> slot;
    auto& cluster = MetalContext::instance(context_id).get_cluster();
    if (physical_device_id && *physical_device_id < cluster.number_of_devices() &&
        cluster.get_target_device_type() == tt::TargetDevice::Silicon &&
        !MetalContext::instance(context_id).rtoptions().get_simulator_enabled()) {
        static const std::unordered_map<std::string, DeviceSlot> host_slots = device_slots(
            host_pcie_device_numa_nodes("/sys/bus/pci/devices", numa_available() != -1 && numa_max_node() == 0));
        // Guarded by placement.mutex.
        static std::unordered_map<int, std::optional<std::string>> addresses;
        const auto& pcie_devices = cluster.get_chips_with_mmio();
        const auto pcie = pcie_devices.find(cluster.get_associated_mmio_device(*physical_device_id));
        if (pcie != pcie_devices.end()) {
            const int pcie_device = static_cast<int>(pcie->second);
            auto [address, inserted] = addresses.try_emplace(pcie_device);
            if (inserted) {
                address->second = pcie_device_address(pcie_device);
            }
            if (address->second) {
                if (const auto it = host_slots.find(*address->second); it != host_slots.end()) {
                    numa_node = it->second.numa_node;
                    slot = it->second;
                }
            }
        }
    }
    if (slot && whole_nodes.contains(numa_node) && cpu_cores_per_numa_node.contains(numa_node)) {
        // Every process on the host sees the same device order, so each device's workers stay in its own block
        // whichever process opens it. The block is small, so its ties need no round robin. The worker may run on any
        // CPU of its block, so another process keeping one of them busy does not stall it.
        size_t next_in_block = 0;
        affinity = device_cpu_block(cpu_cores_per_numa_node[numa_node], slot->slot, slot->num_slots);
        static std::once_flag block_info;
        std::call_once(block_info, [&] {
            log_info(
                tt::LogMetal,
                "Device worker threads keep to their own device's block of {} CPUs on NUMA node {}.",
                affinity.size(),
                numa_node);
        });
        return pick_cpu(affinity, pool_cpus, workers_per_cpu, next_in_block);
    }
    if (slot) {
        static std::once_flag fallback_info;
        std::call_once(fallback_info, [&] {
            log_info(
                tt::LogMetal,
                "The process may run on only part of NUMA node {}, so device worker threads do not keep to "
                "per-device CPU blocks and may share CPUs with other processes' workers.",
                numa_node);
        });
    }
    uint32_t cpu = 0;
    if (cpu_cores_per_numa_node.contains(numa_node)) {
        cpu = pick_cpu(
            cpu_cores_per_numa_node[numa_node],
            pool_cpus,
            workers_per_cpu,
            placement.next_cpu_per_numa_node[numa_node]);
    } else if (!allowed_cpus.empty()) {
        cpu = pick_cpu(allowed_cpus, pool_cpus, workers_per_cpu, placement.next_cpu_per_numa_node[-1]);
    } else {
        uint32_t num_threads = std::thread::hardware_concurrency();
        TT_FATAL(num_threads, "Could not detect the number of CPU cores on host.");
        cpu = physical_device_id.value_or(pool_cpus.size()) % num_threads;
        workers_per_cpu[cpu]++;
    }
    affinity = {cpu};
    return cpu;
}

// A pool's worker CPUs, counted as taken in cpu_placement() until the pool is destroyed.
struct CpuReservation {
    std::vector<uint32_t> cpus;
    // The CPUs each worker may run on.
    std::vector<std::vector<uint32_t>> affinities;

    CpuReservation() = default;
    CpuReservation(const CpuReservation&) = delete;
    CpuReservation& operator=(const CpuReservation&) = delete;
    CpuReservation(CpuReservation&&) = delete;
    CpuReservation& operator=(CpuReservation&&) = delete;
    ~CpuReservation() {
        auto& placement = cpu_placement();
        const std::lock_guard<std::mutex> lock(placement.mutex);
        release_cpus(cpus, placement.workers_per_cpu, placement.next_cpu_per_numa_node);
    }
};

void bind_memory_to_numa_node(void* base, size_t bytes, int numa_node) {
    if (base == nullptr || bytes == 0 || numa_node < 0 || numa_available() == -1) {
        return;
    }
    if (numa_node > numa_max_node()) {
        return;
    }
    numa_tonode_memory(base, bytes, numa_node);
}

void set_worker_affinity(std::thread& worker, const std::vector<uint32_t>& cpus) {
    if (cpus.empty()) {
        return;
    }
    // Sized for the highest CPU, so CPUs beyond CPU_SETSIZE work too.
    const uint32_t max_cpu = *std::max_element(cpus.begin(), cpus.end());
    cpu_set_t* cpuset = CPU_ALLOC(max_cpu + 1);
    if (cpuset == nullptr) {
        log_warning(tt::LogMetal, "Unable to bind worker thread to CPU {}: out of memory", max_cpu);
        return;
    }
    const size_t size = CPU_ALLOC_SIZE(max_cpu + 1);
    CPU_ZERO_S(size, cpuset);
    for (const uint32_t cpu : cpus) {
        CPU_SET_S(cpu, size, cpuset);
    }
    int rc = pthread_setaffinity_np(worker.native_handle(), size, cpuset);
    CPU_FREE(cpuset);
    if (rc) {
        log_warning(
            tt::LogMetal,
            "Unable to bind worker thread to CPU Core. May see performance degradation. Error Code: {}",
            rc);
    }
}

void set_process_priority(int requested_priority) {
    // Get priority for calling process
    int process_priority = getpriority(PRIO_PROCESS, 0);
    log_debug(tt::LogMetal, "Initial Process Priority: {}", process_priority);
    if (process_priority == requested_priority) {
        return;
    }
    // Set priority for calling process to user specified value
    int rc = setpriority(PRIO_PROCESS, 0, requested_priority);
    if (rc) {
        log_warning(tt::LogMetal, "Unable to set process priority to {}, error code: {}", requested_priority, rc);
    }
}

}  // namespace thread_binding

void bind_memory_to_numa_node(void* base, size_t bytes, int numa_node) {
    thread_binding::bind_memory_to_numa_node(base, bytes, numa_node);
}

namespace threading_primitives {

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && std::atomic<uint32_t>::is_always_lock_free);

// Used instead of std::atomic::wait/notify: libstdc++ tracks waiters in a 16-slot process-wide table, so
// notify enters the kernel whenever any thread is parked on an address in the same slot.
void futex_wait(std::atomic<uint32_t>& word, uint32_t expected) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}

void futex_wake_one(std::atomic<uint32_t>& word) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

void futex_wake_all(std::atomic<uint32_t>& word) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

// Spins like std::atomic::wait before it parks (after 100 polls), so that callers can park on their own futex.
template <typename Ready>
bool spin_until(Ready ready) {
    constexpr uint32_t POLLS = 100, PAUSES = 12, YIELDS = 4;
    for (uint32_t i = 0; i < POLLS; i++) {
        if (ready()) {
            return true;
        }
    }
    for (uint32_t i = 0; i < PAUSES + YIELDS; i++) {
        if (ready()) {
            return true;
        }
        i < PAUSES ? ttsl::pause() : static_cast<void>(sched_yield());
    }
    return false;
}

// Polls for up to `window`. The pauses between polls leave most of the core to its SMT sibling, which often runs
// the thread the poll is waiting for.
template <typename Ready>
bool spin_paced_for(std::chrono::nanoseconds window, Ready ready) {
    constexpr uint32_t POLLS_PER_CLOCK_READ = 32, PAUSES_PER_POLL = 8;
    const auto deadline = std::chrono::steady_clock::now() + window;
    do {
        for (uint32_t i = 0; i < POLLS_PER_CLOCK_READ; i++) {
            if (ready()) {
                return true;
            }
            for (uint32_t pause = 0; pause < PAUSES_PER_POLL; pause++) {
                ttsl::pause();
            }
        }
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

// Tasks in flight across all workers of a pool, so that joining waits on one counter.
class Completion {
public:
    void add(int64_t n = 1) { pending_.fetch_add(n, std::memory_order_relaxed); }

    bool finished() const { return pending_.load(std::memory_order_acquire) == 0; }

    void done() {
        // A worker wakes the joining threads only if one is parked, and only when the count reaches zero.
        if (pending_.fetch_sub(1, std::memory_order_seq_cst) == 1 && parked_.load(std::memory_order_seq_cst) != 0) {
            generation_.fetch_add(1, std::memory_order_release);
            futex_wake_all(generation_);
        }
    }

    void wait() {
        // Longer than a fan-out to parked workers takes to drain, so the joining thread rarely parks.
        constexpr auto JOIN_SPIN = std::chrono::microseconds(50);
        const auto deadline = std::chrono::steady_clock::now() + JOIN_SPIN;
        while (pending_.load(std::memory_order_acquire) != 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            ttsl::pause();
        }
        if (pending_.load(std::memory_order_acquire) == 0) {
            return;
        }
        // seq_cst pairs with done(): either done() sees the waiter registered, or the waiter sees zero.
        parked_.fetch_add(1, std::memory_order_seq_cst);
        while (true) {
            // A wake after this load changes the generation, so futex_wait returns at once.
            const uint32_t generation = generation_.load(std::memory_order_acquire);
            if (pending_.load(std::memory_order_seq_cst) == 0) {
                break;
            }
            futex_wait(generation_, generation);
        }
        parked_.fetch_sub(1, std::memory_order_relaxed);
    }

private:
    alignas(64) std::atomic<int64_t> pending_ = 0;
    // Joining threads past the spin, and the futex word they park on.
    alignas(64) std::atomic<uint32_t> parked_ = 0;
    std::atomic<uint32_t> generation_ = 0;
};

// Single-producer, single-consumer ring of tasks.
class TaskQueue {
public:
    // Producer. Stalls while the ring is full.
    void push(ttsl::move_only_function<void()>&& task) {
        const uint64_t tail = tail_.load(std::memory_order_relaxed);
        if (tail - head_.load(std::memory_order_acquire) == CAPACITY) {
            ttsl::nice_spin_until([&] { return tail - head_.load(std::memory_order_acquire) < CAPACITY; });
        }
        slots_[tail % CAPACITY] = std::move(task);
        // seq_cst pairs with the worker's check before it parks (NumaAwareExecutor::wait_for_work).
        tail_.store(tail + 1, std::memory_order_seq_cst);
    }

    // Consumer.
    bool empty() const { return head_.load(std::memory_order_relaxed) == tail_.load(std::memory_order_seq_cst); }

    // Consumer. The queue must not be empty.
    ttsl::move_only_function<void()> pop() {
        const uint64_t head = head_.load(std::memory_order_relaxed);
        auto task = std::move(slots_[head % CAPACITY]);
        slots_[head % CAPACITY] = nullptr;
        head_.store(head + 1, std::memory_order_release);
        return task;
    }

private:
    static constexpr uint64_t CAPACITY = 65536;
    std::array<ttsl::move_only_function<void()>, CAPACITY> slots_;
    alignas(64) std::atomic<uint64_t> head_ = 0;
    alignas(64) std::atomic<uint64_t> tail_ = 0;
};

class ParallelJob;

// NUMA + CPU Affinity aware executor, used by custom thread-pool implementations.
// Contains:
//  1. A TaskQueue where tasks can be submitted by the user, to be asynchronously executed
//  2. A worker thread to asynchronously execute tasks
//  3. Primitives to synchronize the application and worker thread
// Usage:
// This executor should only be used to asynchronously process tasks for a specific TT-Device
// (specified through the physical_device_id constructor argument).
// The executor is NUMA aware, i.e. it will bind its worker thread to a NUMA node that is "closest"
// to its physical device.
// If all physical devices are on the same NUMA node, CPU cores will be assigned to minimize contention
// across threads.
class NumaAwareExecutor {
public:
    NumaAwareExecutor(
        const std::vector<uint32_t>& cpus,
        Completion& completion,
        uint32_t index_in_pool,
        const std::atomic<uint64_t>& pool_published_job,
        const std::atomic<uint64_t>& pool_spin_window_closed_at,
        const std::unique_ptr<ParallelJob>* pool_jobs,
        std::chrono::nanoseconds spin_window) :
        completion_(completion),
        index_(index_in_pool),
        pool_published_job_(pool_published_job),
        pool_spin_window_closed_at_(pool_spin_window_closed_at),
        pool_jobs_(pool_jobs),
        spin_window_(spin_window) {
        // Set the priority for this process to 0 (niceness value in linux)
        thread_binding::set_process_priority(0);
        worker = std::thread([this]() { worker_loop(); });
        thread_binding::set_worker_affinity(worker, cpus);
    }

    // Delete copy and move operations as this class manages a thread and should not be copied or moved
    NumaAwareExecutor(const NumaAwareExecutor&) = delete;
    NumaAwareExecutor& operator=(const NumaAwareExecutor&) = delete;
    NumaAwareExecutor(NumaAwareExecutor&&) = delete;
    NumaAwareExecutor& operator=(NumaAwareExecutor&&) = delete;

    ~NumaAwareExecutor() { stop(); }

    // Joins the worker.
    void stop() {
        if (!worker.joinable()) {
            return;
        }
        shutdown_.store(true, std::memory_order_seq_cst);
        wake();
        worker.join();
    }

    void enqueue(ttsl::move_only_function<void()>&& f) {
        tasks_.push(std::move(f));
        wake();
    }

    void wake() noexcept {
        if (parked_.load(std::memory_order_seq_cst) != 0 && parked_.exchange(0, std::memory_order_seq_cst) != 0) {
            futex_wake_one(parked_);  // syscall only when parked
        }
    }

    uint32_t index() const { return index_; }

    // Published word of the job this worker holds, or 0 when it holds none.
    uint64_t held_job() const noexcept { return held_job_.load(std::memory_order_seq_cst); }

    // Returns the first exception thrown by a task since the last call, once the pool has joined.
    std::exception_ptr take_exception() { return std::exchange(stored_exception_, nullptr); }

private:
    void worker_loop();

    bool has_work() const {
        return !tasks_.empty() || pool_published_job_.load(std::memory_order_seq_cst) != last_seen_job_;
    }

    // A short spin (spin_until), then the pool's spin window (spin_paced_for) if it has one, so back-to-back work
    // is picked up without entering the kernel; then parks until a producer publishes work or the executor shuts down.
    void wait_for_work() {
        if (spin_until([this] { return has_work(); })) {
            return;
        }
        // A parallel_for with AfterFanOut::Park ends it for the workers whose last job is that one.
        auto window_closed = [this] {
            return pool_spin_window_closed_at_.load(std::memory_order_relaxed) == last_seen_job_;
        };
        if (spin_window_.count() > 0 && !window_closed() &&
            spin_paced_for(
                spin_window_,
                [&] { return has_work() || shutdown_.load(std::memory_order_relaxed) || window_closed(); }) &&
            !window_closed()) {
            return;
        }
        // seq_cst pairs with wake(): either the producer sees the worker parked, or the worker sees the work.
        parked_.store(1, std::memory_order_seq_cst);
        if (!has_work() && !shutdown_.load(std::memory_order_seq_cst)) {
            futex_wait(parked_, 1);
        }
        parked_.store(0, std::memory_order_relaxed);
    }

    TaskQueue tasks_;
    Completion& completion_;
    std::thread worker;
    alignas(64) std::atomic<uint32_t> parked_ = 0;
    std::atomic<bool> shutdown_ = false;
    alignas(64) const uint32_t index_;
    const std::atomic<uint64_t>& pool_published_job_;
    const std::atomic<uint64_t>& pool_spin_window_closed_at_;
    const std::unique_ptr<ParallelJob>* const pool_jobs_;
    const std::chrono::nanoseconds spin_window_;
    uint64_t last_seen_job_ = 0;
    // Written by this worker only, on a line of its own, so that taking part in a job is not an exchange on a line
    // every worker writes.
    alignas(64) std::atomic<uint64_t> held_job_ = 0;
    std::exception_ptr stored_exception_;
};

// State of one parallel_for call, reused from the pool's ring. Workers may still hold a job after its call returns,
// so each use is a generation and a job is reused only once nobody holds it.
class ParallelJob {
public:
    // Each worker that takes part wakes this many others before running its own calls, so that the caller
    // enters the kernel once per fan-out instead of once per worker.
    static constexpr size_t WAKE_FANOUT = 4;

    using Participants = ttsl::SmallVector<NumaAwareExecutor*, 32>;  // 32: one per Galaxy device

    static constexpr uint64_t pack(uint32_t generation, uint32_t slot_or_held) {
        return (static_cast<uint64_t>(generation) << GENERATION_SHIFT) | slot_or_held;
    }
    static constexpr uint32_t generation_of(uint64_t word) { return static_cast<uint32_t>(word >> GENERATION_SHIFT); }
    static constexpr uint32_t slot_of(uint64_t published) { return static_cast<uint32_t>(published & LOW_HALF); }

    // Sized for a pool of `capacity` workers; `slot` is the job's place in the pool's ring.
    ParallelJob(size_t capacity, uint32_t slot) :
        slot_(slot), claims_(capacity), participant_of_worker_(capacity, NO_INDEX) {}

    ParallelJob(const ParallelJob&) = delete;
    ParallelJob& operator=(const ParallelJob&) = delete;
    ParallelJob(ParallelJob&&) = delete;
    ParallelJob& operator=(ParallelJob&&) = delete;
    ~ParallelJob() = default;

    // Caller: takes the job if no caller holds it, starting its next generation in the same step, then waits for
    // any worker still holding its last use.
    bool try_acquire(const std::vector<std::unique_ptr<NumaAwareExecutor>>& workers) noexcept {
        uint64_t state = state_.load(std::memory_order_relaxed);
        if ((state & LOW_HALF) != 0) {
            return false;
        }
        uint32_t generation = generation_of(state) + 1;
        if (generation == 0) {
            generation = 1;  // A published word is never 0, which held_job_ uses for no hold.
        }
        const uint64_t next = pack(generation, 1);  // 1: held by the caller.
        // seq_cst pairs with a worker's hold: either it sees this next use and lets go, or the scan below sees it.
        if (!state_.compare_exchange_strong(state, next, std::memory_order_seq_cst, std::memory_order_relaxed)) {
            return false;
        }
        for (const auto& worker : workers) {
            uint64_t held = worker->held_job();
            while (held != 0 && slot_of(held) == slot_) {
                ttsl::pause();
                held = worker->held_job();
            }
        }
        generation_ = generation_of(next);
        use_++;
        return true;
    }

    // Worker, with its hold recorded: whether `generation` is still the job's current use.
    bool is_current(uint32_t generation) const noexcept {
        return generation_of(state_.load(std::memory_order_seq_cst)) == generation;
    }

    // Caller: frees the job for its next use.
    void release() noexcept { state_.fetch_sub(1, std::memory_order_acq_rel); }

    // Caller: plans one call of fn per device id, each for the executor `executor_of` returns. A plan for the same
    // devices as the job's last use is kept, so that the caller does not rewrite lines the workers read.
    template <typename ExecutorOf>
    void plan(
        ttsl::move_only_function<void(size_t)>& fn, ttsl::Span<const uint32_t> device_ids, ExecutorOf executor_of) {
        if (fn_ != &fn) {
            fn_ = &fn;
        }
        if (exception_) {
            exception_ = nullptr;
        }
        auto& devices = plan_devices_.ids;
        if (planned_ && std::equal(device_ids.begin(), device_ids.end(), devices.begin(), devices.end())) {
            return;
        }
        planned_ = false;
        for (auto* executor : participants_) {
            participant_of_worker_[executor->index()] = NO_INDEX;
        }
        participants_.clear();
        first_call_.clear();
        last_call_.clear();
        next_call_.assign(device_ids.size(), NO_INDEX);
        for (uint32_t call = 0; call < device_ids.size(); call++) {
            auto* executor = executor_of(device_ids[call]);
            uint32_t& participant = participant_of_worker_[executor->index()];
            if (participant == NO_INDEX) {
                participant = static_cast<uint32_t>(participants_.size());
                participants_.push_back(executor);
                first_call_.push_back(call);
                last_call_.push_back(call);
            } else {
                next_call_[last_call_[participant]] = call;
                last_call_[participant] = call;
            }
        }
        devices.assign(device_ids.begin(), device_ids.end());
        planned_ = true;
    }

    const Participants& participants() const { return participants_; }

    // Caller: counts the planned calls in; workers may take part from now on.
    void start() noexcept {
        // Publishes the plan also to a worker that holds this job through a wrapped generation.
        std::atomic_thread_fence(std::memory_order_release);
        remaining_.add(static_cast<int64_t>(next_call_.size()));
    }

    // What the pool publishes for this use of the job.
    uint64_t published() const { return pack(generation_, slot_); }

    // Worker, holding the job: wakes its children and runs its calls. A finished job is left alone: its executors may
    // be stopping.
    void participate(NumaAwareExecutor* executor) noexcept {
        const uint32_t node = remaining_.finished() ? NO_INDEX : participant_of_worker_[executor->index()];
        if (node != NO_INDEX) {
            for_each_child(node, [this](size_t child) { wake_subtree(child); });
            run_if_unclaimed(node);
        }
    }

    // Runs all calls of participant `node` in order, so that calls for one worker never overlap.
    void run_if_unclaimed(size_t node) noexcept {
        // A read first: the caller's sweep would otherwise pay one serialized exchange per participant a worker
        // already claimed.
        if (claims_[node].use.load(std::memory_order_relaxed) == use_ ||
            claims_[node].use.exchange(use_, std::memory_order_acq_rel) == use_) {
            return;
        }
        for (uint32_t call = first_call_[node]; call != NO_INDEX; call = next_call_[call]) {
            try {
                (*fn_)(call);
            } catch (...) {
                std::lock_guard lock(exception_mutex_);
                if (!exception_) {
                    exception_ = std::current_exception();
                }
            }
            remaining_.done();
        }
    }

    // Caller: waits for every call, returns the first exception, and releases the job.
    std::exception_ptr finish() noexcept {
        remaining_.wait();
        auto exception = exception_;
        release();
        return exception;
    }

private:
    template <typename Fn>
    void for_each_child(size_t node, Fn fn) const noexcept {
        for (size_t child = (node * WAKE_FANOUT) + 1;
             child <= (node * WAKE_FANOUT) + WAKE_FANOUT && child < participants_.size();
             child++) {
            fn(child);
        }
    }

    // Wakes `node`, or its children in its place if the caller already claimed it.
    void wake_subtree(size_t node) noexcept {
        if (claims_[node].use.load(std::memory_order_relaxed) != use_) {
            participants_[node]->wake();
            return;
        }
        for_each_child(node, [this](size_t child) { wake_subtree(child); });
    }

    // Last use to claim the participant, so a new use starts unclaimed; 64-bit, so it never wraps.
    struct alignas(64) Claim {
        std::atomic<uint64_t> use = 0;
    };

    static constexpr unsigned GENERATION_SHIFT = 32;
    static constexpr uint64_t LOW_HALF = (uint64_t{1} << GENERATION_SHIFT) - 1;

    std::atomic<uint64_t> state_ = 0;  // (generation << 32) | 1 while the caller holds it; workers: held_job_.
    uint32_t generation_ = 0;  // Of the current use, as published; set by the caller on acquire, read by workers.
    uint64_t use_ = 0;         // Counts the job's uses, for claims; set by the caller on acquire, read by workers.
    const uint32_t slot_;
    // Valid until the caller returns, which happens only after every claimed call has finished.
    ttsl::move_only_function<void(size_t)>* fn_ = nullptr;
    std::vector<Claim> claims_;  // Indexed by participant.
    // Wake tree in heap order: the caller wakes [0], and [i] wakes [i * WAKE_FANOUT + 1 .. (i + 1) * WAKE_FANOUT].
    Participants participants_;
    static constexpr uint32_t NO_INDEX = UINT32_MAX;  // Empty entry: not taking part, or end of a participant's calls.
    ttsl::SmallVector<uint32_t, 64> participant_of_worker_;  // Indexed by executor index.
    // Each participant's calls in call order: first_call_ and last_call_ by participant, next_call_ by call.
    ttsl::SmallVector<uint32_t, 32> first_call_;
    ttsl::SmallVector<uint32_t, 32> last_call_;
    ttsl::SmallVector<uint32_t, 32> next_call_;
    // The devices of the current plan; read by the caller only, so on lines of their own.
    struct alignas(64) {
        ttsl::SmallVector<uint32_t, 32> ids;
    } plan_devices_;
    bool planned_ = false;
    Completion remaining_;
    std::mutex exception_mutex_;
    std::exception_ptr exception_;
};

inline void NumaAwareExecutor::worker_loop() {
    while (true) {
        if (!tasks_.empty()) {
            {
                auto task = tasks_.pop();
                try {
                    task();
                } catch (...) {
                    if (!stored_exception_) {
                        stored_exception_ = std::current_exception();
                    }
                }
            }
            completion_.done();
            continue;
        }
        if (const uint64_t published = pool_published_job_.load(std::memory_order_acquire);
            published != last_seen_job_) {
            last_seen_job_ = published;
            auto* job = pool_jobs_[ParallelJob::slot_of(published)].get();
            // seq_cst pairs with try_acquire(): either the caller sees this hold, or this sees the job's next use.
            held_job_.store(published, std::memory_order_seq_cst);
            if (job->is_current(ParallelJob::generation_of(published))) {
                job->participate(this);
            }
            held_job_.store(0, std::memory_order_release);
            continue;
        }
        if (shutdown_.load(std::memory_order_acquire)) {
            return;
        }
        wait_for_work();
    }
}

}  // namespace threading_primitives

namespace thread_pool_impls {
// Implementations conforming to the ThreadPool interface.
using threading_primitives::Completion;
using threading_primitives::NumaAwareExecutor;
using threading_primitives::ParallelJob;

void run_on_caller(size_t num_calls, ttsl::move_only_function<void(size_t)>& fn) {
    std::exception_ptr exception;
    for (size_t call = 0; call < num_calls; call++) {
        try {
            fn(call);
        } catch (...) {
            if (!exception) {
                exception = std::current_exception();
            }
        }
    }
    if (exception) {
        std::rethrow_exception(exception);
    }
}

// The spin window if every worker has a CPU of its own, else none. Workers spinning on a shared CPU take turns on it, so
// a fan-out would wait for the scheduler to cycle through them; it happens when the process may run on fewer CPUs than
// the pool has workers.
std::chrono::nanoseconds spin_window_for(std::vector<uint32_t> cpu_cores, std::chrono::nanoseconds spin_window) {
    if (spin_window.count() == 0) {
        return spin_window;
    }
    std::sort(cpu_cores.begin(), cpu_cores.end());
    const auto distinct = std::unique(cpu_cores.begin(), cpu_cores.end()) - cpu_cores.begin();
    if (distinct == static_cast<std::ptrdiff_t>(cpu_cores.size())) {
        return spin_window;
    }
    log_debug(
        tt::LogMetal,
        "Thread pool: {} workers share {} CPUs, so they park after a fan-out instead of spinning",
        cpu_cores.size(),
        distinct);
    return std::chrono::nanoseconds(0);
}

// Custom Thread-Pool using the threading::Executor class.
// Allows enqueuing tasks tied to specific devices.
class DeviceBoundThreadPool : public ThreadPool {
public:
    // Constructor accepting the physical device IDs this pool is bound to. Each thread will be tied to a device, and is
    // guaranteed to be bound to a CPU core on a NUMA Node "closest" to that device.
    // All physical devices must belong to the same context ID.
    DeviceBoundThreadPool(
        ContextId context_id,
        const std::vector<tt::tt_metal::Device*>& physical_devices,
        std::chrono::nanoseconds spin_window = std::chrono::nanoseconds(0)) :
        num_workers_(physical_devices.size()) {
        allocate_jobs();
        cpu_reservation_.cpus.reserve(num_workers_);
        cpu_reservation_.affinities.resize(num_workers_);
        for (uint32_t i = 0; i < num_workers_; i++) {
            cpu_reservation_.cpus.push_back(thread_binding::reserve_cpu_for_physical_device(
                context_id, physical_devices[i]->id(), cpu_reservation_.cpus, cpu_reservation_.affinities[i]));
        }
        spin_window = spin_window_for(cpu_reservation_.cpus, spin_window);
        workers_.reserve(num_workers_);
        for (uint32_t i = 0; i < num_workers_; i++) {
            workers_.emplace_back(std::make_unique<NumaAwareExecutor>(
                cpu_reservation_.affinities[i],
                completion_,
                i,
                published_,
                spin_window_closed_at_,
                jobs_.data(),
                spin_window));
            phys_device_to_thread_id_[physical_devices[i]->id()] = i;
            map_worker_to_device(i, physical_devices[i]->id());
        }
    }
    // Constructor accepting the number of threads to spawn. The threads in this pool will be bound to a specific CPU
    // core but they are not guaranteed to be "close" to any physical device.
    DeviceBoundThreadPool(ContextId context_id, uint32_t thread_count) : num_workers_(thread_count) {
        allocate_jobs();
        cpu_reservation_.cpus.reserve(thread_count);
        cpu_reservation_.affinities.resize(thread_count);
        workers_.reserve(thread_count);

        for (uint32_t i = 0; i < thread_count; i++) {
            cpu_reservation_.cpus.push_back(thread_binding::reserve_cpu_for_physical_device(
                context_id, std::nullopt, cpu_reservation_.cpus, cpu_reservation_.affinities[i]));
            workers_.emplace_back(std::make_unique<NumaAwareExecutor>(
                cpu_reservation_.affinities[i],
                completion_,
                i,
                published_,
                spin_window_closed_at_,
                jobs_.data(),
                std::chrono::nanoseconds(0)));
            phys_device_to_thread_id_[i] = i;
            map_worker_to_device(i, i);
        }
    }

    DeviceBoundThreadPool(const DeviceBoundThreadPool&) = delete;
    DeviceBoundThreadPool& operator=(const DeviceBoundThreadPool&) = delete;
    DeviceBoundThreadPool(DeviceBoundThreadPool&&) = delete;
    DeviceBoundThreadPool& operator=(DeviceBoundThreadPool&&) = delete;

    ~DeviceBoundThreadPool() override {
        completion_.wait();
        // Stop every executor before destroying any: a parallel_for job on one worker can wake the others.
        for (auto& worker : workers_) {
            worker->stop();
        }
    }

    void enqueue(ttsl::move_only_function<void()>&& f, std::optional<uint32_t> device_idx = std::nullopt) override {
        // If the user does not provide the Device ID tied to this task, determine the thread to use
        // based on the internally stored thread_idx. Tasks will get round-robined across threads,
        // when relying on the thread_idx.
        // If the device id is specified, use the thread tied to the device.
        uint32_t thread_id = device_idx.has_value()
                                 ? phys_device_to_thread_id_[device_idx.value()]
                                 : (thread_idx_.fetch_add(1, std::memory_order_relaxed) % num_workers_);
        completion_.add();
        workers_[thread_id]->enqueue(std::move(f));
    }

    void parallel_for(
        ttsl::Span<const uint32_t> device_ids,
        ttsl::move_only_function<void(size_t)>&& fn,
        AfterFanOut after = AfterFanOut::Spin) override {
        if (device_ids.empty()) {
            if (after == AfterFanOut::Park) {
                close_spin_window();
            }
            return;
        }
        auto* job = acquire_job();
        if (job == nullptr) {
            // No free job, e.g. when the enclosing parallel_for calls hold them all: run every call on this thread.
            for (const uint32_t device_id : device_ids) {
                worker_of(device_id);  // Throws for a device the pool does not serve, as planning would.
            }
            if (after == AfterFanOut::Park) {
                close_spin_window();
            }
            run_on_caller(device_ids.size(), fn);
            return;
        }
        try {
            job->plan(fn, device_ids, [this](uint32_t device_id) { return workers_[worker_of(device_id)].get(); });
        } catch (...) {
            job->release();
            throw;
        }
        const auto& participants = job->participants();
        if (participants.size() == 1) {
            job->release();
            if (after == AfterFanOut::Park) {
                close_spin_window();
            }
            run_on_caller(device_ids.size(), fn);
            return;
        }
        // Nothing below throws: once published, workers hold the job and the job refers to fn.
        job->start();
        if (after == AfterFanOut::Park) {
            spin_window_closed_at_.store(job->published(), std::memory_order_relaxed);
        }
        // seq_cst pairs with the workers' check before they park: either the first participant sees the job, or
        // wake() sees it parked. It wakes the others as it starts; awake workers see the job on their own.
        published_.store(job->published(), std::memory_order_seq_cst);
        participants[0]->wake();
        // The workers are woken first to last, so take participants from the back. The caller runs the calls of
        // every participant no worker has claimed, so the job finishes even if some workers are never woken.
        for (size_t node = participants.size(); node-- > 0;) {
            job->run_if_unclaimed(node);
        }
        if (auto exception = job->finish()) {
            std::rethrow_exception(exception);
        }
    }

    void wait() override {
        thread_idx_.store(0, std::memory_order_relaxed);  // Reset thread_idx for next call without Device ID specified.
        completion_.wait();
        // Rethrow the first exception in the calling thread. Several threads may wait at once.
        std::exception_ptr exception;
        {
            std::lock_guard lock(exception_mutex_);
            for (auto& worker : workers_) {
                auto temp_exception = worker->take_exception();
                if (!exception && temp_exception) {
                    exception = temp_exception;
                }
            }
        }
        if (exception) {
            std::rethrow_exception(exception);
        }
    }

private:
    // For a Park hint that publishes nothing: idle workers last saw the current job, so they all park.
    void close_spin_window() {
        spin_window_closed_at_.store(published_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

    void allocate_jobs() {
        // A worker holds at most one job, while it takes part; each concurrent or nested caller holds one more.
        jobs_.resize(num_workers_ + 2);
        for (uint32_t slot = 0; slot < jobs_.size(); slot++) {
            jobs_[slot] = std::make_unique<ParallelJob>(num_workers_, slot);
        }
    }

    // A free job, trying the last-used one first (likely still in cache); nullptr if all are held.
    ParallelJob* acquire_job() {
        const auto size = static_cast<uint32_t>(jobs_.size());
        uint32_t slot = last_job_.load(std::memory_order_relaxed);
        for (uint32_t probe = 0; probe < size; probe++) {
            if (jobs_[slot]->try_acquire(workers_)) {
                last_job_.store(slot, std::memory_order_relaxed);
                return jobs_[slot].get();
            }
            slot = slot + 1 == size ? 0 : slot + 1;
        }
        return nullptr;
    }

    void map_worker_to_device(uint32_t worker, uint32_t device_id) {
        if (worker_of_device_.size() <= device_id) {
            worker_of_device_.resize(device_id + 1, NO_WORKER);
        }
        worker_of_device_[device_id] = worker;
    }

    uint32_t worker_of(uint32_t device_id) const {
        if (device_id >= worker_of_device_.size() || worker_of_device_[device_id] == NO_WORKER) {
            throw std::out_of_range("parallel_for: no worker is bound to this device");
        }
        return worker_of_device_[device_id];
    }

    // Declared before the executors so that it outlives them.
    Completion completion_;
    // Store the number of workers to repeated lookups
    const uint32_t num_workers_;
    // parallel_for jobs, reused; declared before the executors, which refer to them.
    std::vector<std::unique_ptr<ParallelJob>> jobs_;
    std::atomic<uint32_t> last_job_ = 0;
    // The job of the current parallel_for, (generation << 32) | slot; every worker watches it.
    alignas(64) std::atomic<uint64_t> published_ = 0;
    // Published word of the last parallel_for with AfterFanOut::Park: workers that last saw it park without polling.
    alignas(64) std::atomic<uint64_t> spin_window_closed_at_ = UINT64_MAX;
    // Worker by physical device id; NO_WORKER for a device without one.
    static constexpr uint32_t NO_WORKER = UINT32_MAX;
    std::vector<uint32_t> worker_of_device_;
    // The CPU each executor is pinned to; declared before the executors, so released after they stop.
    thread_binding::CpuReservation cpu_reservation_;
    // Executors backing this pool.
    std::vector<std::unique_ptr<NumaAwareExecutor>> workers_;
    // Used to pick threads when device_idx is not specified in the enqueue API
    std::atomic<uint32_t> thread_idx_ = 0;
    std::mutex exception_mutex_;
    // Mapping between the physical device id and its associated thread
    std::unordered_map<uint32_t, uint32_t> phys_device_to_thread_id_;
};

// Pass Through - This data structure is not backed by any worker threads. When a user enqueues a task,
// it is immediately executed.
// Primary Use Case: Single Device/Unit Mesh Dispatch.
class PassThroughThreadPool : public ThreadPool {
public:
    PassThroughThreadPool() = default;
    void enqueue(ttsl::move_only_function<void()>&& f, std::optional<uint32_t> /*device_idx*/ = std::nullopt) override {
        f();
    }
    void wait() override {}
    void parallel_for(
        ttsl::Span<const uint32_t> device_ids,
        ttsl::move_only_function<void(size_t)>&& fn,
        AfterFanOut /*after*/ = AfterFanOut::Spin) override {
        run_on_caller(device_ids.size(), fn);
    }
};

}  // namespace thread_pool_impls

std::shared_ptr<ThreadPool> create_device_bound_thread_pool(ContextId context_id, int num_threads) {
    return std::make_shared<thread_pool_impls::DeviceBoundThreadPool>(context_id, num_threads);
}

std::shared_ptr<ThreadPool> create_device_bound_thread_pool(
    ContextId context_id, const std::vector<tt::tt_metal::Device*>& physical_devices) {
    return std::make_shared<thread_pool_impls::DeviceBoundThreadPool>(context_id, physical_devices);
}

std::shared_ptr<ThreadPool> create_device_bound_thread_pool(
    ContextId context_id,
    const std::vector<tt::tt_metal::Device*>& physical_devices,
    std::chrono::microseconds spin_window) {
    return std::make_shared<thread_pool_impls::DeviceBoundThreadPool>(context_id, physical_devices, spin_window);
}

std::shared_ptr<ThreadPool> create_passthrough_thread_pool(ContextId /*context_id*/) {
    return std::make_shared<thread_pool_impls::PassThroughThreadPool>();
}

}  // namespace tt::tt_metal
