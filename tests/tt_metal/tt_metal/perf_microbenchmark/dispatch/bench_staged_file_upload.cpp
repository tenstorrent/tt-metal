// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Uploads a tensor file to every device of the system mesh, one slice per device, the way ttnn.load_tensor does, and
// compares ways of getting the file's bytes to the devices:
//   mmap     map the file fresh, copy-path write of each slice, unmap (what load_tensor does today)
//   anon     the file already sits in anonymous memory, copy-path write (upper bound for the copy path)
//   staged   pread each slice into one of two staging buffers per device pinned at startup, pinned write, and
//            reuse a buffer once the event recorded after its write completes
//   staged1  like staged with one staging buffer per device, so every load waits for the previous write
//
// Usage: bench_staged_file_upload <mode> <file> <loads>
// The file must be a multiple of 4 KiB per device. VERIFY=1 reads the last upload back and compares it with the file.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fmt/base.h>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/buffer/shard_data_transfer.hpp>
#include <tt-metalium/memory/utils/memory_pin.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/assert.hpp>

using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;
using Clock = std::chrono::steady_clock;

namespace {

constexpr uint32_t k_page_size = 4096;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// A fixed set of threads that each run a job for their own index and then wait for the next job.
class DevicePool {
public:
    explicit DevicePool(size_t n) {
        for (size_t i = 0; i < n; i++) {
            threads_.emplace_back([this, i] { run(i); });
        }
    }
    ~DevicePool() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
            generation_++;
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            t.join();
        }
    }
    void run_all(const std::function<void(size_t)>& job) {
        std::unique_lock lock(mutex_);
        job_ = &job;
        remaining_ = threads_.size();
        generation_++;
        cv_.notify_all();
        done_cv_.wait(lock, [this] { return remaining_ == 0; });
    }

private:
    void run(size_t i) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(size_t)>* job = nullptr;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return generation_ != seen; });
                seen = generation_;
                if (stop_) {
                    return;
                }
                job = job_;
            }
            (*job)(i);
            {
                std::lock_guard lock(mutex_);
                if (--remaining_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t remaining_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

}  // namespace

int main(int argc, char** argv) {
    TT_FATAL(argc >= 4, "usage: {} <mmap|anon|staged|staged1> <file> <loads>", argv[0]);
    const std::string mode = argv[1];
    const std::string path = argv[2];
    const int loads = std::atoi(argv[3]);
    TT_FATAL(mode == "mmap" || mode == "anon" || mode == "staged" || mode == "staged1", "unknown mode {}", mode);
    const char* verify_env = std::getenv("VERIFY");
    const bool verify = verify_env != nullptr && std::string_view(verify_env) != "0";

    auto mesh_device = MeshDevice::create(MeshDeviceConfig(std::nullopt));
    auto& cq = mesh_device->mesh_command_queue();
    std::vector<MeshCoordinate> coords;
    for (const auto& coord : MeshCoordinateRange(mesh_device->shape())) {
        coords.push_back(coord);
    }
    const size_t num_devices = coords.size();

    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    TT_FATAL(fd >= 0, "open {} failed: {}", path, strerror(errno));
    struct stat st{};
    TT_FATAL(fstat(fd, &st) == 0, "fstat {} failed", path);
    const size_t file_size = st.st_size;
    const size_t slice = file_size / num_devices;
    TT_FATAL(slice % k_page_size == 0, "slice of {} B is not a multiple of {} B", slice, k_page_size);

    // Warm the page cache so every mode reads the same cached pages.
    {
        std::vector<char> scratch(64 << 20);
        for (size_t off = 0; off < file_size; off += scratch.size()) {
            TT_FATAL(pread(fd, scratch.data(), std::min(scratch.size(), file_size - off), off) > 0, "warm read failed");
        }
    }

    auto device_buffer = MeshBuffer::create(
        ReplicatedBufferConfig{.size = slice},
        DeviceLocalBufferConfig{.page_size = k_page_size, .buffer_type = BufferType::DRAM},
        mesh_device.get());

    // At least 8 readers in total, so a single device's slice is not read by one thread.
    const size_t parts_per_slice = std::max<size_t>(1, 8 / num_devices);
    TT_FATAL(slice % (parts_per_slice * k_page_size) == 0, "slice does not split into {} page-aligned parts", parts_per_slice);
    const size_t part = slice / parts_per_slice;
    DevicePool pool(num_devices * parts_per_slice);

    std::shared_ptr<uint8_t> anon;
    const int num_slots = mode == "staged" ? 2 : 1;
    std::vector<std::vector<std::shared_ptr<uint8_t>>> staging(num_devices);
    std::vector<std::vector<std::shared_ptr<experimental::PinnedMemory>>> pins(num_devices);
    std::vector<std::optional<MeshEvent>> slot_events(num_slots);

    auto setup_start = Clock::now();
    if (mode == "anon") {
        anon = std::shared_ptr<uint8_t>(static_cast<uint8_t*>(std::aligned_alloc(k_page_size, file_size)), std::free);
        TT_FATAL(pread(fd, anon.get(), file_size, 0) == static_cast<ssize_t>(file_size), "pread into anon failed");
    } else if (mode == "staged" || mode == "staged1") {
        for (size_t d = 0; d < num_devices; d++) {
            for (int s = 0; s < num_slots; s++) {
                auto buf = std::shared_ptr<uint8_t>(static_cast<uint8_t*>(std::aligned_alloc(k_page_size, slice)), std::free);
                std::memset(buf.get(), 0, slice);
                HostBuffer host_buffer(ttsl::Span<uint8_t>(buf.get(), slice), MemoryPin(std::shared_ptr<void>(buf)));
                auto pin = experimental::PinnedMemory::Create(
                    *mesh_device,
                    MeshCoordinateRangeSet(MeshCoordinateRange(coords[d], coords[d])),
                    host_buffer,
                    /*map_to_noc=*/true);
                experimental::HostBufferSetPinnedMemory(host_buffer, nullptr);
                staging[d].push_back(std::move(buf));
                pins[d].push_back(std::move(pin));
            }
        }
    }
    const double setup_ms = ms_since(setup_start);

    double unmap_ms = 0;
    const auto start = Clock::now();
    for (int load = 0; load < loads; load++) {
        std::vector<ShardDataTransfer> transfers;
        transfers.reserve(num_devices);
        if (mode == "mmap") {
            void* map = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
            TT_FATAL(map != MAP_FAILED, "mmap failed: {}", strerror(errno));
            auto* data = static_cast<uint8_t*>(map);
            for (size_t d = 0; d < num_devices; d++) {
                transfers.push_back(ShardDataTransfer(coords[d]).host_data(data + d * slice).region(BufferRegion(0, slice)));
            }
            cq.enqueue_write_shards(device_buffer, transfers, /*blocking=*/false);
            const auto unmap_start = Clock::now();
            munmap(map, file_size);
            unmap_ms += ms_since(unmap_start);
        } else if (mode == "anon") {
            for (size_t d = 0; d < num_devices; d++) {
                transfers.push_back(
                    ShardDataTransfer(coords[d]).host_data(anon.get() + d * slice).region(BufferRegion(0, slice)));
            }
            cq.enqueue_write_shards(device_buffer, transfers, /*blocking=*/false);
        } else {
            const int s = load % num_slots;
            if (slot_events[s].has_value()) {
                EventSynchronize(*slot_events[s]);
            }
            const std::function<void(size_t)> read_slice = [&](size_t j) {
                const size_t d = j / parts_per_slice;
                const size_t offset = (j % parts_per_slice) * part;
                TT_FATAL(
                    pread(fd, staging[d][s].get() + offset, part, d * slice + offset) == static_cast<ssize_t>(part),
                    "pread of device {} part at {} failed",
                    d,
                    offset);
            };
            pool.run_all(read_slice);
            for (size_t d = 0; d < num_devices; d++) {
                auto xfer =
                    ShardDataTransfer(coords[d]).host_data(staging[d][s].get()).region(BufferRegion(0, slice));
                experimental::ShardDataTransferSetPinnedMemory(xfer, pins[d][s]);
                transfers.push_back(std::move(xfer));
            }
            cq.enqueue_write_shards(device_buffer, transfers, /*blocking=*/false);
            slot_events[s] = cq.enqueue_record_event_to_host();
        }
    }
    cq.finish();
    const double total_ms = ms_since(start);

    if (verify) {
        std::vector<uint8_t> expected(slice);
        std::vector<uint8_t> readback(slice);
        for (size_t d = 0; d < num_devices; d++) {
            TT_FATAL(pread(fd, expected.data(), slice, d * slice) == static_cast<ssize_t>(slice), "verify pread failed");
            auto xfer = ShardDataTransfer(coords[d]).host_data(readback.data()).region(BufferRegion(0, slice));
            cq.enqueue_read_shards({xfer}, device_buffer, /*blocking=*/true);
            TT_FATAL(std::memcmp(expected.data(), readback.data(), slice) == 0, "readback mismatch on device {}", d);
        }
        fmt::print("verified {} devices\n", num_devices);
    }

    fmt::print(
        "RESULT mode={} devices={} slice_mib={:.1f} loads={} ms_per_load={:.2f} unmap_ms_per_load={:.2f} "
        "agg_GBps={:.2f} setup_ms={:.1f}\n",
        mode,
        num_devices,
        slice / double(1 << 20),
        loads,
        total_ms / loads,
        unmap_ms / loads,
        double(file_size) * loads / (total_ms * 1e6),
        setup_ms);

    pins.clear();
    staging.clear();
    close(fd);
    mesh_device->close();
    return 0;
}
