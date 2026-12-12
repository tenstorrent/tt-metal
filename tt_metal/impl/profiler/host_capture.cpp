// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "host_capture.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/program.hpp>
#include <internal/service/service_core_manager.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/profiler/dram_counters.hpp"
#include "impl/profiler/eth_counters.hpp"
#include "impl/profiler/profiler_paths.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal::host_capture {

namespace {

// Every capture family, in the order its rows are written.
const std::vector<const Family*>& families() {
    // Never destroyed: a context closes at exit, after the statics of this file are gone.
    static const auto& all = *new std::vector<const Family*>{&dram_counters::family(), &eth_counters::family()};
    return all;
}

bool any_enabled(const tt::llrt::RunTimeOptions& rtoptions) {
    for (const Family* family : families()) {
        if (family->enabled(rtoptions)) {
            return true;
        }
    }
    return false;
}

struct DeviceCapture {
    std::mutex mutex;
    LaunchTracker tracker;
};

std::mutex g_devices_mutex;
// Contexts can share chip ids, so the state is per context and chip.
std::map<std::pair<int, ChipId>, std::unique_ptr<DeviceCapture>> g_devices;
std::atomic<uint64_t> g_launch_seq{0};

std::mutex g_log_mutex;
std::set<std::string, std::less<>> g_started_logs;

DeviceCapture* device_of(MetalContext& ctx, ChipId chip, bool create) {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    const auto key = std::make_pair(ctx.get_context_id().get(), chip);
    auto it = g_devices.find(key);
    if (it == g_devices.end()) {
        if (!create) {
            return nullptr;
        }
        it = g_devices.emplace(key, std::make_unique<DeviceCapture>()).first;
    }
    return it->second.get();
}

bool service_workload(MetalContext& ctx, ChipId chip) {
    return !ctx.get_service_core_manager().claimed_cores(chip).empty();
}

// Ends the launch in every family that began it. Callers hold the device lock.
void close(
    MetalContext& ctx, ChipId chip, DeviceCapture& dev, const LaunchTracker::Open& open, Close how, bool service) {
    Launch launch = open.launch;
    launch.flags |= dev.tracker.window_flags(open) | (service ? FLAG_SERVICE_ACTIVE : 0u);
    if (how == Close::Overlapped) {
        launch.flags |= FLAG_OVERLAPPED;
    } else if (how == Close::NotFinished) {
        launch.flags |= FLAG_NOT_FINISHED;
    }
    for (const Family* family : families()) {
        try {
            family->end(ctx, chip, launch, how);
        } catch (const std::exception& e) {
            log_warning(tt::LogMetal, "{}: closing a launch failed ({})", family->option, e.what());
        }
    }
}

}  // namespace

std::optional<LaunchTracker::Open> LaunchTracker::take(Token token) {
    if (!pending_ || (token != nullptr && pending_->token != token)) {
        return std::nullopt;
    }
    std::optional<Open> out = pending_;
    pending_.reset();
    return out;
}

void LaunchTracker::begin(const Launch& launch, Token token) { pending_ = Open{launch, token, internal_launches_}; }

void LaunchTracker::internal_started(Token token) {
    internal_.insert(token);
    internal_launches_++;
}

void LaunchTracker::internal_done(Token token) { internal_.erase(token); }

uint32_t LaunchTracker::window_flags(const Open& open) const {
    return (!internal_.empty() || internal_launches_ != open.internal_launches) ? FLAG_SERVICE_ACTIVE : 0u;
}

void begin_program(MetalContext& ctx, IDevice& device, const Program& program) {
    std::vector<size_t> active;
    for (size_t i = 0; i < families().size(); i++) {
        if (families()[i]->enabled(ctx.rtoptions())) {
            active.push_back(i);
        }
    }
    if (active.empty()) {
        return;
    }
    const ChipId chip = device.id();
    DeviceCapture& dev = *device_of(ctx, chip, true);
    std::lock_guard<std::mutex> lock(dev.mutex);
    const bool service = service_workload(ctx, chip);
    const bool overlapped = dev.tracker.pending().has_value();
    if (auto earlier = dev.tracker.take()) {
        // The earlier program is still in flight: it ends now, and its number includes the new program.
        close(ctx, chip, dev, *earlier, Close::Overlapped, service);
    }
    Launch launch{g_launch_seq++, program.get_runtime_id(), 0u};
    launch.flags |=
        (overlapped ? FLAG_OVERLAPPED : 0u) | (service || dev.tracker.internal_active() ? FLAG_SERVICE_ACTIVE : 0u);
    dev.tracker.begin(launch, &program);
    for (const size_t i : active) {
        try {
            if (families()[i]->after_firmware_start != nullptr) {
                families()[i]->after_firmware_start(ctx, device, "at the first program");
            }
            families()[i]->begin(ctx, chip, launch);
        } catch (const std::exception& e) {
            log_warning(tt::LogMetal, "{}: opening a launch failed ({})", families()[i]->option, e.what());
        }
    }
}

bool enabled(const tt::llrt::RunTimeOptions& rtoptions) { return any_enabled(rtoptions); }

void begin_programs(MetalContext& ctx, const std::vector<IDevice*>& devices, const Program& program) {
    for (IDevice* device : devices) {
        begin_program(ctx, *device, program);
    }
}

// Runs a run hook of every enabled family that has one, with the device's capture lock held.
template <typename Hook, typename... Args>
void run_hook(MetalContext& ctx, IDevice& device, bool create, Hook Family::* hook, Args... args) {
    if (!any_enabled(ctx.rtoptions())) {
        return;
    }
    DeviceCapture* dev = device_of(ctx, device.id(), create);
    if (dev == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(dev->mutex);
    for (const Family* entry : families()) {
        const Family& family = *entry;
        if (!family.enabled(ctx.rtoptions()) || family.*hook == nullptr) {
            continue;
        }
        try {
            (family.*hook)(ctx, device, args...);
        } catch (const std::exception& e) {
            log_warning(tt::LogMetal, "{}: a run hook failed ({})", family.option, e.what());
        }
    }
}

void begin_run(MetalContext& ctx, IDevice& device) { run_hook(ctx, device, true, &Family::begin_run); }

void after_firmware_start(MetalContext& ctx, IDevice& device) {
    run_hook(
        ctx,
        device,
        true,
        &Family::after_firmware_start,
        std::string_view("after the fabric and dispatch firmware started"));
}

void end_run(MetalContext& ctx, IDevice& device) {
    if (!any_enabled(ctx.rtoptions())) {
        return;
    }
    const ChipId chip = device.id();
    if (DeviceCapture* dev = device_of(ctx, chip, false)) {
        std::lock_guard<std::mutex> lock(dev->mutex);
        // A program nobody waited for ends now, while the fabric still runs.
        if (const auto open = dev->tracker.take()) {
            close(ctx, chip, *dev, *open, Close::NotFinished, false);
        }
    }
    run_hook(ctx, device, false, &Family::end_run);
}

void end_pending(MetalContext& ctx, ChipId chip, Token token) {
    if (!any_enabled(ctx.rtoptions())) {
        return;
    }
    DeviceCapture* dev = device_of(ctx, chip, false);
    if (dev == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(dev->mutex);
    if (const auto open = dev->tracker.take(token)) {
        close(ctx, chip, *dev, *open, Close::Waited, service_workload(ctx, chip));
    }
}

void release(MetalContext& ctx) {
    const int context = ctx.get_context_id().get();
    std::lock_guard<std::mutex> devices_lock(g_devices_mutex);
    for (auto& [key, dev] : g_devices) {
        if (key.first != context) {
            continue;
        }
        std::lock_guard<std::mutex> lock(dev->mutex);
        // A program nobody waited for ends now, so its rows and everything a family opened end like any other launch.
        if (const auto open = dev->tracker.take(); open && !ctx.skip_hw_teardown_after_quiesce()) {
            close(ctx, key.second, *dev, *open, Close::NotFinished, false);
        }
    }
    std::erase_if(g_devices, [context](const auto& entry) { return entry.first.first == context; });
    for (const Family* family : families()) {
        family->release(context);
    }
}

int context_id(MetalContext& ctx) { return ctx.get_context_id().get(); }

void internal_launched(MetalContext& ctx, ChipId chip, const Program& program) {
    if (!any_enabled(ctx.rtoptions())) {
        return;
    }
    DeviceCapture& dev = *device_of(ctx, chip, true);
    std::lock_guard<std::mutex> lock(dev.mutex);
    dev.tracker.internal_started(&program);
}

void program_done(MetalContext& ctx, ChipId chip, const Program& program) {
    if (!any_enabled(ctx.rtoptions())) {
        return;
    }
    if (DeviceCapture* dev = device_of(ctx, chip, false)) {
        std::lock_guard<std::mutex> lock(dev->mutex);
        dev->tracker.internal_done(&program);
    }
    end_pending(ctx, chip, &program);
}

void note_fast_dispatch(const tt::llrt::RunTimeOptions& rtoptions) {
    if (!any_enabled(rtoptions)) {
        return;
    }
    static std::mutex mutex;
    static std::set<const Family*> warned;
    std::lock_guard<std::mutex> lock(mutex);
    for (const Family* family : families()) {
        if (family->enabled(rtoptions) && warned.insert(family).second) {
            log_warning(
                tt::LogMetal,
                "{}",
                family->fast_dispatch_note != nullptr
                    ? std::string(family->fast_dispatch_note)
                    : std::string(family->option) +
                          " measures slow dispatch only: programs enqueued through fast dispatch are not captured.");
        }
    }
}

void write_log(std::string_view name, std::string_view header, const std::function<void(std::ostream&)>& write) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    const std::filesystem::path dir = get_profiler_logs_dir();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const bool started = g_started_logs.contains(name);
    std::ofstream out(dir / name, started ? std::ios::app : std::ios::trunc);
    if (!started) {
        out << header << "\n";
        g_started_logs.emplace(name);
    }
    write(out);
}

}  // namespace tt::tt_metal::host_capture
