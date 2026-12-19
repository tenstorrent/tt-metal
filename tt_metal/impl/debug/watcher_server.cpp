// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "watcher_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>
#include <fmt/core.h>

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>
#include "context/metal_env_impl.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "debug_helpers.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "llrt/hal.hpp"
#include <tt-logger/tt-logger.hpp>
#include "llrt/metal_soc_descriptor.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/context/metal_context.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include "rtoptions.hpp"
#include "watcher_device_reader.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include "hostdev/debug_ring_buffer_common.h"

using namespace tt::tt_metal;

namespace tt::tt_metal {
class WatcherServer::Impl {
public:
    Impl(MetalEnv& env, WatcherServer& watcher_server);

    // Implementation of WatcherServer public functions
    void init_devices();
    void attach_devices();
    void detach_devices();
    void __attribute__((noinline)) dump(FILE* f);  // noinline so that this fn exists to be called from gdb
    void dump() { dump(logfile_); }
    void isolated_dump(std::vector<ChipId>& device_ids);
    void clear_log() {
        const std::lock_guard<std::mutex> lock(watch_mutex_);
        create_log_file();
    }
    std::string log_file_name();
    int register_kernel(const std::string& name);
    void register_kernel_elf_paths(int id, std::vector<std::string>& paths);
    void read_kernel_ids_from_file();
    bool killed_due_to_error() { return server_killed_due_to_error_; }
    void set_killed_due_to_error_flag(bool val) { server_killed_due_to_error_ = val; }
    std::string exception_message();
    void set_exception_message(const std::string& message);
    int dump_count() { return dump_count_.load(); }
    std::unique_lock<std::mutex> get_lock() { return std::unique_lock<std::mutex>(watch_mutex_); }

private:
    double get_elapsed_secs();
    void create_log_file();
    void create_kernel_file();
    void create_kernel_elf_file();
    void init_device(ChipId device_id);
    void reset_assert_records(ChipId device_id);
    void poll_watcher_data();

    std::atomic<bool> stop_server_ = false;
    std::condition_variable stop_server_cv_;
    std::atomic<bool> server_running_ = false;
    std::atomic<bool> server_killed_due_to_error_ = false;
    std::atomic<int> dump_count_ = 0;

    std::map<ChipId, WatcherDeviceReader> device_id_to_reader_;
    std::vector<std::string> kernel_names_;
    inline static std::chrono::time_point start_time = std::chrono::system_clock::now();
    std::mutex watch_mutex_;  // Guards server internal state + logfile + device watcher mailbox
    // Guards kernel_names_, kernel_file_ and kernel_elf_file_. Kernel registration runs on the thread that builds
    // programs and must not wait for a dump in progress, which holds watch_mutex_ across every device read. The
    // readers take this lock only around their CPU-side kernel name lookups, never across a device read. When both
    // locks are needed, take watch_mutex_ first.
    std::mutex kernel_names_mutex_;

    std::thread* server_thread_{};

    FILE* logfile_ = nullptr;
    FILE* kernel_file_ = nullptr;
    FILE* kernel_elf_file_ = nullptr;

    std::string exception_message_;
    std::mutex exception_message_mutex_;

    MetalEnvImpl& env_;
    WatcherServer& watcher_server_;  // Reference back to the parent

    inline static const std::string LOG_FILE_PATH = "generated/watcher/";
    inline static const std::string LOG_FILE_NAME = "watcher.log";
    inline static const std::string KERNEL_FILE_NAME = "kernel_names.txt";
    inline static const std::string KERNEL_ELF_FILE_NAME = "kernel_elf_paths.txt";
};

WatcherServer::Impl::Impl(MetalEnv& env, WatcherServer& watcher_server) :
    env_(MetalEnvAccessor(env).impl()), watcher_server_(watcher_server) {}

void WatcherServer::Impl::init_devices() {
    auto all_devices = env_.get_cluster().all_chip_ids();
    for (ChipId device_id : all_devices) {
        init_device(device_id);
    }
}

void WatcherServer::Impl::attach_devices() {
    auto& rtoptions = env_.get_rtoptions();
    if (!rtoptions.get_watcher_enabled()) {
        return;
    }

    {
        const std::lock_guard<std::mutex> lock(watch_mutex_);
        create_log_file();
        {
            const std::lock_guard<std::mutex> names_lock(kernel_names_mutex_);
            create_kernel_file();
        }
        auto all_devices = env_.get_cluster().all_chip_ids();
        for (ChipId device_id : all_devices) {
            reset_assert_records(device_id);
            device_id_to_reader_.try_emplace(
                device_id, logfile_, device_id, kernel_names_, kernel_names_mutex_, env_, watcher_server_);
            log_debug(LogLLRuntime, "Watcher attached device {}", device_id);
            fprintf(logfile_, "At %.3lfs attach device %d\n\n", get_elapsed_secs(), device_id);
            fflush(logfile_);  // Ensure attach message is committed before watcher server thread writes
        }
    }

    // Spin off thread to run the server.
    server_thread_ = new std::thread(&WatcherServer::Impl::poll_watcher_data, this);
}

void WatcherServer::Impl::detach_devices() {
    // If server isn't running, and wasn't killed due to an error, nothing to do here.
    auto close_file = [](FILE*& file) {
        if (file != nullptr) {
            std::fclose(file);
            file = nullptr;
        }
    };
    if (!server_thread_ and !server_killed_due_to_error_) {
        close_file(logfile_);
        const std::lock_guard<std::mutex> names_lock(kernel_names_mutex_);
        close_file(kernel_file_);
        close_file(kernel_elf_file_);
        return;
    }

    if (server_thread_) {
        // Signal the server thread to finish
        stop_server_ = true;
        stop_server_cv_.notify_all();

        // Wait for the thread to end. The timeout is used only to emit a diagnostic if the
        // thread is slow to return (e.g. wedged inside a device read in dump()); we must not
        // delete a still-joinable std::thread (that calls std::terminate()), nor delete it
        // while the async join task below is still executing on it (use-after-free). The poll
        // loop is guaranteed to observe stop_server_ and return once any in-flight dump()
        // completes, so we block until the join genuinely finishes before deleting.
        auto future = std::async(std::launch::async, &std::thread::join, server_thread_);
        if (future.wait_for(std::chrono::seconds(2)) == std::future_status::timeout) {
            log_warning(
                tt::LogMetal,
                "Watcher server thread is taking longer than 2s to terminate (likely blocked in a device read); "
                "continuing to wait for it to finish.");
        }
        future.wait();
        delete server_thread_;
        server_thread_ = nullptr;
    }

    // Detach all devices
    {
        const std::lock_guard<std::mutex> lock(watch_mutex_);
        auto all_devices = env_.get_cluster().all_chip_ids();
        for (ChipId device_id : all_devices) {
            TT_ASSERT(device_id_to_reader_.contains(device_id));
            device_id_to_reader_.erase(device_id);
            log_debug(LogLLRuntime, "Watcher detached device {}", device_id);
            fprintf(logfile_, "At %.3lfs detach device %d\n", get_elapsed_secs(), device_id);
        }

        close_file(logfile_);
        const std::lock_guard<std::mutex> names_lock(kernel_names_mutex_);
        close_file(kernel_file_);
        close_file(kernel_elf_file_);
    }
}

void WatcherServer::Impl::dump(FILE* f) {
    for (auto& device_id_and_reader : device_id_to_reader_) {
        device_id_and_reader.second.Dump(f);
    }
}

void WatcherServer::Impl::isolated_dump(std::vector<ChipId>& device_ids) {
    // No init, so we don't clear mailboxes
    clear_log();
    read_kernel_ids_from_file();
    for (ChipId device_id : device_ids) {
        device_id_to_reader_.try_emplace(
            device_id, logfile_, device_id, kernel_names_, kernel_names_mutex_, env_, watcher_server_);
        log_debug(LogLLRuntime, "Watcher attached device {}", device_id);
        fprintf(logfile_, "At %.3lfs attach device %d\n", get_elapsed_secs(), device_id);
    }
    dump();
    device_id_to_reader_.clear();
}

std::string WatcherServer::Impl::log_file_name() {
    return env_.get_rtoptions().get_logs_dir() + LOG_FILE_PATH + LOG_FILE_NAME;
}

int WatcherServer::Impl::register_kernel(const std::string& name) {
    // Not watch_mutex_: a dump holds that across every device read, and on a multi-chip system with remote chips a
    // dump can take tens of seconds, which would stall program creation for as long.
    const std::lock_guard<std::mutex> lock(kernel_names_mutex_);

    if (!kernel_file_) {
        create_kernel_file();
    }
    int k_id = kernel_names_.size();
    kernel_names_.push_back(name);
    fprintf(kernel_file_, "%d: %s\n", k_id, name.c_str());
    fflush(kernel_file_);

    return k_id;
}

void WatcherServer::Impl::register_kernel_elf_paths(int id, std::vector<std::string>& paths) {
    const std::lock_guard<std::mutex> lock(kernel_names_mutex_);
    if (!kernel_elf_file_) {
        create_kernel_elf_file();
    }
    std::string combined_paths = paths[0];
    for (int i = 1; i < paths.size(); i++) {
        combined_paths += ":" + paths[i];
    }
    fprintf(kernel_elf_file_, "%d: %s\n", id, combined_paths.c_str());
    fflush(kernel_elf_file_);
}

void WatcherServer::Impl::read_kernel_ids_from_file() {
    std::filesystem::path output_dir(env_.get_rtoptions().get_logs_dir() + LOG_FILE_PATH);
    std::string fname = output_dir.string() + KERNEL_FILE_NAME;
    std::ifstream f(fname);
    if (!f) {
        TT_THROW("Watcher failed to open kernel name file: {}\n", fname);
    }

    const std::lock_guard<std::mutex> lock(kernel_names_mutex_);
    std::string line;
    while (std::getline(f, line)) {
        kernel_names_.push_back(line.substr(line.find(':') + 2));
    }
}

std::string WatcherServer::Impl::exception_message() {
    std::lock_guard<std::mutex> lock(exception_message_mutex_);
    return exception_message_;
}

void WatcherServer::Impl::set_exception_message(const std::string& message) {
    std::lock_guard<std::mutex> lock(exception_message_mutex_);
    exception_message_ = message;
}

double WatcherServer::Impl::get_elapsed_secs() {
    std::chrono::time_point now_time = std::chrono::system_clock::now();
    std::chrono::duration<double> elapsed_secs = now_time - start_time;
    return elapsed_secs.count();
}

void WatcherServer::Impl::create_log_file() {
    const auto& rtoptions = env_.get_rtoptions();
    const char* fmode = rtoptions.get_watcher_append() ? "a" : "w";
    std::filesystem::path output_dir(rtoptions.get_logs_dir() + LOG_FILE_PATH);
    std::filesystem::create_directories(output_dir);
    std::string fname = output_dir.string() + LOG_FILE_NAME;
    if (rtoptions.get_watcher_skip_logging()) {
        fname = "/dev/null";
    }
    FILE* f = fopen(fname.c_str(), fmode);
    if (!f) {
        TT_THROW("Watcher failed to create log file\n");
    }
    if (logfile_ != nullptr) {
        // Device readers keep the logfile_ pointer, so keep that stream and point it at the new file.
        fflush(logfile_);
        const bool moved = dup2(fileno(f), fileno(logfile_)) != -1;
        fclose(f);
        if (!moved) {
            TT_THROW("Watcher failed to create log file\n");
        }
        f = logfile_;
    }
    log_info(LogLLRuntime, "Watcher log file: {}", fname);

    fprintf(f, "At %.3lfs starting\n", get_elapsed_secs());
    fprintf(f, "Legend:\n");

    // Get processor info from shared helper
    auto tensix_info = get_enable_symbols_info(env_.get_hal(), HalProgrammableCoreType::TENSIX);

    fprintf(
        f,
        "\tComma separated list specifies waypoint for %s\n",
        fmt::format("{}", fmt::join(tensix_info.processor_names, ", ")).c_str());
    fprintf(f, "\t%s is main processor, others are subordinates\n", tensix_info.main_processor.c_str());
    fprintf(f, "\tI=initialization sequence\n");
    fprintf(f, "\tW=wait (top of spin loop)\n");
    fprintf(f, "\tR=run (entering kernel)\n");
    fprintf(f, "\tD=done (finished spin loop)\n");
    fprintf(f, "\tX=host written value prior to fw launch\n");
    fprintf(f, "\n");
    fprintf(f, "\tA single character status is in the FW, other characters clarify where, eg:\n");
    fprintf(f, "\t\tNRW is \"noc read wait\"\n");
    fprintf(f, "\t\tNWD is \"noc write done\"\n");
    fprintf(
        f,
        "\trmsg(%s host run message): D/H device/host dispatch; NOC ID; I/G/D init/go/done; | separator; "
        "enable flags %s\n",
        tensix_info.main_processor.c_str(),
        tensix_info.enable_legend.c_str());
    fprintf(f, "\tsmsg(subordinate run message): I/G/D for subordinate processors\n");
    fprintf(f, "\tk_ids: kernel IDs per processor (ID map to file at end of section)\n");
    fprintf(f, "\n");
    fflush(f);

    logfile_ = f;
}

void WatcherServer::Impl::create_kernel_file() {
    const auto& rtoptions = env_.get_rtoptions();
    const char* fmode = rtoptions.get_watcher_append() ? "a" : "w";
    std::filesystem::path output_dir(rtoptions.get_logs_dir() + LOG_FILE_PATH);
    std::filesystem::create_directories(output_dir);
    std::string fname = output_dir.string() + KERNEL_FILE_NAME;
    FILE* f = fopen(fname.c_str(), fmode);
    if (!f) {
        TT_THROW("Watcher failed to create kernel name file\n");
    }
    kernel_names_.clear();
    kernel_names_.push_back("blank");
    fprintf(f, "0: blank\n");
    fflush(f);

    kernel_file_ = f;
}

void WatcherServer::Impl::create_kernel_elf_file() {
    const auto& rtoptions = env_.get_rtoptions();
    std::filesystem::path output_dir(rtoptions.get_logs_dir() + LOG_FILE_PATH);
    std::filesystem::create_directories(output_dir);
    std::string fname = output_dir.string() + KERNEL_ELF_FILE_NAME;
    FILE* f = fopen(fname.c_str(), "w");
    if (!f) {
        TT_THROW("Watcher failed to create kernel ELF file\n");
    }
    kernel_elf_file_ = f;
    fprintf(f, "0: blank\n");
    fflush(f);
}

// On Quasar the host releases the TRISCs together with the DMs, and at a cold boot their reset PCs are not
// programmed yet: a TRISC can run from its default vector into firmware code and leave an assert record
// behind before DM0 holds it. The firmware is up by the time the watcher attaches, so put the record back.
void WatcherServer::Impl::reset_assert_records(ChipId device_id) {
    const auto& cluster = env_.get_cluster();
    const auto& hal = env_.get_hal();
    if (hal.get_arch() != tt::ARCH::QUASAR) {
        return;
    }
    const auto programmable_core_type = HalProgrammableCoreType::TENSIX;
    auto factory = hal.get_dev_msgs_factory(programmable_core_type);
    auto record = factory.create<dev_msgs::debug_assert_msg_t>();
    auto view = record.view();
    view.line_num() = DEBUG_SANITIZE_SENTINEL_OK_16;
    view.tripped() = dev_msgs::DebugAssertOK;
    view.which() = DEBUG_SANITIZE_SENTINEL_OK_8;
    view.claim() = 0;
    view.hw_fault_info() = 0;
    const auto addr = hal.get_dev_noc_addr(programmable_core_type, HalL1MemAddrType::WATCHER) +
                      factory.offset_of<dev_msgs::watcher_msg_t>(dev_msgs::watcher_msg_t::Field::assert_status);
    const CoreType core_type = hal.get_core_type(hal.get_programmable_core_type_index(programmable_core_type));
    const CoreCoord grid_size = cluster.get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
    auto found = factory.create<dev_msgs::debug_assert_msg_t>();
    for (uint32_t y = 0; y < grid_size.y; y++) {
        for (uint32_t x = 0; x < grid_size.x; x++) {
            const CoreCoord virtual_core =
                cluster.get_virtual_coordinate_from_logical_coordinates(device_id, {x, y}, core_type);
            const tt_cxy_pair core{static_cast<size_t>(device_id), virtual_core};
            cluster.read_core(found.view().data(), found.view().size(), core, addr);
            if (found.view().tripped() != dev_msgs::DebugAssertOK || found.view().claim() != 0) {
                log_info(
                    tt::LogMetal,
                    "Watcher cleared a boot-time assert record on device {} core {}: tripped={} which={} line={} "
                    "claim=0x{:x}",
                    device_id,
                    virtual_core.str(),
                    found.view().tripped(),
                    found.view().which(),
                    found.view().line_num(),
                    found.view().claim());
            }
            cluster.write_core(view.data(), view.size(), core, addr);
        }
    }
}

void WatcherServer::Impl::init_device(ChipId device_id) {
    const std::lock_guard<std::mutex> lock(watch_mutex_);
    const auto& rtoptions = env_.get_rtoptions();
    const auto& cluster = env_.get_cluster();
    const auto& hal = env_.get_hal();
    std::vector<dev_msgs::watcher_msg_t> watcher_init_val;
    watcher_init_val.reserve(hal.get_programmable_core_type_count());

    for (uint32_t programmable_core_type_index = 0;
         programmable_core_type_index < hal.get_programmable_core_type_count();
         programmable_core_type_index++) {
        HalProgrammableCoreType programmable_core_type = hal.get_programmable_core_type(programmable_core_type_index);
        auto factory = hal.get_dev_msgs_factory(programmable_core_type);
        watcher_init_val.push_back(factory.create<dev_msgs::watcher_msg_t>());
        auto data = watcher_init_val.back().view();
        // Initialize watcher enable flag according to user setting.
        data.enable() = (rtoptions.get_watcher_enabled()) ? dev_msgs::WatcherEnabled : dev_msgs::WatcherDisabled;
        // Initialize debug status values to "unknown"
        for (auto debug_waypoint : data.debug_waypoint()) {
            debug_waypoint.waypoint()[0] = 'X';
        }

        // Initialize debug sanity L1/NOC addresses to sentinel "all ok"
        for (auto sanitize : data.sanitize()) {
            sanitize.noc_addr() = DEBUG_SANITIZE_SENTINEL_OK_64;
            sanitize.l1_addr() = DEBUG_SANITIZE_SENTINEL_OK_32;
            sanitize.len() = DEBUG_SANITIZE_SENTINEL_OK_32;
            sanitize.which_risc() = DEBUG_SANITIZE_SENTINEL_OK_16;
            sanitize.return_code() = dev_msgs::DebugSanitizeOK;
            sanitize.is_multicast() = DEBUG_SANITIZE_SENTINEL_OK_8;
            sanitize.is_write() = DEBUG_SANITIZE_SENTINEL_OK_8;
            sanitize.is_target() = DEBUG_SANITIZE_SENTINEL_OK_8;
        }

        // Initialize debug asserts to not tripped.
        data.assert_status().line_num() = DEBUG_SANITIZE_SENTINEL_OK_16;
        data.assert_status().tripped() = dev_msgs::DebugAssertOK;
        data.assert_status().which() = DEBUG_SANITIZE_SENTINEL_OK_8;

        // Initialize debug ring buffer. Quasar/Blackhole MPSC buffer is already zeroed on create.
        // WH SPSC buffer needs current_ptr set to -1 as sentinel.
        if (hal.get_arch() == tt::ARCH::WORMHOLE_B0) {
            auto* ring_buf = reinterpret_cast<debug_spsc_ring_buf_msg_t*>(data.debug_ring_buf().data().data());
            ring_buf->current_ptr = DEBUG_RING_BUFFER_STARTING_INDEX;
            ring_buf->wrapped = 0;
        }
    }

    // Initialize Debug Delay feature
    std::map<CoreCoord, dev_msgs::debug_insert_delays_msg_t> debug_delays_val;
    constexpr tt::llrt::RunTimeDebugFeatures debug_delay_features[] = {
        tt::llrt::RunTimeDebugFeatureReadDebugDelay,
        tt::llrt::RunTimeDebugFeatureWriteDebugDelay,
        tt::llrt::RunTimeDebugFeatureAtomicDebugDelay};
    for (auto delay_feature : debug_delay_features) {
        const std::vector<ChipId>& chip_ids = rtoptions.get_feature_chip_ids(delay_feature);
        bool this_chip_enabled =
            rtoptions.get_feature_all_chips(delay_feature) || std::ranges::find(chip_ids, device_id) != chip_ids.end();
        if (this_chip_enabled) {
            for (CoreType core_type : {CoreType::WORKER, CoreType::ETH}) {
                const auto& delayed_cores = rtoptions.get_feature_cores(delay_feature);
                if (!delayed_cores.contains(core_type)) {
                    continue;
                }
                for (tt_xy_pair logical_core : delayed_cores.at(core_type)) {
                    CoreCoord virtual_core;
                    bool valid_logical_core = true;
                    try {
                        virtual_core =
                            cluster.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, core_type);
                    } catch (std::runtime_error& error) {
                        valid_logical_core = false;
                    }
                    if (valid_logical_core) {
                        auto programmable_core_type = llrt::get_core_type(env_, device_id, virtual_core);
                        // Create the mask based on the feature
                        uint32_t processor_mask =
                            rtoptions.get_feature_processors(delay_feature).get_processor_mask(programmable_core_type);
                        auto factory = hal.get_dev_msgs_factory(programmable_core_type);
                        // Update the masks for the core
                        auto iter = debug_delays_val.find(virtual_core);
                        if (iter == debug_delays_val.end()) {
                            iter = debug_delays_val
                                       .emplace(virtual_core, factory.create<dev_msgs::debug_insert_delays_msg_t>())
                                       .first;
                        }
                        auto delay_setup = iter->second.view();
                        switch (delay_feature) {
                            case tt::llrt::RunTimeDebugFeatureReadDebugDelay:
                                delay_setup.read_delay_processor_mask() |= processor_mask;
                                break;
                            case tt::llrt::RunTimeDebugFeatureWriteDebugDelay:
                                delay_setup.write_delay_processor_mask() |= processor_mask;
                                break;
                            case tt::llrt::RunTimeDebugFeatureAtomicDebugDelay:
                                delay_setup.atomic_delay_processor_mask() |= processor_mask;
                                break;
                            default: TT_THROW("Unexpected debug delay feature");
                        }
                    } else {
                        log_warning(
                            tt::LogMetal,
                            "TT_METAL_{}_CORES included {} core with logical coordinates {} (virtual coordinates {}), "
                            "which is not a valid core on device {}. This coordinate will be ignored by {} feature.",
                            tt::llrt::RunTimeDebugFeatureNames[delay_feature],
                            tt::tt_metal::get_core_type_name(core_type),
                            logical_core.str(),
                            valid_logical_core ? virtual_core.str() : "INVALID",
                            device_id,
                            tt::llrt::RunTimeDebugFeatureNames[delay_feature]);
                    }
                }
            }
        }
    }

    // Iterate over debug_delays_val and print what got configured where
    for (auto& [core, delay_setup] : debug_delays_val) {
        log_info(
            tt::LogMetal,
            "Configured Watcher debug delays for device {}, core {}: read_delay_cores_mask=0x{:x}, "
            "write_delay_cores_mask=0x{:x}, atomic_delay_cores_mask=0x{:x}. Delay cycles: {}",
            device_id,
            core.str().c_str(),
            delay_setup.view().read_delay_processor_mask(),
            delay_setup.view().write_delay_processor_mask(),
            delay_setup.view().atomic_delay_processor_mask(),
            rtoptions.get_watcher_debug_delay());
    }

    auto write_watcher_init_val_virtual = [&](const CoreCoord& virtual_core,
                                              HalProgrammableCoreType programmable_core_type) {
        auto programmable_core_type_index = hal.get_programmable_core_type_index(programmable_core_type);
        auto data = watcher_init_val[programmable_core_type_index].view();
        if (auto iter = debug_delays_val.find(virtual_core); iter != debug_delays_val.end()) {
            std::copy_n(iter->second.data(), iter->second.size(), data.debug_insert_delays().data());
        } else {
            std::fill_n(data.debug_insert_delays().data(), data.debug_insert_delays().size(), std::byte{0});
        }
        auto addr = hal.get_dev_noc_addr(programmable_core_type, HalL1MemAddrType::WATCHER);
        cluster.write_core(data.data(), data.size(), {static_cast<size_t>(device_id), virtual_core}, addr);
    };
    auto write_watcher_init_val_logical = [&](const CoreCoord& logical_core,
                                              HalProgrammableCoreType programmable_core_type) {
        auto programmable_core_type_index = hal.get_programmable_core_type_index(programmable_core_type);
        CoreCoord virtual_core = cluster.get_virtual_coordinate_from_logical_coordinates(
            device_id, logical_core, hal.get_core_type(programmable_core_type_index));
        write_watcher_init_val_virtual(virtual_core, programmable_core_type);
    };

    // Initialize worker cores debug values
    CoreCoord grid_size = cluster.get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
    for (uint32_t y = 0; y < grid_size.y; y++) {
        for (uint32_t x = 0; x < grid_size.x; x++) {
            write_watcher_init_val_logical({x, y}, HalProgrammableCoreType::TENSIX);
        }
    }

    // Initialize ethernet cores debug values
    for (const CoreCoord& active_eth_core : env_.get_control_plane().get_active_ethernet_cores(device_id)) {
        write_watcher_init_val_logical(active_eth_core, HalProgrammableCoreType::ACTIVE_ETH);
    }
    for (const CoreCoord& inactive_eth_core : env_.get_control_plane().get_inactive_ethernet_cores(device_id)) {
        write_watcher_init_val_logical(inactive_eth_core, HalProgrammableCoreType::IDLE_ETH);
    }

    // Initialize DRAM cores debug values (Blackhole only)
    bool has_dram_fw = hal.has_programmable_core_type(HalProgrammableCoreType::DRAM);
    if (has_dram_fw) {
        const auto& soc_desc = cluster.get_soc_desc(device_id);
        for (const auto& dram_core : soc_desc.get_metal_dram_cores(CoordSystem::TRANSLATED)) {
            write_watcher_init_val_virtual({dram_core.x, dram_core.y}, HalProgrammableCoreType::DRAM);
        }
    }

    // Initialize dispatch-engine cores debug values (Quasar only)
    if (hal.has_programmable_core_type(HalProgrammableCoreType::DISPATCH)) {
        const auto& soc_desc = cluster.get_soc_desc(device_id);
        for (const auto& logical_dispatch_core : detail::get_quasar_soc_dispatch_engine_logical_cores(soc_desc)) {
            write_watcher_init_val_logical(logical_dispatch_core, HalProgrammableCoreType::DISPATCH);
        }
    }

    log_debug(LogLLRuntime, "Watcher initialized device {}", device_id);
}

void WatcherServer::Impl::poll_watcher_data() {
    TT_ASSERT(server_running_ == false);
    server_running_ = true;
    dump_count_ = 1;
    const auto& rtoptions = env_.get_rtoptions();
    auto sleep_duration = std::chrono::milliseconds(rtoptions.get_watcher_interval());

    // Print to the user which features are disabled via env vars.
    std::string disabled_features;
    const auto& disabled_features_set = rtoptions.get_watcher_disabled_features();
    if (!disabled_features_set.empty()) {
        for (const auto& feature : disabled_features_set) {
            disabled_features += feature + ",";
        }
        disabled_features.pop_back();
    } else {
        disabled_features = "None";
    }
    log_debug(LogLLRuntime, "Watcher server initialized, disabled features: {}", disabled_features);

    while (true) {
        // Need to hold the lock here as well to prevent kernel_names_ being modified from the main thread while being
        // read out to a file in the dump function
        {
            const std::lock_guard<std::mutex> lock(watch_mutex_);
            fprintf(logfile_, "-----\n");
            fprintf(logfile_, "Dump #%d at %.3lfs\n", dump_count_.load(), get_elapsed_secs());

            if (device_id_to_reader_.empty()) {
                fprintf(logfile_, "No active devices\n");
            }

            // Read test mode before the dump: a dump that finds an error publishes it first, and the main thread can
            // see that and turn test mode off (test teardown) before the catch below runs.
            const bool test_mode = rtoptions.get_test_mode_enabled();
            try {
                dump();
            } catch (const std::runtime_error& e) {
                // Depending on whether test mode was enabled for this dump, catch and stop server, or re-throw.
                if (test_mode) {
                    server_killed_due_to_error_ = true;
                    break;
                }
                throw;
            }

            fprintf(logfile_, "Dump #%d completed at %.3lfs\n", dump_count_.load(), get_elapsed_secs());
            fflush(logfile_);
            dump_count_++;
        }

        // Wait for the interval, but check stop flag frequently to exit early
        constexpr auto poll_interval = std::chrono::milliseconds(100);
        auto remaining = sleep_duration;
        while (remaining > std::chrono::milliseconds(0)) {
            auto wait_time = std::min(remaining, poll_interval);
            std::unique_lock<std::mutex> lock(watch_mutex_);
            // wait_for with predicate returns true if stop requested, false on timeout
            // Only decrement remaining on timeout (predicate handles spurious wakeups internally)
            if (stop_server_cv_.wait_for(lock, wait_time, [&] { return stop_server_.load(); })) {
                break;
            }
            remaining -= wait_time;
        }
        if (stop_server_.load()) {
            break;
        }
    }

    log_debug(LogLLRuntime, "Watcher thread stopped watching...");
    server_running_ = false;
    stop_server_ = false;
}

// Wrapper class functions
WatcherServer::WatcherServer(MetalEnv& env) : impl_(std::make_unique<Impl>(env, *this)) {};
WatcherServer::~WatcherServer() = default;
void WatcherServer::init_devices() { impl_->init_devices(); }
void WatcherServer::attach_devices() { impl_->attach_devices(); }
void WatcherServer::detach_devices() { impl_->detach_devices(); }
void WatcherServer::clear_log() { impl_->clear_log(); }
std::string WatcherServer::log_file_name() { return impl_->log_file_name(); }
int WatcherServer::register_kernel(const std::string& name) { return impl_->register_kernel(name); }
void WatcherServer::register_kernel_elf_paths(int id, std::vector<std::string>& paths) {
    impl_->register_kernel_elf_paths(id, paths);
}
bool WatcherServer::killed_due_to_error() { return impl_->killed_due_to_error(); }
void WatcherServer::set_killed_due_to_error_flag(bool val) { impl_->set_killed_due_to_error_flag(val); }
std::string WatcherServer::exception_message() { return impl_->exception_message(); }
void WatcherServer::set_exception_message(const std::string& msg) { impl_->set_exception_message(msg); }
int WatcherServer::dump_count() { return impl_->dump_count(); }
std::unique_lock<std::mutex> WatcherServer::get_lock() { return impl_->get_lock(); }
void WatcherServer::isolated_dump(std::vector<ChipId>& device_ids) { impl_->isolated_dump(device_ids); }
}  // namespace tt::tt_metal
