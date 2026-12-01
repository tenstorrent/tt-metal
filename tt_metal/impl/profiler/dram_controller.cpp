// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "dram_controller.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/profiler/dram_counters.hpp"
#include "impl/profiler/host_capture.hpp"
#include "internal/tt-1xx/blackhole/gddr_mc_regs.h"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::dram_counters {

namespace dc = llk::perf::dram;

std::optional<ControllerLayout> controller_layout(dc::Arch arch) {
    if (arch != dc::Arch::BLACKHOLE) {
        return std::nullopt;
    }
    return ControllerLayout{
        GDDR_MC_HOST_REGISTER_WINDOW,
        GDDR_MC_ACTIVITY_MONITOR_INTERVAL_REG_ADDR,
        GDDR_AXI_CTRL_REG_ADDR,
        GDDR_AXI_CTRL_RESET_BITS,
        GDDR_AXI_CTRL_DYNAMIC_GATE_BITS,
        GDDR_MC_COMMAND_BYTES};
}

std::vector<ControllerEntry> controller_table(dc::Arch arch) {
    if (arch != dc::Arch::BLACKHOLE) {
        return {};
    }
#define TT_METAL_DRAM_CONTROLLER_ENTRY(name, address) {#name, address},
    return {GDDR_MC_ACTIVITY_MONITOR_COUNTERS(TT_METAL_DRAM_CONTROLLER_ENTRY)};
#undef TT_METAL_DRAM_CONTROLLER_ENTRY
}

std::optional<size_t> answering_port(const std::vector<uint32_t>& axi_control, const ControllerLayout& layout) {
    for (size_t i = 0; i < axi_control.size(); i++) {
        if (layout.axi_reset_bits != 0 && (axi_control[i] & layout.axi_reset_bits) == layout.axi_reset_bits) {
            return i;
        }
    }
    return std::nullopt;
}

uint32_t ControllerCapture::read(MetalContext& ctx, ChipId chip, const Controller& c, uint64_t addr) const {
    uint32_t value = 0;
    ctx.get_cluster().read_reg(&value, tt_cxy_pair(chip, c.tile.x, c.tile.y), addr);
    return value;
}

void ControllerCapture::write(
    MetalContext& ctx, ChipId chip, const Controller& c, uint64_t addr, uint32_t value) const {
    ctx.get_cluster().write_reg(&value, tt_cxy_pair(chip, c.tile.x, c.tile.y), addr);
}

namespace {

constexpr size_t kStateMaxBytes = 4096;
constexpr const char* kStateMagic = "tt_metal_dram_controller_state 1";

const char* arch_name(dc::Arch arch) {
    switch (arch) {
        case dc::Arch::BLACKHOLE: return "blackhole";
        case dc::Arch::WORMHOLE: return "wormhole";
        case dc::Arch::QUASAR: return "quasar";
    }
    return "unknown";
}

// A directory only the caller can use: $XDG_RUNTIME_DIR, else one per user in the temp directory.
std::optional<std::filesystem::path> state_directory() {
    const auto private_to_caller = [](const std::filesystem::path& dir) {
        struct stat st{};
        return lstat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == geteuid() && (st.st_mode & 077) == 0;
    };
    if (const char* runtime = std::getenv("XDG_RUNTIME_DIR"); runtime != nullptr && *runtime != '\0') {
        if (private_to_caller(runtime)) {
            return std::filesystem::path(runtime);
        }
    }
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / fmt::format("tt_metal_{}", geteuid());
    mkdir(dir.c_str(), 0700);
    if (private_to_caller(dir)) {
        return dir;
    }
    return std::nullopt;
}

// One file per card and architecture, so a later process finds what a process that died with the controllers open could
// not put back. Empty when there is no private directory.
std::filesystem::path state_path_of(MetalContext& ctx, ChipId chip, dc::Arch arch) {
    const auto& ids = ctx.get_cluster().get_unique_chip_ids();
    const auto it = ids.find(chip);
    const auto dir = state_directory();
    if (it == ids.end() || !dir) {
        return {};
    }
    return *dir / fmt::format("dram_controller_{}_{:016x}.state", arch_name(arch), it->second);
}

std::string state_header(MetalContext& ctx, ChipId chip, dc::Arch arch) {
    return fmt::format(
        "{}\n{} {:016x}\n", kStateMagic, arch_name(arch), ctx.get_cluster().get_unique_chip_ids().at(chip));
}

}  // namespace

void write_private_file(const std::filesystem::path& path, const std::string& bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        throw std::runtime_error(fmt::format("cannot create {}: {}", path.string(), std::strerror(errno)));
    }
    bool ok = true;
    for (size_t done = 0; ok && done < bytes.size();) {
        const ssize_t n = ::write(fd, bytes.data() + done, bytes.size() - done);
        ok = n > 0;
        done += ok ? static_cast<size_t>(n) : 0;
    }
    ok = ok && ::fsync(fd) == 0;
    ok = (::close(fd) == 0) && ok;
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw std::runtime_error(fmt::format("cannot write {}", path.string()));
    }
}

std::optional<std::string> read_private_file(const std::filesystem::path& path, size_t max_bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return std::nullopt;
    }
    struct stat st{};
    std::string bytes;
    bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() && (st.st_mode & 077) == 0 &&
              st.st_size >= 0 && static_cast<size_t>(st.st_size) <= max_bytes;
    if (ok) {
        bytes.resize(static_cast<size_t>(st.st_size));
        ok = ::read(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
    }
    ::close(fd);
    return ok ? std::optional<std::string>(bytes) : std::nullopt;
}

// Fails, and so turns the capture off, when the values cannot be put on disk: without them a crash would leave the
// controllers in the capture state for good.
void ControllerCapture::save_state(const std::string& header) const {
    if (state_path_.empty()) {
        throw std::runtime_error("no private directory for the recovery file");
    }
    std::ostringstream content;
    content << header;
    for (const Controller& c : controllers_) {
        content << c.tile.channel << " " << c.tile.x << " " << c.tile.y << " " << c.saved_interval << " "
                << c.saved_axi_control << "\n";
    }
    write_private_file(state_path_, content.str());
}

void ControllerCapture::forget_state() const {
    std::error_code ec;
    if (!state_path_.empty()) {
        std::filesystem::remove(state_path_, ec);
    }
}

// Applies what a crashed process left. An entry is used only when it names a tile and channel of this device, the
// controller still runs the capture's interval (a card reset changed it otherwise) and its AXI control differs from the
// saved word in the clock gating bits alone.
void ControllerCapture::recover(MetalContext& ctx, ChipId chip, dc::Arch arch, const std::vector<ChannelTile>& tiles) {
    const auto layout = controller_layout(arch);
    if (!layout) {
        return;
    }
    state_path_ = state_path_of(ctx, chip, arch);
    std::error_code ec;
    if (state_path_.empty() ||
        std::filesystem::symlink_status(state_path_, ec).type() == std::filesystem::file_type::not_found) {
        return;
    }
    const ControllerLayout& l = *layout;
    uint32_t restored = 0;
    if (const auto bytes = read_private_file(state_path_, kStateMaxBytes)) {
        std::istringstream in(*bytes);
        std::string expected = state_header(ctx, chip, arch);
        std::string header(expected.size(), '\0');
        in.read(header.data(), static_cast<std::streamsize>(header.size()));
        if (in && header == expected) {
            Controller c;
            while (in >> c.tile.channel >> c.tile.x >> c.tile.y >> c.saved_interval >> c.saved_axi_control) {
                const bool known = std::any_of(tiles.begin(), tiles.end(), [&](const ChannelTile& t) {
                    return t.channel == c.tile.channel && t.x == c.tile.x && t.y == c.tile.y;
                });
                if (!known || (c.saved_axi_control & l.axi_reset_bits) != l.axi_reset_bits ||
                    read(ctx, chip, c, l.register_window | l.interval) != CONTROLLER_INTERVAL) {
                    continue;
                }
                const uint32_t axi_now = read(ctx, chip, c, l.register_window | l.axi_control);
                if (!axi_control_matches_saved(c.saved_axi_control, axi_now, l)) {
                    continue;
                }
                write(ctx, chip, c, l.register_window | l.interval, c.saved_interval);
                write(ctx, chip, c, l.register_window | l.axi_control, c.saved_axi_control);
                restored++;
            }
        }
    } else {
        log_warning(
            tt::LogMetal,
            "TT_METAL_PROFILE_DRAM_COUNTERS: ignoring the controller recovery file {}, it is not a small file of this "
            "user",
            state_path_.string());
    }
    forget_state();
    if (restored != 0) {
        log_warning(
            tt::LogMetal,
            "TT_METAL_PROFILE_DRAM_COUNTERS: restored {} memory controllers of device {} that an earlier process left "
            "in the capture state",
            restored,
            chip);
    }
}

// Not every tile of a channel reaches the controller registers, so each channel uses the first tile that does.
void ControllerCapture::find(MetalContext& ctx, ChipId chip, dc::Arch arch, const std::vector<ChannelTile>& tiles) {
    controllers_.clear();
    const auto layout = controller_layout(arch);
    if (!layout) {
        return;
    }
    size_t first = 0;
    while (first < tiles.size()) {
        size_t last = first;
        while (last < tiles.size() && tiles[last].channel == tiles[first].channel) {
            last++;
        }
        std::vector<uint32_t> axi_control;
        for (size_t i = first; i < last; i++) {
            Controller c;
            c.tile = tiles[i];
            axi_control.push_back(read(ctx, chip, c, layout->register_window | layout->axi_control));
        }
        if (const auto port = answering_port(axi_control, *layout)) {
            Controller c;
            c.tile = tiles[first + *port];
            controllers_.push_back(c);
        }
        first = last;
    }
}

void ControllerCapture::disable(const std::exception& e) {
    log_warning(
        tt::LogMetal,
        "TT_METAL_PROFILE_DRAM_CONTROLLER: accessing the memory controllers failed ({}), controller capture is off",
        e.what());
    controllers_.clear();
    open_ = false;
}

// The firmware values go to the state file before anything is written, and a controller is marked open once its
// values are saved.
void ControllerCapture::open(MetalContext& ctx, ChipId chip, dc::Arch arch) {
    const ControllerLayout l = *controller_layout(arch);
    for (Controller& c : controllers_) {
        c.saved_interval = read(ctx, chip, c, l.register_window | l.interval);
        c.saved_axi_control = read(ctx, chip, c, l.register_window | l.axi_control);
    }
    save_state(state_header(ctx, chip, arch));
    open_ = true;
    for (Controller& c : controllers_) {
        c.open = true;
        write(ctx, chip, c, l.register_window | l.axi_control, c.saved_axi_control & ~l.axi_dynamic_gate_bits);
        write(ctx, chip, c, l.register_window | l.interval, 0);
        write(ctx, chip, c, l.register_window | l.interval, CONTROLLER_INTERVAL);
    }
}

void ControllerCapture::restore(MetalContext& ctx, ChipId chip, const ControllerLayout& l, Controller& c) const {
    c.open = false;
    if (capture_owns_interval(read(ctx, chip, c, l.register_window | l.interval))) {
        write(ctx, chip, c, l.register_window | l.interval, c.saved_interval);
    }
    const uint32_t axi_now = read(ctx, chip, c, l.register_window | l.axi_control);
    write(ctx, chip, c, l.register_window | l.axi_control, axi_control_to_restore(c.saved_axi_control, axi_now, l));
}

void ControllerCapture::abandon(MetalContext& ctx, ChipId chip, dc::Arch arch) {
    if (!open_) {
        return;
    }
    open_ = false;
    const ControllerLayout l = *controller_layout(arch);
    bool all_restored = true;
    for (Controller& c : controllers_) {
        if (!c.open) {
            continue;
        }
        try {
            restore(ctx, chip, l, c);
        } catch (const std::exception& e) {
            all_restored = false;
            log_warning(
                tt::LogMetal,
                "TT_METAL_PROFILE_DRAM_CONTROLLER: restoring memory controller {} of device {} failed ({})",
                c.tile.channel,
                chip,
                e.what());
        }
    }
    if (all_restored) {
        forget_state();
    }
}

// Writing a zero interval latches the counts of the interval in progress. The completion flag is the firmware's and
// is never read; a window as long as the shortest interval is flagged as possibly wrapped.
void ControllerCapture::close(
    MetalContext& ctx,
    ChipId chip,
    dc::Arch arch,
    uint64_t program_id,
    uint64_t seq,
    uint32_t flags,
    uint64_t elapsed_ns) {
    if (!open_) {
        return;
    }
    const ControllerLayout l = *controller_layout(arch);
    const std::vector<ControllerEntry> table = controller_table(arch);
    const uint32_t window_flags = flags | (elapsed_ns >= CONTROLLER_INTERVAL_MIN_NS ? FLAG_INTERVAL_WRAPPED : 0u);
    struct Counts {
        const Controller* controller;
        uint32_t flags;
        std::vector<uint32_t> values;
    };
    std::vector<Counts> counts;
    for (Controller& c : controllers_) {
        if (!c.open) {
            continue;
        }
        // The firmware set its own interval during the window: leave it and flag the counts as not the capture's.
        const bool preempted = read(ctx, chip, c, l.register_window | l.interval) != CONTROLLER_INTERVAL;
        if (!preempted) {
            write(ctx, chip, c, l.register_window | l.interval, 0);
        }
        std::vector<uint32_t> values(table.size());
        for (size_t i = 0; i < table.size(); i++) {
            values[i] = read(ctx, chip, c, l.register_window | table[i].address);
        }
        restore(ctx, chip, l, c);
        counts.push_back({&c, window_flags | (preempted ? dc::FLAG_CONTROLLER_PREEMPTED : 0u), std::move(values)});
    }
    open_ = false;
    forget_state();
    host_capture::write_log(CONTROLLER_LOG, dc::CONTROLLER_HEADER, [&](std::ostream& out) {
        for (const Counts& c : counts) {
            for (size_t i = 0; i < table.size(); i++) {
                if (c.values[i] != 0) {
                    out << chip << "," << program_id << "," << seq << "," << c.flags << "," << elapsed_ns << ","
                        << c.controller->tile.channel << "," << c.controller->tile.x << "," << c.controller->tile.y
                        << "," << table[i].name << "," << c.values[i] << "\n";
                }
            }
        }
    });
}

}  // namespace tt::tt_metal::dram_counters
