// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "dram_controller.hpp"

#include <fstream>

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

// One file per card in the temp directory, so a later process finds what a process that died with the controllers
// open could not put back.
std::filesystem::path state_path_of(MetalContext& ctx, ChipId chip) {
    const auto& ids = ctx.get_cluster().get_unique_chip_ids();
    const auto it = ids.find(chip);
    if (it == ids.end()) {
        return {};
    }
    return std::filesystem::temp_directory_path() / fmt::format("tt_metal_dram_controller_{:016x}.state", it->second);
}

}  // namespace

void ControllerCapture::save_state() const {
    if (state_path_.empty()) {
        return;
    }
    std::ofstream out(state_path_, std::ios::trunc);
    for (const Controller& c : controllers_) {
        out << c.tile.x << " " << c.tile.y << " " << c.saved_interval << " " << c.saved_axi_control << "\n";
    }
}

void ControllerCapture::forget_state() const {
    std::error_code ec;
    if (!state_path_.empty()) {
        std::filesystem::remove(state_path_, ec);
    }
}

// A controller whose interval is no longer the capture's was reinitialized since (a card reset) and is left alone.
void ControllerCapture::recover(MetalContext& ctx, ChipId chip, dc::Arch arch, const std::vector<ChannelTile>&) {
    const auto layout = controller_layout(arch);
    if (!layout) {
        return;
    }
    state_path_ = state_path_of(ctx, chip);
    std::error_code ec;
    if (state_path_.empty() || !std::filesystem::exists(state_path_, ec)) {
        return;
    }
    const ControllerLayout& l = *layout;
    std::ifstream in(state_path_);
    Controller c;
    uint32_t restored = 0;
    while (in >> c.tile.x >> c.tile.y >> c.saved_interval >> c.saved_axi_control) {
        if (read(ctx, chip, c, l.register_window | l.interval) == CONTROLLER_INTERVAL) {
            write(ctx, chip, c, l.register_window | l.interval, c.saved_interval);
            write(ctx, chip, c, l.register_window | l.axi_control, c.saved_axi_control);
            restored++;
        }
    }
    std::filesystem::remove(state_path_, ec);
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
    save_state();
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
    write(ctx, chip, c, l.register_window | l.interval, c.saved_interval);
    write(ctx, chip, c, l.register_window | l.axi_control, c.saved_axi_control);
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
    const uint32_t row_flags = flags | (elapsed_ns >= CONTROLLER_INTERVAL_MIN_NS ? FLAG_INTERVAL_WRAPPED : 0u);
    std::vector<std::pair<const Controller*, std::vector<uint32_t>>> counts;
    for (Controller& c : controllers_) {
        if (!c.open) {
            continue;
        }
        write(ctx, chip, c, l.register_window | l.interval, 0);
        std::vector<uint32_t> values(table.size());
        for (size_t i = 0; i < table.size(); i++) {
            values[i] = read(ctx, chip, c, l.register_window | table[i].address);
        }
        restore(ctx, chip, l, c);
        counts.emplace_back(&c, std::move(values));
    }
    open_ = false;
    forget_state();
    host_capture::write_log(CONTROLLER_LOG, dc::CONTROLLER_HEADER, [&](std::ostream& out) {
        for (const auto& [c, values] : counts) {
            for (size_t i = 0; i < table.size(); i++) {
                if (values[i] != 0) {
                    out << chip << "," << program_id << "," << seq << "," << row_flags << "," << elapsed_ns << ","
                        << c->tile.channel << "," << c->tile.x << "," << c->tile.y << "," << table[i].name << ","
                        << values[i] << "\n";
                }
            }
        }
    });
}

}  // namespace tt::tt_metal::dram_counters
