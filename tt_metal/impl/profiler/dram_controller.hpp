// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/device_types.hpp>

#include "perf_counters/dram_counters_inventory.h"

namespace tt::tt_metal {
class MetalContext;
}

// The optional GDDR controller capture (TT_METAL_PROFILE_DRAM_CONTROLLER): one activity monitor interval of every
// controller around each slow-dispatch program. Register addresses are in gddr_mc_regs.h.
namespace tt::tt_metal::dram_counters {

struct ControllerEntry {
    const char* name;
    uint32_t address;
};

// Registers that frame a capture interval; has_value() is false on an architecture with no known controller map.
struct ControllerLayout {
    uint64_t register_window;        // OR-ed into every controller register address
    uint32_t interval;               // interval length in memory clocks; 0 stops counting and latches the counts
    uint32_t axi_control;            // AXI port resets and clock gating of the controller
    uint32_t axi_reset_bits;         // all set on a controller whose registers answer through a tile
    uint32_t axi_dynamic_gate_bits;  // a dynamically gated port's monitor stops counting with its clock
    uint32_t command_bytes;          // bytes a full read or write command moves
};

std::optional<ControllerLayout> controller_layout(llk::perf::dram::Arch arch);
std::vector<ControllerEntry> controller_table(llk::perf::dram::Arch arch);

// The longest controller interval, and the shortest time it can take at the fastest memory clock the bound allows.
// The clock the interval counts is not published: the bound is a conservative guess, not a specification.
inline constexpr uint32_t CONTROLLER_INTERVAL = 0xFFFFFFFFu;
inline constexpr uint64_t CONTROLLER_MAX_CLOCK_GHZ = 4;
inline constexpr uint64_t CONTROLLER_INTERVAL_MIN_NS = CONTROLLER_INTERVAL / CONTROLLER_MAX_CLOCK_GHZ;

// Index of the first tile whose controller registers answer, judged by the AXI control word read through each tile.
std::optional<size_t> answering_port(const std::vector<uint32_t>& axi_control, const ControllerLayout& layout);

// Whether a controller's AXI control word differs from the saved one in the clock gating bits alone, which is what a
// capture changes; any other difference means the firmware or a reset changed it since.
inline bool axi_control_matches_saved(uint32_t saved, uint32_t current, const ControllerLayout& l) {
    return ((saved ^ current) & ~l.axi_dynamic_gate_bits) == 0;
}

// Creates path exclusively with mode 0600 without following a link, writes bytes and syncs; throws on any failure.
void write_private_file(const std::filesystem::path& path, const std::string& bytes);

// The bytes of path when it is a regular file of the caller that nobody else can write and is at most max_bytes long.
std::optional<std::string> read_private_file(const std::filesystem::path& path, size_t max_bytes);

// The AXI control word to write back: the saved clock gating bits on top of what the controller holds now, so a change
// the firmware made to any other bit in the meantime stays.
inline uint32_t axi_control_to_restore(uint32_t saved, uint32_t current, const ControllerLayout& l) {
    return (current & ~l.axi_dynamic_gate_bits) | (saved & l.axi_dynamic_gate_bits);
}

// The interval values the capture itself writes; anything else means the firmware reprogrammed the controller.
inline bool capture_owns_interval(uint32_t interval) { return interval == CONTROLLER_INTERVAL || interval == 0; }

// A DRAM tile of a channel, in translated coordinates.
struct ChannelTile {
    uint32_t channel;
    uint32_t x;
    uint32_t y;
};

// The controllers of one device and what is needed to hand them back to the firmware.
class ControllerCapture {
public:
    bool empty() const { return controllers_.empty(); }

    // Reads the AXI control word through every tile and keeps, per channel, the first tile whose controller answers.
    void find(MetalContext& ctx, ChipId chip, llk::perf::dram::Arch arch, const std::vector<ChannelTile>& tiles);

    // Puts back the firmware values a process that died with the controllers open left in the state file.
    void recover(MetalContext& ctx, ChipId chip, llk::perf::dram::Arch arch, const std::vector<ChannelTile>& tiles);

    // Saves the firmware's interval and AXI clock gating, turns the gating off and starts one interval per controller.
    void open(MetalContext& ctx, ChipId chip, llk::perf::dram::Arch arch);

    // Latches and reads the counts, hands the controllers back and writes the rows of the launch.
    void close(
        MetalContext& ctx,
        ChipId chip,
        llk::perf::dram::Arch arch,
        uint64_t program_id,
        uint64_t seq,
        uint32_t flags,
        uint64_t elapsed_ns);

    // Hands every open controller back without reading its counts, after a failure.
    void abandon(MetalContext& ctx, ChipId chip, llk::perf::dram::Arch arch);

    // Turns the capture off for this device.
    void disable(const std::exception& e);

private:
    struct Controller {
        ChannelTile tile{};  // a tile whose controller registers answer
        uint32_t saved_interval = 0;
        uint32_t saved_axi_control = 0;
        bool open = false;  // its firmware values are saved and not yet written back
    };

    uint32_t read(MetalContext& ctx, ChipId chip, const Controller& c, uint64_t addr) const;
    void write(MetalContext& ctx, ChipId chip, const Controller& c, uint64_t addr, uint32_t value) const;
    void save_state(const std::string& header) const;
    void forget_state() const;
    // Writes back the saved interval unless the firmware has set its own, and the saved gating bits.
    void restore(MetalContext& ctx, ChipId chip, const ControllerLayout& l, Controller& c) const;

    std::vector<Controller> controllers_;
    bool open_ = false;
    std::filesystem::path state_path_;  // where the firmware values wait while the controllers are open
};

}  // namespace tt::tt_metal::dram_counters
