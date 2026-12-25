// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::umd {
class FirmwareTelemetryReader;
class TTDevice;
}  // namespace tt::umd

// C++ twin of tt_py_test_utils_common/aiclk_control.py: forces the Tensix clock (AICLK) and core voltage (VDD) of
// tt-metal devices through ARC messages for the DIDT V/F sweep, and samples their ARC telemetry. Its lines are the
// Python class's, byte for byte, except the telemetry interval warning (see AiclkController).
//
// The force goes through the chip's ARC firmware (tt-system-firmware smc_msg.h FORCE_AICLK) and holds until it is
// released (argument 0) or the board is reset. It overrides the firmware's own clock choice, including TDP/TDC/thermal
// throttling. Only chips with a PCIe (MMIO) connection can be addressed. Every readback waits for TIMER_HEARTBEAT to
// advance first: a read right after a force can otherwise still show the old clock or voltage.
namespace tt::tt_metal::didt {

inline constexpr uint32_t FORCE_AICLK = 0x33;  // argument: MHz, 0 releases the force
inline constexpr uint32_t FORCE_VDD = 0x39;    // argument: mV, 0 releases the force; must stay inside the VDD_LIMITS
inline constexpr uint32_t DEFAULT_TELEMETRY_INTERVAL_MS = 100;

// A Python dict keyed by device id, in insertion order: the controller's devices in the order it was given them.
template <typename T>
using DeviceMap = std::vector<std::pair<ChipId, T>>;

// THERM_TRIP_COUNT per device: (at the controller's start, now); nullopt where the firmware does not publish it.
using ThermTrips = DeviceMap<std::pair<std::optional<uint32_t>, std::optional<uint32_t>>>;

// tt-metal device id -> /dev/tenstorrent/<N>, from the cluster descriptor's chips_with_mmio.
std::map<ChipId, int> metal_id_to_pci_index();

// ASIC_TEMPERATURE is signed 16.16 fixed point, degrees C.
double decode_temperature(uint32_t raw);

// (min, median, max) of the values, or nullopt when there are none.
std::optional<std::array<double, 3>> summarize(std::vector<double> values);

// Python's text for the values these lines print: repr of a float ("10.0", "45.25"), format(x, ".<precision>f")
// (the exact binary value rounded half to even, as glibc's printf does too), and str of a list of ints ("[0, 25]").
std::string py_float(double x);
std::string py_fixed(double x, int precision);

template <typename T>
std::string py_list(const std::vector<T>& values) {
    std::string out = "[";
    for (size_t k = 0; k < values.size(); k++) {
        out += fmt::format("{}{}", k == 0 ? "" : ", ", values[k]);
    }
    return out + "]";
}

// AiclkController._summarize_step: the telemetry of one sweep step on one device.
struct StepTelemetry {
    size_t samples = 0;  // telemetry updates recorded
    // (min, median, max) over the step; set only when the step has samples and every device publishes the tag
    std::optional<std::array<double, 3>> aiclk, vcore_mv, tdp_w, tdc_a, temp_c;
    std::optional<int64_t> clock_held;  // updates within tolerance of the forced clock, while one is forced
    // Updates whose AICLK_ARB_MAX allowed less than the forced clock, per limiting arbiter in the order first seen
    std::optional<std::vector<std::pair<std::string, int64_t>>> fw_would_cap;
};

// Forces, verifies and releases AICLK and VDD on a set of tt-metal devices, and samples their telemetry.
//
// As the Python class does through tt_umd (TTDevice.create(pci), init_tt_device()), it opens a TTDevice of its own on
// each chip's /dev/tenstorrent/<N>, next to tt-metal's, with UMD's safe API: a forced point can end in a thermal trip,
// which resets the chip and can drop it off the bus, and the safe API turns the SIGBUS of a read from it into an
// exception, so the controller still logs and releases. The calls are those of the bindings:
// TTDevice::send_device_command (arc_msg) and its FirmwareTelemetryReader (get_arc_telemetry_reader).
//
// Unlike the Python class it leaves the firmware's telemetry update interval at its default (100 ms): Python lowers it
// to 10 ms with TT_SMC_MSG_CHARACTERISATION (0xC6) submessage SET_TELEMETRY_UPDATE_INTERVAL (0x5 in byte 1 of word 0)
// through pyluwen, and UMD's C++ ARC messages carry only the low byte of word 0. It warns as the Python class does
// without pyluwen; readbacks are then slower and the step sampling coarser.
//
// Not thread safe: one thread at a time, apart from the step sampler, which runs on its own thread between
// start_step_sampling() and stop_step_sampling() while no force changes.
class AiclkController {
public:
    explicit AiclkController(
        const std::vector<ChipId>& device_ids,
        double settle_timeout_s = 10.0,
        int64_t tolerance_mhz = 1,
        int64_t vdd_tolerance_mv = 3);
    ~AiclkController();

    AiclkController(const AiclkController&) = delete;
    AiclkController& operator=(const AiclkController&) = delete;
    AiclkController(AiclkController&&) = delete;
    AiclkController& operator=(AiclkController&&) = delete;

    // Block until the firmware has published n new telemetry tables on every device, so the next read reflects what
    // happened before this call.
    void wait_for_updates(int64_t n = 1);

    // Current (AICLK MHz, VCORE mV) per device from ARC telemetry.
    DeviceMap<std::pair<uint32_t, uint32_t>> read();

    // Record the step tags on every device at every telemetry update, on a background thread, until
    // stop_step_sampling(). Call it only while no force is being changed.
    void start_step_sampling();

    // Stop the step sampler; the step's telemetry per device, or nullopt if none was running.
    std::optional<DeviceMap<StepTelemetry>> stop_step_sampling();

    ThermTrips therm_trips();

    // Refuse any clock that is not positive or is above a device's fmax (AICLK_LIMIT_MAX), before forcing it.
    // Throws std::invalid_argument.
    void check_clocks(const std::vector<uint32_t>& freqs_mhz) const;

    // Force AICLK to mhz on every device, wait until telemetry reports it on all of them and VCORE has settled at the
    // firmware's voltage for that clock; returns (AICLK, VCORE) per device.
    DeviceMap<std::pair<uint32_t, uint32_t>> set_clock(uint32_t mhz);

    // Force VDD so that telemetry VCORE reads the target on each device (correcting the setpoint once by the readback
    // error); returns the VCORE readback. Refuses targets outside a chip's VDD_LIMITS.
    DeviceMap<uint32_t> set_vdd(const DeviceMap<int64_t>& targets_mv);

    // Hand VDD back to the firmware's V/F curve on every device and wait for VCORE to settle.
    DeviceMap<uint32_t> release_vdd();

    // Stop sampling and release both forces on every device. Never throws; logs failures, and a THERM_TRIP_COUNT rise
    // as an error.
    void release() noexcept;

    bool vdd_forced() const { return vdd_forced_; }

private:
    struct Device {
        ChipId id = 0;
        int pci = 0;
        std::shared_ptr<tt::umd::TTDevice> dev;  // shared with a sampler thread that stop_sampler() left behind
        tt::umd::FirmwareTelemetryReader* tel = nullptr;  // owned by dev
    };
    struct Sampler;  // state shared with the sampling thread

    static constexpr double SETTLE_WINDOW_S = 0.2;  // a ramp slower than 2 mV per window would otherwise look settled

    const Device& device(ChipId device_id) const;
    DeviceMap<std::optional<uint32_t>> read_tag_all(uint8_t tag);
    std::vector<uint32_t> heartbeats();
    void msg(ChipId device_id, uint32_t code, int64_t arg, std::string_view what);
    DeviceMap<uint32_t> settled_vcore();
    StepTelemetry summarize_step(const std::vector<std::vector<uint32_t>>& samples) const;
    std::shared_ptr<Sampler> stop_sampler();

    double settle_timeout_s_;
    int64_t tolerance_mhz_;
    int64_t vdd_tolerance_mv_;
    std::vector<Device> devices_;
    DeviceMap<std::pair<int64_t, int64_t>> vdd_limits_;  // (min, max) mV
    DeviceMap<uint32_t> aiclk_limit_max_;  // chip fmax, MHz: FORCE_AICLK bypasses every throttler, so never above it
    std::optional<uint32_t> forced_mhz_;
    bool vdd_forced_ = false;
    // A thermal trip resets the chip through the board controller, which then counts it; the count survives the chip
    // reset, so a rise between here and release() means a forced point ended in a thermal reset.
    DeviceMap<std::optional<uint32_t>> therm_trips_start_;
    // Step tags every device publishes (name, tag); AICLK_ARB_MAX is in firmware 19.5+
    std::vector<std::pair<std::string_view, uint8_t>> step_tags_;
    bool arbiter_named_ = false;  // the limiting arbiter is packed into AICLK_ARB_MAX's upper half only from 19.7
    double telemetry_interval_ms_ = DEFAULT_TELEMETRY_INTERVAL_MS;
    std::shared_ptr<Sampler> sampler_;
    std::thread sampler_thread_;
};

}  // namespace tt::tt_metal::didt
