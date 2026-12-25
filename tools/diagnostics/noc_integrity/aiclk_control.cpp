// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "aiclk_control.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/firmware_telemetry/firmware_telemetry_reader.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt-umd/types/communication_protocol.hpp>
#include <tt-umd/types/noc_id.hpp>
#include <tt-umd/types/telemetry.hpp>
#include <tt_stl/assert.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::didt {
namespace {

using tt::umd::TelemetryTag;

constexpr auto ARC_MSG_TIMEOUT = std::chrono::milliseconds(1000);
constexpr auto SAMPLER_JOIN_TIMEOUT = std::chrono::seconds(5);

// Telemetry recorded during each sweep step
constexpr std::array<std::pair<std::string_view, uint8_t>, 6> STEP_TAGS = {{
    {"AICLK", TelemetryTag::AICLK},
    {"VCORE", TelemetryTag::VCORE},
    {"TDP", TelemetryTag::TDP},
    {"TDC", TelemetryTag::TDC},
    {"ASIC_TEMPERATURE", TelemetryTag::ASIC_TEMPERATURE},
    {"AICLK_ARB_MAX", TelemetryTag::AICLK_ARB_MAX},
}};

// AICLK_ARB_MAX = allowed clock | (limiting arbiter << 16) (tt-system-firmware aiclk_ppm.h enum aiclk_arb_max)
constexpr std::array<std::string_view, 11> ARB_MAX_NAMES = {
    "fmax",
    "tdp",
    "fast_tdc",
    "tdc",
    "thermal",
    "board_power",
    "voltage",
    "gddr_thermal",
    "doppler_slow",
    "doppler_critical",
    "host_fmax",
};

// Python's time.time(): the deadlines and the VCORE settle window are wall-clock seconds there
double now_s() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

void sleep_s(double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); }

// Python's repr of a dict of device -> int
template <typename T>
std::string py_dict(const DeviceMap<T>& values) {
    std::string out = "{";
    for (size_t k = 0; k < values.size(); k++) {
        out += fmt::format("{}{}: {}", k == 0 ? "" : ", ", values[k].first, values[k].second);
    }
    return out + "}";
}

template <typename T>
const T& at(const DeviceMap<T>& values, ChipId device_id) {
    const auto it =
        std::find_if(values.begin(), values.end(), [&](const auto& entry) { return entry.first == device_id; });
    TT_FATAL(it != values.end(), "VF sweep: no entry for device {}", device_id);
    return it->second;
}

}  // namespace

std::map<ChipId, int> metal_id_to_pci_index() {
    std::map<ChipId, int> mapping;
    for (const auto& [chip, pci] : MetalContext::instance().get_cluster().get_cluster_desc()->get_chips_with_mmio()) {
        mapping[chip] = pci;
    }
    return mapping;
}

double decode_temperature(uint32_t raw) { return static_cast<int32_t>(raw) / 65536.0; }

std::optional<std::array<double, 3>> summarize(std::vector<double> values) {
    if (values.empty()) {
        return std::nullopt;
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    const double median = n % 2 == 1 ? values[n / 2] : (values[(n / 2) - 1] + values[n / 2]) / 2;
    return std::array<double, 3>{values.front(), median, values.back()};
}

std::string py_float(double x) {
    // fmt's shortest round-trip form switches to an exponent where repr does (outside 1e-4 to 1e16); repr adds ".0"
    std::string out = fmt::format("{}", x);
    if (out.find_first_of(".en") == std::string::npos) {
        out += ".0";
    }
    return out;
}

std::string py_fixed(double x, int precision) {
    const int size = std::snprintf(nullptr, 0, "%.*f", precision, x);
    std::string out(static_cast<size_t>(std::max(size, 0)), '\0');
    std::snprintf(out.data(), out.size() + 1, "%.*f", precision, x);
    return out;
}

struct AiclkController::Sampler {
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false;
    bool done = false;
    std::vector<std::vector<std::vector<uint32_t>>> samples;  // per device, per update: the step tags' values
    std::vector<std::string> errors;
};

AiclkController::AiclkController(
    const std::vector<ChipId>& device_ids, double settle_timeout_s, int64_t tolerance_mhz, int64_t vdd_tolerance_mv) :
    settle_timeout_s_(settle_timeout_s), tolerance_mhz_(tolerance_mhz), vdd_tolerance_mv_(vdd_tolerance_mv) {
    const std::map<ChipId, int> id_to_pci = metal_id_to_pci_index();
    std::vector<ChipId> missing;
    for (const ChipId d : device_ids) {
        if (!id_to_pci.contains(d)) {
            missing.push_back(d);
        }
    }
    if (!missing.empty()) {
        throw std::runtime_error(fmt::format(
            "VF sweep: devices {} have no PCIe connection, so their clock cannot be forced", py_list(missing)));
    }

    for (const ChipId device_id : device_ids) {
        if (std::any_of(devices_.begin(), devices_.end(), [&](const Device& d) { return d.id == device_id; })) {
            continue;  // a device listed twice is one device, as in the Python class's dict
        }
        const int pci = id_to_pci.at(device_id);
        std::shared_ptr<tt::umd::TTDevice> dev =
            tt::umd::TTDevice::create(pci, tt::umd::IODeviceType::PCIe, /*use_safe_api=*/true);
        dev->init_tt_device();
        tt::umd::FirmwareTelemetryReader* tel = dev->get_firmware_telemetry_reader();
        devices_.push_back(Device{device_id, pci, std::move(dev), tel});
        const uint32_t limits = tel->read_entry(TelemetryTag::VDD_LIMITS);  // vdd_max << 16 | vdd_min, mV
        vdd_limits_.emplace_back(device_id, std::pair<int64_t, int64_t>(limits & 0xFFFF, limits >> 16));
        if (!tel->is_entry_available(TelemetryTag::AICLK_LIMIT_MAX)) {
            throw std::runtime_error(fmt::format(
                "VF sweep: device {} does not report AICLK_LIMIT_MAX, so a forced clock cannot be checked against its "
                "fmax; update the firmware",
                device_id));
        }
        aiclk_limit_max_.emplace_back(device_id, tel->read_entry(TelemetryTag::AICLK_LIMIT_MAX));
    }
    therm_trips_start_ = read_tag_all(TelemetryTag::THERM_TRIP_COUNT);
    for (const auto& [name, tag] : STEP_TAGS) {
        const DeviceMap<std::optional<uint32_t>> values = read_tag_all(tag);
        if (std::all_of(values.begin(), values.end(), [](const auto& v) { return v.second.has_value(); })) {
            step_tags_.emplace_back(name, tag);
        }
    }
    std::vector<std::pair<uint32_t, uint32_t>> bundles;  // (major, minor) of each device's firmware bundle
    for (const auto& [d, v] : read_tag_all(TelemetryTag::FLASH_BUNDLE_VERSION)) {
        if (v) {
            bundles.emplace_back((*v >> 24) & 0xFF, (*v >> 16) & 0xFF);
        }
    }
    arbiter_named_ =
        !bundles.empty() && *std::min_element(bundles.begin(), bundles.end()) >= std::pair<uint32_t, uint32_t>(19, 7);
    // The Python class lowers the telemetry interval here, through pyluwen; see the class comment
    log_warning(
        tt::LogTest,
        "VF sweep: UMD's C++ ARC messages cannot carry the telemetry interval submessage, telemetry stays at the "
        "firmware default ({} ms); readbacks are slower",
        DEFAULT_TELEMETRY_INTERVAL_MS);
}

AiclkController::~AiclkController() {
    if (sampler_ != nullptr) {
        stop_sampler();
    }
}

const AiclkController::Device& AiclkController::device(ChipId device_id) const {
    const auto it = std::find_if(devices_.begin(), devices_.end(), [&](const Device& d) { return d.id == device_id; });
    TT_FATAL(it != devices_.end(), "VF sweep: device {} is not one of the forced devices", device_id);
    return *it;
}

// --- telemetry -------------------------------------------------------------------------------------------------

DeviceMap<std::optional<uint32_t>> AiclkController::read_tag_all(uint8_t tag) {
    DeviceMap<std::optional<uint32_t>> out;
    for (const Device& d : devices_) {
        std::optional<uint32_t> value;
        if (d.tel->is_entry_available(tag)) {
            value = d.tel->read_entry(tag);
        }
        out.emplace_back(d.id, value);
    }
    return out;
}

std::vector<uint32_t> AiclkController::heartbeats() {
    std::vector<uint32_t> out;
    out.reserve(devices_.size());
    for (const Device& d : devices_) {
        out.push_back(d.tel->read_entry(TelemetryTag::TIMER_HEARTBEAT));
    }
    return out;
}

void AiclkController::wait_for_updates(int64_t n) {
    const std::vector<uint32_t> start = heartbeats();
    const double poll_s = std::max(telemetry_interval_ms_ / 4000.0, 0.0005);
    const double deadline = now_s() + settle_timeout_s_;
    while (true) {
        const std::vector<uint32_t> now = heartbeats();
        bool updated = true;
        for (size_t k = 0; k < now.size(); k++) {
            // signed, as in Python: a heartbeat that restarted (chip reset) is no update
            updated = updated && static_cast<int64_t>(now[k]) - static_cast<int64_t>(start[k]) >= n;
        }
        if (updated) {
            return;
        }
        if (now_s() > deadline) {
            DeviceMap<uint32_t> readings;
            for (size_t k = 0; k < now.size(); k++) {
                readings.emplace_back(devices_[k].id, now[k]);
            }
            throw std::runtime_error(fmt::format(
                "VF sweep: telemetry did not update within {} s: {}", py_float(settle_timeout_s_), py_dict(readings)));
        }
        sleep_s(poll_s);
    }
}

DeviceMap<std::pair<uint32_t, uint32_t>> AiclkController::read() {
    DeviceMap<std::pair<uint32_t, uint32_t>> out;
    for (const Device& d : devices_) {
        const uint32_t aiclk = d.tel->read_entry(TelemetryTag::AICLK);
        out.emplace_back(d.id, std::pair<uint32_t, uint32_t>(aiclk, d.tel->read_entry(TelemetryTag::VCORE)));
    }
    return out;
}

void AiclkController::start_step_sampling() {
    TT_FATAL(sampler_ == nullptr, "step sampler already running");
    auto state = std::make_shared<Sampler>();
    state->samples.resize(devices_.size());
    std::vector<uint8_t> tags;
    tags.reserve(step_tags_.size());
    for (const auto& [name, tag] : step_tags_) {
        tags.push_back(tag);
    }
    // One pass reads 7 tags per device over PCIe: poll at most once per telemetry update and at most ~2.8k reads/s,
    // whatever the device count, so the sampler does not change the load it measures.
    const auto poll = std::chrono::duration<double>(
        std::max(telemetry_interval_ms_ / 1000.0, 0.0025 * static_cast<double>(devices_.size())));

    // The thread shares its state and the device handles: stop_sampler() may leave behind a thread whose read never
    // returns
    sampler_thread_ = std::thread([state, devices = devices_, tags, poll] {
        std::vector<std::optional<uint32_t>> last(devices.size());
        std::unique_lock lock(state->mutex);
        while (!state->stop) {
            lock.unlock();
            bool give_up = false;
            for (size_t k = 0; k < devices.size() && !give_up; k++) {
                const Device& d = devices[k];
                try {
                    const uint32_t hb = d.tel->read_entry(TelemetryTag::TIMER_HEARTBEAT);
                    if (last[k] != hb) {
                        last[k] = hb;
                        std::vector<uint32_t> sample;
                        sample.reserve(tags.size());
                        for (const uint8_t tag : tags) {
                            sample.push_back(d.tel->read_entry(tag));
                        }
                        const std::lock_guard guard(state->mutex);
                        state->samples[k].push_back(std::move(sample));
                    }
                } catch (const std::exception& e) {  // one failed read must not end the step's sampling
                    const std::lock_guard guard(state->mutex);
                    state->errors.push_back(fmt::format("device {}: {}", d.id, e.what()));
                    give_up = state->errors.size() > 100;
                }
            }
            lock.lock();
            if (give_up) {
                break;
            }
            state->cv.wait_for(lock, poll, [&] { return state->stop; });
        }
        state->done = true;
        lock.unlock();
        state->cv.notify_all();
    });
    sampler_ = std::move(state);
}

std::shared_ptr<AiclkController::Sampler> AiclkController::stop_sampler() {
    std::shared_ptr<Sampler> state = std::move(sampler_);
    bool done = false;
    {
        std::unique_lock lock(state->mutex);
        state->stop = true;
        state->cv.notify_all();
        done = state->cv.wait_for(lock, SAMPLER_JOIN_TIMEOUT, [&] { return state->done; });
    }
    if (done) {
        sampler_thread_.join();
    } else {
        sampler_thread_.detach();  // as the Python daemon thread: a read that hangs must not hang the caller too
    }
    return state;
}

std::optional<DeviceMap<StepTelemetry>> AiclkController::stop_step_sampling() {
    if (sampler_ == nullptr) {
        return std::nullopt;
    }
    const std::shared_ptr<Sampler> state = stop_sampler();
    std::vector<std::vector<std::vector<uint32_t>>> samples;
    std::vector<std::string> errors;
    {
        const std::lock_guard lock(state->mutex);
        samples = state->samples;
        errors = state->errors;
    }
    if (!errors.empty()) {
        log_warning(
            tt::LogTest,
            "VF sweep: {} telemetry reads failed during the step, first: {}",
            errors.size(),
            errors.front());
    }
    DeviceMap<StepTelemetry> out;
    for (size_t k = 0; k < devices_.size(); k++) {
        out.emplace_back(devices_[k].id, summarize_step(samples[k]));
    }
    return out;
}

StepTelemetry AiclkController::summarize_step(const std::vector<std::vector<uint32_t>>& samples) const {
    StepTelemetry out;
    out.samples = samples.size();
    if (samples.empty()) {
        return out;
    }
    const auto column = [&](std::string_view name) -> std::optional<size_t> {
        for (size_t c = 0; c < step_tags_.size(); c++) {
            if (step_tags_[c].first == name) {
                return c;
            }
        }
        return std::nullopt;
    };
    const auto summary = [&](std::string_view name, bool temperature) -> std::optional<std::array<double, 3>> {
        const std::optional<size_t> c = column(name);
        if (!c) {
            return std::nullopt;
        }
        std::vector<double> values;
        values.reserve(samples.size());
        for (const std::vector<uint32_t>& s : samples) {
            values.push_back(temperature ? decode_temperature(s[*c]) : static_cast<double>(s[*c]));
        }
        return summarize(std::move(values));
    };
    out.aiclk = summary("AICLK", false);
    out.vcore_mv = summary("VCORE", false);
    out.tdp_w = summary("TDP", false);
    out.tdc_a = summary("TDC", false);
    out.temp_c = summary("ASIC_TEMPERATURE", true);
    if (!forced_mhz_ || *forced_mhz_ == 0) {
        return out;
    }
    const int64_t forced = *forced_mhz_;
    if (const std::optional<size_t> c = column("AICLK")) {
        int64_t held = 0;
        for (const std::vector<uint32_t>& s : samples) {
            held += std::abs(static_cast<int64_t>(s[*c]) - forced) <= tolerance_mhz_ ? 1 : 0;
        }
        out.clock_held = held;
    }
    if (const std::optional<size_t> c = column("AICLK_ARB_MAX")) {
        std::vector<std::pair<std::string, int64_t>> capped;
        for (const std::vector<uint32_t>& s : samples) {
            const uint32_t allowed = s[*c] & 0xFFFF;
            const uint32_t arb = s[*c] >> 16;
            if (allowed >= forced) {
                continue;
            }
            std::string name = "an arbiter";  // firmware before 19.7 does not say which
            if (arbiter_named_) {
                name = arb < ARB_MAX_NAMES.size() ? std::string(ARB_MAX_NAMES[arb]) : std::to_string(arb);
            }
            const auto it = std::find_if(capped.begin(), capped.end(), [&](const auto& e) { return e.first == name; });
            if (it == capped.end()) {
                capped.emplace_back(name, 1);
            } else {
                it->second++;
            }
        }
        out.fw_would_cap = std::move(capped);
    }
    return out;
}

ThermTrips AiclkController::therm_trips() {
    const DeviceMap<std::optional<uint32_t>> now = read_tag_all(TelemetryTag::THERM_TRIP_COUNT);
    ThermTrips out;
    for (size_t k = 0; k < devices_.size(); k++) {
        out.emplace_back(devices_[k].id, std::pair(therm_trips_start_[k].second, now[k].second));
    }
    return out;
}

// --- forces --------------------------------------------------------------------------------------------------

void AiclkController::msg(ChipId device_id, uint32_t code, int64_t arg, std::string_view what) {
    const Device& d = device(device_id);
    const tt::umd::DeviceCommandResult reply = d.dev->send_device_command(
        code, std::vector<uint32_t>{static_cast<uint32_t>(arg)}, ARC_MSG_TIMEOUT, tt::umd::get_selected_noc_id());
    if (reply.exit_code != 0) {
        throw std::runtime_error(fmt::format(
            "VF sweep: {} {} failed on device {} (/dev/tenstorrent/{}), ARC exit code {}",
            what,
            arg,
            device_id,
            d.pci,
            reply.exit_code));
    }
}

void AiclkController::check_clocks(const std::vector<uint32_t>& freqs_mhz) const {
    for (const uint32_t mhz : freqs_mhz) {
        DeviceMap<uint32_t> over;
        for (const auto& [d, f] : aiclk_limit_max_) {
            if (mhz > f) {
                over.emplace_back(d, f);
            }
        }
        if (mhz == 0 || !over.empty()) {
            const std::string fmax = over.empty() ? "" : fmt::format("; above fmax on devices {}", py_dict(over));
            throw std::invalid_argument(fmt::format(
                "VF sweep: AICLK {} MHz is not allowed{} (FORCE_AICLK bypasses the firmware's throttling)", mhz, fmax));
        }
    }
}

DeviceMap<std::pair<uint32_t, uint32_t>> AiclkController::set_clock(uint32_t mhz) {
    // Lowering the clock lowers the voltage after the clock (DVFS order), so VCORE is read only once it is steady
    check_clocks({mhz});
    for (const Device& d : devices_) {
        msg(d.id, FORCE_AICLK, mhz, "FORCE_AICLK MHz");
    }
    forced_mhz_ = mhz;
    const double deadline = now_s() + settle_timeout_s_;
    DeviceMap<std::pair<uint32_t, uint32_t>> readings;
    while (true) {
        wait_for_updates(1);
        readings = read();
        DeviceMap<uint32_t> off;  // AICLK of each device not at the forced clock
        for (const auto& [d, r] : readings) {
            if (std::abs(static_cast<int64_t>(r.first) - static_cast<int64_t>(mhz)) > tolerance_mhz_) {
                off.emplace_back(d, r.first);
            }
        }
        if (off.empty()) {
            break;
        }
        if (now_s() > deadline) {
            std::sort(off.begin(), off.end());
            std::string devices;
            for (size_t k = 0; k < off.size(); k++) {
                devices += fmt::format("{}{} (AICLK {} MHz)", k == 0 ? "" : ", ", off[k].first, off[k].second);
            }
            throw std::runtime_error(fmt::format(
                "VF sweep: AICLK did not reach {} MHz within {} s on devices {}",
                mhz,
                py_float(settle_timeout_s_),
                devices));
        }
    }
    const DeviceMap<uint32_t> vcore = settled_vcore();
    DeviceMap<std::pair<uint32_t, uint32_t>> out;
    for (size_t k = 0; k < devices_.size(); k++) {
        out.emplace_back(devices_[k].id, std::pair(readings[k].second.first, vcore[k].second));
    }
    return out;
}

DeviceMap<uint32_t> AiclkController::settled_vcore() {
    // VCORE once every device's readings from new telemetry tables agree within 2 mV over at least 3 updates and
    // SETTLE_WINDOW_S. Each reading comes from a new table, so readings from before the last force cannot make it look
    // settled. On timeout the last readings are returned with a warning.
    wait_for_updates(1);  // the first table after the force may predate it
    std::vector<std::deque<std::pair<double, uint32_t>>> history(devices_.size());  // (time, VCORE)
    const auto latest = [&] {
        DeviceMap<uint32_t> out;
        for (size_t k = 0; k < devices_.size(); k++) {
            out.emplace_back(devices_[k].id, history[k].back().second);
        }
        return out;
    };
    const double deadline = now_s() + settle_timeout_s_;
    while (true) {
        wait_for_updates(1);
        const double now = now_s();
        const DeviceMap<std::pair<uint32_t, uint32_t>> readings = read();
        for (size_t k = 0; k < devices_.size(); k++) {
            std::deque<std::pair<double, uint32_t>>& h = history[k];
            h.emplace_back(now, readings[k].second.second);
            // keep the newest readings that cover the window, plus at least 3
            while (h.size() > 3 && now - h[1].first >= SETTLE_WINDOW_S) {
                h.pop_front();
            }
        }
        const bool settled = std::all_of(history.begin(), history.end(), [](const auto& h) {
            if (h.size() < 3 || h.back().first - h.front().first < SETTLE_WINDOW_S) {
                return false;
            }
            const auto [lo, hi] = std::minmax_element(
                h.begin(), h.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
            return hi->second - lo->second <= 2;
        });
        if (settled) {
            return latest();
        }
        if (now_s() > deadline) {
            std::string text = "{";
            for (size_t k = 0; k < devices_.size(); k++) {
                text += fmt::format("{}{}: [", k == 0 ? "" : ", ", devices_[k].id);
                for (size_t j = 0; j < history[k].size(); j++) {
                    text += fmt::format(
                        "{}({}, {})", j == 0 ? "" : ", ", py_float(history[k][j].first), history[k][j].second);
                }
                text += "]";
            }
            text += "}";
            log_warning(tt::LogTest, "VF sweep: VCORE still moving after {} s: {}", py_float(settle_timeout_s_), text);
            return latest();
        }
    }
}

DeviceMap<uint32_t> AiclkController::set_vdd(const DeviceMap<int64_t>& targets_mv) {
    // Telemetry reads a little above the FORCE_VDD setpoint, so the setpoint is corrected once by the readback error
    for (const auto& [d, mv] : targets_mv) {
        const auto [lo, hi] = at(vdd_limits_, d);
        if (mv < lo || mv > hi) {
            throw std::runtime_error(fmt::format(
                "VF sweep: VDD target {} mV on device {} is outside its VDD_LIMITS {}-{} mV", mv, d, lo, hi));
        }
    }
    const DeviceMap<int64_t>& setpoints = targets_mv;
    for (const auto& [d, mv] : setpoints) {
        msg(d, FORCE_VDD, mv, "FORCE_VDD mV");
    }
    vdd_forced_ = true;
    DeviceMap<uint32_t> readback = settled_vcore();
    const auto read_mv = [&](ChipId d) { return static_cast<int64_t>(at(readback, d)); };
    DeviceMap<int64_t> corrected;
    for (const auto& [d, mv] : targets_mv) {
        if (std::abs(read_mv(d) - mv) > vdd_tolerance_mv_) {
            const auto [lo, hi] = at(vdd_limits_, d);
            corrected.emplace_back(d, std::min(hi, std::max(lo, at(setpoints, d) + mv - read_mv(d))));
        }
    }
    if (!corrected.empty()) {
        DeviceMap<int64_t> by_device = corrected;
        std::sort(by_device.begin(), by_device.end());
        std::string devices;
        for (size_t k = 0; k < by_device.size(); k++) {
            const auto& [d, sp] = by_device[k];
            devices += fmt::format(
                "{}device {} {} -> {} mV (read {} mV)", k == 0 ? "" : ", ", d, at(setpoints, d), sp, read_mv(d));
        }
        log_info(tt::LogTest, "VF sweep: VCORE setpoint corrected for the telemetry offset: {}", devices);
        for (const auto& [d, sp] : corrected) {
            msg(d, FORCE_VDD, sp, "FORCE_VDD mV");
        }
        readback = settled_vcore();
    }
    DeviceMap<int64_t> off;  // VCORE readback of each device still off its target
    for (const auto& [d, mv] : targets_mv) {
        if (std::abs(read_mv(d) - mv) > vdd_tolerance_mv_) {
            off.emplace_back(d, read_mv(d));
        }
    }
    if (!off.empty()) {
        std::sort(off.begin(), off.end());
        std::string devices;
        for (size_t k = 0; k < off.size(); k++) {
            const auto& [d, v] = off[k];
            devices += fmt::format("{}{} ({} mV, target {} mV)", k == 0 ? "" : ", ", d, v, at(targets_mv, d));
        }
        log_warning(tt::LogTest, "VF sweep: VCORE readback off target after correction on devices {}", devices);
    }
    return readback;
}

DeviceMap<uint32_t> AiclkController::release_vdd() {
    for (const Device& d : devices_) {
        msg(d.id, FORCE_VDD, 0, "FORCE_VDD release");
    }
    vdd_forced_ = false;
    return settled_vcore();
}

void AiclkController::release() noexcept {
    try {
        stop_step_sampling();
    } catch (const std::exception& e) {
        log_error(tt::LogTest, "VF sweep: stopping the telemetry sampler failed: {}", e.what());
    }
    for (const Device& d : devices_) {
        for (const auto& [code, what] : {std::pair(FORCE_VDD, "VDD"), std::pair(FORCE_AICLK, "AICLK")}) {
            try {
                const tt::umd::DeviceCommandResult reply = d.dev->send_device_command(
                    code, std::vector<uint32_t>{0}, ARC_MSG_TIMEOUT, tt::umd::get_selected_noc_id());
                if (reply.exit_code != 0) {
                    log_error(
                        tt::LogTest,
                        "VF sweep: releasing {} on device {} returned ARC exit code {}",
                        what,
                        d.id,
                        reply.exit_code);
                }
            } catch (const std::exception& e) {  // keep releasing the others
                log_error(
                    tt::LogTest,
                    "VF sweep: releasing {} on device {} (/dev/tenstorrent/{}) failed: {}",
                    what,
                    d.id,
                    d.pci,
                    e.what());
            }
        }
    }
    forced_mhz_.reset();
    vdd_forced_ = false;
    try {
        for (const auto& [d, trips] : therm_trips()) {
            const auto& [start, now] = trips;
            if (start && now && *now > *start) {
                log_error(
                    tt::LogTest,
                    "VF sweep: THERM_TRIP_COUNT on device {} rose from {} to {}: a forced point ended in a thermal "
                    "trip and chip reset",
                    d,
                    *start,
                    *now);
            }
        }
    } catch (const std::exception& e) {
        log_error(tt::LogTest, "VF sweep: reading THERM_TRIP_COUNT failed: {}", e.what());
    }
}

}  // namespace tt::tt_metal::didt
