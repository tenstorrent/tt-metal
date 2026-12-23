// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "vf_sweep.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_metal::didt {
namespace {

std::string join(const std::vector<std::string>& parts, std::string_view sep) {
    std::string out;
    for (size_t k = 0; k < parts.size(); k++) {
        out += (k == 0 ? "" : std::string(sep)) + parts[k];
    }
    return out;
}

template <typename T>
std::vector<T> sorted(std::vector<T> values) {
    std::sort(values.begin(), values.end());
    return values;
}

// (min, max) of a dict's values
template <typename T>
std::pair<T, T> value_range(const DeviceMap<T>& values) {
    TT_FATAL(!values.empty(), "VF sweep: no devices");
    const auto [lo, hi] = std::minmax_element(
        values.begin(), values.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    return {lo->second, hi->second};
}

// Python's min() and max() of a list, which raise on an empty one
int64_t py_min(const std::vector<int64_t>& values) {
    if (values.empty()) {
        throw std::invalid_argument("min() iterable argument is empty");
    }
    return *std::min_element(values.begin(), values.end());
}

int64_t py_max(const std::vector<int64_t>& values) {
    if (values.empty()) {
        throw std::invalid_argument("max() iterable argument is empty");
    }
    return *std::max_element(values.begin(), values.end());
}

std::string py_optional(const std::optional<int64_t>& value) { return value ? std::to_string(*value) : "None"; }

// OpTestBase._wilson: the 95 % Wilson score interval for k failures in n checks, in Python's order of operations
std::pair<double, double> wilson(int64_t k, int64_t n) {
    constexpr double z = 1.96;
    if (n == 0) {
        return {0.0, 1.0};
    }
    const auto nf = static_cast<double>(n);
    const double p = static_cast<double>(k) / nf;
    const double d = 1 + z * z / nf;
    const double c = (p + z * z / (2 * nf)) / d;
    // Python's ** 0.5 is libm's pow, which may differ from sqrt in the last bit
    const double h = z * std::pow(p * (1 - p) / nf + z * z / (4 * nf * nf), 0.5) / d;
    return {std::max(0.0, c - h), std::min(1.0, c + h)};
}

// OpTestBase._ci_text. Python's format(x, ".0%") is format(x * 100, ".0f") followed by "%".
std::string ci_text(int64_t k, int64_t n) {
    const auto [lo, hi] = wilson(k, n);
    return fmt::format("[{}%-{}%]", py_fixed(lo * 100, 0), py_fixed(hi * 100, 0));
}

// OpTestBase._step_telemetry_text: the telemetry of one step on one device: VCORE, temperature, TDC, TDP over the
// step, how many updates held the forced clock, and whether the firmware would have throttled (forced clock above
// what its arbiters allow).
std::string step_telemetry_text(const StepTelemetry* tel) {
    if (tel == nullptr || tel->samples == 0) {
        return "no telemetry samples";
    }
    std::vector<std::string> parts;
    const auto part = [&](std::string_view name,
                          const std::optional<std::array<double, 3>>& t,
                          std::string_view unit,
                          int precision) {
        if (t) {
            parts.push_back(fmt::format(
                "{} {}/{}/{}{}",
                name,
                py_fixed((*t)[0], precision),
                py_fixed((*t)[1], precision),
                py_fixed((*t)[2], precision),
                unit));
        }
    };
    part("VCORE", tel->vcore_mv, " mV", 0);
    part("temp", tel->temp_c, " C", 1);
    part("TDC", tel->tdc_a, " A", 0);
    part("TDP", tel->tdp_w, " W", 0);
    std::string text = fmt::format("during step {} | {} updates", join(parts, ", "), tel->samples);
    if (tel->clock_held) {
        text += fmt::format(", clock held in {}", *tel->clock_held);
    }
    if (tel->fw_would_cap && !tel->fw_would_cap->empty()) {
        std::vector<std::string> caps;
        for (const auto& [arbiter, count] : *tel->fw_would_cap) {
            caps.push_back(fmt::format("{} x{}", arbiter, count));
        }
        text += " | FW would throttle (" + join(caps, ", ") + ")";
    }
    return text;
}

// OpTestBase._set_sweep_clock: hand VDD back to the firmware, force AICLK, wait until every device reports it and
// return each device's VCORE (the firmware's voltage for that clock), read idle: the devices are drained.
DeviceMap<uint32_t> set_sweep_clock(AiclkController& clock, uint32_t mhz, const std::string& label) {
    if (clock.vdd_forced()) {
        clock.release_vdd();  // lower or raise the clock on the firmware's own V/F curve
    }
    const DeviceMap<std::pair<uint32_t, uint32_t>> readings = clock.set_clock(mhz);
    std::set<uint32_t> aiclk;
    DeviceMap<uint32_t> vcore;
    for (const auto& [d, r] : readings) {
        aiclk.insert(r.first);
        vcore.emplace_back(d, r.second);
    }
    const auto [lo, hi] = value_range(vcore);
    log_info(
        tt::LogTest,
        "VF sweep: {}: AICLK forced to {} MHz, telemetry AICLK {} MHz on all {} devices, VCORE {}-{} mV",
        label,
        mhz,
        py_list(std::vector<uint32_t>(aiclk.begin(), aiclk.end())),
        readings.size(),
        lo,
        hi);
    return vcore;
}

// OpTestBase._set_sweep_vdd: force each device's VDD to its firmware VCORE + offset_mv; return the readback.
DeviceMap<uint32_t> set_sweep_vdd(
    AiclkController& clock, const DeviceMap<uint32_t>& base_vcore, int64_t offset_mv, const std::string& label) {
    DeviceMap<int64_t> targets;
    for (const auto& [d, v] : base_vcore) {
        targets.emplace_back(d, static_cast<int64_t>(v) + offset_mv);
    }
    const DeviceMap<uint32_t> readback = clock.set_vdd(targets);
    const auto [target_lo, target_hi] = value_range(targets);
    const auto [read_lo, read_hi] = value_range(readback);
    log_info(
        tt::LogTest,
        "VF sweep: {}: VDD forced to firmware VCORE +{} mV (targets {}-{} mV), VCORE readback {}-{} mV",
        label,
        offset_mv,
        target_lo,
        target_hi,
        read_lo,
        read_hi);
    return readback;
}

}  // namespace

std::vector<int64_t> vdd_offsets_mv(bool enable_vdd_offsets) {
    if (enable_vdd_offsets) {
        return {0, 25, 50};
    }
    return {0};
}

const StepTelemetry* VfSweep::Step::telemetry(ChipId device_id) const {
    if (!tel) {
        return nullptr;
    }
    for (const auto& [d, t] : *tel) {
        if (d == device_id) {
            return &t;
        }
    }
    return nullptr;
}

VfSweep::VfSweep(VfSweepConfig config) :
    freqs_(std::move(config.freqs_mhz)),
    sweep_iterations_(config.sweep_iterations),
    offsets_(config.vdd_offsets_mv.empty() ? std::vector<int64_t>{0} : std::move(config.vdd_offsets_mv)),
    device_ids_(std::move(config.device_ids)),
    vf_devices_(config.forced_devices.empty() ? device_ids_ : std::move(config.forced_devices)),
    check_interval_(config.check_interval) {
    TT_FATAL(!freqs_.empty(), "VF sweep: no clocks to sweep (--didt-vf-sweep)");
    // For each clock in freqs_ (in that order), sweep_iterations_ passes at each VDD offset in offsets_ (mV over the
    // VCORE the firmware picks for that clock). The workload runs on every device; only vf_devices_ are forced, so a
    // failing chip is swept under the load it failed under.
    std::set<ChipId> unknown(vf_devices_.begin(), vf_devices_.end());
    for (const ChipId d : device_ids_) {
        unknown.erase(d);
    }
    if (!unknown.empty()) {
        throw std::invalid_argument(fmt::format(
            "VF sweep devices {} are not in this mesh ({})",
            py_list(std::vector<ChipId>(unknown.begin(), unknown.end())),
            py_list(sorted(device_ids_))));
    }
    if (sweep_iterations_ <= 0) {
        throw std::invalid_argument("VF sweep needs a positive sweep_iterations (--sweep-iterations)");
    }
    if (check_interval_ <= 0) {
        // Every point would report NO CHECKS and the sweep could not fail
        throw std::invalid_argument("VF sweep needs determinism checks (--determinism-check-interval > 0)");
    }
    if (std::any_of(offsets_.begin(), offsets_.end(), [](int64_t o) { return o < 0 || o > 100; })) {
        throw std::invalid_argument(fmt::format("VDD offsets must be 0-100 mV, got {}", py_list(offsets_)));
    }
    if (sweep_iterations_ % check_interval_ != 0) {
        // Checks run at i % interval == 0, so otherwise some steps get no check at all (and would look clean)
        throw std::invalid_argument(fmt::format(
            "--sweep-iterations {} must be a multiple of --determinism-check-interval {}, so every VF sweep step is "
            "checked the same number of times",
            sweep_iterations_,
            check_interval_));
    }
    for (const uint32_t mhz : freqs_) {
        for (const int64_t offset : offsets_) {
            points_.push_back(SweepPoint{mhz, offset});
        }
    }
    loop_count_ = static_cast<int64_t>(points_.size()) * sweep_iterations_;

    clock_ = std::make_unique<AiclkController>(vf_devices_);
    const std::set<ChipId> forced(vf_devices_.begin(), vf_devices_.end());
    const std::set<ChipId> all(device_ids_.begin(), device_ids_.end());
    log_info(
        tt::LogTest,
        "VF sweep on {}: AICLK {} MHz x VDD offsets {} mV, {} iterations each ({} in total), determinism check "
        "every {}",
        forced == all ? "every device" : fmt::format("devices {}", py_list(sorted(vf_devices_))),
        py_list(freqs_),
        py_list(offsets_),
        sweep_iterations_,
        loop_count_,
        check_interval_);
    try {
        clock_->check_clocks(freqs_);  // before anything is forced
    } catch (...) {
        release();
        throw;
    }
}

VfSweep::~VfSweep() { release(); }

void VfSweep::start_step(int64_t i) {
    const std::lock_guard lock(mutex_);
    TT_FATAL(clock_ != nullptr, "VF sweep: step at pass {} after release()", i);
    TT_FATAL(
        i >= 0 && i < loop_count_ && i % sweep_iterations_ == 0, "VF sweep: pass {} does not start a sweep step", i);
    AiclkController& clock = *clock_;
    // The devices are drained: close the previous step's telemetry before any force changes
    if (!steps_.empty()) {
        steps_.back().tel = clock.stop_step_sampling();
    }
    const auto step_idx = static_cast<size_t>(i / sweep_iterations_);
    const SweepPoint point = points_[step_idx];
    const std::string label =
        fmt::format("step {}/{} (iterations {}-{})", step_idx + 1, points_.size(), i, i + sweep_iterations_ - 1);
    if (step_idx == 0 || points_[step_idx - 1].mhz != point.mhz) {
        base_vcore_ = set_sweep_clock(clock, point.mhz, label);
    }
    DeviceMap<uint32_t> vcore;
    if (point.offset_mv != 0) {
        vcore = set_sweep_vdd(clock, base_vcore_, point.offset_mv, label);
    } else {
        if (clock.vdd_forced()) {
            clock.release_vdd();
        }
        vcore = base_vcore_;
    }
    // The next launch is the first run at this point (its reference): say what is applied before it starts
    log_info(
        tt::LogTest,
        "VF sweep: {}: AICLK {} MHz, VDD +{} mV applied on devices {}; first run (reference) next",
        label,
        point.mhz,
        point.offset_mv,
        py_list(sorted(vf_devices_)));
    Step step{point, 0, std::vector<int64_t>(device_ids_.size(), 0), {}, std::nullopt};
    for (const ChipId d : device_ids_) {
        const auto it = std::find_if(vcore.begin(), vcore.end(), [&](const auto& v) { return v.first == d; });
        step.vcore.push_back(it == vcore.end() ? std::nullopt : std::optional<int64_t>(it->second));
    }
    steps_.push_back(std::move(step));
    clock.start_step_sampling();
}

void VfSweep::record_check(const std::vector<bool>& failed) {
    const std::lock_guard lock(mutex_);
    TT_FATAL(!steps_.empty(), "VF sweep: a check before the first step");
    TT_FATAL(
        failed.size() == device_ids_.size(),
        "VF sweep: a check of {} devices, the sweep has {}",
        failed.size(),
        device_ids_.size());
    Step& step = steps_.back();
    step.checks++;
    for (size_t o = 0; o < failed.size(); o++) {
        if (failed[o]) {
            step.nd[o]++;
        }
    }
}

std::string VfSweep::at_point() const {
    const std::lock_guard lock(mutex_);
    if (steps_.empty()) {
        return "";
    }
    const SweepPoint& point = steps_.back().point;
    return fmt::format(" (VF sweep AICLK {} MHz, VDD +{} mV)", point.mhz, point.offset_mv);
}

void VfSweep::finish() {
    const std::lock_guard lock(mutex_);
    if (clock_ == nullptr) {
        return;  // release() logged the summary of the steps that ran
    }
    try {
        if (!steps_.empty()) {
            steps_.back().tel = clock_->stop_step_sampling();
        }
        summary_logged_ = true;
        log_sweep_summary(clock_->therm_trips());
    } catch (const std::exception& e) {  // diagnostics only: the ND verdict must still be reached
        log_error(tt::LogTest, "VF sweep summary failed: {}", e.what());
    }
}

void VfSweep::release() noexcept {
    try {
        const std::lock_guard lock(mutex_);
        const std::unique_ptr<AiclkController> clock = std::move(clock_);
        if (clock == nullptr) {
            return;
        }
        if (!steps_.empty() && !summary_logged_) {
            // A step threw (a VDD target outside VDD_LIMITS, a clock that did not settle) or a chip hung: still
            // report the points that ran, so a long sweep's results are not lost
            try {
                std::optional<DeviceMap<StepTelemetry>> tel = clock->stop_step_sampling();
                if (tel) {
                    steps_.back().tel = std::move(tel);
                }
                log_error(tt::LogTest, "VF sweep stopped early, after {} step(s)", steps_.size());
                log_sweep_summary(clock->therm_trips());
            } catch (const std::exception& e) {
                log_error(tt::LogTest, "VF sweep summary failed: {}", e.what());
            }
        }
        clock->release();
        log_info(tt::LogTest, "VF sweep: released the forced AICLK and VDD on devices {}", py_list(vf_devices_));
    } catch (const std::exception& e) {
        log_error(tt::LogTest, "VF sweep: releasing the forced AICLK and VDD failed: {}", e.what());
    }
}

bool VfSweep::released() const {
    const std::lock_guard lock(mutex_);
    return clock_ == nullptr;
}

size_t VfSweep::steps_started() const {
    const std::lock_guard lock(mutex_);
    return steps_.size();
}

std::optional<SweepPoint> VfSweep::current_point() const {
    const std::lock_guard lock(mutex_);
    if (steps_.empty()) {
        return std::nullopt;
    }
    return steps_.back().point;
}

// OpTestBase._log_sweep_summary: one line per (clock, VDD offset) and device: checks, failures with a 95 % interval,
// the idle VCORE readback, and the telemetry during the step's passes; then the result grids and THERM_TRIP_COUNT.
void VfSweep::log_sweep_summary(const ThermTrips& therm_trips) const {
    std::vector<std::string> lines = {
        "VF sweep summary. VCORE set = idle readback after the clock / VDD was set (+0 = firmware voltage); during "
        "step = min/median/max over every telemetry update of the step, workload and host-side checks alike (the "
        "minimum VCORE and maximum TDC / temperature are the loaded values):"};
    const std::set<ChipId> forced(vf_devices_.begin(), vf_devices_.end());
    // Every forced device gets a line at every point when they are few or a subset (the didt runner reads a swept
    // chip's points from its lines); a device that is not forced gets one only when it failed.
    const bool per_device = device_ids_.size() <= 4 || forced.size() < device_ids_.size();
    for (const Step& step : steps_) {
        const uint32_t mhz = step.point.mhz;
        const int64_t offset = step.point.offset_mv;
        if (!per_device) {
            std::vector<int64_t> vmin;
            std::vector<int64_t> imax;
            std::vector<double> tmax;
            for (const ChipId d : device_ids_) {
                const StepTelemetry* t = step.telemetry(d);
                if (t == nullptr) {
                    continue;
                }
                if (t->vcore_mv) {
                    vmin.push_back(static_cast<int64_t>((*t->vcore_mv)[0]));
                }
                if (t->temp_c) {
                    tmax.push_back((*t->temp_c)[2]);
                }
                if (t->tdc_a) {
                    imax.push_back(static_cast<int64_t>((*t->tdc_a)[2]));
                }
            }
            const auto failed = std::count_if(step.nd.begin(), step.nd.end(), [](int64_t k) { return k != 0; });
            std::vector<int64_t> vset;
            for (const std::optional<int64_t>& v : step.vcore) {
                if (v) {
                    vset.push_back(*v);
                }
            }
            lines.push_back(fmt::format(
                "  AICLK {:>5} MHz VDD +{:>3} mV all {} devices | {} failing of {} checks | VCORE set {}-{} mV | "
                "during step: min VCORE {} mV, max temp {} C, max TDC {} A",
                mhz,
                offset,
                device_ids_.size(),
                failed,
                step.checks,
                py_min(vset),
                py_max(vset),
                vmin.empty() ? "-" : std::to_string(py_min(vmin)),
                tmax.empty() ? "-" : py_float(*std::max_element(tmax.begin(), tmax.end())),
                imax.empty() ? "-" : std::to_string(py_max(imax))));
        }
        for (size_t o = 0; o < device_ids_.size(); o++) {
            const ChipId device_idx = device_ids_[o];
            const bool is_forced = forced.contains(device_idx);
            if (!(per_device && is_forced) && step.nd[o] == 0) {
                continue;
            }
            const int64_t k = step.nd[o];
            const std::string fail = fmt::format("ND {}/{} {} | ", k, step.checks, ci_text(k, step.checks));
            if (!is_forced) {
                // not forced: at the firmware's clock and voltage, no telemetry sampled
                lines.push_back(fmt::format(
                    "  AICLK {:>5} MHz VDD +{:>3} mV dev {} | {}not forced (firmware clock and voltage)",
                    mhz,
                    offset,
                    device_idx,
                    fail));
                continue;
            }
            lines.push_back(fmt::format(
                "  AICLK {:>5} MHz VDD +{:>3} mV dev {} | {}VCORE set {} mV | {}",
                mhz,
                offset,
                device_idx,
                fail,
                py_optional(step.vcore[o]),
                step_telemetry_text(step.telemetry(device_idx))));
        }
    }
    for (std::string& line : sweep_result_lines()) {
        lines.push_back(std::move(line));
    }
    ThermTrips trips = therm_trips;
    std::sort(trips.begin(), trips.end());
    std::vector<std::string> counts;
    bool rose = false;
    for (const auto& [d, start_end] : trips) {
        const auto& [start, end] = start_end;
        counts.push_back(fmt::format(
            "dev {}: {} -> {}",
            d,
            start ? std::to_string(*start) : std::string("None"),
            end ? std::to_string(*end) : std::string("None")));
        rose = rose || (start && end && *end > *start);
    }
    lines.push_back(fmt::format(
        "THERM_TRIP_COUNT start -> end: {}{}",
        join(counts, ", "),
        rose ? " (ROSE: a step ended in a thermal reset)" : ""));
    log_info(tt::LogTest, "{}", join(lines, "\n"));
}

// OpTestBase._sweep_result_lines: the result grid (clock x VDD offset) over all devices, then one per failing device.
// A cell is k/n failed checks with the 95 % Wilson interval of the fail rate. A point PASSES when every check at it
// was bit-exact; with n checks that bounds the fail rate only to the interval's upper edge, so two points differ only
// when their intervals do not overlap.
std::vector<std::string> VfSweep::sweep_result_lines() const {
    std::vector<uint32_t> clocks;
    std::vector<int64_t> offsets;
    std::map<std::pair<uint32_t, int64_t>, const Step*> at;
    for (const Step& step : steps_) {
        if (std::find(clocks.begin(), clocks.end(), step.point.mhz) == clocks.end()) {
            clocks.push_back(step.point.mhz);
        }
        if (std::find(offsets.begin(), offsets.end(), step.point.offset_mv) == offsets.end()) {
            offsets.push_back(step.point.offset_mv);
        }
        at[{step.point.mhz, step.point.offset_mv}] = &step;
    }

    // One device (o), or the worst device when o is nullopt
    const auto cell = [&](const Step& step, std::optional<size_t> o) -> std::string {
        const int64_t n = step.checks;
        if (!o) {
            const int64_t k = step.nd.empty() ? 0 : *std::max_element(step.nd.begin(), step.nd.end());
            std::vector<std::string> failed;
            for (size_t i = 0; i < step.nd.size(); i++) {
                if (step.nd[i] != 0) {
                    failed.push_back(fmt::format("d{}", device_ids_[i]));
                }
            }
            if (n == 0) {
                return "NO CHECKS";
            }
            const std::string text = fmt::format("{} {}/{} {}", k != 0 ? "FAIL" : "PASS", k, n, ci_text(k, n));
            return failed.empty() ? text : text + " " + join(failed, ",");
        }
        const int64_t k = step.nd[*o];
        const std::string at_v = step.vcore[*o] ? fmt::format("@{}mV", *step.vcore[*o]) : "not forced";
        if (n == 0) {
            return "NO CHECKS " + at_v;
        }
        return fmt::format("{} {}/{} {} {}", k != 0 ? "FAIL" : "PASS", k, n, ci_text(k, n), at_v);
    };

    const auto grid = [&](const std::string& title, std::optional<size_t> o) {
        std::vector<std::vector<std::string>> rows;
        for (const uint32_t mhz : clocks) {
            std::vector<std::string> row = {fmt::format("{} MHz", mhz)};
            for (const int64_t offset : offsets) {
                const auto it = at.find({mhz, offset});
                row.push_back(it == at.end() ? "-" : cell(*it->second, o));
            }
            rows.push_back(std::move(row));
        }
        std::vector<std::string> header = {"AICLK \\ VDD"};
        for (const int64_t offset : offsets) {
            header.push_back(fmt::format("+{} mV", offset));
        }
        std::vector<size_t> widths;
        for (size_t c = 0; c < header.size(); c++) {
            size_t w = header[c].size();
            for (const std::vector<std::string>& row : rows) {
                w = std::max(w, row[c].size());
            }
            widths.push_back(w);
        }
        const auto line = [&](const std::vector<std::string>& row) {
            std::string out = "    ";
            for (size_t c = 0; c < row.size(); c++) {
                out += (c == 0 ? "" : " | ") + row[c] + std::string(widths[c] - row[c].size(), ' ');
            }
            return out;
        };
        std::vector<std::string> out = {title, line(header)};
        for (const std::vector<std::string>& row : rows) {
            out.push_back(line(row));
        }
        return out;
    };

    std::vector<size_t> failing;
    for (size_t o = 0; o < device_ids_.size(); o++) {
        if (std::any_of(steps_.begin(), steps_.end(), [&](const Step& step) { return step.nd[o] != 0; })) {
            failing.push_back(o);
        }
    }
    std::vector<std::string> lines = {""};
    for (std::string& line : grid("VF sweep result, worst device per point (k/n failed checks [95 % interval]):", {})) {
        lines.push_back(std::move(line));
    }
    if (failing.empty()) {
        lines.push_back(fmt::format("  every clock and VDD combination PASSED on all {} devices", device_ids_.size()));
    }
    for (const size_t o : failing) {
        lines.emplace_back();
        for (std::string& line :
             grid(fmt::format("Device {} (failed checks/checks [95 %] @ VCORE set):", device_ids_[o]), o)) {
            lines.push_back(std::move(line));
        }
        for (const uint32_t mhz : clocks) {
            std::vector<int64_t> ran;
            std::vector<bool> ok;  // a step without a check proves nothing: it never counts as passing
            for (const int64_t offset : offsets) {
                const auto it = at.find({mhz, offset});
                if (it != at.end()) {
                    ran.push_back(offset);
                    ok.push_back(it->second->nd[o] == 0 && it->second->checks > 0);
                }
            }
            // lowest offset from which every higher offset also passed
            std::optional<size_t> from;
            for (size_t k = 0; k < ok.size() && !from; k++) {
                const auto rest = ok.begin() + static_cast<std::ptrdiff_t>(k);
                if (std::all_of(rest, ok.end(), [](bool good) { return good; })) {
                    from = k;
                }
            }
            std::string verdict;
            if (!from) {
                std::vector<std::string> passed;
                for (size_t k = 0; k < ran.size(); k++) {
                    if (ok[k]) {
                        passed.push_back(fmt::format("+{}", ran[k]));
                    }
                }
                verdict = fmt::format("fails at +{} mV", ran.back()) +
                          (passed.empty() ? ", every VDD offset failed" : " (passed at " + join(passed, ", ") + " mV)");
            } else if (*from == 0 && ran[0] == 0) {
                verdict = "passes at the firmware voltage";
            } else {
                verdict = fmt::format("passes from +{} mV", ran[*from]);
            }
            lines.push_back(fmt::format("    {} MHz: {}", mhz, verdict));
        }
    }
    return lines;
}

}  // namespace tt::tt_metal::didt
