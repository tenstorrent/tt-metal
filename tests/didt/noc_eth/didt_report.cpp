// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "didt_report.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::didt {
namespace {

tt::umd::ClusterDescriptor& cluster_descriptor() { return *MetalContext::instance().get_cluster().get_cluster_desc(); }

// Python's repr of a float: the shortest form that reads back the same, with ".0" on a whole number
std::string py_float(double v) {
    std::string text = fmt::format("{}", v);
    if (text.find_first_of(".ein") == std::string::npos) {
        text += ".0";
    }
    return text;
}

// The PCC OpTestBase logs for an output that differs from its reference: ttnn.comparison.comp_pcc(reference.float(),
// output.float()), float32 values centered in float32 and summed in float64. torch sums in its own order, so the last
// digits can differ.
std::string pcc_text(const std::vector<uint32_t>& golden, const std::vector<uint32_t>& calculated) {
    const size_t n = std::min(golden.size(), calculated.size());
    std::vector<float> g(n);
    std::vector<float> c(n);
    for (size_t i = 0; i < n; i++) {
        g[i] = static_cast<float>(golden[i]);
        c[i] = static_cast<float>(calculated[i]);
    }
    // PCC is undefined for a constant tensor: torch.allclose instead
    const auto allclose = [&] {
        for (size_t i = 0; i < n; i++) {
            if (std::abs(g[i] - c[i]) > 1e-4 + 1e-5 * std::abs(c[i])) {
                return std::string("0.0");
            }
        }
        return std::string("1.0");
    };
    const auto nonzero = [](const std::vector<float>& v) {
        return std::any_of(v.begin(), v.end(), [](float x) { return x != 0; });
    };
    if (nonzero(g) != nonzero(c)) {
        return allclose();
    }
    if (g == c) {
        return "1.0";
    }
    double g_sum = 0;
    double c_sum = 0;
    for (size_t i = 0; i < n; i++) {
        g_sum += g[i];
        c_sum += c[i];
    }
    const auto g_mean = static_cast<float>(g_sum / static_cast<double>(n));
    const auto c_mean = static_cast<float>(c_sum / static_cast<double>(n));
    double cov = 0;
    double g_sq = 0;
    double c_sq = 0;
    for (size_t i = 0; i < n; i++) {
        const float gc = g[i] - g_mean;
        const float cc = c[i] - c_mean;
        const float gcc = gc * cc;
        const float gg = gc * gc;
        const float ccc = cc * cc;
        cov += gcc;
        g_sq += gg;
        c_sq += ccc;
    }
    const double pcc = cov / std::sqrt(g_sq * c_sq);
    return std::isnan(pcc) ? allclose() : py_float(pcc);
}

}  // namespace

void plain_log_lines() {
    tt::LoggerRegistry::instance().get(tt::LogTest)->set_pattern("%Y-%m-%d %H:%M:%S.%e | %-8l | %15n | %v");
}

const std::map<ChipId, std::string>& chip_locations() {
    static const std::map<ChipId, std::string> locations = [] {
        std::map<ChipId, std::string> out;
        try {
            const auto& cd = cluster_descriptor();
            const auto& pci = cd.get_chips_with_mmio();
            const auto& bdfs = cd.get_chip_pci_bdfs();
            for (const ChipId chip : cd.get_all_chips()) {
                const auto tray = cd.get_tray_id(chip);
                std::string where = tray ? fmt::format(
                                               "UBB{} ASIC{}",
                                               static_cast<unsigned>(*tray),
                                               static_cast<unsigned>(cd.get_asic_location(chip)))
                                         : "non-UBB";
                if (const auto it = pci.find(chip); it != pci.end()) {
                    where += fmt::format(" /dev/tenstorrent/{}", it->second);
                }
                if (const auto it = bdfs.find(chip); it != bdfs.end()) {
                    where += " " + it->second;
                }
                out[chip] = fmt::format("{} board=0x{:x}", where, cd.get_board_id_for_chip(chip));
            }
        } catch (const std::exception& e) {
            log_warning(tt::LogTest, "Chip location lookup failed, ND logs will show device ids only: {}", e.what());
            out.clear();
        }
        return out;
    }();
    return locations;
}

std::string chip_name(ChipId device_id) {
    std::string where;
    if (const auto it = chip_locations().find(device_id); it != chip_locations().end()) {
        where = it->second.substr(0, it->second.find(" board="));
    }
    if (where.empty()) {
        std::string pci = "?";
        try {
            const auto& mmio = cluster_descriptor().get_chips_with_mmio();
            if (const auto it = mmio.find(device_id); it != mmio.end()) {
                pci = std::to_string(it->second);
            }
        } catch (const std::exception& e) {
            // the Python test logs this when its /dev/tenstorrent index lookup fails
            log_warning(tt::LogTest, "NOC integrity: no /dev/tenstorrent index per device: {}", e.what());
        }
        where = "pci " + pci;
    }
    return fmt::format("chip {} ({})", device_id, where);
}

bool is_check_pass(int64_t i, int64_t interval, int64_t loop_count, int64_t sweep_iterations) {
    const bool point_ends = sweep_iterations > 0 && (i + 1) % sweep_iterations == 0;
    return i % interval == 0 || point_ends || i + 1 >= loop_count;
}

void log_nd_report(
    const std::vector<ChipId>& device_ids, int64_t num_checks, const std::map<ChipId, int64_t>& nd_checks) {
    const auto& locations = chip_locations();
    const auto where = [&](ChipId d) {
        const auto it = locations.find(d);
        return it == locations.end() ? std::string("unknown") : it->second;
    };
    std::vector<ChipId> sorted_ids = device_ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());
    for (const ChipId d : sorted_ids) {
        log_info(tt::LogTest, "Chip map device {}: {}", d, where(d));
    }
    std::vector<ChipId> failing;
    for (const ChipId d : sorted_ids) {
        if (const auto it = nd_checks.find(d); it != nd_checks.end() && it->second > 0) {
            failing.push_back(d);
        }
    }
    log_info(
        tt::LogTest,
        "ND report: {} of {} devices non-deterministic ({} checks)",
        failing.size(),
        device_ids.size(),
        num_checks);
    for (const ChipId d : failing) {
        // OpTestBase's per-core list is empty without a core mapping, so the line ends in "per core: "
        log_info(
            tt::LogTest,
            "ND summary device {} [{}]: {}/{} checks; pattern no core mapping for this test; failing checks per core: ",
            d,
            where(d),
            nd_checks.at(d),
            num_checks);
    }
    for (const ChipId d : device_ids) {
        const auto it = nd_checks.find(d);
        const int64_t n = it == nd_checks.end() ? 0 : it->second;
        if (n > 0) {
            log_warning(tt::LogTest, "Number of non-deterministic outputs on device {} is {}", d, n);
        } else {
            log_debug(tt::LogTest, "Number of non-deterministic outputs on device {} is {}", d, n);
        }
    }
}

DeterminismChecks::DeterminismChecks(std::vector<ChipId> device_ids) :
    device_ids_(std::move(device_ids)), nd_(device_ids_.size(), 0) {}

void DeterminismChecks::reset_references() {
    reference_.clear();
    pending_.clear();
}

std::vector<bool> DeterminismChecks::check(
    int64_t i, const std::vector<std::vector<uint32_t>>& outputs, const std::vector<bool>& bad, std::string_view at) {
    checks_++;
    std::vector<bool> matches(device_ids_.size(), true);
    std::vector<bool> failed(device_ids_.size(), false);
    if (reference_.empty()) {
        // This run is the reference: nothing to compare it with, only its own check
        reference_ = outputs;
        log_info(tt::LogTest, "Reference output 0 taken from iteration {}{}", i, at);
        for (size_t o = 0; o < device_ids_.size(); o++) {
            if (bad[o]) {
                pending_.insert(o);
            }
        }
    } else {
        for (size_t o = 0; o < device_ids_.size(); o++) {
            matches[o] = reference_[o] == outputs[o];
        }
        for (auto it = pending_.begin(); it != pending_.end();) {
            const size_t o = *it;
            matches[o] = true;  // judged by its own check only, until it has a reference
            if (bad[o]) {
                ++it;
                continue;
            }
            reference_[o] = outputs[o];
            it = pending_.erase(it);
            log_info(
                tt::LogTest,
                "Device {} reference output 0 retaken from iteration {}{}: its first one failed its own check",
                device_ids_[o],
                i,
                at);
        }
    }
    for (size_t o = 0; o < device_ids_.size(); o++) {
        const ChipId d = device_ids_[o];
        if (matches[o] && !bad[o]) {
            log_debug(tt::LogTest, "Device {} PCC: 1.0", d);
            continue;
        }
        if (matches[o]) {
            // Same as the reference, but the output's own check failed
            log_warning(tt::LogTest, "Device {} output failed its own check{}", d, at);
        } else {
            log_warning(tt::LogTest, "Device {} PCC: {}{}", d, pcc_text(reference_[o], outputs[o]), at);
        }
        nd_[o]++;
        failed[o] = true;
    }
    return failed;
}

std::map<ChipId, int64_t> DeterminismChecks::nd_checks() const {
    std::map<ChipId, int64_t> out;
    for (size_t o = 0; o < device_ids_.size(); o++) {
        out[device_ids_[o]] = nd_[o];
    }
    return out;
}

}  // namespace tt::tt_metal::didt
