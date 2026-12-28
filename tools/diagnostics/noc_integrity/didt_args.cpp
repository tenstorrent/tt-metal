// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "didt_args.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <optional>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>
#include <gtest/gtest.h>

namespace tt::tt_metal::didt {
namespace {

// The conftest default of a bare --didt-vf-sweep
constexpr std::string_view DEFAULT_SWEEP_FREQS = "800,1000,1200,1350";

int64_t to_int(std::string_view opt, std::string_view value) {
    int64_t v = 0;
    const char* first = value.data();
    const char* end = first + value.size();
    const auto [p, ec] = std::from_chars(first, end, v);
    if (value.empty() || ec != std::errc() || p != end) {
        throw std::invalid_argument(fmt::format("{}: expected an integer, got '{}'", opt, value));
    }
    return v;
}

bool all_digits(std::string_view s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

// conftest's _didt_vf_sweep_freqs and _vf_sweep_device_ids: comma-separated, spaces ignored, digits only
std::vector<int64_t> to_list(std::string_view opt, std::string_view value, bool positive, std::string_view example) {
    std::string s;
    std::copy_if(value.begin(), value.end(), std::back_inserter(s), [](char c) { return c != ' '; });
    std::vector<int64_t> out;
    size_t start = 0;
    for (;;) {
        const size_t comma = s.find(',', start);
        const std::string_view item =
            std::string_view(s).substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!all_digits(item) || (positive && to_int(opt, item) <= 0)) {
            throw std::invalid_argument(fmt::format("{}: expected comma-separated {}, got '{}'", opt, example, value));
        }
        out.push_back(to_int(opt, item));
        if (comma == std::string::npos) {
            return out;
        }
        start = comma + 1;
    }
}

bool is_gtest_flag(std::string_view arg) {
    return arg.starts_with("--gtest") || arg.starts_with("-gtest") || arg == "-h" || arg == "--help" || arg == "-?" ||
           arg == "/?";
}

}  // namespace

DidtArgs parse_didt_args(const std::vector<std::string>& args) {
    DidtArgs a;
    for (size_t i = 0; i < args.size(); i++) {
        const std::string_view arg = args[i];
        if (is_gtest_flag(arg)) {
            continue;
        }
        const size_t eq = arg.find('=');
        const std::string_view name = arg.substr(0, eq);
        const std::optional<std::string_view> inline_value =
            eq == std::string_view::npos ? std::nullopt : std::optional<std::string_view>(arg.substr(eq + 1));
        auto value = [&]() -> std::string_view {
            if (inline_value) {
                return *inline_value;
            }
            if (i + 1 >= args.size()) {
                throw std::invalid_argument(fmt::format("{} needs a value", name));
            }
            return args[++i];
        };
        if (name == "--didt-workload-iterations") {
            a.workload_iterations = to_int(name, value());
        } else if (name == "--determinism-check-interval") {
            a.determinism_check_interval = to_int(name, value());
        } else if (name == "--didt-vf-sweep") {
            // nargs="?": a bare flag sweeps the default clocks; a following word that is not an option is the list
            std::string_view freqs = DEFAULT_SWEEP_FREQS;
            if (inline_value) {
                freqs = *inline_value;
            } else if (i + 1 < args.size() && !args[i + 1].starts_with("-")) {
                freqs = args[++i];
            }
            a.vf_sweep_freqs.clear();
            for (const int64_t f : to_list(name, freqs, true, "AICLK MHz such as 800,1000,1350")) {
                a.vf_sweep_freqs.push_back(static_cast<uint32_t>(f));
            }
        } else if (name == "--sweep-iterations") {
            a.sweep_iterations = to_int(name, value());
        } else if (name == "--enable-vdd-offsets") {
            if (inline_value) {
                throw std::invalid_argument("--enable-vdd-offsets takes no value");
            }
            a.enable_vdd_offsets = true;
        } else if (name == "--vf-sweep-devices") {
            a.vf_sweep_devices.clear();
            for (const int64_t d : to_list(name, value(), false, "device ids such as 5,17")) {
                a.vf_sweep_devices.push_back(static_cast<int>(d));
            }
        } else {
            throw std::invalid_argument(fmt::format("unknown argument '{}'", arg));
        }
    }
    if (!a.vf_sweep_devices.empty() && a.vf_sweep_freqs.empty()) {
        throw std::invalid_argument("--vf-sweep-devices needs --didt-vf-sweep");
    }
    return a;
}

std::vector<std::string> command_line_args() {
    std::vector<std::string> args = ::testing::internal::GetArgvs();
    if (!args.empty()) {
        args.erase(args.begin());
    }
    return args;
}

}  // namespace tt::tt_metal::didt
