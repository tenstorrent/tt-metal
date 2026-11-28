// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Scratch: switches that turn off the effect of single commits, to measure each one. KLEIN_OFF is a
// comma-separated list of switch names, read once per process; with it unset every switch is off and
// the code is the branch's.

#include <cstdlib>
#include <string>

namespace ttnn::scratch {

inline bool off(const char* name) {
    static const std::string list = [] {
        const char* env = std::getenv("KLEIN_OFF");
        return "," + std::string(env != nullptr ? env : "") + ",";
    }();
    return list.find("," + std::string(name) + ",") != std::string::npos;
}

}  // namespace ttnn::scratch
