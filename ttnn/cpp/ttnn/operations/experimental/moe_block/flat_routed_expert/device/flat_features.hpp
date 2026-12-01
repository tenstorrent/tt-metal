// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// A/B switches for flat expert features under evaluation (Galaxy). Every feature is OFF by default (the op as on
// the stack tip); a feature is on when
//   FLAT_FEATURES contains its key, or "all"   (a comma list: FLAT_FEATURES=svc_down)
// and FLAT_<KEY>=1 / FLAT_<KEY>=0 forces it on / off over FLAT_FEATURES.
// Read when a program is built: one setting per process (the program cache keeps what it built).
// Keys: svc_down (the down weights through the DRISC service: internal/drisc_service, every down core a device seat
// of its bank's DRISC; needs TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0 - the service owns the DRISCs).
#pragma once

#include <cctype>
#include <cstdlib>
#include <string>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert::flat_features {

inline bool on(const std::string& key) {
    std::string upper = "FLAT_";
    for (const char c : key) {
        upper.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    if (const char* e = std::getenv(upper.c_str()); e != nullptr && e[0] != 0) {
        return e[0] == '1';
    }
    const char* f = std::getenv("FLAT_FEATURES");
    if (f == nullptr) {
        return false;
    }
    const std::string list(f);
    size_t i = 0;
    while (i <= list.size()) {
        size_t j = list.find(',', i);
        if (j == std::string::npos) {
            j = list.size();
        }
        std::string item = list.substr(i, j - i);
        item.erase(0, item.find_first_not_of(" \t"));
        item.erase(item.find_last_not_of(" \t") + 1);
        if (item == key || item == "all") {
            return true;
        }
        i = j + 1;
    }
    return false;
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert::flat_features
