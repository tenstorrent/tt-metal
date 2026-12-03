// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

namespace multihost::common {

// If GTEST_OUTPUT names a directory, give this rank a subdirectory of its own, so the ranks of one job never write the
// same report. Call it before ::testing::InitGoogleTest.
inline void set_rank_gtest_output(int rank) {
    const std::string output = GTEST_FLAG_GET(output);
    if (output.empty()) {
        return;
    }
    const size_t colon = output.find(':');
    const std::string prefix = colon != std::string::npos ? output.substr(0, colon + 1) : "";  // e.g. "xml:"
    std::filesystem::path path(colon != std::string::npos ? output.substr(colon + 1) : output);
    const bool is_dir_like =
        std::filesystem::exists(path) ? std::filesystem::is_directory(path) : path.extension().empty();
    if (is_dir_like) {
        path /= std::to_string(rank);
    }
    GTEST_FLAG_SET(output, prefix + path.string() + "/");
}

}  // namespace multihost::common
