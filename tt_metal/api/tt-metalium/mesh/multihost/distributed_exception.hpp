// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <string>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::distributed::multihost {

using Rank = ttsl::StrongType<int, struct RankTag>;

class DistributedException : public std::exception {
public:
    virtual Rank rank() const noexcept = 0;
    virtual int error_code() const noexcept = 0;
    virtual const std::string& message() const noexcept = 0;
    virtual const std::string& error_string() const noexcept = 0;

    const char* what() const noexcept override { return message().c_str(); }
    ~DistributedException() override = default;
};

}  // namespace tt::tt_metal::distributed::multihost
