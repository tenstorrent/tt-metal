// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <string_view>

// Opt-in switch for the agentic-models inkling_2_mini package (its tt_metal patches in agentic-models
// patches.json). The package's serving process sets it; when unset, every program that reads it is built
// exactly as before.
namespace ttnn::inkling {

// TTNN_INKLING_PRECISION=1: SDPA keeps fp32 scores with fp32 dest accumulation end to end. Prefill SDPA
// takes the exact SFPU fp32 row max (upstream tt-metal #65746, newer than the pin) with fp32 max CBs;
// paged SDPA decode keeps the QK scores CB in fp32 with SFPU row max and row sum.
inline bool precision() {
    const char* value = std::getenv("TTNN_INKLING_PRECISION");
    return value != nullptr && std::string_view(value) == "1";
}

}  // namespace ttnn::inkling
