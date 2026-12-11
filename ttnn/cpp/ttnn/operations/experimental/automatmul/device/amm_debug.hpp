// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul's experiment hooks (the package's _debug table, handed over by automatmul_debug_set): forced choices the
// planner otherwise prices, and fast paths turned off for their bit references. None is needed for speed or
// correctness. Read when a call signature is planned or its programs are built (never on a cached call), except the
// activation form bits, which every call's key carries. Names the C++ op reads: ARGTAB (0 | alt), ACT_FAST (0 | 3 | 4),
// ACT_ROWS (0), CCL_SWAP (0 | 1), XRD_PLACE (row | rows), XRD_NOC (0 | 1), XRD_FIN (0). AG_PATH / RS_PATH are applied
// by the package (the ops' path argument).

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace ttnn::experimental::prim::automatmul::debug {

// Replace the whole table (the package calls it on every force() entry and exit, then bumps the generation).
void set(const std::map<std::string, std::string>& hooks);
std::map<std::string, std::string> all();
std::optional<std::string> get(const std::string& name);
std::string get_or(const std::string& name, const std::string& fallback);
// "name=value,..." of the table: part of the collectives' call keys (forced and unforced calls never share programs).
std::string key();

// The activation epilogue's form bits (act_variant): ACT_FAST (default 4) and the rows form (ACT_ROWS != "0").
uint32_t act_fast_form();
bool act_rows();
// PSF: bumped by every set(): a reader caching a hook's value per thread re-reads it only when this changes
uint64_t generation();

}  // namespace ttnn::experimental::prim::automatmul::debug
