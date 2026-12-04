// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::bringup::ds41 {

// Rows [src_row0, src_row0 + n) of `src` (bf16 ROW_MAJOR, last dim 512, rows flattened; interleaved or ND-sharded)
// -> bfloat4_b row records [row0, row0 + n) of `rows` ([.., R', 320] uint8 ROW_MAJOR, written in place). n % 32 == 0;
// n == 0 launches nothing. max_grid cuts the device's compute grid to (x, y). output_tensor, when given, must be
// `rows` itself (the op's output is the record table). Refusals throw ContractAssertion (Python AssertionError).
void ckv_bfp4_rows(
    const Tensor& src,
    const Tensor& rows,
    uint32_t src_row0,
    uint32_t n,
    uint32_t row0,
    const std::optional<CoreCoord>& max_grid = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

// Option targets (deepseek_v41_flash_d_p PF.4): n packs in ONE program. Target t: rows [src_row0s[t], src_row0s[t] +
// ns[t]) of srcs[t] -> records [row0s[t], row0s[t] + ns[t]) of rows[t], the bytes of the n single calls. Every src
// has srcs[0]'s spec and every record table rows[0]'s; two targets never write overlapping rows of one table.
// Targets with n 0 are skipped; none left launches nothing. One cached program per target count.
void ckv_bfp4_rows_targets(
    const std::vector<Tensor>& srcs,
    const std::vector<Tensor>& rows,
    const std::vector<uint32_t>& src_row0s,
    const std::vector<uint32_t>& ns,
    const std::vector<uint32_t>& row0s,
    const std::optional<CoreCoord>& max_grid = std::nullopt);

}  // namespace ttnn::bringup::ds41
