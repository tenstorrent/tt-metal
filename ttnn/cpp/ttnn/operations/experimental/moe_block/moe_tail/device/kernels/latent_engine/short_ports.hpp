// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Four-step port positions. On a single-block TP ring the first two
// owners of pair zero send their tilized share to both ports of their half.
namespace moe_tail_short_ports {
constexpr unsigned forward_row(bool lower) { return lower ? 9 : 0; }
constexpr unsigned backward_row(bool lower) { return lower ? 2 : 5; }
constexpr unsigned port_column(unsigned row) { return row < 5 ? 11 : 0; }
constexpr bool pushes(unsigned pair, unsigned column) { return pair == 0 && (column == 1 || column == 2); }
constexpr unsigned ready_bit(unsigned column) { return 1u << column; }
}  // namespace moe_tail_short_ports
