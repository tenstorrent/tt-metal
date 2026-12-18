// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Pipelined prefill assigns the reader a second bank of 11 CB6 pages.
// During one controller the reader can issue face-row requests for the next.
namespace ink::stripe::plane {
constexpr unsigned page = 6144;
constexpr unsigned face = 1024;
constexpr unsigned row = 64;
constexpr unsigned queries = 7 * page;
constexpr unsigned current = 8 * page;
constexpr unsigned prior = current + 384;
constexpr unsigned gamma = prior + 384;
constexpr unsigned stride = 3 * 384;
static_assert(current + 16 * stride == 11 * page);
constexpr bool active(unsigned count, unsigned blocks) { return count == 16 && blocks > 1; }
constexpr unsigned state(unsigned index, unsigned r, unsigned j) { return index * page + j * face + r * row; }
// The SFPU sees four consecutive rows of a face in two adjacent slots.
// Each query has just four copies of each 16-channel segment.
constexpr unsigned query(unsigned z, unsigned r, unsigned j) { return queries + z * 2048 + (4 * j + r) * row; }
// Keep the mixed-state offsets used in apply and finish_rows. The first
// seven state vectors have already been consumed at this point.
constexpr unsigned mixed(unsigned input, unsigned r) { return input + current - 7 * 384 + r * stride; }
}  // namespace ink::stripe::plane
