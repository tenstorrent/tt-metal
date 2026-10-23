// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

// Hit-record protocol between the all_to_all_combine reader and writer: the reader pushes one (token, k) record per
// expert-output row it puts in data_cb, then a record whose token is END_OF_HITS.
namespace detail {

// Token index of the hit record that tells the writer no more hits follow.
constexpr uint32_t END_OF_HITS = 0xFFFFFFFF;

}  // namespace detail
