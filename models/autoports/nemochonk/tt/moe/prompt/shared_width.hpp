// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef NEMO_PAIRED_SHARED
constexpr uint32_t shared_pairs = 2;
#else
constexpr uint32_t shared_pairs = 1;
#endif
constexpr uint32_t shared_workers = 32 / shared_pairs;
