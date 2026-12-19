// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// One contiguous DRAM page per branch. Gamma and the normalized
// projection inputs still use 6144-byte BF16 pages.
#ifdef NEMO_FP32_IN
constexpr uint32_t residual_bytes = 3072 * 4;
#else
constexpr uint32_t residual_bytes = 3072 * 2;
#endif
