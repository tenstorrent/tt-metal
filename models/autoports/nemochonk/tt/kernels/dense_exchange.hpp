// SPDX-License-Identifier: Apache-2.0
#pragma once

// CB0 contains the input and CB16 the activated W1 columns. Only the
// wider exchange needs separate CBs for W2's input and TP partials.
namespace dense_exchange {
#ifdef NEMO_WIDE_DENSE
constexpr uint32_t activation = 2, result = 17, ratio = 2;
#else
constexpr uint32_t activation = 0, result = 16, ratio = 1;
#endif
}  // namespace dense_exchange
