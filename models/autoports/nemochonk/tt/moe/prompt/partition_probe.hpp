// SPDX-License-Identifier: Apache-2.0
#pragma once
// Only the standalone ceiling benchmark can omit work. Retain the
// reciprocal handshakes and fill rings once before suppressing traffic.
#ifndef NEMO_TIMING_MASK
#define NEMO_TIMING_MASK 0
#elif defined(MOE_PAYLOAD)
#error Timing only
#endif
