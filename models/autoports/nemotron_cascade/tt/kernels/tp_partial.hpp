// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Decode and T32 have BF16 intermediates in CB6. Store only the
// final partial in its own FP32 queue. On grouped prompts CB6 is
// already exclusive to the final partial, so its descriptor widens.
#if defined(TP_FP32) && defined(TP_REDUCE)
constexpr uint32_t partial_cb = 62;
constexpr uint32_t partial_bytes = 4096;
#else
constexpr uint32_t partial_cb = 6;
constexpr uint32_t partial_bytes = 2048;
#endif
