// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each group of 32 workers processes disjoint users of all 16 heads.
// The prompt scanner sets BATCH_SIZE=1 because user rows there are time.
#ifndef POST_ONLY
static_assert(BATCH_SIZE >= 1 && BATCH_SIZE <= 16);
#endif
constexpr uint32_t ssm_slices = BATCH_SIZE >= 3 ? 3 : BATCH_SIZE;
constexpr uint32_t ssm_workers = 32 * ssm_slices;

#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 32)
#define MAMBA_READER_HISTORY 1
#endif
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 64)
#define MAMBA_DT_BROADCAST 1
#endif
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 128) && BATCH_SIZE == 16 && defined(DECODE_RING)
#define MAMBA_OUTPUT_RELAY 1
#endif
