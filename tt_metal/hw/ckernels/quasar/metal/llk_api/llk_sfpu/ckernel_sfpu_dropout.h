// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ttsim does not model the Quasar PRNG (#69702), so it uses the counter-based SFPU hash; silicon uses the PRNG.
#if defined(TT_METAL_TTSIM)
#include "ckernel_sfpu_dropout_hash.h"
#else
#include "ckernel_sfpu_dropout_prng.h"
#endif
