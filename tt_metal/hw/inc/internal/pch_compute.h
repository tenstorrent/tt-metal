// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Precompiled header for Blackhole compute (TRISC) kernels: the standard headers of pch.h, ckernel.h and the HAL.
// Built once per TRISC and build state, with that build state's include paths and defines (see ensure_pch).
//
// Everything here is parsed before the kernel's source, so it must depend only on command-line defines, never on a
// macro a kernel #defines. That is why llk_lib stays out: cmath_common.h tests LLK_ZEROFLAG_OUTLINE, which SDPA
// kernels define in their source.

#pragma once

#include "internal/pch.h"

#include "ckernel.h"
#include "hal/cfg.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/move.h"
#include "hal/nop.h"
#include "hal/pack.h"
#include "hal/replay.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/tensix_registers.h"
#include "hal/unpack.h"
