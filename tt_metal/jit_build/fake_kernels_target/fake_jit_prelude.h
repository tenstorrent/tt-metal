// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "fake_chlkc_descriptors.h"

#include "internal/risc_attribs.h"
#include "internal/firmware_common.h"
#include "api/compile_time_args.h"
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#endif
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"
#include "internal/debug/stack_usage.h"
