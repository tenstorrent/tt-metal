// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifndef FABRIC_ALL_TO_ALL
#error "a2a/api.h requires FABRIC_ALL_TO_ALL to be defined"
#endif

#if defined(ARCH_QUASAR) && defined(IP_VARIANT_HORIZON)
#include "tt_metal/fabric/hw/inc/a2a/tt-2xx/quasar_horizon/api_impl.h"
#else
#error "a2a (all-to-all) API is only supported on Horizon (ARCH_QUASAR + IP_VARIANT_HORIZON)"
#endif
