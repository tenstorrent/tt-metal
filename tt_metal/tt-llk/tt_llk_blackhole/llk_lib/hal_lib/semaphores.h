// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Semaphores shared by more than one thread's HAL helpers.

#pragma once

#include "hal/sync.h"

namespace hal_lib
{

// Unpack <-> math handshake for unpack-to-Dst tiles: the unpacker posts it, math takes it.
inline constexpr hal::sync::Semaphore UNPACK_TO_DEST_SEM = hal::sync::Semaphore::S2;

} // namespace hal_lib
