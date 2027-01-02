// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// An address or offset within one DRAM or L1 bank. A Quasar DRAM bank can be larger than 4 GB; the Quasar data
// movement cores are 64-bit, so the wider type costs nothing there. Everywhere else it stays 32 bits.
// The stateful NoC calls also take their remote address as this type. On Quasar that can be a full NoC address,
// whose bits above the bank address the call drops; elsewhere the type cuts it to its local address.
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
using bank_address_t = uint64_t;
#else
using bank_address_t = uint32_t;
#endif
