// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole's call-site macros would take this API's experimental:: calls and operands: a kernel that includes it
// gets none, and its other calls run unmarked, like calls with explicit template arguments.
//
// Constraints of the macros a kernel without this header gets (pack_tile, pack_block, pack_reconfig_data_format, matmul_block,
// matmul_block_init): no local, member or function of those names, no address taken of them, no explicit template arguments at
// the call (such a call runs unmarked). A qualified ckernel::pack_tile(...) is expanded too.
#define CKERNEL_NO_CALL_SITE_MACROS 1
#undef pack_tile
#undef pack_block
#undef pack_reconfig_data_format
#undef matmul_block
#undef matmul_block_init
