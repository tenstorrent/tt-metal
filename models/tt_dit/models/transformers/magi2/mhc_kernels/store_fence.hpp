// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// a35: data a RISC stores into L1 and then hands to another engine (a NoC write of that L1, a CB push consumed by
// the compute's unpacker or another RISC) must have reached L1 first. The baby RISC-Vs retire stores into a write
// buffer, and the NoC command / CB register write that follows is a separate path, so order them with a full fence
// (fence iorw, iorw; on Blackhole the same instruction also invalidates the RISC's small L1 cache). Cheap.
#if !defined(EX_FENCE) || EX_FENCE
#define EX_STORE_FENCE() asm volatile("fence" ::: "memory")
#else
#define EX_STORE_FENCE() \
    do {                 \
    } while (0)
#endif
#ifndef CZERO_REFRESH
#define CZERO_REFRESH 1
#endif
