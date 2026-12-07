// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// a35: the dest register file is not cleared when a kernel starts (_llk_math_pack_sync_init_ only resets the
// section pointers); each pack release clears the half it used. A kernel that accumulates into dest from its first
// acquire (matmul, eltwise with acc_to_dest) therefore adds whatever an earlier kernel on the core left there. Call
// dest_zero_all() once at kernel start (math thread, before any dest use): both halves cleared, in 16- and 32-bit
// mode. EX_DZERO=0 leaves it out (the old kernels).
#ifndef EX_DZERO
#define EX_DZERO 1
#endif

FORCE_INLINE void dest_zero_all() {
#if EX_DZERO
    MATH(({
        using namespace ckernel;
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_1);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_1, 0);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0);
        TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
    }));
#endif
}
