// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Indirect runtime values of a prepared program (ttnn.bringup.prepare_program(..., indirect=[slots], scalar_table=j);
// pone perf-trace Blocker 1, relpf/pone/audit_trace.md): a value slot marked indirect carries, per run, a WORD SPEC
// (word | shift << 16) instead of its value, and the kernel reads the value from a device scalar table: a uint32
// [1, 64] DRAM tensor (one 256 B page, replicated over the mesh; P's ChunkScalars.table) that the host rewrites before
// each chunk. Value = ((table[word] >> shift) * mul) + add, (mul, add) per run (default (1, 0)). A trace freezes the
// spec and (mul, add) of every dispatch, never the table's content: a replay reads the chunk's new words.
//
// Data-movement kernels: PP_RESOLVE_SCALARS(); as the first statement of kernel_main. With the defines prepare() adds
// (PP_SCALARS ...), it reads the table into a scratch CB and REWRITES the kernel's own indirect runtime-arg slots in
// L1 with the resolved values, so the kernel's get_arg_val / get_common_arg_val reads are unchanged. (The dispatcher
// writes every runtime arg on every launch and every trace replay, so the rewrite is per launch.) Without the defines
// the macro is empty and the kernel compiles as before.
// Compute kernels (TRISC, no NoC): PP_RESOLVE_SCALARS(); then PP_ARG(i) / PP_CARG(i) instead of get_arg_val(i) /
// get_common_arg_val(i) for a value slot's arg (no RTA rewrite: the three TRISCs share one copy). The table page is
// staged by the data-movement kernel prepare() picks (PP_TABLE_STAGE: it pushes the scratch CB once).
// Other kernels (not prepared programs, e.g. the store's): pp_scalars::load(table_addr, l1_dst) + word(i).

#include <stdint.h>

// (debug: -DPP_SCALARS_DPRINT prints the resolve's checkpoints with DPRINT; off by default, no code)
#if defined(PP_SCALARS_DPRINT)
#include "api/debug/dprint.h"
#define PP_DBG(...) DPRINT(__VA_ARGS__)
#define PP_DBG_UNPACK(...) DPRINT_UNPACK(__VA_ARGS__)
#define PP_DBG_MATH(...) DPRINT_MATH(__VA_ARGS__)
#define PP_DBG_PACK(...) DPRINT_PACK(__VA_ARGS__)
#else
#define PP_DBG(...)
#define PP_DBG_UNPACK(...)
#define PP_DBG_MATH(...)
#define PP_DBG_PACK(...)
#endif

#if defined(COMPILE_FOR_TRISC)
// (compute: the runtime-arg accessors and the CB calls; compute_kernel_api.h does not bring them)
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#endif

namespace pp_scalars {
constexpr uint32_t TABLE_WORDS = 64;
constexpr uint32_t TABLE_BYTES = TABLE_WORDS * sizeof(uint32_t);  // one DRAM page (bank 0), 64 B aligned
constexpr uint32_t COMMON = 0x80000000u;                          // an arg index naming a common runtime arg
constexpr uint32_t WORD_MASK = 0xFFFFu;
constexpr uint32_t SHIFT_POS = 16;
}  // namespace pp_scalars

#if !defined(COMPILE_FOR_TRISC)
namespace pp_scalars {
// one NoC read of the table page (DRAM interleaved: page 0 is bank 0 at the buffer's address) into l1_dst (>= 256 B,
// 64 B aligned: a CB's start); returns the words
FORCE_INLINE volatile tt_l1_ptr uint32_t* load(uint32_t table_addr, uint32_t l1_dst) {
    noc_async_read(get_noc_addr_from_bank_id<true>(0, table_addr), l1_dst, TABLE_BYTES);
    noc_async_read_barrier();
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_dst);
}
FORCE_INLINE uint32_t word(volatile tt_l1_ptr uint32_t* table, uint32_t i) { return table[i]; }
}  // namespace pp_scalars
#endif

#if defined(PP_SCALARS) && !defined(COMPILE_FOR_TRISC)
// data movement: read the table, rewrite this kernel's indirect slots (PP_IND_ARGS) in its runtime-arg L1
FORCE_INLINE void pp_resolve_scalars() {
    const uint32_t table_addr = get_common_arg_val<uint32_t>(PP_IND_CBASE);
#ifdef PP_TABLE_STAGE
    cb_reserve_back(PP_TABLE_CB, 1);
#endif
    volatile tt_l1_ptr uint32_t* table = pp_scalars::load(table_addr, get_write_ptr(PP_TABLE_CB));
    PP_DBG(
        "pp dm: table loaded at {} (cb {}), w0 {} w1 {}\n",
        get_write_ptr(PP_TABLE_CB),
        PP_TABLE_CB,
        table[0],
        table[1]);
#if PP_IND_N > 0
    constexpr uint32_t args[] = {PP_IND_ARGS};
    for (uint32_t j = 0; j < PP_IND_N; ++j) {
        const uint32_t a = args[j];
        volatile tt_l1_ptr uint32_t* slot =
            (a & pp_scalars::COMMON)
                ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_addr(a & ~pp_scalars::COMMON))
                : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_addr(a));
        const uint32_t spec = *slot;
        const uint32_t mul = get_common_arg_val<uint32_t>(PP_IND_CBASE + 1 + 2 * j);
        const uint32_t add = get_common_arg_val<uint32_t>(PP_IND_CBASE + 2 + 2 * j);
        *slot = ((table[spec & pp_scalars::WORD_MASK] >> (spec >> pp_scalars::SHIFT_POS)) * mul) + add;
    }
#endif
#ifdef PP_TABLE_STAGE
    cb_push_back(PP_TABLE_CB, 1);  // (the compute kernel on these cores reads the page, then pops it)
    PP_DBG("pp dm: table page pushed (cb {})\n", PP_TABLE_CB);
#endif
}
#define PP_RESOLVE_SCALARS() pp_resolve_scalars()
#define PP_ARG(i) get_arg_val<uint32_t>(i)
#define PP_CARG(i) get_common_arg_val<uint32_t>(i)

#elif defined(PP_SCALARS) && defined(COMPILE_FOR_TRISC)
// compute: the staged page -> this kernel's indirect values (every TRISC computes them: read_tile_value hands the
// UNPACK thread's read to MATH / PACK), kept in pp_scalars::vals; PP_ARG / PP_CARG return them for an indirect slot
namespace pp_scalars {
inline uint32_t vals[PP_IND_N > 0 ? PP_IND_N : 1];
#if PP_IND_N > 0
constexpr uint32_t ind_args[] = {PP_IND_ARGS};
#endif
constexpr int index_of(uint32_t a) {
#if PP_IND_N > 0
    for (uint32_t j = 0; j < PP_IND_N; ++j) {
        if (ind_args[j] == a) {
            return static_cast<int>(j);
        }
    }
#endif
    return -1;
}
}  // namespace pp_scalars
ALWI void pp_resolve_scalars() {
    PP_DBG_UNPACK("pp cmp: wait cb {}\n", PP_TABLE_CB);
    cb_wait_front(PP_TABLE_CB, 1);
    PP_DBG_UNPACK("pp cmp: page in\n");
#if PP_IND_N > 0
    for (uint32_t j = 0; j < PP_IND_N; ++j) {
        const uint32_t a = pp_scalars::ind_args[j];
        const uint32_t spec =
            (a & pp_scalars::COMMON) ? get_common_arg_val<uint32_t>(a & ~pp_scalars::COMMON) : get_arg_val<uint32_t>(a);
        const uint32_t t = read_tile_value(PP_TABLE_CB, 0, spec & pp_scalars::WORD_MASK);
        const uint32_t mul = get_common_arg_val<uint32_t>(PP_IND_CBASE + 1 + 2 * j);
        const uint32_t add = get_common_arg_val<uint32_t>(PP_IND_CBASE + 2 + 2 * j);
        pp_scalars::vals[j] = ((t >> (spec >> pp_scalars::SHIFT_POS)) * mul) + add;
    }
#endif
    PP_DBG_MATH("pp cmp: math has its values\n");
    PP_DBG_PACK("pp cmp: pack has its values\n");
    cb_pop_front(PP_TABLE_CB, 1);
    PP_DBG_UNPACK("pp cmp: popped\n");
}
namespace pp_scalars {
ALWI uint32_t arg(uint32_t i) {
    const int j = index_of(i);
    return j >= 0 ? vals[j] : get_arg_val<uint32_t>(i);
}
ALWI uint32_t carg(uint32_t i) {
    const int j = index_of(i | COMMON);
    return j >= 0 ? vals[j] : get_common_arg_val<uint32_t>(i);
}
}  // namespace pp_scalars
#define PP_RESOLVE_SCALARS() pp_resolve_scalars()
#define PP_ARG(i) pp_scalars::arg(i)
#define PP_CARG(i) pp_scalars::carg(i)

#else
// direct mode (no indirect slot): nothing to resolve, the args hold their values
#define PP_RESOLVE_SCALARS()
#define PP_ARG(i) get_arg_val<uint32_t>(i)
#define PP_CARG(i) get_common_arg_val<uint32_t>(i)
#endif
