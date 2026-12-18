// SPDX-License-Identifier: Apache-2.0
// Shared helpers for the Qwen4 fused decode-layer kernels (unified source: NCRISC / BRISC / TRISC).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#define DM 1
#elif defined(COMPILE_FOR_TRISC)
#define TRISC 1
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#endif

#define NCT(name) get_named_compile_time_arg_val(name)

namespace q4 {

#if defined(DM)
// Multicast rectangle address; on NOC1 the start/end corners are swapped (coordinates are mirrored).
FORCE_INLINE uint64_t mc_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t a) {
    if (noc_index == 1) {
        return get_noc_multicast_addr(x1, y1, x0, y0, a);
    }
    return get_noc_multicast_addr(x0, y0, x1, y1, a);
}

// Read `n` tiles from an interleaved DRAM tensor, pages p0 + i*stride, into consecutive tile slots of cb at
// slot offset `slot0` (bytes = tile size of cb). Caller pushes.
template <bool dram = true>
FORCE_INLINE void read_pages(uint32_t base, uint32_t cb, uint32_t slot0, uint32_t p0, uint32_t n, uint32_t stride) {
    const uint32_t tsz = get_tile_size(cb);
    const InterleavedAddrGenFast<dram> g{
        .bank_base_address = base, .page_size = tsz, .data_format = get_dataformat(cb)};
    uint32_t l1 = get_write_ptr(cb) + slot0 * tsz;
    for (uint32_t i = 0; i < n; i++) {
        noc_async_read_tile(p0 + i * stride, g, l1);
        l1 += tsz;
    }
}

template <bool dram = true>
FORCE_INLINE void write_pages(uint32_t base, uint32_t cb, uint32_t slot0, uint32_t p0, uint32_t n, uint32_t stride) {
    const uint32_t tsz = get_tile_size(cb);
    const InterleavedAddrGenFast<dram> g{
        .bank_base_address = base, .page_size = tsz, .data_format = get_dataformat(cb)};
    uint32_t l1 = get_read_ptr(cb) + slot0 * tsz;
    for (uint32_t i = 0; i < n; i++) {
        noc_async_write_tile(p0 + i * stride, g, l1);
        l1 += tsz;
    }
}

// Copy tiles [slot0, slot0+n) of cb on this core into cb `dst_cb` on core (x,y) at tile slot dst_slot0, then
// increment semaphore `sem` there by 1. CBs are one-shot and allocated at the same L1 address on every core, so
// the local write pointer of dst_cb is its address on the destination core.
FORCE_INLINE void send_tiles(
    uint32_t cb,
    uint32_t slot0,
    uint32_t n,
    uint32_t x,
    uint32_t y,
    uint32_t dst_cb,
    uint32_t dst_slot0,
    uint32_t sem_addr) {
    const uint32_t tsz = get_tile_size(cb);
    const uint32_t src = get_read_ptr(cb) + slot0 * tsz;
    const uint32_t dst = get_write_ptr(dst_cb) + dst_slot0 * tsz;
    noc_async_write(src, get_noc_addr(x, y, dst), n * tsz);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, sem_addr), 1);
}

// Multicast tiles of cb to the same cb on rectangle (x0,y0)-(x1,y1) (sender outside the rectangle), then
// increment `sem` on every destination.
FORCE_INLINE void mcast_tiles(
    uint32_t cb,
    uint32_t slot0,
    uint32_t n,
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1,
    uint32_t ndest,
    uint32_t sem_addr) {
    const uint32_t tsz = get_tile_size(cb);
    const uint32_t a = get_read_ptr(cb) + slot0 * tsz;
    noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), n * tsz, ndest);
    noc_async_write_barrier();
    noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, sem_addr), 1, ndest);
    noc_async_atomic_barrier();
}

FORCE_INLINE void wait_sem(uint32_t sem_addr, uint32_t count) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr), count);
}

// Per-core timestamps: a 2-tile bf16 CB (cb_ts) holds 256 uint64 slots per RISC (NCRISC tile 0, BRISC tile 1).
// stamp(i) records the wall clock; ts_flush writes this RISC's tile to DRAM page 2*core_idx + (BRISC ? 1 : 0).
template <uint32_t cb_ts>
FORCE_INLINE void stamp(uint32_t i) {
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t half = 0;
#else
    constexpr uint32_t half = 1;
#endif
    reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_write_ptr(cb_ts) + half * 2048)[i] = get_timestamp();
}
template <uint32_t cb_ts>
FORCE_INLINE void ts_flush(uint32_t a_ts, uint32_t core_idx) {
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t half = 0;
#else
    constexpr uint32_t half = 1;
#endif
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = a_ts, .page_size = 2048, .data_format = DataFormat::Float16_b};
    noc_async_write_tile(2 * core_idx + half, g, get_write_ptr(cb_ts) + half * 2048);
    noc_async_write_barrier();
}
#endif

#if defined(TRISC)
// Reconfigure unpack (srcA <- a, srcB <- b) and pack (out) formats.
ALWI void cfg_bin(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
}
// matmul: srcA <- in1, srcB <- in0
ALWI void cfg_mm(uint32_t in0, uint32_t in1, uint32_t out) {
    reconfig_data_format(in1, in0);
    pack_reconfig_data_format(out);
}
ALWI void cfg_un(uint32_t a, uint32_t out) {
    reconfig_data_format_srca(a);
    pack_reconfig_data_format(out);
}
ALWI void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) { pack_tile<true>(dst, cb, idx); }
#endif

}  // namespace q4
