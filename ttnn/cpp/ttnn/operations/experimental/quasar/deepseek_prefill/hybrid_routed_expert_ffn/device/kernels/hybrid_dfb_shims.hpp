// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// One out-of-line copy of each DFB sync call, shared by both passes of a merged kernel: the merged program carries
// both implementations' text, and it only fits the kernel-config buffer with these calls out of line.
//
// Both bodies are compiled inside their pass namespace and name the DFB type unqualified, so the alias below makes
// every DataflowBuffer they construct a HybDataflowBuffer without touching them. The generated bindings header has
// already included the DFB and LLK headers by now, so renaming the inline calls by macro would reach nothing.
#pragma once

#include <cstdint>

// noclone as well as noinline: IPA constant propagation would otherwise clone a copy per DFB id.
#define HYB_DFB_SHIM __attribute__((noinline, noclone))

#if !defined(COMPILE_FOR_TRISC)
HYB_DFB_SHIM void hyb_dfb_reserve_back(uint32_t id, uint32_t n) { cb_reserve_back(id, n); }
HYB_DFB_SHIM void hyb_dfb_push_back(uint32_t id, uint32_t n) { cb_push_back(id, n); }
HYB_DFB_SHIM void hyb_dfb_wait_front(uint32_t id, uint32_t n) { cb_wait_front(id, n); }
HYB_DFB_SHIM void hyb_dfb_pop_front(uint32_t id, uint32_t n) { cb_pop_front(id, n); }
#endif

class HybDataflowBuffer : public ::DataflowBuffer {
public:
    using ::DataflowBuffer::DataflowBuffer;

#if !defined(COMPILE_FOR_TRISC)
    void reserve_back(uint16_t n) { hyb_dfb_reserve_back(get_id(), n); }
    void push_back(uint16_t n) { hyb_dfb_push_back(get_id(), n); }
    void wait_front(uint16_t n) { hyb_dfb_wait_front(get_id(), n); }
    void pop_front(uint16_t n) { hyb_dfb_pop_front(get_id(), n); }
#elif defined(TRISC_UNPACK)
    // Only the role that drives a side gets a call: off-role the inline version compiles to nothing.
    void wait_front(uint16_t n) { wait_front_shim(get_id(), n); }
    void pop_front(uint16_t n) { pop_front_shim(get_id(), n); }

private:
    HYB_DFB_SHIM static void wait_front_shim(uint32_t id, uint32_t n) { llk_wait_tiles(id, n); }
    HYB_DFB_SHIM static void pop_front_shim(uint32_t id, uint32_t n) { llk_pop_tiles(id, n); }
#elif defined(TRISC_PACK)
    void reserve_back(uint16_t n) { reserve_back_shim(get_id(), n); }
    void push_back(uint16_t n) { push_back_shim(get_id(), n); }

private:
    HYB_DFB_SHIM static void reserve_back_shim(uint32_t id, uint32_t n) {
        llk_wait_for_free_tiles<false, false, false>(id, n);
    }
    HYB_DFB_SHIM static void push_back_shim(uint32_t id, uint32_t n) { llk_push_tiles<false, false>(id, n); }
#endif
};

#if !defined(COMPILE_FOR_TRISC)
template <>
struct noc_traits_t<HybDataflowBuffer> : noc_traits_t<::DataflowBuffer> {};
template <>
inline constexpr bool noc_zero_l1_endpoint_v<HybDataflowBuffer> = true;
#endif
template <>
inline constexpr bool is_dataflow_buffer_v<HybDataflowBuffer> = true;

namespace hyb_fused {
using DataflowBuffer = ::HybDataflowBuffer;
}
namespace hyb_unified {
using DataflowBuffer = ::HybDataflowBuffer;
}
