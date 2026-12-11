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

// Only the role that drives a side gets a call: off-role the inline version compiles to nothing. Each call takes the
// DFB id and builds its DataflowBuffer inside, so the caller's DataflowBuffer stays out of memory.
#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_PACK)
HYB_DFB_SHIM void hyb_dfb_reserve_back(uint32_t id, uint32_t n) { ::DataflowBuffer(id).reserve_back(n); }
HYB_DFB_SHIM void hyb_dfb_push_back(uint32_t id, uint32_t n) { ::DataflowBuffer(id).push_back(n); }
#endif
#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_UNPACK)
HYB_DFB_SHIM void hyb_dfb_wait_front(uint32_t id, uint32_t n) { ::DataflowBuffer(id).wait_front(n); }
HYB_DFB_SHIM void hyb_dfb_pop_front(uint32_t id, uint32_t n) { ::DataflowBuffer(id).pop_front(n); }
#endif

class HybDataflowBuffer : public ::DataflowBuffer {
public:
    using ::DataflowBuffer::DataflowBuffer;

#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_PACK)
    void reserve_back(uint16_t n) { hyb_dfb_reserve_back(get_id(), n); }
    void push_back(uint16_t n) { hyb_dfb_push_back(get_id(), n); }
#endif
#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_UNPACK)
    void wait_front(uint16_t n) { hyb_dfb_wait_front(get_id(), n); }
    void pop_front(uint16_t n) { hyb_dfb_pop_front(get_id(), n); }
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
using DataflowBufferAnyPattern = ::HybDataflowBuffer;
}
namespace hyb_unified {
using DataflowBuffer = ::HybDataflowBuffer;
using DataflowBufferAnyPattern = ::HybDataflowBuffer;
}
