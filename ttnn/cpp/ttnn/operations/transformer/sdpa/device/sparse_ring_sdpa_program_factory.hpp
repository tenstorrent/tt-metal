// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/transformer/sdpa/device/sparse_ring_sdpa_device_operation_types.hpp"

namespace ttnn::prim {

// Head-group K/V chains (default on); TT_SPARSE_RING_KV_CHAINS=0 turns them off (see the program factory). Read on
// every call and keyed in the program hash.
inline bool sparse_ring_kv_chains_enabled() {
    const char* e = std::getenv("TT_SPARSE_RING_KV_CHAINS");
    return !(e != nullptr && e[0] == '0');
}

// a51: GQA K/V sharing (TT_SPARSE_RING_GQA_SHARE=1, default off; keyed in the program hash). With GQA (NQH > NKH,
// chains off) the units are ordered (kv head, Q block, q head of the group) instead of (q head, Q block), so a core's
// consecutive units are the group's q heads on the same Q blocks: the reader streams each kept K/V piece once for all
// of them (a segment = one kv head) instead of once per q head. Load balancing is off with it.
inline uint32_t sparse_ring_gqa_share(uint32_t nqh, uint32_t nkh) {
    const char* e = std::getenv("TT_SPARSE_RING_GQA_SHARE");
    const bool on = e != nullptr && e[0] == '1';
    return (on && nkh > 0 && nqh > nkh && nqh % nkh == 0 && !sparse_ring_kv_chains_enabled()) ? nqh / nkh : 1u;
}

// a66: cross-device load balancing also with side queries (TT_SPARSE_RING_SIDE_REMOTE=1, default off; keyed in the
// program hash). Side units are never swapped (they sit after the swappable local Q blocks of each head); only the
// local Q blocks move between ring partners, which evens out the sequence shards' unequal window work (shards at
// the ends of the T axis have 3-4 neighbour slices instead of 5: 30 vs 45 ms per call at 514k tokens).
inline bool sparse_ring_side_remote() {
    const char* e = std::getenv("TT_SPARSE_RING_SIDE_REMOTE");
    return e != nullptr && e[0] == '1';
}

// a66: load balancing also when the balance kernel's local scratch exceeds its 8 KB local-memory budget (the refiner
// at full size: 513 Q blocks per head need ~4.6 KB > 3 KB): the scratch then lives in the balance core's L1 (slower
// uncached loads, once per call). TT_SPARSE_RING_BALANCE_L1=1, default off; keyed in the program hash.
inline bool sparse_ring_balance_l1() {
    const char* e = std::getenv("TT_SPARSE_RING_BALANCE_L1");
    return e != nullptr && e[0] == '1';
}

// a73 diagnosis only (TT_SPARSE_RING_DIAG, default 0; keyed in the program hash), bits (wrong output, timing only):
// 1 = the reader skips the K/V DRAM reads; compute step stages left out: 2 = the lazy-rescale test (and rescale),
// 4 = the row max, 8 = the row sums.
inline uint32_t sparse_ring_diag() {
    const char* e = std::getenv("TT_SPARSE_RING_DIAG");
    return e != nullptr ? static_cast<uint32_t>(std::atoi(e)) : 0u;
}

// a73: the reader issues a K/V piece's K and V reads together under one barrier (TT_SPARSE_RING_KV_ONEBAR=1, default
// off; keyed in the program hash). Same data, more reads in flight per core.
inline bool sparse_ring_kv_onebar() {
    const char* e = std::getenv("TT_SPARSE_RING_KV_ONEBAR");
    return e != nullptr && e[0] == '1';
}

// a73 "wsplit": the cores' unit counts per sequence shard instead of the even split, so each core gets the same work
// rather than the same number of units (window blocks at the frame edges keep fewer neighbours).
// TT_SPARSE_RING_CORE_UNITS="n,n,...;n,n,...": one list per shard (the device's coordinate on the ring axis), one count
// per worker core in flat order, each list summing to the device's units; anything else falls back to the even split.
// Default unset; keyed in the program hash (the string).
inline std::string sparse_ring_core_units_env() {
    const char* e = std::getenv("TT_SPARSE_RING_CORE_UNITS");
    return e != nullptr ? std::string(e) : std::string();
}

// a73 "need": per shard, a bitmask of the source shards whose K/V any of its Q blocks keeps
// (TT_SPARSE_RING_SHARD_NEED="m0,m1,...", one per shard). Ring iterations of other shards are dropped from the
// active mask, so the first pass's reader no longer waits for their arrival in the fused all-gather (the refiner:
// radius 2 over 8 T slices reads at most 5 of 8 shards). Default unset; keyed in the program hash.
inline std::string sparse_ring_shard_need_env() {
    const char* e = std::getenv("TT_SPARSE_RING_SHARD_NEED");
    return e != nullptr ? std::string(e) : std::string();
}

inline std::vector<std::vector<uint32_t>> sparse_ring_core_units();

inline std::vector<uint32_t> sparse_ring_shard_need() {
    std::vector<uint32_t> out;
    const std::string s = sparse_ring_shard_need_env();
    uint32_t v = 0;
    bool any = false;
    for (const char c : s) {
        if (c >= '0' && c <= '9') {
            v = v * 10 + static_cast<uint32_t>(c - '0');
            any = true;
        } else if (c == ',') {
            out.push_back(any ? v : 0xFFFFFFFFu);
            v = 0;
            any = false;
        }
    }
    if (any) {
        out.push_back(v);
    }
    return out;
}

inline std::vector<std::vector<uint32_t>> sparse_ring_core_units() {
    std::vector<std::vector<uint32_t>> lists;
    const std::string s = sparse_ring_core_units_env();
    if (s.empty()) {
        return lists;
    }
    lists.emplace_back();
    uint32_t v = 0;
    bool any = false;
    for (const char c : s) {
        if (c >= '0' && c <= '9') {
            v = v * 10 + static_cast<uint32_t>(c - '0');
            any = true;
        } else if (c == ',' || c == ';') {
            if (any) {
                lists.back().push_back(v);
            }
            v = 0;
            any = false;
            if (c == ';') {
                lists.emplace_back();
            }
        }
    }
    if (any) {
        lists.back().push_back(v);
    }
    return lists;
}

namespace detail {

struct SparseRingSDPADescriptorAdapterOperation {
    using operation_attributes_t = SparseRingSDPAParams;
    using tensor_args_t = SparseRingSDPAInputs;
    using spec_return_value_t = SparseRingSDPAResultSpec;
    using tensor_return_value_t = SparseRingSDPAResult;
};

}  // namespace detail

struct SparseRingSDPAProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const SparseRingSDPAParams& args,
        const SparseRingSDPAInputs& tensor_args,
        SparseRingSDPAResult& output_tensors,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

struct SparseRingSDPAMeshWorkloadFactory {
    using descriptor_adapter_t = ttnn::device_operation::MeshDeviceOperationAdapter<
        detail::SparseRingSDPADescriptorAdapterOperation>::DescriptorMeshWorkloadAdapter<SparseRingSDPAProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const SparseRingSDPAParams& args,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const SparseRingSDPAInputs& tensor_args,
        SparseRingSDPAResult& output_tensors);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const SparseRingSDPAParams& args,
        const SparseRingSDPAInputs& tensor_args,
        SparseRingSDPAResult& output_tensors);
};

static_assert(ttnn::device_operation::MeshWorkloadFactoryConcept<SparseRingSDPAMeshWorkloadFactory>);

}  // namespace ttnn::prim
