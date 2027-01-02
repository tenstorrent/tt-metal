// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/tensor/tensor_accessor_args.h"
#include "internal/tensor/lta_layout.h"

namespace tensor_accessor {

// Whether the shard geometry of the tensor described by TensorAccessorArgs `Args` is known at compile time: the
// tensor is sharded, and its rank, bank count and both shapes are compile-time args.
template <typename Args>
inline constexpr bool kHasCompileTimeShardGeometry =
    Args::is_sharded && !Args::rank_is_crta && !Args::num_banks_is_crta && !Args::tensor_shape_is_crta &&
    !Args::shard_shape_is_crta;

namespace detail {

// Returns the shard distribution of the tensor described by TensorAccessorArgs `Args`.
// Precondition: kHasCompileTimeShardGeometry<Args>.
template <typename Args>
constexpr ShardDistribution compile_time_shard_distribution() {
    static_assert(kHasCompileTimeShardGeometry<Args>, "The shard geometry of this tensor is not known at compile time");
    ShardDistribution distribution{Args::RankCT, Args::NumBanksCT, Args::is_shard_contiguous};
    for (uint32_t i = 0; i < Args::RankCT; ++i) {
        distribution.tensor_shape_in_pages[i] = kernel_compile_time_args[Args::TensorShapeCTAOffset + i];
        distribution.shard_shape_in_pages[i] = kernel_compile_time_args[Args::ShardShapeCTAOffset + i];
    }
    return distribution;
}

}  // namespace detail

// The shard geometry of the tensor described by TensorAccessorArgs `Args`, computed at compile time.
// Precondition: kHasCompileTimeShardGeometry<Args>.
template <typename Args>
inline constexpr ShardGeometry kShardGeometry = make_shard_geometry(detail::compile_time_shard_distribution<Args>());

// Returns the shard geometry of the sharded tensor described by TensorAccessorArgs `Args`. It is computed at compile
// time when kHasCompileTimeShardGeometry<Args>, and from the tensor's CRTAs otherwise.
template <typename Args>
ShardGeometry shard_geometry() {
    if constexpr (kHasCompileTimeShardGeometry<Args>) {
        return kShardGeometry<Args>;
    } else {
        const Args args{};
        ShardDistribution distribution{args.get_rank(), args.get_num_banks(), args.resolve_shard_contiguous()};
        for (uint32_t i = 0; i < distribution.rank; ++i) {
            if constexpr (Args::tensor_shape_is_crta) {
                distribution.tensor_shape_in_pages[i] =
                    get_common_arg_val<uint32_t>(args.tensor_shape_crta_offset() + i);
            } else {
                distribution.tensor_shape_in_pages[i] = kernel_compile_time_args[Args::TensorShapeCTAOffset + i];
            }
            if constexpr (Args::shard_shape_is_crta) {
                distribution.shard_shape_in_pages[i] = get_common_arg_val<uint32_t>(args.shard_shape_crta_offset() + i);
            } else {
                distribution.shard_shape_in_pages[i] = kernel_compile_time_args[Args::ShardShapeCTAOffset + i];
            }
        }
        return make_shard_geometry(distribution);
    }
}

}  // namespace tensor_accessor
