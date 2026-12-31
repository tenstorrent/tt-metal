// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Id-free (2.0) Blackhole LLK reduce: LLKMemDescriptor overloads (descriptor first) of the reduce unpack / math /
// pack calls, forwarding to the same unified cores as the CB-id API. Quasar's experimental/2_0/llk_reduce.h has the
// same names and signatures. The L1 bases are Quasar's buffer-descriptor bases; Blackhole ignores them.

#include <cstdint>
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"

#ifdef TRISC_UNPACK
#include "llk_unpack_AB_reduce_api.h"

template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type,
    ReduceDim dim>
inline void llk_unpack_AB_reduce_init(
    [[maybe_unused]] const std::uint32_t l1_base_data = 0, [[maybe_unused]] const std::uint32_t l1_base_scaler = 0) {
    llk_unpack_AB_reduce_init_impl<type, dim>(DATA_DESC.shape, SCALER_DESC.shape);
}

template <ckernel::experimental::LLKMemDescriptor DATA_DESC, PoolType type, ReduceDim dim>
inline void llk_unpack_AB_reduce(const std::uint32_t address_data, const std::uint32_t address_scaler) {
    llk_unpack_AB_reduce_impl<type, dim>(address_data, address_scaler);
}

/** @brief Column reduce with tilize-on-unpack of the data: not on Blackhole (Quasar only). Same names as Quasar. */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type>
inline void llk_unpack_reduce_tilize_init(
    [[maybe_unused]] const std::uint32_t ct_dim,
    [[maybe_unused]] const std::uint32_t l1_base_data = 0,
    [[maybe_unused]] const std::uint32_t l1_base_scaler = 0) {
    static_assert(DATA_DESC.format != DATA_DESC.format, "reduce_tilize: not on Blackhole");
}

/** @brief Column reduce with tilize-on-unpack of the data: not on Blackhole (Quasar only). Same names as Quasar. */
template <ckernel::experimental::LLKMemDescriptor DATA_DESC>
inline void llk_unpack_reduce_tilize(
    [[maybe_unused]] const std::uint32_t base_tile,
    [[maybe_unused]] const std::uint32_t tile_index,
    [[maybe_unused]] const std::uint32_t address_scaler) {
    static_assert(DATA_DESC.format != DATA_DESC.format, "reduce_tilize: not on Blackhole");
}
#endif

#ifdef TRISC_MATH
#include "llk_math_reduce_api.h"

template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type,
    ReduceDim dim,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    bool dense_tiles = false>
inline void llk_math_reduce_init() {
    static_assert(!dense_tiles, "dense_tiles is supported only on Quasar");
    llk_math_reduce_init_impl<type, dim, is_fp32_dest_acc_en, math_fidelity>(DATA_DESC.shape);
}

template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    PoolType type,
    ReduceDim dim,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity>
inline void llk_math_reduce(const std::uint32_t dst_index) {
    llk_math_reduce<type, dim, is_fp32_dest_acc_en, math_fidelity>(dst_index, DATA_DESC.shape);
}
#endif

#ifdef TRISC_PACK
#include "llk_pack_reduce_api.h"

/**
 * @brief Reduce pack setup: the packer edge mask for `dim`, and the packer ReLU off, as the Quasar reduce init leaves
 * it (the ReLU of an earlier 2.0 pack init does not carry into the reduce).
 */
template <ckernel::experimental::LLKMemDescriptor OUT_DESC, ReduceDim dim>
inline void llk_pack_reduce_mask_config([[maybe_unused]] const std::uint32_t l1_base_out = 0) {
    llk_pack_relu_config(ckernel::ReluConfig::none());
    llk_pack_reduce_mask_config_impl<dim, PackMode::Default>(OUT_DESC.shape);
}

/** @brief Reduce pack teardown: clears the packer edge mask back to the default (pass-through). */
inline void llk_pack_reduce_uninit() { llk_pack_reduce_mask_clear(); }
#endif
