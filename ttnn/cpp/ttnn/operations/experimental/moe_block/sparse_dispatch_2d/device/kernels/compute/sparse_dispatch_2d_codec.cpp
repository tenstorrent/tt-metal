// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Lossless 13-bit transport for Blackhole. SFPU runs on raw UInt16 tiles.
// A piece is five to seven groups of 16 vectors of 32 BF16 bit patterns. Subtract
// 100 << 7 from each nonzero lane. Exponents 100..131 now have three zero bits
// between the sign and the 12 low bits. OR-reduce these bits in LReg5:
// any set bit means that the sender must fetch the original row instead.
//
// Within a group, the first 12 vectors each carry three bits of vectors
// 12..14. Vector 15 carries their three signs. The packed groups occupy
// vectors starting at kPackedStart in DEST. The odd half of the last 64-value block
// carries the validity mask. Unpacking reverses the order of the in-place
// transformation, so neither pass can overwrite a later input.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_layout.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_names.hpp"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

constexpr uint32_t dispatch_groups = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kGroupsPerPiece);

MATH(namespace ckernel::sfpu {
    namespace wire = sparse_dispatch_2d_layout::codec;
    constexpr uint32_t kShiftFromSource = 0b101;  // Blackhole immediate shift of VC into VD
    constexpr uint32_t kAdd = sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE;
    constexpr uint32_t kBias = 100u << 7;

    ALWI void enable_all_lanes() { TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI); }

    template <uint32_t reg, uint32_t index>
    ALWI void load_raw() {
        TTI_SFPLOAD(reg, InstrModLoadStore::UINT16, ADDR_MOD_7, 2 * index);
    }
    template <uint32_t reg, uint32_t index>
    ALWI void store_raw() {
        TTI_SFPSTORE(reg, InstrModLoadStore::UINT16, ADDR_MOD_7, 2 * index);
    }
    template <uint32_t reg, uint32_t index>
    ALWI void load_biased() {
        load_raw<reg, index>();
        // Reserve code 0 for +0. A nonzero input that subtracts to zero
        // (0x3200) must go raw. The second test only sees nonzero inputs.
        TTI_SFPSETCC(0, reg, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPIADD(0, p_sfpu::LREG7, reg, kAdd);
        TTI_SFPOR(0, reg, p_sfpu::LREG5, 0);
        TTI_SFPSETCC(0, reg, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPOR(0, p_sfpu::LREG6, p_sfpu::LREG5, 0);
        enable_all_lanes();
    }

    template <uint32_t reg, uint32_t index>
    ALWI void store_unbiased() {
        TTI_SFPSETCC(0, reg, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPIADD(0, p_sfpu::LREG7, reg, kAdd);
        enable_all_lanes();
        store_raw<reg, index>();
    }

    template <bool encode, int raw, int packed, int part, int i = 0>
    ALWI void move_chunk() {
        constexpr int shift = 12 - 3 * i;
        constexpr int v = 4 * part + i;
        if constexpr (encode) {
            load_biased<p_sfpu::LREG0, raw + v>();
            TTI_SFPSHFT(shift, p_sfpu::LREG1, p_sfpu::LREG2, kShiftFromSource);
            TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG2, 0);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            store_raw<p_sfpu::LREG0, packed + v>();
        } else {
            load_raw<p_sfpu::LREG0, packed + v>();
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
            TTI_SFPAND(0, p_sfpu::LREG5, p_sfpu::LREG2, 0);
            TTI_SFPSHFT((-shift) & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, kShiftFromSource);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
            TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG0, 0);
            store_unbiased<p_sfpu::LREG0, raw + v>();
        }
        if constexpr (i < 3) {
            move_chunk<encode, raw, packed, part, i + 1>();
        }
    }

    template <bool encode, int raw, int packed, int part = 0>
    ALWI void move_extra_vector() {
        constexpr int extra = raw + 12 + part;
        if constexpr (encode) {
            load_biased<p_sfpu::LREG1, extra>();
            move_chunk<true, raw, packed, part>();
            TTI_SFPSHFT((part - 3) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG2, kShiftFromSource);
            TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_USHORT, 0x1000 << part);
            TTI_SFPAND(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG4, 0);
        } else {
            TTI_SFPSHFT(3 - part, p_sfpu::LREG4, p_sfpu::LREG1, kShiftFromSource);
            TTI_SFPAND(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
            move_chunk<false, raw, packed, part>();
            store_unbiased<p_sfpu::LREG1, extra>();
        }
        if constexpr (part < 2) {
            move_extra_vector<encode, raw, packed, part + 1>();
        }
    }

    template <bool encode, int step = 0>
    ALWI void move_group() {
        constexpr int group = encode ? dispatch_groups - 1 - step : step;
        constexpr int raw = 16 * group;
        constexpr int packed = wire::kPackedStart + wire::kPackedVectors * group;
        static_assert(packed >= raw + 16);
        if constexpr (encode) {
            load_biased<p_sfpu::LREG4, raw + 15>();
            move_extra_vector<true, raw, packed>();
            store_raw<p_sfpu::LREG4, packed + 12>();
        } else {
            load_raw<p_sfpu::LREG4, packed + 12>();
            move_extra_vector<false, raw, packed>();
            TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG4, 0);
            store_unbiased<p_sfpu::LREG4, raw + 15>();
        }
        if constexpr (step + 1 < dispatch_groups) {
            move_group<encode, step + 1>();
        }
    }

    inline void enc() {
        enable_all_lanes();
        // Sign-extend the negative bias so 0x3200 subtracts to 32-bit zero.
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_SHORT, 0x10000 - kBias);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, 0x7000);
        TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 0);
        move_group<true>();
        TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG5, 0);
        constexpr int end = wire::kPackedStart + wire::kPackedVectors * dispatch_groups;
        if constexpr (end % 2 == 0) {
            store_raw<p_sfpu::LREG5, end>();  // Pad the low half of the validity block.
        }
        store_raw<p_sfpu::LREG5, end | 1>();
    }

    inline void dec() {
        enable_all_lanes();
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, kBias);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, 0x8fff);
        TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 0x7000);
        TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
        move_group<false>();
    }
}  // namespace ckernel::sfpu
)
void kernel_main() {
    using namespace sparse_dispatch_2d_layout::codec;
    constexpr uint32_t cb_incoming = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kIncomingCb);
    constexpr uint32_t cb_input = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kInputCb);
    constexpr uint32_t cb_queue = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kQueueCb);
    constexpr uint32_t cb_encoded = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kEncodedCb);
    constexpr uint32_t cb_output = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kOutputCb);
    constexpr uint32_t waves = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWaves);
    constexpr uint32_t pieces = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPieces);
    constexpr uint32_t n = waves * pieces;
    constexpr uint32_t pages = waves * get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshRows) *
                               get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshColumns);
    // Pad each raw piece to four opaque UInt16 tiles. Only whole groups are encoded.
    compute_kernel_hw_startup(cb_input, cb_encoded);
    copy_init(cb_input);
    // Reset SFPU state once, including any index tracking left by a previous kernel.
    MATH((ckernel::llk_math_sfpu_init_once()));
    for (uint32_t i = 0; i < n; i++) {
        cb_wait_front(cb_input, kRawTiles);
        tile_regs_acquire();
        for (uint32_t j = 0; j < kRawTiles; j++) {
            copy_tile(cb_input, j, j);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::enc, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        cb_pop_front(cb_input, kRawTiles);
        cb_reserve_back(cb_encoded, kRawTiles);
        tile_regs_wait();
        for (uint32_t j = 0; j < kRawTiles; j++) {
            pack_tile(j, cb_encoded);
        }
        tile_regs_release();
        cb_push_back(cb_encoded, kRawTiles);
    }
    // Hold the whole landing area at a fixed read pointer. Only a queued
    // page is ready to copy. read_tile_value broadcasts its index to all TRISCs.
    constexpr uint32_t incoming_tiles = pages * pieces * kIncomingTiles;
    copy_init(cb_incoming);
    cb_wait_front(cb_incoming, incoming_tiles);
    for (;;) {
        cb_wait_front(cb_queue, 1);
        auto page = read_tile_value(cb_queue, 0, 0);
        cb_pop_front(cb_queue, 1);
        if (page >= pages) {
            break;
        }
        for (uint32_t part = 0; part < pieces; ++part) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < kIncomingTiles; j++) {
                copy_tile(cb_incoming, kIncomingTiles * (page * pieces + part) + j, 1 + j);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::dec, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            cb_reserve_back(cb_output, kRawTiles);
            tile_regs_wait();
            for (uint32_t j = 0; j < kRawTiles; j++) {
                pack_tile(j, cb_output);
            }
            tile_regs_release();
            cb_push_back(cb_output, kRawTiles);
        }
    }
    cb_pop_front(cb_incoming, incoming_tiles);
}
