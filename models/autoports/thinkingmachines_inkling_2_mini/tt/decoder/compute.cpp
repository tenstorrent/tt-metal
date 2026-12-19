// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/front.hpp"
#include "../controller/compute.hpp"
#ifdef INK_LOCAL_WO
#include "../controller/local.hpp"
#ifdef INK_WO_FOLD
#include "../controller/fold.hpp"
#endif
#elif defined(INK_WO_PLANES)
#include "../controller/split.hpp"
#endif
#include "../attention/sdpa_compute.hpp"
#include "../conv/compute.hpp"
#include "../kernels/fabric_worker.h"
#include "../moe/compute.hpp"
#include "args.hpp"
#ifdef INK_LOCAL_QKV
#include "local.hpp"
#if defined(INK_FOLD_QKV) || defined(INK_FOLD_BATCH)
#include "fold.hpp"
#endif
#endif
#ifdef INK_STRIPE_ROWS
#include "../stripe/partition.hpp"
#endif
#ifdef INK_STRIPE
#define INK_NARROW_COMPUTE
#include "../stripe/compute.hpp"
#endif

namespace ink::decoder {
#ifdef INK_BATCH_STRIPES
// Each producer sends one contiguous sequence of [96 high, 96 low]
// rows. Reconstruct only the live rows in the matching three tiles.
static __attribute__((noinline)) void compact_input() {
    DataflowBuffer landing(2), x(0);
    landing.wait_front(72);
    x.reserve_back(72);
    [[maybe_unused]] auto src = landing.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto input = reinterpret_cast<const uint16_t*>(src);
    auto output = reinterpret_cast<uint16_t*>(x.get_write_ptr() << 4);
    for (unsigned j = 0; j < 24; ++j) {
#pragma GCC unroll 1
        for (unsigned row = 0; row < INK_COMPACT_ROWS; ++row) {
            auto in = input + (j * INK_COMPACT_ROWS + row) * 192;
            auto out = output + j * 3072 + row * 16;
#pragma GCC unroll 12
            for (unsigned k = 0; k < 12; ++k) {
                auto face = (k % 6 / 2) * 1024 + (k / 6 * 2 + k % 2) * 256;
                __riscv_vse16_v_u16m2(out + face, __riscv_vle16_v_u16m2(in + k * 16, 16), 16);
            }
        }
    }
#endif
    x.push_back(72);
    landing.pop_front(72);
}
#endif

static __attribute__((noinline)) void prepare(const Plan& p, bool mlp) {
    unsigned n = p.blocks + (mlp && p.save);
#ifdef INK_HALF_MLP
    constexpr bool half_qkv = true;
#elif defined(INK_HALF_QKV)
    const bool half_qkv = !mlp;
#else
    [[maybe_unused]] constexpr bool half_qkv = false;
#endif
#ifdef INK_STRIPE
#ifdef INK_DIRECT
#ifdef INK_BATCH_STRIPES
    constexpr bool tile = false;
#elif defined(INK_HALF_FACES) || defined(INK_FACECAST)
    constexpr bool tile = true;
#else
    const bool tile = p.rows == 16;
#endif
#else
    constexpr bool tile = false;
#endif
#ifdef INK_STRIPE_ROWS
    const Partition part(p, mlp);
    if (part.split) {
        stripe::compute(
            p.worker % 24,
            n,
            p.control,
            part.count,
            true,
            split_input(mlp),
            part.first * 32,
            part.first,
            false,
            half_qkv);
    } else
#endif
        if (p.worker < 24 * (mlp ? 1 : p.groups())) {
#ifdef INK_CTRL_BALANCE
        stripe::compute(
            p.worker % 24,
            n,
            p.control,
            p.rows,
            tile,
            split_input(mlp),
            stripe_offset(p.rows, mlp),
            0,
            !mlp && p.rows == 1,
            half_qkv);
#else
            stripe::compute(
                p.worker % 24,
                n,
                p.control,
                p.rows,
                tile,
                split_input(mlp),
                stripe_offset(p.rows, mlp),
                0,
                false,
                half_qkv);
#endif
    }
    if (!tile) {
#ifdef INK_BATCH_STRIPES
#ifdef INK_FOLD_COMPACT
        if (!mlp) {
            local::folded_input();
            return;
        }
#endif
        compact_input();
        return;
#endif
#ifdef INK_STRIPE_LINEAR
        if (p.rows == 1 && split_input(mlp)) {
#ifdef INK_FOLD_QKV
            if (!mlp) {
                local::folded_input();
                return;
            }
#endif
            stripe::linear_input();
            return;
        }
#endif
        channel_input(p.worker, p.rows, n, 0, split_input(mlp));
    }
#else
    if (p.control && (!mlp || p.worker < 24)) {
        control::compute<true>(p.worker % 24, p.rows, n);
    }
    channel_input(p.worker, p.rows, n, p.control ? 0 : mlp ? 1 : p.groups());
#endif
}
#if defined(INK_LOW_QKV) || defined(INKLING_LOW_WO)
inline void combine_faces(unsigned rows, [[maybe_unused]] bool qkv = false) {
    DataflowBuffer x(17), y(16);
    x.wait_front(1);
    y.reserve_back(1);
    [[maybe_unused]] const auto src_address = x.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    using namespace rv;
    auto src = reinterpret_cast<const float*>(src_address);
    auto dst = reinterpret_cast<float*>(y.get_write_ptr() << 4);
    for (unsigned j = 0; j < 2; ++j) {
        for (unsigned i = 0; i < rows; ++i) {
            unsigned off = j * 256 + i * 16;
#if defined(INK_FOLD_QKV) || defined(INK_FOLD_BATCH)
            if (qkv) {
#ifdef INK_MASK_QKV_ROWS
                const auto folded = src + off;
#else
                const auto folded = src + j * 256 + i * 64;
#endif
                auto high = local::reduce_qkv(folded);
                auto low = local::reduce_qkv(folded + 512);
#ifdef INK_HALF_QKV
                high = mul(high, splat(0x1p-21f));
#ifdef INK_SIX_QKV
                low = mul(low, splat(0x1p-28f));
#else
                low = mul(low, splat(0x1p-31f));
#endif
#endif
                save(dst + off, add(high, low));
                continue;
            }
#endif
#ifdef INK_HALF_QKV
            if (qkv) {
#ifdef INK_SIX_QKV
                constexpr float low_scale = 0x1p-28f;
#else
                constexpr float low_scale = 0x1p-31f;
#endif
                save(
                    dst + off,
                    add(mul(read(src + off), splat(0x1p-21f)), mul(read(src + off + 512), splat(low_scale))));
                continue;
            }
#endif
#ifdef INK_HALF_WO
            if (!qkv) {
                save(
                    dst + off, add(mul(read(src + off), splat(0x1p-27f)), mul(read(src + off + 512), splat(0x1p-34f))));
                continue;
            }
#endif
            save(dst + off, add(read(src + off), read(src + off + 512)));
        }
    }
#endif
    y.push_back(1);
    x.pop_front(1);
}
#endif
static __attribute__((noinline)) void finish(const Plan& p, bool mlp) {
#ifndef INK_TP_CONV
    fabric_reduce();
#endif
    conv::compute(p.rows, p.chunk, mlp || !p.save);
}
}  // namespace ink::decoder
void kernel_main() {
    using namespace ink;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    const decoder::Plan p;
    decoder::prepare(p, false);
#if defined(INK_FOLD_BATCH) && !defined(INK_FOLD_COMPACT)
    local::fold_tiled();
#endif
    if (p.worker < 70) {
#ifdef INK_RESIDENT
        reconfig_data_format<SrcOrder::Reverse>(0, 48);
#ifdef INK_LOW_QKV
        pack_reconfig_data_format(17);
#ifdef INK_LOCAL_QKV
#if defined(INK_FOLD_QKV) || defined(INK_FOLD_BATCH)
        local::folded_product();
#else
        local::streamed();
#endif
        moe::store_tiles<17>();
#elif defined(INK_QKV_PLANES)
        DataflowBuffer(0).wait_front(72);
        matmul_block_init(0, 48);
        tile_regs_acquire();
        for (uint32_t pass = 0; pass < INK_QKV_PLANES; ++pass) {
            moe::project_into<0, 48, 24>(0);
        }
        DataflowBuffer(0).pop_front(72);
        moe::store_tiles<17>();
#else
        project<0, 48, 17, 72, 24>();
#endif
        decoder::combine_faces(p.rows, true);
#else
        pack_reconfig_data_format(16);
        project<0, 48, 16, 72, 24>();
#endif
#else
        reconfig_data_format<SrcOrder::Reverse>(0, 1);
        pack_reconfig_data_format(16);
        project<0, 1, 16, 72, 8>();
#endif
    } else {
        DataflowBuffer x(0);
        x.wait_front(72);
        x.pop_front(72);
    }
#if defined(INK_FOLD_QKV) || defined(INK_FOLD_BATCH)
    DataflowBuffer(2).pop_front(72);
#endif
    attn::prologue_compute(p.worker, p.rows, p.full, p.chunk);
#ifdef INK_TINY_HEADS
    // The last prologue use of 32-row operands is complete. Only the
    // query and probability matrix and their results switch geometry.
    if (p.worker < 64) {
        reconfig_full_operand<SrcOrder::Reverse>(18, 21);
        pack_reconfig_data_format<true>(24);
    }
#endif
    attn::sdpa_compute(p.worker, p.rows, p.full);
#ifdef INK_TINY_HEADS
    reconfig_full_operand<SrcOrder::Reverse>(3, 1);
    pack_reconfig_data_format<true>(17);
#else
    reconfig_data_format<SrcOrder::Reverse>(3, 1);
#endif
#ifdef INKLING_LOW_WO
    pack_reconfig_data_format(17);
#ifdef INK_LOCAL_WO
    // CB61 aliases all 72 retired QKV input tiles. Publish 24 pages
    // per iteration, using the first eight for lane masks. All three
    // slots complete eight full rotations before the MLP input arrives.
#ifdef INK_WO_FOLD
    if (p.rows <= control::fold_rows) {
        control::folded_projection<3, 1, 61, 17, 24>(p.rows);
    } else
#endif
    {
        reconfig_data_format<SrcOrder::Reverse>(3, 61);
        control::local_projection<3, 1, 61, 17, 24, 8, 1, true, true, 3, 24>();
    }
#elif defined(INK_WO_PLANES)
    control::split_project<3, 1, 17, 24, 8, INK_WO_PLANES>();
#else
    project<3, 1, 17, 24, 8>();
#endif
    decoder::combine_faces(p.rows);
#else
    pack_reconfig_data_format(16);
    project<3, 1, 16, 24, 8>();
#endif
    decoder::finish(p, false);
    decoder::prepare(p, true);
    DataflowBuffer signal(34);
    signal.reserve_back(1);
    signal.push_back(1);
    moe::compute(p.worker);
    decoder::finish(p, true);
}
