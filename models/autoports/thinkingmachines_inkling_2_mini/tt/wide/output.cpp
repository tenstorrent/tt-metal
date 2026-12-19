// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "../kernels/gemm.hpp"
#ifdef INK_LOCAL_WO
#include "../controller/local.hpp"
#ifdef INK_WO_FUSE
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// In the fused layout the first four tiles are high partials and
// the next four are the corrections for the very same row.
template <unsigned N>
inline void merge_wo_terms() {
#pragma GCC unroll 2
    for (unsigned j = 0; j < N; ++j) {
        sfpi::vFloat hi = (sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[32])) +
                          (sfpi::vFloat(sfpi::dst_reg[64]) + sfpi::vFloat(sfpi::dst_reg[96]));
        sfpi::vFloat lo = (sfpi::vFloat(sfpi::dst_reg[128]) + sfpi::vFloat(sfpi::dst_reg[160])) +
                          (sfpi::vFloat(sfpi::dst_reg[192]) + sfpi::vFloat(sfpi::dst_reg[224]));
#ifdef INK_HALF_WO
        sfpi::dst_reg[0] = hi * 0x1p-27f + lo * 0x1p-34f;
#else
        sfpi::dst_reg[0] = hi + lo;
#endif
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
namespace ckernel {
inline void merge_wo_tile() {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, merge_wo_terms, (8), 0, VectorMode::RC));
}
}  // namespace ckernel
#endif
#ifdef INK_WO_MASK_WAVE
namespace ckernel {
// One row uses all 24 weight tiles. Each provides two consecutive
// groups of four masks sharing the same activation tile. Keep the
// destination offset fixed through all 48 updates of the row.
ALWI void wo_mask_row(unsigned first, unsigned dst, uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(60, 0, call_line);
    UNPACK(({
        for (unsigned k = 0; k < 24; ++k) {
            llk_unpack_AB_matmul(0, 60, first + k * 8, k * 8, 4, 1, 1);
            llk_unpack_AB_matmul(0, 60, first + k * 8, k * 8 + 4, 4, 1, 1);
        }
    }));
    MATH((matmul_block_math_dynamic_throttle<true>(0, 60, dst, 0, 4, 1, 48)));
}
}  // namespace ckernel
#endif
#endif
#ifdef INKLING_LOW_WO
#include "planes.hpp"
#endif
#else
#include "../controller/dm.hpp"
#endif

#ifdef INK_WO_PLANES
constexpr unsigned weight_tiles = 24 * INK_WO_PLANES;
#else
constexpr unsigned weight_tiles = 24;
#endif
#ifdef INKLING_LOW_WO
constexpr unsigned wave = 4, pitch = 2 * wave;
#else
constexpr unsigned wave = 8, pitch = wave;
#endif
#ifdef COMPILE_FOR_NCRISC
namespace ink::wide {
inline void wait(control::Group group, unsigned local) {
    const Noc noc;
    auto xy = group.coord(0);
    Semaphore<>(0).up(noc, xy & 255, xy >> 8, 1);
    if (!local) {
#ifdef INK_WO_GRID
        group.await(0, 12);
        group.notify(12, 1);
#else
        group.await(0, 24);
        group.notify(24, 1);
#endif
    }
    group.await(1, 1);
}
}  // namespace ink::wide
#endif

#ifdef INK_WO_GRID
namespace {
inline void project_column(unsigned blocks, unsigned first_row, unsigned column) {
#else
void kernel_main() {
    const auto blocks = get_arg_val<uint32_t>(0);
#endif
#ifdef COMPILE_FOR_TRISC
#ifndef INK_WO_GRID
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#endif
    DataflowBuffer x(0), w(1), out(16);
#if defined(INKLING_LOW_WO) && !defined(INK_WO_FUSE)
    DataflowBuffer pair(17);
    pack_reconfig_data_format(17);
#endif
    matmul_block_init(0, 1);
    w.wait_front(weight_tiles);
#ifdef INK_LOCAL_WO
    // The dense 24-tile bank stays resident until the masks are built.
    // One expansion serves all high and low waves in the launch.
    DataflowBuffer masks(60);
    masks.reserve_back(192);
    [[maybe_unused]] const auto source = w.get_tile_address(0);
#ifdef TRISC_PACK
    for (unsigned k = 0; k < 24; ++k) {
        ink::control::scatter(
            reinterpret_cast<const uint32_t*>(source + k * 2048),
            reinterpret_cast<uint32_t*>(masks.get_write_ptr() << 4) + k * 4096,
            true);
    }
#endif
    masks.push_back(192);
    masks.wait_front(192);
    reconfig_data_format<SrcOrder::Reverse>(0, 60);
#if defined(INK_WO_MASK_BLOCK) || defined(INK_WO_MASK_WAVE)
    matmul_block_init<true>(0, 60, 0, 4, 1, 1);
#elif defined(INK_WO_MASK_PAIR)
    matmul_block_init(0, 60, 0, 4, 2, 1);
#else
    matmul_block_init(0, 60);
#endif
#ifdef INK_HALF_WO
    ink::attn::half_inputs<false>();
#endif
#endif
    for (unsigned start = 0; start < blocks; start += wave) {
        x.wait_front(pitch * 24);
        out.reserve_back(wave);
#ifdef INKLING_LOW_WO
#ifdef INK_WO_FUSE
        constexpr unsigned groups = 1, group_size = pitch;
#else
        pair.reserve_back(pitch);
        constexpr unsigned groups = 2, group_size = wave;
#endif
        for (unsigned z = 0; z < groups; ++z) {
#ifdef INK_LOCAL_WO
            for (unsigned first = 0; first < group_size; first += 2) {
                tile_regs_acquire();
#ifdef INK_WO_MASK_WAVE
                ckernel::wo_mask_row(z * wave + first, 0);
                ckernel::wo_mask_row(z * wave + first + 1, 4);
#else
                for (unsigned k = 0; k < 24; ++k) {
#if defined(INK_WO_MASK_BLOCK) || defined(INK_WO_MASK_PAIR)
                    for (unsigned lane = 0; lane < 8; lane += 4) {
                        const unsigned src = k * pitch + z * wave + first;
                        const unsigned mask = k * 8 + lane;
#ifdef INK_WO_MASK_PAIR
                        matmul_block(0, 60, src, mask, 0, 0, 4, 2, 1);
#else
                        matmul_block<true>(0, 60, src, mask, 0, 0, 4, 1, 1);
                        matmul_block<true>(0, 60, src + 1, mask, 4, 0, 4, 1, 1);
#endif
                    }
#else
                    for (unsigned lane = 0; lane < 8; ++lane) {
                        const unsigned src = k * pitch + z * wave + first;
                        const unsigned mask = k * 8 + lane;
                        matmul_block(0, 60, src, mask, lane % 4, 0, 1, 1, 1);
                        matmul_block(0, 60, src + 1, mask, 4 + lane % 4, 0, 1, 1, 1);
                    }
#endif
                }
#endif
#ifdef INK_WO_FUSE
                ckernel::merge_wo_tile();
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, 16);
#else
                ckernel::merge_dense_tile<0>();
                ckernel::merge_dense_tile<4>();
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, 17);
                pack_tile(4, 17);
#endif
                tile_regs_release();
            }
#else
            tile_regs_acquire();
#ifdef INK_WO_PLANES
            for (unsigned pass = 0; pass < INK_WO_PLANES; ++pass) {
                for (unsigned k = 0; k < 24; ++k) {
                    for (unsigned j = 0; j < wave; ++j) {
                        matmul_block(0, 1, k * pitch + z * wave + j, pass * 24 + k, j, 0, 1, 1, 1);
                    }
                }
            }
#else
            for (unsigned k = 0; k < 24; ++k) {
                for (unsigned j = 0; j < wave; ++j) {
                    matmul_block(0, 1, k * pitch + z * wave + j, k, j, 0, 1, 1, 1);
                }
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (unsigned j = 0; j < wave; ++j) {
                pack_tile(j, 17);
            }
            tile_regs_release();
#endif
        }
#ifndef INK_WO_FUSE
        ink::wide::combine(pair, out, wave);
#endif
#else
        unsigned rows = blocks - start < wave ? blocks - start : wave;
        for (unsigned base = 0; base < rows; base += 4) {
            unsigned n = rows - base < 4 ? rows - base : 4;
            tile_regs_acquire();
            for (unsigned k = 0; k < 24; ++k) {
                for (unsigned j = 0; j < n; ++j) {
                    matmul_block(0, 1, k * wave + base + j, k, j, 0, 1, 1, 1);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (unsigned j = 0; j < n; ++j) {
                pack_tile(j, 16);
            }
            tile_regs_release();
        }
#endif
        x.pop_front(pitch * 24);
        out.push_back(wave);
    }
#ifdef INK_LOCAL_WO
    masks.pop_front(192);
#endif
    w.pop_front(weight_tiles);
#else
    constexpr auto a = TensorAccessorArgs<0>();
#ifdef INK_WO_GRID
    constexpr unsigned base = 3;
    auto tensor = TensorAccessor(a, get_arg_val<uint32_t>(base));
#else
    auto worker = get_arg_val<uint32_t>(1);
    auto tensor = TensorAccessor(a, get_arg_val<uint32_t>(2));
#endif
#ifdef COMPILE_FOR_NCRISC
#ifdef INK_WO_GRID
    auto w = TensorAccessor(a, get_arg_val<uint32_t>(base + 1));
    const ink::control::Group group{base + 2};
    constexpr unsigned peers = 12;
    const auto local = column % peers;
    DataflowBuffer x(0), temp(2);
    ink::stream<1, weight_tiles, 8>(w, column * weight_tiles);
    for (unsigned start = 0; start < blocks; start += wave) {
        unsigned n = blocks - start < wave ? blocks - start : wave;
        auto bottom = TensorAccessor(a, get_arg_val<uint32_t>(base + 2 + peers));
        for (unsigned part = 0; part < 24 / peers; ++part) {
            const unsigned offset = temp.get_write_ptr() + part * pitch * 2048;
            for (unsigned j = 0; j < wave; ++j) {
                unsigned row = (first_row + start + (j < n ? j : 0)) * 24 + local + part * peers;
                const unsigned hi = 2 * j, lo = hi + 1;
                noc_async_read(tensor.get_noc_addr(row), offset + hi * 2048, 2048);
                noc_async_read(bottom.get_noc_addr(row), offset + lo * 2048, 2048);
            }
        }
        const unsigned count = pitch;
        x.reserve_back(pitch * 24);
        noc_async_read_barrier();
        ink::wide::wait(group, local);
        for (unsigned peer = 0; peer < peers; ++peer) {
            auto xy = group.coord((local + peer) % peers);
            for (unsigned part = 0; part < 24 / peers; ++part) {
                auto target = x.get_write_ptr() + (local + part * peers) * pitch * 2048;
                auto src = temp.get_write_ptr() + part * pitch * 2048;
                noc_async_write(src, get_noc_addr(xy & 255, xy >> 8, target), count * 2048);
            }
        }
#else
    auto w = TensorAccessor(a, get_arg_val<uint32_t>(3));
    const ink::control::Group group{4};
    const auto local = worker % 24;
    DataflowBuffer x(0), temp(2);
    ink::stream<1, weight_tiles, 8>(w, worker * weight_tiles);
    for (unsigned start = 0; start < blocks; start += wave) {
        unsigned n = blocks - start < wave ? blocks - start : wave;
#ifdef INKLING_LOW_WO
        auto bottom = TensorAccessor(a, get_arg_val<uint32_t>(28));
        for (unsigned j = 0; j < wave; ++j) {
            unsigned row = (start + (j < n ? j : 0)) * 24 + local;
#ifdef INK_WO_FUSE
            const unsigned hi = 2 * j, lo = hi + 1;
#else
            const unsigned hi = j, lo = j + wave;
#endif
            noc_async_read(tensor.get_noc_addr(row), temp.get_write_ptr() + hi * 2048, 2048);
            noc_async_read(bottom.get_noc_addr(row), temp.get_write_ptr() + lo * 2048, 2048);
        }
        const unsigned count = pitch;
#else
        const unsigned count = n;
        for (unsigned j = 0; j < n; ++j) {
            noc_async_read(tensor.get_noc_addr((start + j) * 24 + local), temp.get_write_ptr() + j * 2048, 2048);
        }
#endif
        x.reserve_back(pitch * 24);
        noc_async_read_barrier();
        ink::wide::wait(group, local);
        for (unsigned peer = 0; peer < 24; ++peer) {
            auto xy = group.coord((local + peer) % 24);
            auto target = x.get_write_ptr() + local * pitch * 2048;
            noc_async_write(temp.get_write_ptr(), get_noc_addr(xy & 255, xy >> 8, target), count * 2048);
        }
#endif
        noc_async_write_barrier();
        ink::wide::wait(group, local);
        x.push_back(pitch * 24);
    }
#else
    DataflowBuffer out(16);
    for (unsigned start = 0; start < blocks; start += wave) {
        out.wait_front(wave);
        for (unsigned j = 0; j < wave && j + start < blocks; ++j) {
#ifdef INK_WO_GRID
            noc_async_write(
                out.get_read_ptr() + j * 4096, tensor.get_noc_addr((first_row + start + j) * 72 + column), 4096);
#else
            noc_async_write(out.get_read_ptr() + j * 4096, tensor.get_noc_addr((start + j) * 72 + worker), 4096);
#endif
        }
        noc_async_write_barrier();
        out.pop_front(wave);
    }
#endif
#endif
}
#ifdef INK_WO_GRID
}  // namespace

void kernel_main() {
#ifdef COMPILE_FOR_TRISC
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#endif
    // The last 36 workers each cover two columns, reusing the mask buffer.
    const auto blocks = get_arg_val<uint32_t>(0);
    const auto col = get_arg_val<uint32_t>(1);
    const auto offset = get_arg_val<uint32_t>(2);
    project_column(blocks, offset, col);
    if (offset) {
        project_column(blocks, offset, col + 12);
    }
}
#endif
