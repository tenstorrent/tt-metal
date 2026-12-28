// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t tile_index(uint32_t row, uint32_t col) {
    return (col / 32) * 1024 + (row / 16) * 512 + ((col / 16) % 2) * 256 + (row % 16) * 16 + col % 16;
}

inline uint32_t lookup(const volatile tt_l1_ptr uint32_t* table, uint32_t bits) {
    const uint32_t magnitude = bits & 0x7fff;
    const uint32_t index = magnitude - 0x3000;
    if (index < 0x1800) {
        return table[(bits >> 15) * 0x1800 + index];
    }
    return magnitude < 0x3000 ? 512u << 22 : 0;
}
}  // namespace

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto lut = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    const auto coins = TensorAccessor(c, get_arg_val<uint32_t>(2), 128);
    const auto output = TensorAccessor(d, get_arg_val<uint32_t>(3), 512);
    const uint32_t lane = get_arg_val<uint32_t>(4);

    const uint32_t rows = get_arg_val<uint32_t>(5);
    const uint32_t lanes = get_arg_val<uint32_t>(6);
    const uint32_t first = get_arg_val<uint32_t>(7);
    const uint32_t stride = get_arg_val<uint32_t>(8);
    if (first >= rows) {
        return;
    }
    const uint32_t buf = get_write_ptr(get_arg_val<uint32_t>(9));
    const uint32_t coin_addr = buf + 24 * 2048;
    const uint32_t tile_addr = coin_addr + 640;
    const uint32_t result_addr = tile_addr + 8 * 2048;
    const uint32_t work_addr = result_addr + 512;
    auto table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    auto u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coin_addr);
    auto tiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_addr);
    auto result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_addr);
    auto scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work_addr);

    for (uint32_t i = 0; i < 24; ++i) {
        noc_async_read(lut.get_noc_addr(i), buf + i * 2048, 2048);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read(coins.get_noc_addr(i), coin_addr + i * 128, 128);
    }
    noc_async_read(coins.get_noc_addr(6), coin_addr + 512, 128);
    for (uint32_t block = lane; block < 251; block += lanes) {
        for (uint32_t t = 0; t < 8; ++t) {
            noc_async_read(logits.get_noc_addr(block * 8 + t), tile_addr + t * 2048, 2048);
        }
        noc_async_read_barrier();

        for (uint32_t row0 = first; row0 < rows; row0 += stride) {
            for (uint32_t row = row0; row < row0 + 8 && row < rows; ++row) {
                uint32_t peak = 0;
                bool valid = true;
                for (uint32_t face = 0; face < 256; face += 16) {
                    const uint32_t pos = tile_index(row, face);
#pragma GCC unroll 4
                    for (uint32_t k = 0; k < 16; ++k) {
                        const uint32_t code = lookup(table, tiles[pos + k]);
                        valid &= code != 0;
                        peak = code > peak ? code : peak;
                        scratch[face + k] = code;
                    }
                }
                peak >>= 22;
                auto masses = scratch + 256;
                uint64_t total = 0;
                for (uint32_t face = 0; face < 256; face += 16) {
                    uint64_t mass = 0;
#pragma GCC unroll 4
                    for (uint32_t k = 0; k < 16; ++k) {
                        const uint32_t code = scratch[face + k];
                        const uint32_t shift = peak - (code >> 22);
                        const uint32_t weight = shift >= 32 ? 0 : ((code << 9) | 0x80000000u) >> shift;
                        scratch[face + k] = weight;
                        mass += weight;
                    }
                    masses[face / 8] = uint32_t(mass);
                    masses[face / 8 + 1] = uint32_t(mass >> 32);
                    total += mass;
                }
                const uint64_t uniform = u[32 * ((u[128] + block) / 128) + row];
                uint64_t target = (total >> 32) * uniform + ((uint32_t(total) * uniform) >> 32);
                uint32_t j = 0;
                for (; j < 240; j += 16) {
                    const uint64_t mass = masses[j / 8] | (uint64_t(masses[j / 8 + 1]) << 32);
                    if (target < mass) {
                        break;
                    }
                    target -= mass;
                }
                uint32_t selected = scratch[j];
                while (j < 255 && target >= selected) {
                    target -= selected;
                    selected = scratch[++j];
                }
                auto out = result + 4 * (row - row0);
                out[0] = uint32_t(total);
                out[1] = uint32_t(total >> 32);
                out[2] = (peak << 8) | j;
                out[3] = valid ? selected : 0;
            }
            noc_async_write(result_addr, output.get_noc_addr(block) + row0 * 16, 128);
            noc_async_write_barrier();
        }
    }
}
