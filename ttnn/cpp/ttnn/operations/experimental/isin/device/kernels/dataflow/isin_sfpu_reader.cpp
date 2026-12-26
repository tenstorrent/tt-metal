// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isin_common.hpp"

#include "api/dataflow/dataflow_api.h"
#include "api/scratchpad.h"

#include <algorithm>

namespace {

// 32-bit keys compared exactly; floats as torch: -0.0 folds onto +0.0, and NaN gets a key no test key has.
constexpr uint32_t ELEMENT_NAN_KEY = 0x7FC00001u;
constexpr uint32_t TEST_NAN_KEY = 0x7FC00000u;

template <DataFormat df, bool is_test, typename number_type>
FORCE_INLINE uint32_t to_key(number_type value) {
    uint32_t bits;
    if constexpr (df == DataFormat::Float16_b) {
        bits = static_cast<uint32_t>(value) << 16;
    } else if constexpr (df == DataFormat::Float32) {
        __builtin_memcpy(&bits, &value, sizeof(bits));
    } else {
        return static_cast<uint32_t>(value);
    }
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) {
        return is_test ? TEST_NAN_KEY : ELEMENT_NAN_KEY;
    }
    return magnitude == 0 ? 0 : bits;
}

// Reads `count` raw values at `offset` and writes their keys, zero-padded to `padded`, as one DFB page.
template <DataFormat df, bool is_test, typename number_type, typename addr_gen_type, typename scratch_type>
FORCE_INLINE void load_keys(
    const Noc& noc,
    const addr_gen_type& addr_gtor,
    scratch_type& raw_scratch,
    const tt_l1_ptr number_type* raw,
    DataflowBuffer& dfb,
    uint32_t offset,
    uint32_t count,
    uint32_t padded,
    uint32_t datum_size) {
    noc.async_read(
        addr_gtor, raw_scratch, count * datum_size, {.page_id = FIRST_STICK, .offset_bytes = offset * datum_size}, {});
    noc.async_read_barrier();
    dfb.reserve_back(1);
    asm volatile("" ::: "memory");
    tt_l1_ptr uint32_t* keys = reinterpret_cast<tt_l1_ptr uint32_t*>(dfb.get_write_ptr());
    for (uint32_t i = 0; i < count; ++i) {
        keys[i] = to_key<df, is_test>(raw[i]);
    }
    for (uint32_t i = count; i < padded; ++i) {
        keys[i] = 0;
    }
    dfb.push_back(1);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t elements_size = get_arg(args::elements_size);
    constexpr uint32_t test_elements_size = get_arg(args::test_elements_size);
    constexpr uint32_t tile_size = get_arg(args::single_fetch_subchunk_size);
    constexpr uint32_t test_piece_size = get_arg(args::test_piece_size);
    constexpr uint32_t datum_size = get_arg(args::elements_tensor_datum_size);
    constexpr DataFormat df = static_cast<DataFormat>(get_arg(args::input_data_format));
    using number_type = std_type_t<df>;
    constexpr uint32_t pieces = (test_elements_size + test_piece_size - 1) / test_piece_size;

    const uint32_t tiles = get_arg(args::subchunks_per_core);
    const uint32_t first_tile = get_arg(args::subchunks_offset);

    const auto elements_addr_gtor = TensorAccessor(tensor::elements);
    const auto test_elements_addr_gtor = TensorAccessor(tensor::test_elements);

    Noc noc;
    DataflowBuffer keys_dfb(dfb::keys);
    DataflowBuffer test_keys_dfb(dfb::test_keys);
    Scratchpad<number_type> raw_scratch(scratch::raw);
    const tt_l1_ptr number_type* raw = &raw_scratch[0];

    for (uint32_t tile = first_tile; tile < first_tile + tiles; ++tile) {
        const uint32_t offset = tile * tile_size;
        load_keys<df, false>(
            noc,
            elements_addr_gtor,
            raw_scratch,
            raw,
            keys_dfb,
            offset,
            std::min(elements_size - offset, tile_size),
            tile_size,
            datum_size);
        for (uint32_t piece = 0; piece < pieces; ++piece) {
            const uint32_t test_offset = piece * test_piece_size;
            const uint32_t count = std::min(test_elements_size - test_offset, test_piece_size);
            load_keys<df, true>(
                noc, test_elements_addr_gtor, raw_scratch, raw, test_keys_dfb, test_offset, count, count, datum_size);
        }
    }
}
