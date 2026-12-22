// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isin_common.hpp"

#include "api/dataflow/dataflow_api.h"
#include "api/scratchpad.h"

#include <algorithm>

namespace {

// Key = bit pattern, but for floats -0.0 folds onto +0.0 and NaN has no key, so it never matches (as torch.isin).
template <DataFormat df, typename number_type>
FORCE_INLINE bool to_key(number_type value, uint32_t& key) {
    if constexpr (df == DataFormat::Float16_b) {
        const uint32_t magnitude = value & 0x7FFFu;
        if (magnitude > 0x7F80u) {
            return false;
        }
        key = magnitude == 0 ? 0 : value;
    } else if constexpr (df == DataFormat::Float32) {
        uint32_t bits;
        __builtin_memcpy(&bits, &value, sizeof(bits));
        const uint32_t magnitude = bits & 0x7FFFFFFFu;
        if (magnitude > 0x7F800000u) {
            return false;
        }
        key = magnitude == 0 ? 0 : bits;
    } else {
        key = static_cast<uint32_t>(value);
    }
    return true;
}

FORCE_INLINE void bitmap_insert(tt_l1_ptr uint32_t* bitmap, uint32_t key) { bitmap[key >> 5] |= 1u << (key & 31); }

FORCE_INLINE bool bitmap_contains(const tt_l1_ptr uint32_t* bitmap, uint32_t key) {
    return ((bitmap[key >> 5] >> (key & 31)) & 1u) != 0;
}

// Open addressing with linear probing, at most half full; 0 marks an empty slot, so key 0 has its own flag.
constexpr uint32_t HASH_MULTIPLIER = 0x9E3779B1u;

FORCE_INLINE void hash_insert(tt_l1_ptr uint32_t* table, uint32_t mask, uint32_t shift, uint32_t key, bool& has_zero) {
    if (key == 0) {
        has_zero = true;
        return;
    }
    uint32_t slot = (key * HASH_MULTIPLIER) >> shift;
    while (true) {
        const uint32_t stored = table[slot];
        if (stored == 0) {
            table[slot] = key;
            return;
        }
        if (stored == key) {
            return;
        }
        slot = (slot + 1) & mask;
    }
}

FORCE_INLINE bool hash_contains(
    const tt_l1_ptr uint32_t* table, uint32_t mask, uint32_t shift, uint32_t key, bool has_zero) {
    if (key == 0) {
        return has_zero;
    }
    uint32_t slot = (key * HASH_MULTIPLIER) >> shift;
    while (true) {
        const uint32_t stored = table[slot];
        if (stored == key) {
            return true;
        }
        if (stored == 0) {
            return false;
        }
        slot = (slot + 1) & mask;
    }
}

constexpr uint32_t log2_of(uint32_t power_of_two) {
    uint32_t bits = 0;
    while ((1u << bits) < power_of_two) {
        ++bits;
    }
    return bits;
}

}  // namespace

void kernel_main() {
    constexpr auto ctas = get_ctas();
    static_assert(ctas.output_tensor_datum_size == sizeof(uint32_t), "isin output mask must be uint32");
    constexpr uint32_t table_entries = get_arg(args::table_entries);
    constexpr uint32_t test_piece_size = get_arg(args::test_piece_size);
    constexpr uint32_t stream_size = ctas.test_elements_subchunk_size;

    constexpr DataFormat df = get_dataformat(dfb::elements);
    using number_type = std_type_t<df>;
    constexpr uint32_t datum_size = ctas.elements_tensor_datum_size;
    constexpr bool use_bitmap = datum_size < sizeof(uint32_t);
    constexpr uint32_t table_mask = table_entries - 1;
    constexpr uint32_t table_shift = 32 - log2_of(table_entries);
    constexpr uint32_t pieces =
        ctas.test_elements_size == 0 ? 0 : (ctas.test_elements_size + test_piece_size - 1) / test_piece_size;

    const uint32_t subchunks_per_core = get_arg(args::subchunks_per_core);
    const uint32_t subchunks_offset = get_arg(args::subchunks_offset);

    const auto elements_addr_gtor = TensorAccessor(tensor::elements);
    const auto test_elements_addr_gtor = TensorAccessor(tensor::test_elements);

    Noc noc;
    DataflowBuffer elements_dfb(dfb::elements);
    DataflowBuffer output_dfb(dfb::output);
    Scratchpad<uint32_t> table_scratch(scratch::table);
    Scratchpad<number_type> stream_scratch(scratch::test_stream);
    tt_l1_ptr uint32_t* table = &table_scratch[0];
    const tt_l1_ptr number_type* stream = &stream_scratch[0];

    bool has_zero = false;
    auto build = [&](uint32_t begin, uint32_t end) {
        noc.async_write_zeros(table_scratch, table_entries * sizeof(uint32_t));
        noc.write_zeros_l1_barrier();
        has_zero = false;
        for (uint32_t offset = begin; offset < end; offset += stream_size) {
            const uint32_t count = std::min(end - offset, stream_size);
            noc.async_read(
                test_elements_addr_gtor,
                stream_scratch,
                count * datum_size,
                {.page_id = FIRST_STICK, .offset_bytes = offset * datum_size},
                {});
            noc.async_read_barrier();
            asm volatile("" ::: "memory");
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t key;
                if (to_key<df>(stream[i], key)) {
                    if constexpr (use_bitmap) {
                        bitmap_insert(table, key);
                    } else {
                        hash_insert(table, table_mask, table_shift, key, has_zero);
                    }
                }
            }
        }
    };
    auto contains = [&](number_type value) {
        uint32_t key;
        if (!to_key<df>(value, key)) {
            return false;
        }
        if constexpr (use_bitmap) {
            return bitmap_contains(table, key);
        } else {
            return hash_contains(table, table_mask, table_shift, key, has_zero);
        }
    };

    // a table that holds all of test_elements is built once and serves every subchunk of this core
    build(0, pieces == 1 ? ctas.test_elements_size : 0);

    constexpr uint32_t yes = ctas.invert ? 0x00000000 : 0xFFFFFFFF;
    constexpr uint32_t no = ctas.invert ? 0xFFFFFFFF : 0x00000000;
    for (uint32_t elements_subchunk_id = subchunks_offset,
                  elements_offset = subchunks_offset * ctas.single_fetch_subchunk_size;
         elements_subchunk_id < subchunks_offset + subchunks_per_core;
         ++elements_subchunk_id, elements_offset += ctas.single_fetch_subchunk_size) {
        const uint32_t elements_subchunk_size =
            std::min(ctas.elements_size - elements_offset, ctas.single_fetch_subchunk_size);
        load_to_dfb(dfb::elements, elements_addr_gtor, elements_offset, elements_subchunk_size, datum_size);
        elements_dfb.wait_front(ONE_PAGE);
        output_dfb.reserve_back(ONE_PAGE);
        asm volatile("" ::: "memory");
        const tt_l1_ptr number_type* elements =
            reinterpret_cast<const tt_l1_ptr number_type*>(elements_dfb.get_read_ptr());
        tt_l1_ptr uint32_t* output = reinterpret_cast<tt_l1_ptr uint32_t*>(output_dfb.get_write_ptr());

        if constexpr (pieces <= 1) {
            for (uint32_t i = 0; i < elements_subchunk_size; ++i) {
                output[i] = contains(elements[i]) ? yes : no;
            }
        } else {
            for (uint32_t i = 0; i < elements_subchunk_size; ++i) {
                output[i] = 0;
            }
            for (uint32_t piece = 0; piece < pieces; ++piece) {
                const uint32_t begin = piece * test_piece_size;
                build(begin, std::min(ctas.test_elements_size, begin + test_piece_size));
                for (uint32_t i = 0; i < elements_subchunk_size; ++i) {
                    if (output[i] == 0 && contains(elements[i])) {
                        output[i] = 1;
                    }
                }
            }
            for (uint32_t i = 0; i < elements_subchunk_size; ++i) {
                output[i] = output[i] != 0 ? yes : no;
            }
        }

        output_dfb.push_back(ONE_PAGE);
        elements_dfb.pop_front(ONE_PAGE);
    }
}
