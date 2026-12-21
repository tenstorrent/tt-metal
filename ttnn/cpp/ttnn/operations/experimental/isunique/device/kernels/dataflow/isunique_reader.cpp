// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"

#include "isunique_common.hpp"

namespace {

using namespace isunique;

// Values are compared as raw bits. Float formats also need +0 == -0 and NaN != NaN.
template <typename Storage, bool IsFloat, Storage AbsMask = 0, Storage Inf = 0>
struct BitsOf {
    using type = Storage;
    static constexpr bool is_float = IsFloat;
    static constexpr type abs_mask = AbsMask;
    static constexpr type inf = Inf;
};
template <DataFormat df>
struct Bits;
template <>
struct Bits<DataFormat::Float16_b> : BitsOf<uint16_t, true, 0x7FFF, 0x7F80> {};
template <>
struct Bits<DataFormat::Float32> : BitsOf<uint32_t, true, 0x7FFFFFFF, 0x7F800000> {};
template <>
struct Bits<DataFormat::Int32> : BitsOf<uint32_t, false> {};
template <>
struct Bits<DataFormat::UInt32> : BitsOf<uint32_t, false> {};
template <>
struct Bits<DataFormat::UInt16> : BitsOf<uint16_t, false> {};
template <>
struct Bits<DataFormat::UInt8> : BitsOf<uint8_t, false> {};

using B = Bits<get_dataformat(cb_chunk_a)>;
using T = typename B::type;
using Ptr = volatile tt_l1_ptr T*;
constexpr uint32_t ELEM = sizeof(T);

FORCE_INLINE bool is_nan(T v) {
    if constexpr (B::is_float) {
        return static_cast<T>(v & B::abs_mask) > B::inf;
    } else {
        return false;
    }
}

// Folds -0 into +0 so equal floats have equal bits.
FORCE_INLINE T canonical(T v) {
    if constexpr (B::is_float) {
        return static_cast<T>(v & B::abs_mask) == 0 ? T{0} : v;
    } else {
        return v;
    }
}

bool has_dup_within(Ptr p, uint32_t stride, uint32_t n) {
    for (uint32_t i = 0; i + 1 < n; ++i) {
        const T v = p[i * stride];
        if (is_nan(v)) {
            continue;
        }
        for (uint32_t j = i + 1; j < n; ++j) {
            if (p[j * stride] == v) {
                return true;
            }
        }
    }
    return false;
}

bool has_dup_across(Ptr a, uint32_t na, Ptr b, uint32_t nb, uint32_t stride) {
    for (uint32_t i = 0; i < na; ++i) {
        const T v = a[i * stride];
        if (is_nan(v)) {
            continue;
        }
        for (uint32_t j = 0; j < nb; ++j) {
            if (b[j * stride] == v) {
                return true;
            }
        }
    }
    return false;
}

template <typename Accessor>
struct Reader {
    const Accessor& input;
    Noc noc;
    CircularBuffer chunk_a{cb_chunk_a};
    CircularBuffer chunk_b{cb_chunk_b};
    CircularBuffer staging{cb_staging};

    // Copies n values of input row `row`, starting at column `col`, into dst. Reads start on an aligned offset of
    // each page and land on an aligned staging address, then the wanted values are copied out.
    void load_span(Ptr dst, uint32_t row, uint32_t col, uint32_t n) {
        const uint32_t staging_base = align_power_of_2(staging.get_write_ptr(), align_bytes);
        while (n > 0) {
            const uint32_t page_in_row = col / in_page_w;
            const uint32_t page_col = col - page_in_row * in_page_w;
            const uint32_t take = in_page_w - page_col < n ? in_page_w - page_col : n;
            const uint32_t byte_offset = page_col * ELEM;
            const uint32_t aligned_offset = byte_offset & ~(align_bytes - 1);
            const uint32_t skew = byte_offset - aligned_offset;
            noc.async_read(
                input,
                staging,
                skew + take * ELEM,
                {.page_id = row * in_pages_per_row + page_in_row, .offset_bytes = aligned_offset},
                {.offset_bytes = staging_base - staging.get_write_ptr()});
            noc.async_read_barrier();
            Ptr src = reinterpret_cast<Ptr>(staging_base + skew);
            for (uint32_t i = 0; i < take; ++i) {
                dst[i] = canonical(src[i]);
            }
            dst += take;
            col += take;
            n -= take;
        }
    }

    // Copies values [g, g + n) of the flattened input into dst.
    void load_values(Ptr dst, uint32_t g, uint32_t n) {
        while (n > 0) {
            const uint32_t row = g / in_w;
            const uint32_t col = g - row * in_w;
            const uint32_t take = in_w - col < n ? in_w - col : n;
            load_span(dst, row, col, take);
            dst += take;
            g += take;
            n -= take;
        }
    }

    // Row mode: are the k values starting at flat index first all distinct?
    bool row_is_unique(uint32_t first) {
        Ptr a = reinterpret_cast<Ptr>(align_power_of_2(chunk_a.get_write_ptr(), align_bytes));
        Ptr b = reinterpret_cast<Ptr>(align_power_of_2(chunk_b.get_write_ptr(), align_bytes));
        for (uint32_t start_a = 0; start_a < k; start_a += chunk) {
            const uint32_t na = k - start_a < chunk ? k - start_a : chunk;
            load_values(a, first + start_a, na);
            if (has_dup_within(a, 1, na)) {
                return false;
            }
            for (uint32_t start_b = start_a + na; start_b < k; start_b += chunk) {
                const uint32_t nb = k - start_b < chunk ? k - start_b : chunk;
                load_values(b, first + start_b, nb);
                if (has_dup_across(a, na, b, nb, 1)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Column mode: reads columns [col, col + len) of the rows for k indices [k0, k0 + n) into slots of cb.
    void load_block(
        CircularBuffer& cb, uint32_t outer, uint32_t inner, uint32_t col, uint32_t len, uint32_t k0, uint32_t n) {
        const uint32_t base = align_power_of_2(cb.get_write_ptr(), align_bytes);
        for (uint32_t i = 0; i < n; ++i) {
            load_span(reinterpret_cast<Ptr>(base + i * block_stride), ((outer * k) + k0 + i) * m + inner, col, len);
        }
    }

    // Column mode: clears flags[c] for every column with a duplicate along k.
    void check_columns(volatile tt_l1_ptr uint32_t* flags, uint32_t out_row, uint32_t col, uint32_t len) {
        constexpr uint32_t stride = block_stride / ELEM;
        const uint32_t outer = out_row / m;
        const uint32_t inner = out_row - outer * m;
        Ptr a = reinterpret_cast<Ptr>(align_power_of_2(chunk_a.get_write_ptr(), align_bytes));
        Ptr b = reinterpret_cast<Ptr>(align_power_of_2(chunk_b.get_write_ptr(), align_bytes));
        uint32_t remaining = len;
        for (uint32_t start_a = 0; start_a < k && remaining > 0; start_a += chunk) {
            const uint32_t na = k - start_a < chunk ? k - start_a : chunk;
            load_block(chunk_a, outer, inner, col, len, start_a, na);
            for (uint32_t c = 0; c < len; ++c) {
                if (flags[c] != 0 && has_dup_within(a + c, stride, na)) {
                    flags[c] = 0;
                    --remaining;
                }
            }
            for (uint32_t start_b = start_a + na; start_b < k && remaining > 0; start_b += chunk) {
                const uint32_t nb = k - start_b < chunk ? k - start_b : chunk;
                load_block(chunk_b, outer, inner, col, len, start_b, nb);
                for (uint32_t c = 0; c < len; ++c) {
                    if (flags[c] != 0 && has_dup_across(a + c, na, b + c, nb, stride)) {
                        flags[c] = 0;
                        --remaining;
                    }
                }
            }
        }
    }
};

}  // namespace

void kernel_main() {
    const uint32_t input_address = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto input = TensorAccessor(input_args, input_address);
    Reader<decltype(input)> reader{input};
    CircularBuffer output_cb(cb_output);

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const Unit unit = unit_at(u);
        if (unit.len == 0) {
            continue;
        }
        output_cb.reserve_back(1);
        auto* flags =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(align_power_of_2(output_cb.get_write_ptr(), align_bytes));
        if constexpr (row_mode) {
            for (uint32_t c = 0; c < unit.len; ++c) {
                const uint32_t row = unit.row * out_w + unit.col + c;
                flags[c] = reader.row_is_unique(row * k) ? 0xFFFFFFFF : 0;
            }
        } else {
            for (uint32_t c = 0; c < unit.len; ++c) {
                flags[c] = 0xFFFFFFFF;
            }
            reader.check_columns(flags, unit.row, unit.col, unit.len);
        }
        output_cb.push_back(1);
    }
}
