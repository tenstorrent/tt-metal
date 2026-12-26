// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hostdevcommon/dprint_common.h"

#if !defined(ENV_LLK_INFRA)
#include "llk_io.h"
#include "api/debug/ring_buffer.h"

// Printing tiles from CBs requires reading CB config from generated files
#if defined(DEBUG_PRINT_ENABLED)
#include "chlkc_descriptors.h"
#endif
#endif  // !defined(ENV_LLK_INFRA)

// Macros for printing circular buffer internals
#define CB_RD_PTR(id) (get_local_cb_interface(id).fifo_rd_ptr << cb_addr_shift)  // only valid in unpacker thread
#define CB_RD_SZ(id) (get_local_cb_interface(id).fifo_size << cb_addr_shift)

#define CB_WR_PTR(id) (get_local_cb_interface(id).fifo_wr_ptr << cb_addr_shift)  // only valid in packer thread
#define CB_PAGE_COUNT(id) (get_local_cb_interface(id).fifo_num_pages)
#define CB_PAGE_SIZE(id) (get_local_cb_interface(id).fifo_page_size << cb_addr_shift)

//
// Slices/samples elements of a tile 'itile' from cb using a given numpy style slice object SliceRange.
// Sampling happens relative to the current CB read or write pointer.
// This means that for printing a tile read from the front of the CB,
// the DPRINT("{}", TSLICE(...)); call has to occur after cb_wait_front and before cb_pop_front
// For the case of printing a tile from the back of the CB
// the DPRINT("{}", TSLICE(...)); call has to occur after cb_reserve_back and before cb_push_back.
//
// MAXCOUNT is the size of reserved space in the print buffer
// if the total element data_count produced by the slice spec exceeds MAXCOUNT, it will be truncated
//
using dprint_tslice_ptr_t = bool;
#define TSLICE_RD_PTR true
#define TSLICE_WR_PTR false
using dprint_tslice_cb_t = bool;
#define TSLICE_INPUT_CB true
#define TSLICE_OUTPUT_CB false

struct tile_info_t {
    uint32_t tile_dim_r;
    uint32_t tile_dim_c;
    uint32_t tile_size;
    uint32_t face_dim_r;
    uint32_t face_dim_c;
    uint32_t num_faces;
    uint32_t cb_ptr;
    uint8_t data_format;
};

#if defined(DEBUG_PRINT_ENABLED)
// Helper function to get a single datum, whose indexing depends on DataFormat
inline uint8_t get_datum(DataFormat data_format, volatile tt_l1_ptr uint8_t* data, uint32_t idx) {
    uint32_t adjusted_idx = 0;
    uint32_t bit_offset = 0;
    uint32_t mask = 0;
    switch (data_format) {
#ifndef ARCH_QUASAR
        case DataFormat::Bfp2:
        case DataFormat::Bfp2_b:
            adjusted_idx = idx / 4;
            bit_offset = (idx % 4) * 2;
            mask = 0x3;
            break;
        case DataFormat::Bfp4:
        case DataFormat::Bfp4_b:
            adjusted_idx = idx / 2;
            bit_offset = (idx % 2) * 4;
            mask = 0xF;
            break;
        case DataFormat::Bfp8:
        case DataFormat::Bfp8_b:
#endif
        default:
            adjusted_idx = idx / 1;
            bit_offset = (idx % 1) * 8;
            mask = 0xFF;
            break;
    }
    return (data[adjusted_idx] >> bit_offset) & mask;
}

// Size of datum in bytes, dprint-specific to support device-side and bfp* DataFormats
static constexpr uint32_t dprint_datum_size(const CommonDataFormat& format) {
    switch (format) {
        case CommonDataFormat::Float32:
#ifdef ARCH_QUASAR
        case CommonDataFormat::Tf32:
#else
        case CommonDataFormat::UInt32:
#endif
        case CommonDataFormat::Int32: return 4;

#ifndef ARCH_QUASAR
        case CommonDataFormat::UInt16:
#endif
        case CommonDataFormat::Float16:
        case CommonDataFormat::Float16_b: return 2;

#ifndef ARCH_QUASAR
        case CommonDataFormat::Bfp2:
        case CommonDataFormat::Bfp2_b:
        case CommonDataFormat::Bfp4:
        case CommonDataFormat::Bfp4_b:
        case CommonDataFormat::Bfp8:
        case CommonDataFormat::Bfp8_b:
#endif
        case CommonDataFormat::Int8:
#ifndef ARCH_QUASAR
        case CommonDataFormat::Lf8:
#endif
        case CommonDataFormat::UInt8: return 1;  // Round up to 1 byte
        case CommonDataFormat::Invalid:
        default: return 0;  // Invalid/Unknown
    }
}

static constexpr bool is_bfp(const CommonDataFormat& format) {
    switch (format) {
#ifndef ARCH_QUASAR
        case CommonDataFormat::Bfp2:
        case CommonDataFormat::Bfp2_b:
        case CommonDataFormat::Bfp4:
        case CommonDataFormat::Bfp4_b:
        case CommonDataFormat::Bfp8:
        case CommonDataFormat::Bfp8_b: return true;
#endif
        case CommonDataFormat::Float16:
        case CommonDataFormat::Float16_b:
        case CommonDataFormat::Float32:
        case CommonDataFormat::Int8:
#ifndef ARCH_QUASAR
        case CommonDataFormat::Lf8:
#endif
        case CommonDataFormat::UInt8:
#ifndef ARCH_QUASAR
        case CommonDataFormat::UInt16:
        case CommonDataFormat::UInt32:
#endif
        case CommonDataFormat::Int32:
        case CommonDataFormat::Invalid:
        default: return false;
    }
}

static constexpr bool is_supported_format(const CommonDataFormat& format) {
    switch (format) {
#ifndef ARCH_QUASAR
        case CommonDataFormat::Bfp4_b:
        case CommonDataFormat::Bfp8_b:
#endif
        case CommonDataFormat::Float16_b:
        case CommonDataFormat::Float32:
        case CommonDataFormat::Int8:
        case CommonDataFormat::UInt8:
#ifndef ARCH_QUASAR
        case CommonDataFormat::UInt16:
        case CommonDataFormat::UInt32:
#endif
        case CommonDataFormat::Int32: return true;
#ifndef ARCH_QUASAR
        case CommonDataFormat::Bfp2:
        case CommonDataFormat::Bfp2_b:
        case CommonDataFormat::Bfp4:
        case CommonDataFormat::Bfp8:
        case CommonDataFormat::Lf8:
#endif
        case CommonDataFormat::Float16:
        case CommonDataFormat::Invalid:
        default: return false;
    }
}

#if !defined(ENV_LLK_INFRA)
__attribute__((always_inline)) inline tile_info_t get_tile_info(
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    uint8_t cb, dprint_tslice_cb_t cb_type, dprint_tslice_ptr_t ptr_type
#else
    uint8_t cb
#endif
) {
    tile_info_t info = {0};
#if defined(UCK_CHLKC_PACK)
    info.cb_ptr = CB_WR_PTR(cb);  // PACK only has write pointer
    info.data_format = pack_dst_format[cb];
    info.tile_dim_r = pack_tile_r_dim[cb];
    info.tile_dim_c = pack_tile_c_dim[cb];
    info.tile_size = pack_tile_size[cb];
    info.face_dim_r = pack_tile_face_r_dim[cb];
    info.num_faces = pack_tile_num_faces[cb];
#elif defined(UCK_CHLKC_UNPACK)
    info.cb_ptr = CB_RD_PTR(cb);  // UNPACK only has read pointer
    info.data_format = unpack_src_format[cb];
    info.tile_dim_r = unpack_tile_r_dim[cb];
    info.tile_dim_c = unpack_tile_c_dim[cb];
    info.tile_size = unpack_tile_size[cb];
    info.face_dim_r = unpack_tile_face_r_dim[cb];
    info.num_faces = unpack_tile_num_faces[cb];
#elif defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    // For BRISC/NCRISC, user chooses which pointer, and specifies whether the CB is input/output
    info.cb_ptr = (ptr_type == TSLICE_WR_PTR) ? CB_WR_PTR(cb) : CB_RD_PTR(cb);
    info.data_format = (cb_type == TSLICE_INPUT_CB) ? unpack_src_format[cb] : pack_dst_format[cb];
    info.tile_dim_r = (cb_type == TSLICE_INPUT_CB) ? unpack_tile_r_dim[cb] : pack_tile_r_dim[cb];
    info.tile_dim_c = (cb_type == TSLICE_INPUT_CB) ? unpack_tile_c_dim[cb] : pack_tile_c_dim[cb];
    info.tile_size = (cb_type == TSLICE_INPUT_CB) ? unpack_tile_size[cb] : pack_tile_size[cb];
    info.face_dim_r = (cb_type == TSLICE_INPUT_CB) ? unpack_tile_face_r_dim[cb] : pack_tile_face_r_dim[cb];
    info.num_faces = (cb_type == TSLICE_INPUT_CB) ? unpack_tile_num_faces[cb] : pack_tile_num_faces[cb];
#else
    info.cb_ptr = 0;
    info.data_format = static_cast<uint8_t>(DataFormat::Invalid);
    return info;
#endif
    info.face_dim_c = info.tile_dim_r * info.tile_dim_c / info.num_faces / info.face_dim_r;
    return info;
}
#endif  // !defined(ENV_LLK_INFRA)
#endif  // defined(DEBUG_PRINT_ENABLED)

#if defined(DEBUG_PRINT_ENABLED) && !defined(ENV_LLK_INFRA)
// One copy of each sampler per kernel: not copied into the prints, nor cloned per constant argument (clang doesn't
// know noclone).
#if defined(__clang__)
#define DPRINT_TILE_SAMPLER static __attribute__((noinline))
#else
#define DPRINT_TILE_SAMPLER static __attribute__((noinline, noclone))
#endif
struct dprint_tile_slice_words_t {};
template <int MAX_BYTES>
struct TileSlice;
template <int MAX_BYTES>
static void dprint_tile_slice_sample_words(
    TileSliceHostDev<MAX_BYTES>* ts,
    uint32_t cb,
    uint32_t tile_offset,
    const SliceRange& slice_range,
    uint32_t flags,
    uint32_t format_and_dims,
    uint32_t num_faces);

// The sampler's flags word and descriptors word (with num_faces, the descriptors in two words, which are constants for
// a CB known at compile time).
__attribute__((always_inline)) inline uint32_t dprint_tile_slice_flags(
    bool endl_rows, bool print_untilized, bool ptr_type) {
    return static_cast<uint32_t>(endl_rows) | static_cast<uint32_t>(print_untilized) << 1 |
           static_cast<uint32_t>(ptr_type) << 2;
}
__attribute__((always_inline)) inline uint32_t dprint_tile_slice_descriptors(const tile_info_t& info) {
    return info.data_format | info.tile_dim_r << 8 | info.tile_dim_c << 16 | info.face_dim_r << 24;
}

// Samples a tile into a TileSlice (see TileSlice's constructor), from the tile descriptors of its CB.
template <int MAX_BYTES>
__attribute__((always_inline)) inline void dprint_tile_slice_sample(
    TileSliceHostDev<MAX_BYTES>* ts,
    uint8_t cb,
    const tile_info_t& info,
    int tile_idx,
    const SliceRange& slice_range,
    bool endl_rows,
    bool print_untilized,
    bool ptr_type = false) {
    dprint_tile_slice_sample_words<MAX_BYTES>(
        ts,
        cb,
        tile_idx * info.tile_size,
        slice_range,
        dprint_tile_slice_flags(endl_rows, print_untilized, ptr_type),
        dprint_tile_slice_descriptors(info),
        info.num_faces);
}

// The same for a CB known only at run time: the descriptors' lookup is out of line too.
template <int MAX_BYTES>
DPRINT_TILE_SAMPLER void dprint_tile_slice_sample_cb(
    TileSliceHostDev<MAX_BYTES>* ts,
    uint8_t cb,
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    dprint_tslice_cb_t cb_type,
    dprint_tslice_ptr_t ptr_type,
#endif
    int tile_idx,
    const SliceRange& slice_range,
    bool endl_rows,
    bool print_untilized) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    const tile_info_t info = get_tile_info(cb, cb_type, ptr_type);
#else
    const tile_info_t info = get_tile_info(cb);
#endif
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    dprint_tile_slice_sample<MAX_BYTES>(ts, cb, info, tile_idx, slice_range, endl_rows, print_untilized, ptr_type);
#else
    dprint_tile_slice_sample<MAX_BYTES>(ts, cb, info, tile_idx, slice_range, endl_rows, print_untilized);
#endif
}
#endif

// Specialization of TileSliceHostDev, with device-side implementation
template <int MAX_BYTES = 32 * 2>
struct TileSlice : TileSliceHostDev<MAX_BYTES> {
    static inline uint32_t get_data_index(tile_info_t& tile_info, uint32_t h, uint32_t w, bool untilize) {
        if (untilize) {
            uint32_t row_in_face = h % tile_info.face_dim_r;
            uint32_t col_in_face = w % tile_info.face_dim_c;
            uint32_t face_idx_r = h / tile_info.face_dim_r;
            uint32_t face_idx_c = w / tile_info.face_dim_c;
            uint32_t num_faces_c = tile_info.tile_dim_c / tile_info.face_dim_c;
            uint32_t face_idx = face_idx_r * num_faces_c + face_idx_c;
            return face_idx * tile_info.face_dim_r * tile_info.face_dim_c + row_in_face * tile_info.face_dim_c +
                   col_in_face;
        } else {
            return w + h * tile_info.tile_dim_r;
        }
    }
    static inline uint32_t get_exponent_index(tile_info_t& tile_info, uint32_t h, uint32_t w, bool untilize) {
        if (untilize) {
            // For tilized data, exponents are grouped by face
            uint32_t row_in_face = h % tile_info.face_dim_r;
            uint32_t face_idx_r = h / tile_info.face_dim_r;
            uint32_t face_idx_c = w / tile_info.face_dim_c;
            uint32_t num_faces_c = tile_info.tile_dim_c / tile_info.face_dim_c;
            uint32_t face_idx = face_idx_r * num_faces_c + face_idx_c;
            return face_idx * tile_info.face_dim_r + row_in_face;
        } else {
            // For already untilized data, exponents are in order of row appearance
            return (w + h * tile_info.tile_dim_r) / tile_info.face_dim_c;
        }
    }

#if !defined(ENV_LLK_INFRA)
    __attribute__((always_inline)) TileSlice(
        uint8_t cb,
        int tile_idx,
        const SliceRange& slice_range,
    // For NCRISC and BRISC, CBs could be inputs or outputs, need user to specify so that we know what the DataFormat
    // is. This isn't a problem for PACK/UNPACK because they always treat CBs as input/output. Additionally, NCRISC and
    // BRISC have access to both rd and wr ptr, let user choose w/ arg.
#if defined(COMPILE_FOR_NCRISC)
        dprint_tslice_cb_t cb_type,
        dprint_tslice_ptr_t ptr_type = TSLICE_WR_PTR,
#elif defined(COMPILE_FOR_BRISC)
        dprint_tslice_cb_t cb_type,
        dprint_tslice_ptr_t ptr_type = TSLICE_RD_PTR,
#endif
        bool endl_rows = true,
        bool print_untilized = true) {
#if defined(DEBUG_PRINT_ENABLED)

        // ERISC, IERISC, MATH all don't have access to CBs, don't need fill out any data for those cases. Host will
        // pick up the return code and show the user a warning accordingly.
#if defined(UCK_CHLKC_MATH)
        this->return_code = DPrintErrorMath;
        return;
#endif
#if defined(COMPILE_FOR_ERISC) || defined(COMPILE_FOR_IDLE_ERISC)
        this->return_code = DPrintErrorEthernet;
        return;
#endif
        // A CB known at compile time has its descriptors looked up here, where they fold into constants (no tables);
        // one out-of-line sampler serves every CB. Any other CB is looked up out of line.
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        if (__builtin_constant_p(cb) && __builtin_constant_p(cb_type)) {
            dprint_tile_slice_sample<MAX_BYTES>(
                this,
                cb,
                get_tile_info(cb, cb_type, ptr_type),
                tile_idx,
                slice_range,
                endl_rows,
                print_untilized,
                ptr_type);
        } else {
            dprint_tile_slice_sample_cb<MAX_BYTES>(
                this, cb, cb_type, ptr_type, tile_idx, slice_range, endl_rows, print_untilized);
        }
#else
        if (__builtin_constant_p(cb)) {
            dprint_tile_slice_sample<MAX_BYTES>(
                this, cb, get_tile_info(cb), tile_idx, slice_range, endl_rows, print_untilized);
        } else {
            dprint_tile_slice_sample_cb<MAX_BYTES>(this, cb, tile_idx, slice_range, endl_rows, print_untilized);
        }
#endif
#endif  // DEBUG_PRINT_ENABLED
    }
#endif  // !defined(ENV_LLK_INFRA)
#if defined(DEBUG_PRINT_ENABLED) && !defined(ENV_LLK_INFRA)
    // A TileSlice from descriptors its caller looked up (the sampler's arguments, see dprint_tile_slice_sample()), for
    // DPRINT's helpers that sample one CB many times (api/debug/dump.h).
    __attribute__((always_inline)) TileSlice(
        dprint_tile_slice_words_t,
        uint8_t cb,
        uint32_t tile_offset,
        const SliceRange& slice_range,
        uint32_t flags,
        uint32_t descriptors,
        uint32_t num_faces) {
        dprint_tile_slice_sample_words<MAX_BYTES>(this, cb, tile_offset, slice_range, flags, descriptors, num_faces);
    }
#endif
} ATTR_PACK;

#if defined(DEBUG_PRINT_ENABLED) && !defined(ENV_LLK_INFRA)
template <int MAX_BYTES>
DPRINT_TILE_SAMPLER void dprint_tile_slice_sample_words(
    TileSliceHostDev<MAX_BYTES>* ts,
    uint32_t cb,
    uint32_t tile_offset,
    const SliceRange& slice_range,
    uint32_t flags,
    uint32_t format_and_dims,
    uint32_t num_faces) {
    tile_info_t tile_info;
    tile_info.data_format = format_and_dims & 0xff;
    tile_info.tile_dim_r = (format_and_dims >> 8) & 0xff;
    tile_info.tile_dim_c = (format_and_dims >> 16) & 0xff;
    tile_info.face_dim_r = format_and_dims >> 24;
    tile_info.num_faces = num_faces;
    const bool print_untilized = (flags & 2) != 0;

    // Fill out slice info
    ts->slice_range = slice_range;
    ts->cb_id = cb;
    ts->endl_rows = flags & 1;
    ts->data_count = 0;  // Computed as we parse the data
    ts->return_code = DPrintOK;
#if defined(UCK_CHLKC_PACK)
    ts->cb_ptr = CB_WR_PTR(cb);  // PACK only has write pointer
#elif defined(UCK_CHLKC_UNPACK)
    ts->cb_ptr = CB_RD_PTR(cb);  // UNPACK only has read pointer
#elif defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    ts->cb_ptr = (flags & 4) == (TSLICE_WR_PTR << 2) ? CB_WR_PTR(cb) : CB_RD_PTR(cb);
#else
    ts->cb_ptr = 0;
#endif
    ts->data_format = tile_info.data_format;

    // If the data format is unsupported or corrupted, don't continue
    if (!is_supported_format(static_cast<DataFormat>(ts->data_format))) {
        ts->return_code = DPrintErrorUnsupportedFormat;
        return;  // Unsupported type, return
    }

    tile_info.face_dim_c = tile_info.tile_dim_r * tile_info.tile_dim_c / tile_info.num_faces / tile_info.face_dim_r;

    // Move the pointer to the tile at index requested by user
    uint32_t bytes_per_datum = dprint_datum_size(static_cast<DataFormat>(ts->data_format));
    bool is_bfp_format = is_bfp(static_cast<DataFormat>(ts->data_format));
    // The CB is a ring, so a later tile can be back at its start. A kernel can also move the pointer outside the ring,
    // and then it is not wrapped.
    const uint32_t cb_size = CB_RD_SZ(cb);
    const uint32_t cb_end = get_local_cb_interface(cb).fifo_limit << cb_addr_shift;
    const bool in_ring = ts->cb_ptr - (cb_end - cb_size) < cb_size;
    ts->cb_ptr += tile_offset;  // tile_idx * tile_size
    if (in_ring && ts->cb_ptr >= cb_end) {
        ts->cb_ptr -= cb_size;
    }

    // Check for unprintable data, and return error as necessary
    if (ts->cb_ptr < *GET_MAILBOX_ADDRESS_DEV(core_info.l1_unreserved_start) || ts->cb_ptr >= MEM_L1_SIZE) {
        ts->return_code = DPrintErrorBadPointer;
        return;  // bad tile pointer, return
    }

    // Stride through the data in the CB and place in print data buffer
    volatile tt_l1_ptr uint8_t* cb_data = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(ts->cb_ptr);
    bool max_count_exceeded = false;
    uint32_t byte_idx = 0;
    for (uint32_t h = slice_range.h0; h < slice_range.h1; h += slice_range.hs) {
        for (uint32_t w = slice_range.w0; w < slice_range.w1; w += slice_range.ws) {
            // Convert w_idx, h_idx to 1D index using num_rows
            if (is_bfp_format) {
                // For Bfp formats, mantissa data follows after exponents (one exponent per row per tile)
                uint32_t mantissa_offset = tile_info.face_dim_r * tile_info.num_faces;
                // Write 1 byte exponent before each datum. Need to do this since requested stride could put us on
                // any of the faces.
                ts->data[byte_idx++] =
                    cb_data[TileSlice<MAX_BYTES>::get_exponent_index(tile_info, h, w, print_untilized)];
                ts->data[byte_idx++] = get_datum(
                    static_cast<DataFormat>(ts->data_format),
                    cb_data + mantissa_offset,
                    TileSlice<MAX_BYTES>::get_data_index(tile_info, h, w, print_untilized));
                if (byte_idx - 2 >= MAX_BYTES) {
                    max_count_exceeded = true;
                    break;
                }
            } else {
                uint32_t i = TileSlice<MAX_BYTES>::get_data_index(tile_info, h, w, print_untilized);
                for (uint32_t offset = 0; offset < bytes_per_datum; offset++) {
                    ts->data[byte_idx++] = cb_data[i * bytes_per_datum + offset];
                    // If we've gone over the maximum data points to print, break
                    if (byte_idx - 1 >= MAX_BYTES) {
                        max_count_exceeded = true;
                        break;
                    }
                }
            }
            if (max_count_exceeded) {
                break;
            }
            ts->data_count++;
        }
        if (max_count_exceeded) {
            break;
        }
    }
}
#undef DPRINT_TILE_SAMPLER
#endif

using TSLICE = TileSlice<64>;

#if defined(DEBUG_PRINT_ENABLED)
// Build a TileSlice by reading tile data directly from an L1 address.
// Tile geometry is passed explicitly (defaults to the standard 32x32 tile).
template <int MAX_BYTES = 64>
inline TileSlice<MAX_BYTES> tile_slice_from_l1(
    uint32_t l1_addr,
    DataFormat fmt,
    const SliceRange& sr,
    uint32_t tile_dim_r = 32,
    uint32_t tile_dim_c = 32,
    uint32_t face_dim_r = 16,
    uint32_t face_dim_c = 16,
    uint32_t num_faces = 4,
    bool endl_rows = true) {
    TileSlice<MAX_BYTES> ts{};
    ts.slice_range = sr;
    ts.cb_ptr = l1_addr;
    ts.data_format = static_cast<uint8_t>(fmt);
    ts.endl_rows = endl_rows;
    ts.return_code = DPrintOK;

    if (!is_supported_format(static_cast<CommonDataFormat>(fmt))) {
        ts.return_code = DPrintErrorUnsupportedFormat;
        return ts;
    }

    tile_info_t info{};
    info.tile_dim_r = tile_dim_r;
    info.tile_dim_c = tile_dim_c;
    info.face_dim_r = face_dim_r;
    info.face_dim_c = face_dim_c;
    info.num_faces = num_faces;

    volatile tt_l1_ptr uint8_t* base = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(l1_addr);
    const bool bfp = is_bfp(static_cast<CommonDataFormat>(fmt));
    // Bfp L1 layout: face_dim_r * num_faces shared-exponent bytes at offset 0
    // (one per (face, row-within-face)), then mantissa bytes packed per
    // dprint_datum_size(fmt) (Bfp8: 1 elt per byte, Bfp4: 2 elts/byte). We
    // emit one (exp, mantissa) byte pair per element. Other formats walk
    // dprint_datum_size(fmt) raw bytes per element.
    const uint32_t bytes_per_datum = bfp ? 2 : dprint_datum_size(static_cast<CommonDataFormat>(fmt));
    const uint32_t mantissa_offset = info.face_dim_r * info.num_faces;

    uint32_t byte_idx = 0;
    for (uint32_t h = sr.h0; h < sr.h1; h += sr.hs) {
        for (uint32_t w = sr.w0; w < sr.w1; w += sr.ws) {
            if (byte_idx + bytes_per_datum > MAX_BYTES) {
                return ts;
            }
            if (bfp) {
                ts.data[byte_idx++] = base[TileSlice<MAX_BYTES>::get_exponent_index(info, h, w, /*untilize=*/true)];
                ts.data[byte_idx++] = get_datum(
                    fmt, base + mantissa_offset, TileSlice<MAX_BYTES>::get_data_index(info, h, w, /*untilize=*/true));
            } else {
                const uint32_t i = TileSlice<MAX_BYTES>::get_data_index(info, h, w, /*untilize=*/true);
                for (uint32_t b = 0; b < bytes_per_datum; ++b) {
                    ts.data[byte_idx++] = base[i * bytes_per_datum + b];
                }
            }
            ++ts.data_count;
        }
    }
    return ts;
}
#endif  // defined(DEBUG_PRINT_ENABLED)
