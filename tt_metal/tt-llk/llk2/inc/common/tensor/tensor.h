// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The operand type of every LLK 2.0 layer.
//
// TensorShape: six dims (tile y/x, face y/x, datum y/x), sizes and strides in datums, an offset, and which tile-grid
// size (if any) is a run-time count. TensorSpec adds the datum format, the storage (L1 or Dest), the owner (the
// thread and unit that last wrote it) and the layout. Tensor<S, R> is what a kernel holds: the spec is a template
// argument, the address (and a count, for a run-time size) is the object, and R is the release action.
//
// Two extensions beyond the spec's tensor page (both proposed in the run's spec-feedback):
// - Row-major L1 specs (l1_rows_spec): Layout::RowMajor, for tilize input and untilize output. Datums are rows of
//   Width; a "tile" is a 32 x 32 window of those rows. Views by tile row and tile column.
// - Dest views: tile(d, i), rows / cols / narrow / select of a Dest tensor, at row address + start * the dim's
//   stride / 16. A Dest view releases nothing; the tensor it was taken from keeps the ring section.

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(LLK_ASSERT)
#define LLK2_ASSERT(cond, msg) LLK_ASSERT(cond, msg)
#else
#define LLK2_ASSERT(cond, msg) ((void)0)
#endif

namespace llk
{

// The datum formats, with tt-metal's (and the hardware's) encodings, so a buffer's format arrives as a number.
enum class DataFormat : std::uint8_t
{
    Float32   = 0,
    Float16   = 1,
    Bfp8      = 2,
    Bfp4      = 3,
    Tf32      = 4,
    Float16_b = 5,
    Bfp8_b    = 6,
    Bfp4_b    = 7,
    Int32     = 8,
    UInt16    = 9,
    Lf8       = 10,
    Bfp2      = 11,
    Int8      = 14,
    Bfp2_b    = 15,
    UInt32    = 24,
    Fp8_e4m3  = 26,
    UInt8     = 30,
    Invalid   = 0xff,
};

enum class Storage : std::uint8_t
{
    L1,
    Dest
};

// The owner vocabulary: the thread and the execution unit that last wrote a tensor.
enum class Thread : std::uint8_t
{
    None,
    Unpack,
    Math,
    Pack
};

enum class Exu : std::uint8_t
{
    None,
    Unpacker,
    Fpu,
    Sfpu,
    Packer
};

// Tiled: the tile grid, faces and datums as the hardware stores tiles. RowMajor: rows of datums (extension).
// Two Dest-only layouts (extension, tilize's result): on Blackhole neither tilize plan leaves its tiles in Dest in
// tile order, so the result names how its rows lie and only a pack that reads that layout takes it.
//   DestRowPairs  each tile's 64 rows hold its 32 rows as (left half, right half) pairs: the whole-tile tileize
//                 unpack (1.0's tilize_block); pack reads it with the tilize MOP (two interfaces per row pair).
//   DestStrided   a fast-tilize chunk (2..4 tiles) spread over a whole Dest section in 8-row groups 16 rows
//                 apart, with the Dest address remap on (1.0's fast_tilize_block); pack reads it strided.
enum class Layout : std::uint8_t
{
    Tiled,
    RowMajor,
    DestRowPairs,
    DestStrided
};

inline constexpr std::size_t tensor_rank = 6;

enum Dim : std::uint32_t
{
    TileY  = 0,
    TileX  = 1,
    FaceY  = 2,
    FaceX  = 3,
    DatumY = 4,
    DatumX = 5,
};

inline constexpr Dim Rows = TileY; // tile rows
inline constexpr Dim Cols = TileX; // tile columns

inline constexpr std::uint32_t dest_row_datums    = 16; // one 16-datum face row is one Dest row
inline constexpr std::uint32_t face_datums        = 16; // face width
inline constexpr std::uint32_t min_dest_face_rows = 8;  // a face takes at least 8 Dest rows
inline constexpr std::uint32_t l1_word_bytes      = 16; // buffer pointers count 16-byte words
inline constexpr std::uint32_t no_runtime_size    = 0;  // TensorShape::runtime: 0, or the marked dim + 1

template <std::size_t Rank>
struct TensorShape
{
    std::array<std::uint32_t, Rank> sizes;
    std::array<std::uint32_t, Rank> strides;
    std::uint32_t offset  = 0;
    std::uint32_t runtime = no_runtime_size;
};

template <std::size_t Rank>
struct TensorSpec
{
    TensorShape<Rank> shape;
    DataFormat format;
    Storage storage;
    Thread thread = Thread::None;
    Exu exu       = Exu::None;
    Layout layout = Layout::Tiled;
};

using Shape   = TensorShape<tensor_rank>;
using Spec    = TensorSpec<tensor_rank>;
using Extents = std::array<std::uint32_t, tensor_rank>;

// ---------------------------------------------------------------------------------------------------------------
// Format helpers
// ---------------------------------------------------------------------------------------------------------------

// Bits per datum; 0 for formats no Tensor can be made in yet.
constexpr std::uint32_t datum_bits(const DataFormat f)
{
    switch (f)
    {
        case DataFormat::Float32:
        case DataFormat::Tf32:
        case DataFormat::Int32:
        case DataFormat::UInt32:
            return 32;
        case DataFormat::Float16:
        case DataFormat::Float16_b:
        case DataFormat::UInt16:
            return 16;
        case DataFormat::Bfp8:
        case DataFormat::Bfp8_b:
        case DataFormat::Lf8:
        case DataFormat::Fp8_e4m3:
        case DataFormat::Int8:
        case DataFormat::UInt8:
            return 8;
        case DataFormat::Bfp4:
        case DataFormat::Bfp4_b:
            return 4;
        case DataFormat::Bfp2:
        case DataFormat::Bfp2_b:
            return 2;
        default:
            return 0;
    }
}

constexpr bool is_bfp(const DataFormat f)
{
    return f == DataFormat::Bfp8 || f == DataFormat::Bfp4 || f == DataFormat::Bfp2 || f == DataFormat::Bfp8_b || f == DataFormat::Bfp4_b ||
           f == DataFormat::Bfp2_b;
}

constexpr bool is_32bit_format(const DataFormat f)
{
    return datum_bits(f) == 32;
}

constexpr bool is_integer_format(const DataFormat f)
{
    return f == DataFormat::Int32 || f == DataFormat::UInt32 || f == DataFormat::UInt16 || f == DataFormat::Int8 || f == DataFormat::UInt8;
}

// 8-bit exponent ("b") floats; the rest of the floats have a 5-bit exponent.
constexpr bool has_8bit_exponent(const DataFormat f)
{
    return f == DataFormat::Float32 || f == DataFormat::Tf32 || f == DataFormat::Float16_b || f == DataFormat::Bfp8_b || f == DataFormat::Bfp4_b ||
           f == DataFormat::Bfp2_b;
}

constexpr std::uint32_t round_up_to_words(const std::uint32_t bytes)
{
    return (bytes + l1_word_bytes - 1) / l1_word_bytes * l1_word_bytes;
}

// Bytes of `datums` datums in L1: mantissas, plus one exponent byte per 16 datums for BFP, each part in whole words.
constexpr std::uint32_t tile_bytes(const DataFormat f, const std::uint32_t datums)
{
    const std::uint32_t mantissas = round_up_to_words(datums * datum_bits(f) / 8);
    return is_bfp(f) ? mantissas + round_up_to_words(datums / 16) : mantissas;
}

// ---------------------------------------------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------------------------------------------

constexpr std::uint32_t tile_height(const Shape& s)
{
    return s.sizes[FaceY] * s.sizes[DatumY];
}

constexpr std::uint32_t tile_width(const Shape& s)
{
    return s.sizes[FaceX] * s.sizes[DatumX];
}

constexpr std::uint32_t tile_datums(const Shape& s)
{
    return tile_height(s) * tile_width(s);
}

constexpr std::uint32_t tile_count(const Shape& s)
{
    return s.sizes[TileY] * s.sizes[TileX];
}

constexpr std::uint32_t faces_per_tile(const Shape& s)
{
    return s.sizes[FaceY] * s.sizes[FaceX];
}

constexpr bool has_default_tiles(const Shape& s)
{
    return tile_height(s) == 32 && tile_width(s) == 32 && s.sizes[DatumY] == 16 && s.sizes[DatumX] == 16;
}

constexpr std::uint32_t tile_bytes(const Spec& s)
{
    return tile_bytes(s.format, tile_datums(s.shape));
}

// Width a multiple of 16; height 1, 2, 4, 8 or a multiple of 16.
constexpr bool is_valid_tile(const std::uint32_t h, const std::uint32_t w)
{
    return w > 0 && w % 16 == 0 && (h == 1 || h == 2 || h == 4 || h == 8 || (h > 0 && h % 16 == 0));
}

// {tiles_y, tiles_x, faces_y, faces_x, face_rows, 16}
constexpr Extents tiled(const std::uint32_t tiles_y, const std::uint32_t tiles_x, const std::uint32_t tile_h, const std::uint32_t tile_w)
{
    const std::uint32_t face_rows = tile_h < 16 ? tile_h : 16;
    return Extents {tiles_y, tiles_x, tile_h / face_rows, tile_w / face_datums, face_rows, face_datums};
}

// Row-major in dim order: the L1 layout of a tile grid.
constexpr Extents dense_strides(const Extents& sizes)
{
    Extents strides {};
    std::uint32_t step = 1;
    for (std::size_t i = tensor_rank; i-- > 0;)
    {
        strides[i] = step;
        step *= sizes[i];
    }
    return strides;
}

// Rows of 16 datums; each face takes a slot of at least min_dest_face_rows rows.
constexpr Extents dest_strides(const Extents& sizes)
{
    const std::uint32_t face_rows = sizes[DatumY] < min_dest_face_rows ? min_dest_face_rows : sizes[DatumY];
    Extents strides {};
    strides[DatumX] = 1;
    strides[DatumY] = dest_row_datums;
    strides[FaceX]  = face_rows * dest_row_datums;
    strides[FaceY]  = strides[FaceX] * sizes[FaceX];
    strides[TileX]  = strides[FaceY] * sizes[FaceY];
    strides[TileY]  = strides[TileX] * sizes[TileX];
    return strides;
}

// Row-major datums (extension): rows of `width` datums; the tile grid and the faces are windows of the rows.
constexpr Extents row_major_strides(const Extents& sizes)
{
    const std::uint32_t width = sizes[TileX] * sizes[FaceX] * sizes[DatumX];
    Extents strides {};
    strides[DatumX] = 1;
    strides[DatumY] = width;
    strides[FaceX]  = sizes[DatumX];
    strides[FaceY]  = sizes[DatumY] * width;
    strides[TileX]  = sizes[FaceX] * sizes[DatumX];
    strides[TileY]  = sizes[FaceY] * sizes[DatumY] * width;
    return strides;
}

// The strides a tensor of these sizes has when it is not a window of a wider one.
constexpr Extents natural_strides(const Extents& sizes, const Storage storage, const Layout layout)
{
    if (layout == Layout::RowMajor)
    {
        return row_major_strides(sizes);
    }
    return storage == Storage::Dest ? dest_strides(sizes) : dense_strides(sizes);
}

constexpr bool equal(const Extents& a, const Extents& b)
{
    for (std::size_t i = 0; i < tensor_rank; i++)
    {
        if (a[i] != b[i])
        {
            return false;
        }
    }
    return true;
}

// Natural strides on every dim longer than 1 (a dim of size 1 never steps, so its stride does not matter).
constexpr bool is_contiguous(const Spec& s)
{
    const Extents natural = natural_strides(s.shape.sizes, s.storage, s.layout);
    for (std::size_t d = 0; d < tensor_rank; d++)
    {
        if (s.shape.sizes[d] > 1 && s.shape.strides[d] != natural[d])
        {
            return false;
        }
    }
    return true;
}

// Contiguous, or a window: natural inside each tile row, tile rows a whole number of tile-row strides apart.
constexpr bool has_dense_tile_rows(const Spec& s)
{
    if (is_contiguous(s))
    {
        return true;
    }
    const Extents natural = natural_strides(s.shape.sizes, s.storage, s.layout);
    for (std::size_t d = TileX; d < tensor_rank; d++)
    {
        if (s.shape.strides[d] != natural[d])
        {
            return false;
        }
    }
    const std::uint32_t row = s.shape.strides[TileX];
    return s.shape.strides[TileY] % row == 0 && s.shape.strides[TileY] >= natural[TileY];
}

// Tiles from one tile row to the next: the width when contiguous, the parent's width for a window.
constexpr std::uint32_t tile_row_step(const Spec& s)
{
    return s.shape.strides[TileY] / s.shape.strides[TileX];
}

// The Dest rows a Dest tensor spans (dest.h sizes the ring with it).
constexpr std::uint32_t dest_rows(const Spec& s)
{
    return (s.shape.offset + s.shape.sizes[TileY] * s.shape.strides[TileY]) / dest_row_datums;
}

// ---------------------------------------------------------------------------------------------------------------
// Run-time sizes: a mark and a bound in the spec, the count in the Tensor
// ---------------------------------------------------------------------------------------------------------------

constexpr bool has_runtime_size(const Spec& s)
{
    return s.shape.runtime != no_runtime_size;
}

constexpr bool is_runtime_size(const Spec& s, const Dim d)
{
    return s.shape.runtime == static_cast<std::uint32_t>(d) + 1;
}

constexpr bool same_runtime_size(const Spec& a, const Spec& b)
{
    return a.shape.runtime == b.shape.runtime;
}

constexpr Spec with_runtime(Spec s, const Dim d)
{
    s.shape.runtime = static_cast<std::uint32_t>(d) + 1;
    return s;
}

constexpr Spec without_runtime(Spec s)
{
    s.shape.runtime = no_runtime_size;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// Spec equality, owners and the one object per spec value
// ---------------------------------------------------------------------------------------------------------------

constexpr bool same_except_owner(const Spec& a, const Spec& b)
{
    return equal(a.shape.sizes, b.shape.sizes) && equal(a.shape.strides, b.shape.strides) && a.shape.offset == b.shape.offset &&
           a.shape.runtime == b.shape.runtime && a.format == b.format && a.storage == b.storage && a.layout == b.layout;
}

constexpr bool same(const Spec& a, const Spec& b)
{
    return same_except_owner(a, b) && a.thread == b.thread && a.exu == b.exu;
}

constexpr Spec with_owner(Spec s, const Thread t, const Exu e)
{
    s.thread = t;
    s.exu    = e;
    return s;
}

constexpr Spec with_format(Spec s, const DataFormat f)
{
    s.format = f;
    return s;
}

// One named object per spec value: equal specs are one object, so one Tensor type.
template <Spec V>
inline constexpr Spec spec_object = V;

template <const auto& S, Thread T, Exu E>
inline constexpr const Spec& owned_by = spec_object<with_owner(S, T, E)>;

// ---------------------------------------------------------------------------------------------------------------
// Building specs
// ---------------------------------------------------------------------------------------------------------------

constexpr Spec laid_out(const Extents& sizes, const DataFormat f, const Storage storage, const Layout layout = Layout::Tiled)
{
    return Spec {Shape {sizes, natural_strides(sizes, storage, layout), 0, no_runtime_size}, f, storage, Thread::None, Exu::None, layout};
}

template <std::uint32_t Height, std::uint32_t Width, DataFormat F, std::uint32_t TileH, std::uint32_t TileW>
constexpr Spec make_spec(const Storage storage)
{
    static_assert(is_valid_tile(TileH, TileW), "a tile's width is a multiple of 16 and its height 1, 2, 4, 8 or a multiple of 16");
    static_assert(Height % TileH == 0 && Width % TileW == 0, "the tensor must be a whole number of tiles: pad it first");
    return laid_out(tiled(Height / TileH, Width / TileW, TileH, TileW), F, storage);
}

template <
    std::uint32_t Height,
    std::uint32_t Width,
    DataFormat F,
    std::uint32_t TileH = (Height < 32 ? Height : 32),
    std::uint32_t TileW = (Width < 32 ? Width : 32)>
inline constexpr const Spec& l1_spec = spec_object<make_spec<Height, Width, F, TileH, TileW>(Storage::L1)>;

template <
    std::uint32_t Height,
    std::uint32_t Width,
    DataFormat F,
    std::uint32_t TileH = (Height < 32 ? Height : 32),
    std::uint32_t TileW = (Width < 32 ? Width : 32)>
inline constexpr const Spec& dst_spec = spec_object<make_spec<Height, Width, F, TileH, TileW>(Storage::Dest)>;

// Row-major L1 (extension): Rows rows of Width datums, seen as a grid of 32 x 32 windows.
template <std::uint32_t Rows_, std::uint32_t Width, DataFormat F>
constexpr Spec make_rows_spec()
{
    static_assert(Rows_ % 32 == 0 && Width % 32 == 0, "a row-major tensor is whole tile rows (32 rows) of a width that is a multiple of 32");
    static_assert(!is_bfp(F), "a row-major tensor needs a format with whole datums");
    return laid_out(tiled(Rows_ / 32, Width / 32, 32, 32), F, Storage::L1, Layout::RowMajor);
}

template <std::uint32_t Rows_, std::uint32_t Width, DataFormat F>
inline constexpr const Spec& l1_rows_spec = spec_object<make_rows_spec<Rows_, Width, F>()>;

// One page of N words, not a tile: for read_value only. No op takes it.
template <std::uint32_t N, DataFormat F>
inline constexpr const Spec& words_spec = spec_object<laid_out(Extents {1, 1, 1, 1, 1, N}, F, Storage::L1)>;

// ---------------------------------------------------------------------------------------------------------------
// Release actions. release(t) calls t's base; empty ones cost nothing.
// ---------------------------------------------------------------------------------------------------------------

struct NoRelease
{
    constexpr void operator()() const
    {
    }
};

// Buffer: any type with wait_front/pop_front/reserve_back/push_back (tt-metal's DataflowBuffer).
template <class Buf, std::uint32_t Pages>
struct BufferPop
{
    Buf* buffer;

    void operator()() const
    {
        buffer->pop_front(Pages);
    }
};

template <class Buf, std::uint32_t Pages>
struct BufferPopIf
{
    Buf* buffer;
    bool taken;

    void operator()() const
    {
        if (taken)
        {
            buffer->pop_front(Pages);
        }
    }
};

template <class Buf>
struct BufferPopCount
{
    Buf* buffer;
    std::uint32_t pages;

    void operator()() const
    {
        buffer->pop_front(pages);
    }
};

template <class Buf, std::uint32_t Pages>
struct BufferPush
{
    Buf* buffer;

    void operator()() const
    {
        buffer->push_back(Pages);
    }
};

template <class Buf, std::uint32_t Pages>
struct BufferPushIf
{
    Buf* buffer;
    bool taken;

    void operator()() const
    {
        if (taken)
        {
            buffer->push_back(Pages);
        }
    }
};

template <class Buf>
struct BufferPushCount
{
    Buf* buffer;
    std::uint32_t pages;

    void operator()() const
    {
        buffer->push_back(pages);
    }
};

// ---------------------------------------------------------------------------------------------------------------
// The Tensor
// ---------------------------------------------------------------------------------------------------------------

template <bool Has>
struct RuntimeCount
{
};

template <>
struct RuntimeCount<true>
{
    std::uint32_t count;
};

template <const auto& S, class R = NoRelease>
struct Tensor : R, RuntimeCount<has_runtime_size(S)>
{
    static constexpr const Spec& spec = S;
    using release_type                = R;

    // L1: byte address of datum 0. Dest: the absolute first row.
    std::uint32_t address;

    constexpr explicit Tensor(const std::uint32_t a, const R r = R {}) : R(r), RuntimeCount<has_runtime_size(S)> {}, address(a)
    {
        static_assert(!has_runtime_size(S), "this spec marks a run-time size: give the count");
    }

    template <bool H = has_runtime_size(S), std::enable_if_t<H, int> = 0>
    constexpr Tensor(const std::uint32_t a, const R r, const std::uint32_t n) : R(r), RuntimeCount<true> {n}, address(a)
    {
    }

    constexpr const R& release_action() const
    {
        return *this;
    }
};

template <class T>
struct is_tensor : std::false_type
{
};

template <const auto& S, class R>
struct is_tensor<Tensor<S, R>> : std::true_type
{
};

template <class T>
inline constexpr bool is_tensor_v = is_tensor<std::remove_cv_t<std::remove_reference_t<T>>>::value;

// The count of a tensor's run-time size, or its compile-time size along d.
template <const auto& S, class R>
constexpr std::uint32_t size_of(const Tensor<S, R>& t, const Dim d)
{
    if constexpr (has_runtime_size(S))
    {
        if (is_runtime_size(S, d))
        {
            return t.count;
        }
    }
    return S.shape.sizes[d];
}

// Free the storage: once per storage, on any tensor that shares it.
template <const auto& S, class R>
void release(const Tensor<S, R>& t)
{
    static_cast<const R&>(t)();
}

// The same address, release and count under a new owner.
template <Thread T, Exu E, const auto& S, class R>
constexpr Tensor<spec_object<with_owner(S, T, E)>, R> as_owned(const Tensor<S, R>& t)
{
    if constexpr (has_runtime_size(S))
    {
        return Tensor<spec_object<with_owner(S, T, E)>, R>(t.address, t.release_action(), t.count);
    }
    else
    {
        return Tensor<spec_object<with_owner(S, T, E)>, R>(t.address, t.release_action());
    }
}

// t holding n of its size D: an op's result when it wrote only n tile rows or columns.
template <Dim D, const auto& S, class R>
constexpr Tensor<spec_object<with_runtime(without_runtime(S), D)>, R> with_count(const Tensor<S, R>& t, const std::uint32_t n)
{
    LLK2_ASSERT(n >= 1 && n <= S.shape.sizes[D], "with_count: the count is 1 .. the bound");
    return Tensor<spec_object<with_runtime(without_runtime(S), D)>, R>(t.address, t.release_action(), n);
}

template <const auto& S>
inline constexpr const Spec& runtime_rows = spec_object<with_runtime(S, Rows)>;

template <const auto& S>
inline constexpr const Spec& runtime_cols = spec_object<with_runtime(S, Cols)>;

// Tensors for tests and fixed addresses.
template <std::uint32_t Height, std::uint32_t Width, DataFormat F>
constexpr Tensor<l1_spec<Height, Width, F>> l1_tensor(const std::uint32_t byte_address)
{
    return Tensor<l1_spec<Height, Width, F>>(byte_address);
}

template <std::uint32_t Height, std::uint32_t Width, DataFormat F>
constexpr Tensor<dst_spec<Height, Width, F>> dst_tensor(const std::uint32_t row)
{
    return Tensor<dst_spec<Height, Width, F>>(row);
}

// ---------------------------------------------------------------------------------------------------------------
// Views: a block of a tile grid, in L1 or (extension) in Dest
// ---------------------------------------------------------------------------------------------------------------

// The spec of a block of `sizes` cut from a tensor whose tile rows are `parent_row_stride` datums apart. Strides
// take one form, so equal blocks are one spec whatever they were cut from: natural when the block is one tile row
// or as wide as a contiguous parent, else natural inside a tile row with the parent's tile-row stride.
constexpr Spec block_of(const Spec& parent, const Extents& sizes, const std::uint32_t parent_row_stride)
{
    Spec s   = laid_out(sizes, parent.format, parent.storage, parent.layout);
    s.thread = parent.thread;
    s.exu    = parent.exu;
    if (parent.layout == Layout::RowMajor)
    {
        s.shape.strides = parent.shape.strides; // a row's length is the parent's width
        return s;
    }
    const std::uint32_t natural = s.shape.strides[TileY];
    if (sizes[TileY] > 1 && parent_row_stride != natural)
    {
        s.shape.strides[TileY] = parent_row_stride;
    }
    return s;
}

constexpr Spec narrowed(const Spec& parent, const Dim d, const std::uint32_t length)
{
    Extents sizes = parent.shape.sizes;
    sizes[d]      = length;
    return block_of(parent, sizes, parent.shape.strides[TileY]);
}

// Bytes (L1) or rows (Dest) a view starting at `start` along d moves the address by.
constexpr std::uint32_t view_step(const Spec& parent, const Dim d)
{
    if (parent.storage == Storage::Dest)
    {
        return parent.shape.strides[d] / dest_row_datums;
    }
    if (parent.layout == Layout::RowMajor)
    {
        return parent.shape.strides[d] * datum_bits(parent.format) / 8;
    }
    // A tile column or a tile row of the parent: start * tiles per element * tile_bytes.
    return parent.shape.strides[d] / tile_datums(parent.shape) * tile_bytes(parent);
}

template <const auto& S, Dim D, std::uint32_t Length>
inline constexpr const Spec& narrow_spec = spec_object<narrowed(S, D, Length)>;

template <const auto& S, Dim D, std::uint32_t Bound>
inline constexpr const Spec& narrow_up_to_spec = spec_object<with_runtime(narrowed(S, D, Bound), D)>;

template <const auto& S>
inline constexpr const Spec& tile_spec = spec_object<narrowed(narrowed(S, TileY, 1), TileX, 1)>;

template <Dim D, std::uint32_t Length, const auto& S, class R>
constexpr Tensor<spec_object<narrowed(S, D, Length)>> narrow(const Tensor<S, R>& t, const std::uint32_t start)
{
    static_assert(D == TileY || D == TileX, "a view narrows the tile grid: Rows or Cols");
    static_assert(!has_runtime_size(S), "no view of a tensor with a run-time size: take the length in the view (rows_up_to / cols_up_to)");
    static_assert(Length >= 1 && Length <= S.shape.sizes[D], "the view is longer than the tensor");
    LLK2_ASSERT(start + Length <= S.shape.sizes[D], "the view runs past the end of the tensor");
    return Tensor<spec_object<narrowed(S, D, Length)>>(t.address + start * view_step(S, D));
}

template <Dim D, std::uint32_t Length, std::uint32_t Start, const auto& S, class R>
constexpr Tensor<spec_object<narrowed(S, D, Length)>> narrow(const Tensor<S, R>& t)
{
    static_assert(Start + Length <= S.shape.sizes[D], "the view runs past the end of the tensor");
    return narrow<D, Length>(t, Start);
}

// A run-time length n, at most Bound.
template <Dim D, std::uint32_t Bound, const auto& S, class R>
constexpr auto narrow_up_to(const Tensor<S, R>& t, const std::uint32_t start, const std::uint32_t n)
{
    static_assert(!has_runtime_size(S), "no view of a tensor with a run-time size");
    static_assert(Bound >= 1 && Bound <= S.shape.sizes[D], "the bound is longer than the tensor");
    LLK2_ASSERT(n >= 1 && n <= Bound && start + n <= S.shape.sizes[D], "the view runs past the end of the tensor");
    return Tensor<spec_object<with_runtime(narrowed(S, D, Bound), D)>>(t.address + start * view_step(S, D), NoRelease {}, n);
}

// Index i along d; the dim stays, with size 1.
template <Dim D, const auto& S, class R>
constexpr auto select(const Tensor<S, R>& t, const std::uint32_t i)
{
    return narrow<D, 1>(t, i);
}

template <const auto& S, class R>
constexpr auto row(const Tensor<S, R>& t, const std::uint32_t i)
{
    return narrow<Rows, 1>(t, i);
}

template <std::uint32_t N, const auto& S, class R>
constexpr auto rows(const Tensor<S, R>& t, const std::uint32_t r0)
{
    return narrow<Rows, N>(t, r0);
}

template <std::uint32_t N, const auto& S, class R>
constexpr auto cols(const Tensor<S, R>& t, const std::uint32_t c0)
{
    return narrow<Cols, N>(t, c0);
}

template <std::uint32_t Bound, const auto& S, class R>
constexpr auto rows_up_to(const Tensor<S, R>& t, const std::uint32_t r0, const std::uint32_t n)
{
    return narrow_up_to<Rows, Bound>(t, r0, n);
}

template <std::uint32_t Bound, const auto& S, class R>
constexpr auto cols_up_to(const Tensor<S, R>& t, const std::uint32_t c0, const std::uint32_t n)
{
    return narrow_up_to<Cols, Bound>(t, c0, n);
}

// Tile i of a tensor in row-major tile order: one tile, [1, 1].
template <const auto& S, class R>
constexpr auto tile(const Tensor<S, R>& t, const std::uint32_t i)
{
    static_assert(!has_runtime_size(S), "no view of a tensor with a run-time size");
    const std::uint32_t r = i / S.shape.sizes[TileX];
    const std::uint32_t c = i % S.shape.sizes[TileX];
    LLK2_ASSERT(i < tile_count(S.shape), "tile index past the end of the tensor");
    return Tensor<spec_object<narrowed(narrowed(S, TileY, 1), TileX, 1)>>(t.address + r * view_step(S, TileY) + c * view_step(S, TileX));
}

} // namespace llk
