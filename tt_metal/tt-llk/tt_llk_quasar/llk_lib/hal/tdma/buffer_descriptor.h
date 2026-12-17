// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include "../cfg.h"
#include "../utils/helpers.h"
#include "../utils/validate.h"
#include "ckernel_proj_params.h"
#include "tensix_types.h"

namespace hal::tdma
{

/** @brief Number of entries in Quasar's BUFFER_DESCRIPTOR_TABLE (`buffer_descriptor<0..31>`). */
inline constexpr std::uint32_t BUFFER_DESCRIPTOR_COUNT = 32u;

/** @brief Maximum valid Quasar L1 address in 16-byte units (`(L1_SIZE_IN_BYTES >> 4) - 1`, 4 MiB L1). */
inline constexpr std::uint32_t L1_ADDR_16B_MAX = (static_cast<std::uint32_t>(L1_SIZE_IN_BYTES) >> 4u) - 1u;

/**
 * @brief Identify one of the 32 entries in Quasar's BUFFER_DESCRIPTOR_TABLE_REG0..31 (`0..31`).
 *
 * Distinct from engine IDs (`hal::unpack::Engine`, `hal::pack::Engine`) and dataflow-buffer (operand) IDs so
 * callers cannot accidentally substitute one for another. Hardware allows any TRISC to address
 * `0..31`; multi-TRISC kernels must partition IDs across threads because TTSync TRACK_GLOBAL_CFG
 * only orders writes against the issuing TRISC's own TDMA instructions.
 */
enum class BufferDescriptorId : std::uint32_t
{
};

/**
 * @brief Hardware-legal `{X, Y, Z}` tile dimensions for Quasar TDMA buffer descriptors.
 *
 * Quasar unpackers and packers accept exactly these six `{tile_x_dim, tile_y_dim, tile_z_dim}`
 * combinations.
 */
enum class TileSize : std::uint8_t
{
    Tile32x32 = 0, ///< 32x32 tile: x=16, y=16, z=4 (four 16x16 faces).
    Face16x16 = 1, ///< 16x16:      x=16, y=16, z=1.
    Face8x16  = 2, ///< 8x16:       x=16, y=8,  z=1.
    Face4x16  = 3, ///< 4x16:       x=16, y=4,  z=1.
    Face2x16  = 4, ///< 2x16:       x=16, y=2,  z=1.
    Face1x16  = 5, ///< 1x16:       x=16, y=1,  z=1 (also used for PACR/UNPACR_STRIDE row-as-tile access).
};

/** @brief Explicit `{X, Y, Z}` hardware tile dimensions programmed into a buffer descriptor. */
struct TileDims
{
    std::uint8_t x; ///< Face column dimension (16).
    std::uint8_t y; ///< Face row dimension (1, 2, 4, 8, or 16).
    std::uint8_t z; ///< Faces per hardware tile (1 or 4).
};

/** @brief Fixed L1 data format and physical tile dimensions for a buffer descriptor. */
struct BufferLayout
{
    DataFormat format  = DataFormat::Float32;
    TileSize tile_size = TileSize::Tile32x32;
};

/**
 * @brief Live L1 binding for one entry of Quasar's BUFFER_DESCRIPTOR_TABLE_REG0..31.
 *
 * All L1 addresses are 16-byte line addresses within Quasar's 4 MiB L1 (`<= L1_ADDR_16B_MAX`),
 * stored in the 20-bit CFG address fields. When @ref l1_limit_addr_16b is 0, hardware wraparound
 * is disabled; when non-zero, hardware computes `fifo_size = limit - base + 1`, so
 * `l1_limit_addr_16b >= l1_base_addr_16b` is required.
 */
struct BufferAddresses
{
    std::uint32_t l1_base_addr_16b  = 0u;
    std::uint32_t l1_limit_addr_16b = 0u;
};

namespace detail
{

// Bitmask of the 20 hardware-legal Quasar L1 DataFormat encodings (values <= 25; excludes 2x
// Src-register-only formats and SW-only sentinels UInt16/automatic/Invalid).
inline constexpr std::uint32_t MAX_L1_FORMAT_VALUE = hal::to_underlying(DataFormat::UInt4);
inline constexpr std::uint32_t VALID_L1_FORMAT_MASK =
    (1u << hal::to_underlying(DataFormat::Float32)) | (1u << hal::to_underlying(DataFormat::Float16)) | (1u << hal::to_underlying(DataFormat::MxInt8)) |
    (1u << hal::to_underlying(DataFormat::MxInt4)) | (1u << hal::to_underlying(DataFormat::Tf32)) | (1u << hal::to_underlying(DataFormat::Float16_b)) |
    (1u << hal::to_underlying(DataFormat::Int32)) | (1u << hal::to_underlying(DataFormat::Int16)) | (1u << hal::to_underlying(DataFormat::Fp8R)) |
    (1u << hal::to_underlying(DataFormat::MxInt2)) | (1u << hal::to_underlying(DataFormat::Int8)) | (1u << hal::to_underlying(DataFormat::Fp8P)) |
    (1u << hal::to_underlying(DataFormat::UInt8)) | (1u << hal::to_underlying(DataFormat::MxFp8R)) | (1u << hal::to_underlying(DataFormat::MxFp6R)) |
    (1u << hal::to_underlying(DataFormat::MxFp8P)) | (1u << hal::to_underlying(DataFormat::MxFp6P)) | (1u << hal::to_underlying(DataFormat::MxFp4)) |
    (1u << hal::to_underlying(DataFormat::Int4)) | (1u << hal::to_underlying(DataFormat::UInt4));

constexpr bool is_valid_tile_size(const TileSize size)
{
    return hal::to_underlying(size) <= hal::to_underlying(TileSize::Face1x16);
}

constexpr bool is_valid_l1_addr(const std::uint32_t addr_16b)
{
    return addr_16b <= L1_ADDR_16B_MAX;
}

constexpr bool is_valid_limit_range(const std::uint32_t base_16b, const std::uint32_t limit_16b)
{
    return limit_16b == 0u || limit_16b >= base_16b;
}

constexpr bool is_valid_format_for_tile_size(const DataFormat format, const TileSize size)
{
    return size != TileSize::Face1x16 || !is_mx_format(format);
}

} // namespace detail

/** @brief Return the explicit `{X, Y, Z}` hardware dimensions for @p Size. */
template <TileSize Size>
constexpr TileDims tile_dims()
{
    static_assert(detail::is_valid_tile_size(Size), "BufferDescriptor tile_size must be a valid hal::tdma::TileSize");
    if constexpr (Size == TileSize::Tile32x32)
    {
        return {16u, 16u, 4u};
    }
    else
    {
        return {16u, static_cast<std::uint8_t>(16u >> (hal::to_underlying(Size) - 1u)), 1u};
    }
}

/** @brief Return whether @p format is one of the 20 hardware-legal Quasar L1 DataFormat encodings. */
constexpr bool is_valid_l1_format(const DataFormat format)
{
    const std::uint32_t raw = hal::to_underlying(format);
    return raw <= detail::MAX_L1_FORMAT_VALUE && ((detail::VALID_L1_FORMAT_MASK >> raw) & 1u) != 0u;
}

namespace detail
{
template <BufferLayout Layout>
constexpr TileDims checked_dims()
{
    static_assert(is_valid_l1_format(Layout.format), "BufferDescriptor format must be a valid Quasar L1 DataFormat");
    static_assert(is_valid_format_for_tile_size(Layout.format, Layout.tile_size), "BufferDescriptor TileSize::Face1x16 is not valid with MX formats");
    return tile_dims<Layout.tile_size>();
}

constexpr void validate_addresses(const BufferAddresses &addresses)
{
    hal::detail::require(
        is_valid_l1_addr(addresses.l1_base_addr_16b), "BufferDescriptor l1_base_addr_16b must lie within Quasar L1 (<= hal::tdma::L1_ADDR_16B_MAX)");
    hal::detail::require(
        is_valid_l1_addr(addresses.l1_limit_addr_16b), "BufferDescriptor l1_limit_addr_16b must lie within Quasar L1 (<= hal::tdma::L1_ADDR_16B_MAX)");
    hal::detail::require(
        is_valid_limit_range(addresses.l1_base_addr_16b, addresses.l1_limit_addr_16b),
        "BufferDescriptor non-zero l1_limit_addr_16b must be >= l1_base_addr_16b");
}
} // namespace detail

/** @brief Encode @p Layout and @p addresses into the three active 32-bit CFG words (word 3 is unused). */
template <BufferLayout Layout>
constexpr std::array<std::uint32_t, 3> encode(const BufferAddresses &addresses)
{
    detail::validate_addresses(addresses);
    constexpr auto bd          = hal::cfg::BufferDescriptorTable[0];
    constexpr auto dims        = detail::checked_dims<Layout>();
    const std::uint32_t w0     = (addresses.l1_base_addr_16b << bd.L1BaseAddr.shamt) | (static_cast<std::uint32_t>(Layout.format) << bd.TileFormat.shamt);
    const std::uint32_t w1     = (addresses.l1_limit_addr_16b << bd.L1LimitAddr.shamt) | (static_cast<std::uint32_t>(dims.x) << bd.TileXDim.shamt);
    constexpr std::uint32_t w2 = (static_cast<std::uint32_t>(dims.y) << bd.TileYDim.shamt) | (static_cast<std::uint32_t>(dims.z) << bd.TileZDim.shamt);
    return {w0, w1, w2};
}

/**
 * @brief Zero-size handle to one entry (`0..31`) of Quasar's BUFFER_DESCRIPTOR_TABLE.
 *
 * @code
 * constexpr hal::tdma::BufferLayout layout {DataFormat::Float16_b, hal::tdma::TileSize::Tile32x32};
 * hal::tdma::buffer_descriptor<0>.write<layout>({base, limit});
 * hal::tdma::buffer_descriptor<0>.write_base_addr(new_base);
 * @endcode
 *
 * @tparam Id: Buffer descriptor index in `[0, 31]`.
 */
template <std::uint32_t Id>
class BufferDescriptorSlot
{
    static_assert(Id < BUFFER_DESCRIPTOR_COUNT, "BufferDescriptor index must be in [0, 31]");

public:
    /** @brief Return the underlying @ref BufferDescriptorId of this slot. */
    static constexpr BufferDescriptorId id()
    {
        return static_cast<BufferDescriptorId>(Id);
    }

    /**
     * @brief Program this buffer descriptor entry (words 0..2; word 3 is unused).
     *
     * Delegates directly to @ref hal::cfg:
     * - Access::MMIO (default): 3 direct full-word MMIO stores via @ref encode (no RMW).
     * - Access::RvWrcfg: 1x 64-bit RV_WRCFG (words 0..1) + 1x 32-bit RV_WRCFG (word 2) via @ref encode.
     * - Access::TensixCfgUnit: immediate/register 9-bit RMWCIB writes via @ref hal::cfg::write.
     *
     * @tparam Layout: Fixed L1 format and physical tile size.
     * @tparam A: CFG write access path (defaults to hal::cfg::Access::MMIO).
     * @param addresses: Live L1 base and optional wraparound limit.
     */
    template <BufferLayout Layout, hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void write(const BufferAddresses &addresses) const
    {
        constexpr auto bd = hal::cfg::BufferDescriptorTable[Id];

        if constexpr (A == hal::cfg::Access::MMIO)
        {
            const auto words             = encode<Layout>(addresses);
            const std::uint32_t w0       = words[0];
            const std::uint32_t w1       = words[1];
            const std::uint32_t w2       = words[2];
            constexpr std::uint32_t base = bd.Raw.addr32();
            auto *const cfg              = hal::cfg::detail::cfg_base();
            cfg[base + 0u]               = w0;
            cfg[base + 1u]               = w1;
            cfg[base + 2u]               = w2;
        }
        else if constexpr (A == hal::cfg::Access::RvWrcfg)
        {
            const auto words = encode<Layout>(addresses);
            hal::cfg::rv_write64<bd, 0xffu /*ByteMask*/, 0u /*WordOffset*/>(words[0], words[1]);
            hal::cfg::rv_write32<bd, 0x3u /*ByteMask*/, 2u /*WordOffset*/>(words[2]);
        }
        else
        {
            detail::validate_addresses(addresses);
            constexpr auto dims = detail::checked_dims<Layout>();
            hal::cfg::write<A>(
                hal::cfg::set<bd.L1BaseAddr>(addresses.l1_base_addr_16b),
                hal::cfg::set<bd.TileFormat, hal::to_underlying(Layout.format)>(),
                hal::cfg::set<bd.L1LimitAddr>(addresses.l1_limit_addr_16b),
                hal::cfg::set<bd.TileXDim, dims.x>(),
                hal::cfg::set<bd.TileYDim, dims.y>(),
                hal::cfg::set<bd.TileZDim, dims.z>());
        }
    }

    /**
     * @brief Update only the L1 base address, preserving @ref BufferLayout::format across shared byte 2 of word 0.
     *
     * @tparam A: CFG write access path (Access::MMIO or Access::TensixCfgUnit; Access::RvWrcfg is
     *            rejected because L1BaseAddr and TileFormat share byte 2 of word 0).
     * @param l1_base_addr_16b: New L1 base address in 16-byte units (`<= L1_ADDR_16B_MAX`).
     * @note If wraparound is enabled (`l1_limit_addr_16b != 0`), ensure the new base remains `<= l1_limit_addr_16b`.
     */
    template <hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void write_base_addr(const std::uint32_t l1_base_addr_16b) const
    {
        hal::detail::require(
            detail::is_valid_l1_addr(l1_base_addr_16b), "BufferDescriptor l1_base_addr_16b must lie within Quasar L1 (<= hal::tdma::L1_ADDR_16B_MAX)");

        constexpr auto bd = hal::cfg::BufferDescriptorTable[Id];
        hal::cfg::write<A, bd.L1BaseAddr>(l1_base_addr_16b);
    }

    /**
     * @brief Update only the L1 wraparound limit address, preserving @ref TileDims::x across shared byte 2 of word 1.
     *
     * @tparam A: CFG write access path (Access::MMIO or Access::TensixCfgUnit; Access::RvWrcfg is
     *            rejected because L1LimitAddr and TileXDim share byte 2 of word 1).
     * @param l1_limit_addr_16b: New L1 limit address in 16-byte units (0 disables wraparound, `<= L1_ADDR_16B_MAX`).
     * @note When non-zero, ensure `l1_limit_addr_16b >= l1_base_addr_16b`.
     */
    template <hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void write_limit_addr(const std::uint32_t l1_limit_addr_16b) const
    {
        hal::detail::require(
            detail::is_valid_l1_addr(l1_limit_addr_16b), "BufferDescriptor l1_limit_addr_16b must lie within Quasar L1 (<= hal::tdma::L1_ADDR_16B_MAX)");

        constexpr auto bd = hal::cfg::BufferDescriptorTable[Id];
        hal::cfg::write<A, bd.L1LimitAddr>(l1_limit_addr_16b);
    }

    /**
     * @brief Update the format and physical tile dimensions together, preserving both L1 addresses.
     *
     * @tparam A: MMIO or TensixCfgUnit. RvWrcfg cannot preserve the address bits sharing
     *            byte 2 with TileFormat in word 0 and TileXDim in word 1.
     */
    template <BufferLayout Layout, hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void write_layout() const
    {
        constexpr auto dims = detail::checked_dims<Layout>();
        constexpr auto bd   = hal::cfg::BufferDescriptorTable[Id];
        hal::cfg::write<A>(
            hal::cfg::set<bd.TileFormat, hal::to_underlying(Layout.format)>(),
            hal::cfg::set<bd.TileXDim, dims.x>(),
            hal::cfg::set<bd.TileYDim, dims.y>(),
            hal::cfg::set<bd.TileZDim, dims.z>());
    }
};

/** @brief Buffer descriptor slot handle `buffer_descriptor<0..31>`. */
template <std::uint32_t Id>
inline constexpr BufferDescriptorSlot<Id> buffer_descriptor {};

} // namespace hal::tdma
