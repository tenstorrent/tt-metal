// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tile_hash_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/diagnostics/tile_hash/tile_hash.hpp"

namespace ttnn::operations::experimental::diagnostics::detail {

void bind_tile_hash(nb::module_& mod) {
    const auto* doc =
        R"doc(
        A 32-bit hash of every 32x32 tile of a TILE-layout tensor, over the tile's raw bytes as they sit on the
        device: face order, and for block-float dtypes the packed exponents and mantissas. Computed on the SFPU. Large
        tensors run at close to DRAM bandwidth. Meant for finding where a non-deterministic result first differs:
        compare the hashes of two runs tile by tile.

        Any change confined to one 32-bit word of a tile (any single bit flip, any bfp8 exponent byte) always changes
        the tile's hash. Unrelated changes in several words are missed about once in 2**32. Some related changes are
        missed more often. Example: bit 31 of word 0, bits 31 and 25 of word 1.

        The hash of one tile, with all arithmetic modulo 2**32:

        1. w[0..1023]: the tile's page bytes as little-endian uint32 words, zero-padded to 4096 bytes.
        2. For each lane L in 0..31 (j = L // 8, k = L % 8), h = 0x9E3779B9, then for v in 0..31 in order, with
           x = w[(v // 8) * 256 + (4 * ((v % 8) // 2) + j) * 16 + 2 * k + v % 2]:
           h += x; h += h << 10; h ^= h >> 6.
           Then h += h << 3; h ^= h >> 11; h += h << 15.
        3. The tile's hash is MurmurHash3_x86_32 with seed 0 of the 32 lane hashes, as 128 little-endian bytes in
           lane order.

        Blackhole only.

        Args:
            input_tensor (ttnn.Tensor): TILE layout, any dtype, on device; interleaved or sharded (ND too).

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): interleaved memory config of the output. Defaults to
                DRAM interleaved.

        Returns:
            ttnn.Tensor: UINT32, ROW_MAJOR, shape ``[*leading, H/32, W/32]`` of the input's padded shape
            ``[*leading, H, W]``. Element ``[..., h, w]`` is the hash of tile row ``h``, tile column ``w``. Padding
            inside a tile is part of its bytes and enters the hash.
        )doc";

    ttnn::bind_function<"tile_hash", "ttnn.experimental.">(
        mod,
        doc,
        &ttnn::operations::experimental::tile_hash,
        nb::arg("input_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::diagnostics::detail
