// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Implementation detail of rand.hpp — full op-struct definitions live here. The public
// header forward-declares these structs and includes this file at its tail.

#include "api/compute/eltwise_unary/rand.h"

namespace compute_kernel_lib {

/// RandTile chain element.
///
/// `rand_tile_init(seed, stream_id)` is rand's per-op SFPU init (it seeds and domain-separates the PRNG) — the rand
/// analogue of every other op's `*_tile_init`, except it takes the runtime seed. So
/// `init()` is a normal instance method (non-static, like `exec`) that reads the
/// element's `seed_` and `stream_id_`; the chain dispatches init on the instance, emitting it once at
/// boot-hoist — the once-per-kernel seeding the kernel used to do out-of-band. The
/// per-instance `from` / `scale` (uniform [from, from+scale] range), `seed`, and `stream_id` are all
/// passed at construction (same pattern as `Dropout<Slot>`).
///
/// @code
///   eltwise_chain(IterationShape::tiles(num_tiles),
///       RandTile<Dst::D0>{from, scale, get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1)},
///       PackTile<output(cb_out, ReservePolicy::PerTile, PushPolicy::PerTile, DataFormatReconfig::Disabled)>{out});
/// @endcode
template <Dst DstSlot>
struct RandTile : RandTileTag, UnaryOp<RandTile<DstSlot>, DstSlot> {
    /// Runtime payload — `from`/`scale` define the uniform [from, from+scale] range;
    /// `seed` seeds the PRNG once at init and `stream_id` domain-separates per-core work ranges.
    uint32_t from_;
    uint32_t scale_;
    uint32_t seed_;
    uint32_t stream_id_;

    constexpr RandTile(uint32_t f, uint32_t s, uint32_t seed, uint32_t stream_id = 0) noexcept :
        from_(f), scale_(s), seed_(seed), stream_id_(stream_id) {}
    constexpr RandTile() noexcept : from_(0), scale_(0), seed_(0), stream_id_(0) {}

    ALWI void init() const { rand_tile_init(seed_, stream_id_); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        rand_tile(to_u32(DstSlot) + slot_offset, from_, scale_);
    }
};

/// RandKeyedTile chain element — counter-based rand.
///
/// Tile i of the chain is tile `start_tile + i` of the stream, and each of its values is a function of
/// (seed, that tile index, element position) alone, so it does not depend on which core runs it or on what ran
/// before. On Wormhole and Blackhole nothing is seeded, so init is an ordinary static SFPU init. Quasar has no counter
/// hash and reseeds the shared SFPU PRNG from (seed, tile index) on every tile, overwriting any state a stream-based
/// generator (RandTile) left there.
///
/// @code
///   eltwise_chain(IterationShape::tiles(num_tiles),
///       RandKeyedTile<Dst::D0>{from, scale, seed, start_tile},
///       PackTile<output(cb_out, ReservePolicy::PerTile, PushPolicy::PerTile, DataFormatReconfig::Disabled)>{out});
/// @endcode
template <Dst DstSlot>
struct RandKeyedTile : UnaryOp<RandKeyedTile<DstSlot>, DstSlot> {
    uint32_t from_;
    uint32_t scale_;
    uint32_t seed_;
    uint32_t start_tile_;

    constexpr RandKeyedTile(uint32_t f, uint32_t s, uint32_t seed, uint32_t start_tile) noexcept :
        from_(f), scale_(s), seed_(seed), start_tile_(start_tile) {}
    constexpr RandKeyedTile() noexcept : from_(0), scale_(0), seed_(0), start_tile_(0) {}

    static ALWI void init() { rand_keyed_tile_init(); }
    ALWI void exec(uint32_t i, uint32_t slot_offset) const {
        rand_keyed_tile(to_u32(DstSlot) + slot_offset, seed_, start_tile_ + i, from_, scale_);
    }
};

}  // namespace compute_kernel_lib
