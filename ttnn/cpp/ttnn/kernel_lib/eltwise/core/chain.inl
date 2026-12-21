// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file chain.inl
 * @brief Implementation of the eltwise chain pipeline + chain element types + traits.
 *
 * Included from `chain.hpp`. Do NOT include directly.
 */

#include <climits>
#include <type_traits>
#include <utility>
#include <tuple>

// Impl-only includes (the public chain.hpp surface — element decls + enums — needs
// none of these; they live here, with the implementation that uses them).
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

namespace compute_kernel_lib {

constexpr bool is_legal_input_policy(WaitPolicy wait, PopPolicy pop) noexcept {
    switch (wait) {
        case WaitPolicy::None: return pop == PopPolicy::None || pop == PopPolicy::PerTile || pop == PopPolicy::AtEnd;
        case WaitPolicy::PerTile: return pop == PopPolicy::None || pop == PopPolicy::PerTile;
        case WaitPolicy::PerBlockSize: return pop == PopPolicy::PerBlockSize;
        case WaitPolicy::Upfront: return pop == PopPolicy::None || pop == PopPolicy::PerTile || pop == PopPolicy::AtEnd;
        case WaitPolicy::Cumulative: return pop == PopPolicy::None || pop == PopPolicy::AtEnd;
    }
    return false;
}

constexpr bool is_legal_output_policy(ReservePolicy reserve, PushPolicy push) noexcept {
    switch (reserve) {
        case ReservePolicy::None: return push == PushPolicy::None || push == PushPolicy::AtEnd;
        case ReservePolicy::PerTile: return push == PushPolicy::PerTile;
        case ReservePolicy::PerBlockSize: return push == PushPolicy::PerBlockSize;
        case ReservePolicy::Upfront:
            return push == PushPolicy::PerTile || push == PushPolicy::PerBlockSize || push == PushPolicy::AtEnd;
        case ReservePolicy::PerOuter: return push == PushPolicy::PerOuter;
        case ReservePolicy::OneUpfront: return push == PushPolicy::OneAtEnd;
    }
    return false;
}

constexpr bool is_legal_input_policy_for_mapping(InputTileMapping kind, WaitPolicy wait, PopPolicy pop) noexcept {
    if (!is_legal_input_policy(wait, pop)) {
        return false;
    }

    switch (kind) {
        case InputTileMapping::Block:
            return (wait == WaitPolicy::PerBlockSize && pop == PopPolicy::PerBlockSize) ||
                   (wait == WaitPolicy::Cumulative && (pop == PopPolicy::None || pop == PopPolicy::AtEnd)) ||
                   ((wait == WaitPolicy::Upfront || wait == WaitPolicy::None) &&
                    (pop == PopPolicy::None || pop == PopPolicy::AtEnd));
        case InputTileMapping::Row:
            return (wait == WaitPolicy::Upfront || wait == WaitPolicy::None) &&
                   (pop == PopPolicy::None || pop == PopPolicy::AtEnd);
        case InputTileMapping::Col:
            return (wait == WaitPolicy::PerTile && pop == PopPolicy::PerTile) ||
                   ((wait == WaitPolicy::Upfront || wait == WaitPolicy::None) &&
                    (pop == PopPolicy::None || pop == PopPolicy::AtEnd));
        case InputTileMapping::Scalar:
            return wait == WaitPolicy::None || wait == WaitPolicy::PerTile || wait == WaitPolicy::Upfront;
    }
    return false;
}

constexpr bool is_legal_input_policy_with_base(WaitPolicy wait, PopPolicy pop) noexcept {
    if (wait == WaitPolicy::Upfront) {
        return pop == PopPolicy::None || pop == PopPolicy::PerTile || pop == PopPolicy::AtEnd;
    }
    return wait == WaitPolicy::None && (pop == PopPolicy::None || pop == PopPolicy::AtEnd);
}

constexpr bool is_legal_output_policy_with_base(ReservePolicy reserve, PushPolicy push) noexcept {
    if (reserve == ReservePolicy::None) {
        return push == PushPolicy::None || push == PushPolicy::AtEnd;
    }
    return reserve == ReservePolicy::Upfront && push == PushPolicy::AtEnd;
}

// A reader that stages (or cumulatively grows) a multi-tile window owns that CB
// front for the duration of the chain. Two independently managed readers cannot
// own the same front: their wait/pop schedules would alias. Keep this derived
// from input() itself so new reader elements and policy additions
// cannot drift through copied per-element flags.
constexpr bool input_owns_cb_window(InputSpec spec) noexcept {
    return spec.wait == WaitPolicy::Upfront || spec.wait == WaitPolicy::Cumulative;
}

// A peer which pops a staged CB front invalidates the owner's absolute window indices.
// Keep this separate from ownership: non-popping readers may safely observe the same window.
constexpr bool input_pops_cb_front(InputSpec spec) noexcept { return spec.pop != PopPolicy::None; }

constexpr uint32_t to_u32(Dst s) noexcept { return static_cast<uint32_t>(s); }

namespace detail {

constexpr uint32_t bit_width_for_max(uint32_t max_value) noexcept {
    uint32_t width = 1;
    while ((max_value >>= 1) != 0) {
        ++width;
    }
    return width;
}

constexpr uint32_t low_bits_mask(uint32_t width) noexcept { return (uint32_t{1} << width) - uint32_t{1}; }

inline constexpr uint32_t first_config_bit = 0;

template <class Value, uint32_t Shift, Value MaxValue>
struct ConfigField {
    static constexpr uint32_t max_value = static_cast<uint32_t>(MaxValue);
    static constexpr uint32_t width = bit_width_for_max(max_value);
    static_assert(Shift + width <= sizeof(uint32_t) * CHAR_BIT, "ConfigField exceeds uint32_t storage");

    static constexpr uint32_t value_mask = low_bits_mask(width);
    static constexpr uint32_t end = Shift + width;

    static constexpr uint32_t encode(Value value) noexcept {
        return (static_cast<uint32_t>(value) & value_mask) << Shift;
    }

    static constexpr Value decode(uint32_t storage) noexcept {
        return static_cast<Value>((storage >> Shift) & value_mask);
    }
};

struct InputSpecConfig {
    // Buffer identity remains a separate Impl NTTP; this key packs only operand behavior.
    using WaitField = ConfigField<WaitPolicy, first_config_bit, WaitPolicy::Cumulative>;
    using PopField = ConfigField<PopPolicy, WaitField::end, PopPolicy::AtEnd>;
    using MappingField = ConfigField<InputTileMapping, PopField::end, InputTileMapping::Scalar>;
    using AddressingField = ConfigField<TileAddressing, MappingField::end, TileAddressing::Strided>;
    using ReconfigField = ConfigField<DataFormatReconfig, AddressingField::end, DataFormatReconfig::Enabled>;

    static constexpr uint32_t used_bits = ReconfigField::end;
    static constexpr uint32_t storage_mask = low_bits_mask(used_bits);
    static_assert(used_bits <= sizeof(uint16_t) * CHAR_BIT, "InputSpec behavior exceeds uint16_t storage");

    static constexpr uint16_t encode(InputSpec spec) noexcept {
        return static_cast<uint16_t>(
            WaitField::encode(spec.wait) | PopField::encode(spec.pop) | MappingField::encode(spec.mapping) |
            AddressingField::encode(spec.addressing) | ReconfigField::encode(spec.reconfig));
    }

    static constexpr InputSpec decode(uint16_t storage, uint32_t cb_id) noexcept;
};

struct OutputSpecConfig {
    // Buffer identity remains a separate Impl NTTP; this key packs only operand behavior.
    using ReserveField = ConfigField<ReservePolicy, first_config_bit, ReservePolicy::OneUpfront>;
    using PushField = ConfigField<PushPolicy, ReserveField::end, PushPolicy::OneAtEnd>;
    using ReconfigField = ConfigField<DataFormatReconfig, PushField::end, DataFormatReconfig::Enabled>;
    using ReluField = ConfigField<PackRelu, ReconfigField::end, PackRelu::Zero>;
    using L1AccumulationField = ConfigField<L1Accumulation, ReluField::end, L1Accumulation::AddToExisting>;
    using DestAccumulationField = ConfigField<DestAccumulation, L1AccumulationField::end, DestAccumulation::WholeShape>;
    using AddressingField = ConfigField<TileAddressing, DestAccumulationField::end, TileAddressing::Strided>;

    static constexpr uint32_t used_bits = AddressingField::end;
    static constexpr uint32_t storage_mask = low_bits_mask(used_bits);
    static_assert(used_bits <= sizeof(uint16_t) * CHAR_BIT, "OutputSpec behavior exceeds uint16_t storage");

    static constexpr uint16_t encode(OutputSpec spec) noexcept {
        return static_cast<uint16_t>(
            ReserveField::encode(spec.reserve) | PushField::encode(spec.push) | ReconfigField::encode(spec.reconfig) |
            ReluField::encode(spec.relu) | L1AccumulationField::encode(spec.l1_accumulation) |
            DestAccumulationField::encode(spec.dest_accumulation) | AddressingField::encode(spec.addressing));
    }

    static constexpr OutputSpec decode(uint16_t storage, uint32_t cb_id) noexcept;
};

}  // namespace detail

namespace detail {

constexpr InputSpec InputSpecConfig::decode(uint16_t storage, uint32_t cb_id) noexcept {
    return {
        cb_id,
        WaitField::decode(storage),
        PopField::decode(storage),
        MappingField::decode(storage),
        ReconfigField::decode(storage),
        AddressingField::decode(storage)};
}

constexpr OutputSpec OutputSpecConfig::decode(uint16_t storage, uint32_t cb_id) noexcept {
    return {
        cb_id,
        ReserveField::decode(storage),
        PushField::decode(storage),
        ReconfigField::decode(storage),
        AddressingField::decode(storage),
        DestAccumulationField::decode(storage),
        L1AccumulationField::decode(storage),
        ReluField::decode(storage)};
}

}  // namespace detail

constexpr InputSpec input(
    uint32_t cb_id,
    WaitPolicy wait,
    PopPolicy pop,
    InputTileMapping mapping,
    DataFormatReconfig reconfig,
    TileAddressing addressing) noexcept {
    return {cb_id, wait, pop, mapping, reconfig, addressing};
}

constexpr InputSpec input(uint32_t cb_id, WaitPolicy wait, PopPolicy pop, DataFormatReconfig reconfig) noexcept {
    return input(cb_id, wait, pop, InputTileMapping::Scalar, reconfig);
}

constexpr BroadcastInputSpec input(InputSpec input_spec, BroadcastDim broadcast) noexcept {
    return {input_spec, broadcast};
}

constexpr BroadcastInputSpec input(
    uint32_t cb_id,
    BroadcastDim broadcast,
    WaitPolicy wait,
    PopPolicy pop,
    InputTileMapping mapping,
    DataFormatReconfig reconfig,
    TileAddressing addressing) noexcept {
    return {input(cb_id, wait, pop, mapping, reconfig, addressing), broadcast};
}

constexpr BroadcastInputSpec input(
    uint32_t cb_id, BroadcastDim broadcast, WaitPolicy wait, PopPolicy pop, DataFormatReconfig reconfig) noexcept {
    return input(input(cb_id, wait, pop, reconfig), broadcast);
}

constexpr OutputSpec output(
    uint32_t cb_id,
    ReservePolicy reserve,
    PushPolicy push,
    DataFormatReconfig reconfig,
    TileAddressing addressing,
    DestAccumulation dest_accumulation,
    L1Accumulation l1_accumulation,
    PackRelu relu) noexcept {
    return {cb_id, reserve, push, reconfig, addressing, dest_accumulation, l1_accumulation, relu};
}
template <dfb::AccessPattern ProducerAccessPattern, dfb::AccessPattern ConsumerAccessPattern>
constexpr InputSpec input(
    DFBBindingToken<ProducerAccessPattern, ConsumerAccessPattern> token,
    WaitPolicy wait,
    PopPolicy pop,
    InputTileMapping mapping,
    DataFormatReconfig reconfig,
    TileAddressing addressing) noexcept {
    InputSpec spec = input(static_cast<uint32_t>(token), wait, pop, mapping, reconfig, addressing);
    spec.producer_access_pattern = ProducerAccessPattern;
    spec.consumer_access_pattern = ConsumerAccessPattern;
    return spec;
}
template <dfb::AccessPattern ProducerAccessPattern, dfb::AccessPattern ConsumerAccessPattern>
constexpr InputSpec input(
    DFBBindingToken<ProducerAccessPattern, ConsumerAccessPattern> token, WaitPolicy wait, PopPolicy pop, DataFormatReconfig reconfig) noexcept {
    return input(token, wait, pop, InputTileMapping::Scalar, reconfig);
}
template <dfb::AccessPattern ProducerAccessPattern, dfb::AccessPattern ConsumerAccessPattern>
constexpr BroadcastInputSpec input(
    DFBBindingToken<ProducerAccessPattern, ConsumerAccessPattern> token,
    BroadcastDim broadcast,
    WaitPolicy wait,
    PopPolicy pop,
    InputTileMapping mapping,
    DataFormatReconfig reconfig,
    TileAddressing addressing) noexcept {
    return {input(token, wait, pop, mapping, reconfig, addressing), broadcast};
}
template <dfb::AccessPattern ProducerAccessPattern, dfb::AccessPattern ConsumerAccessPattern>
constexpr BroadcastInputSpec input(
    DFBBindingToken<ProducerAccessPattern, ConsumerAccessPattern> token,
    BroadcastDim broadcast,
    WaitPolicy wait,
    PopPolicy pop,
    DataFormatReconfig reconfig) noexcept {
    return input(input(token, wait, pop, reconfig), broadcast);
}
template <dfb::AccessPattern ProducerAccessPattern, dfb::AccessPattern ConsumerAccessPattern>
constexpr OutputSpec output(
    DFBBindingToken<ProducerAccessPattern, ConsumerAccessPattern> token,
    ReservePolicy reserve,
    PushPolicy push,
    DataFormatReconfig reconfig,
    TileAddressing addressing,
    DestAccumulation dest_accumulation,
    L1Accumulation l1_accumulation,
    PackRelu relu) noexcept {
    OutputSpec spec = output(
        static_cast<uint32_t>(token), reserve, push, reconfig, addressing, dest_accumulation, l1_accumulation, relu);
    spec.producer_access_pattern = ProducerAccessPattern;
    spec.consumer_access_pattern = ConsumerAccessPattern;
    return spec;
}


namespace detail {

struct CopyTileConfig {
    using DstField = ConfigField<Dst, first_config_bit, Dst::D15>;
    using InputField = ConfigField<uint16_t, DstField::end, static_cast<uint16_t>(InputSpecConfig::storage_mask)>;

    uint32_t bits;

    constexpr CopyTileConfig(Dst dst, InputSpec input_spec) noexcept :
        bits(DstField::encode(dst) | InputField::encode(InputSpecConfig::encode(input_spec))) {}
    constexpr explicit CopyTileConfig(uint32_t encoded) noexcept : bits(encoded) {}

    constexpr Dst dst() const noexcept { return DstField::decode(bits); }
    constexpr InputSpec input_spec(uint32_t cb_id) const noexcept {
        return InputSpecConfig::decode(InputField::decode(bits), cb_id);
    }
};

struct PackTileConfig {
    using OutputField = ConfigField<uint16_t, first_config_bit, static_cast<uint16_t>(OutputSpecConfig::storage_mask)>;
    using DstField = ConfigField<Dst, OutputField::end, Dst::D15>;

    uint32_t bits;

    constexpr PackTileConfig(OutputSpec output_spec, Dst dst) noexcept :
        bits(OutputField::encode(OutputSpecConfig::encode(output_spec)) | DstField::encode(dst)) {}
    constexpr explicit PackTileConfig(uint32_t encoded) noexcept : bits(encoded) {}

    constexpr OutputSpec output_spec(uint32_t cb_id) const noexcept {
        return OutputSpecConfig::decode(OutputField::decode(bits), cb_id);
    }
    constexpr Dst dst() const noexcept { return DstField::decode(bits); }
};

struct BinaryFpuConfig {
    using OpField = ConfigField<BinaryFpuOp, first_config_bit, BinaryFpuOp::Mul>;
    using BroadcastField = ConfigField<BroadcastDim, OpField::end, BroadcastDim::Scalar>;
    using AInputField =
        ConfigField<uint16_t, BroadcastField::end, static_cast<uint16_t>(InputSpecConfig::storage_mask)>;
    using BInputField = ConfigField<uint16_t, AInputField::end, static_cast<uint16_t>(InputSpecConfig::storage_mask)>;
    using DstField = ConfigField<Dst, BInputField::end, Dst::D15>;
    using AccumulationField = ConfigField<DestAccumulation, DstField::end, DestAccumulation::WholeShape>;

    uint32_t bits;

    constexpr BinaryFpuConfig(
        BinaryFpuOp op, BroadcastDim bcast, InputSpec a, InputSpec b, Dst dst, DestAccumulation accumulation) noexcept :
        bits(
            OpField::encode(op) | BroadcastField::encode(bcast) | AInputField::encode(InputSpecConfig::encode(a)) |
            BInputField::encode(InputSpecConfig::encode(b)) | DstField::encode(dst) |
            AccumulationField::encode(accumulation)) {}
    constexpr explicit BinaryFpuConfig(uint32_t encoded) noexcept : bits(encoded) {}

    constexpr BinaryFpuOp op() const noexcept { return OpField::decode(bits); }
    constexpr BroadcastDim broadcast() const noexcept { return BroadcastField::decode(bits); }
    constexpr InputSpec a_input_spec(uint32_t cb_id) const noexcept {
        return InputSpecConfig::decode(AInputField::decode(bits), cb_id);
    }
    constexpr InputSpec b_input_spec(uint32_t cb_id) const noexcept {
        return InputSpecConfig::decode(BInputField::decode(bits), cb_id);
    }
    constexpr Dst dst() const noexcept { return DstField::decode(bits); }
    constexpr DestAccumulation accumulation() const noexcept { return AccumulationField::decode(bits); }
};

struct DestReuseBinaryConfig {
    using OpField = ConfigField<BinaryFpuOp, first_config_bit, BinaryFpuOp::Mul>;
    using ReuseField = ConfigField<DestReuseType, OpField::end, DestReuseType::DEST_TO_SRCB>;
    using InputField = ConfigField<uint16_t, ReuseField::end, static_cast<uint16_t>(InputSpecConfig::storage_mask)>;
    using DstField = ConfigField<Dst, InputField::end, Dst::D15>;

    uint32_t bits;

    constexpr DestReuseBinaryConfig(BinaryFpuOp op, DestReuseType reuse, InputSpec input_spec, Dst dst) noexcept :
        bits(
            OpField::encode(op) | ReuseField::encode(reuse) | InputField::encode(InputSpecConfig::encode(input_spec)) |
            DstField::encode(dst)) {}
    constexpr explicit DestReuseBinaryConfig(uint32_t encoded) noexcept : bits(encoded) {}

    constexpr BinaryFpuOp op() const noexcept { return OpField::decode(bits); }
    constexpr DestReuseType reuse() const noexcept { return ReuseField::decode(bits); }
    constexpr InputSpec input_spec(uint32_t cb_id) const noexcept {
        return InputSpecConfig::decode(InputField::decode(bits), cb_id);
    }
    constexpr Dst dst() const noexcept { return DstField::decode(bits); }
};

constexpr uint32_t copy_tile_config_bits(Dst dst, InputSpec input_spec) noexcept {
    return CopyTileConfig{dst, input_spec}.bits;
}

constexpr uint32_t pack_tile_config_bits(OutputSpec output_spec, Dst dst) noexcept {
    return PackTileConfig{output_spec, dst}.bits;
}

constexpr uint32_t binary_fpu_config_bits(
    BinaryFpuOp op, InputSpec a, BroadcastInputSpec b, Dst dst, DestAccumulation accumulation) noexcept {
    return BinaryFpuConfig{op, b.broadcast, a, b.input_spec, dst, accumulation}.bits;
}

constexpr uint32_t dest_reuse_binary_config_bits(
    BinaryFpuOp op, DestReuseType reuse, InputSpec input_spec, Dst dst) noexcept {
    return DestReuseBinaryConfig{op, reuse, input_spec, dst}.bits;
}

}  // namespace detail

// Internal sentinel + type-list wrapper + chain-shape trait declarations. These are
// implementation detail of the chain pipeline — no chain caller references them, so they
// live here rather than on the public chain.hpp surface.
inline constexpr uint32_t INVALID_DFB = 0xFFFFFFFFu;      // "no CB on this slot" (== NO_PREV_DFB); a real
                                                          // tt::CBIndex is 0..31, so 0xFFFFFFFF never aliases one.
inline constexpr uint32_t CONDITIONAL_DFB = 0xFFFFFFFEu;  // a runtime branch may leave either the old or a new
                                                          // format programmed; force the following element to
                                                          // re-establish its expected input-side format.

template <class... Es>
struct EltwiseChain;  // typed list of elements (defined below)

template <class Chain>
struct chain_has_duplicate_upfront_dfbs;
template <class Chain>
struct chain_pack_writes_collide;
template <class Chain>
struct chain_per_side_dfbs_consistent;
template <class Chain>
struct chain_math_mop_uniform;
template <class Chain>
struct chain_sfpu_inits_uniform;
template <class Chain>
struct chain_hoist_math_mop;
template <class Chain>
struct chain_hoist_sfpu;
template <class Chain>
struct chain_hoist_pack;

template <class Chain>
inline constexpr bool chain_has_duplicate_upfront_cbs_v = chain_has_duplicate_upfront_dfbs<Chain>::value;
template <class Chain>
inline constexpr bool chain_pack_writes_collide_v = chain_pack_writes_collide<Chain>::value;
template <class Chain>
inline constexpr bool chain_per_side_cbs_consistent_v = chain_per_side_dfbs_consistent<Chain>::value;
template <class Chain>
inline constexpr bool chain_math_mop_uniform_v = chain_math_mop_uniform<Chain>::value;
template <class Chain>
inline constexpr bool chain_sfpu_inits_uniform_v = chain_sfpu_inits_uniform<Chain>::value;
template <class Chain>
inline constexpr bool chain_hoist_math_mop_v = chain_hoist_math_mop<Chain>::value;
template <class Chain>
inline constexpr bool chain_hoist_sfpu_v = chain_hoist_sfpu<Chain>::value;
template <class Chain>
inline constexpr bool chain_hoist_pack_v = chain_hoist_pack<Chain>::value;

// =============================================================================
// Marker tag hierarchy (data direction → kind)
// =============================================================================
// Internal classification scaffolding — chain callers never name these. Concrete
// element types (declared on the .hpp surface) inherit the leaf tags; the chain
// pipeline + SFPU/FPU op-helper headers classify elements via the is_*_op_v
// predicates below.

/// Element reads ≥1 CB. Pure marker — concrete elements declare `dfb_a_id()` and
/// (if binary) `dfb_b_id()`. No stub defaults, so a missing accessor is a compile
/// error rather than a silently-wrong default CB id.
struct CbReaderTag {};
/// Element writes to a CB. Pure marker — concrete elements declare `pack_dfb_id()`.
/// No stub defaults.
struct CbWriterTag {};
/// Element neither reads nor writes a CB (DEST-internal). No CB-id stubs: the
/// chain pipeline SFINAE-detects `dfb_a_id()` / `dfb_b_id()` /
/// `pack_dfb_id()` on the element directly.
struct DestOnlyTag {};

/// DEST-only SFPU operation arity markers.  These are intentionally separate
/// from the data-direction tag: convenience wrappers need to distinguish the
/// DEST operands an operation consumes, while chain scheduling only needs to
/// know that the operation has no CB lifecycle.
struct UnaryOpTag : DestOnlyTag {};
struct BinaryOpTag : DestOnlyTag {};
struct TernaryOpTag : DestOnlyTag {};

/// Marker mixed into runtime-conditional wrappers. It is orthogonal to the element-kind
/// hierarchy so the wrapped element keeps its ordinary reader / DEST-only classification.
struct RuntimeConditionalTag {};

/// Marks a runtime-conditional sequence handled as one chain stage. Unlike a
/// single-element runtime wrapper, the sequence performs its own ordered walk
/// so one runtime decision guards every element in the selected branch.
struct RuntimeConditionalSequenceTag {};

/// Pure CB → DEST move (no compute).
struct CopyTileTag : CbReaderTag {};
/// 2 CBs → DEST FPU compute (add/sub/mul + bcast variants).
struct BinaryFpuTag : CbReaderTag {};
/// 1 CB + DEST → DEST FPU compute (op-specific reuse-dest tiles).
struct DestReuseBinaryTag : CbReaderTag {};
/// 1 CB → DEST row/col/scalar broadcast (unary_bcast).
struct UnaryBcastTag : CbReaderTag {};

/// DEST → CB store (pack_tile / pack_block).
struct PackTileTag : CbWriterTag {};

/// Constant → DEST (no CB read).
struct FillTileTag : DestOnlyTag {};
/// DEST-only element whose init seeds the shared hardware PRNG.
struct PrngSeedTag {};
/// RNG → DEST (no CB read).
struct RandTileTag : DestOnlyTag, PrngSeedTag {};

// Trait predicates — which predicate drives each chain decision:
//
//  Sweep / decision                                            | predicate
//  ------------------------------------------------------------|---------------------------
//  Duplicate upfront-CB check across all CB-consumers          | is_cb_reader_op_v
//  Output-CB collision / fan-out across all writers            | is_cb_writer_op_v
//  Hoist-safety "chain shape is CopyTile + 1 SFPU op"          | is_copy_tile_op_v
//  FPU-clash reinit                                            | is_binary_fpu_op_v ‖
//                                                              | is_dest_reuse_binary_op_v ‖
//                                                              | is_unary_bcast_op_v
//  Hoist exclusion: element issues a pack inside the loop      | is_pack_tile_op_v
//  No CB lifecycle to check — pure DEST internal               | is_dest_only_op_v
template <class T>
inline constexpr bool is_cb_reader_op_v = std::is_base_of_v<CbReaderTag, T>;
template <class T>
inline constexpr bool is_cb_writer_op_v = std::is_base_of_v<CbWriterTag, T>;
template <class T>
inline constexpr bool is_dest_only_op_v = std::is_base_of_v<DestOnlyTag, T>;
template <class T>
inline constexpr bool is_unary_op_v = std::is_base_of_v<UnaryOpTag, T>;
template <class T>
inline constexpr bool is_binary_op_v = std::is_base_of_v<BinaryOpTag, T>;
template <class T>
inline constexpr bool is_ternary_op_v = std::is_base_of_v<TernaryOpTag, T>;
template <class T>
inline constexpr bool is_copy_tile_op_v = std::is_base_of_v<CopyTileTag, T>;
template <class T>
inline constexpr bool is_binary_fpu_op_v = std::is_base_of_v<BinaryFpuTag, T>;
template <class T>
inline constexpr bool is_dest_reuse_binary_op_v = std::is_base_of_v<DestReuseBinaryTag, T>;
template <class T>
inline constexpr bool is_unary_bcast_op_v = std::is_base_of_v<UnaryBcastTag, T>;
template <class T>
inline constexpr bool is_pack_tile_op_v = std::is_base_of_v<PackTileTag, T>;
template <class T>
inline constexpr bool is_fill_tile_op_v = std::is_base_of_v<FillTileTag, T>;
template <class T>
inline constexpr bool is_rand_tile_op_v = std::is_base_of_v<RandTileTag, T>;
template <class T>
inline constexpr bool is_prng_seed_op_v = std::is_base_of_v<PrngSeedTag, T>;
template <class T>
inline constexpr bool is_runtime_conditional_op_v = std::is_base_of_v<RuntimeConditionalTag, T>;
template <class T>
inline constexpr bool is_runtime_conditional_sequence_op_v = std::is_base_of_v<RuntimeConditionalSequenceTag, T>;

struct DisabledChainElement;  // defined in optional.hpp — the inert compile-time-disabled Optional marker

/// Chain-element classification is exhaustive: every element must carry exactly one
/// data-direction kind tag (CB reader, CB writer, or DEST-only). The tag-less
/// `DisabledChainElement` is the one sanctioned exception. Anything else without a kind tag
/// would flow through every pipeline stage as an `UnselectedElement` no-op — a silently inert
/// chain position — so `eltwise_chain` rejects it up front instead.
template <class T>
inline constexpr bool is_classified_chain_element_v =
    (uint32_t{is_cb_reader_op_v<T>} + uint32_t{is_cb_writer_op_v<T>} + uint32_t{is_dest_only_op_v<T>}) == 1 ||
    std::is_same_v<T, DisabledChainElement>;
/// SFPU (DEST-internal, non-RNG, non-fill) element predicate. SFPU ops inherit
/// from `DestOnlyTag` via `UnaryOp` / `BinaryOp` / `TernaryOp`;
/// Fill / PRNG-seeding elements share the `DestOnlyTag` lineage but their init programs
/// fill state or the shared PRNG, not the SFPU MOP / ADDR_MOD_7 lane. The hoist gate counts distinct
/// SFPU init types — `is_sfpu_op_v` is the predicate.
template <class T>
inline constexpr bool is_sfpu_op_v = is_dest_only_op_v<T> && !is_fill_tile_op_v<T> && !is_prng_seed_op_v<T>;

/// FPU-kind (non-CopyTile, FPU-MOP-touching) element predicate. Groups
/// `BinaryFpu`, `DestReuseBinary`, `UnaryBcast` — each programs the FPU MOP /
/// ADDR_MOD_0..3 lane on init via the binary-op init path.
template <class T>
inline constexpr bool is_fpu_kind_op_v =
    is_binary_fpu_op_v<T> || is_dest_reuse_binary_op_v<T> || is_unary_bcast_op_v<T>;

/// MATH-MOP-touching element predicate. Groups every element whose init
/// programs the MATH MOP / ADDR_MOD_0..3 lane: `CopyTile` (via `copy_init`)
/// and the FPU-kind ops (`BinaryFpu`,
/// `DestReuseBinary`, `UnaryBcast`). The hoist gate requires all such
/// elements in a chain (including the CopyTile-versus-FPU init clash) to be
/// the same instantiated type — otherwise the boot-time fold leaves only the
/// last init's MOP programmed and earlier elements run with the wrong MOP.
template <class T>
inline constexpr bool is_math_mop_op_v = is_copy_tile_op_v<T> || is_fpu_kind_op_v<T>;

// =============================================================================
// tile_base_value — orthogonal tile-index offset extractor (impl helper)
// =============================================================================
/// Extract the offset value stored on an element. Returns 0 (compile-time-folded) when the
/// element's `Addressing` is `Direct`, so the `+base` term and the stored field vanish.
template <TileAddressing Addressing>
ALWI uint32_t tile_base_value([[maybe_unused]] uint32_t stored) noexcept {
    if constexpr (Addressing == TileAddressing::Direct) {
        return 0u;
    } else {
        return stored;
    }
}

// =============================================================================
// CRTP bases — UnaryOp / BinaryOp / TernaryOp
// =============================================================================
//
// Dispatch contract: the DEST-only op bases expose `void exec(uint32_t i, uint32_t slot_offset) const`
// and forward to a static `exec_impl(uint32_t slot_offset)` supplied by the derived op; runtime-param
// ops (Power, Hardtanh, …) override `exec` directly to capture instance state. (CB elements — CopyTile /
// BinaryFpu — define a wider exec: (i_flat, ht, wt, slot_offset) or the per-side form.) Defining
// neither is a compile error (no silent fallthrough).
//
//   template <Approx A = Approx::Exact, Approx F = Approx::Fast, Dst Slot = Dst::D0>
//   struct Exp : UnaryOp<Exp<A, Slot>, Slot> {
//       static void init()                        { exp_tile_init<A == Approx::Fast, F == Approx::Fast>(); }
//       static void exec_impl(uint32_t slot_off)  { exp_tile<A == Approx::Fast, F == Approx::Fast>(to_u32(Slot) +
//       slot_off); }
//   };

template <class Derived, Dst Slot>
struct UnaryOp : UnaryOpTag {
    static_assert(
        to_u32(Slot) < DEST_AUTO_LIMIT, "UnaryOp: DEST slot exceeds compile-time DEST capacity (DEST_AUTO_LIMIT)");

    static constexpr uint32_t max_dst() { return to_u32(Slot); }
    /// Per-lane DEST footprint. Used by chain to pick auto BlockSize.
    /// Default = `to_u32(Slot) + 1` (op writes only Slot). Override per-op when the
    /// op references more slots (e.g. Mask uses DataSlot AND DataSlot+1).
    static constexpr uint32_t lane_width = to_u32(Slot) + 1;

    /// Pipeline dispatch — forwards to `Derived::exec_impl(slot_offset)`. Override
    /// in derived to consume runtime payload (per-instance fields). `slot_offset`
    /// is added by the chain to shift DEST writes into lane `j` when `BlockSize > 1`;
    /// `BlockSize == 1` passes 0 (per-tile shape).
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const { Derived::exec_impl(slot_offset); }
};

template <class Derived, Dst In0, Dst In1, Dst Out>
struct BinaryOp : BinaryOpTag {
    static_assert(
        to_u32(In0) < DEST_AUTO_LIMIT && to_u32(In1) < DEST_AUTO_LIMIT && to_u32(Out) < DEST_AUTO_LIMIT,
        "BinaryOp: DEST slot exceeds compile-time DEST capacity (DEST_AUTO_LIMIT)");
    // NOTE: slot-distinctness is *not* enforced here. SFPU binary ops (AddBinary /
    // SubBinary / MulBinary / DivBinary) routinely operate in-place (Out == In0 or
    // Out == In1) and even `In0 == In1` is legal (e.g. squaring). The FPU binary
    // chain element (`BinaryFpu`) reads its inputs from CBs, not DEST slots, so it
    // also doesn't need In0 != In1. If a future op truly requires distinct DEST
    // slots, it should enforce that locally rather than at the CRTP base.

    static constexpr uint32_t max_dst() {
        uint32_t a = to_u32(In0), b = to_u32(In1), c = to_u32(Out);
        return a > b ? (a > c ? a : c) : (b > c ? b : c);
    }
    static constexpr uint32_t lane_width = max_dst() + 1;

    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const { Derived::exec_impl(slot_offset); }
};

template <class Derived, Dst In0, Dst In1, Dst In2, Dst Out>
struct TernaryOp : TernaryOpTag {
    static_assert(
        to_u32(In0) < DEST_AUTO_LIMIT && to_u32(In1) < DEST_AUTO_LIMIT && to_u32(In2) < DEST_AUTO_LIMIT &&
            to_u32(Out) < DEST_AUTO_LIMIT,
        "TernaryOp: DEST slot exceeds compile-time DEST capacity (DEST_AUTO_LIMIT)");
    // NOTE: slot-distinctness is *not* enforced here (mirrors BinaryOp). SFPU ternary
    // ops (where / lerp / addcmul / addcdiv) routinely write Out into one of the input
    // slots in-place — the kernel reads all three inputs before overwriting. If a
    // future op truly requires distinct DEST slots, enforce it locally rather than at
    // the CRTP base.

    static constexpr uint32_t lane_width = []() {
        uint32_t m = to_u32(In0);
        if (to_u32(In1) > m) {
            m = to_u32(In1);
        }
        if (to_u32(In2) > m) {
            m = to_u32(In2);
        }
        if (to_u32(Out) > m) {
            m = to_u32(Out);
        }
        return m + 1;
    }();

    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const { Derived::exec_impl(slot_offset); }
};

// =============================================================================
// Compile-time prev-CB tracking — drives the reconfig fold
// =============================================================================
//
// Each element exposes uniform static accessors for the CB it routes to each Side
// (SrcA / SrcB / Pack), letting the pipeline compute the most recent CB on each side
// before a given element. NO_PREV_DFB is the "doesn't touch this side" sentinel.

inline constexpr uint32_t NO_PREV_DFB = 0xFFFFFFFFu;

enum class Side : uint8_t { SrcA, SrcB, Pack };

namespace detail {

// =============================================================================
// A0. 2D tile-mapping helpers (InputTileMapping → tile index / upfront window)
//
// Compile-time-elided `idx` / `window` (defined below), inlined by every CB-reader's
// `exec` / `wait_upfront` — `if constexpr` collapses to one arithmetic op at run time.
// `TileBase` layers a runtime offset on top. Policy validation lives in
// `is_legal_input_policy_for_mapping`, next to the wait/pop allow-list.
// =============================================================================

template <InputTileMapping M, TileAddressing Addressing>
ALWI constexpr uint32_t idx(
    [[maybe_unused]] uint32_t flat_index,
    [[maybe_unused]] uint32_t row,
    [[maybe_unused]] uint32_t column,
    [[maybe_unused]] uint32_t row_stride) noexcept {
    if constexpr (M == InputTileMapping::Scalar) {
        return 0;
    } else if constexpr (M == InputTileMapping::Row) {
        return column;
    } else if constexpr (M == InputTileMapping::Col) {
        if constexpr (Addressing == TileAddressing::Strided) {
            return row * row_stride;
        } else {
            return row;
        }
    } else {
        static_assert(M == InputTileMapping::Block);
        if constexpr (Addressing == TileAddressing::Strided) {
            return row * row_stride + column;
        } else {
            return flat_index;
        }
    }
}

// PerTile + Col is a row-stream lifecycle rather than an Ht-tile staged window. Its front advances
// at row boundaries, so every access within the current row uses front index 0. Other Col policies
// retain ordinary absolute-row indexing.
template <InputTileMapping M, WaitPolicy Wait, PopPolicy Pop, TileAddressing Addressing>
ALWI constexpr uint32_t input_idx(uint32_t flat_index, uint32_t row, uint32_t column, uint32_t row_stride) noexcept {
    if constexpr (M == InputTileMapping::Col && Wait == WaitPolicy::PerTile && Pop == PopPolicy::PerTile) {
        return 0;
    } else {
        return idx<M, Addressing>(flat_index, row, column, row_stride);
    }
}

template <InputTileMapping M>
ALWI constexpr uint32_t window([[maybe_unused]] uint32_t Ht, [[maybe_unused]] uint32_t Wt) noexcept {
    if constexpr (M == InputTileMapping::Block) {
        return Ht * Wt;
    } else if constexpr (M == InputTileMapping::Row) {
        return Wt;
    } else if constexpr (M == InputTileMapping::Col) {
        return Ht;
    } else {
        return 1u;  // Scalar
    }
}

// =============================================================================
// B. Static cb-id / dst-slot extraction predicates per element
//
// Every CB-reader element exposes dfb_a_id() (primary CB) + a_input(). Binary readers also expose
// dfb_b_id() (secondary CB) + b_input(); unary readers omit them — the defaults below supply
// dfb_b = INVALID_DFB (0xFFFFFFFF, "no CB"; not 0, which is a real CB) and b_input = CallerManaged.
// (default impls below cover non-CB-reader elements.)
//
// Every CB-writer element must expose:
//   static constexpr uint32_t pack_dfb_id();
//   static constexpr Dst pack_dst_slot;
// (output addressing derives from the walk + TileAddressing, not a pack_output_index accessor.)
// =============================================================================

template <class T, class = void>
struct has_dfb_a : std::false_type {};
template <class T>
struct has_dfb_a<T, std::void_t<decltype(T::dfb_a_id())>> : std::true_type {};

template <class T, class = void>
struct has_dfb_b : std::false_type {};
template <class T>
struct has_dfb_b<T, std::void_t<decltype(T::dfb_b_id())>> : std::true_type {};

template <class T, class = void>
struct has_pack_dfb : std::false_type {};
template <class T>
struct has_pack_dfb<T, std::void_t<decltype(T::pack_dfb_id())>> : std::true_type {};

// Forward declarations — defined below (used by reader_pair_collide / writer_pair_collide
// earlier in the file's flow).
template <class E>
constexpr uint32_t dfb_a_of();
template <class E>
constexpr uint32_t dfb_b_of();
template <class E>
constexpr uint32_t pack_dfb_of();

// ChainTraits<Es...> — the one value-reflection aggregate for the whole chain (defined
// once below, after the per-element accessors it reads). Forward-declared here so the
// trait wrappers (chain_lane_width etc.) can name it.
template <class... Es>
struct ChainTraits;

// =============================================================================
// Per-Side prev-CB SFINAE probe
//
// `dfb_for_side<Side, E>` reads `E::reconfig_srca_dfb` / `_srcb_cb` / `_pack_cb`
// when present, returns `NO_PREV_DFB` otherwise. Elements that don't declare the
// accessors still participate in the fold transparently (treated as no-prev).
// =============================================================================

template <class E, class = void>
struct has_reconfig_srca : std::false_type {};
template <class E>
struct has_reconfig_srca<E, std::void_t<decltype(E::reconfig_srca_dfb)>> : std::true_type {};

template <class E, class = void>
struct has_reconfig_srcb : std::false_type {};
template <class E>
struct has_reconfig_srcb<E, std::void_t<decltype(E::reconfig_srcb_dfb)>> : std::true_type {};

template <class E, class = void>
struct has_reconfig_pack : std::false_type {};
template <class E>
struct has_reconfig_pack<E, std::void_t<decltype(E::reconfig_pack_dfb)>> : std::true_type {};

template <Side S, class E>
constexpr uint32_t dfb_for_side() {
    if constexpr (S == Side::SrcA) {
        if constexpr (has_reconfig_srca<E>::value) {
            return E::reconfig_srca_dfb;
        } else {
            return NO_PREV_DFB;
        }
    } else if constexpr (S == Side::SrcB) {
        if constexpr (has_reconfig_srcb<E>::value) {
            return E::reconfig_srcb_dfb;
        } else {
            return NO_PREV_DFB;
        }
    } else {  // Pack
        if constexpr (has_reconfig_pack<E>::value) {
            return E::reconfig_pack_dfb;
        } else {
            return NO_PREV_DFB;
        }
    }
}

// True iff NO element in the pack requests any srca / srcb / pack reconfig — i.e. every element's
// reconfig knob is None. Under InitReconfigOwner::Caller the chain emits zero reconfig, so a non-None knob
// is inert and lies about what the helper does; eltwise_chain uses this to forbid that, forcing the
// caller to declare None — which honestly reflects "the chain does no reconfig, I own the format."
template <class... Es>
constexpr bool chain_requests_no_reconfig() {
    return (
        (dfb_for_side<Side::SrcA, Es>() == NO_PREV_DFB && dfb_for_side<Side::SrcB, Es>() == NO_PREV_DFB &&
         dfb_for_side<Side::Pack, Es>() == NO_PREV_DFB) &&
        ...);
}

// Per-side prev-CB history, last opt-in pack CB, and heterogeneous-pack detection are
// single-sweep fields on `ChainTraits` (prev / last_pack_cb / pack_hetero), computed
// once from the reflected ElemDesc array.

}  // namespace detail

// =============================================================================
// 0. Operand streams — runtime state for driver-managed CB lifecycles
//
// Every CB-reader element's wait/pop hooks are a function of exactly one operand
// tuple (Cb, Policy, Mapping, Addressing, tile_base); every CB-writer's reserve/push
// hooks of one (Cb, Policy, Addressing, tile_base). Cb and the spec remain compile-time
// element metadata for planning/reconfig. The runtime half of each operand is the caller's
// `DataflowBuffer`, bound by reference when the element is constructed: the chain issues every
// wait/pop/reserve/push through that object and never constructs a DataflowBuffer of its own.
//
// Single-stream elements (CopyTile / DestReuseBinary / UnaryBcast) inherit the `InputStream<DataflowBufferType>`
// state (DataflowBufferType = the DataflowBuffer type their spec names); BinaryFpu holds two, one per input, and the
// driver handles its second input explicitly; PackTile inherits `OutputStream<DataflowBufferType>`.
//
// All policy gates below are a verbatim transcription of the per-element bodies —
// a wrong gate is a hang or a PCC failure, never benign.
// =============================================================================

namespace detail {

// Checks (under the watcher) that `buffer` is the buffer named by the element's spec. A
// compile-time check is not possible: GCC cannot prove a DataflowBuffer's id constant early enough
// for __builtin_constant_p under the kernels' LTO pipeline.
template <uint32_t Cb, class DataflowBufferType>
ALWI void check_bound_dataflow_buffer([[maybe_unused]] const DataflowBufferType& buffer) {
    ASSERT(buffer.get_id() == Cb);
}

// An element constructed without its DataflowBuffer(s) leading the arguments — `CopyTile<input(id)>{}`,
// `{id}`, `{base}`, or a temporary `{DataflowBuffer(id)}` — or with DataflowBuffers that are not the ones
// its specs name, selects the element's rejecting constructor template, which instantiates this from the
// caller's expression and fails with a message naming the fix, rather than an overload-resolution dump.
struct MissingDataflowBuffer {};

// Any DataflowBuffer lvalue: any pattern pair, const or not.
template <class T>
inline constexpr bool is_dataflow_buffer_lvalue_v =
    std::is_lvalue_reference_v<T> && ::is_dataflow_buffer_v<std::remove_cv_t<std::remove_reference_t<T>>>;

// The buffer an element binds: a non-const lvalue of exactly the DataflowBuffer type its spec names.
template <class Expected, class T>
inline constexpr bool is_bound_dataflow_buffer_v =
    std::is_lvalue_reference_v<T> && std::is_same_v<std::remove_reference_t<T>, Expected>;

template <std::size_t N, class... Args>
constexpr bool leading_dataflow_buffers() {
    if constexpr (sizeof...(Args) < N) {
        return false;
    } else {
        constexpr bool is_buffer[] = {is_dataflow_buffer_lvalue_v<Args>...};
        for (std::size_t i = 0; i < N; ++i) {
            if (!is_buffer[i]) {
                return false;
            }
        }
        return true;
    }
}

template <class Expected, class... Args, std::size_t... Is>
constexpr bool leading_bound_buffers_impl(std::index_sequence<Is...>) {
    return (is_bound_dataflow_buffer_v<std::tuple_element_t<Is, Expected>, std::tuple_element_t<Is, std::tuple<Args...>>> &&
            ...);
}

// True when the argument list starts with the element's DataflowBuffers: one non-const lvalue of each
// type in `Expected` (a std::tuple of the element's DataflowBuffer types, in spec order).
template <class Expected, class... Args>
constexpr bool leading_bound_buffers() {
    if constexpr (sizeof...(Args) < std::tuple_size_v<Expected>) {
        return false;
    } else {
        return leading_bound_buffers_impl<Expected, Args...>(std::make_index_sequence<std::tuple_size_v<Expected>>{});
    }
}

// True when the leading arguments are DataflowBuffer lvalues but not the ones the element binds: a buffer
// of another pattern pair (on Quasar, a spec built from a raw id paired with a token-built buffer, or the
// reverse) or a const buffer.
template <class Expected, class... Args>
constexpr bool leading_mismatched_buffers() {
    return leading_dataflow_buffers<std::tuple_size_v<Expected>, Args...>() &&
           !leading_bound_buffers<Expected, Args...>();
}

// True for an argument list the element's real constructors cannot accept because it does not start
// with the element's DataflowBuffer lvalues. A single argument of the element's own type is a copy or
// move and is never rejected.
template <class Self, class Expected, class... Args>
constexpr bool rejects_constructor_args() {
    if constexpr (sizeof...(Args) == 1 && (std::is_base_of_v<Self, std::decay_t<Args>> && ...)) {
        return false;
    } else {
        return !leading_bound_buffers<Expected, Args...>();
    }
}

// Instantiated by an element's rejecting constructor: `Self` is the element, `BoundBuffers` a std::tuple of
// the DataflowBuffer types its specs name (in spec order), `Args` the caller's constructor arguments.
template <class Self, class BoundBuffers, class... Args>
constexpr void require_bound_dataflow_buffers() {
    constexpr bool missing = rejects_constructor_args<Self, BoundBuffers, Args...>();
    constexpr bool mismatch = leading_mismatched_buffers<BoundBuffers, Args...>();
    static_assert(
        !mismatch,
        "eltwise_chain: this DataflowBuffer does not match the element's spec (its access patterns differ, or it is "
        "const): pass the DFBBindingToken to input()/output(), not its id, so the spec names the buffer that token "
        "deduces.");
    static_assert(
        mismatch || !missing,
        "eltwise_chain: chain elements take the DataflowBuffer of each input(...) / output(...) spec as "
        "leading constructor arguments, in spec order — e.g. CopyTile<input(dfb::in)>{in}, "
        "BinaryFpu<BinaryFpuOp::Add, input(dfb::a), input(dfb::b)>{a, b}, PackTile<output(dfb::out)>{out}.");
}

}  // namespace detail

template <class DataflowBufferType>
struct InputStream {
    DataflowBufferType* buffer;
    uint32_t tile_base = 0;
    uint32_t row_stride = 0;

    // Only for an element's rejecting default constructor (see require_bound_dataflow_buffers).
    constexpr explicit InputStream(detail::MissingDataflowBuffer) noexcept : buffer(nullptr) {}
    constexpr explicit InputStream(DataflowBufferType& dfb) noexcept : buffer(&dfb) {}
    constexpr InputStream(DataflowBufferType& dfb, uint32_t base) noexcept : buffer(&dfb), tile_base(base) {}
    constexpr InputStream(DataflowBufferType& dfb, StridedTileRange range) noexcept :
        buffer(&dfb), tile_base(range.base), row_stride(range.row_stride) {}
};

template <class DataflowBufferType>
struct OutputStream {
    DataflowBufferType* buffer;
    uint32_t tile_base = 0;
    uint32_t row_stride = 0;

    // Only for an element's rejecting default constructor (see require_bound_dataflow_buffers).
    constexpr explicit OutputStream(detail::MissingDataflowBuffer) noexcept : buffer(nullptr) {}
    constexpr explicit OutputStream(DataflowBufferType& dfb) noexcept : buffer(&dfb) {}
    constexpr OutputStream(DataflowBufferType& dfb, uint32_t base) noexcept : buffer(&dfb), tile_base(base) {}
    constexpr OutputStream(DataflowBufferType& dfb, StridedTileRange range) noexcept :
        buffer(&dfb), tile_base(range.base), row_stride(range.row_stride) {}
};

// =============================================================================
// 1. CopyTile chain element
// =============================================================================

template <uint32_t Cb, uint32_t ConfigBits, class DataflowBufferType>
struct detail::CopyTileImpl : InputStream<DataflowBufferType>, CopyTileTag {
    static constexpr CopyTileConfig Config{ConfigBits};
    static constexpr InputSpec Input = Config.input_spec(Cb);
    static constexpr Dst DstSlot = Config.dst();
    static constexpr WaitPolicy Wait = Input.wait;
    static constexpr PopPolicy Pop = Input.pop;
    static constexpr DataFormatReconfig Reconfig = Input.reconfig;
    static constexpr InputTileMapping Mapping = Input.mapping;
    static constexpr TileAddressing Addressing = Input.addressing;
    using Base = InputStream<DataflowBufferType>;
    using Base::tile_base;
    using Base::row_stride;

    // ---- compile-time validation ----
    static_assert(to_u32(DstSlot) < DEST_AUTO_LIMIT, "CopyTile: DEST slot exceeds DEST_AUTO_LIMIT");
    static_assert(
        is_legal_input_policy_for_mapping(Mapping, Wait, Pop),
        "CopyTile: input wait/pop pair is incompatible with input tile mapping");
    // TileAddressing::Offset requires (Upfront, AtEnd)-family / (None, None) lifecycle — iter-dependent
    // counts
    // ((PerTile, PerTile)/(PerBlockSize, PerBlockSize)/Cumulative/Held{Stream,Cumulative}/(None, PerTile))
    // can't compose with runtime base offsets. Caller must size CB to base+window.
    static_assert(
        Addressing == TileAddressing::Direct || is_legal_input_policy_with_base(Wait, Pop),
        "CopyTile: TileAddressing::Offset requires an upfront, deferred-pop, or caller-managed input pair");
    static_assert(
        Addressing != TileAddressing::Strided || ((Wait == WaitPolicy::None) && (Pop == PopPolicy::None)),
        "CopyTile: TileAddressing::Strided requires caller-managed (None, None) input policies");

    static constexpr uint32_t dfb = Cb;
    static constexpr uint32_t dfb_a_id() { return Cb; }
    // CopyTile reads one CB front (srcA via dfb_a_id); srcB is absent.
    static constexpr InputSpec a_input() { return Input; }

    // Prev-CB fold: CopyTile loads CbA only. srcb/pack sides are absent -> dfb_for_side
    // defaults them to NO_PREV_DFB.
    static constexpr uint32_t reconfig_srca_dfb = (Reconfig == DataFormatReconfig::Enabled) ? Cb : NO_PREV_DFB;

    // The DataflowBuffer(s) this element binds, in spec order.
    using BoundBuffers = std::tuple<DataflowBufferType>;
    template <class... Args, std::enable_if_t<rejects_constructor_args<CopyTileImpl, BoundBuffers, Args...>(), int> = 0>
    CopyTileImpl(Args&&...) noexcept : Base(MissingDataflowBuffer{}) {
        require_bound_dataflow_buffers<CopyTileImpl, BoundBuffers, Args...>();
    }
    ALWI explicit CopyTileImpl(DataflowBufferType& in) noexcept : Base(in) { check_bound_dataflow_buffer<Cb>(in); }
    ALWI CopyTileImpl(DataflowBufferType& in, uint32_t base) noexcept : Base(in, base) {
        check_bound_dataflow_buffer<Cb>(in);
    }
    ALWI CopyTileImpl(DataflowBufferType& in, StridedTileRange range) noexcept : Base(in, range) {
        check_bound_dataflow_buffer<Cb>(in);
    }

    // On Quasar with UnpackToDestEn, copy_tile sends an operand straight to Dest when operand_fits_unpack_to_dest
    // (llk_operands.h) says it fits, and that copy needs a loan from MATH, or math reads Dest before the unpack
    // lands. The unpack dst-format table is generated for the UNPACK and MATH TRISCs only; the loan does nothing on
    // PACK.
    static constexpr bool unpacks_to_dest =
#if defined(ARCH_QUASAR) && (defined(TRISC_UNPACK) || defined(TRISC_MATH))
        UnpackToDestEn && operand_fits_unpack_to_dest(Cb);
#else
        false;
#endif

    // ---- chain pipeline hooks ----
    static ALWI void init() { copy_init(Cb); }

    ALWI void exec(uint32_t i_flat, uint32_t ht, uint32_t wt, uint32_t slot_offset) const {
        const uint32_t in_idx = tile_base_value<Addressing>(tile_base) +
                                detail::input_idx<Mapping, Wait, Pop, Addressing>(i_flat, ht, wt, row_stride);
        if constexpr (unpacks_to_dest) {
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        }
        copy_tile(Cb, in_idx, to_u32(DstSlot) + slot_offset);
        if constexpr (unpacks_to_dest) {
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        }
    }

    static constexpr uint32_t lane_width = to_u32(DstSlot) + 1;

    // The chain driver emits wait/pop operations from the metadata above and the
    // runtime `tile_base` inherited from InputStream.
};

// =============================================================================
// 2. PackTile chain element
// =============================================================================

template <uint32_t Cb, uint32_t ConfigBits, class DataflowBufferType>
struct detail::PackTileImpl : OutputStream<DataflowBufferType>, PackTileTag {
    static constexpr PackTileConfig Config{ConfigBits};
    static constexpr OutputSpec Output = Config.output_spec(Cb);
    static constexpr ReservePolicy Reserve = Output.reserve;
    static constexpr PushPolicy Push = Output.push;
    static constexpr DataFormatReconfig Reconfig = Output.reconfig;
    static constexpr PackRelu Relu = Output.relu;
    static constexpr L1Accumulation L1AccumulationMode = Output.l1_accumulation;
    static constexpr DestAccumulation DestAccumulationMode = Output.dest_accumulation;
    static constexpr Dst DstSlot = Config.dst();
    static constexpr TileAddressing Addressing = Output.addressing;
    using Base = OutputStream<DataflowBufferType>;
    using Base::tile_base;
    using Base::row_stride;
    // Walk vs pinned output addressing is derived from reserve policy: upfront-reserve
    // policies and caller-pre-reserved windows write distinct tiles; front-advancing policies stay pinned.
    // `walk` emits `base + i_flat`, and out-of-order pack adds that to `fifo_wr_ptr` — the start of the
    // window that is currently open. So it is only correct for policies that never push mid-walk, leaving
    // the window start fixed for the whole shape. Front-advancing policies (PerOuter above all) push per
    // outer iteration, so the window start already carries the row while the shape-global `i_flat` would
    // add it a second time; they stay pinned and let the packer's own in-window counter address the tile.
    static constexpr bool walk =
        L1AccumulationMode == L1Accumulation::Disabled &&
        (Reserve == ReservePolicy::Upfront || Reserve == ReservePolicy::None);

    static_assert(to_u32(DstSlot) < DEST_AUTO_LIMIT, "PackTile: DEST slot exceeds DEST_AUTO_LIMIT");
    static_assert(is_legal_output_policy(Reserve, Push), "PackTile: output reserve/push policy pair is invalid");
    static_assert(
        L1AccumulationMode == L1Accumulation::Disabled ||
            ((Reserve == ReservePolicy::OneUpfront) && (Push == PushPolicy::OneAtEnd)) ||
            ((Reserve == ReservePolicy::None) && (Push == PushPolicy::None)),
        "PackTile: L1 accumulation requires (OneUpfront, OneAtEnd) or caller-managed (None, None)");
    static_assert(
        !((Reserve == ReservePolicy::OneUpfront) && (Push == PushPolicy::OneAtEnd)) ||
            L1AccumulationMode != L1Accumulation::Disabled || DestAccumulationMode == DestAccumulation::WholeShape,
        "PackTile: (OneUpfront, OneAtEnd) requires L1 or whole-shape DEST accumulation");
    static_assert(
        DestAccumulationMode == DestAccumulation::Disabled ||
            ((DestAccumulationMode == DestAccumulation::PerRow) && (Reserve == ReservePolicy::PerOuter) &&
             (Push == PushPolicy::PerOuter)) ||
            ((DestAccumulationMode == DestAccumulation::WholeShape) && (Reserve == ReservePolicy::OneUpfront) &&
             (Push == PushPolicy::OneAtEnd)) ||
            ((Reserve == ReservePolicy::None) && (Push == PushPolicy::None)),
        "PackTile: PerRow DEST accumulation requires (PerOuter, PerOuter); WholeShape requires "
        "(OneUpfront, OneAtEnd); caller-managed uses (None, None)");
    static_assert(
        !((Reserve == ReservePolicy::PerOuter) && (Push == PushPolicy::PerOuter)) ||
            DestAccumulationMode != DestAccumulation::WholeShape,
        "PackTile: whole-shape DEST accumulation cannot use the per-outer output lifecycle");
    static_assert(
        L1AccumulationMode == L1Accumulation::Disabled || DestAccumulationMode == DestAccumulation::Disabled,
        "PackTile: L1 and DEST accumulation cannot be combined");
    static_assert(
        L1AccumulationMode == L1Accumulation::Disabled || Relu == PackRelu::Disabled,
        "PackTile: pack ReLU cannot be combined with L1 accumulation");
    // TileBase != None on pack side requires caller-managed-style lifecycle on the
    // output CB (caller pre-reserved a window large enough for base + kind window).
    // (PerTile, PerTile) / (PerBlockSize, PerBlockSize) reserve+push counts can't be inflated by a runtime base
    // without per-iter bookkeeping the chain doesn't own.
    static_assert(
        Addressing == TileAddressing::Direct || is_legal_output_policy_with_base(Reserve, Push),
        "PackTile: TileAddressing::Offset requires upfront, push-at-end, or caller-managed output policies");
    static_assert(
        Addressing != TileAddressing::Strided || ((Reserve == ReservePolicy::None) && (Push == PushPolicy::None)),
        "PackTile: TileAddressing::Strided requires caller-managed (None, None) output policies");

    static constexpr uint32_t dfb = Cb;
    static constexpr uint32_t pack_dfb_id() { return Cb; }
    static constexpr Dst pack_dst_slot = DstSlot;
    static constexpr bool uses_l1_accumulation = L1AccumulationMode != L1Accumulation::Disabled;
    static constexpr bool seeds_l1_accumulation = L1AccumulationMode == L1Accumulation::Enabled;
    static constexpr bool manages_l1_accumulation_lifecycle =
        ((Reserve == ReservePolicy::OneUpfront) && (Push == PushPolicy::OneAtEnd));
    static constexpr bool uses_dest_accumulation_lifecycle = DestAccumulationMode != DestAccumulation::Disabled;
    static constexpr bool manages_dest_accumulation_lifecycle =
        (DestAccumulationMode == DestAccumulation::PerRow && (Reserve == ReservePolicy::PerOuter) &&
         (Push == PushPolicy::PerOuter)) ||
        (DestAccumulationMode == DestAccumulation::WholeShape && (Reserve == ReservePolicy::OneUpfront) &&
         (Push == PushPolicy::OneAtEnd));
    static constexpr bool uses_pack_relu = Relu != PackRelu::Disabled;
    static constexpr bool uses_per_block_pack =
        ((Reserve == ReservePolicy::PerBlockSize) && (Push == PushPolicy::PerBlockSize));
    // `walk` (walk vs pinned output addressing) is derived from output policy pair above.

    // Prev-CB fold: PackTile writes pack-side; mark Cb under reconfig only when
    // the user opted into pack reconfig (Output). Otherwise no pack reconfig is
    // emitted — fold keeps prior pack target.
    // srca/srcb absent -> dfb_for_side defaults them to NO_PREV_DFB; PackTile programs pack only.
    static constexpr uint32_t reconfig_pack_dfb = (Reconfig == DataFormatReconfig::Enabled) ? Cb : NO_PREV_DFB;

    // The DataflowBuffer(s) this element binds, in spec order.
    using BoundBuffers = std::tuple<DataflowBufferType>;
    template <class... Args, std::enable_if_t<rejects_constructor_args<PackTileImpl, BoundBuffers, Args...>(), int> = 0>
    PackTileImpl(Args&&...) noexcept : Base(MissingDataflowBuffer{}) {
        require_bound_dataflow_buffers<PackTileImpl, BoundBuffers, Args...>();
    }
    ALWI explicit PackTileImpl(DataflowBufferType& out) noexcept : Base(out) { check_bound_dataflow_buffer<Cb>(out); }
    ALWI PackTileImpl(DataflowBufferType& out, uint32_t base) noexcept : Base(out, base) {
        check_bound_dataflow_buffer<Cb>(out);
    }
    ALWI PackTileImpl(DataflowBufferType& out, StridedTileRange range) noexcept : Base(out, range) {
        check_bound_dataflow_buffer<Cb>(out);
    }

    static ALWI void configure_relu() {
        if constexpr (Relu == PackRelu::Zero) {
            pack_relu_config(ReluConfig::zero());
        } else {
            pack_relu_config(ReluConfig::none());
        }
    }

    // Pack exec — walk the reserved output window (base + i_flat) for the upfront-reserve outputs
    // (Bulk / ReserveAllPushPerTile / ReserveAllPushPerBlockSize) and ReserveNonePushEnd's caller-pre-reserved
    // window, or stay pinned at base for the front-advancing policies (Streaming / PerBlockSize) whose CB front
    // already advanced. TileAddressing adds base.
    //
    // OOO gating: the LLK's sequential pack path (out_of_order_output=false) derives its write
    // address from an internal running `fifo_wr_tile_ptr` and IGNORES `out_idx` entirely. That is
    // correct only when the intended index coincides with the sequential counter — i.e. when there
    // is no base offset (walk: 0,1,2,…; pinned: 0). The moment `Addressing == Offset`, `out_idx` carries a
    // non-coincident base that the sequential path would silently drop (data lands at index 0, not
    // base). L1 accumulation also has to stay pinned to one output tile. Both cases use
    // `pack_tile<true>`, which honors `out_idx`
    // (addr = fifo_wr_ptr + page_size*out_idx - 1) without advancing the internal counter — exactly
    // matching the explicit tile index we pass each iteration. Direct keeps the proven
    // sequential path with zero behavior change.
    ALWI void exec(uint32_t i_flat, uint32_t ht, uint32_t wt, uint32_t slot_offset) const {
        const uint32_t base = tile_base_value<Addressing>(tile_base);
        uint32_t out_idx;
        if constexpr (Addressing == TileAddressing::Strided) {
            out_idx = base + detail::idx<InputTileMapping::Block, TileAddressing::Strided>(i_flat, ht, wt, row_stride);
        } else {
            out_idx = walk ? (base + i_flat) : base;
        }
        pack_tile<
            /*out_of_order_output=*/Addressing != TileAddressing::Direct || L1AccumulationMode != L1Accumulation::Disabled>(
            to_u32(DstSlot) + slot_offset, Cb, out_idx);
    }

    static constexpr uint32_t lane_width = to_u32(DstSlot) + 1;

    // The chain driver emits reserve/push operations from the metadata above and the
    // runtime `tile_base` inherited from OutputStream.
};

// =============================================================================
// 3. BinaryFpu chain element
// =============================================================================

template <uint32_t CbA, uint32_t CbB, uint32_t ConfigBits, class DataflowBufferA, class DataflowBufferB>
struct detail::BinaryFpuImpl : BinaryFpuTag {
    static constexpr BinaryFpuConfig Config{ConfigBits};
    static constexpr InputSpec AInput = Config.a_input_spec(CbA);
    static constexpr InputSpec BInput = Config.b_input_spec(CbB);
    static constexpr BinaryFpuOp Op = Config.op();
    static constexpr BroadcastDim Bcast = Config.broadcast();
    static constexpr DestAccumulation Accumulation = Config.accumulation();
    static constexpr WaitPolicy AWait = AInput.wait;
    static constexpr PopPolicy APop = AInput.pop;
    static constexpr WaitPolicy BWait = BInput.wait;
    static constexpr PopPolicy BPop = BInput.pop;
    static constexpr Dst DstSlot = Config.dst();
    static constexpr InputTileMapping AMapping = AInput.mapping;
    static constexpr InputTileMapping BMapping = BInput.mapping;
    static constexpr TileAddressing AddressingA = AInput.addressing;
    static constexpr TileAddressing AddressingB = BInput.addressing;
    static_assert(to_u32(DstSlot) < DEST_AUTO_LIMIT, "BinaryFpu: DEST slot exceeds DEST_AUTO_LIMIT");
    static_assert(
        Accumulation == DestAccumulation::Disabled || DstSlot == Dst::D0,
        "BinaryFpu: DEST accumulation requires Dst::D0");
    static_assert(
        is_legal_input_policy_for_mapping(AMapping, AWait, APop),
        "BinaryFpu: A input wait/pop pair is incompatible with A input tile mapping");
    static_assert(
        is_legal_input_policy_for_mapping(BMapping, BWait, BPop),
        "BinaryFpu: B input wait/pop pair is incompatible with B input tile mapping");
    // same_dfb dedup safety: when CbA == CbB the B-side wait/pop is skipped. Matching
    // indices ensure both sides walk the same shared-CB range; matching lifecycles ensure
    // the retained A-side wait/pop schedule also satisfies B.
    static_assert(
        (CbA != CbB) || AMapping == BMapping,
        "BinaryFpu: when CbA == CbB, AMapping and BMapping must match "
        "(B-side wait/pop is deduped — asymmetric indices would under-wait).");
    static_assert(
        (CbA != CbB) || (AWait == BWait && APop == BPop),
        "BinaryFpu: when CbA == CbB, AInput and BInput must use the same wait/pop policies "
        "(B-side wait/pop is deduped).");
    // Per-operand TileBase lifecycle compatibility — (PerTile, PerTile)/(PerBlockSize, PerBlockSize)/Cumulative
    // can't compose with runtime base offsets (iter-dependent wait/pop counts).
    static_assert(
        AddressingA == TileAddressing::Direct || is_legal_input_policy_with_base(AWait, APop),
        "BinaryFpu: AddressingA Offset requires upfront, deferred-pop, or caller-managed A policies");
    static_assert(
        AddressingB == TileAddressing::Direct || is_legal_input_policy_with_base(BWait, BPop),
        "BinaryFpu: AddressingB Offset requires upfront, deferred-pop, or caller-managed B policies");
    static_assert(
        AddressingA != TileAddressing::Strided || ((AWait == WaitPolicy::None) && (APop == PopPolicy::None)),
        "BinaryFpu: strided A input requires caller-managed (None, None) policies");
    static_assert(
        AddressingB != TileAddressing::Strided || ((BWait == WaitPolicy::None) && (BPop == PopPolicy::None)),
        "BinaryFpu: strided B input requires caller-managed (None, None) policies");
    // Per-block streaming uses chunk-local CB front. When the two sides use
    // DIFFERENT regimes (one per-block → chunk-local index `j`; the other upfront /
    // caller-managed → absolute index `base_tile + j`), the chain dispatcher
    // resolves them separately via the 3-arg exec / exec overloads gated by
    // `needs_per_side_idx`. Same-regime hits the 2-arg fast path.

    static constexpr uint32_t dfb_a_id() { return CbA; }
    static constexpr uint32_t dfb_b_id() { return CbB; }
    static constexpr InputSpec a_input() { return AInput; }
    static constexpr InputSpec b_input() { return BInput; }
    static constexpr bool same_dfb = (CbA == CbB);
    static constexpr bool uses_dest_accumulation = (Accumulation != DestAccumulation::Disabled);
    static constexpr Dst accumulated_dst_slot = DstSlot;

    // Per-side local-vs-absolute index resolution. When the two operands declare
    // DIFFERENT regimes (A=PerBlock + B=Upfront, or vice versa), the chain calls
    // the 3-arg exec / exec overload and passes both indices; each side picks.
    // Same-regime falls through to the 2-arg forwarder.
    static constexpr bool a_uses_local_idx = ((AWait == WaitPolicy::PerBlockSize) && (APop == PopPolicy::PerBlockSize));
    static constexpr bool b_uses_local_idx = ((BWait == WaitPolicy::PerBlockSize) && (BPop == PopPolicy::PerBlockSize));
    static constexpr bool needs_per_side_idx = (a_uses_local_idx != b_uses_local_idx);

    // Prev-CB fold: BinaryFpu touches srca (CbA) and srcb (CbB) only. Pack-side
    // reconfig is owned by the downstream PackTile element.
    // — BinaryFpu writes to DEST, not to a CB, so it has no pack-side responsibility.
    //
    // Per-side selection (Input / SrcA / SrcB) lets the caller opt into a single-side
    // fold when the other side is already programmed (by a previous chain element on
    // the same side, or by external init).
    static constexpr uint32_t reconfig_srca_dfb = (AInput.reconfig == DataFormatReconfig::Enabled) ? CbA : NO_PREV_DFB;
    static constexpr uint32_t reconfig_srcb_dfb = (BInput.reconfig == DataFormatReconfig::Enabled) ? CbB : NO_PREV_DFB;
    // pack side absent -> dfb_for_side defaults to NO_PREV_DFB (downstream PackTile owns pack).

    InputStream<DataflowBufferA> a;
    InputStream<DataflowBufferB> b;

    // Leading arguments: the DataflowBuffers of AInput and BInput, in that order (pass the same
    // object twice when both specs name one buffer). Optional per-side tile bases follow.
    // The DataflowBuffer(s) this element binds, in spec order.
    using BoundBuffers = std::tuple<DataflowBufferA, DataflowBufferB>;
    template <class... Args, std::enable_if_t<rejects_constructor_args<BinaryFpuImpl, BoundBuffers, Args...>(), int> = 0>
    BinaryFpuImpl(Args&&...) noexcept : a(MissingDataflowBuffer{}), b(MissingDataflowBuffer{}) {
        require_bound_dataflow_buffers<BinaryFpuImpl, BoundBuffers, Args...>();
    }
    ALWI BinaryFpuImpl(DataflowBufferA& in_a, DataflowBufferB& in_b) noexcept : a(in_a), b(in_b) {
        check_bound(in_a, in_b);
    }
    ALWI BinaryFpuImpl(DataflowBufferA& in_a, DataflowBufferB& in_b, uint32_t base_a, uint32_t base_b) noexcept :
        a(in_a, base_a), b(in_b, base_b) {
        check_bound(in_a, in_b);
    }
    ALWI BinaryFpuImpl(DataflowBufferA& in_a, DataflowBufferB& in_b, uint32_t base_a) noexcept :
        a(in_a, base_a), b(in_b) {
        check_bound(in_a, in_b);
    }
    ALWI BinaryFpuImpl(
        DataflowBufferA& in_a, DataflowBufferB& in_b, StridedTileRange range_a, StridedTileRange range_b) noexcept :
        a(in_a, range_a), b(in_b, range_b) {
        check_bound(in_a, in_b);
    }
    ALWI BinaryFpuImpl(DataflowBufferA& in_a, DataflowBufferB& in_b, StridedTileRange range_a, uint32_t base_b) noexcept :
        a(in_a, range_a), b(in_b, base_b) {
        check_bound(in_a, in_b);
    }
    ALWI BinaryFpuImpl(DataflowBufferA& in_a, DataflowBufferB& in_b, uint32_t base_a, StridedTileRange range_b) noexcept :
        a(in_a, base_a), b(in_b, range_b) {
        check_bound(in_a, in_b);
    }
    ALWI BinaryFpuImpl(DataflowBufferA& in_a, DataflowBufferB& in_b, StridedTileRange range_a) noexcept :
        a(in_a, range_a), b(in_b) {
        check_bound(in_a, in_b);
    }

    static ALWI void check_bound(const DataflowBufferA& in_a, const DataflowBufferB& in_b) {
        check_bound_dataflow_buffer<CbA>(in_a);
        check_bound_dataflow_buffer<CbB>(in_b);
    }

    // Lifecycle fan-out lives in the chain driver. When same_dfb, it emits one
    // physical wait/pop and uses max(base_a, base_b) for the shared window.

    // ---- init / reconfig ----
    // srca / srcb / pack reconfig are fold-driven (compile-time-elided
    // when prev_*_cb == cur_*_cb). init() programs only the per-op LLK shape.
    static ALWI void init() {
        // Op-specific init.
        if constexpr (Bcast == BroadcastDim::None) {
            constexpr bool acc_to_dest = Accumulation != DestAccumulation::Disabled;
            if constexpr (Op == BinaryFpuOp::Add) {
                add_init(CbA, CbB, acc_to_dest);
            } else if constexpr (Op == BinaryFpuOp::Sub) {
                sub_init(CbA, CbB, acc_to_dest);
            } else {
                mul_init(CbA, CbB, static_cast<uint32_t>(acc_to_dest), __builtin_LINE());
            }
        } else {
            // Use the per-op {op}_bcast_{dim}_init form from bcast.h (math init + unpack init only,
            // no hw_configure / pack_dest_init / sync_init — the full init is undefined
            // mid-MAIN). The operand form reads the actual tensor shape from CB metadata via
            // get_operand_tensor_shape, matching `add_bcast_rows_init` /
            // `sub_bcast_cols_init` etc. exactly.
            constexpr auto bt = static_cast<ckernel::BroadcastType>(static_cast<uint8_t>(Bcast));
            constexpr auto et = (Op == BinaryFpuOp::Add)   ? ckernel::EltwiseBinaryType::ELWADD
                                : (Op == BinaryFpuOp::Sub) ? ckernel::EltwiseBinaryType::ELWSUB
                                                           : ckernel::EltwiseBinaryType::ELWMUL;
            if constexpr (Op == BinaryFpuOp::Mul) {
                MATH((llk_math_eltwise_binary_init<et, bt, MATH_FIDELITY>(
                    CbA, CbB, Accumulation != DestAccumulation::Disabled)));
            } else {
                MATH((llk_math_eltwise_binary_init<et, bt, MathFidelity::LoFi>(
                    CbA, CbB, Accumulation != DestAccumulation::Disabled)));
            }
            UNPACK((llk_unpack_AB_init<bt>(CbA, CbB)));
        }
    }

    // Per-side tile mapping. AMapping drives a_idx, BMapping drives b_idx. The canonical
    // bcast walk is A=Block (walks the tile range) + B=Scalar (pins the
    // scaler/vector operand at tile 0). AddressingA / AddressingB add a runtime or
    // compile-time base offset to the per-iter index. The 3-arg overload accepts a
    // chunk-local index (`i_local`) and an absolute index (`i_abs`); each side
    // picks via `a_uses_local_idx` / `b_uses_local_idx`. The 2-arg overload is
    // the same-regime fast path and forwards with i_local == i_abs.
    static constexpr uint32_t lane_width = to_u32(DstSlot) + 1;

    // 2D variants — per-side index + window. 3-arg form takes both chunk-local
    // (`i_local`) and absolute (`i_abs`) flat indices; each side picks via the
    // per-side traits. `ht` is unchanged (always absolute row); `wt_local` /
    // `wt_abs` cover the per-side column index when needed. Same-regime fast
    // path forwards through the 2-arg overload.
    ALWI void exec(
        uint32_t i_flat_local,
        uint32_t i_flat_abs,
        uint32_t ht,
        uint32_t wt_local,
        uint32_t wt_abs,
        uint32_t slot_offset) const {
        const uint32_t a_flat = a_uses_local_idx ? i_flat_local : i_flat_abs;
        const uint32_t b_flat = b_uses_local_idx ? i_flat_local : i_flat_abs;
        const uint32_t a_wt = a_uses_local_idx ? wt_local : wt_abs;
        const uint32_t b_wt = b_uses_local_idx ? wt_local : wt_abs;
        const uint32_t a_idx = tile_base_value<AddressingA>(a.tile_base) +
                               detail::input_idx<AMapping, AWait, APop, AddressingA>(a_flat, ht, a_wt, a.row_stride);
        const uint32_t b_idx = tile_base_value<AddressingB>(b.tile_base) +
                               detail::input_idx<BMapping, BWait, BPop, AddressingB>(b_flat, ht, b_wt, b.row_stride);
        const uint32_t dst =
            Accumulation != DestAccumulation::Disabled ? to_u32(DstSlot) : to_u32(DstSlot) + slot_offset;
        if constexpr (Bcast == BroadcastDim::None) {
            if constexpr (Op == BinaryFpuOp::Add) {
                add_tiles(CbA, CbB, a_idx, b_idx, dst);
            } else if constexpr (Op == BinaryFpuOp::Sub) {
                sub_tiles(CbA, CbB, a_idx, b_idx, dst);
            } else {
                mul_tiles(CbA, CbB, a_idx, b_idx, dst);
            }
        } else {
            constexpr auto bt = static_cast<ckernel::BroadcastType>(static_cast<uint8_t>(Bcast));
            if constexpr (Op == BinaryFpuOp::Add) {
                add_tiles_bcast<bt>(CbA, CbB, a_idx, b_idx, dst);
            } else if constexpr (Op == BinaryFpuOp::Sub) {
                sub_tiles_bcast<bt>(CbA, CbB, a_idx, b_idx, dst);
            } else {
                mul_tiles_bcast<bt>(CbA, CbB, a_idx, b_idx, dst);
            }
        }
    }

    ALWI void exec(uint32_t i_flat, uint32_t ht, uint32_t wt, uint32_t slot_offset) const {
        exec(i_flat, i_flat, ht, wt, wt, slot_offset);
    }
};

// =============================================================================
// 5. DestReuseBinary chain element
// =============================================================================

template <uint32_t Cb, uint32_t ConfigBits, class DataflowBufferType>
struct detail::DestReuseBinaryImpl : InputStream<DataflowBufferType>, DestReuseBinaryTag {
    static constexpr DestReuseBinaryConfig Config{ConfigBits};
    static constexpr BinaryFpuOp Op = Config.op();
    static constexpr DestReuseType ReuseType = Config.reuse();
    static constexpr InputSpec InputConfig = Config.input_spec(Cb);
    static constexpr Dst DstSlot = Config.dst();
    static constexpr WaitPolicy Wait = InputConfig.wait;
    static constexpr PopPolicy Pop = InputConfig.pop;
    static constexpr InputTileMapping Mapping = InputConfig.mapping;
    static constexpr TileAddressing Addressing = InputConfig.addressing;
    using Base = InputStream<DataflowBufferType>;
    using Base::tile_base;
    using Base::row_stride;

    static_assert(to_u32(DstSlot) < DEST_AUTO_LIMIT, "DestReuseBinary: DEST slot exceeds DEST_AUTO_LIMIT");
    static_assert(
        is_legal_input_policy_for_mapping(Mapping, Wait, Pop),
        "DestReuseBinary: input wait/pop pair is incompatible with input tile mapping");
    static_assert(
        Addressing == TileAddressing::Direct || is_legal_input_policy_with_base(Wait, Pop),
        "DestReuseBinary: TileAddressing::Offset requires upfront, deferred-pop, or caller-managed input policies");
    static_assert(
        Addressing != TileAddressing::Strided || ((Wait == WaitPolicy::None) && (Pop == PopPolicy::None)),
        "DestReuseBinary: TileAddressing::Strided requires caller-managed (None, None) input policies");

    // The one CB feeds the src that DEST is NOT routed to: DEST_TO_SRCB -> CB on srcA (dfb_a),
    // DEST_TO_SRCA -> CB on srcB (dfb_b). The other side is the DEST register, not a CB (INVALID_DFB).
    static constexpr uint32_t dfb = Cb;
    static constexpr uint32_t dfb_a_id() { return (ReuseType == DestReuseType::DEST_TO_SRCB) ? Cb : INVALID_DFB; }
    static constexpr uint32_t dfb_b_id() { return (ReuseType == DestReuseType::DEST_TO_SRCA) ? Cb : INVALID_DFB; }
    static constexpr InputSpec a_input() {
        if constexpr (ReuseType == DestReuseType::DEST_TO_SRCB) {
            return InputConfig;
        }
        return {
            INVALID_DFB,
            WaitPolicy::None,
            PopPolicy::None,
            InputTileMapping::Scalar,
            DataFormatReconfig::Disabled,
            TileAddressing::Direct};
    }
    static constexpr InputSpec b_input() {
        if constexpr (ReuseType == DestReuseType::DEST_TO_SRCA) {
            return InputConfig;
        }
        return {
            INVALID_DFB,
            WaitPolicy::None,
            PopPolicy::None,
            InputTileMapping::Scalar,
            DataFormatReconfig::Disabled,
            TileAddressing::Direct};
    }

    // Prev-CB fold: DestReuseBinary loads CB into srca (when DEST → srcb) or srcb
    // (when DEST → srca). Reconfig only fires when opted in.
    //
    static constexpr uint32_t reconfig_srca_dfb =
        (InputConfig.reconfig == DataFormatReconfig::Enabled && ReuseType == DestReuseType::DEST_TO_SRCB) ? Cb
                                                                                                          : NO_PREV_DFB;
    static constexpr uint32_t reconfig_srcb_dfb =
        (InputConfig.reconfig == DataFormatReconfig::Enabled && ReuseType == DestReuseType::DEST_TO_SRCA) ? Cb
                                                                                                          : NO_PREV_DFB;
    // pack side absent -> dfb_for_side defaults to NO_PREV_DFB.

    // The DataflowBuffer(s) this element binds, in spec order.
    using BoundBuffers = std::tuple<DataflowBufferType>;
    template <class... Args, std::enable_if_t<rejects_constructor_args<DestReuseBinaryImpl, BoundBuffers, Args...>(), int> = 0>
    DestReuseBinaryImpl(Args&&...) noexcept : Base(MissingDataflowBuffer{}) {
        require_bound_dataflow_buffers<DestReuseBinaryImpl, BoundBuffers, Args...>();
    }
    ALWI explicit DestReuseBinaryImpl(DataflowBufferType& in) noexcept : Base(in) { check_bound_dataflow_buffer<Cb>(in); }
    ALWI DestReuseBinaryImpl(DataflowBufferType& in, uint32_t base) noexcept : Base(in, base) {
        check_bound_dataflow_buffer<Cb>(in);
    }
    ALWI DestReuseBinaryImpl(DataflowBufferType& in, StridedTileRange range) noexcept : Base(in, range) {
        check_bound_dataflow_buffer<Cb>(in);
    }

    // srca / srcb reconfig is fold-driven; init() programs only the per-op
    // LLK shape.
    static ALWI void init() {
        constexpr auto reuse = (ReuseType == DestReuseType::DEST_TO_SRCA)
                                   ? ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCA
                                   : ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB;
        if constexpr (Op == BinaryFpuOp::Add) {
            add_reuse_dest_init<reuse>(Cb);
        } else if constexpr (Op == BinaryFpuOp::Sub) {
            sub_reuse_dest_init<reuse>(Cb);
        } else {
            mul_reuse_dest_init<reuse>(Cb);
        }
    }

    ALWI void exec(uint32_t i_flat, uint32_t ht, uint32_t wt, uint32_t slot_offset) const {
        constexpr auto reuse = (ReuseType == DestReuseType::DEST_TO_SRCA)
                                   ? ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCA
                                   : ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB;
        const uint32_t in_idx = tile_base_value<Addressing>(tile_base) +
                                detail::input_idx<Mapping, Wait, Pop, Addressing>(i_flat, ht, wt, row_stride);
        if constexpr (Op == BinaryFpuOp::Add) {
            add_reuse_dest_tiles<reuse>(Cb, in_idx, to_u32(DstSlot) + slot_offset);
        } else if constexpr (Op == BinaryFpuOp::Sub) {
            sub_reuse_dest_tiles<reuse>(Cb, in_idx, to_u32(DstSlot) + slot_offset);
        } else {
            mul_reuse_dest_tiles<reuse>(Cb, in_idx, to_u32(DstSlot) + slot_offset);
        }
    }

    static constexpr uint32_t lane_width = to_u32(DstSlot) + 1;

    // The chain driver emits wait/pop operations from the metadata above and the
    // runtime `tile_base` inherited from InputStream.
};

// Fill and random elements live in their feature headers so their LLK dependencies
// are absent from the base chain include cone.

// =============================================================================
// 8. EltwiseChain typed list — defined here, declared in .hpp
// =============================================================================

template <class... Es>
struct EltwiseChain {
    static constexpr size_t size = sizeof...(Es);
};

// =============================================================================
// 9. Chain-shape trait predicates
// =============================================================================

// chain_lane_width — N-element fold. Max of per-element `lane_width`. The chain clamps block_size
// at runtime so `block_size * chain_lane_width <= DEST_AUTO_LIMIT` (block_size is a runtime
// IterationShape field, so this is a clamp, not a static_assert). Each element writes to
// DEST[dst_slot + j * chain_lane_width] for lane j in [0, block_size).
//
// SFINAE fallback: elements that don't expose a `lane_width` member (caller-defined
// chain elements that inherit directly from `CopyTileTag` / `PackTileTag` / `DestOnlyTag`
// without inheriting from `UnaryOp`/`BinaryOp`/`TernaryOp` bases) default
// to 1. Member ambiguity in caller-defined multiple-inheritance elements is sidestepped
// by reading via this detector instead of `Es::lane_width` directly.
namespace detail {
template <class, class = void>
struct elem_lane_width : std::integral_constant<uint32_t, 1> {};

template <class E>
struct elem_lane_width<E, std::void_t<decltype(E::lane_width)>> : std::integral_constant<uint32_t, E::lane_width> {};

template <class E>
constexpr uint32_t elem_lane_width_v = elem_lane_width<E>::value;
}  // namespace detail

template <class Chain>
struct chain_lane_width;

template <class... Es>
struct chain_lane_width<EltwiseChain<Es...>>
    : std::integral_constant<uint32_t, detail::ChainTraits<Es...>::lane_width> {};

template <class Chain>
inline constexpr uint32_t chain_lane_width_v = chain_lane_width<Chain>::value;

template <class Chain>
struct chain_transient_lane_width;

template <class... Es>
struct chain_transient_lane_width<EltwiseChain<Es...>>
    : std::integral_constant<uint32_t, detail::ChainTraits<Es...>::transient_lane_width> {};

template <class Chain>
inline constexpr uint32_t chain_transient_lane_width_v = chain_transient_lane_width<Chain>::value;

// chain_max_block_v — largest block_size that fits in DEST for this chain, given its
// lane-width fold. Caller-facing compile-time constant: pass any value <= this to
// the runtime `block_size` arg on `eltwise_chain`. Caller can `static_assert` their
// chosen block against this value to recover the build-time DEST overflow signal.
template <class Chain>
struct chain_max_block;

namespace detail {
template <class... Es>
constexpr uint32_t chain_max_block_value() {
    using Traits = ChainTraits<Es...>;
    if constexpr (Traits::any_dest_accumulation) {
        if constexpr (Traits::transient_lane_width == 0) {
            return ~uint32_t{0};
        } else {
            return (DEST_AUTO_LIMIT - 1) / Traits::transient_lane_width;
        }
    } else {
        return DEST_AUTO_LIMIT / Traits::lane_width;
    }
}
}  // namespace detail

template <class... Es>
struct chain_max_block<EltwiseChain<Es...>> : std::integral_constant<uint32_t, detail::chain_max_block_value<Es...>()> {
};

template <class Chain>
inline constexpr uint32_t chain_max_block_v = chain_max_block<Chain>::value;

// chain_supports_block — N-element fold. True when every CB lifecycle is compatible with a
// multi-tile iteration. A block-invariant operand may stay held across the walk; a block-managed
// operand synchronizes the block. Per-tile policies, however, synchronize one page while a blocked
// iteration touches several, so those chains are safely clamped to block_size=1 at runtime (the
// requested size is not a compile-time value).
namespace detail {
template <class E>
constexpr InputSpec b_input_of();  // defined below (defaults to caller-managed)

constexpr bool input_supports_block(InputSpec spec) {
    return (spec.wait == WaitPolicy::Upfront && (spec.pop == PopPolicy::None || spec.pop == PopPolicy::AtEnd)) ||
           (spec.wait == WaitPolicy::Cumulative && (spec.pop == PopPolicy::None || spec.pop == PopPolicy::AtEnd)) ||
           (spec.wait == WaitPolicy::None && (spec.pop == PopPolicy::None || spec.pop == PopPolicy::AtEnd)) ||
           (spec.wait == WaitPolicy::PerBlockSize && spec.pop == PopPolicy::PerBlockSize);
}

constexpr bool output_supports_block(OutputSpec spec) {
    switch (spec.reserve) {
        case ReservePolicy::None: return spec.push == PushPolicy::None || spec.push == PushPolicy::AtEnd;
        case ReservePolicy::PerTile: return false;
        case ReservePolicy::PerBlockSize: return spec.push == PushPolicy::PerBlockSize;
        case ReservePolicy::Upfront: return spec.push == PushPolicy::PerBlockSize || spec.push == PushPolicy::AtEnd;
        case ReservePolicy::PerOuter: return spec.push == PushPolicy::PerOuter;
        case ReservePolicy::OneUpfront: return spec.push == PushPolicy::OneAtEnd;
    }
    return false;
}

template <class E>
constexpr bool element_supports_block() {
    if constexpr (is_cb_reader_op_v<E>) {
        return input_supports_block(E::a_input()) && input_supports_block(b_input_of<E>());
    } else if constexpr (is_cb_writer_op_v<E>) {
        return output_supports_block(E::Output);
    } else {
        return true;  // DEST-only elements do not own a CB lifecycle
    }
}

}  // namespace detail

// =============================================================================
// ChainTraits — reflect each element once into an ElemDesc record, then derive every
// value-based chain property as a field. Type-uniformity (chain_*_uniform) stays
// separate — it reads element types, not values. Emission stays separate too.
// All compile-time: the whole struct folds to constants (zero runtime cost).
// =============================================================================
namespace detail {

// SFINAE accessor for PackTile's destination slot.
template <class E, class = void>
struct has_pack_dst_slot_m : std::false_type {};
template <class E>
struct has_pack_dst_slot_m<E, std::void_t<decltype(E::pack_dst_slot)>> : std::true_type {};
template <class E>
constexpr Dst pack_dst_slot_of() {
    if constexpr (has_pack_dst_slot_m<E>::value) {
        return E::pack_dst_slot;
    } else {
        return Dst::D0;
    }
}
// b_input defaults to caller-managed (the unary-reader / no-srcB-CB case), so only
// elements with a genuine srcB operand declare it.
template <class E, class = void>
struct has_b_input_m : std::false_type {};
template <class E>
struct has_b_input_m<E, std::void_t<decltype(E::b_input())>> : std::true_type {};
template <class E>
constexpr InputSpec b_input_of() {
    if constexpr (has_b_input_m<E>::value) {
        return E::b_input();
    } else {
        return {
            INVALID_DFB,
            WaitPolicy::None,
            PopPolicy::None,
            InputTileMapping::Scalar,
            DataFormatReconfig::Disabled,
            TileAddressing::Direct};
    }
}

template <class E>
constexpr bool a_owns_cb_window_of() {
    if constexpr (is_cb_reader_op_v<E>) {
        return input_owns_cb_window(E::a_input());
    }
    return false;
}

template <class E>
constexpr bool b_owns_cb_window_of() {
    if constexpr (is_cb_reader_op_v<E>) {
        return input_owns_cb_window(b_input_of<E>());
    }
    return false;
}

template <class E>
constexpr bool a_pops_cb_front_of() {
    if constexpr (is_cb_reader_op_v<E>) {
        return input_pops_cb_front(E::a_input());
    }
    return false;
}

template <class E>
constexpr bool b_pops_cb_front_of() {
    if constexpr (is_cb_reader_op_v<E>) {
        return input_pops_cb_front(b_input_of<E>());
    }
    return false;
}

// One plain-data descriptor per element — reflected once via the existing accessors.
struct ElemDesc {
    bool is_cb_reader;
    bool is_pack;
    uint32_t srca_cb;        // dfb_for_side<SrcA> (NO_PREV_DFB when not programmed) — per-side consistency + prev input
    uint32_t srcb_cb;        // dfb_for_side<SrcB>
    uint32_t pack_side_dfb;  // dfb_for_side<Pack> (reconfig_pack_dfb) — prev / last_pack / hetero input
    uint32_t dfb_a;          // dfb_a_of (INVALID_DFB when n/a) — reader-collision input
    uint32_t dfb_b;          // dfb_b_of (INVALID_DFB when n/a)
    uint32_t pack_dfb;       // pack_dfb_of (INVALID_DFB when n/a) — writer-collision input
    Dst pack_dst_slot;
    bool uses_l1_accumulation;
    bool seeds_l1_accumulation;
    bool manages_l1_accumulation_lifecycle;
    bool uses_dest_accumulation;
    DestAccumulation dest_accumulation_mode;
    Dst accumulated_dst_slot;
    bool uses_dest_accumulation_lifecycle;
    bool manages_dest_accumulation_lifecycle;
    bool uses_pack_relu;
    bool a_owns_cb_window;
    bool b_owns_cb_window;
    bool a_pops_cb_front;
    bool b_pops_cb_front;
    uint32_t lane_width;
    uint32_t transient_lane_width;
    bool supports_block;
    bool wait_a_per_row;
    bool wait_b_per_row;
    bool pop_a_per_row;
    bool pop_b_per_row;
    bool reserve_per_outer;
    bool push_per_outer;
};

template <class E>
constexpr bool uses_l1_accumulation_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::uses_l1_accumulation;
    }
    return false;
}
template <class E>
constexpr bool seeds_l1_accumulation_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::seeds_l1_accumulation;
    }
    return false;
}
template <class E>
constexpr bool manages_l1_accumulation_lifecycle_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::manages_l1_accumulation_lifecycle;
    }
    return false;
}
template <class E>
constexpr bool uses_dest_accumulation_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::uses_dest_accumulation;
    }
    return false;
}
template <class E>
constexpr DestAccumulation dest_accumulation_mode_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::Accumulation;
    } else if constexpr (is_pack_tile_op_v<E>) {
        return E::DestAccumulationMode;
    }
    return DestAccumulation::Disabled;
}
template <class E>
constexpr Dst accumulated_dst_slot_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::accumulated_dst_slot;
    }
    return Dst::D0;
}
template <class E>
constexpr bool uses_dest_accumulation_lifecycle_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::uses_dest_accumulation_lifecycle;
    }
    return false;
}
template <class E>
constexpr bool manages_dest_accumulation_lifecycle_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::manages_dest_accumulation_lifecycle;
    }
    return false;
}
template <class E>
constexpr bool uses_pack_relu_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::uses_pack_relu;
    }
    return false;
}
template <class E>
constexpr uint32_t transient_lane_width_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::uses_dest_accumulation ? 0u : elem_lane_width_v<E>;
    } else if constexpr (is_pack_tile_op_v<E>) {
        return 0u;
    }
    return elem_lane_width_v<E>;
}

template <class E>
constexpr bool wait_a_per_row_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::AWait == WaitPolicy::PerTile && E::APop == PopPolicy::PerTile && E::AMapping == InputTileMapping::Col;
    } else if constexpr (is_runtime_conditional_sequence_op_v<E>) {
        return false;
    } else if constexpr (is_cb_reader_op_v<E>) {
        return E::Wait == WaitPolicy::PerTile && E::Pop == PopPolicy::PerTile && E::Mapping == InputTileMapping::Col;
    } else {
        return false;
    }
}

template <class E>
constexpr bool wait_b_per_row_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        if constexpr (!E::same_dfb) {
            return E::BWait == WaitPolicy::PerTile && E::BPop == PopPolicy::PerTile && E::BMapping == InputTileMapping::Col;
        }
    }
    return false;
}

template <class E>
constexpr bool pop_a_per_row_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::AWait == WaitPolicy::PerTile && E::APop == PopPolicy::PerTile && E::AMapping == InputTileMapping::Col;
    } else if constexpr (is_runtime_conditional_sequence_op_v<E>) {
        return false;
    } else if constexpr (is_cb_reader_op_v<E>) {
        return E::Wait == WaitPolicy::PerTile && E::Pop == PopPolicy::PerTile && E::Mapping == InputTileMapping::Col;
    } else {
        return false;
    }
}

template <class E>
constexpr bool pop_b_per_row_of() {
    if constexpr (is_binary_fpu_op_v<E>) {
        if constexpr (!E::same_dfb) {
            return E::BWait == WaitPolicy::PerTile && E::BPop == PopPolicy::PerTile && E::BMapping == InputTileMapping::Col;
        }
    }
    return false;
}

template <class E>
constexpr bool reserve_per_outer_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::Reserve == ReservePolicy::PerOuter;
    }
    return false;
}

template <class E>
constexpr bool push_per_outer_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        return E::Push == PushPolicy::PerOuter;
    }
    return false;
}

template <class E>
constexpr ElemDesc describe() {
    return ElemDesc{
        is_cb_reader_op_v<E>,
        is_pack_tile_op_v<E>,
        dfb_for_side<Side::SrcA, E>(),
        dfb_for_side<Side::SrcB, E>(),
        dfb_for_side<Side::Pack, E>(),
        dfb_a_of<E>(),
        dfb_b_of<E>(),
        pack_dfb_of<E>(),
        pack_dst_slot_of<E>(),
        uses_l1_accumulation_of<E>(),
        seeds_l1_accumulation_of<E>(),
        manages_l1_accumulation_lifecycle_of<E>(),
        uses_dest_accumulation_of<E>(),
        dest_accumulation_mode_of<E>(),
        accumulated_dst_slot_of<E>(),
        uses_dest_accumulation_lifecycle_of<E>(),
        manages_dest_accumulation_lifecycle_of<E>(),
        uses_pack_relu_of<E>(),
        a_owns_cb_window_of<E>(),
        b_owns_cb_window_of<E>(),
        a_pops_cb_front_of<E>(),
        b_pops_cb_front_of<E>(),
        elem_lane_width_v<E>,
        transient_lane_width_of<E>(),
        element_supports_block<E>(),
        wait_a_per_row_of<E>(),
        wait_b_per_row_of<E>(),
        pop_a_per_row_of<E>(),
        pop_b_per_row_of<E>(),
        reserve_per_outer_of<E>(),
        push_per_outer_of<E>(),
    };
}

// Derivations over the descriptor array — flat loops bounded by the real element count
// `n` (the array is sized [N?N:1], so an empty chain must NOT read the lone default slot).
constexpr uint32_t ct_lane_width(const ElemDesc* d, int n) {
    uint32_t w = 1;
    for (int i = 0; i < n; ++i) {
        if (d[i].lane_width > w) {
            w = d[i].lane_width;
        }
    }
    return w;
}
constexpr uint32_t ct_transient_lane_width(const ElemDesc* d, int n) {
    uint32_t w = 0;
    for (int i = 0; i < n; ++i) {
        if (d[i].transient_lane_width > w) {
            w = d[i].transient_lane_width;
        }
    }
    return w;
}
constexpr bool ct_supports_block(const ElemDesc* d, int n) {
    bool r = true;
    for (int i = 0; i < n; ++i) {
        r = r && d[i].supports_block;
    }
    return r;
}
constexpr bool ct_side_consistent(const ElemDesc* d, int n, uint32_t ElemDesc::* side) {
    uint32_t seen = NO_PREV_DFB;
    for (int i = 0; i < n; ++i) {
        uint32_t dfb = d[i].*side;
        if (dfb == NO_PREV_DFB) {
            continue;
        }
        if (seen == NO_PREV_DFB) {
            seen = dfb;
        } else if (seen != dfb) {
            return false;
        }
    }
    return true;
}
constexpr bool ct_reader_collide(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (!(d[i].is_cb_reader && d[j].is_cb_reader)) {
                continue;
            }
            uint32_t a0 = d[i].dfb_a, a1 = d[i].dfb_b, b0 = d[j].dfb_a, b1 = d[j].dfb_b;
            if ((a0 != INVALID_DFB && d[i].a_owns_cb_window &&
                 ((a0 == b0 && (d[j].a_owns_cb_window || d[j].a_pops_cb_front)) ||
                  (a0 == b1 && (d[j].b_owns_cb_window || d[j].b_pops_cb_front)))) ||
                (a1 != INVALID_DFB && d[i].b_owns_cb_window &&
                 ((a1 == b0 && (d[j].a_owns_cb_window || d[j].a_pops_cb_front)) ||
                  (a1 == b1 && (d[j].b_owns_cb_window || d[j].b_pops_cb_front)))) ||
                (b0 != INVALID_DFB && d[j].a_owns_cb_window &&
                 ((b0 == a0 && (d[i].a_owns_cb_window || d[i].a_pops_cb_front)) ||
                  (b0 == a1 && (d[i].b_owns_cb_window || d[i].b_pops_cb_front)))) ||
                (b1 != INVALID_DFB && d[j].b_owns_cb_window &&
                 ((b1 == a0 && (d[i].a_owns_cb_window || d[i].a_pops_cb_front)) ||
                  (b1 == a1 && (d[i].b_owns_cb_window || d[i].b_pops_cb_front))))) {
                return true;
            }
        }
    }
    return false;
}
constexpr bool ct_writer_collide(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (d[i].is_pack && d[j].is_pack && d[i].pack_dfb == d[j].pack_dfb &&
                d[i].pack_dst_slot == d[j].pack_dst_slot) {
                return true;
            }
        }
    }
    return false;
}
constexpr bool ct_any_l1_accumulation(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].uses_l1_accumulation) {
            return true;
        }
    }
    return false;
}
constexpr bool ct_all_writers_l1_accumulation(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].is_pack && !d[i].uses_l1_accumulation) {
            return false;
        }
    }
    return true;
}
constexpr bool ct_l1_accumulation_modes_consistent(const ElemDesc* d, int n) {
    bool found = false;
    bool seed_first = false;
    for (int i = 0; i < n; ++i) {
        if (!d[i].is_pack || !d[i].uses_l1_accumulation) {
            continue;
        }
        if (!found) {
            found = true;
            seed_first = d[i].seeds_l1_accumulation;
        } else if (seed_first != d[i].seeds_l1_accumulation) {
            return false;
        }
    }
    return true;
}
constexpr bool ct_any_seed_first_l1_accumulation(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].seeds_l1_accumulation) {
            return true;
        }
    }
    return false;
}
constexpr bool ct_pack_dfbs_consistent(const ElemDesc* d, int n) {
    uint32_t seen = INVALID_DFB;
    for (int i = 0; i < n; ++i) {
        if (!d[i].is_pack) {
            continue;
        }
        if (seen == INVALID_DFB) {
            seen = d[i].pack_dfb;
        } else if (seen != d[i].pack_dfb) {
            return false;
        }
    }
    return true;
}
// The DFB of the chain's first PackTile, or INVALID_DFB when the chain has none.
constexpr uint32_t ct_first_pack_dfb(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].is_pack) {
            return d[i].pack_dfb;
        }
    }
    return INVALID_DFB;
}
constexpr uint32_t ct_managed_l1_accumulation_lifecycles(const ElemDesc* d, int n) {
    uint32_t count = 0;
    for (int i = 0; i < n; ++i) {
        if (d[i].manages_l1_accumulation_lifecycle) {
            ++count;
        }
    }
    return count;
}
constexpr bool ct_any_dest_accumulation(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].uses_dest_accumulation) {
            return true;
        }
    }
    return false;
}
constexpr bool ct_dest_accumulation_modes_consistent(const ElemDesc* d, int n) {
    DestAccumulation mode = DestAccumulation::Disabled;
    for (int i = 0; i < n; ++i) {
        if (d[i].dest_accumulation_mode == DestAccumulation::Disabled) {
            continue;
        }
        if (mode == DestAccumulation::Disabled) {
            mode = d[i].dest_accumulation_mode;
        } else if (mode != d[i].dest_accumulation_mode) {
            return false;
        }
    }
    return true;
}
constexpr DestAccumulation ct_dest_accumulation_mode(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].dest_accumulation_mode != DestAccumulation::Disabled) {
            return d[i].dest_accumulation_mode;
        }
    }
    return DestAccumulation::Disabled;
}
constexpr uint32_t ct_dest_accumulation_slot_count(const ElemDesc* d, int n) {
    bool seen[DEST_AUTO_LIMIT] = {};
    uint32_t count = 0;
    for (int i = 0; i < n; ++i) {
        if (!d[i].uses_dest_accumulation) {
            continue;
        }
        const uint32_t slot = to_u32(d[i].accumulated_dst_slot);
        if (!seen[slot]) {
            seen[slot] = true;
            ++count;
        }
    }
    return count;
}
constexpr uint32_t ct_pack_writer_count(const ElemDesc* d, int n) {
    uint32_t count = 0;
    for (int i = 0; i < n; ++i) {
        if (d[i].is_pack) {
            ++count;
        }
    }
    return count;
}
constexpr bool ct_dest_accumulation_pack_matches(const ElemDesc* d, int n) {
    Dst sticky = Dst::D0;
    for (int i = 0; i < n; ++i) {
        if (d[i].uses_dest_accumulation) {
            sticky = d[i].accumulated_dst_slot;
            break;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (d[i].is_pack && d[i].pack_dst_slot != sticky) {
            return false;
        }
    }
    return true;
}
constexpr bool ct_all_writers_dest_accumulation_lifecycle(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].is_pack && !d[i].uses_dest_accumulation_lifecycle) {
            return false;
        }
    }
    return true;
}
constexpr bool ct_any_dest_accumulation_lifecycle(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].uses_dest_accumulation_lifecycle) {
            return true;
        }
    }
    return false;
}
constexpr uint32_t ct_managed_dest_accumulation_lifecycles(const ElemDesc* d, int n) {
    uint32_t count = 0;
    for (int i = 0; i < n; ++i) {
        if (d[i].manages_dest_accumulation_lifecycle) {
            ++count;
        }
    }
    return count;
}
constexpr bool ct_any_pack_relu(const ElemDesc* d, int n) {
    for (int i = 0; i < n; ++i) {
        if (d[i].uses_pack_relu) {
            return true;
        }
    }
    return false;
}

// Per-side "previous programmed CB at each index" tables, built in ONE forward sweep:
// carry a running prev per side, record it BEFORE each element, update it when the
// element programs that side. prev.srca[I] is the most recent CB programmed on SrcA by
// any element before index I (NO_PREV_DFB if none).
template <int M>
struct PrevTable {
    uint32_t srca[M];
    uint32_t srcb[M];
    uint32_t pack[M];
};
template <int M>
constexpr PrevTable<M> ct_build_prev(const ElemDesc* d, int n) {
    PrevTable<M> t{};
    uint32_t pa = NO_PREV_DFB, pb = NO_PREV_DFB, pp = NO_PREV_DFB;
    for (int i = 0; i < n; ++i) {
        t.srca[i] = pa;
        t.srcb[i] = pb;
        t.pack[i] = pp;
        if (d[i].srca_cb != NO_PREV_DFB) {
            pa = d[i].srca_cb;
        }
        if (d[i].srcb_cb != NO_PREV_DFB) {
            pb = d[i].srcb_cb;
        }
        if (d[i].pack_side_dfb != NO_PREV_DFB) {
            pp = d[i].pack_side_dfb;
        }
    }
    return t;
}
// Last opt-in pack CB in chain order (iter-to-iter wraparound prev for pack site 0).
constexpr uint32_t ct_last_pack_cb(const ElemDesc* d, int n) {
    uint32_t last = NO_PREV_DFB;
    for (int i = 0; i < n; ++i) {
        if (d[i].pack_side_dfb != NO_PREV_DFB) {
            last = d[i].pack_side_dfb;
        }
    }
    return last;
}
// True iff ≥2 opt-in pack sites declare different CBs (boot can't program all).
constexpr bool ct_pack_hetero(const ElemDesc* d, int n) {
    uint32_t first = NO_PREV_DFB;
    for (int i = 0; i < n; ++i) {
        if (d[i].pack_side_dfb == NO_PREV_DFB) {
            continue;
        }
        if (first == NO_PREV_DFB) {
            first = d[i].pack_side_dfb;
        } else if (first != d[i].pack_side_dfb) {
            return true;
        }
    }
    return false;
}

template <class... Es>
struct ChainTraits {
    static constexpr int N = int(sizeof...(Es));
    static constexpr ElemDesc d[N ? N : 1] = {describe<Es>()...};  // the one walk

    static constexpr uint32_t lane_width = ct_lane_width(d, N);
    static constexpr uint32_t transient_lane_width = ct_transient_lane_width(d, N);
    static constexpr bool supports_block = ct_supports_block(d, N);
    static constexpr bool srca_consistent = ct_side_consistent(d, N, &ElemDesc::srca_cb);
    static constexpr bool srcb_consistent = ct_side_consistent(d, N, &ElemDesc::srcb_cb);
    static constexpr bool reader_collide = ct_reader_collide(d, N);
    static constexpr bool writer_collide = ct_writer_collide(d, N);
    static constexpr bool any_l1_accumulation = ct_any_l1_accumulation(d, N);
    static constexpr bool any_seed_first_l1_accumulation = ct_any_seed_first_l1_accumulation(d, N);
    static constexpr bool all_writers_l1_accumulation = ct_all_writers_l1_accumulation(d, N);
    static constexpr bool l1_accumulation_modes_consistent = ct_l1_accumulation_modes_consistent(d, N);
    static constexpr bool pack_dfbs_consistent = ct_pack_dfbs_consistent(d, N);
    static constexpr uint32_t first_pack_dfb = ct_first_pack_dfb(d, N);
    static constexpr uint32_t managed_l1_accumulation_lifecycles = ct_managed_l1_accumulation_lifecycles(d, N);
    static constexpr bool any_dest_accumulation = ct_any_dest_accumulation(d, N);
    static constexpr bool dest_accumulation_modes_consistent = ct_dest_accumulation_modes_consistent(d, N);
    static constexpr DestAccumulation dest_accumulation_mode = ct_dest_accumulation_mode(d, N);
    static constexpr uint32_t dest_accumulation_slot_count = ct_dest_accumulation_slot_count(d, N);
    static constexpr uint32_t pack_writer_count = ct_pack_writer_count(d, N);
    static constexpr bool dest_accumulation_pack_matches = ct_dest_accumulation_pack_matches(d, N);
    static constexpr bool all_writers_dest_accumulation_lifecycle = ct_all_writers_dest_accumulation_lifecycle(d, N);
    static constexpr bool any_dest_accumulation_lifecycle = ct_any_dest_accumulation_lifecycle(d, N);
    static constexpr uint32_t managed_dest_accumulation_lifecycles = ct_managed_dest_accumulation_lifecycles(d, N);
    static constexpr bool any_pack_relu = ct_any_pack_relu(d, N);

    // Per-side prev-CB history (one sweep), + pack-side metadata.
    static constexpr PrevTable<N ? N : 1> prev = ct_build_prev<N ? N : 1>(d, N);
    static constexpr uint32_t last_pack_cb = ct_last_pack_cb(d, N);
    static constexpr bool pack_hetero = ct_pack_hetero(d, N);
};

}  // namespace detail

template <class Chain>
struct chain_supports_block;

template <class... Es>
struct chain_supports_block<EltwiseChain<Es...>> : std::bool_constant<detail::ChainTraits<Es...>::supports_block> {};

template <class Chain>
inline constexpr bool chain_supports_block_v = chain_supports_block<Chain>::value;

// element_uses_per_block_index_v — true when the element's CB front is chunk-
// local (per-block streaming reader or pack), so the pipeline passes `j`
// instead of `base_tile + j` as the tile index seen by `exec`. SFINAE on each
// element kind. False for elements that don't read/write CBs (DEST-only ops).
namespace detail {

template <class E, class = void>
struct elem_per_block_reader : std::false_type {};

template <class E>
struct elem_per_block_reader<E, std::enable_if_t<is_cb_reader_op_v<E>>>
    : std::bool_constant<
          (E::a_input().wait == WaitPolicy::PerBlockSize && E::a_input().pop == PopPolicy::PerBlockSize) ||
          (b_input_of<E>().wait == WaitPolicy::PerBlockSize && b_input_of<E>().pop == PopPolicy::PerBlockSize)> {};

template <class E, class = void>
struct elem_per_block_pack : std::false_type {};

template <class E>
struct elem_per_block_pack<E, std::void_t<decltype(E::uses_per_block_pack)>>
    : std::bool_constant<E::uses_per_block_pack> {};

template <class E>
inline constexpr bool element_uses_per_block_index_v = elem_per_block_reader<E>::value || elem_per_block_pack<E>::value;

// elem_needs_per_side_idx_v — true when the element wants per-side
// local-vs-absolute index resolution (BinaryFpu when A/B policies disagree on
// the per-block regime). SFINAE-tolerant: absence of `needs_per_side_idx`
// static member defaults to false.
template <class E, class = void>
struct elem_needs_per_side_idx : std::false_type {};

template <class E>
struct elem_needs_per_side_idx<E, std::void_t<decltype(E::needs_per_side_idx)>>
    : std::bool_constant<E::needs_per_side_idx> {};

template <class E>
inline constexpr bool elem_needs_per_side_idx_v = elem_needs_per_side_idx<E>::value;

}  // namespace detail

// chain_has_duplicate_upfront_dfbs / chain_pack_writes_collide — pairwise collision
// checks, implemented as flat nested loops in ChainTraits (reader_collide / writer_collide).
template <class... Es>
struct chain_has_duplicate_upfront_dfbs<EltwiseChain<Es...>>
    : std::bool_constant<detail::ChainTraits<Es...>::reader_collide> {};

template <class... Es>
struct chain_pack_writes_collide<EltwiseChain<Es...>> : std::bool_constant<detail::ChainTraits<Es...>::writer_collide> {
};

// `chain_hoist_math_mop` / `chain_hoist_sfpu` — per-cohort decisions on whether each
// element's init() can run once at boot instead of per tile. The two cohorts (math-MOP =
// ADDR_MOD_0..3 + MATH MOP; SFPU = ADDR_MOD_7 + SFPU CSR) are hardware-disjoint, so the
// decisions are independent in principle; we constrain hoist_sfpu to imply hoist_math_mop
// to keep the dispatcher simple. Eltwise-only scope (no matmul/reduce hazards).
//
// All three conditions guard the same failure mode — boot programs each lane once, so a
// non-uniform chain leaves only the LAST init's state programmed and earlier elements run
// with the wrong MOP/format:
//   - Per-side CB consistency: every element programming a side (srcA/srcB) uses the same CB.
//   - MATH-MOP uniformity: all `is_math_mop_op_v` elements (CopyTile / BinaryFpu /
//     DestReuseBinary / UnaryBcast) are the same instantiated type.
//   - SFPU-init uniqueness: all `is_sfpu_op_v` elements are the same type. (Caught
//     mish FP32 Exp/Log1p/Tanh → tanh saturation PCC 0.988; logit stage-2
//     Rsub/DivBinary/Log → ATOL 9-12.)
//
// "Identical" is `std::is_same_v` — rejects some safe chains (two `Exp<...>` differing only
// in slot), but false negatives only cost a per-tile init, never correctness.

namespace detail {

// Per-side CB consistency is ChainTraits::srca_consistent / srcb_consistent.

// Trait wrappers (Pred<E>::value form) — `is_sfpu_op_v` / `is_math_mop_op_v`
// are `inline constexpr bool` variable templates; wrap them so they fit the
// `Pred<E>::value` interface used by the uniformity fold.
template <class E>
struct is_sfpu_op_t : std::bool_constant<is_sfpu_op_v<E>> {};
template <class E>
struct is_math_mop_op_t : std::bool_constant<is_math_mop_op_v<E>> {};

// Uniformity helper (used for both the MATH-MOP and SFPU cohorts): across all
// `Es...` satisfying `Pred<E>`, require every instantiated type to be
// `std::is_same_v` with every other (≤ 1 distinct).
//
// Strategy: find the first `E` in `Es...` with `Pred<E>::value == true`;
// call it `Rep`. Then every other `E` with `Pred<E>::value == true` must
// satisfy `std::is_same_v<Rep, E>`. If no element matches, the chain is
// vacuously uniform (returns true).
template <template <class> class Pred, class... Es>
struct first_match {
    using type = void;
};

template <template <class> class Pred, class First, class... Rest>
struct first_match<Pred, First, Rest...> {
    using type = std::conditional_t<Pred<First>::value, First, typename first_match<Pred, Rest...>::type>;
};

template <template <class> class Pred, class Rep, class... Es>
struct all_match_rep : std::bool_constant<(((!Pred<Es>::value) || std::is_same_v<Rep, Es>) && ...)> {};

// Empty `Rep == void` short-circuits to `true` (no element matched Pred at all,
// so the "must equal Rep" condition is vacuously satisfied).
template <template <class> class Pred, class... Es>
constexpr bool chain_all_pred_uniform_v = []() {
    using Rep = typename first_match<Pred, Es...>::type;
    if constexpr (std::is_same_v<Rep, void>) {
        return true;
    } else {
        return all_match_rep<Pred, Rep, Es...>::value;
    }
}();

}  // namespace detail

template <class Chain>
struct chain_per_side_dfbs_consistent : std::true_type {};

template <class... Es>
struct chain_per_side_dfbs_consistent<EltwiseChain<Es...>>
    : std::bool_constant<detail::ChainTraits<Es...>::srca_consistent && detail::ChainTraits<Es...>::srcb_consistent> {};

template <class Chain>
struct chain_math_mop_uniform : std::true_type {};

template <class... Es>
struct chain_math_mop_uniform<EltwiseChain<Es...>>
    : std::bool_constant<detail::chain_all_pred_uniform_v<detail::is_math_mop_op_t, Es...>> {};

template <class Chain>
struct chain_sfpu_inits_uniform : std::true_type {};

template <class... Es>
struct chain_sfpu_inits_uniform<EltwiseChain<Es...>>
    : std::bool_constant<detail::chain_all_pred_uniform_v<detail::is_sfpu_op_t, Es...>> {};

// Math-MOP cohort hoist: per-side CB consistency + math-MOP uniformity.
// True when CopyTile / BinaryFpu / DestReuseBinary / UnaryBcast inits can be
// emitted once at boot instead of per tile. Independent of SFPU uniformity.
template <class Chain>
struct chain_hoist_math_mop : std::false_type {};

template <class... Es>
struct chain_hoist_math_mop<EltwiseChain<Es...>>
    : std::bool_constant<
          ((!is_runtime_conditional_sequence_op_v<Es>) && ...) &&
          chain_per_side_cbs_consistent_v<EltwiseChain<Es...>> && chain_math_mop_uniform_v<EltwiseChain<Es...>>> {};

// SFPU cohort hoist: requires math-MOP hoist AND SFPU init uniformity.
// True when every element's init can be emitted at boot (the fully-hoisted shape).
template <class Chain>
struct chain_hoist_sfpu : std::false_type {};

template <class... Es>
struct chain_hoist_sfpu<EltwiseChain<Es...>>
    : std::bool_constant<
          chain_hoist_math_mop_v<EltwiseChain<Es...>> && chain_sfpu_inits_uniform_v<EltwiseChain<Es...>>> {};

// Pack cohort hoist: pack init + reconfig are fully boot-emitted, with NO per-stage pack
// reconfig in the loop. True iff the chain isn't pack-hetero (homogeneous opt-in pack CBs).
// The output-reconfig leg of "all one-time setup is boot-hoistable" (with math-MOP + SFPU).
template <class Chain>
struct chain_hoist_pack : std::true_type {};

template <class... Es>
struct chain_hoist_pack<EltwiseChain<Es...>> : std::bool_constant<!detail::ChainTraits<Es...>::pack_hetero> {};

// True iff no element requests any reconfig. InitReconfigOwner::Caller requires this so an enabled but
// inert operand reconfig (which the helper would silently ignore) is a compile error
// instead of a lie about what runs inside the chain.
template <class Chain>
struct chain_no_reconfig_requested : std::true_type {};

template <class... Es>
struct chain_no_reconfig_requested<EltwiseChain<Es...>>
    : std::bool_constant<detail::chain_requests_no_reconfig<Es...>()> {};

template <class Chain>
inline constexpr bool chain_no_reconfig_requested_v = chain_no_reconfig_requested<Chain>::value;

// =============================================================================
// 10. Chain pipeline — per-iteration emit
// =============================================================================

namespace detail {

// CB lifecycles are emitted in the existing compute/pack workers and outer adapters below.
// Their policy gates remain `if constexpr`, so unused operations disappear without creating a
// separate lifecycle-method specialization for every element configuration.

// A direct fold still names every chain element at its call site. Do not make that imply that
// every phase worker is instantiated for every element: select the elements that can contribute
// to a phase before entering its worker. The shared empty sentinel carries neither the rejected
// element type nor the chain pack. Selected references carry one element plus only the small set
// of per-position facts consumed by that phase (never `Es...`).
struct UnselectedElement {};

template <class E, class Facts = void>
struct SelectedElement {
    const E& value;
};

template <bool Select, class Facts = void, class E>
ALWI constexpr auto select_element(const E& elem) {
    if constexpr (Select) {
        return SelectedElement<E, Facts>{elem};
    } else {
        return UnselectedElement{};
    }
}

template <class E>
inline constexpr bool participates_in_compute_v = is_cb_reader_op_v<E> || is_dest_only_op_v<E>;

template <class E>
constexpr bool waits_upfront() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::AWait == WaitPolicy::Upfront || (!E::same_dfb && E::BWait == WaitPolicy::Upfront);
    } else if constexpr (is_cb_reader_op_v<E>) {
        return E::Wait == WaitPolicy::Upfront;
    }
    return false;
}

template <class E>
constexpr bool reserves_upfront() {
    if constexpr (is_cb_writer_op_v<E>) {
        return E::Reserve == ReservePolicy::Upfront || E::Reserve == ReservePolicy::OneUpfront;
    }
    return false;
}

template <class E>
constexpr bool reserves_upfront_pushes_per_block() {
    if constexpr (is_cb_writer_op_v<E>) {
        return E::Reserve == ReservePolicy::Upfront && E::Push == PushPolicy::PerBlockSize;
    }
    return false;
}

template <class E>
constexpr bool pops_at_end() {
    if constexpr (is_binary_fpu_op_v<E>) {
        return E::APop == PopPolicy::AtEnd || (!E::same_dfb && E::BPop == PopPolicy::AtEnd);
    } else if constexpr (is_cb_reader_op_v<E>) {
        return E::Pop == PopPolicy::AtEnd;
    }
    return false;
}

template <class E>
constexpr bool pushes_at_end() {
    if constexpr (is_cb_writer_op_v<E>) {
        return E::Push == PushPolicy::AtEnd || E::Push == PushPolicy::OneAtEnd;
    }
    return false;
}

// All CB lifecycle operations terminate in one of these four emitters, each issued on the
// DataflowBuffer the caller bound to the element. `Enabled` is a compile-time policy fact, so
// disabled actions disappear without a runtime sentinel check.
template <bool Enabled, class DataflowBufferType>
ALWI void emit_wait(DataflowBufferType& buffer, uint32_t count) {
    if constexpr (Enabled) {
        buffer.wait_front(count);
    }
}

template <bool Enabled, class DataflowBufferType>
ALWI void emit_pop(DataflowBufferType& buffer, uint32_t count) {
    if constexpr (Enabled) {
        buffer.pop_front(count);
    }
}

template <bool Enabled, class DataflowBufferType>
ALWI void emit_reserve(DataflowBufferType& buffer, uint32_t count) {
    if constexpr (Enabled) {
        buffer.reserve_back(count);
    }
}

template <bool Enabled, class DataflowBufferType>
ALWI void emit_push(DataflowBufferType& buffer, uint32_t count) {
    if constexpr (Enabled) {
        buffer.push_back(count);
    }
}

// The bound DataflowBuffer behind an element's srcA-side input (the only input of a single-stream
// reader), its BinaryFpu srcB input, and a PackTile's output.
template <class E>
ALWI auto& input_a_buffer(const E& elem) {
    if constexpr (is_binary_fpu_op_v<E>) {
        return *elem.a.buffer;
    } else {
        return *elem.buffer;
    }
}

template <class E>
ALWI auto& input_b_buffer(const E& elem) {
    return *elem.b.buffer;
}

template <class E>
ALWI auto& output_buffer(const E& elem) {
    return *elem.buffer;
}

// init() dispatch convention — the compute-cohort init is emitted on the element
// *instance* (`elem.init()`), exactly like `exec`, so an init can read the struct's
// runtime members when it needs to (e.g. Dropout seeding the SFPU with its runtime
// `seed`). Most inits don't and are declared `static`; a static member is callable
// through an instance, so the call site is uniform either way. PackTile is the one
// exception — its init is dispatched by type in the indexed setup fold (no instance
// needed), which is fine because pack init never needs runtime state.

// =============================================================================
// emit_pre_element_transitions<E, PrevA, PrevB, PrevP, PackHetero>()
//
// Emits srca / srcb / pack reconfig for element I, each compile-time-elided when
// prev_*_cb == curr_*_cb. A chain that shares a CB on a side thus reconfigs it once (at
// element 0, prev == NO_PREV_DFB) and never again. Zero run-time cost — `if constexpr`.
//
// srca+srcb coalesce: both-with-known-prev → 4-arg _with_dt; both-without-known-prev →
// 2-arg combined; mixed → independent per-side. CONDITIONAL_DFB is an unknown previous
// state, so it takes the unconditional path and is never passed to an LLK as a CB id.
// Pack is always independent. The LLK _with_dt overloads
// fast-path-skip on format equality, so an emitted reconfig on matching dtypes is a
// hardware no-op (a few compares).
//
// Pack-side hoist: homogeneous chains (≤1 opt-in pack site, or all share a CB) emit at
// boot via the indexed setup fold; heterogeneous chains (≥2 sites, different CBs) emit only
// the first site at boot and defer the rest to per-stage `emit_per_stage_pack_reconfig`.
// DEST accumulation is build-flag-driven (no per-element fp32 fold here).
// =============================================================================

// Takes only the element and the preceding CB descriptors needed to decide its transitions.
template <class E, uint32_t PrevA, uint32_t PrevB, uint32_t PrevP, bool PackHetero>
ALWI void emit_pre_element_transitions() {
    constexpr uint32_t curr_a = dfb_for_side<Side::SrcA, E>();
    constexpr uint32_t curr_b = dfb_for_side<Side::SrcB, E>();
    constexpr uint32_t curr_p = dfb_for_side<Side::Pack, E>();

    constexpr uint32_t prev_a = (curr_a != NO_PREV_DFB) ? PrevA : NO_PREV_DFB;
    constexpr uint32_t prev_b = (curr_b != NO_PREV_DFB) ? PrevB : NO_PREV_DFB;
    constexpr uint32_t prev_p = (curr_p != NO_PREV_DFB) ? PrevP : NO_PREV_DFB;

    constexpr bool reconf_a = (curr_a != NO_PREV_DFB) && (curr_a != prev_a);
    constexpr bool reconf_b = (curr_b != NO_PREV_DFB) && (curr_b != prev_b);
    constexpr bool reconf_p = (curr_p != NO_PREV_DFB) && (curr_p != prev_p);
    constexpr bool known_prev_a = prev_a != NO_PREV_DFB && prev_a != CONDITIONAL_DFB;
    constexpr bool known_prev_b = prev_b != NO_PREV_DFB && prev_b != CONDITIONAL_DFB;

    // Pack-side deferral: in heterogeneous chains, only the first opt-in pack
    // site (prev_p == NO_PREV_DFB) emits at boot. Later sites defer to per-stage
    // via `emit_per_stage_pack_reconfig`, where the 2-arg LLK form's cache check
    // handles intra-stage transitions cheaply and the per-iter wraparound from
    // last-pack-cb to first-pack-cb is correctly programmed.
    constexpr bool defer_pack_to_per_stage = PackHetero && (prev_p != NO_PREV_DFB);

    // ---- srca + srcb: coalesce when both sides share prev-state ----
    if constexpr (reconf_a && reconf_b) {
        if constexpr (known_prev_a && known_prev_b) {
            // both sides have prev → 4-arg _with_dt
            reconfig_data_format(prev_a, curr_a, prev_b, curr_b);
        } else if constexpr (!known_prev_a && !known_prev_b) {
            // first/unknown on both sides → 2-arg combined (unconditional reprogram)
            reconfig_data_format(curr_a, curr_b);
        } else {
            // mixed prev-state → independent per-side
            if constexpr (known_prev_a) {
                reconfig_data_format_srca(prev_a, curr_a);
            } else {
                reconfig_data_format_srca(curr_a);
            }
            if constexpr (known_prev_b) {
                reconfig_data_format_srcb(prev_b, curr_b);
            } else {
                reconfig_data_format_srcb(curr_b);
            }
        }
    } else if constexpr (reconf_a) {
        if constexpr (known_prev_a) {
            reconfig_data_format_srca(prev_a, curr_a);
        } else {
            reconfig_data_format_srca(curr_a);
        }
    } else if constexpr (reconf_b) {
        if constexpr (known_prev_b) {
            reconfig_data_format_srcb(prev_b, curr_b);
        } else {
            reconfig_data_format_srcb(curr_b);
        }
    }

    // ---- pack: always independent; deferred to per-stage in heterogeneous chains ----
    if constexpr (reconf_p && !defer_pack_to_per_stage) {
        if constexpr (prev_p != NO_PREV_DFB) {
            pack_reconfig_data_format(prev_p, curr_p);
        } else {
            pack_reconfig_data_format(curr_p);
        }
    }
}

// emit_per_stage_pack_reconfig(curr, prev, last, heterogeneous)
//
// Per-stage pack reconfig used only when the chain has heterogeneous opt-in
// pack CBs (boot can't program all of them). For every opt-in pack site,
// emit the 2-arg `pack_reconfig_data_format(prev, curr)` form before that
// site's per-iter pack work, using wraparound `prev` for the first pack site
// (so iter k+1's site 0 sees iter k's site N-1 as the previous descriptor
// state). The LLK's compare-and-skip on matching formats keeps the cost to
// a few cycles when adjacent stages happen to share a dtype.
ALWI void emit_per_stage_pack_reconfig(uint32_t curr_p, uint32_t prev_chain, uint32_t last_pack_cb, bool pack_hetero) {
    if (!pack_hetero || curr_p == NO_PREV_DFB) {
        return;
    }
    // Wraparound: first opt-in pack site has no in-chain prev; on iter ≥ 1 the
    // packer ended the previous iter on `last_pack_cb`. The LLK 2-arg form does
    // the right thing on iter 0 too (cache check vs. boot-initialized state).
    const uint32_t prev_p = (prev_chain != NO_PREV_DFB) ? prev_chain : last_pack_cb;
    if (prev_p != NO_PREV_DFB) {
        pack_reconfig_data_format(prev_p, curr_p);
    }
}

// Pack-phase setup (Pack* only). Pack is its own cohort (disjoint from math-MOP / SFPU),
// excluded from the compute-init fold and always boot-hoisted by the pack-init fold.
// Reconfig is fold-driven (see emit_pre_element_transitions): homogeneous chains program
// the packer once at boot; heterogeneous chains defer later sites to per-stage emission so
// the per-iter wraparound stays correct.
template <uint32_t PrevA, uint32_t PrevB, uint32_t PrevP, bool PackHetero>
struct TransitionFacts {};

ALWI void elem_pack_init(UnselectedElement) {}

template <class E, uint32_t PrevA, uint32_t PrevB, uint32_t PrevP, bool PackHetero>
ALWI void elem_pack_init(SelectedElement<E, TransitionFacts<PrevA, PrevB, PrevP, PackHetero>>) {
    emit_pre_element_transitions<E, PrevA, PrevB, PrevP, PackHetero>();
}

// =============================================================================
// Two-phase per-element apply: compute / pack
//
// Each element owns its full lifecycle slice of the outer iteration. Per outer iter:
//
//   tile_regs_acquire();
//   elem_apply_compute(...);    // per element: wait + init? + for(j) exec + pop
//   tile_regs_commit();
//   tile_regs_wait();
//   elem_apply_pack(...);       // per pack element: reserve + for(j) pack_exec + push
//   tile_regs_release();
//
// Upfront-policy lifecycle (elem_pop_upfront_end / elem_push_at_end) fires after the loop.
//
// pop_per_tile / push_per_tile live inside the apply body. cb_pop_front right after exec
// is safe — by then the unpack-read is queued and the framework manages in-flight reads
// vs producer L1 reuse; push right after pack_exec wakes the consumer while DEST is still
// held. Both are policy-guarded (no-op for upfront / no-pop / no-push policies).
// =============================================================================

// Boot-time hoist of compute-cohort init (math-MOP and/or DEST-only ops). The chain dispatcher
// computes `HoistMath` from `chain_hoist_math_mop_v` and `HoistSfpu` from `chain_hoist_sfpu_v`,
// then this walk emits the element's transitions + init() only when its cohort is hoisted. The
// HoistSfpu leg covers ordinary SFPU and Fill init. PRNG seeders are emitted by the dedicated
// final boot pass below, so they cannot be replayed by a per-block fallback.
//
// PackTile is intentionally excluded from this walk — pack-side reconfig is
// emitted unconditionally at boot via the indexed pack-init fold (PACK cohort is
// disjoint from compute cohorts and is always hoisted).
ALWI void hoist_compute_init_one(UnselectedElement) {}

template <class E, uint32_t PrevA, uint32_t PrevB, uint32_t PrevP, bool PackHetero>
ALWI void hoist_compute_init_one(SelectedElement<E, TransitionFacts<PrevA, PrevB, PrevP, PackHetero>> selected) {
    emit_pre_element_transitions<E, PrevA, PrevB, PrevP, PackHetero>();
    selected.value.init();  // instance dispatch: runtime-stateful init may read element members
}

}  // namespace detail

// =============================================================================
// 11. Public eltwise_chain()
//
// Caller-init contract:
//   - Caller writes `compute_kernel_hw_startup(dfb_a, dfb_b, cb_out)` (or its
//     unary/binary variant) as the FIRST statement of `MAIN()`.
//   - Helper does NOT wrap any "BIG init" (`compute_kernel_hw_startup`,
//     `compute_kernel_hw_startup`, `mm_init`, `reduce_init`).
//   - Helper owns per-element init only — `add_init`, `*_tile_init`,
//     `bcast_init`, `copy_init`, `reconfig_data_format_*`,
//     `tile_regs_*` lifecycle.
//   - Per `compute_kernel_hw_startup.h:26-30`, mid-`MAIN()` boot is undefined.
//     Multi-stage kernels are the only exception (one boot per stage,
//     immediately before that stage's chain call).
// =============================================================================

// =============================================================================
// 11b. eltwise_chain — unified (Ht, Wt) walk with per-element broadcast indexing
//
// Walks an (Ht, Wt) tile grid (Ht=1 expresses the 1D case). Inner loop blocks W
// (block_size tiles per inner iter). Per-element tile mapping picks the tile index
// for each CB-reader: Block → flat (ht*Wt + wt), Row → wt, Col → ht,
// Scalar → 0.
// =============================================================================

namespace detail {

inline constexpr bool eltwise_chain_skip_compute_v = CKL_ELTWISE_CHAIN_SKIP_COMPUTE != 0;

// Skip-compute on Quasar. The hardware orders a tile-counter POP or PUSH after its WAIT only across a real TDMA on
// the same thread (TEN-4746 / #48552): a pop with no unpack since its wait_front, or a push with no pack since its
// reserve_back, can retire before the wait has resolved. ttsim (v1.15.0 on) can stop on such a push
// (tile_counter_check_pass), and the LLK TDMA guard (LLK asserts, --dev) stops on either. So in skip mode the chain
// still issues the hardware's no-op TDMA wherever the real build unpacks or packs: one dummy_unpack per unpacked
// operand tile and one dummy_pack per packed tile, each on the buffer whose wait it orders. They move no data. WH/BH
// have no such rule, and their skip build issues no TDMA.
#ifdef ARCH_QUASAR
inline constexpr bool eltwise_chain_skip_orders_tdma_v = eltwise_chain_skip_compute_v;
#else
inline constexpr bool eltwise_chain_skip_orders_tdma_v = false;
#endif

// The no-op unpacks standing in for one tile of a CB reader: one per buffer it unpacks from.
template <class ElemT>
ALWI void emit_skip_unpack([[maybe_unused]] const ElemT& elem) {
#ifdef ARCH_QUASAR
    dummy_unpack(input_a_buffer(elem).get_id());
    if constexpr (is_binary_fpu_op_v<ElemT>) {
        if constexpr (!ElemT::same_dfb) {
            dummy_unpack(input_b_buffer(elem).get_id());
        }
    }
#endif
}

// The no-op pack standing in for one packed tile.
template <class ElemT>
ALWI void emit_skip_pack([[maybe_unused]] const ElemT& elem) {
#ifdef ARCH_QUASAR
    dummy_pack(output_buffer(elem).get_id());
#endif
}

template <
    bool EmitMathInit,
    bool EmitSfpuInit,
    uint32_t SlotBase,
    uint32_t PrevA,
    uint32_t PrevB,
    uint32_t PrevP,
    bool PackHetero>
struct ComputeFacts {};

ALWI void elem_apply_compute(
    UnselectedElement, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}

template <
    class ElemT,
    bool EmitMathInit,
    bool EmitSfpuInit,
    uint32_t SlotBase,
    uint32_t PrevA,
    uint32_t PrevB,
    uint32_t PrevP,
    bool PackHetero>
ALWI void elem_apply_compute(
    SelectedElement<ElemT, ComputeFacts<EmitMathInit, EmitSfpuInit, SlotBase, PrevA, PrevB, PrevP, PackHetero>>
        selected,
    [[maybe_unused]] uint32_t i_flat,
    [[maybe_unused]] uint32_t ht,
    [[maybe_unused]] uint32_t wt,
    [[maybe_unused]] uint32_t inner_count,
    [[maybe_unused]] uint32_t block_sync_count,
    [[maybe_unused]] uint32_t chain_lane_width,
    [[maybe_unused]] uint32_t Ht,
    [[maybe_unused]] uint32_t Wt,
    // First DEST slot of the block, in tiles: 0 when the chain owns the window (slots are block-relative),
    // i_flat when it joined a caller's window (tile k uses slot k). See DestWindow.
    [[maybe_unused]] uint32_t window_base) {
    const ElemT& elem = selected.value;
    // Per-block streaming: pass chunk-local index `j` to exec so Block
    // returns the local CB-front offset (the just-waited window).
    [[maybe_unused]] constexpr bool use_local_idx = element_uses_per_block_index_v<ElemT>;
    if constexpr (is_runtime_conditional_sequence_op_v<ElemT>) {
        // In a Quasar skip build the taken branch still runs: its caller-managed readers emit their no-op unpacks,
        // and its other elements emit nothing.
        if constexpr (!eltwise_chain_skip_compute_v || eltwise_chain_skip_orders_tdma_v) {
            elem.template apply<SlotBase, PrevA, PrevB, PrevP, PackHetero>(
                i_flat, ht, wt, inner_count, chain_lane_width, Ht, Wt, window_base);
        }
    } else if constexpr (is_cb_reader_op_v<ElemT>) {
        // Per-block-iteration input waits — mutually exclusive by policy (Streaming forces
        // block_size 1, so per_tile and per_block never both fire). The Bulk upfront wait is NOT
        // here: it's hoisted once to the chain boundary (elem_wait_upfront, pre-loop fold), so it's
        // placed exactly once rather than re-issued per block-iter relying on idempotency.
        if constexpr (is_binary_fpu_op_v<ElemT>) {
            if constexpr (ElemT::AWait == WaitPolicy::PerTile && ElemT::AMapping != InputTileMapping::Col) {
                emit_wait<true>(input_a_buffer(elem), 1);
            } else if constexpr (ElemT::AWait == WaitPolicy::Cumulative) {
                emit_wait<true>(input_a_buffer(elem), i_flat + inner_count);
            } else if constexpr (ElemT::AWait == WaitPolicy::PerBlockSize) {
                emit_wait<true>(input_a_buffer(elem), block_sync_count);
            }
            if constexpr (!ElemT::same_dfb) {
                if constexpr (ElemT::BWait == WaitPolicy::PerTile && ElemT::BMapping != InputTileMapping::Col) {
                    emit_wait<true>(input_b_buffer(elem), 1);
                } else if constexpr (ElemT::BWait == WaitPolicy::Cumulative) {
                    emit_wait<true>(input_b_buffer(elem), i_flat + inner_count);
                } else if constexpr (ElemT::BWait == WaitPolicy::PerBlockSize) {
                    emit_wait<true>(input_b_buffer(elem), block_sync_count);
                }
            }
        } else {
            if constexpr (ElemT::Wait == WaitPolicy::PerTile && ElemT::Mapping != InputTileMapping::Col) {
                emit_wait<true>(input_a_buffer(elem), 1);
            } else if constexpr (ElemT::Wait == WaitPolicy::Cumulative) {
                emit_wait<true>(input_a_buffer(elem), i_flat + inner_count);
            } else if constexpr (ElemT::Wait == WaitPolicy::PerBlockSize) {
                emit_wait<true>(input_a_buffer(elem), block_sync_count);
            }
        }
        if constexpr (EmitMathInit && !eltwise_chain_skip_compute_v) {
            emit_pre_element_transitions<ElemT, PrevA, PrevB, PrevP, PackHetero>();
            elem.init();  // instance dispatch (see convention note above)
        }
        if constexpr (!eltwise_chain_skip_compute_v) {
            constexpr bool per_side = elem_needs_per_side_idx_v<ElemT>;
#pragma GCC unroll 0
            for (uint32_t j = 0; j < inner_count; ++j) {
                if constexpr (per_side) {
                    // Per-side path: chain hands both indices; element picks per operand.
                    elem.exec(
                        /*i_flat_local=*/j,
                        /*i_flat_abs=*/(i_flat + j),
                        ht,
                        /*wt_local=*/j,
                        /*wt_abs=*/(wt + j),
                        SlotBase + (window_base + j) * chain_lane_width);
                } else {
                    const uint32_t i_arg = use_local_idx ? j : (i_flat + j);
                    elem.exec(i_arg, ht, wt + j, SlotBase + (window_base + j) * chain_lane_width);
                }
            }
        } else if constexpr (eltwise_chain_skip_orders_tdma_v) {
#pragma GCC unroll 0
            for (uint32_t j = 0; j < inner_count; ++j) {
                emit_skip_unpack(elem);
            }
        }
        if constexpr (is_binary_fpu_op_v<ElemT>) {
            if constexpr (ElemT::APop == PopPolicy::PerTile && ElemT::AMapping != InputTileMapping::Col) {
                emit_pop<true>(input_a_buffer(elem), 1);
            } else if constexpr (ElemT::APop == PopPolicy::PerBlockSize) {
                emit_pop<true>(input_a_buffer(elem), block_sync_count);
            }
            if constexpr (!ElemT::same_dfb) {
                if constexpr (ElemT::BPop == PopPolicy::PerTile && ElemT::BMapping != InputTileMapping::Col) {
                    emit_pop<true>(input_b_buffer(elem), 1);
                } else if constexpr (ElemT::BPop == PopPolicy::PerBlockSize) {
                    emit_pop<true>(input_b_buffer(elem), block_sync_count);
                }
            }
        } else {
            if constexpr (ElemT::Pop == PopPolicy::PerTile && ElemT::Mapping != InputTileMapping::Col) {
                emit_pop<true>(input_a_buffer(elem), 1);
            } else if constexpr (ElemT::Pop == PopPolicy::PerBlockSize) {
                emit_pop<true>(input_a_buffer(elem), block_sync_count);
            }
        }
    } else if constexpr (is_dest_only_op_v<ElemT> && !eltwise_chain_skip_compute_v) {
        if constexpr (EmitSfpuInit && !is_prng_seed_op_v<ElemT>) {
            emit_pre_element_transitions<ElemT, PrevA, PrevB, PrevP, PackHetero>();
            elem.init();  // instance dispatch (see convention note above)
        }
        for (uint32_t j = 0; j < inner_count; ++j) {
            elem.exec(i_flat + j, SlotBase + (window_base + j) * chain_lane_width);
        }
    }
}

template <bool AnyPackRelu, uint32_t PrevPack, uint32_t LastPackCb, bool PackHetero, bool PackDfbsConsistent>
struct PackFacts {};

ALWI void elem_apply_pack(
    UnselectedElement, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}

template <class ElemT, bool AnyPackRelu, uint32_t PrevPack, uint32_t LastPackCb, bool PackHetero, bool PackDfbsConsistent>
ALWI void elem_apply_pack(
    SelectedElement<ElemT, PackFacts<AnyPackRelu, PrevPack, LastPackCb, PackHetero, PackDfbsConsistent>> selected,
    [[maybe_unused]] uint32_t i_flat,
    [[maybe_unused]] uint32_t ht,
    [[maybe_unused]] uint32_t wt,
    [[maybe_unused]] uint32_t inner_count,
    [[maybe_unused]] uint32_t block_sync_count,
    [[maybe_unused]] uint32_t chain_lane_width,
    [[maybe_unused]] uint32_t Ht,
    [[maybe_unused]] uint32_t Wt,
    [[maybe_unused]] uint32_t window_base) {  // as in elem_apply_compute
    const ElemT& elem = selected.value;
    [[maybe_unused]] constexpr bool use_local_idx = element_uses_per_block_index_v<ElemT>;
    // upfront reserve is emitted once before the loop (see eltwise_chain_impl)
    if constexpr (!eltwise_chain_skip_compute_v) {
        emit_per_stage_pack_reconfig(dfb_for_side<Side::Pack, ElemT>(), PrevPack, LastPackCb, PackHetero);
#ifdef ARCH_QUASAR
        // Quasar's packer writes to the L1 ring of the DFB the last pack init programmed
        // (pack_reconfig_data_format only changes the format). A chain that packs to one DFB points the
        // packer at it once before the loop; one that packs to several re-points it per pack site.
        if constexpr (!PackDfbsConsistent) {
            pack_init(ElemT::pack_dfb_id());
        }
#endif
    }
    if constexpr (ElemT::Reserve == ReservePolicy::PerTile) {
        emit_reserve<true>(output_buffer(elem), 1);
    } else if constexpr (ElemT::Reserve == ReservePolicy::PerBlockSize) {
        emit_reserve<true>(output_buffer(elem), block_sync_count);
    }
    if constexpr (AnyPackRelu && !eltwise_chain_skip_compute_v) {
        elem.configure_relu();
    }
    if constexpr (!eltwise_chain_skip_compute_v) {
#pragma GCC unroll 0
        for (uint32_t j = 0; j < inner_count; ++j) {
            const uint32_t i_arg = use_local_idx ? j : (i_flat + j);
            elem.exec(i_arg, ht, wt + j, (window_base + j) * chain_lane_width);
        }
    } else if constexpr (eltwise_chain_skip_orders_tdma_v) {
#pragma GCC unroll 0
        for (uint32_t j = 0; j < inner_count; ++j) {
            emit_skip_pack(elem);
        }
    }
    if constexpr (ElemT::Push == PushPolicy::PerTile) {
        emit_push<true>(output_buffer(elem), 1);
    } else if constexpr (ElemT::Push == PushPolicy::PerBlockSize) {
        emit_push<true>(output_buffer(elem), block_sync_count);
    }
}

ALWI void elem_apply_seed_first_l1_pack(UnselectedElement, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}

template <class ElemT>
ALWI void elem_apply_seed_first_l1_pack(
    SelectedElement<ElemT> selected,
    [[maybe_unused]] uint32_t i_flat,
    [[maybe_unused]] uint32_t ht,
    [[maybe_unused]] uint32_t wt,
    [[maybe_unused]] uint32_t j,
    [[maybe_unused]] uint32_t chain_lane_width) {
    if constexpr (!eltwise_chain_skip_compute_v) {
        constexpr bool use_local_idx = element_uses_per_block_index_v<ElemT>;
        const uint32_t i_arg = use_local_idx ? j : (i_flat + j);
        selected.value.exec(i_arg, ht, wt + j, j * chain_lane_width);
    } else if constexpr (eltwise_chain_skip_orders_tdma_v) {
        emit_skip_pack(selected.value);
    }
}

ALWI void emit_wait_upfront(UnselectedElement, uint32_t, uint32_t) {}

template <class E>
ALWI void emit_wait_upfront(SelectedElement<E> selected, uint32_t Ht, uint32_t Wt) {
    const E& e = selected.value;
    if constexpr (is_binary_fpu_op_v<E>) {
        if constexpr (E::same_dfb) {
            const uint32_t base_a = tile_base_value<E::AddressingA>(e.a.tile_base);
            const uint32_t base_b = tile_base_value<E::AddressingB>(e.b.tile_base);
            const uint32_t base = base_a > base_b ? base_a : base_b;
            if constexpr (E::AWait == WaitPolicy::Upfront && E::APop == PopPolicy::PerTile) {
                emit_wait<true>(input_a_buffer(e), Ht * Wt + base);
            } else if constexpr (E::AWait == WaitPolicy::Upfront) {
                emit_wait<true>(input_a_buffer(e), detail::window<E::AMapping>(Ht, Wt) + base);
            }
        } else {
            if constexpr (E::AWait == WaitPolicy::Upfront && E::APop == PopPolicy::PerTile) {
                emit_wait<true>(input_a_buffer(e), Ht * Wt + tile_base_value<E::AddressingA>(e.a.tile_base));
            } else if constexpr (E::AWait == WaitPolicy::Upfront) {
                emit_wait<true>(
                    input_a_buffer(e),
                    detail::window<E::AMapping>(Ht, Wt) + tile_base_value<E::AddressingA>(e.a.tile_base));
            }
            if constexpr (E::BWait == WaitPolicy::Upfront && E::BPop == PopPolicy::PerTile) {
                emit_wait<true>(input_b_buffer(e), Ht * Wt + tile_base_value<E::AddressingB>(e.b.tile_base));
            } else if constexpr (E::BWait == WaitPolicy::Upfront) {
                emit_wait<true>(
                    input_b_buffer(e),
                    detail::window<E::BMapping>(Ht, Wt) + tile_base_value<E::AddressingB>(e.b.tile_base));
            }
        }
    } else if constexpr (is_cb_reader_op_v<E>) {
        if constexpr (E::Wait == WaitPolicy::Upfront && E::Pop == PopPolicy::PerTile) {
            emit_wait<true>(input_a_buffer(e), Ht * Wt + tile_base_value<E::Addressing>(e.tile_base));
        } else if constexpr (E::Wait == WaitPolicy::Upfront) {
            emit_wait<true>(
                input_a_buffer(e), detail::window<E::Mapping>(Ht, Wt) + tile_base_value<E::Addressing>(e.tile_base));
        }
    }
}

ALWI void emit_reserve_upfront(UnselectedElement, uint32_t, uint32_t) {}

template <class E>
ALWI void emit_reserve_upfront(SelectedElement<E> selected, uint32_t Ht, uint32_t Wt) {
    const E& e = selected.value;
    if constexpr (E::Reserve == ReservePolicy::Upfront) {
        emit_reserve<true>(output_buffer(e), (Ht * Wt) + tile_base_value<E::Addressing>(e.tile_base));
    } else if constexpr (E::Reserve == ReservePolicy::OneUpfront) {
        emit_reserve<true>(output_buffer(e), 1);
    }
}

ALWI void emit_pop_at_end(UnselectedElement, uint32_t, uint32_t) {}

template <class E>
ALWI void emit_pop_at_end(SelectedElement<E> selected, uint32_t Ht, uint32_t Wt) {
    const E& e = selected.value;
    if constexpr (is_binary_fpu_op_v<E>) {
        if constexpr (E::same_dfb) {
            if constexpr (E::APop == PopPolicy::AtEnd) {
                const uint32_t base_a = tile_base_value<E::AddressingA>(e.a.tile_base);
                const uint32_t base_b = tile_base_value<E::AddressingB>(e.b.tile_base);
                const uint32_t base = base_a > base_b ? base_a : base_b;
                emit_pop<true>(input_a_buffer(e), detail::window<E::AMapping>(Ht, Wt) + base);
            }
        } else {
            if constexpr (E::APop == PopPolicy::AtEnd) {
                emit_pop<true>(
                    input_a_buffer(e),
                    detail::window<E::AMapping>(Ht, Wt) + tile_base_value<E::AddressingA>(e.a.tile_base));
            }
            if constexpr (E::BPop == PopPolicy::AtEnd) {
                emit_pop<true>(
                    input_b_buffer(e),
                    detail::window<E::BMapping>(Ht, Wt) + tile_base_value<E::AddressingB>(e.b.tile_base));
            }
        }
    } else if constexpr (is_cb_reader_op_v<E>) {
        if constexpr (E::Pop == PopPolicy::AtEnd) {
            emit_pop<true>(
                input_a_buffer(e), detail::window<E::Mapping>(Ht, Wt) + tile_base_value<E::Addressing>(e.tile_base));
        }
    }
}

ALWI void emit_push_at_end(UnselectedElement, uint32_t, uint32_t) {}

template <class E>
ALWI void emit_push_at_end(SelectedElement<E> selected, uint32_t Ht, uint32_t Wt) {
    const E& e = selected.value;
    if constexpr (E::Push == PushPolicy::AtEnd) {
        emit_push<true>(output_buffer(e), (E::walk ? (Ht * Wt) : 1u) + tile_base_value<E::Addressing>(e.tile_base));
    } else if constexpr (E::Push == PushPolicy::OneAtEnd) {
        emit_push<true>(output_buffer(e), 1);
    }
}

// Row-stream inputs (PerTile + Col) wait/pop one front tile per grid row; PerOuter outputs
// reserve/push one window per grid row. Elements without such an operand are unselected.
ALWI void emit_wait_per_row(UnselectedElement) {}

template <class E>
ALWI void emit_wait_per_row(SelectedElement<E> selected) {
    emit_wait<wait_a_per_row_of<E>()>(input_a_buffer(selected.value), 1);
    if constexpr (wait_b_per_row_of<E>()) {
        emit_wait<true>(input_b_buffer(selected.value), 1);
    }
}

ALWI void emit_pop_per_row(UnselectedElement) {}

template <class E>
ALWI void emit_pop_per_row(SelectedElement<E> selected) {
    emit_pop<pop_a_per_row_of<E>()>(input_a_buffer(selected.value), 1);
    if constexpr (pop_b_per_row_of<E>()) {
        emit_pop<true>(input_b_buffer(selected.value), 1);
    }
}

ALWI void emit_reserve_per_outer(UnselectedElement, uint32_t) {}

template <class E>
ALWI void emit_reserve_per_outer(SelectedElement<E> selected, uint32_t count) {
    emit_reserve<true>(output_buffer(selected.value), count);
}

ALWI void emit_push_per_outer(UnselectedElement, uint32_t) {}

template <class E>
ALWI void emit_push_per_outer(SelectedElement<E> selected, uint32_t count) {
    emit_push<true>(output_buffer(selected.value), count);
}

}  // namespace detail

// eltwise_chain_impl — the walk. InitReconfigOwner::Chain (default) emits the chain's one-time setup
// (pack boot init + the uniform math-MOP / SFPU init + their srca/srcb reconfig) before walking.
// InitReconfigOwner::Caller skips ALL of it: the caller emitted the chain's whole one-time setup itself,
// once, before its own loop, so this call is pure per-tile compute. InitReconfigOwner is about WHO emits
// the hoistable setup — it never changes which init is hoistable (that's deduced from uniformity).
// DestWindow::Chain (default) owns the DEST window per block; Join / JoinAndPack compute in a window the
// caller acquired, with tile k in slot k (see the DestWindow enum doc in chain.hpp).
template <
    InitReconfigOwner Owner = InitReconfigOwner::Chain,
    DestWindow Window = DestWindow::Chain,
    std::size_t... Is,
    class... Es>
ALWI void eltwise_chain_impl([[maybe_unused]] std::index_sequence<Is...> indices, IterationShape shape, Es... elts) {
    using Chain = EltwiseChain<Es...>;
    static_assert(
        (is_classified_chain_element_v<Es> && ...),
        "eltwise_chain: every element must carry exactly one kind tag (CB reader, CB writer, or DEST-only); "
        "an unclassified element would silently no-op through every stage");
    static_assert(
        detail::ChainTraits<Es...>::any_dest_accumulation ==
            detail::ChainTraits<Es...>::any_dest_accumulation_lifecycle,
        "eltwise_chain: DEST accumulation must be enabled on both BinaryFpu and output(...)");
    static_assert(
        detail::ChainTraits<Es...>::dest_accumulation_modes_consistent,
        "eltwise_chain: BinaryFpu and output(...) must use the same DEST accumulation mode");
    static_assert(
        !detail::ChainTraits<Es...>::any_dest_accumulation ||
            detail::ChainTraits<Es...>::dest_accumulation_slot_count == 1,
        "eltwise_chain: DEST accumulation requires one sticky DEST slot");
    static_assert(
        !detail::ChainTraits<Es...>::any_dest_accumulation || detail::ChainTraits<Es...>::pack_writer_count == 1,
        "eltwise_chain: DEST accumulation requires exactly one PackTile");
    static_assert(
        !detail::ChainTraits<Es...>::any_dest_accumulation ||
            detail::ChainTraits<Es...>::dest_accumulation_pack_matches,
        "eltwise_chain: DEST accumulation PackTile must pack the sticky DEST slot");
    static_assert(
        !detail::ChainTraits<Es...>::any_dest_accumulation ||
            detail::ChainTraits<Es...>::all_writers_dest_accumulation_lifecycle,
        "eltwise_chain: DEST accumulation cannot mix ordinary and accumulating outputs");
    static_assert(
        detail::ChainTraits<Es...>::managed_dest_accumulation_lifecycles <= 1,
        "eltwise_chain: only one PackTile may manage the DEST-accumulation output lifecycle");
    static_assert(
        !detail::ChainTraits<Es...>::any_dest_accumulation ||
            detail::ChainTraits<Es...>::transient_lane_width < DEST_AUTO_LIMIT,
        "eltwise_chain: sticky D0 leaves insufficient DEST capacity for a transient lane");
    static_assert(
        chain_max_block_v<Chain> > 0, "eltwise_chain: an element's DEST footprint exceeds the available DEST capacity");
    static_assert(
        !detail::ChainTraits<Es...>::any_dest_accumulation || !detail::ChainTraits<Es...>::any_l1_accumulation,
        "eltwise_chain: DEST and L1 accumulation cannot be combined");
    static_assert(
        !detail::ChainTraits<Es...>::any_l1_accumulation || detail::ChainTraits<Es...>::pack_dfbs_consistent,
        "eltwise_chain: L1 accumulation requires one output CB");
    static_assert(
        !detail::ChainTraits<Es...>::any_l1_accumulation || detail::ChainTraits<Es...>::all_writers_l1_accumulation,
        "eltwise_chain: L1 accumulation cannot mix ordinary and accumulating PackTile elements");
    static_assert(
        detail::ChainTraits<Es...>::l1_accumulation_modes_consistent,
        "eltwise_chain: accumulating PackTile elements must use one L1 accumulation mode");
    static_assert(
        detail::ChainTraits<Es...>::managed_l1_accumulation_lifecycles <= 1,
        "eltwise_chain: only one PackTile may manage the L1-accumulation output lifecycle");
    static_assert(
        !chain_has_duplicate_upfront_cbs_v<Chain>,
        "eltwise_chain: a staged CB window shares its front with another reader that can pop it.");
    static_assert(
        !chain_pack_writes_collide_v<Chain>, "eltwise_chain: two PackTile elements collide on (dfb, dst_slot).");
    static_assert(
        (uint32_t{0} + ... + uint32_t{is_prng_seed_op_v<Es>}) <= 1,
        "eltwise_chain: RandTile and Dropout seed one shared hardware PRNG; use at most one PRNG-seeding element.");
    static_assert(
        !((false || ... || is_prng_seed_op_v<Es>) && (false || ... || is_sfpu_op_v<Es>)),
        "eltwise_chain: a PRNG-seeding element may be combined only with Fill and non-SFPU stages; "
        "mixed SFPU stages need a separate PRNG reconfiguration design.");
    static_assert(
        Owner == InitReconfigOwner::Chain || (!(false || ... || is_prng_seed_op_v<Es>)),
        "eltwise_chain: PRNG-seeding elements require InitReconfigOwner::Chain so the helper seeds the PRNG once.");
    // InitReconfigOwner::Caller means "the caller did the chain's whole one-time setup itself, once,
    // before the loop." That's only achievable if EVERY part of it is boot-hoistable: uniform
    // math MOP + SFPU init (so input/srca-srcb reconfig is boot-only) AND homogeneous pack CBs
    // (so output/pack reconfig is boot-only — no per-stage pack reconfig in the loop). Otherwise
    // some setup must re-emit per tile, the caller can't pre-do it once, and the knob silently
    // skips a needed init/reconfig — a footgun. Forbid it at compile time.
    static_assert(
        Owner == InitReconfigOwner::Chain ||
            (chain_hoist_math_mop_v<Chain> && chain_hoist_sfpu_v<Chain> && chain_hoist_pack_v<Chain>),
        "InitReconfigOwner::Caller requires a chain whose entire one-time setup is boot-hoistable "
        "(uniform math MOP + SFPU init AND homogeneous pack CBs) so that input AND output "
        "reconfig are boot-only and nothing self-emits per tile. This chain has setup that "
        "must re-emit per tile, so the caller cannot own it once — use InitReconfigOwner::Chain.");
    // Honesty: under InitReconfigOwner::Caller the chain emits NO reconfig at all (the caller owns the
    // setup), so enabled operand reconfig on any element is inert and lies about what runs inside
    // the helper. Require each input/output spec to disable it.
    static_assert(
        Owner == InitReconfigOwner::Chain || chain_no_reconfig_requested_v<Chain>,
        "InitReconfigOwner::Caller with enabled operand reconfig: under Caller the chain emits no "
        "reconfig (the caller owns the setup), so the setting is inert and misleading. Disable "
        "reconfig in every input/output spec — the caller's manual setup owns the format.");
    static_assert(
        Owner == InitReconfigOwner::Chain || ((!is_runtime_conditional_op_v<Es>) && ...),
        "InitReconfigOwner::Caller cannot be used with runtime-conditional elements because their "
        "selected init must execute inside each chain invocation.");
    // A joined chain lays tile k of the walk in DEST slot k, the caller's layout, so it cannot use the
    // lane-width, accumulation or per-outer machinery of the chain-owned window.
    constexpr bool joined = Window != DestWindow::Chain;
    static_assert(
        !joined || chain_lane_width_v<Chain> == 1,
        "eltwise_chain: DestWindow::Join/JoinAndPack requires lane width 1 (every element on Dst::D0): "
        "tile k of the walk uses DEST slot k, the caller's layout.");
    static_assert(
        !joined || !detail::ChainTraits<Es...>::any_dest_accumulation,
        "eltwise_chain: DestWindow::Join/JoinAndPack cannot be combined with DEST accumulation: the joined "
        "window is the accumulator.");
    static_assert(
        !joined || !detail::ChainTraits<Es...>::any_l1_accumulation,
        "eltwise_chain: DestWindow::Join/JoinAndPack cannot be combined with L1 accumulation.");
    static_assert(
        Window != DestWindow::Join || detail::ChainTraits<Es...>::pack_writer_count == 0,
        "eltwise_chain: DestWindow::Join cannot contain a PackTile: the caller still holds DEST and has not "
        "committed it. Use DestWindow::JoinAndPack to pack and release the window.");
    static_assert(
        Window != DestWindow::JoinAndPack || detail::ChainTraits<Es...>::pack_writer_count >= 1,
        "eltwise_chain: DestWindow::JoinAndPack requires at least one PackTile.");
    static_assert(
        !joined || !(false || ... || (detail::ChainTraits<Es...>::d[Is].reserve_per_outer ||
                                      detail::ChainTraits<Es...>::d[Is].push_per_outer)),
        "eltwise_chain: DestWindow::Join/JoinAndPack does not support a PerOuter output reserve or push: "
        "the pack walk is separate from the compute walk.");
    // An empty walk is a valid no-op.  Return before any init or DFB lifecycle operation: an
    // upfront wait/reserve for zero tiles is not merely redundant, it can consume a caller-owned
    // window that the chain was asked not to touch.
    if (shape.Ht == 0 || shape.Wt == 0) {
        if constexpr (Window == DestWindow::JoinAndPack) {
            // JoinAndPack always closes the caller's window, even with nothing to pack.
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }
        return;
    }
    if constexpr ((detail::reserves_upfront_pushes_per_block<Es>() || ...)) {
        ASSERT(shape.tail_sync != BlockTailSync::FullBlock);
    }
    // Per-cohort hoist decisions: math-MOP init can be hoisted at boot even when SFPU isn't
    // uniform; the SFPU side then re-inits per tile.
    constexpr bool hoist_math = chain_hoist_math_mop_v<Chain>;
    constexpr bool hoist_sfpu = chain_hoist_sfpu_v<Chain>;
    if constexpr (Owner == InitReconfigOwner::Chain && !detail::eltwise_chain_skip_compute_v) {
#ifdef ARCH_QUASAR
        // See elem_apply_pack: point the packer at the chain's only output DFB. A previous helper or
        // raw pack may have left it on another DFB. pack_init programs the DFB's own format, so it goes
        // before the format reconfig below.
        if constexpr (
            detail::ChainTraits<Es...>::pack_dfbs_consistent &&
            detail::ChainTraits<Es...>::first_pack_dfb != INVALID_DFB) {
            pack_init(detail::ChainTraits<Es...>::first_pack_dfb);
        }
#endif
        (detail::elem_pack_init(detail::select_element<
                                is_pack_tile_op_v<Es>,
                                detail::TransitionFacts<
                                    detail::ChainTraits<Es...>::prev.srca[Is],
                                    detail::ChainTraits<Es...>::prev.srcb[Is],
                                    detail::ChainTraits<Es...>::prev.pack[Is],
                                    detail::ChainTraits<Es...>::pack_hetero>>(elts)),
         ...);
        (detail::hoist_compute_init_one(
             detail::select_element < (is_math_mop_op_v<Es> && hoist_math) ||
                 ((is_dest_only_op_v<Es> && !is_prng_seed_op_v<Es>) && hoist_sfpu),
             detail::TransitionFacts < detail::ChainTraits<Es...>::prev.srca[Is],
             detail::ChainTraits<Es...>::prev.srcb[Is],
             detail::ChainTraits<Es...>::prev.pack[Is],
             detail::ChainTraits<Es...>::pack_hetero >> (elts)),
         ...);
        // Seed last, after Fill and ordinary one-time setup. The seed must remain live across every
        // block, so PRNG seeders never participate in the per-block SFPU-init fallback.
        (detail::hoist_compute_init_one(detail::select_element<
                                        is_prng_seed_op_v<Es>,
                                        detail::TransitionFacts<
                                            detail::ChainTraits<Es...>::prev.srca[Is],
                                            detail::ChainTraits<Es...>::prev.srcb[Is],
                                            detail::ChainTraits<Es...>::prev.pack[Is],
                                            detail::ChainTraits<Es...>::pack_hetero>>(elts)),
         ...);
    }
    constexpr uint32_t chain_lane_w = detail::ChainTraits<Es...>::any_dest_accumulation
                                          ? chain_transient_lane_width_v<Chain>
                                          : chain_lane_width_v<Chain>;
    // Normalize a zero block size so the outer walk makes forward progress.
    uint32_t block_size = shape.block_tiles == 0 ? 1 : shape.block_tiles;
    const bool synchronize_full_blocks = shape.tail_sync == BlockTailSync::FullBlock;
    if constexpr (!chain_supports_block_v<Chain>) {
        ASSERT(!synchronize_full_blocks || block_size == 1);
        block_size = 1;
    } else {
        constexpr uint32_t max_block = chain_max_block_v<Chain>;
        ASSERT(!synchronize_full_blocks || block_size <= max_block);
        if (block_size > max_block) {
            block_size = max_block;
        }
    }

    const uint32_t Ht = shape.Ht;
    const uint32_t Wt = shape.Wt;
    if constexpr (joined) {
        // Joined, the slot follows the tile, so the whole shape must fit in the caller's window.
        ASSERT(Ht * Wt * chain_lane_w <= DEST_AUTO_LIMIT);
    }

    (detail::emit_wait_upfront(detail::select_element<detail::waits_upfront<Es>()>(elts), Ht, Wt), ...);
    (detail::emit_reserve_upfront(detail::select_element<detail::reserves_upfront<Es>()>(elts), Ht, Wt), ...);

    constexpr DestAccumulation dest_accumulation_mode = detail::ChainTraits<Es...>::dest_accumulation_mode;
    constexpr bool dest_accumulation = dest_accumulation_mode != DestAccumulation::Disabled;
    constexpr bool per_row_dest_accumulation = dest_accumulation_mode == DestAccumulation::PerRow;
    constexpr bool whole_shape_dest_accumulation = dest_accumulation_mode == DestAccumulation::WholeShape;
    if constexpr (detail::ChainTraits<Es...>::any_l1_accumulation && !detail::eltwise_chain_skip_compute_v) {
        pack_reconfig_l1_acc(detail::ChainTraits<Es...>::any_seed_first_l1_accumulation ? 0 : 1);
    }
    if constexpr (whole_shape_dest_accumulation) {
        tile_regs_acquire();
    }
    for (uint32_t ht = 0; ht < Ht; ++ht) {
        const uint32_t row_base = ht * Wt;
        (detail::emit_wait_per_row(
             detail::select_element < detail::ChainTraits<Es...>::d[Is].wait_a_per_row ||
             detail::ChainTraits<Es...>::d[Is].wait_b_per_row > (elts)),
         ...);
        if constexpr (per_row_dest_accumulation) {
            (detail::emit_reserve_per_outer(
                 detail::select_element<detail::ChainTraits<Es...>::d[Is].reserve_per_outer>(elts), 1),
             ...);
            tile_regs_acquire();
        } else if constexpr (!dest_accumulation) {
            (detail::emit_reserve_per_outer(
                 detail::select_element<detail::ChainTraits<Es...>::d[Is].reserve_per_outer>(elts), Wt),
             ...);
        }
        for (uint32_t wt_base = 0; wt_base < Wt;) {
            const uint32_t inner_count = (wt_base + block_size <= Wt) ? block_size : (Wt - wt_base);
            const uint32_t block_sync_count = synchronize_full_blocks ? block_size : inner_count;
            const uint32_t i_flat = row_base + wt_base;
            if constexpr (!dest_accumulation && !joined) {
                tile_regs_acquire();
            }
            (detail::elem_apply_compute(
                 detail::select_element<
                     detail::participates_in_compute_v<Es>,
                     detail::ComputeFacts<
                         !hoist_math,
                         !hoist_sfpu,
                         dest_accumulation ? 1 : 0,
                         detail::ChainTraits<Es...>::prev.srca[Is],
                         detail::ChainTraits<Es...>::prev.srcb[Is],
                         detail::ChainTraits<Es...>::prev.pack[Is],
                         detail::ChainTraits<Es...>::pack_hetero>>(elts),
                 i_flat,
                 ht,
                 wt_base,
                 inner_count,
                 block_sync_count,
                 chain_lane_w,
                 Ht,
                 Wt,
                 joined ? i_flat : 0),
             ...);
            if constexpr (!dest_accumulation && !joined) {
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (detail::ChainTraits<Es...>::any_seed_first_l1_accumulation) {
                    for (uint32_t j = 0; j < inner_count; ++j) {
                        (detail::elem_apply_seed_first_l1_pack(
                             detail::select_element<is_pack_tile_op_v<Es>>(elts), i_flat, ht, wt_base, j, chain_lane_w),
                         ...);
                        if constexpr (!detail::eltwise_chain_skip_compute_v) {
                            if (i_flat == 0 && j == 0) {
                                pack_reconfig_l1_acc(1);
                            }
                        }
                    }
                } else {
                    (detail::elem_apply_pack(
                         detail::select_element<
                             is_pack_tile_op_v<Es>,
                             detail::PackFacts<
                                 detail::ChainTraits<Es...>::any_pack_relu,
                                 detail::ChainTraits<Es...>::prev.pack[Is],
                                 detail::ChainTraits<Es...>::last_pack_cb,
                                 detail::ChainTraits<Es...>::pack_hetero,
                                 detail::ChainTraits<Es...>::pack_dfbs_consistent>>(elts),
                         i_flat,
                         ht,
                         wt_base,
                         inner_count,
                         block_sync_count,
                         chain_lane_w,
                         Ht,
                         Wt,
                         0),
                     ...);
                }
                tile_regs_release();
            }
            wt_base += inner_count;
        }
        if constexpr (per_row_dest_accumulation) {
            tile_regs_commit();
            tile_regs_wait();
            (detail::elem_apply_pack(
                 detail::select_element<
                     is_pack_tile_op_v<Es>,
                     detail::PackFacts<
                         detail::ChainTraits<Es...>::any_pack_relu,
                         detail::ChainTraits<Es...>::prev.pack[Is],
                         detail::ChainTraits<Es...>::last_pack_cb,
                         detail::ChainTraits<Es...>::pack_hetero,
                         detail::ChainTraits<Es...>::pack_dfbs_consistent>>(elts),
                 row_base,
                 ht,
                 0,
                 1,
                 1,
                 0,
                 Ht,
                 Wt,
                 0),
             ...);
            tile_regs_release();
            (detail::emit_push_per_outer(
                 detail::select_element<detail::ChainTraits<Es...>::d[Is].push_per_outer>(elts), 1),
             ...);
        } else if constexpr (!dest_accumulation) {
            (detail::emit_push_per_outer(
                 detail::select_element<detail::ChainTraits<Es...>::d[Is].push_per_outer>(elts), Wt),
             ...);
        }
        (detail::emit_pop_per_row(
             detail::select_element < detail::ChainTraits<Es...>::d[Is].pop_a_per_row ||
             detail::ChainTraits<Es...>::d[Is].pop_b_per_row > (elts)),
         ...);
    }
    if constexpr (Window == DestWindow::JoinAndPack) {
        // The caller's window now holds every tile of the shape, tile k in slot k. Close it and pack it
        // with a second walk over the same blocks, so per-tile and per-block output lifecycles match Chain.
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t ht = 0; ht < Ht; ++ht) {
            const uint32_t row_base = ht * Wt;
            for (uint32_t wt_base = 0; wt_base < Wt;) {
                const uint32_t inner_count = (wt_base + block_size <= Wt) ? block_size : (Wt - wt_base);
                const uint32_t block_sync_count = synchronize_full_blocks ? block_size : inner_count;
                const uint32_t i_flat = row_base + wt_base;
                (detail::elem_apply_pack(
                     detail::select_element<
                         is_pack_tile_op_v<Es>,
                         detail::PackFacts<
                             detail::ChainTraits<Es...>::any_pack_relu,
                             detail::ChainTraits<Es...>::prev.pack[Is],
                             detail::ChainTraits<Es...>::last_pack_cb,
                             detail::ChainTraits<Es...>::pack_hetero,
                             detail::ChainTraits<Es...>::pack_dfbs_consistent>>(elts),
                     i_flat,
                     ht,
                     wt_base,
                     inner_count,
                     block_sync_count,
                     chain_lane_w,
                     Ht,
                     Wt,
                     i_flat),
                 ...);
                wt_base += inner_count;
            }
        }
        tile_regs_release();
    }
    if constexpr (whole_shape_dest_accumulation) {
        tile_regs_commit();
        tile_regs_wait();
        (detail::elem_apply_pack(
             detail::select_element<
                 is_pack_tile_op_v<Es>,
                 detail::PackFacts<
                     detail::ChainTraits<Es...>::any_pack_relu,
                     detail::ChainTraits<Es...>::prev.pack[Is],
                     detail::ChainTraits<Es...>::last_pack_cb,
                     detail::ChainTraits<Es...>::pack_hetero,
                     detail::ChainTraits<Es...>::pack_dfbs_consistent>>(elts),
             0,
             0,
             0,
             1,
             1,
             0,
             Ht,
             Wt,
             0),
         ...);
        tile_regs_release();
    }
    if constexpr (detail::ChainTraits<Es...>::any_l1_accumulation && !detail::eltwise_chain_skip_compute_v) {
        pack_reconfig_l1_acc(0);
    }

    if constexpr (detail::ChainTraits<Es...>::any_pack_relu && !detail::eltwise_chain_skip_compute_v) {
        pack_relu_config(ReluConfig::none());
    }
    (detail::emit_pop_at_end(detail::select_element<detail::pops_at_end<Es>()>(elts), Ht, Wt), ...);
    (detail::emit_push_at_end(detail::select_element<detail::pushes_at_end<Es>()>(elts), Ht, Wt), ...);
}

// =============================================================================
// 11c. Public eltwise_chain — forwards every element straight to eltwise_chain_impl.
//
// A compile-time-disabled optional resolves to the shared, members-less,
// tag-less `DisabledChainElement`. Every op-kind trait (is_cb_reader / is_pack / is_dest_only / is_math_mop
// = std::is_base_of on a tag it lacks) is false for it, and every ElemDesc accessor is
// SFINAE-guarded (dfb_* gate on the op-kind, lane_width defaults to 1, etc.), so it reflects
// into a NEUTRAL ElemDesc — no CB, no reconfig, no pack, lane_width 1 — and every stage
// (planner, hoist, reconfig fold, per-tile loop) treats it as inert. It is transparent to
// the prev-CB sweep too: its NO_PREV_DFB sides never update the running prev, so a later
// element sees the same previous CB as if the marker were absent.
//
// Passing the marker through the folds leaves it inert and transparent to neighboring elements.
// =============================================================================

// Public entry. `InitReconfigOwner Owner` (default Chain) says who emits the chain's one-time setup:
// Chain = this call emits it; Caller = the caller emitted it once, outside its loop (see the
// InitReconfigOwner enum doc). It never changes which init is hoistable. `DestWindow Window` (default
// Chain) says who owns the DEST window (see the DestWindow enum doc). (Defaults live on the
// declaration in chain.hpp.)
template <InitReconfigOwner Owner, DestWindow Window, class... Es>
ALWI void eltwise_chain(IterationShape shape, Es... elts) {
    eltwise_chain_impl<Owner, Window>(std::index_sequence_for<Es...>{}, shape, elts...);
}

// =============================================================================
// 12. dfb_a_of / dfb_b_of / pack_dfb_of — single-element CB id deducers used by the
// collision-detection static_asserts (chain_has_duplicate_upfront_cbs_v,
// chain_pack_writes_collide_v). Caller-side hw_startup is the caller's
// responsibility — there is no deduced wrapper.
// =============================================================================

namespace detail {

template <class E>
constexpr uint32_t dfb_a_of() {
    if constexpr (is_cb_reader_op_v<E>) {
        static_assert(has_dfb_a<E>::value, "CbReader element must declare 'static constexpr uint32_t dfb_a_id()'");
        return E::dfb_a_id();
    } else {
        return INVALID_DFB;
    }
}

template <class E>
constexpr uint32_t dfb_b_of() {
    if constexpr (is_binary_fpu_op_v<E> || is_dest_reuse_binary_op_v<E>) {
        static_assert(
            has_dfb_b<E>::value, "Binary CbReader element must declare 'static constexpr uint32_t dfb_b_id()'");
        return E::dfb_b_id();
    } else {
        return INVALID_DFB;
    }
}

template <class E>
constexpr uint32_t pack_dfb_of() {
    if constexpr (is_pack_tile_op_v<E>) {
        static_assert(
            has_pack_dfb<E>::value, "CbWriter element must declare 'static constexpr uint32_t pack_dfb_id()'");
        return E::pack_dfb_id();
    } else {
        return INVALID_DFB;
    }
}

}  // namespace detail

}  // namespace compute_kernel_lib
