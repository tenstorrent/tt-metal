// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/workload/specification/tensor_spec_relaxations.hpp>

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt_stl/reflection.hpp>

namespace tt::tt_metal {

// File-local helpers. A NAMED namespace rather than an anonymous one: these translation units are
// built as a unity build, where two anonymous namespaces merge into one and same-named entities
// collide (or, worse, silently resolve to the wrong one).
namespace relaxation_fields {

// The TensorSpec fields a relaxation treats as load-bearing. Deriving that set -- including the
// precedence rule that dynamic_tensor_shape wins over match_padded_shape_only -- is the one piece
// of logic hash_tensorspec_with_relaxation and tensorspecs_match_with_relaxation must agree on, so
// it lives here once and both consult it. Their notions of equivalence therefore cannot drift.
//
// The relaxations are modifier flags rather than a mutually exclusive chain, so the load-bearing
// set is a product of the flags rather than one of a fixed list of modes. Naming the fields, not
// the modes, is what lets a new modifier be one line here plus one line in each consumer.
//
// The rest of tensor_layout -- dtype, page_config, and memory_config -- is load-bearing in every
// relaxed set, so it is implicit rather than a member (see layout_hash_except_alignment and
// layouts_match_except_alignment below).
struct PertinentFields {
    // The unrelaxed default is special: the whole TensorSpec is load-bearing, and is compared via
    // TensorSpec's own operator== rather than field-by-field. Kept distinct so the strict path
    // keeps exactly the behavior it has always had.
    bool whole_spec = false;

    // The TensorLayout alignment, the one component of tensor_layout a relaxation can free. It reaches
    // the TensorAccessor only through the padded shape and the ROW-MAJOR page size. Under padded-shape
    // matching both stay pinned, so freeing it moves nothing a CTA bakes. Under dynamic_tensor_shape it
    // opens no CTA to staleness that freeing the shape had not already opened, and page_size and
    // shard_distribution below still pin what those CTAs bake.
    bool alignment = false;

    bool logical_shape = false;
    bool padded_shape = false;
    bool logical_rank = false;

    // The unaligned page size. Pinning the UNALIGNED value is sound because the aligned value the
    // accessor carries is align(unaligned, allocator_alignment(buffer_type)), and buffer_type lives
    // in memory_config inside tensor_layout -- load-bearing everywhere -- so equal unaligned implies
    // equal aligned. It is merely conservative in the other direction: two widths that align to the
    // same value are rejected even though their CTA would have been identical. Loud, and the match
    // has no MeshDevice to compute the aligned value with anyway.
    bool page_size = false;

    // The sharded distribution geometry: the squeezed shard shape and the bank (core) list.
    //
    // Only pertinent where the shape is otherwise free. When the logical or padded shape is pinned
    // the geometry is pinned with it, since it is a pure function of that shape plus the shard spec
    // -- and memory_config, load-bearing everywhere, pins the shard spec.
    bool shard_distribution = false;

    // MemoryConfig::buffer_type() (e.g. DRAM vs L1). Pinned unless relax_buffer_type is set.
    bool buffer_type = false;
};

// Both functions below must consume every member; if one gains a term the other does not, they
// disagree silently and the whole point of deriving the set once is lost. Nothing in the language
// enforces that, so this fires on the edit that always accompanies a new term. It is a prompt, not
// a proof -- also extend the flag-combination sweep in the tensor_spec_relaxations unit tests, which is
// what actually detects a disagreement.
static_assert(
    sizeof(PertinentFields) == 8,
    "A PertinentFields member was added or removed. Wire the new term into BOTH "
    "hash_tensorspec_with_relaxation and tensorspecs_match_with_relaxation, then update this count.");

// The relaxed paths compare tensor_layout field by field, so that the alignment and buffer_type can
// be left out. TensorLayout's own operator== compares every field, so a field added to TensorLayout
// would be compared by the strict path but silently skipped by the relaxed ones.
static_assert(
    std::tuple_size_v<decltype(std::declval<const tt::tt_metal::TensorLayout&>().attribute_values())> == 4,
    "TensorLayout gained or lost a field. Add it to layout_hash_except_alignment_and_buffer_type and "
    "layouts_match_except_alignment_and_buffer_type, then update this count.");

static_assert(
    std::tuple_size_v<decltype(std::declval<const tt::tt_metal::MemoryConfig&>().attribute_values())> == 7,
    "MemoryConfig gained or lost a field. Update memory_config_hash_except_buffer_type and "
    "memory_configs_match_except_buffer_type, then update this count.");

ttsl::hash::hash_t memory_config_hash_except_buffer_type(const tt::tt_metal::MemoryConfig& mc) {
    const auto& [layout, /*buffer_type*/ _, shard_spec, nd_shard_spec, created_nd, per_core, range_lockstep] =
        mc.attribute_values();
    return ttsl::hash::hash_objects_with_default_seed(
        layout, shard_spec, nd_shard_spec, created_nd, per_core, range_lockstep);
}

bool memory_configs_match_except_buffer_type(
    const tt::tt_metal::MemoryConfig& a, const tt::tt_metal::MemoryConfig& b) {
    const auto& [a_layout, a_bt, a_shard, a_nd_shard, a_created_nd, a_per_core, a_range] = a.attribute_values();
    const auto& [b_layout, b_bt, b_shard, b_nd_shard, b_created_nd, b_per_core, b_range] = b.attribute_values();
    (void)a_bt;
    (void)b_bt;
    return a_layout == b_layout && a_shard == b_shard && a_nd_shard == b_nd_shard && a_created_nd == b_created_nd &&
           a_per_core == b_per_core && a_range == b_range;
}

// tensor_layout minus its alignment and memory_config.buffer_type: the floor every relaxed set pins.
ttsl::hash::hash_t layout_hash_except_alignment_and_buffer_type(const tt::tt_metal::TensorLayout& layout) {
    return ttsl::hash::hash_objects_with_default_seed(
        layout.get_data_type(),
        layout.get_page_config(),
        memory_config_hash_except_buffer_type(layout.get_memory_config()));
}

bool layouts_match_except_alignment_and_buffer_type(
    const tt::tt_metal::TensorLayout& a, const tt::tt_metal::TensorLayout& b) {
    return a.get_data_type() == b.get_data_type() && a.get_page_config() == b.get_page_config() &&
           memory_configs_match_except_buffer_type(a.get_memory_config(), b.get_memory_config());
}

PertinentFields pertinent_fields(const TensorSpecRelaxations& relaxation) {
    if (relaxation.dynamic_tensor_shape) {
        // Per-dim shape values are free. The rank and the alignment stay load-bearing unless they too
        // are relaxed, and the sharded distribution geometry is load-bearing either way -- see
        // shard_distribution.
        return PertinentFields{
            .alignment = !relaxation.relax_tensor_layout_alignment,
            .logical_rank = !relaxation.relax_logical_rank,
            .page_size = relaxation.match_page_size,
            .shard_distribution = true,
            .buffer_type = !relaxation.relax_buffer_type,
        };
    }
    if (relaxation.match_padded_shape_only) {
        // The padded shape is pinned. The alignment is too, unless relaxed: the tensor argument may then
        // reach the same padded shape from a different logical shape and alignment.
        return PertinentFields{
            .alignment = !relaxation.relax_tensor_layout_alignment,
            .padded_shape = true,
            .buffer_type = !relaxation.relax_buffer_type,
        };
    }
    if (relaxation.relax_buffer_type) {
        // Buffer type alone is relaxed: logical shape and alignment remain pinned.
        return PertinentFields{
            .alignment = true,
            .logical_shape = true,
            .buffer_type = false,
        };
    }
    // relax_logical_rank is inert on its own, as its doc states: neither the strict comparison nor
    // padded-shape matching carries a separable rank term that dropping it could loosen. Note what
    // padded-shape matching does to the rank, which is not quite "pins it": a padded_shape's rank is
    // max(logical rank, alignment rank), so it pins every rank at or above the alignment rank -- the
    // ordinary case -- while already tolerating, with nobody opting in, the rank changes the padding
    // absorbs below it (with TILE's rank-2 default alignment, rank 1 against rank 2).
    //
    // relax_tensor_layout_alignment is inert under strict matching, by choice. There a freed alignment
    // could change the padded shape, and with it the page count, which a strict-mode op is entitled
    // to bake. An op that wants the alignment free at a fixed padded shape says so with
    // match_padded_shape_only.
    return PertinentFields{.whole_spec = true};
}

// The sharded distribution geometry a TensorSpec resolves to, or nullopt when it is interleaved.
//
// Why this has to be part of the equivalence class. For a sharded TensorParameter the CTA payload
// bakes the WHOLE geometry from the declared spec -- squeezed rank, num_banks, squeezed shard shape,
// packed bank coordinates -- and only tensor_shape_in_pages is re-emitted per dispatch as CRTA words
// (ResolveTensorParameterStaticCTAs / EmitBindingCrtaValues). But squeeze_shape_ranks decides its
// merges from the tensor AND shard shape VALUES, so a shape change dynamic_tensor_shape permits can
// move the geometry underneath those CTAs. The device then divides and mods the page coordinate by a
// stale shard shape (tensor_accessor.h) and silently addresses the wrong memory. Two specs are
// interchangeable only if the geometry they resolve to agrees.
//
// shard_shape_in_pages and cores together cover everything baked: squeeze_shape_ranks pushes to the
// tensor and shard shapes in lockstep so their ranks are always equal (hence pinning the shard shape
// pins the squeezed rank), and num_banks is cores().size(). The bank list needs pinning in its own
// right -- under GRID_2D it is computed from the UNsqueezed shapes, so it can go stale even when the
// squeeze output is identical.
std::optional<BufferDistributionSpec> shard_distribution_of(const tt::tt_metal::TensorSpec& spec) {
    if (!spec.memory_config().is_sharded()) {
        return std::nullopt;
    }
    return spec.compute_buffer_sharding_args().buffer_distribution_spec();
}

}  // namespace relaxation_fields

// Return type spelled std::uint64_t to match the public header (== ttsl::hash::hash_t); the body
// works in ttsl::hash and its combiners, which is why reflection.hpp is included here, not there.
std::uint64_t hash_tensorspec_with_relaxation(
    const tt::tt_metal::TensorSpec& spec, const TensorSpecRelaxations& relaxation) {
    // Hash exactly the load-bearing fields, so two specs that match under the relaxation hash
    // equally. Mirror tensorspecs_match_with_relaxation below term for term.
    const relaxation_fields::PertinentFields fields = relaxation_fields::pertinent_fields(relaxation);
    if (fields.whole_spec) {
        // logical_shape + tensor_layout are TensorSpec's own reflected attributes, so this is
        // equivalent to hashing the whole spec. The three members it does NOT reflect
        // (cached_padded_shape_, cached_logical_2d_shape_, cached_physical_shape_) are pure
        // functions of these two, which is also what lets the strict match below compare all five
        // via operator== while this hashes two, without breaking match => equal hash.
        //
        // CAUTION: this hashes the same FIELDS as TTNN's default hash of a TensorSpec, but does not
        // produce the same VALUE. A reflected struct's fold starts at 0 (reflection.hpp, the
        // supports_compile_time_attributes branch) whereas this seeds at DEFAULT_SEED. The
        // equivalence relation is identical; the number is not. Do not treat the no-relaxation case
        // as a drop-in for the default TensorSpec hash -- mixing the two in one key silently
        // compares values that were never meant to line up.
        return ttsl::hash::hash_objects_with_default_seed(spec.logical_shape(), spec.tensor_layout());
    }
    ttsl::hash::hash_t hash =
        relaxation_fields::layout_hash_except_alignment_and_buffer_type(spec.tensor_layout());
    if (fields.buffer_type) {
        hash = ttsl::hash::hash_objects(hash, spec.tensor_layout().get_memory_config().buffer_type());
    }
    if (fields.alignment) {
        hash = ttsl::hash::hash_objects(hash, spec.tensor_layout().get_alignment());
    }
    if (fields.logical_shape) {
        hash = ttsl::hash::hash_objects(hash, spec.logical_shape());
    }
    if (fields.padded_shape) {
        hash = ttsl::hash::hash_objects(hash, spec.padded_shape());
    }
    if (fields.logical_rank) {
        hash = ttsl::hash::hash_objects(hash, spec.logical_shape().rank());
    }
    if (fields.page_size) {
        hash = ttsl::hash::hash_objects(hash, spec.compute_page_size_bytes());
    }
    if (fields.shard_distribution) {
        // CoreCoord is a bare tt_xy_pair with no reflected hash, so fold the coordinates directly
        // rather than rely on hashing the vector.
        if (const std::optional<BufferDistributionSpec> dist = relaxation_fields::shard_distribution_of(spec);
            dist.has_value()) {
            hash = ttsl::hash::hash_objects(hash, dist->shard_shape_in_pages());
            for (const CoreCoord& core : dist->cores()) {
                hash = ttsl::hash::hash_objects(
                    hash, static_cast<std::uint32_t>(core.x), static_cast<std::uint32_t>(core.y));
            }
        }
    }
    return hash;
}

bool tensorspecs_match_with_relaxation(
    const tt::tt_metal::TensorSpec& a, const tt::tt_metal::TensorSpec& b, const TensorSpecRelaxations& relaxation) {
    // Compare exactly the load-bearing fields. This must compare fields, never hash equality: a
    // hash collision would otherwise report a false match -- the very failure the exact-comparison
    // key machinery exists to prevent.
    //
    // NOTE: ValidateTensorArgs (program_run_args.cpp) delegates its run-time accept/reject to this,
    // so validation and the program-cache hash share one definition of equivalence.
    const relaxation_fields::PertinentFields fields = relaxation_fields::pertinent_fields(relaxation);
    if (fields.whole_spec) {
        return a == b;
    }
    if (!relaxation_fields::layouts_match_except_alignment_and_buffer_type(a.tensor_layout(), b.tensor_layout())) {
        return false;
    }
    if (fields.buffer_type &&
        a.tensor_layout().get_memory_config().buffer_type() != b.tensor_layout().get_memory_config().buffer_type()) {
        return false;
    }
    if (fields.alignment && !(a.tensor_layout().get_alignment() == b.tensor_layout().get_alignment())) {
        return false;
    }
    if (fields.logical_shape && !(a.logical_shape() == b.logical_shape())) {
        return false;
    }
    if (fields.padded_shape && !(a.padded_shape() == b.padded_shape())) {
        return false;
    }
    if (fields.logical_rank && a.logical_shape().rank() != b.logical_shape().rank()) {
        return false;
    }
    if (fields.page_size && a.compute_page_size_bytes() != b.compute_page_size_bytes()) {
        return false;
    }
    if (fields.shard_distribution) {
        const std::optional<BufferDistributionSpec> a_dist = relaxation_fields::shard_distribution_of(a);
        const std::optional<BufferDistributionSpec> b_dist = relaxation_fields::shard_distribution_of(b);
        if (a_dist.has_value() != b_dist.has_value()) {
            return false;
        }
        if (a_dist.has_value()) {
            if (!(a_dist->shard_shape_in_pages() == b_dist->shard_shape_in_pages())) {
                return false;
            }
            if (a_dist->cores() != b_dist->cores()) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace tt::tt_metal
