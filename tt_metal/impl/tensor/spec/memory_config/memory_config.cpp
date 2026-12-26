// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>

#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>

#include "memory_config_impl.hpp"

namespace tt::tt_metal {

MemoryConfig::MemoryConfig() : impl_(std::make_unique<MemoryConfigImpl>()) {}

MemoryConfig::MemoryConfig(
    TensorMemoryLayout memory_layout, BufferType buffer_type, std::optional<ShardSpec> shard_spec) :
    impl_(std::make_unique<MemoryConfigImpl>(
        memory_layout, buffer_type, std::move(shard_spec), std::nullopt, /*created_with_nd_shard_spec=*/false)) {
    // Allocation (TensorSpec::compute_buffer_sharding_args) ignores the shard spec of an INTERLEAVED config, so
    // accepting one would silently drop it.
    TT_FATAL(
        memory_layout != TensorMemoryLayout::INTERLEAVED || !impl().shard_spec_.has_value(),
        "An INTERLEAVED MemoryConfig can't have a shard_spec; use a sharded memory_layout to shard the tensor");
}

MemoryConfig::MemoryConfig(BufferType buffer_type, std::optional<NdShardSpec> nd_shard_spec) {
    const bool created_with_nd_shard_spec = nd_shard_spec.has_value();
    impl_ = std::make_unique<MemoryConfigImpl>(
        created_with_nd_shard_spec ? TensorMemoryLayout::ND_SHARDED : TensorMemoryLayout::INTERLEAVED,
        buffer_type,
        std::nullopt,
        std::move(nd_shard_spec),
        created_with_nd_shard_spec);
}

MemoryConfig::~MemoryConfig() = default;

MemoryConfig::MemoryConfig(const MemoryConfig& other) :
    impl_(other.impl_ ? std::make_unique<MemoryConfigImpl>(*other.impl_) : nullptr) {}

MemoryConfig& MemoryConfig::operator=(const MemoryConfig& other) {
    if (this == &other) {
        return *this;
    }
    impl_ = other.impl_ ? std::make_unique<MemoryConfigImpl>(*other.impl_) : nullptr;
    return *this;
}

MemoryConfig::MemoryConfig(MemoryConfig&& other) noexcept = default;
MemoryConfig& MemoryConfig::operator=(MemoryConfig&& other) noexcept = default;

MemoryConfig::MemoryConfig(
    TensorMemoryLayout memory_layout,
    BufferType buffer_type,
    std::optional<ShardSpec> shard_spec,
    std::optional<NdShardSpec> nd_shard_spec,
    bool created_with_nd_shard_spec) :
    impl_(std::make_unique<MemoryConfigImpl>(
        memory_layout, buffer_type, std::move(shard_spec), std::move(nd_shard_spec), created_with_nd_shard_spec)) {}

MemoryConfigImpl& MemoryConfig::impl() {
    TT_FATAL(impl_ != nullptr, "MemoryConfig is in a moved-from state.");
    return *impl_;
}

const MemoryConfigImpl& MemoryConfig::impl() const {
    TT_FATAL(impl_ != nullptr, "MemoryConfig is in a moved-from state.");
    return *impl_;
}

TensorMemoryLayout MemoryConfig::memory_layout() const { return impl().memory_layout_; }

BufferType MemoryConfig::buffer_type() const { return impl().buffer_type_; }

const std::optional<ShardSpec>& MemoryConfig::shard_spec() const { return impl().shard_spec_; }

const std::optional<NdShardSpec>& MemoryConfig::nd_shard_spec() const { return impl().nd_shard_spec_; }

bool MemoryConfig::created_with_nd_shard_spec() const { return impl().created_with_nd_shard_spec_; }

std::tuple<
    const TensorMemoryLayout&,
    const BufferType&,
    const std::optional<ShardSpec>&,
    const std::optional<NdShardSpec>&,
    const bool&,
    const bool&,
    const bool&>
MemoryConfig::attribute_values() const {
    return std::forward_as_tuple(
        impl().memory_layout_,
        impl().buffer_type_,
        impl().shard_spec_,
        impl().nd_shard_spec_,
        impl().created_with_nd_shard_spec_,
        impl().per_core_allocation_,
        impl().range_lockstep_allocation_);
}

bool MemoryConfig::is_sharded() const {
    switch (impl().memory_layout_) {
        case TensorMemoryLayout::HEIGHT_SHARDED:
        case TensorMemoryLayout::WIDTH_SHARDED:
        case TensorMemoryLayout::BLOCK_SHARDED:
        case TensorMemoryLayout::ND_SHARDED: return true;
        default: return false;
    }
}

bool MemoryConfig::is_l1() const {
    return impl().buffer_type_ == BufferType::L1 or impl().buffer_type_ == BufferType::L1_SMALL;
}

bool MemoryConfig::is_dram() const { return impl().buffer_type_ == BufferType::DRAM; }

bool operator==(const MemoryConfig& config_a, const MemoryConfig& config_b) {
    if (config_a.buffer_type() != config_b.buffer_type()) {
        return false;
    }
    // per_core_allocation changes allocator semantics -- each core gets an independent L1 address
    // instead of one lockstep address -- so two configs differing only in this flag are not
    // interchangeable and must not compare equal.
    if (experimental::per_core_allocation::is_per_core_allocation(config_a) !=
        experimental::per_core_allocation::is_per_core_allocation(config_b)) {
        return false;
    }
    // range_lockstep_allocation likewise changes allocator semantics -- the buffer still takes one
    // address, but the allocator only keeps it clear of per-core allocations on the cores the buffer
    // occupies -- so it is part of the config's identity too.
    if (experimental::range_lockstep_allocation::is_range_lockstep_allocation(config_a) !=
        experimental::range_lockstep_allocation::is_range_lockstep_allocation(config_b)) {
        return false;
    }
    // Compare only the authoritative shard spec based on creation path.
    // After creating a memory_config with an nd_shard_spec or a shard_spec,
    // when that memory_config gets passed into TensorSpec, TensorSpec auto-populates
    // the other spec (nd from legacy or legacy from nd shard spec), if an equivalent spec exists.
    // so the non-authoritative field can differ between a user-constructed MemoryConfig
    // and the tensor's generated MemoryConfig without there being a semantic difference.

    // E.g., If you create a memory_config with an nd_shard_spec, when you pass that memory_config to create a tensor,
    // a TensorSpec will be constructed with that memory config. If there is an equivalent shard_spec, the TensorSpec
    // infrastructure will auto-populate the shard_spec field with the equivalent shard_spec. When you then compare
    // the two memory_configs (the one you specified and the one the created Tensor has), they will be the same
    // semantically, but the memory_config returned by the Tensor will have a shard_spec field, while the one you
    // originally specified will not. The equality operator should test for semantic equality, not structural equality.

    // A config created with an nd_shard_spec is ND_SHARDED, but TensorSpec derives HEIGHT/WIDTH/BLOCK_SHARDED for it
    // when the spec fits a 2D shard, so the nd_shard_spec alone describes it.
    if (config_a.created_with_nd_shard_spec() && config_b.created_with_nd_shard_spec()) {
        return config_a.nd_shard_spec() == config_b.nd_shard_spec();
    }
    // A config created from a shard_spec is described by its layout too, so here the layout has to match.
    if (config_a.memory_layout() != config_b.memory_layout()) {
        return false;
    }
    if (!config_a.created_with_nd_shard_spec() && !config_b.created_with_nd_shard_spec()) {
        return config_a.shard_spec() == config_b.shard_spec();
    }
    // Mixed creation paths: compare both fields
    return config_a.shard_spec() == config_b.shard_spec() && config_a.nd_shard_spec() == config_b.nd_shard_spec();
}

bool operator!=(const MemoryConfig& config_a, const MemoryConfig& config_b) { return not(config_a == config_b); }

MemoryConfig MemoryConfig::with_nd_shard_spec(NdShardSpec nd_shard_spec) const {
    TT_FATAL(
        !experimental::per_core_allocation::is_per_core_allocation(*this),
        "per_core_allocation is not supported with an NdShardSpec, but the source config uses it");
    MemoryConfig config(buffer_type(), std::move(nd_shard_spec));
    if (experimental::range_lockstep_allocation::is_range_lockstep_allocation(*this)) {
        experimental::range_lockstep_allocation::set_range_lockstep_allocation(config, true);
    }
    return config;
}

MemoryConfig MemoryConfig::with_shard_spec(ShardSpec shard_spec) const {
    const auto layout = memory_layout();
    TT_FATAL(
        layout == TensorMemoryLayout::HEIGHT_SHARDED || layout == TensorMemoryLayout::WIDTH_SHARDED ||
            layout == TensorMemoryLayout::BLOCK_SHARDED,
        "with_shard_spec needs a height, width or block sharded config, but the config is {}",
        layout);
    MemoryConfig config(layout, buffer_type(), std::move(shard_spec));
    if (experimental::per_core_allocation::is_per_core_allocation(*this)) {
        experimental::per_core_allocation::set_per_core_allocation(config, true);
    }
    if (experimental::range_lockstep_allocation::is_range_lockstep_allocation(*this)) {
        experimental::range_lockstep_allocation::set_range_lockstep_allocation(config, true);
    }
    return config;
}

std::ostream& operator<<(std::ostream& os, const MemoryConfig& config) {
    ttsl::reflection::operator<<(os, config);
    return os;
}

}  // namespace tt::tt_metal

nlohmann::json ttsl::json::to_json_t<tt::tt_metal::MemoryConfig>::operator()(
    const tt::tt_metal::MemoryConfig& config) const {
    nlohmann::json json_object;
    json_object["memory_layout"] = config.memory_layout();
    json_object["buffer_type"] = config.buffer_type();
    json_object["created_with_nd_shard_spec"] = config.created_with_nd_shard_spec();
    json_object["per_core_allocation"] =
        tt::tt_metal::experimental::per_core_allocation::is_per_core_allocation(config);
    // Only when set: this JSON is used as a persisted cache key, so writing the default would
    // change the digest of every config that never asked for it. from_json reads absent as false.
    if (tt::tt_metal::experimental::range_lockstep_allocation::is_range_lockstep_allocation(config)) {
        json_object["range_lockstep_allocation"] = true;
    }
    if (config.created_with_nd_shard_spec()) {
        if (config.nd_shard_spec().has_value()) {
            json_object["nd_shard_spec"] = ttsl::json::to_json(config.nd_shard_spec().value());
        }
    } else {
        if (config.shard_spec().has_value()) {
            json_object["shard_spec"] = ttsl::json::to_json(config.shard_spec().value());
        }
    }
    return json_object;
}

tt::tt_metal::MemoryConfig ttsl::json::from_json_t<tt::tt_metal::MemoryConfig>::operator()(
    const nlohmann::json& json_object) const {
    auto memory_layout = json_object.at("memory_layout").get<tt::tt_metal::TensorMemoryLayout>();
    auto buffer_type = json_object.at("buffer_type").get<tt::tt_metal::BufferType>();
    auto created_with_nd_shard_spec = json_object.at("created_with_nd_shard_spec").get<bool>();
    // Absent in JSON written before per_core_allocation was serialized; those configs are lockstep.
    const bool per_core_allocation = json_object.value("per_core_allocation", false);
    // Likewise absent in JSON written before range_lockstep_allocation was serialized; those
    // configs scope their lockstep address to every core, which is the default.
    const bool range_lockstep_allocation = json_object.value("range_lockstep_allocation", false);
    if (created_with_nd_shard_spec) {
        TT_FATAL(
            !per_core_allocation, "per_core_allocation is not supported with NdShardSpec, but JSON requested both");
        auto nd_shard_spec = ttsl::json::from_json<tt::tt_metal::NdShardSpec>(json_object.at("nd_shard_spec"));
        auto memory_config = tt::tt_metal::MemoryConfig(buffer_type, std::move(nd_shard_spec));
        // Unlike per_core_allocation, range lockstep works with an NdShardSpec: it is served by the
        // buffer distribution spec branch in AllocatorImpl::allocate_buffer.
        if (range_lockstep_allocation) {
            tt::tt_metal::experimental::range_lockstep_allocation::set_range_lockstep_allocation(memory_config, true);
        }
        return memory_config;
    }
    std::optional<tt::tt_metal::ShardSpec> shard_spec;
    // JSON written before the constructor rejected it can hold an INTERLEAVED config with a shard spec, as saved weight
    // configs may. Allocation ignores that spec, so leave it out rather than throw.
    if (json_object.contains("shard_spec") && memory_layout != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        shard_spec = ttsl::json::from_json<tt::tt_metal::ShardSpec>(json_object.at("shard_spec"));
    }
    auto memory_config = tt::tt_metal::MemoryConfig(memory_layout, buffer_type, std::move(shard_spec));
    if (per_core_allocation) {
        tt::tt_metal::experimental::per_core_allocation::set_per_core_allocation(memory_config, true);
    }
    // JSON asking for both is rejected whichever is applied first: the mutual-exclusion check is
    // in both setters, so this does not depend on the order of these two blocks.
    if (range_lockstep_allocation) {
        tt::tt_metal::experimental::range_lockstep_allocation::set_range_lockstep_allocation(memory_config, true);
    }
    return memory_config;
}
