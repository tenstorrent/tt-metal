// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/disaggregation/kv_chunk_address_table.hpp>

#include "impl/dispatch/host_device_transfer.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt_stl/assert.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/device/device_manager.hpp"
#include "tt_metal/impl/internal/disaggregation/noc_addr.hpp"

namespace tt::tt_metal::internal::disaggregation {

void KvChunkAddressTable::add_restore_replica(uint32_t config_id, uint32_t first_layer, KvChunkAddressTable locations) {
    const auto& primary = config(config_id);
    TT_FATAL(
        locations.num_configs() == 1 && locations.restore_replicas().empty(),
        "A restore replica needs one config and no replicas of its own, got {} configs and {} replicas",
        locations.num_configs(),
        locations.restore_replicas().size());
    const auto& replica = locations.config();
    TT_FATAL(
        primary.tensor_type == KvChunkTensorType::Kv && replica.tensor_type == KvChunkTensorType::Kv,
        "Restore replicas hold only KV, config {} or its replica does not",
        config_id);
    TT_FATAL(
        replica.num_layers > 0 && first_layer < primary.num_layers &&
            replica.num_layers <= primary.num_layers - first_layer,
        "Restore replica of {} layers from layer {} does not fit config {} with {} layers",
        replica.num_layers,
        first_layer,
        config_id,
        primary.num_layers);
    TT_FATAL(
        replica.num_slots == primary.num_slots && replica.chunk_n_tokens == primary.chunk_n_tokens &&
            replica.chunk_size_bytes == primary.chunk_size_bytes &&
            replica.max_sequence_length == primary.max_sequence_length,
        "Restore replica and config {} differ (replica vs config): slots {} vs {}, chunk tokens {} vs {}, chunk bytes "
        "{} vs {}, sequence length {} vs {}",
        config_id,
        replica.num_slots,
        primary.num_slots,
        replica.chunk_n_tokens,
        primary.chunk_n_tokens,
        replica.chunk_size_bytes,
        primary.chunk_size_bytes,
        replica.max_sequence_length,
        primary.max_sequence_length);
    restore_replicas_.push_back({config_id, first_layer, std::make_shared<KvChunkAddressTable>(std::move(locations))});
}

namespace {

tt::tt_metal::IDevice* resolve_device(const tt::tt_fabric::FabricNodeId& node_id) {
    const auto& cp = tt::tt_metal::MetalContext::instance().get_control_plane();
    auto chip_id = cp.get_physical_chip_id_from_fabric_node_id(node_id);
    const auto& device_manager = tt::tt_metal::MetalContext::instance().device_manager();
    TT_FATAL(device_manager->is_device_active(chip_id), "Device {} for {} is not active", chip_id, node_id);
    return device_manager->get_active_device(chip_id);
}

}  // namespace

void KvChunkAddressTable::init_configs(
    std::span<const KvChunkAddressTableConfig> configs,
    std::vector<std::string> names,
    std::span<const ChunkCompression> compressions) {
    TT_FATAL(!configs.empty(), "KvChunkAddressTable requires at least one config");
    TT_FATAL(configs.size() == names.size(), "internal: configs/names size mismatch");
    TT_FATAL(
        compressions.empty() || compressions.size() == configs.size(),
        "internal: configs/compressions size mismatch");

    configs_.assign(configs.begin(), configs.end());
    config_names_ = std::move(names);
    num_position_chunks_.resize(configs_.size());
    maps_.resize(configs_.size());

    for (uint32_t c = 0; c < configs_.size(); c++) {
        const auto& cfg = configs_[c];
        TT_FATAL(cfg.chunk_n_tokens > 0, "config[{}] chunk_n_tokens must be > 0", c);
        TT_FATAL(!config_names_[c].empty(), "config[{}] name must be non-empty", c);
        auto [it, inserted] = name_to_config_id_.emplace(config_names_[c], c);
        TT_FATAL(inserted, "duplicate config name '{}'", config_names_[c]);

        const uint32_t npc = (cfg.max_sequence_length + cfg.chunk_n_tokens - 1) / cfg.chunk_n_tokens;
        num_position_chunks_[c] = npc;
        if (!compressions.empty() && compressions[c] == ChunkCompression::kStridedRows) {
            // Strided from birth (import path): rows pre-sized (all step=0) so lookup/view
            // are safe before install_strided_map() fills them. No unrolled grid is
            // allocated — the point of the compressed form is that a runs-only import never
            // pays the grid's memory.
            StridedRowMap map;
            map.num_layers = cfg.num_layers;
            map.num_position_chunks = npc;
            map.num_slots = cfg.num_slots;
            map.rows.resize(static_cast<size_t>(cfg.num_slots) * cfg.num_layers);
            maps_[c] = std::move(map);
        } else {
            UnrolledGrid grid;
            grid.num_layers = cfg.num_layers;
            grid.num_position_chunks = npc;
            grid.entries.resize(static_cast<size_t>(cfg.num_slots) * cfg.num_layers * npc);
            maps_[c] = std::move(grid);
        }
    }
}

KvChunkAddressTable::KvChunkAddressTable(const KvChunkAddressTableConfig& config) {
    init_configs(std::span<const KvChunkAddressTableConfig>(&config, 1), {"0"});
}

KvChunkAddressTable::KvChunkAddressTable(std::span<const KvChunkAddressTableConfig> configs) {
    std::vector<std::string> names;
    names.reserve(configs.size());
    for (uint32_t i = 0; i < configs.size(); i++) {
        names.push_back(std::to_string(i));  // "0".."N-1"
    }
    init_configs(configs, std::move(names));
}

KvChunkAddressTable::KvChunkAddressTable(const std::map<std::string, KvChunkAddressTableConfig>& configs) {
    std::vector<KvChunkAddressTableConfig> cfgs;
    std::vector<std::string> names;
    cfgs.reserve(configs.size());
    names.reserve(configs.size());
    for (const auto& [name, cfg] : configs) {  // std::map iterates in sorted key order
        names.push_back(name);
        cfgs.push_back(cfg);
    }
    init_configs(cfgs, std::move(names));
}

KvChunkAddressTable::KvChunkAddressTable(const std::map<std::string, NamedConfigInit>& configs) {
    std::vector<KvChunkAddressTableConfig> cfgs;
    std::vector<std::string> names;
    std::vector<ChunkCompression> compressions;
    cfgs.reserve(configs.size());
    names.reserve(configs.size());
    compressions.reserve(configs.size());
    for (const auto& [name, init] : configs) {  // std::map iterates in sorted key order
        names.push_back(name);
        cfgs.push_back(init.config);
        compressions.push_back(init.compression);
    }
    init_configs(cfgs, std::move(names), compressions);
}

uint32_t KvChunkAddressTable::resolve_config(const std::string& name) const {
    auto it = name_to_config_id_.find(name);
    TT_FATAL(it != name_to_config_id_.end(), "config name '{}' not found", name);
    return it->second;
}

void KvChunkAddressTable::validate_config_id(uint32_t config_id) const {
    TT_FATAL(config_id < configs_.size(), "config_id {} >= num_configs {}", config_id, configs_.size());
}

uint32_t KvChunkAddressTable::to_chunk_index(uint32_t config_id, uint32_t position) const {
    return position / configs_[config_id].chunk_n_tokens;
}

void KvChunkAddressTable::validate_args(uint32_t config_id, uint32_t layer, uint32_t position, uint32_t slot) const {
    validate_config_id(config_id);
    const auto& cfg = configs_[config_id];
    TT_FATAL(layer < cfg.num_layers, "layer {} >= num_layers {} (config {})", layer, cfg.num_layers, config_id);
    TT_FATAL(
        position < cfg.max_sequence_length,
        "position {} >= max_sequence_length {} (config {})",
        position,
        cfg.max_sequence_length,
        config_id);
    TT_FATAL(slot < cfg.num_slots, "slot {} >= num_slots {} (config {})", slot, cfg.num_slots, config_id);
    TT_FATAL(
        position % cfg.chunk_n_tokens == 0,
        "position {} is not a multiple of chunk_n_tokens {} (config {})",
        position,
        cfg.chunk_n_tokens,
        config_id);
}

// --- UnrolledGrid ---

size_t KvChunkAddressTable::UnrolledGrid::flat_index(uint32_t layer, uint32_t chunk, uint32_t slot) const {
    return (static_cast<size_t>(slot) * num_layers * num_position_chunks) +
           (static_cast<size_t>(layer) * num_position_chunks) + chunk;
}

const KvCacheLocation& KvChunkAddressTable::UnrolledGrid::lookup(uint32_t layer, uint32_t chunk, uint32_t slot)
    const {
    return entries[flat_index(layer, chunk, slot)];
}

std::span<const KvCacheLocation> KvChunkAddressTable::UnrolledGrid::lookup_range(
    uint32_t layer, uint32_t start_chunk, uint32_t end_chunk, uint32_t slot) const {
    const size_t base = flat_index(layer, start_chunk, slot);
    return std::span<const KvCacheLocation>(entries.data() + base, end_chunk - start_chunk);
}

// --- StridedRowMap ---

KvCacheLocation KvChunkAddressTable::StridedRowMap::lookup(uint32_t layer, uint32_t chunk, uint32_t slot) const {
    const Row& row = rows[static_cast<size_t>(slot) * num_layers + layer];
    if (row.step == 0) {
        return KvCacheLocation{};
    }
    const uint32_t r = chunk % row.step;
    return KvCacheLocation{
        .noc_addr = row.bases[r] + static_cast<uint64_t>(row.strides[r]) * (chunk / row.step),
        .size_bytes = row.size_bytes,
        .device_group_index = row.device_group_indices[r],
    };
}

StridedRowRangeView KvChunkAddressTable::StridedRowMap::lookup_range(
    uint32_t layer, uint32_t start_chunk, uint32_t end_chunk, uint32_t slot) const {
    return StridedRowRangeView(this, layer, slot, start_chunk, end_chunk);
}

// --- StridedRowRangeView ---

StridedRowRangeView::StridedRowRangeView(
    const KvChunkAddressTable::StridedRowMap* map, uint32_t layer, uint32_t slot, uint32_t first, uint32_t last) :
    map_(map), layer_(layer), slot_(slot), first_(first), last_(last) {}

StridedRowRangeView::Iterator StridedRowRangeView::begin() const {
    return Iterator(map_, layer_, slot_, first_, 0);
}
StridedRowRangeView::Iterator StridedRowRangeView::end() const {
    return Iterator(map_, layer_, slot_, first_, last_ - first_);
}
size_t StridedRowRangeView::size() const { return last_ - first_; }
bool StridedRowRangeView::empty() const { return last_ == first_; }
KvCacheLocation StridedRowRangeView::front() const { return *begin(); }
KvCacheLocation StridedRowRangeView::back() const { return *Iterator(map_, layer_, slot_, first_, last_ - first_ - 1); }
KvCacheLocation StridedRowRangeView::operator[](size_t i) const { return *Iterator(map_, layer_, slot_, first_, i); }

StridedRowRangeView::Iterator::Iterator(
    const KvChunkAddressTable::StridedRowMap* map, uint32_t layer, uint32_t slot, uint32_t first, uint32_t i) :
    map_(map), layer_(layer), slot_(slot), first_(first), i_(i) {}

KvCacheLocation StridedRowRangeView::Iterator::operator*() const {
    return map_->lookup(layer_, first_ + i_, slot_);
}
KvCacheLocation StridedRowRangeView::Iterator::operator[](difference_type n) const { return *(*this + n); }
StridedRowRangeView::Iterator& StridedRowRangeView::Iterator::operator++() { return ++i_, *this; }
StridedRowRangeView::Iterator StridedRowRangeView::Iterator::operator++(int) {
    auto t = *this;
    ++i_;
    return t;
}
StridedRowRangeView::Iterator& StridedRowRangeView::Iterator::operator--() { return --i_, *this; }
StridedRowRangeView::Iterator StridedRowRangeView::Iterator::operator--(int) {
    auto t = *this;
    --i_;
    return t;
}
StridedRowRangeView::Iterator& StridedRowRangeView::Iterator::operator+=(difference_type n) { return i_ += n, *this; }
StridedRowRangeView::Iterator& StridedRowRangeView::Iterator::operator-=(difference_type n) { return i_ -= n, *this; }
StridedRowRangeView::Iterator StridedRowRangeView::Iterator::operator+(difference_type n) const {
    return Iterator(map_, layer_, slot_, first_, i_ + n);
}
StridedRowRangeView::Iterator StridedRowRangeView::Iterator::operator-(difference_type n) const {
    return Iterator(map_, layer_, slot_, first_, i_ - n);
}
StridedRowRangeView::Iterator::difference_type StridedRowRangeView::Iterator::operator-(const Iterator& o) const {
    // i_ is unsigned; cast BEFORE subtracting so negative distances don't wrap.
    return static_cast<difference_type>(i_) - static_cast<difference_type>(o.i_);
}
bool StridedRowRangeView::Iterator::operator==(const Iterator& o) const { return i_ == o.i_; }
bool StridedRowRangeView::Iterator::operator!=(const Iterator& o) const { return i_ != o.i_; }
bool StridedRowRangeView::Iterator::operator<(const Iterator& o) const { return i_ < o.i_; }
bool StridedRowRangeView::Iterator::operator>(const Iterator& o) const { return i_ > o.i_; }
bool StridedRowRangeView::Iterator::operator<=(const Iterator& o) const { return i_ <= o.i_; }
bool StridedRowRangeView::Iterator::operator>=(const Iterator& o) const { return i_ >= o.i_; }

DeviceGroupIndex KvChunkAddressTable::add_device_group(std::vector<tt::tt_fabric::FabricNodeId> fabric_node_ids) {
    std::sort(fabric_node_ids.begin(), fabric_node_ids.end());

    // Check for existing identical group.
    for (uint32_t i = 0; i < device_groups_.size(); i++) {
        if (device_groups_[i].fabric_node_ids == fabric_node_ids) {
            return DeviceGroupIndex{i};
        }
    }

    uint32_t index = static_cast<uint32_t>(device_groups_.size());
    device_groups_.push_back(DeviceGroup{std::move(fabric_node_ids)});
    return DeviceGroupIndex{index};
}

const DeviceGroup& KvChunkAddressTable::get_device_group(DeviceGroupIndex index) const {
    TT_FATAL(
        *index < device_groups_.size(), "device_group_index {} >= num_device_groups {}", *index, device_groups_.size());
    return device_groups_[*index];
}

void KvChunkAddressTable::set(
    uint32_t layer, uint32_t position, uint32_t slot, KvCacheLocation location, uint32_t config_id) {
    validate_args(config_id, layer, position, slot);
    auto* grid = std::get_if<UnrolledGrid>(&maps_[config_id]);
    TT_FATAL(
        grid != nullptr,
        "set() on a compressed (STRIDED_ROWS) config {} — author its rows with set_strided_row(), "
        "or build it unrolled and serialize / install_strided_map()",
        config_id);
    grid->entries[grid->flat_index(layer, to_chunk_index(config_id, position), slot)] = location;
}

void KvChunkAddressTable::set(
    uint32_t layer, uint32_t position, uint32_t slot, KvCacheLocation location, const std::string& config) {
    set(layer, position, slot, location, resolve_config(config));
}

void KvChunkAddressTable::install_strided_map(uint32_t config_id, StridedRowMap map) {
    validate_config_id(config_id);
    TT_FATAL(
        map.num_slots == configs_[config_id].num_slots && map.num_layers == configs_[config_id].num_layers &&
            map.num_position_chunks == num_position_chunks_[config_id],
        "strided map dims do not match config {}",
        config_id);
    TT_FATAL(
        map.rows.size() == static_cast<size_t>(map.num_slots) * map.num_layers,
        "strided map rows {} != slots*layers {} for config {}",
        map.rows.size(),
        static_cast<size_t>(map.num_slots) * map.num_layers,
        config_id);
    for (const auto& row : map.rows) {
        TT_FATAL(
            row.step == 0 || (row.bases.size() == row.step && row.strides.size() == row.step &&
                              row.device_group_indices.size() == row.step),
            "strided row has step {} but bases {} / strides {} / device groups {}",
            row.step,
            row.bases.size(),
            row.strides.size(),
            row.device_group_indices.size());
    }
    maps_[config_id] = std::move(map);
}

void KvChunkAddressTable::set_strided_row(
    uint32_t layer,
    uint32_t slot,
    uint32_t size_bytes,
    std::vector<uint64_t> bases,
    std::vector<int64_t> strides,
    std::vector<DeviceGroupIndex> device_group_indices,
    uint32_t config_id) {
    validate_config_id(config_id);
    auto* map = std::get_if<StridedRowMap>(&maps_[config_id]);
    TT_FATAL(
        map != nullptr, "set_strided_row() on an UNROLLED config {} — construct the config as STRIDED_ROWS", config_id);
    TT_FATAL(layer < map->num_layers, "layer {} out of range [0, {})", layer, map->num_layers);
    TT_FATAL(slot < map->num_slots, "slot {} out of range [0, {})", slot, map->num_slots);
    const size_t step = bases.size();
    TT_FATAL(
        step > 0 && step <= map->num_position_chunks,
        "strided row step {} must be in [1, {}] (config {})",
        step,
        map->num_position_chunks,
        config_id);
    TT_FATAL(
        strides.size() == step && device_group_indices.size() == step,
        "strided row has bases {} / strides {} / device groups {}; all must match",
        step,
        strides.size(),
        device_group_indices.size());
    for (const auto& dg : device_group_indices) {
        TT_FATAL(*dg < device_groups_.size(), "device group index {} not registered", *dg);
    }
    // A zero-size chunk with base 0 / group 0 is indistinguishable from an unset cell.
    TT_FATAL(size_bytes > 0, "strided row size_bytes must be > 0 (config {})", config_id);
    for (size_t r = 0; r < step; r++) {
        // Residue r holds ceil((npc - r) / step) chunks; its last address must not wrap.
        const uint64_t count = (map->num_position_chunks - r + step - 1) / step;
        const __int128 last = static_cast<__int128>(bases[r]) + static_cast<__int128>(strides[r]) * (count - 1);
        TT_FATAL(
            last >= 0 && last <= static_cast<__int128>(std::numeric_limits<uint64_t>::max()),
            "strided row residue {} wraps: base {:#x} + stride {} x {} (config {})",
            r,
            bases[r],
            strides[r],
            count - 1,
            config_id);
        if (count <= 1) {
            strides[r] = 0;  // unused; canonical like the serializer's detect_row(), so exports compare equal
        }
    }
    auto& row = map->rows[static_cast<size_t>(slot) * map->num_layers + layer];
    row.step = static_cast<uint32_t>(step);
    row.size_bytes = size_bytes;
    row.bases = std::move(bases);
    row.strides = std::move(strides);
    row.device_group_indices = std::move(device_group_indices);
}

void KvChunkAddressTable::set_fabric_node_host(
    const tt::tt_fabric::FabricNodeId& node_id, const std::string& host_name) {
    fabric_node_to_host_[node_id] = host_name;
}

KvCacheLocation KvChunkAddressTable::lookup(
    uint32_t layer, uint32_t position, uint32_t slot, uint32_t config_id) const {
    validate_args(config_id, layer, position, slot);
    const uint32_t chunk = to_chunk_index(config_id, position);
    return visit_map(config_id, [&](const auto& map) { return map.lookup(layer, chunk, slot); });
}

KvCacheLocation KvChunkAddressTable::lookup(
    uint32_t layer, uint32_t position, uint32_t slot, const std::string& config) const {
    return lookup(layer, position, slot, resolve_config(config));
}

const std::string& KvChunkAddressTable::get_host(const tt::tt_fabric::FabricNodeId& node_id) const {
    auto it = fabric_node_to_host_.find(node_id);
    TT_FATAL(it != fabric_node_to_host_.end(), "FabricNodeId not found in host map");
    return it->second;
}

bool KvChunkAddressTable::has_host(const tt::tt_fabric::FabricNodeId& node_id) const {
    return fabric_node_to_host_.contains(node_id);
}

std::vector<uint8_t> KvChunkAddressTable::read_device_chunk(
    uint32_t layer, uint32_t position, uint32_t slot, uint32_t config_id) const {
    const auto loc = lookup(layer, position, slot, config_id);
    const auto& dg = get_device_group(loc.device_group_index);
    TT_FATAL(
        !dg.fabric_node_ids.empty(),
        "DeviceGroup for (layer={}, pos={}, slot={}, config={}) is empty",
        layer,
        position,
        slot,
        config_id);

    std::vector<uint8_t> buf(loc.size_bytes);
    tt::tt_metal::slow_dispatch::ReadFromDeviceDRAMChannel(
        *resolve_device(dg.fabric_node_ids.front()),
        static_cast<int>(addr_channel(loc.noc_addr)),
        addr_local(loc.noc_addr),
        std::span<uint8_t>(buf));
    return buf;
}

std::vector<uint8_t> KvChunkAddressTable::read_device_chunk(
    uint32_t layer, uint32_t position, uint32_t slot, const std::string& config) const {
    return read_device_chunk(layer, position, slot, resolve_config(config));
}

const KvChunkAddressTableConfig& KvChunkAddressTable::config(uint32_t config_id) const {
    validate_config_id(config_id);
    return configs_[config_id];
}

const std::string& KvChunkAddressTable::config_name(uint32_t config_id) const {
    validate_config_id(config_id);
    return config_names_[config_id];
}

uint32_t KvChunkAddressTable::config_id_of(const std::string& name) const { return resolve_config(name); }

uint32_t KvChunkAddressTable::num_position_chunks(uint32_t config_id) const {
    validate_config_id(config_id);
    return num_position_chunks_[config_id];
}

ChunkCompression KvChunkAddressTable::compression(uint32_t config_id) const {
    validate_config_id(config_id);
    return std::holds_alternative<UnrolledGrid>(maps_[config_id]) ? ChunkCompression::kUnrolled
                                                                  : ChunkCompression::kStridedRows;
}

size_t KvChunkAddressTable::total_entries() const {
    size_t total = 0;
    for (uint32_t c = 0; c < configs_.size(); c++) {
        // Grid-equivalent chunk count, independent of representation.
        total += static_cast<size_t>(configs_[c].num_slots) * configs_[c].num_layers * num_position_chunks_[c];
    }
    return total;
}
}  // namespace tt::tt_metal::internal::disaggregation
