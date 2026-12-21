// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "impl/internal/disaggregation/kv_chunk_address_table_protobuf.hpp"
#include "protobuf/kv_chunk_address_table.pb.h"

#include "kv_chunk_table_v1_golden.inc"  // golden artifact, embedded (same dir; see GoldenV1ArtifactReads)

namespace tt::tt_metal::internal::disaggregation {
namespace {

using tt::tt_fabric::FabricNodeId;
using tt::tt_fabric::MeshId;

FabricNodeId make_proto_fnid(uint32_t mesh, uint32_t chip) { return FabricNodeId(MeshId{mesh}, chip); }

// Simple deterministic hash to produce pseudo-random but reproducible data from indices.
uint64_t pseudo_rand(uint32_t a, uint32_t b, uint32_t c) {
    uint64_t h = static_cast<uint64_t>(a) * 2654435761ULL;
    h ^= static_cast<uint64_t>(b) * 2246822519ULL;
    h ^= static_cast<uint64_t>(c) * 3266489917ULL;
    h ^= h >> 16;
    h *= 0x45d9f3b;
    h ^= h >> 16;
    return h;
}

// Builds a table with asymmetric dimensions and randomized data:
//   7 layers, 384 seq_len (12 chunks of 32), 5 slots, 6 device groups
KvChunkAddressTable make_test_table() {
    constexpr uint32_t kNumLayers = 7;
    constexpr uint32_t kSeqLen = 384;
    constexpr uint32_t kNumSlots = 5;
    constexpr uint32_t kChunkSize = 32;

    KvChunkAddressTableConfig cfg{
        .num_layers = kNumLayers,
        .max_sequence_length = kSeqLen,
        .num_slots = kNumSlots,
        .chunk_n_tokens = kChunkSize,
    };
    KvChunkAddressTable table(cfg);

    // 6 device groups with varying sizes across 3 meshes.
    auto grp0 = table.add_device_group({make_proto_fnid(0, 0)});
    auto grp1 = table.add_device_group({make_proto_fnid(0, 0), make_proto_fnid(0, 1)});
    auto grp2 = table.add_device_group({make_proto_fnid(0, 2), make_proto_fnid(0, 3), make_proto_fnid(0, 4)});
    auto grp3 = table.add_device_group({make_proto_fnid(1, 0), make_proto_fnid(1, 1), make_proto_fnid(1, 2), make_proto_fnid(1, 3)});
    auto grp4 = table.add_device_group({make_proto_fnid(2, 0), make_proto_fnid(2, 1)});
    auto grp5 =
        table.add_device_group({make_proto_fnid(0, 0), make_proto_fnid(1, 0), make_proto_fnid(2, 0), make_proto_fnid(2, 1), make_proto_fnid(2, 2)});
    std::array<DeviceGroupIndex, 6> groups = {grp0, grp1, grp2, grp3, grp4, grp5};

    // Host mappings across 3 hosts.
    for (uint32_t chip = 0; chip < 5; chip++) {
        table.set_fabric_node_host(make_proto_fnid(0, chip), "alpha-host");
    }
    for (uint32_t chip = 0; chip < 4; chip++) {
        table.set_fabric_node_host(make_proto_fnid(1, chip), "beta-host");
    }
    for (uint32_t chip = 0; chip < 3; chip++) {
        table.set_fabric_node_host(make_proto_fnid(2, chip), "gamma-host");
    }

    // Populate every entry with pseudo-random data.
    for (uint32_t slot = 0; slot < kNumSlots; slot++) {
        for (uint32_t layer = 0; layer < kNumLayers; layer++) {
            for (uint32_t pos = 0; pos < kSeqLen; pos += kChunkSize) {
                uint64_t h = pseudo_rand(slot, layer, pos);
                uint64_t addr = 0x1'0000'0000ULL + (h & 0xFFFF'FFFF'FFFF'FF00ULL);
                uint32_t size = 512 + (static_cast<uint32_t>((h >> 8) % 8) * 128);
                DeviceGroupIndex grp_idx = groups[h % groups.size()];
                table.set(
                    layer,
                    pos,
                    slot,
                    KvCacheLocation{.noc_addr = addr, .size_bytes = size, .device_group_index = grp_idx});
            }
        }
    }

    return table;
}

TEST(KvChunkAddressTableProtobuf, RoundTripViaString) {
    auto original = make_test_table();
    std::string data = export_to_protobuf(original);
    auto restored = import_from_protobuf(data);

    EXPECT_EQ(restored.config().num_layers, original.config().num_layers);
    EXPECT_EQ(restored.config().max_sequence_length, original.config().max_sequence_length);
    EXPECT_EQ(restored.config().num_slots, original.config().num_slots);
    EXPECT_EQ(restored.config().chunk_n_tokens, original.config().chunk_n_tokens);

    ASSERT_EQ(restored.num_device_groups(), original.num_device_groups());
    for (size_t i = 0; i < original.num_device_groups(); i++) {
        EXPECT_EQ(
            original.get_device_group(DeviceGroupIndex{static_cast<uint32_t>(i)}),
            restored.get_device_group(DeviceGroupIndex{static_cast<uint32_t>(i)}));
    }

    for (size_t i = 0; i < original.num_device_groups(); i++) {
        const auto& group = original.get_device_group(DeviceGroupIndex{static_cast<uint32_t>(i)});
        for (const auto& fnid : group.fabric_node_ids) {
            ASSERT_TRUE(restored.has_host(fnid));
            EXPECT_EQ(restored.get_host(fnid), original.get_host(fnid));
        }
    }

    const auto& cfg = original.config();
    for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
        for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
            for (uint32_t pos = 0; pos < cfg.max_sequence_length; pos += cfg.chunk_n_tokens) {
                const auto& orig = original.lookup(layer, pos, slot);
                const auto& rest = restored.lookup(layer, pos, slot);
                EXPECT_EQ(rest.noc_addr, orig.noc_addr)
                    << "mismatch at slot=" << slot << " layer=" << layer << " pos=" << pos;
                EXPECT_EQ(rest.size_bytes, orig.size_bytes);
                EXPECT_EQ(rest.device_group_index, orig.device_group_index);
            }
        }
    }
}

TEST(KvChunkAddressTableProtobuf, RoundTripViaFile) {
    auto original = make_test_table();

    std::string tmp_path = std::filesystem::temp_directory_path() / "kv_chunk_address_table_test.pb";
    export_to_protobuf_file(original, tmp_path);

    auto restored = import_from_protobuf_file(tmp_path);

    EXPECT_EQ(restored.config().num_layers, original.config().num_layers);
    EXPECT_EQ(restored.config().max_sequence_length, original.config().max_sequence_length);
    EXPECT_EQ(restored.total_entries(), original.total_entries());

    // Exhaustive check through file round-trip too.
    const auto& cfg = original.config();
    for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
        for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
            for (uint32_t pos = 0; pos < cfg.max_sequence_length; pos += cfg.chunk_n_tokens) {
                const auto& orig = original.lookup(layer, pos, slot);
                const auto& rest = restored.lookup(layer, pos, slot);
                EXPECT_EQ(rest.noc_addr, orig.noc_addr)
                    << "mismatch at slot=" << slot << " layer=" << layer << " pos=" << pos;
                EXPECT_EQ(rest.size_bytes, orig.size_bytes);
                EXPECT_EQ(rest.device_group_index, orig.device_group_index);
            }
        }
    }

    std::filesystem::remove(tmp_path);
}

TEST(KvChunkAddressTableProtobuf, LargeAddressPreserved) {
    KvChunkAddressTableConfig cfg{.num_layers = 1, .max_sequence_length = 32, .num_slots = 1, .chunk_n_tokens = 32};
    KvChunkAddressTable table(cfg);
    table.add_device_group({make_proto_fnid(0, 0)});
    table.set(
        0,
        0,
        0,
        KvCacheLocation{
            .noc_addr = 0xDEAD'BEEF'CAFE'0000ULL, .size_bytes = 100, .device_group_index = DeviceGroupIndex{0}});

    std::string data = export_to_protobuf(table);
    auto restored = import_from_protobuf(data);

    EXPECT_EQ(restored.lookup(0, 0, 0).noc_addr, 0xDEAD'BEEF'CAFE'0000ULL);
}

TEST(KvChunkAddressTableProtobuf, EmptyTableRoundTrip) {
    KvChunkAddressTableConfig cfg{.num_layers = 2, .max_sequence_length = 64, .num_slots = 1, .chunk_n_tokens = 32};
    KvChunkAddressTable table(cfg);

    std::string data = export_to_protobuf(table);
    auto restored = import_from_protobuf(data);

    EXPECT_EQ(restored.config().num_layers, 2u);
    EXPECT_EQ(restored.config().max_sequence_length, 64u);
    EXPECT_EQ(restored.total_entries(), table.total_entries());
    EXPECT_EQ(restored.num_device_groups(), 0u);
}

TEST(KvChunkAddressTableProtobuf, SparseTableRoundTrip) {
    KvChunkAddressTableConfig cfg{.num_layers = 4, .max_sequence_length = 256, .num_slots = 2, .chunk_n_tokens = 32};
    KvChunkAddressTable table(cfg);
    auto grp = table.add_device_group({make_proto_fnid(0, 0)});

    table.set(2, 64, 0, KvCacheLocation{.noc_addr = 0xAAAA, .size_bytes = 100, .device_group_index = grp});
    table.set(2, 128, 0, KvCacheLocation{.noc_addr = 0xBBBB, .size_bytes = 200, .device_group_index = grp});

    std::string data = export_to_protobuf(table);
    auto restored = import_from_protobuf(data);

    EXPECT_EQ(restored.lookup(2, 64, 0).noc_addr, 0xAAAAu);
    EXPECT_EQ(restored.lookup(2, 128, 0).noc_addr, 0xBBBBu);
    EXPECT_EQ(restored.lookup(0, 0, 0).noc_addr, 0u);
    EXPECT_EQ(restored.lookup(3, 0, 1).noc_addr, 0u);
}

// --- Text format round-trip (debug API) ---

TEST(KvChunkAddressTableProtobuf, TextFormatRoundTripViaString) {
    auto original = make_test_table();
    std::string text = export_to_protobuf_text(original);
    auto restored = import_from_protobuf_text(text);

    EXPECT_EQ(restored.config().num_layers, original.config().num_layers);
    EXPECT_EQ(restored.config().max_sequence_length, original.config().max_sequence_length);
    EXPECT_EQ(restored.config().num_slots, original.config().num_slots);
    EXPECT_EQ(restored.config().chunk_n_tokens, original.config().chunk_n_tokens);

    ASSERT_EQ(restored.num_device_groups(), original.num_device_groups());
    for (size_t i = 0; i < original.num_device_groups(); i++) {
        EXPECT_EQ(
            original.get_device_group(DeviceGroupIndex{static_cast<uint32_t>(i)}),
            restored.get_device_group(DeviceGroupIndex{static_cast<uint32_t>(i)}));
    }

    const auto& cfg = original.config();
    for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
        for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
            for (uint32_t pos = 0; pos < cfg.max_sequence_length; pos += cfg.chunk_n_tokens) {
                const auto& orig = original.lookup(layer, pos, slot);
                const auto& rest = restored.lookup(layer, pos, slot);
                EXPECT_EQ(rest.noc_addr, orig.noc_addr)
                    << "mismatch at slot=" << slot << " layer=" << layer << " pos=" << pos;
                EXPECT_EQ(rest.size_bytes, orig.size_bytes);
                EXPECT_EQ(rest.device_group_index, orig.device_group_index);
            }
        }
    }
}

TEST(KvChunkAddressTableProtobuf, TextFormatRoundTripViaFile) {
    auto original = make_test_table();

    std::string tmp_path = std::filesystem::temp_directory_path() / "kv_chunk_address_table_test.textproto";
    export_to_protobuf_text_file(original, tmp_path);

    auto restored = import_from_protobuf_text_file(tmp_path);

    const auto& cfg = original.config();
    for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
        for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
            for (uint32_t pos = 0; pos < cfg.max_sequence_length; pos += cfg.chunk_n_tokens) {
                const auto& orig = original.lookup(layer, pos, slot);
                const auto& rest = restored.lookup(layer, pos, slot);
                EXPECT_EQ(rest.noc_addr, orig.noc_addr)
                    << "mismatch at slot=" << slot << " layer=" << layer << " pos=" << pos;
                EXPECT_EQ(rest.size_bytes, orig.size_bytes);
                EXPECT_EQ(rest.device_group_index, orig.device_group_index);
            }
        }
    }

    std::filesystem::remove(tmp_path);
}

// --- Multi-config round-trip ---

// Builds a 3-config table (named "kv", "index_k", "v") with asymmetric per-config
// dims and pseudo-random data, sharing one device-group/host side table.
KvChunkAddressTable make_multi_config_table() {
    std::map<std::string, KvChunkAddressTableConfig> configs = {
        {"kv", {.num_layers = 3, .max_sequence_length = 256, .num_slots = 2, .chunk_n_tokens = 32}},
        {"index_k", {.num_layers = 2, .max_sequence_length = 128, .num_slots = 2, .chunk_n_tokens = 64}},
        {"v", {.num_layers = 3, .max_sequence_length = 256, .num_slots = 2, .chunk_n_tokens = 32}},
    };
    KvChunkAddressTable table(configs);

    auto grp0 = table.add_device_group({make_proto_fnid(0, 0)});
    auto grp1 = table.add_device_group({make_proto_fnid(0, 0), make_proto_fnid(0, 1)});
    auto grp2 = table.add_device_group({make_proto_fnid(1, 0), make_proto_fnid(1, 1), make_proto_fnid(1, 2)});
    std::array<DeviceGroupIndex, 3> groups = {grp0, grp1, grp2};
    table.set_fabric_node_host(make_proto_fnid(0, 0), "alpha-host");
    table.set_fabric_node_host(make_proto_fnid(0, 1), "alpha-host");
    table.set_fabric_node_host(make_proto_fnid(1, 0), "beta-host");
    table.set_fabric_node_host(make_proto_fnid(1, 1), "beta-host");
    table.set_fabric_node_host(make_proto_fnid(1, 2), "beta-host");

    for (uint32_t c = 0; c < table.num_configs(); c++) {
        const auto& cfg = table.config(c);
        for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
            for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
                for (uint32_t pos = 0; pos < cfg.max_sequence_length; pos += cfg.chunk_n_tokens) {
                    uint64_t h = pseudo_rand(c * 100 + slot, layer, pos);
                    uint64_t addr = 0x1'0000'0000ULL + (h & 0xFFFF'FFFF'FFFF'FF00ULL);
                    uint32_t size = 512 + (static_cast<uint32_t>((h >> 8) % 8) * 128);
                    table.set(
                        layer,
                        pos,
                        slot,
                        KvCacheLocation{
                            .noc_addr = addr, .size_bytes = size, .device_group_index = groups[h % groups.size()]},
                        c);
                }
            }
        }
    }
    return table;
}

// Verify every (config, slot, layer, pos) entry matches between two tables.
void expect_tables_equal(const KvChunkAddressTable& a, const KvChunkAddressTable& b) {
    ASSERT_EQ(a.num_configs(), b.num_configs());
    for (uint32_t c = 0; c < a.num_configs(); c++) {
        EXPECT_EQ(a.config_name(c), b.config_name(c)) << "config name mismatch at id " << c;
        const auto& ca = a.config(c);
        const auto& cb = b.config(c);
        EXPECT_EQ(ca.num_layers, cb.num_layers);
        EXPECT_EQ(ca.max_sequence_length, cb.max_sequence_length);
        EXPECT_EQ(ca.num_slots, cb.num_slots);
        EXPECT_EQ(ca.chunk_n_tokens, cb.chunk_n_tokens);
        EXPECT_EQ(ca.tensor_type, cb.tensor_type) << "tensor_type mismatch at id " << c;
        EXPECT_EQ(ca.page_tokens, cb.page_tokens) << "page_tokens mismatch at id " << c;
        for (uint32_t slot = 0; slot < ca.num_slots; slot++) {
            for (uint32_t layer = 0; layer < ca.num_layers; layer++) {
                for (uint32_t pos = 0; pos < ca.max_sequence_length; pos += ca.chunk_n_tokens) {
                    const auto& la = a.lookup(layer, pos, slot, c);
                    const auto& lb = b.lookup(layer, pos, slot, c);
                    EXPECT_EQ(la.noc_addr, lb.noc_addr)
                        << "config=" << c << " slot=" << slot << " layer=" << layer << " pos=" << pos;
                    EXPECT_EQ(la.size_bytes, lb.size_bytes);
                    EXPECT_EQ(la.device_group_index, lb.device_group_index);
                }
            }
        }
    }
}

TEST(KvChunkAddressTableProtobuf, MultiConfigRoundTripViaString) {
    auto original = make_multi_config_table();
    auto restored = import_from_protobuf(export_to_protobuf(original));

    // Names round-trip (sorted-key order: "index_k" < "kv" < "v").
    ASSERT_EQ(restored.num_configs(), 3u);
    EXPECT_EQ(restored.config_name(0), "index_k");
    EXPECT_EQ(restored.config_name(1), "kv");
    EXPECT_EQ(restored.config_name(2), "v");
    expect_tables_equal(original, restored);

    // Device groups + hosts round-trip (shared side table).
    ASSERT_EQ(restored.num_device_groups(), original.num_device_groups());
    EXPECT_EQ(restored.get_host(make_proto_fnid(1, 2)), "beta-host");
}

TEST(KvChunkAddressTableProtobuf, MultiConfigRoundTripViaFile) {
    auto original = make_multi_config_table();
    std::string tmp_path = std::filesystem::temp_directory_path() / "kv_multi_config_table_test.pb";
    export_to_protobuf_file(original, tmp_path);
    auto restored = import_from_protobuf_file(tmp_path);
    expect_tables_equal(original, restored);
    std::filesystem::remove(tmp_path);
}

TEST(KvChunkAddressTableProtobuf, MultiConfigTextFormatRoundTrip) {
    auto original = make_multi_config_table();
    auto restored = import_from_protobuf_text(export_to_protobuf_text(original));
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, SpanConstructedManyConfigsRoundTrip) {
    // >10 configs exercises that entries are placed by name, not by raw index,
    // even though span auto-names are "0".."N-1" (which do not string-sort numerically).
    std::vector<KvChunkAddressTableConfig> cfgs;
    cfgs.reserve(12);
for (uint32_t i = 0; i < 12; i++) {
        cfgs.push_back({.num_layers = 1, .max_sequence_length = 64, .num_slots = 1, .chunk_n_tokens = 32});
    }
    KvChunkAddressTable original(std::span<const KvChunkAddressTableConfig>{cfgs});
    auto grp = original.add_device_group({make_proto_fnid(0, 0)});
    for (uint32_t i = 0; i < 12; i++) {
        original.set(0, 0, 0, KvCacheLocation{.noc_addr = 0x1000 + i, .size_bytes = 10, .device_group_index = grp}, i);
    }

    auto restored = import_from_protobuf(export_to_protobuf(original));
    ASSERT_EQ(restored.num_configs(), 12u);
    // Each entry must come back under its original name (e.g. name "11" -> 0x100B).
    for (uint32_t i = 0; i < 12; i++) {
        std::string name = std::to_string(i);
        EXPECT_EQ(restored.lookup(0, 0, 0, name).noc_addr, 0x1000u + i) << "config name " << name;
    }
}

TEST(KvChunkAddressTableProtobuf, LegacySingleConfigWireStillReads) {
    // A proto with only the legacy scalar fields (no `configs`) must import as a
    // single config named "0".
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    pb.set_num_layers(2);
    pb.set_max_sequence_length(64);
    pb.set_num_slots(1);
    pb.set_chunk_n_tokens(32);
    auto* g = pb.add_device_groups();
    auto* fnid = g->add_fabric_node_ids();
    fnid->set_mesh_id(0);
    fnid->set_chip_id(0);
    auto* e = pb.add_entries();  // config_idx defaults to 0
    e->set_layer(1);
    e->set_position(32);
    e->set_slot(0);
    e->set_noc_addr(0xABCD);
    e->set_size_bytes(100);
    e->set_device_group_index(0);

    auto restored = import_from_protobuf(pb.SerializeAsString());
    ASSERT_EQ(restored.num_configs(), 1u);
    EXPECT_EQ(restored.config_name(0), "0");
    EXPECT_EQ(restored.config().tensor_type, KvChunkTensorType::Kv);  // legacy = KV
    EXPECT_EQ(restored.lookup(1, 32, 0).noc_addr, 0xABCDu);
}

// --- Per-config tensor type (KvChunkConfig.tensor_type) ---

// Two configs of different tensor types: a positional KV config and a snapshot config with a
// single chunk per (layer, slot) row (no sequence axis).
KvChunkAddressTable make_mixed_tensor_type_table() {
    std::map<std::string, KvChunkAddressTableConfig> configs = {
        {"kv", {.num_layers = 2, .max_sequence_length = 128, .num_slots = 2, .chunk_n_tokens = 32}},
        {"snap",
         {.num_layers = 2,
          .max_sequence_length = 32,
          .num_slots = 2,
          .chunk_n_tokens = 32,
          .tensor_type = KvChunkTensorType::Snapshot}},
    };
    KvChunkAddressTable table(configs);
    auto grp = table.add_device_group({make_proto_fnid(0, 0)});
    table.set_fabric_node_host(make_proto_fnid(0, 0), "alpha-host");
    for (uint32_t c = 0; c < table.num_configs(); c++) {
        const auto& cfg = table.config(c);
        for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
            for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
                for (uint32_t pos = 0; pos < cfg.max_sequence_length; pos += cfg.chunk_n_tokens) {
                    const uint64_t h = pseudo_rand(c * 100 + slot, layer, pos);
                    table.set(
                        layer,
                        pos,
                        slot,
                        KvCacheLocation{
                            .noc_addr = 0x1'0000'0000ULL + (h & 0xFFFF'FF00ULL),
                            .size_bytes = 512,
                            .device_group_index = grp},
                        c);
                }
            }
        }
    }
    return table;
}

void expect_mixed_tensor_types(const KvChunkAddressTable& table) {
    EXPECT_EQ(table.config(table.config_id_of("kv")).tensor_type, KvChunkTensorType::Kv);
    EXPECT_EQ(table.config(table.config_id_of("snap")).tensor_type, KvChunkTensorType::Snapshot);
}

TEST(KvChunkAddressTableProtobuf, MixedTensorTypeWireTags) {
    auto original = make_mixed_tensor_type_table();
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    ASSERT_EQ(pb.configs_size(), 2);
    for (const auto& c : pb.configs()) {
        EXPECT_EQ(
            c.tensor_type(),
            c.name() == "snap" ? ::tt::disaggregation::proto::SNAPSHOT : ::tt::disaggregation::proto::KV)
            << "config " << c.name();
    }
}

TEST(KvChunkAddressTableProtobuf, MixedTensorTypeRoundTripViaString) {
    auto original = make_mixed_tensor_type_table();
    auto restored = import_from_protobuf(export_to_protobuf(original));
    expect_mixed_tensor_types(restored);
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, MixedTensorTypeRoundTripViaFile) {
    auto original = make_mixed_tensor_type_table();
    std::string tmp_path = std::filesystem::temp_directory_path() / "kv_mixed_tensor_type_table_test.pb";
    export_to_protobuf_file(original, tmp_path);
    auto restored = import_from_protobuf_file(tmp_path);
    expect_mixed_tensor_types(restored);
    expect_tables_equal(original, restored);
    std::filesystem::remove(tmp_path);
}

TEST(KvChunkAddressTableProtobuf, MixedTensorTypeTextFormatRoundTrip) {
    auto original = make_mixed_tensor_type_table();
    const std::string text = export_to_protobuf_text(original);
    EXPECT_NE(text.find("SNAPSHOT"), std::string::npos);
    auto restored = import_from_protobuf_text(text);
    expect_mixed_tensor_types(restored);
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, ConfigWithoutTensorTypeReadsAsKv) {
    // A `configs` entry written before tensor_type existed (field 8 absent) must import as KV.
    auto original = make_mixed_tensor_type_table();
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    for (auto& c : *pb.mutable_configs()) {
        c.clear_tensor_type();
    }
    auto restored = import_from_protobuf(pb.SerializeAsString());
    EXPECT_EQ(restored.config(restored.config_id_of("kv")).tensor_type, KvChunkTensorType::Kv);
    EXPECT_EQ(restored.config(restored.config_id_of("snap")).tensor_type, KvChunkTensorType::Kv);
}

TEST(KvChunkAddressTableProtobuf, UnknownTensorTypeRejected) {
    // A tensor_type written by a newer format is rejected loudly (fail-closed versioning).
    auto original = make_mixed_tensor_type_table();
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    pb.mutable_configs(0)->set_tensor_type(static_cast<::tt::disaggregation::proto::KvChunkTensorType>(7));
    EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
}

// --- Paged pool configs: page_tokens (field 9) and Window rings ---

// A paged KV config (1,024-token pages over 3 slots) beside a Window ring of 2 slots.
KvChunkAddressTable make_paged_pool_table() {
    std::map<std::string, KvChunkAddressTableConfig> configs = {
        {"global",
         {.num_layers = 2, .max_sequence_length = 2048, .num_slots = 3, .chunk_n_tokens = 32, .page_tokens = 1024}},
        {"ring",
         {.num_layers = 2,
          .max_sequence_length = 512,
          .num_slots = 2,
          .chunk_n_tokens = 32,
          .tensor_type = KvChunkTensorType::Window}},
    };
    KvChunkAddressTable table(configs);
    auto grp = table.add_device_group({make_proto_fnid(0, 0)});
    table.set_fabric_node_host(make_proto_fnid(0, 0), "alpha-host");
    for (uint32_t c = 0; c < table.num_configs(); c++) {
        const auto& cfg = table.config(c);
        for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
            for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
                for (uint32_t pos = 0; pos < cfg.max_sequence_length; pos += cfg.chunk_n_tokens) {
                    const uint64_t h = pseudo_rand(c * 100 + slot, layer, pos);
                    table.set(
                        layer,
                        pos,
                        slot,
                        KvCacheLocation{
                            .noc_addr = 0x1'0000'0000ULL + (h & 0xFFFF'FF00ULL),
                            .size_bytes = 512,
                            .device_group_index = grp},
                        c);
                }
            }
        }
    }
    return table;
}

TEST(KvChunkAddressTableProtobuf, PagedPoolConfigsRoundTrip) {
    auto original = make_paged_pool_table();
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    for (const auto& c : pb.configs()) {
        const bool ring = c.name() == "ring";
        EXPECT_EQ(c.tensor_type(), ring ? ::tt::disaggregation::proto::WINDOW : ::tt::disaggregation::proto::KV);
        EXPECT_EQ(c.page_tokens(), ring ? 0u : 1024u) << "config " << c.name();
    }
    auto restored = import_from_protobuf(export_to_protobuf(original));
    EXPECT_EQ(restored.config(restored.config_id_of("global")).page_tokens, 1024u);
    EXPECT_EQ(restored.config(restored.config_id_of("ring")).tensor_type, KvChunkTensorType::Window);
    expect_tables_equal(original, restored);
    const std::string text = export_to_protobuf_text(original);
    EXPECT_NE(text.find("WINDOW"), std::string::npos);
    expect_tables_equal(original, import_from_protobuf_text(text));
}

TEST(KvChunkAddressTableProtobuf, ConfigWithoutPageTokensReadsAsOneChunk) {
    // A `configs` entry written before page_tokens existed (field 9 absent) pages by one chunk.
    auto original = make_paged_pool_table();
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    for (auto& c : *pb.mutable_configs()) {
        c.clear_page_tokens();
    }
    auto restored = import_from_protobuf(pb.SerializeAsString());
    EXPECT_EQ(restored.config(restored.config_id_of("global")).page_tokens, 0u);
}

// --- Strided-run compression (field 11 `runs`) ---

// Budget large enough that any table in these tests dual-writes. The mirror is opt-in now
// (the default budget is 0 = runs-only), so tests that want it must ask for it.
constexpr const char* kDualWriteOn = "2000000000";

// Scoped override for KV_CHUNK_TABLE_DUAL_WRITE_MAX_BYTES (read at each export call).
class DualWriteEnvGuard {
public:
    explicit DualWriteEnvGuard(const char* value) {
        if (const char* old = std::getenv("KV_CHUNK_TABLE_DUAL_WRITE_MAX_BYTES")) {
            old_ = old;
        }
        if (value != nullptr) {
            ::setenv("KV_CHUNK_TABLE_DUAL_WRITE_MAX_BYTES", value, 1);
        } else {
            ::unsetenv("KV_CHUNK_TABLE_DUAL_WRITE_MAX_BYTES");
        }
    }
    ~DualWriteEnvGuard() {
        if (old_) {
            ::setenv("KV_CHUNK_TABLE_DUAL_WRITE_MAX_BYTES", old_->c_str(), 1);
        } else {
            ::unsetenv("KV_CHUNK_TABLE_DUAL_WRITE_MAX_BYTES");
        }
    }

private:
    std::optional<std::string> old_;
};

// 2 layers x 2 slots x 96 chunks of 32 tokens; each row is affine (chunk i at base + i*stride).
KvChunkAddressTable make_strided_table() {
    KvChunkAddressTableConfig cfg{.num_layers = 2, .max_sequence_length = 96 * 32, .num_slots = 2, .chunk_n_tokens = 32};
    KvChunkAddressTable table(cfg);
    auto grp = table.add_device_group({make_proto_fnid(0, 0)});
    for (uint32_t slot = 0; slot < 2; slot++) {
        for (uint32_t layer = 0; layer < 2; layer++) {
            const uint64_t base = 0x1'0000'0000ULL + (slot * 2 + layer) * 0x1000'0000ULL;
            for (uint32_t i = 0; i < 96; i++) {
                table.set(
                    layer,
                    i * 32,
                    slot,
                    KvCacheLocation{
                        .noc_addr = base + i * 0x10000ULL, .size_bytes = 512, .device_group_index = grp});
            }
        }
    }
    return table;
}

TEST(KvChunkAddressTableProtobuf, StridedRunsRoundTrip) {
    DualWriteEnvGuard guard("0");  // force runs-only: prove runs alone rebuild the table
    auto original = make_strided_table();

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    EXPECT_EQ(pb.entries_size(), 0);
    EXPECT_EQ(pb.runs_size(), 4);  // one run per (slot, layer) row

    auto restored = import_from_protobuf(pb.SerializeAsString());
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, BlockCyclicRunsRoundTrip) {
    // 12-bank round-robin: chunk c at row_base + (c%12)*bank_block + (c/12)*period — the delta
    // sequence alternates, so step-1 detection fails but one affine stream per bank (step 12) fits.
    // period (0x30000) deliberately != kBanks*bank_block (0x18000): equal values would make the
    // pattern purely affine (degenerate) and it would compress at step 1 instead.
    DualWriteEnvGuard guard("0");
    constexpr uint32_t kBanks = 12;
    constexpr uint32_t kChunks = 96;  // 8 full periods
    KvChunkAddressTableConfig cfg{
        .num_layers = 2, .max_sequence_length = kChunks * 32, .num_slots = 2, .chunk_n_tokens = 32};
    KvChunkAddressTable original(cfg);
    auto grp = original.add_device_group({make_proto_fnid(0, 0)});
    for (uint32_t slot = 0; slot < 2; slot++) {
        for (uint32_t layer = 0; layer < 2; layer++) {
            const uint64_t row_base = 0x1'0000'0000ULL + (slot * 2 + layer) * 0x1000'0000ULL;
            for (uint32_t i = 0; i < kChunks; i++) {
                original.set(
                    layer,
                    i * 32,
                    slot,
                    KvCacheLocation{
                        .noc_addr = row_base + (i % kBanks) * 0x2000ULL + (i / kBanks) * 0x30000ULL,
                        .size_bytes = 512,
                        .device_group_index = grp});
            }
        }
    }

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    EXPECT_EQ(pb.entries_size(), 0);
    EXPECT_EQ(pb.runs_size(), 4 * kBanks);  // 4 rows, one run per bank
    for (const auto& run : pb.runs()) {
        EXPECT_EQ(run.chunk_step(), kBanks);
        EXPECT_EQ(run.count(), kChunks / kBanks);
        EXPECT_EQ(run.addr_stride(), 0x30000);
    }

    auto restored = import_from_protobuf(pb.SerializeAsString());
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, SetStridedRowMatchesUnrolledAuthoring) {
    // A block-cyclic layout authored row-by-row with set_strided_row() (no unrolled grid) exports
    // the same runs and reads back the same as the identical layout authored chunk-by-chunk.
    DualWriteEnvGuard guard("0");
    constexpr uint32_t kBanks = 8;
    constexpr uint32_t kChunks = 64;  // 8 full periods
    KvChunkAddressTableConfig cfg{
        .num_layers = 2, .max_sequence_length = kChunks * 32, .num_slots = 2, .chunk_n_tokens = 32};
    auto addr = [](uint32_t slot, uint32_t layer, uint32_t i) {
        const uint64_t row_base = 0x1'0000'0000ULL + (slot * 2 + layer) * 0x1000'0000ULL;
        return row_base + (i % kBanks) * 0x2000ULL + (i / kBanks) * 0x30000ULL;
    };

    KvChunkAddressTable unrolled(std::map<std::string, KvChunkAddressTableConfig>{{"kv", cfg}});
    auto grp_a = unrolled.add_device_group({make_proto_fnid(0, 0)});
    auto grp_b = unrolled.add_device_group({make_proto_fnid(0, 1)});
    KvChunkAddressTable strided(std::map<std::string, KvChunkAddressTable::NamedConfigInit>{
        {"kv", {.config = cfg, .compression = ChunkCompression::kStridedRows}}});
    strided.add_device_group({make_proto_fnid(0, 0)});
    strided.add_device_group({make_proto_fnid(0, 1)});
    ASSERT_EQ(strided.compression(0), ChunkCompression::kStridedRows);

    for (uint32_t slot = 0; slot < 2; slot++) {
        for (uint32_t layer = 0; layer < 2; layer++) {
            // Device group alternates every 4 chunks, so it varies per residue.
            for (uint32_t i = 0; i < kChunks; i++) {
                unrolled.set(
                    layer,
                    i * 32,
                    slot,
                    KvCacheLocation{
                        .noc_addr = addr(slot, layer, i),
                        .size_bytes = 512,
                        .device_group_index = (i / 4) % 2 ? grp_b : grp_a});
            }
            std::vector<uint64_t> bases;
            std::vector<int64_t> strides;
            std::vector<DeviceGroupIndex> groups;
            for (uint32_t r = 0; r < kBanks; r++) {
                bases.push_back(addr(slot, layer, r));
                strides.push_back(static_cast<int64_t>(addr(slot, layer, r + kBanks) - addr(slot, layer, r)));
                groups.push_back((r / 4) % 2 ? grp_b : grp_a);
            }
            strided.set_strided_row(layer, slot, 512, bases, strides, groups);
        }
    }

    expect_tables_equal(unrolled, strided);
    ::tt::disaggregation::proto::KvChunkAddressTable pb_unrolled;
    ::tt::disaggregation::proto::KvChunkAddressTable pb_strided;
    ASSERT_TRUE(pb_unrolled.ParseFromString(export_to_protobuf(unrolled)));
    ASSERT_TRUE(pb_strided.ParseFromString(export_to_protobuf(strided)));
    pb_unrolled.clear_origin_host();
    pb_strided.clear_origin_host();
    EXPECT_EQ(pb_unrolled.SerializeAsString(), pb_strided.SerializeAsString());
    expect_tables_equal(strided, import_from_protobuf(pb_strided.SerializeAsString()));
}

// Rows authored with set_strided_row() and with set() at 11 chunks, step 4: residues 0-2 hold three
// chunks and residue 3 two, so the last period is partial and import must accept per-residue run
// counts of ceil((npc - r) / step). The device group alternates per residue.
struct PartialPeriodTables {
    KvChunkAddressTable unrolled;
    KvChunkAddressTable strided;
};

PartialPeriodTables partial_period_tables(const std::vector<int64_t>& strides) {
    constexpr uint32_t kStep = 4;
    constexpr uint32_t kChunks = 11;
    KvChunkAddressTableConfig cfg{
        .num_layers = 1, .max_sequence_length = kChunks * 32, .num_slots = 2, .chunk_n_tokens = 32};
    const std::vector<uint64_t> bases{0x10'0000, 0x20'0000, 0x30'0000, 0x50'0000};
    auto addr = [&](uint32_t slot, uint32_t i) {
        const int64_t offset = static_cast<int64_t>(i / kStep) * strides[i % kStep];
        return bases[i % kStep] + slot * 0x100'0000ULL + static_cast<uint64_t>(offset);
    };
    PartialPeriodTables t{
        KvChunkAddressTable(std::map<std::string, KvChunkAddressTableConfig>{{"kv", cfg}}),
        KvChunkAddressTable(std::map<std::string, KvChunkAddressTable::NamedConfigInit>{
            {"kv", {.config = cfg, .compression = ChunkCompression::kStridedRows}}})};
    auto grp_a = t.unrolled.add_device_group({make_proto_fnid(0, 0)});
    auto grp_b = t.unrolled.add_device_group({make_proto_fnid(0, 1)});
    t.strided.add_device_group({make_proto_fnid(0, 0)});
    t.strided.add_device_group({make_proto_fnid(0, 1)});
    for (uint32_t slot = 0; slot < 2; slot++) {
        for (uint32_t i = 0; i < kChunks; i++) {
            t.unrolled.set(
                0,
                i * 32,
                slot,
                KvCacheLocation{
                    .noc_addr = addr(slot, i), .size_bytes = 512, .device_group_index = i % 2 ? grp_b : grp_a});
        }
        std::vector<uint64_t> row_bases;
        row_bases.reserve(kStep);
        for (uint32_t r = 0; r < kStep; r++) {
            row_bases.push_back(addr(slot, r));
        }
        t.strided.set_strided_row(0, slot, 512, row_bases, strides, {grp_a, grp_b, grp_a, grp_b});
    }
    return t;
}

TEST(KvChunkAddressTableProtobuf, SetStridedRowPartialPeriodNegativeStrideMatchesUnrolled) {
    // One negative stride for every residue (the export detects a period only when the stride is
    // uniform): both builds export the same runs and round-trip as STRIDED_ROWS.
    DualWriteEnvGuard guard("0");
    auto t = partial_period_tables({-0x400, -0x400, -0x400, -0x400});
    EXPECT_EQ(t.strided.lookup(0, 10 * 32, 1).noc_addr, 0x130'0000ULL - 2 * 0x400);  // residue 2, third chunk
    expect_tables_equal(t.unrolled, t.strided);
    ::tt::disaggregation::proto::KvChunkAddressTable pb_unrolled;
    ::tt::disaggregation::proto::KvChunkAddressTable pb_strided;
    ASSERT_TRUE(pb_unrolled.ParseFromString(export_to_protobuf(t.unrolled)));
    ASSERT_TRUE(pb_strided.ParseFromString(export_to_protobuf(t.strided)));
    pb_unrolled.clear_origin_host();
    pb_strided.clear_origin_host();
    EXPECT_EQ(pb_unrolled.SerializeAsString(), pb_strided.SerializeAsString());
    auto restored = import_from_protobuf(pb_strided.SerializeAsString());
    EXPECT_EQ(restored.compression(0), ChunkCompression::kStridedRows);
    expect_tables_equal(t.strided, restored);
}

TEST(KvChunkAddressTableProtobuf, SetStridedRowPartialPeriodMixedStridesRoundTrip) {
    // A different stride per residue, two of them negative: the strided row reads back like the
    // per-chunk one and survives export/import as STRIDED_ROWS.
    DualWriteEnvGuard guard("0");
    auto t = partial_period_tables({0x100, -0x200, 0x300, -0x400});
    EXPECT_EQ(t.strided.lookup(0, 10 * 32, 1).noc_addr, 0x130'0000ULL + 2 * 0x300);  // residue 2, third chunk
    EXPECT_EQ(t.strided.lookup(0, 7 * 32, 0).noc_addr, 0x50'0000ULL - 0x400);        // residue 3, last chunk
    expect_tables_equal(t.unrolled, t.strided);
    auto restored = import_from_protobuf(export_to_protobuf(t.strided));
    EXPECT_EQ(restored.compression(0), ChunkCompression::kStridedRows);
    expect_tables_equal(t.strided, restored);
}

TEST(KvChunkAddressTableProtobuf, ShardedRowRunsRoundTrip) {
    // SP-sharded row: 4 devices each own a contiguous 5-chunk block of every 20-chunk span,
    // and each device round-robins its own chunks over 8 banks. The row switches device group
    // every 5 chunks and only repeats after 8 spans (period 160, well past any small cap), so
    // it compresses only with a per-residue device group and a long period.
    DualWriteEnvGuard guard("0");
    constexpr uint32_t kDevices = 4;
    constexpr uint32_t kBlock = 5;
    constexpr uint32_t kBanks = 8;
    constexpr uint32_t kPeriod = kDevices * kBlock * kBanks;
    constexpr uint32_t kChunks = 400;
    constexpr uint64_t kChunkBytes = 0x4000;
    KvChunkAddressTableConfig cfg{
        .num_layers = 3, .max_sequence_length = kChunks * 32, .num_slots = 2, .chunk_n_tokens = 32};
    KvChunkAddressTable original(cfg);
    std::vector<DeviceGroupIndex> groups;
    groups.reserve(kDevices);
    for (uint32_t d = 0; d < kDevices; d++) {
        groups.push_back(original.add_device_group({make_proto_fnid(0, d)}));
    }
    std::array<uint32_t, kDevices> counters{};
    for (uint32_t slot = 0; slot < cfg.num_slots; slot++) {
        for (uint32_t layer = 0; layer < cfg.num_layers; layer++) {
            for (uint32_t i = 0; i < kChunks; i++) {
                const uint32_t d = (i / kBlock) % kDevices;
                const uint32_t n = counters[d]++;
                original.set(
                    layer,
                    i * 32,
                    slot,
                    KvCacheLocation{
                        .noc_addr =
                            (static_cast<uint64_t>(n % kBanks) << 32) | (0x10000ULL + (n / kBanks) * kChunkBytes),
                        .size_bytes = 512,
                        .device_group_index = groups[d]});
            }
        }
    }

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    ASSERT_EQ(pb.configs(0).compression(), ::tt::disaggregation::proto::STRIDED_ROWS);
    EXPECT_EQ(pb.entries_size(), 0);
    EXPECT_EQ(pb.runs_size(), static_cast<int>(cfg.num_slots * cfg.num_layers * kPeriod));
    for (const auto& run : pb.runs()) {
        EXPECT_EQ(run.chunk_step(), kPeriod);
        EXPECT_EQ(run.device_group_index(), *groups[(run.start_chunk() / kBlock) % kDevices]);
    }

    auto restored = import_from_protobuf(pb.SerializeAsString());
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, MixedCompressionPerConfigRoundTrip) {
    // Compression is per-config: the affine config exports STRIDED_ROWS, the pseudo-random
    // config stays UNROLLED. The importer must honor both tags in one table.
    DualWriteEnvGuard guard("0");  // runs-only for the strided config
    std::map<std::string, KvChunkAddressTableConfig> configs = {
        {"aff", {.num_layers = 1, .max_sequence_length = 64 * 32, .num_slots = 1, .chunk_n_tokens = 32}},
        {"rnd", {.num_layers = 1, .max_sequence_length = 64 * 32, .num_slots = 1, .chunk_n_tokens = 32}},
    };
    KvChunkAddressTable original(configs);
    auto grp = original.add_device_group({make_proto_fnid(0, 0)});
    for (uint32_t i = 0; i < 64; i++) {
        original.set(
            0,
            i * 32,
            0,
            KvCacheLocation{.noc_addr = 0x1'0000'0000ULL + i * 0x8000ULL, .size_bytes = 512, .device_group_index = grp},
            "aff");
        const uint64_t h = pseudo_rand(1, 0, i * 32);
        original.set(
            0,
            i * 32,
            0,
            KvCacheLocation{
                .noc_addr = 0x1'0000'0000ULL + (h & 0xFFFF'FFFFULL), .size_bytes = 512, .device_group_index = grp},
            "rnd");
    }

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    ASSERT_EQ(pb.configs_size(), 2);
    for (const auto& c : pb.configs()) {
        if (c.name() == "aff") {
            EXPECT_EQ(c.compression(), ::tt::disaggregation::proto::STRIDED_ROWS);
        } else {
            EXPECT_EQ(c.compression(), ::tt::disaggregation::proto::UNROLLED);
        }
    }
    EXPECT_EQ(pb.runs_size(), 1);      // the affine config's single row
    EXPECT_EQ(pb.entries_size(), 64);  // the random config's entries

    auto restored = import_from_protobuf(pb.SerializeAsString());
    EXPECT_EQ(restored.compression(restored.config_id_of("aff")), ChunkCompression::kStridedRows);
    EXPECT_EQ(restored.compression(restored.config_id_of("rnd")), ChunkCompression::kUnrolled);
    expect_tables_equal(original, restored);

    // A re-export of the mixed table must preserve the per-config forms: the strided config
    // serializes from its map (no detection), the unrolled one re-detects nothing.
    ::tt::disaggregation::proto::KvChunkAddressTable pb2;
    ASSERT_TRUE(pb2.ParseFromString(export_to_protobuf(restored)));
    EXPECT_EQ(pb2.runs_size(), 1);
    EXPECT_EQ(pb2.entries_size(), 64);
}

TEST(KvChunkAddressTableProtobuf, FormatVersionTag) {
    auto table = make_strided_table();

    // Export stamps the current version + origin host.
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(table)));
    EXPECT_EQ(pb.format_version(), 1u);
    EXPECT_FALSE(pb.origin_host().empty());

    // Legacy files (no tag => 0) still read.
    pb.set_format_version(0);
    EXPECT_NO_THROW(import_from_protobuf(pb.SerializeAsString()));

    // A newer-than-known tag is rejected loudly (fail-closed versioning).
    pb.set_format_version(2);
    EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
}

TEST(KvChunkAddressTableProtobuf, GoldenV1ArtifactReads) {
    // Genuine pre-compression artifact: written by the pre-change code (main @ fd3cf5f897c,
    // 2 layers x 2 slots x 96 chunks, affine rows, stride 0x10000 from per-row bases).
    // Freezes the v1 wire contract — any drift in how we read old files fails here.
    // Embedded via .inc (CI test runners ship binaries, not the source tree — no filesystem
    // path can find a data file there). kv_chunk_table_v1_golden.pb alongside is the
    // human-inspectable original; regenerate the .inc from it when regenerating the golden.
    auto restored = import_from_protobuf(
        std::string(reinterpret_cast<const char*>(kKvChunkTableV1GoldenPb), kKvChunkTableV1GoldenPbSize));

    ASSERT_EQ(restored.num_configs(), 1u);
    const auto& cfg = restored.config();
    EXPECT_EQ(cfg.num_layers, 2u);
    EXPECT_EQ(cfg.num_slots, 2u);
    EXPECT_EQ(cfg.max_sequence_length, 96 * 32u);
    EXPECT_EQ(restored.compression(0), ChunkCompression::kUnrolled);  // legacy = unrolled
    EXPECT_EQ(cfg.tensor_type, KvChunkTensorType::Kv);                // legacy = KV
    EXPECT_EQ(restored.get_host(make_proto_fnid(0, 0)), "legacy-host");
    for (uint32_t slot = 0; slot < 2; slot++) {
        for (uint32_t layer = 0; layer < 2; layer++) {
            const uint64_t base = 0x1'0000'0000ULL + (slot * 2 + layer) * 0x1000'0000ULL;
            for (uint32_t i = 0; i < 96; i++) {
                const auto loc = restored.lookup(layer, i * 32, slot);
                ASSERT_EQ(loc.noc_addr, base + i * 0x10000ULL) << "slot=" << slot << " layer=" << layer << " i=" << i;
                EXPECT_EQ(loc.size_bytes, 512u);
            }
        }
    }
}

TEST(KvChunkAddressTableProtobuf, DualWriteSurvivesReexport) {
    // A small dual-written table imports as an in-memory StridedRowMap (runs authoritative).
    // Re-exporting THAT must keep the entries mirror for old readers downstream.
    DualWriteEnvGuard guard(kDualWriteOn);
    auto original = make_strided_table();

    auto first = import_from_protobuf(export_to_protobuf(original));
    ASSERT_EQ(first.compression(0), ChunkCompression::kStridedRows);

    ::tt::disaggregation::proto::KvChunkAddressTable pb2;
    ASSERT_TRUE(pb2.ParseFromString(export_to_protobuf(first)));
    EXPECT_EQ(pb2.runs_size(), 4);
    EXPECT_EQ(pb2.entries_size(), 4 * 96);  // mirror survived the re-export

    auto second = import_from_protobuf(pb2.SerializeAsString());
    expect_tables_equal(original, second);
}

TEST(KvChunkAddressTableProtobuf, DualWriteMirrorsEntriesBelowThreshold) {
    DualWriteEnvGuard guard(kDualWriteOn);  // opt in: a small table then dual-writes
    auto original = make_strided_table();

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    EXPECT_EQ(pb.runs_size(), 4);
    EXPECT_EQ(pb.entries_size(), 4 * 96);  // every chunk mirrored

    auto restored = import_from_protobuf(pb.SerializeAsString());
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, DefaultExportIsRunsOnly) {
    // The shipped default: no env override, compressible config -> runs only, no entries
    // mirror. This is what makes compression pay off in file size.
    DualWriteEnvGuard guard(nullptr);
    auto original = make_strided_table();

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    EXPECT_EQ(pb.runs_size(), 4);
    EXPECT_EQ(pb.entries_size(), 0);
    ASSERT_EQ(pb.configs_size(), 1);
    EXPECT_EQ(pb.configs(0).compression(), ::tt::disaggregation::proto::STRIDED_ROWS);

    auto restored = import_from_protobuf(pb.SerializeAsString());
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, UnparsableDualWriteBudgetFallsBackToDefault) {
    // A malformed override must not silently resurrect the mirror.
    DualWriteEnvGuard guard("not-a-number");
    auto original = make_strided_table();

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    EXPECT_EQ(pb.runs_size(), 4);
    EXPECT_EQ(pb.entries_size(), 0);
}

TEST(KvChunkAddressTableProtobuf, NegativeStrideRoundTrip) {
    // Address-decreasing layout: exercises the sint64/zigzag stride path (addr_stride < 0).
    DualWriteEnvGuard guard("0");
    KvChunkAddressTableConfig cfg{.num_layers = 1, .max_sequence_length = 64 * 32, .num_slots = 1, .chunk_n_tokens = 32};
    KvChunkAddressTable original(cfg);
    auto grp = original.add_device_group({make_proto_fnid(0, 0)});
    const uint64_t base = 0x1'0000'0000ULL + 64 * 0x8000ULL;
    for (uint32_t i = 0; i < 64; i++) {
        original.set(
            0,
            i * 32,
            0,
            KvCacheLocation{.noc_addr = base - i * 0x8000ULL, .size_bytes = 512, .device_group_index = grp});
    }

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(original)));
    ASSERT_EQ(pb.runs_size(), 1);
    EXPECT_EQ(pb.runs(0).addr_stride(), -0x8000);

    auto restored = import_from_protobuf(pb.SerializeAsString());
    expect_tables_equal(original, restored);
}

TEST(KvChunkAddressTableProtobuf, PartiallyPopulatedCompressibleRoundTrip) {
    // Some rows fully populated + compressible, some never set. Detection tolerates all-unset
    // rows; after the runs round trip those rows must read back zeroed (unset-cell semantics).
    DualWriteEnvGuard guard("0");
    KvChunkAddressTableConfig cfg{.num_layers = 2, .max_sequence_length = 64 * 32, .num_slots = 2, .chunk_n_tokens = 32};
    KvChunkAddressTable original(cfg);
    auto grp = original.add_device_group({make_proto_fnid(0, 0)});
    // Populate only (slot 0, layer 0) and (slot 1, layer 1); leave the other two rows unset.
    for (auto [slot, layer] : {std::pair{0u, 0u}, {1u, 1u}}) {
        const uint64_t base = 0x1'0000'0000ULL + (slot * 2 + layer) * 0x1000'0000ULL;
        for (uint32_t i = 0; i < 64; i++) {
            original.set(
                layer,
                i * 32,
                slot,
                KvCacheLocation{.noc_addr = base + i * 0x8000ULL, .size_bytes = 512, .device_group_index = grp});
        }
    }

    auto restored = import_from_protobuf(export_to_protobuf(original));
    ASSERT_EQ(restored.compression(0), ChunkCompression::kStridedRows);
    expect_tables_equal(original, restored);
    // Unset rows come back zeroed.
    EXPECT_EQ(restored.lookup(1, 0, 0).noc_addr, 0u);
    EXPECT_EQ(restored.lookup(0, 0, 1).noc_addr, 0u);
}

TEST(KvChunkAddressTableProtobuf, StridedVisitRangeBlockCyclicSubRange) {
    // visit_range sub-range on a step>1 (block-cyclic) map: exercises the view's
    // cross-residue first_+i_ arithmetic, which step-1 rows never do.
    DualWriteEnvGuard guard("0");
    constexpr uint32_t kBanks = 4;
    constexpr uint32_t kChunks = 32;  // 8 periods
    KvChunkAddressTableConfig cfg{
        .num_layers = 1, .max_sequence_length = kChunks * 32, .num_slots = 1, .chunk_n_tokens = 32};
    KvChunkAddressTable original(cfg);
    auto grp = original.add_device_group({make_proto_fnid(0, 0)});
    for (uint32_t i = 0; i < kChunks; i++) {
        original.set(
            0,
            i * 32,
            0,
            KvCacheLocation{
                .noc_addr = 0x1'0000'0000ULL + (i % kBanks) * 0x2000ULL + (i / kBanks) * 0x10000ULL,
                .size_bytes = 512,
                .device_group_index = grp});
    }
    auto table = import_from_protobuf(export_to_protobuf(original));
    ASSERT_EQ(table.compression(0), ChunkCompression::kStridedRows);
    ASSERT_EQ(table.num_position_chunks(), kChunks);

    table.visit_range(0, 0, kChunks * 32, 0, 0, [&](auto range) {
        ASSERT_EQ(range.size(), kChunks);
        for (uint32_t i = 0; i < kChunks; i++) {
            EXPECT_EQ(range[i].noc_addr, original.lookup(0, i * 32, 0).noc_addr) << "chunk " << i;
        }
    });
    // Sub-range crossing residue classes: chunks [3, 11).
    table.visit_range(0, 3 * 32, 11 * 32, 0, 0, [&](auto range) {
        ASSERT_EQ(range.size(), 8u);
        for (uint32_t k = 0; k < 8; k++) {
            EXPECT_EQ(range[k].noc_addr, original.lookup(0, (3 + k) * 32, 0).noc_addr) << "subrange chunk " << k;
        }
    });
}

TEST(KvChunkAddressTableProtobuf, RunValidationThrowsMoreNegatives) {
    // Companion to RunValidationThrows: duplicate residue, incomplete residue coverage,
    // count==0, and step > npc. Fixture rows have 2 chunks (64/32) and are step 1.
    auto make_pb = [] {
        ::tt::disaggregation::proto::KvChunkAddressTable pb;
        auto* c = pb.add_configs();
        c->set_name("0");
        c->set_num_layers(1);
        c->set_max_sequence_length(64);
        c->set_num_slots(1);
        c->set_chunk_n_tokens(32);
        c->set_compression(::tt::disaggregation::proto::STRIDED_ROWS);
        auto* g = pb.add_device_groups();
        g->add_fabric_node_ids()->set_mesh_id(0);
        return pb;
    };
    auto add_run = [](::tt::disaggregation::proto::KvChunkAddressTable& pb, uint32_t start, uint32_t step, uint32_t count) {
        auto* r = pb.add_runs();
        r->set_config_idx(0);
        r->set_start_chunk(start);
        r->set_chunk_step(step);
        r->set_count(count);
        r->set_base_noc_addr(0x1'0000'0000ULL);
        r->set_size_bytes(512);
    };

    {  // duplicate residue (two runs with start_chunk 0)
        auto pb = make_pb();
        add_run(pb, 0, 1, 2);
        add_run(pb, 0, 1, 2);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // step 2 covers residues {0,1} but only residue 0 present -> incomplete coverage
        auto pb = make_pb();
        add_run(pb, 0, 2, 1);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // count == 0
        auto pb = make_pb();
        add_run(pb, 0, 1, 0);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // chunk_step > npc (2 chunks exist)
        auto pb = make_pb();
        add_run(pb, 0, 4, 1);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // STRIDED_ROWS config with zero runs at all
        auto pb = make_pb();
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
}

TEST(KvChunkAddressTableProtobuf, StridedVisitRangeRoundTrip) {
    // Exercise visit_range on an in-memory StridedRowMap (import of a runs-only table):
    // full-row range, sub-range, and empty range, plus iterator arithmetic — the path
    // expect_tables_equal's per-entry lookup() does not cover.
    DualWriteEnvGuard guard("0");
    auto original = make_strided_table();  // affine rows: base + i*0x10000
    auto table = import_from_protobuf(export_to_protobuf(original));
    ASSERT_EQ(table.compression(0), ChunkCompression::kStridedRows);

    table.visit_range(1, 0, 96 * 32, 1, 0, [&](auto range) {
        ASSERT_EQ(range.size(), 96u);
        for (uint32_t i = 0; i < 96; i++) {
            EXPECT_EQ(range[i].noc_addr, (0x1'0000'0000ULL + 3 * 0x1000'0000ULL) + i * 0x10000ULL) << "chunk " << i;
        }
        // Iterator arithmetic: random access + signed distance both directions.
        auto b = range.begin();
        auto e = range.end();
        EXPECT_EQ(e - b, 96);
        EXPECT_EQ(b - e, -96);
        EXPECT_EQ((*(b + 5)).noc_addr, range[5].noc_addr);
        EXPECT_EQ((*(e - 1)).noc_addr, range[95].noc_addr);
    });

    // Sub-range: chunks [10, 20) of the row (positions 320..640).
    table.visit_range(1, 320, 640, 1, 0, [&](auto range) {
        ASSERT_EQ(range.size(), 10u);
        EXPECT_EQ(range[0].noc_addr, (0x1'0000'0000ULL + 3 * 0x1000'0000ULL) + 10 * 0x10000ULL);
    });

    // Empty range (start == end): zero entries, not one.
    table.visit_range(1, 320, 320, 1, 0, [&](auto range) { EXPECT_EQ(range.size(), 0u); });
}

TEST(KvChunkAddressTableProtobuf, RunValidationThrows) {
    // The fixture is tagged STRIDED_ROWS so each case actually reaches the run validators
    // (an UNROLLED tag would reject the run at the compression-tag check first).
    auto make_pb = [] {
        ::tt::disaggregation::proto::KvChunkAddressTable pb;
        auto* c = pb.add_configs();
        c->set_name("0");
        c->set_num_layers(1);
        c->set_max_sequence_length(64);
        c->set_num_slots(1);
        c->set_chunk_n_tokens(32);
        c->set_compression(::tt::disaggregation::proto::STRIDED_ROWS);
        auto* g = pb.add_device_groups();
        g->add_fabric_node_ids()->set_mesh_id(0);
        return pb;
    };

    {  // chunk_step 0
        auto pb = make_pb();
        auto* r = pb.add_runs();
        r->set_config_idx(0);
        r->set_chunk_step(0);
        r->set_count(1);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // count does not tile the row: 2 chunks exist (64/32), a step-1 run needs count==2
        auto pb = make_pb();
        auto* r = pb.add_runs();
        r->set_config_idx(0);
        r->set_start_chunk(0);  // valid residue (start_chunk < chunk_step)
        r->set_chunk_step(1);
        r->set_count(3);  // wrong: would cover chunks 0..2, but only 0..1 exist
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // start_chunk >= chunk_step (residue out of range)
        auto pb = make_pb();
        auto* r = pb.add_runs();
        r->set_config_idx(0);
        r->set_start_chunk(2);
        r->set_chunk_step(2);
        r->set_count(1);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // config_idx out of range
        auto pb = make_pb();
        auto* r = pb.add_runs();
        r->set_config_idx(7);
        r->set_chunk_step(1);
        r->set_count(1);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
    {  // run targets an UNROLLED config
        auto pb = make_pb();
        pb.mutable_configs(0)->set_compression(::tt::disaggregation::proto::UNROLLED);
        auto* r = pb.add_runs();
        r->set_config_idx(0);
        r->set_chunk_step(1);
        r->set_count(1);
        EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
    }
}

TEST(KvChunkAddressTableProtobuf, DuplicateConfigNameThrows) {
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    for (int i = 0; i < 2; i++) {
        auto* c = pb.add_configs();
        c->set_name("dup");
        c->set_num_layers(1);
        c->set_max_sequence_length(32);
        c->set_num_slots(1);
        c->set_chunk_n_tokens(32);
    }
    EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
}

TEST(KvChunkAddressTableProtobuf, EntryConfigIdxOutOfRangeThrows) {
    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    auto* c = pb.add_configs();
    c->set_name("only");
    c->set_num_layers(1);
    c->set_max_sequence_length(32);
    c->set_num_slots(1);
    c->set_chunk_n_tokens(32);
    auto* e = pb.add_entries();
    e->set_layer(0);
    e->set_position(0);
    e->set_slot(0);
    e->set_noc_addr(0x1);
    e->set_size_bytes(10);
    e->set_config_idx(5);  // only one config (idx 0) exists
    EXPECT_ANY_THROW(import_from_protobuf(pb.SerializeAsString()));
}

TEST(KvChunkAddressTableProtobuf, EmptyStridedConfigRoundTrips) {
    // A STRIDED_ROWS config that never got a row exports as an empty UNROLLED config (zero runs would
    // be rejected on import as malformed), next to a populated strided config.
    DualWriteEnvGuard guard("0");
    KvChunkAddressTableConfig cfg{.num_layers = 2, .max_sequence_length = 256, .num_slots = 2, .chunk_n_tokens = 32};
    KvChunkAddressTable table(std::map<std::string, KvChunkAddressTable::NamedConfigInit>{
        {"a", {.config = cfg, .compression = ChunkCompression::kStridedRows}},
        {"b", {.config = cfg, .compression = ChunkCompression::kStridedRows}}});
    auto g0 = table.add_device_group({make_proto_fnid(0, 0)});
    table.set_strided_row(1, 0, 64, {0x100, 0x200}, {0x10, 0x20}, {g0, g0}, table.config_id_of("a"));

    ::tt::disaggregation::proto::KvChunkAddressTable pb;
    ASSERT_TRUE(pb.ParseFromString(export_to_protobuf(table)));
    ASSERT_EQ(pb.configs_size(), 2);
    auto restored = import_from_protobuf(pb.SerializeAsString());
    EXPECT_EQ(restored.compression(restored.config_id_of("a")), ChunkCompression::kStridedRows);
    EXPECT_EQ(restored.compression(restored.config_id_of("b")), ChunkCompression::kUnrolled);
    expect_tables_equal(table, restored);

    // Every config strided and empty.
    KvChunkAddressTable empty(std::map<std::string, KvChunkAddressTable::NamedConfigInit>{
        {"a", {.config = cfg, .compression = ChunkCompression::kStridedRows}}});
    auto restored_empty = import_from_protobuf(export_to_protobuf(empty));
    EXPECT_EQ(restored_empty.lookup(0, 0, 0).size_bytes, 0u);
}

TEST(KvChunkAddressTableProtobuf, SingleChunkResidueStrideIsCanonical) {
    // 8 position chunks, step 6: residues 0-1 hold two chunks, residues 2-5 hold one, so their stride
    // is never used. Rows that differ only in those unused strides export the same bytes.
    DualWriteEnvGuard guard("0");
    KvChunkAddressTableConfig cfg{.num_layers = 1, .max_sequence_length = 256, .num_slots = 1, .chunk_n_tokens = 32};
    auto make = [&](int64_t unused_stride) {
        KvChunkAddressTable t(std::map<std::string, KvChunkAddressTable::NamedConfigInit>{
            {"kv", {.config = cfg, .compression = ChunkCompression::kStridedRows}}});
        auto g = t.add_device_group({make_proto_fnid(0, 0)});
        std::vector<uint64_t> bases{0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000};
        std::vector<int64_t> strides{0x100, 0x100, unused_stride, unused_stride, unused_stride, unused_stride};
        t.set_strided_row(0, 0, 64, bases, strides, std::vector<DeviceGroupIndex>(6, g));
        return t;
    };
    auto a = make(0);
    auto b = make(0x12345);
    expect_tables_equal(a, b);
    EXPECT_EQ(b.lookup(0, 6 * 32, 0).noc_addr, 0x1100u);  // residue 0, second chunk
    ::tt::disaggregation::proto::KvChunkAddressTable pb_a;
    ::tt::disaggregation::proto::KvChunkAddressTable pb_b;
    ASSERT_TRUE(pb_a.ParseFromString(export_to_protobuf(a)));
    ASSERT_TRUE(pb_b.ParseFromString(export_to_protobuf(b)));
    pb_a.clear_origin_host();
    pb_b.clear_origin_host();
    EXPECT_EQ(pb_a.SerializeAsString(), pb_b.SerializeAsString());
}

}  // namespace
}  // namespace tt::tt_metal::internal::disaggregation
