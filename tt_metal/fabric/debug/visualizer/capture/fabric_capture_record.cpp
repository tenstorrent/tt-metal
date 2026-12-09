// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_record.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::capture {

namespace {

using json = nlohmann::ordered_json;
using visualizer::JsonObjectReader;
using visualizer::JsonValueReader;

// How the record's read errors name it.
constexpr std::string_view k_record_document_name = "Fabric capture record";

// A core's coordinates as [x, y].
json make_core_json(const manifest::CoreCoordinates& core) { return json::array({core.x, core.y}); }

// ============ Writing ============

template <typename T>
json make_optional_json(const std::optional<T>& value) {
    return value.has_value() ? json(*value) : json(nullptr);
}

json make_manifest_identity_json(const ManifestIdentity& manifest) {
    json out;
    out["file"] = manifest.file;
    out["blake3"] = manifest.blake3;
    out["run_id"] = manifest.run_id;
    out["mpi_rank"] = manifest.mpi_rank;
    out["world_size"] = manifest.world_size;
    out["host_name"] = manifest.host_name;
    out["git_sha"] = manifest.git_sha;
    return out;
}

json make_read_record_json(const ReadRecord& read) {
    json out;
    out["address"] = read.address;
    out["size_bytes"] = read.size_bytes;
    out["t_ns"] = read.t_ns;
    out["bin_offset"] = make_optional_json(read.bin_offset);
    out["error"] = make_optional_json(read.error);
    return out;
}

json make_read_records_json(const std::vector<ReadRecord>& reads) {
    json out = json::array();
    for (const ReadRecord& read : reads) {
        out.push_back(make_read_record_json(read));
    }
    return out;
}

json make_round_record_json(const RoundRecord& round) {
    json out;
    out["round"] = round.round;
    out["t_ns"] = round.t_ns;
    out["reads"] = make_read_records_json(round.reads);
    return out;
}

json make_multi_sampled_region_json(const MultiSampledRegion& region) {
    json out;
    out["kind"] = visualizer::lower_enum_name(region.kind);
    out["address"] = region.address;
    out["size_bytes"] = region.size_bytes;
    return out;
}

// A router: where its core was found, then its rounds and its full read. Its path is its key and its chip's.
json make_router_record_json(const RouterRecord& router) {
    const RouterTarget& target = router.target;
    json out;
    out["eth_chan"] = target.router.eth_chan;
    out["manifest_core"] = make_core_json(target.router.virtual_core);
    out["stream_register_addresses"] = target.router.stream_register_addresses;
    json multi_sampled = json::array();
    for (const MultiSampledRegion& region : target.router.multi_sampled_regions) {
        multi_sampled.push_back(make_multi_sampled_region_json(region));
    }
    out["multi_sampled_regions"] = std::move(multi_sampled);
    out["reader_core"] = target.reader_core.has_value() ? make_core_json(*target.reader_core) : json(nullptr);
    out["location"] = target.location.has_value() ? json(visualizer::lower_enum_name(*target.location)) : json(nullptr);
    out["discovery_skipped"] = target.discovery_skipped;
    json rounds = json::array();
    for (const RoundRecord& round : router.rounds) {
        rounds.push_back(make_round_record_json(round));
    }
    out["rounds"] = std::move(rounds);
    out["reads"] = make_read_records_json(router.reads);
    return out;
}

json make_chip_record_json(const ChipRecord& chip) {
    json out;
    out["asic_id"] = manifest::make_asic_id_text(chip.asic_id.value);
    out["reader_chip_id"] = make_optional_json(chip.reader_chip_id);
    out["location"] = visualizer::lower_enum_name(chip.location);
    json routers = json::object();
    for (const RouterRecord& router : chip.routers) {
        routers[manifest::router_key(router.target.router.path.key)] = make_router_record_json(router);
    }
    out["routers"] = std::move(routers);
    return out;
}

// ============ Reading ============

// An enum as visualizer::lower_enum_name writes it.
template <typename E>
E read_enum(const JsonValueReader& value) {
    const std::string name = value.read<std::string>();
    const std::optional<E> parsed = visualizer::parse_lower_enum_name<E>(name);
    if (!parsed.has_value()) {
        value.fail("is \"{}\", which names no value this reader knows", name);
    }
    return *parsed;
}

template <typename E>
std::optional<E> read_nullable_enum(const JsonValueReader& value) {
    return value.is_null() ? std::nullopt : std::optional(read_enum<E>(value));
}

// The object key `key` of `entry`, read by `parse`, which fails on text that isn't one. Fails naming the entry.
template <typename Parse>
auto parse_key(const JsonValueReader& entry, std::string_view key, Parse parse) -> decltype(parse(key)) {
    try {
        return parse(key);
    } catch (const std::exception&) {
        entry.fail("is keyed \"{}\", which isn't a path", key);
    }
}

// An ASIC id as manifest::make_asic_id_text writes it.
manifest::HexU64 read_asic_id(const JsonValueReader& value) {
    const std::string text = value.read<std::string>();
    const std::optional<uint64_t> asic_id = manifest::parse_asic_id_text(text);
    if (!asic_id.has_value()) {
        value.fail("is \"{}\", not an ASIC id written as 0x and 16 hex digits", text);
    }
    return manifest::HexU64{*asic_id};
}

manifest::CoreCoordinates read_core(const JsonValueReader& value) {
    const std::vector<uint32_t> coordinates = value.read_array_of<uint32_t>();
    if (coordinates.size() != 2) {
        value.fail("holds {} numbers, not an [x, y] pair", coordinates.size());
    }
    return manifest::CoreCoordinates{.x = coordinates[0], .y = coordinates[1]};
}

std::optional<manifest::CoreCoordinates> read_nullable_core(const JsonValueReader& value) {
    return value.is_null() ? std::nullopt : std::optional(read_core(value));
}

ManifestIdentity read_manifest_identity(const JsonValueReader& value) {
    return value.read_object([](JsonObjectReader& manifest_json) {
        return ManifestIdentity{
            .file = manifest_json.take<std::string>("file"),
            .blake3 = manifest_json.take<std::string>("blake3"),
            .run_id = manifest_json.take<std::string>("run_id"),
            .mpi_rank = manifest_json.take<uint32_t>("mpi_rank"),
            .world_size = manifest_json.take<uint32_t>("world_size"),
            .host_name = manifest_json.take<std::string>("host_name"),
            .git_sha = manifest_json.take<std::string>("git_sha"),
        };
    });
}

ReadRecord read_read_record(const JsonValueReader& value) {
    return value.read_object([](JsonObjectReader& read_json) {
        return ReadRecord{
            .address = read_json.take<uint64_t>("address"),
            .size_bytes = read_json.take<uint32_t>("size_bytes"),
            .t_ns = read_json.take<uint64_t>("t_ns"),
            .bin_offset = read_json.take("bin_offset").read_nullable<uint64_t>(),
            .error = read_json.take("error").read_nullable<std::string>(),
        };
    });
}

std::vector<ReadRecord> read_read_records(const JsonValueReader& value) {
    std::vector<ReadRecord> reads;
    value.read_array([&reads](const JsonValueReader& read) { reads.push_back(read_read_record(read)); });
    return reads;
}

RoundRecord read_round_record(const JsonValueReader& value) {
    return value.read_object([](JsonObjectReader& round_json) {
        return RoundRecord{
            .round = round_json.take<uint32_t>("round"),
            .t_ns = round_json.take<uint64_t>("t_ns"),
            .reads = read_read_records(round_json.take("reads")),
        };
    });
}

MultiSampledRegion read_multi_sampled_region(const JsonValueReader& value) {
    return value.read_object([](JsonObjectReader& region_json) {
        return MultiSampledRegion{
            .kind = read_enum<RegionKind>(region_json.take("kind")),
            .address = region_json.take<uint64_t>("address"),
            .size_bytes = region_json.take<uint32_t>("size_bytes"),
        };
    });
}

RouterRecord read_router_record(const JsonValueReader& value, manifest::RouterRef path) {
    return value.read_object([&path](JsonObjectReader& router_json) {
        RouterRecord router{
            .target =
                RouterTarget{
                    .router =
                        PlannedRouter{
                            .path = path,
                            .eth_chan = router_json.take<uint32_t>("eth_chan"),
                            .virtual_core = read_core(router_json.take("manifest_core")),
                            .stream_register_addresses =
                                router_json.take("stream_register_addresses").read_array_of<uint64_t>(),
                        },
                    .reader_core = read_nullable_core(router_json.take("reader_core")),
                    .location = read_nullable_enum<CoreLocation>(router_json.take("location")),
                    .discovery_skipped = router_json.take<bool>("discovery_skipped"),
                },
        };
        router_json.take("multi_sampled_regions").read_array([&router](const JsonValueReader& region) {
            router.target.router.multi_sampled_regions.push_back(read_multi_sampled_region(region));
        });
        router_json.take("rounds").read_array(
            [&router](const JsonValueReader& round) { router.rounds.push_back(read_round_record(round)); });
        router.reads = read_read_records(router_json.take("reads"));
        return router;
    });
}

ChipRecord read_chip_record(const JsonValueReader& value, FabricNodeId path) {
    return value.read_object([&path](JsonObjectReader& chip_json) {
        ChipRecord chip{
            .path = path,
            .asic_id = read_asic_id(chip_json.take("asic_id")),
            .reader_chip_id = chip_json.take("reader_chip_id").read_nullable<int32_t>(),
            .location = read_enum<ChipLocation>(chip_json.take("location")),
        };
        chip_json.take("routers").read_object([&chip](JsonObjectReader& routers_json) {
            routers_json.take_each([&chip](std::string_view key, const JsonValueReader& router) {
                const manifest::RouterKey router_key = parse_key(router, key, manifest::parse_router_key);
                chip.routers.push_back(read_router_record(router, {.node = chip.path, .key = router_key}));
            });
        });
        return chip;
    });
}

}  // namespace

json make_capture_record_json(const CaptureRecord& record) {
    json out;
    out["capture_version"] = visualizer::k_capture_version;
    out["file_kind"] = std::string(visualizer::k_capture_file_kind);
    out["manifest"] = make_manifest_identity_json(record.manifest);

    json capture;
    capture["capture_id"] = record.capture.capture_id;
    capture["git_sha"] = record.capture.git_sha;
    capture["cluster_id"] = make_optional_json(record.capture.cluster_id);
    capture["started_at"] = record.capture.started_at;
    capture["finished_at"] = record.capture.finished_at;
    capture["rounds"] = {
        {"num_rounds", record.capture.rounds.num_rounds},
        {"interval_ms", record.capture.rounds.interval_ms},
    };
    json skipped = json::array();
    for (const DiscoverySkippedCore& core : record.capture.discovery_skipped_cores) {
        skipped.push_back(
            {{"asic_id", manifest::make_asic_id_text(core.asic_id.value)},
             {"core", make_core_json(core.core)},
             {"reason", core.reason}});
    }
    capture["discovery_skipped_cores"] = std::move(skipped);
    out["capture"] = std::move(capture);

    json bin;
    bin["file"] = record.bin.file;
    bin["size_bytes"] = record.bin.size_bytes;
    bin["blake3"] = record.bin.blake3;
    out["bin"] = std::move(bin);

    json chips = json::object();
    for (const ChipRecord& chip : record.chips) {
        chips[manifest::chip_path(chip.path)] = make_chip_record_json(chip);
    }
    out["chips"] = std::move(chips);
    return out;
}

CaptureRecord parse_capture_record(const json& document) {
    return JsonValueReader(document, k_record_document_name).read_object([](JsonObjectReader& record_json) {
        record_json.check("capture_version", visualizer::k_capture_version);
        record_json.check("file_kind", std::string(visualizer::k_capture_file_kind));
        CaptureRecord record{.manifest = read_manifest_identity(record_json.take("manifest"))};
        record_json.take("capture").read_object([&record](JsonObjectReader& capture_json) {
            CaptureMetadata& capture = record.capture;
            capture.capture_id = capture_json.take<std::string>("capture_id");
            capture.git_sha = capture_json.take<std::string>("git_sha");
            capture.cluster_id = capture_json.take("cluster_id").read_nullable<std::string>();
            capture.started_at = capture_json.take<std::string>("started_at");
            capture.finished_at = capture_json.take<std::string>("finished_at");
            capture.rounds = capture_json.take("rounds").read_object([](JsonObjectReader& rounds_json) {
                return RoundOptions{
                    .num_rounds = rounds_json.take<uint32_t>("num_rounds"),
                    .interval_ms = rounds_json.take<uint32_t>("interval_ms"),
                };
            });
            capture_json.take("discovery_skipped_cores").read_array([&capture](const JsonValueReader& core) {
                capture.discovery_skipped_cores.push_back(core.read_object([](JsonObjectReader& core_json) {
                    return DiscoverySkippedCore{
                        .asic_id = read_asic_id(core_json.take("asic_id")),
                        .core = read_core(core_json.take("core")),
                        .reason = core_json.take<std::string>("reason"),
                    };
                }));
            });
        });
        record_json.take("bin").read_object([&record](JsonObjectReader& bin_json) {
            record.bin.file = bin_json.take<std::string>("file");
            record.bin.size_bytes = bin_json.take<uint64_t>("size_bytes");
            record.bin.blake3 = bin_json.take<std::string>("blake3");
        });
        record_json.take("chips").read_object([&record](JsonObjectReader& chips_json) {
            chips_json.take_each([&record](std::string_view path, const JsonValueReader& chip) {
                record.chips.push_back(read_chip_record(chip, parse_key(chip, path, manifest::parse_chip_path)));
            });
        });
        return record;
    });
}

}  // namespace tt::tt_fabric::capture
