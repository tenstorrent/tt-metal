// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mesh_chip_exchange.hpp"

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

namespace ttnn::operations::bringup::ds41::moe_block::chip_exchange {

MeshContext mesh_distributed_context(const ttnn::MeshDevice& /*mesh*/) { return {}; }

ChipRecords exchange_chip_records(
    const ttnn::MeshDevice& mesh,
    MeshContext /*context*/,
    uint32_t words_per_chip,
    const std::function<std::vector<uint32_t>(const ttnn::MeshCoordinate&)>& local_record,
    const std::string& /*config_key*/) {
    const auto& shape = mesh.shape();
    ChipRecords records(shape.mesh_size());
    for (const auto& coord : ttnn::MeshCoordinateRange(shape)) {
        auto record = local_record(coord);
        TT_FATAL(
            record.size() == words_per_chip,
            "mesh chip exchange: the record for {} has {} words, expected {}",
            coord,
            record.size(),
            words_per_chip);
        records[coord.to_linear_index(shape)] = std::move(record);
    }
    return records;
}

void RecordWriter::put(uint32_t word) {
    TT_FATAL(written_ < words_.size(), "mesh chip exchange: record is full at {} words", words_.size());
    words_[written_++] = word;
}

void RecordWriter::put_core(const tt::tt_metal::CoreCoord& core) {
    put(static_cast<uint32_t>(core.x));
    put(static_cast<uint32_t>(core.y));
}

std::vector<uint32_t> RecordWriter::finish() { return words_; }

uint32_t RecordReader::get() {
    TT_FATAL(read_ < words_.size(), "mesh chip exchange: record ends at {} words", words_.size());
    return words_[read_++];
}

tt::tt_metal::CoreCoord RecordReader::get_core() {
    const uint32_t x = get();
    const uint32_t y = get();
    return tt::tt_metal::CoreCoord(x, y);
}

}  // namespace ttnn::operations::bringup::ds41::moe_block::chip_exchange
