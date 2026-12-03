// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// (bring-up fork, deepseek_v41_flash_d_p P1.7) A single-host stand-in for main's
// ttnn/cpp/ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp (#66944, main 24f9e630fc0), with its API: the fork
// takes main's moe_block code, which plans through it, but this tree's main (d8954a394ca) has neither the file nor
// MeshDevice::coowner_context(). Every coordinate here is local, so exchange_chip_records just computes every chip's
// record (main's single-host path does the same). Retire it on the next rebase onto a main that has #66944.

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/distributed/types.hpp"

namespace ttnn::operations::bringup::ds41::moe_block::chip_exchange {

// One record of uint32 words per mesh coordinate, indexed by the coordinate's linear index in the mesh shape.
using ChipRecords = std::vector<std::vector<uint32_t>>;

// (main: the co-owner context of a mesh shared between hosts; one host here: always empty)
struct MeshContext {};

ChipRecords exchange_chip_records(
    const ttnn::MeshDevice& mesh,
    MeshContext context,
    uint32_t words_per_chip,
    const std::function<std::vector<uint32_t>(const ttnn::MeshCoordinate&)>& local_record,
    const std::string& config_key = {});

MeshContext mesh_distributed_context(const ttnn::MeshDevice& mesh);

// Appends words to a record, for records that mix coordinates, indices and flags.
class RecordWriter {
public:
    explicit RecordWriter(uint32_t words_per_chip) : words_(words_per_chip, 0) {}
    void put(uint32_t word);
    void put_core(const tt::tt_metal::CoreCoord& core);
    // The record, zero-padded to the size given at construction.
    std::vector<uint32_t> finish();

private:
    std::vector<uint32_t> words_;
    uint32_t written_ = 0;
};

class RecordReader {
public:
    explicit RecordReader(std::span<const uint32_t> words) : words_(words) {}
    uint32_t get();
    tt::tt_metal::CoreCoord get_core();

private:
    std::span<const uint32_t> words_;
    std::size_t read_ = 0;
};

}  // namespace ttnn::operations::bringup::ds41::moe_block::chip_exchange
