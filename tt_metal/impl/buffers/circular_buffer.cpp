// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/memory/buffer/buffer.hpp>
#include "impl/per_core_allocation/buffer.hpp"
#include <array>
#include <string>

#include <tt_stl/assert.hpp>
#include "impl/buffers/circular_buffer.hpp"
#include "impl/buffers/circular_buffer_config.hpp"
#include "impl/buffers/circular_buffer_constants.h"
#include "tt-metalium/data_formats/tile.hpp"

namespace tt::tt_metal {
// We use 16 bits to store tiles_received and tiles_acked.
static constexpr uint32_t cb_page_count_bits = 16;
static constexpr uint32_t max_num_cb_pages = (1 << cb_page_count_bits) - 1;

// Dynamic CBs will be created with address_ initialized to globally allocated address
// Static CBs will not have address set until their owning Program allocates them
CircularBufferImpl::CircularBufferImpl(const CoreRangeSet& core_range_set, const CircularBufferConfig& config) :
    id_(reinterpret_cast<uintptr_t>(this)),
    core_ranges_(core_range_set),
    config_(config),
    locally_allocated_address_(std::nullopt) {
    this->validate_set_config_attributes();
    TT_FATAL(
        this->config_.remote_buffer_indices().empty(),
        "Remote buffer indices are not supported");
    if (globally_allocated() && !cb_buffer_is_unbound(config_)) {
        // The config holds Buffer::address(), which is wrong for a per-core buffer; resolve on this CB's cores.
        // Without a backing buffer (e.g. a config rebuilt from a trace), keep the stored address.
        if (config_.shadow_global_buffer != nullptr) {
            this->assign_global_address();
        } else {
            globally_allocated_address_ = config_.globally_allocated_address().value();
        }
    }
}

void CircularBufferImpl::validate_set_config_attributes() {
    for (uint8_t buffer_index = 0; buffer_index < NUM_CIRCULAR_BUFFERS; buffer_index++) {
        std::optional<DataFormat> data_format_spec = this->config_.data_formats().at(buffer_index);
        std::optional<uint32_t> page_size_spec = this->config_.page_sizes().at(buffer_index);

        bool df_set = data_format_spec.has_value();
        bool ps_set = page_size_spec.has_value();
        if (df_set != ps_set) {
            std::string df_set_str = df_set ? "Data format is set" : "Data format is not set";
            std::string ps_set_str = ps_set ? "Page size is set" : "Page size is not set";
            TT_THROW(
                "Expected both data format and page size to be set for buffer index {}. {}. {}.",
                buffer_index,
                df_set_str,
                ps_set_str);
        }
        if (ps_set) {
            // Validate number of pages is not too large.
            this->num_pages(buffer_index);
        }
    }
}

bool CircularBufferImpl::is_on_logical_corerange(const CoreRange& logical_cr) const {
    return this->core_ranges_.intersects(logical_cr);
}

bool CircularBufferImpl::is_on_logical_core(const CoreCoord& logical_core) const {
    return this->core_ranges_.contains(logical_core);
}

bool CircularBufferImpl::uses_buffer_index(uint32_t buffer_index) const {
    return this->buffer_indices().contains(buffer_index);
}

uint32_t CircularBufferImpl::page_size(uint32_t buffer_index) const {
    if (not this->uses_buffer_index(buffer_index)) {
        TT_THROW(
            "Cannot access page size for buffer index {} because circular buffer is not configured on that index",
            buffer_index);
    }
    uint32_t page_size = this->config_.page_sizes().at(buffer_index).value();
    if (this->size() % page_size != 0) {
        TT_THROW("Total circular buffer size {} B must be divisible by page size {} B", this->size(), page_size);
    }
    return page_size;
}

uint32_t CircularBufferImpl::num_pages(uint32_t buffer_index) const {
    uint32_t num_pages = this->size() / this->page_size(buffer_index);
    // LocalCBInterface.tiles_acked and LocalCBInterface.tiles_received are 16 bits, so we need to check if the
    // number of pages would cause overflow.
    TT_FATAL(
        num_pages <= max_num_cb_pages,
        "For buffer index {}, number of CB pages {} is greater than {}. Would cause wraparound in the CB "
        "calculations.",
        buffer_index,
        num_pages,
        max_num_cb_pages);
    return num_pages;
}

DataFormat CircularBufferImpl::data_format(uint32_t buffer_index) const {
    if (not this->uses_buffer_index(buffer_index)) {
        TT_THROW(
            "Cannot access data format for buffer index {} because circular buffer is not configured on that index",
            buffer_index);
    }
    return this->config_.data_formats().at(buffer_index).value();
}

const std::optional<Tile>& CircularBufferImpl::tile(uint32_t buffer_index) const {
    if (not this->uses_buffer_index(buffer_index)) {
        TT_THROW(
            "Cannot access tile dims for buffer index {} because circular buffer is not configured on that index",
            buffer_index);
    }
    return this->config_.tiles().at(buffer_index);
}

const std::optional<FaceGeometry>& CircularBufferImpl::unpack_face_geometry(uint32_t buffer_index) const {
    if (!this->uses_buffer_index(buffer_index)) {
        TT_THROW(
            "Cannot access unpack face geometry for buffer index {} because circular buffer is not configured on that "
            "index",
            buffer_index);
    }
    return this->config_.unpack_face_geometry().at(buffer_index);
}

uint32_t CircularBufferImpl::address() const {
    if (not locally_allocated_address_.has_value() and not this->globally_allocated()) {
        TT_THROW("Circular buffer has not been allocated, cannot request address at this time!");
    }
    check_bound();

    return this->globally_allocated() ? globally_allocated_address_ : locally_allocated_address_.value();
}

void CircularBufferImpl::check_bound() const {
    TT_FATAL(
        !cb_buffer_is_unbound(config_),
        "Circular buffer {} on {} is backed by a buffer that is not bound: bind it before launching the program",
        this->id_,
        this->core_ranges_.str());
}

void CircularBufferImpl::assign_global_address() {
    // Buffer::address() is only the first core's for a per-core buffer; use this CB's cores.
    set_global_base_address(
        experimental::per_core_allocation::get_shard_base_address(*config_.shadow_global_buffer, this->core_ranges_));
}

void CircularBufferImpl::set_global_base_address(DeviceAddr base_address) {
    globally_allocated_address_ = base_address + config_.address_offset();
    ++config_generation_;
}

DeviceAddr CircularBufferImpl::config_address() const { return this->global_circular_buffer_config_address_; }

}  // namespace tt::tt_metal
