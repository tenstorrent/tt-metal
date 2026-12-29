// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/ranges.h>
#include <tt_stl/fmt.hpp>
#include "impl/dataflow_buffer/dataflow_buffer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>

#include <tt-metalium/mesh/allocator.hpp>
#include "impl/context/metal_context.hpp"
#include "jit_build/jit_build_options.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-metalium/utils/math.hpp>
#include "tt_metal/impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include "tt_metal/impl/program/program_impl.hpp"
#include "tt_metal/impl/kernels/kernel.hpp"
#include "tt_metal/tools/profiler/tracy_debug_zones.hpp"

namespace tt::tt_metal::experimental::dfb::detail {

static bool dfb_is_blocked_strided(const DataflowBufferConfig& config) {
    return (config.pap == ::dfb::AccessPattern::BLOCKED && config.cap == ::dfb::AccessPattern::STRIDED) ||
           (config.pap == ::dfb::AccessPattern::STRIDED && config.cap == ::dfb::AccessPattern::BLOCKED);
}

// Split credits: one whole-block op is shared by all of this hart's counters (the BLOCKED side
// of a BLOCKED<->STRIDED ring with more than one peer).
static bool dfb_dm_side_credits_split(const DataflowBufferImpl& dfb, bool is_producer) {
    const DataflowBufferConfig& config = dfb.config;
    const bool side_blocked = (is_producer ? config.pap : config.cap) == ::dfb::AccessPattern::BLOCKED;
    const uint32_t other_side_count = is_producer ? config.num_consumers : config.num_producers;
    return dfb_is_blocked_strided(config) && side_blocked && other_side_count > 1;
}

// Entries one implicit-sync op moves on a DM of this side: DataflowBuffer::side_share(). A BLOCKED side
// moves the block size written into every hart's interface, which is the producer block when both sides
// are BLOCKED. The STRIDED side of a mixed ring moves block / stride_in_entries entries, or 1 when the
// block is no larger than that stride. A DM on that STRIDED side keeps stride_in_entries; the widened
// hops belong to the BLOCKED DM side, and that side does not divide. Every issuer on a side gets the same
// value, so DM0 reads it from the txn descriptor instead of from each hart's exit record.
static uint32_t dfb_dm_side_op_entries(const DataflowBufferImpl& dfb, bool is_producer) {
    const DataflowBufferConfig& config = dfb.config;
    const bool producer_blocked = config.pap == ::dfb::AccessPattern::BLOCKED;
    const bool consumer_blocked = config.cap == ::dfb::AccessPattern::BLOCKED;
    const bool this_blocked = is_producer ? producer_blocked : consumer_blocked;
    const bool peer_blocked = is_producer ? consumer_blocked : producer_blocked;
    uint32_t block = 1u;
    if (producer_blocked) {
        block = std::max<uint32_t>(config.producer_block_size, 1u);
    } else if (consumer_blocked) {
        block = std::max<uint32_t>(config.consumer_block_size, 1u);
    }
    if (this_blocked) {
        return block;
    }
    if (!peer_blocked) {
        return 1u;
    }
    const uint32_t stride = dfb.stride_in_entries;
    TT_FATAL(stride != 0, "DFB {}: stride_in_entries is 0", dfb.id);
    return block > stride ? block / stride : 1u;
}

namespace {

// Narrow a host-side value into an on-disk init-blob field width. Rejects silent truncation so the
// blob always matches what HW / device unpack expect.
template <typename NarrowT, typename WideT>
NarrowT dfb_narrow_field(WideT value, uint32_t dfb_id, const char* field_name) {
    static_assert(std::numeric_limits<NarrowT>::is_integer, "dfb_narrow_field requires an integer destination");
    constexpr auto max_v = static_cast<WideT>(std::numeric_limits<NarrowT>::max());
    TT_FATAL(
        value <= max_v,
        "DFB {}: {} ({}) exceeds on-disk field width max {} ({} bits)",
        dfb_id,
        field_name,
        value,
        max_v,
        std::numeric_limits<NarrowT>::digits);
    return static_cast<NarrowT>(value);
}

void validate_borrowed_memory_address(const DataflowBufferImpl& dfb, uint32_t alloc_addr) {
    if (!dfb.borrows_memory()) {
        return;
    }
    if (alloc_addr == 0) {
        // Address 0 is never a legal L1 address for user allocation, so a borrowed-memory DFB at address 0 is illegal.
        // But mock devices are exempt from the rule:
        // nothing they serialize reaches hardware, and constraint queries there bind weightless input tensors at
        // address 0 (issue #57022).
        const bool is_mock = MetalContext::instance(dfb.get_context_id()).get_cluster().get_target_device_type() ==
                             tt::TargetDevice::Mock;
        TT_FATAL(
            is_mock,
            "DFB {} uses borrowed memory but set_borrowed_memory_base_addr() was not called before serialization",
            dfb.id);
    }
}

uint32_t align_dfb_config_transfer_size(const Hal& hal, uint32_t payload_bytes) {
    if (payload_bytes == 0) {
        return 0;
    }
    // RTL sim and DMA paths move L1 in uint32_t chunks; also honor HAL L1 alignment for the region.
    const uint32_t min_align = hal.has_tile_counter_registers() ? static_cast<uint32_t>(sizeof(uint32_t)) : 1u;
    const uint32_t align_bytes = std::max(min_align, hal.get_alignment(HalMemType::L1));
    return static_cast<uint32_t>(tt::align(payload_bytes, align_bytes));
}

dfb_dm0_txn_descriptor_image_t build_dm0_txn_descriptor_image(
    uint8_t num_tcs,
    const std::vector<::dfb::PackedTileCounter>& tcs,
    uint16_t tiles_to_post_or_ack,
    const dfb_dm0_finish_info_t& finish) {
    TT_FATAL(
        num_tcs <= ::dfb::MAX_TCS_PER_TXN,
        "Implicit-sync DFB txn descriptor lists {} tile counters, but the ISR image holds at most {}; "
        "reduce implicit-sync producers/consumers on this core.",
        num_tcs,
        ::dfb::MAX_TCS_PER_TXN);
    dfb_dm0_txn_descriptor_image_t img = {};
    img.num_counters = num_tcs;
    for (uint8_t j = 0; j < num_tcs; ++j) {
        img.tile_counters[j] = tcs[j];
    }
    img.tiles_to_post_or_ack = tiles_to_post_or_ack;
    img.finish = finish;
    return img;
}

uint32_t compute_dm0_isr_txn_desc_pool_byte_size(uint32_t producer_txn_id_mask, uint32_t consumer_txn_id_mask) {
    return dm0_isr_txn_desc_pool_byte_size(producer_txn_id_mask, consumer_txn_id_mask);
}

uint32_t compute_dm0_isr_txn_hw_pool_byte_size(uint32_t producer_txn_id_mask, uint32_t consumer_txn_id_mask) {
    return dm0_isr_txn_hw_pool_byte_size(producer_txn_id_mask, consumer_txn_id_mask);
}

std::vector<uint8_t> serialize_dm0_isr_txn_hw_pool_for_core(
    const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core,
    uint32_t producer_txn_id_mask,
    uint32_t consumer_txn_id_mask) {
    const uint32_t hw_bytes = compute_dm0_isr_txn_hw_pool_byte_size(producer_txn_id_mask, consumer_txn_id_mask);
    if (hw_bytes == 0) {
        return {};
    }

    const uint32_t all_mask = producer_txn_id_mask | consumer_txn_id_mask;
    std::vector<uint8_t> pool(hw_bytes, 0);
    auto write_threshold = [&](uint8_t txn_id, uint16_t threshold) {
        dfb_dm0_isr_txn_threshold_t entry = {};
        entry.threshold = threshold;
        std::memcpy(
            pool.data() + dm0_isr_txn_slot_index(all_mask, txn_id) * sizeof(dfb_dm0_isr_txn_threshold_t),
            &entry,
            sizeof(entry));
    };
    for (const auto& dfb : dfbs_on_core) {
        for (uint8_t i = 0; i < dfb->producer_txn_descriptor.num_txn_ids; i++) {
            write_threshold(
                dfb->producer_txn_descriptor.txn_ids[i], dfb->producer_txn_descriptor.num_entries_to_process_threshold);
        }
        for (uint8_t i = 0; i < dfb->consumer_txn_descriptor.num_txn_ids; i++) {
            write_threshold(
                dfb->consumer_txn_descriptor.txn_ids[i], dfb->consumer_txn_descriptor.num_entries_to_process_threshold);
        }
    }
    return pool;
}

std::vector<uint8_t> serialize_dm0_isr_txn_desc_pool_for_core(
    const CoreCoord& core,
    const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core,
    uint32_t producer_txn_id_mask,
    uint32_t consumer_txn_id_mask) {
    const uint32_t pool_bytes = compute_dm0_isr_txn_desc_pool_byte_size(producer_txn_id_mask, consumer_txn_id_mask);
    if (pool_bytes == 0) {
        return {};
    }

    const uint32_t all_mask = producer_txn_id_mask | consumer_txn_id_mask;
    std::vector<uint8_t> pool(pool_bytes, 0);
    for (const auto& dfb : dfbs_on_core) {
        auto it = dfb->core_lookup_.find(core);
        if (it == dfb->core_lookup_.end()) {
            continue;
        }
        const auto& [group_idx, alloc_addr] = it->second;
        (void)alloc_addr;
        const auto& hw_risc_configs = dfb->groups[group_idx].hw_risc_configs;

        // A side with no transaction ids never reaches the DM0 ISR (a Tensix side, or explicit
        // sync), so its tile counters are neither listed nor held to the ISR image limit.
        const bool producer_live = dfb->producer_txn_descriptor.num_txn_ids > 0;
        const bool consumer_live = dfb->consumer_txn_descriptor.num_txn_ids > 0;
        // Counters are listed per issuing hart in ascending hart order, num_tcs_to_rr each. DM0's
        // kernel-exit flush relies on that order to find each issuer's counters (dfb_dm0_flush_side).
        std::vector<::dfb::PackedTileCounter> blob_producer_tcs;
        std::vector<::dfb::PackedTileCounter> blob_consumer_tcs;
        dfb_dm0_finish_info_t prod_finish = {};
        dfb_dm0_finish_info_t cons_finish = {};
        for (int bit = 0; bit < 16; bit++) {
            if (!(dfb->risc_mask & (1 << bit))) {
                continue;
            }
            const DFBRiscConfig* rc = nullptr;
            for (const auto& c : hw_risc_configs) {
                if (c.risc_id == static_cast<uint8_t>(bit)) {
                    rc = &c;
                    break;
                }
            }
            if (rc == nullptr) {
                continue;
            }
            for (uint8_t j = 0; j < rc->config.num_tcs_to_rr; j++) {
                if (rc->is_producer) {
                    if (producer_live) {
                        blob_producer_tcs.push_back(rc->config.packed_tile_counter[j]);
                    }
                } else if (consumer_live) {
                    blob_consumer_tcs.push_back(rc->config.packed_tile_counter[j]);
                }
            }
            // Only DMs issue implicit-sync transactions; risc ids below TENSIX_RISC_OFFSET are DM hart ids.
            if (bit < ::dfb::TENSIX_RISC_OFFSET) {
                dfb_dm0_finish_info_t& finish = rc->is_producer ? prod_finish : cons_finish;
                finish.issuer_hart_mask |= static_cast<uint8_t>(1u << bit);
                finish.flags = static_cast<uint8_t>(
                    (dfb_dm_side_credits_split(*dfb, rc->is_producer) ? DFB_DM0_FINISH_FLAG_SPLIT : 0u) |
                    (rc->config.broadcast_tc ? DFB_DM0_FINISH_FLAG_BROADCAST : 0u));
            }
        }

        prod_finish.num_txn_ids = dfb->producer_txn_descriptor.num_txn_ids;
        cons_finish.num_txn_ids = dfb->consumer_txn_descriptor.num_txn_ids;
        prod_finish.op_entries = dfb_narrow_field<uint8_t>(
            dfb_dm_side_op_entries(*dfb, /*is_producer=*/true), dfb->id, "producer op_entries");
        cons_finish.op_entries = dfb_narrow_field<uint8_t>(
            dfb_dm_side_op_entries(*dfb, /*is_producer=*/false), dfb->id, "consumer op_entries");
        const uint8_t num_prod_tcs = static_cast<uint8_t>(blob_producer_tcs.size());
        const uint8_t num_cons_tcs = static_cast<uint8_t>(blob_consumer_tcs.size());
        const auto prod_desc = producer_live ? build_dm0_txn_descriptor_image(
                                                   num_prod_tcs,
                                                   blob_producer_tcs,
                                                   dfb->producer_txn_descriptor.num_entries_per_txn_id_per_tc,
                                                   prod_finish)
                                             : dfb_dm0_txn_descriptor_image_t{};
        const auto cons_desc = consumer_live ? build_dm0_txn_descriptor_image(
                                                   num_cons_tcs,
                                                   blob_consumer_tcs,
                                                   dfb->consumer_txn_descriptor.num_entries_per_txn_id_per_tc,
                                                   cons_finish)
                                             : dfb_dm0_txn_descriptor_image_t{};

        for (uint8_t i = 0; i < dfb->producer_txn_descriptor.num_txn_ids; i++) {
            const uint8_t txn_id = dfb->producer_txn_descriptor.txn_ids[i];
            std::memcpy(
                pool.data() + dm0_isr_txn_slot_index(all_mask, txn_id) * sizeof(dfb_dm0_txn_descriptor_image_t),
                &prod_desc,
                sizeof(prod_desc));
        }
        for (uint8_t i = 0; i < dfb->consumer_txn_descriptor.num_txn_ids; i++) {
            const uint8_t txn_id = dfb->consumer_txn_descriptor.txn_ids[i];
            std::memcpy(
                pool.data() + dm0_isr_txn_slot_index(all_mask, txn_id) * sizeof(dfb_dm0_txn_descriptor_image_t),
                &cons_desc,
                sizeof(cons_desc));
        }
    }
    return pool;
}

}  // namespace

std::pair<uint32_t, uint32_t> compute_dm0_isr_blob_core_masks(
    const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    uint32_t producer_mask = 0;
    uint32_t consumer_mask = 0;
    for (const auto& dfb : dfbs_on_core) {
        for (uint8_t i = 0; i < dfb->producer_txn_descriptor.num_txn_ids; ++i) {
            producer_mask |= 1u << dfb->producer_txn_descriptor.txn_ids[i];
        }
        for (uint8_t i = 0; i < dfb->consumer_txn_descriptor.num_txn_ids; ++i) {
            consumer_mask |= 1u << dfb->consumer_txn_descriptor.txn_ids[i];
        }
    }
    return {producer_mask, consumer_mask};
}

uint32_t dm0_isr_blob_region_size(const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    const auto [producer_mask, consumer_mask] = compute_dm0_isr_blob_core_masks(dfbs_on_core);
    if ((producer_mask | consumer_mask) == 0) {
        return 0;
    }
    const uint32_t txn_hw_bytes = compute_dm0_isr_txn_hw_pool_byte_size(producer_mask, consumer_mask);
    const uint32_t pool_bytes = compute_dm0_isr_txn_desc_pool_byte_size(producer_mask, consumer_mask);
    return static_cast<uint32_t>(sizeof(dfb_dm0_isr_blob_core_header_t)) + txn_hw_bytes + pool_bytes;
}

uint32_t dm1_remapper_blob_core_size(const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    // Callers (compute_dfb_config_serialized_size / serialize_dfb_config_for_core) guarantee non-empty.
    TT_ASSERT(!dfbs_on_core.empty());
    const ContextId context_id = dfbs_on_core.front()->get_context_id();
    if (!MetalContext::instance(context_id).hal().has_tile_counter_registers()) {
        return 0;
    }
    uint32_t num_slots = 0;
    for (const auto& dfb : dfbs_on_core) {
        num_slots += dfb->dm1_remapper_slot_count();
    }
    return static_cast<uint32_t>(sizeof(dfb_dm1_remapper_core_header_t)) +
           num_slots * static_cast<uint32_t>(sizeof(dfb_dm1_remapper_slot_t));
}

std::vector<uint8_t> serialize_dm1_remapper_core_blob(
    const CoreCoord& core, const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    // Callers (serialize_dfb_config_for_core) guarantee non-empty.
    TT_ASSERT(!dfbs_on_core.empty());
    const ContextId context_id = dfbs_on_core.front()->get_context_id();
    if (!MetalContext::instance(context_id).hal().has_tile_counter_registers()) {
        return {};
    }

    uint16_t num_slots = 0;
    for (const auto& dfb : dfbs_on_core) {
        const uint32_t slot_count = dfb->dm1_remapper_slot_count();
        TT_FATAL(
            num_slots + slot_count <= UINT16_MAX, "DM1 remapper slot count overflow on core ({},{})", core.x, core.y);
        num_slots = static_cast<uint16_t>(num_slots + slot_count);
    }

    std::vector<uint8_t> data;
    data.reserve(dm1_remapper_blob_core_size(dfbs_on_core));

    dfb_dm1_remapper_core_header_t hdr = {};
    hdr.num_slots = num_slots;
    const auto* hdr_bytes = reinterpret_cast<const uint8_t*>(&hdr);
    data.insert(data.end(), hdr_bytes, hdr_bytes + sizeof(hdr));

    for (const auto& dfb : dfbs_on_core) {
        dfb->append_dm1_remapper_slots_for_core(core, data);
    }
    return data;
}

// Returns the serialized byte size of one hart's init blob (init entries only, no wait entries).
// Accounts for per-entry variable TC arrays and 4B end-padding.
static uint32_t hart_blob_byte_size(
    uint8_t hartid, const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    uint32_t sz = 0u;
    uint8_t n = 0;
    for (const auto& dfb : dfbs_on_core) {
        if (!(dfb->risc_mask & (1u << hartid))) {
            continue;
        }
        n++;
        // Find num_tcs for this hart in this DFB (use first group; all groups share same hw_risc_configs shape).
        uint8_t num_tcs = 1;
        for (const auto& rc : dfb->groups[0].hw_risc_configs) {
            if (rc.risc_id == hartid) {
                num_tcs = rc.config.num_tcs_to_rr;
                break;
            }
        }
        sz += dfb_hart_init_entry_byte_size(num_tcs);
    }
    if (n == 0) {
        sz = 4u;  // minimal {0,0,0,0} blob for non-participating hart
    }
    return (sz + 3u) & ~3u;  // 4B-aligned
}

uint32_t compute_dfb_config_serialized_size(const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    if (dfbs_on_core.empty()) {
        return 0;
    }
    const ContextId context_id = dfbs_on_core.front()->get_context_id();
    const auto& hal = MetalContext::instance(context_id).hal();
    TT_FATAL(hal.has_tile_counter_registers(), "compute_dfb_config_serialized_size requires Quasar");

    uint32_t payload = dfb_config_header_size();
    payload += dm1_remapper_blob_core_size(dfbs_on_core);
    payload += dm0_isr_blob_region_size(dfbs_on_core);
    for (uint8_t h = 0; h < ::dfb::NUM_PARTICIPATING_HARTIDS; h++) {
        payload += hart_blob_byte_size(h, dfbs_on_core);
    }
    // Signal region: per-producer byte slots (NUM_DFBS * MAX_PRODUCERS_PER_DFB) + uint32_t expected per DFB.
    payload += static_cast<uint32_t>(::dfb::NUM_DFBS) * static_cast<uint32_t>(::dfb::MAX_PRODUCERS_PER_DFB) +
               static_cast<uint32_t>(::dfb::NUM_DFBS) * static_cast<uint32_t>(sizeof(uint32_t));
    return align_dfb_config_transfer_size(hal, payload);
}

void populate_dfb_global_header_participation(
    dfb_global_header_t& ghdr, const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    std::fill(std::begin(ghdr.participation_mask), std::end(ghdr.participation_mask), 0u);
    ghdr.num_dfbs = static_cast<uint8_t>(dfbs_on_core.size());
    TT_FATAL(
        dfbs_on_core.size() <= ::dfb::NUM_DFBS,
        "DFB count {} exceeds maximum {}",
        dfbs_on_core.size(),
        ::dfb::NUM_DFBS);
    // A DFB's slot is free on all of its cores, so one core's slots can have gaps; an unused slot is in
    // no participation mask, so no hart initializes or waits on it.
    uint32_t id_mask = 0;
    for (const auto& dfb : dfbs_on_core) {
        TT_FATAL(
            dfb->device_slot < ::dfb::NUM_DFBS,
            "DFB {} device slot {} out of range (maximum {})",
            dfb->id,
            dfb->device_slot,
            ::dfb::NUM_DFBS);
        TT_FATAL(
            !(id_mask & (1u << dfb->device_slot)),
            "DFB {} device slot {} is shared with another DFB on the same core",
            dfb->id,
            dfb->device_slot);
        id_mask |= (1u << dfb->device_slot);
        for (uint8_t hartid = 0; hartid < ::dfb::NUM_PARTICIPATING_HARTIDS; ++hartid) {
            if (dfb->risc_mask & (1u << hartid)) {
                ghdr.participation_mask[hartid] |= (1u << dfb->device_slot);
            }
        }
    }
    for (uint8_t hartid = ::dfb::TENSIX_RISC_OFFSET; hartid < ::dfb::TENSIX_RISC_OFFSET + ::dfb::NUM_TENSIX; ++hartid) {
        uint32_t active_dfbs = 0;
        uint32_t tc_slots = 0;
        for (const auto& dfb : dfbs_on_core) {
            if (!(dfb->risc_mask & (1u << hartid))) {
                continue;
            }
            ++active_dfbs;
            for (const auto& rc : dfb->groups[0].hw_risc_configs) {
                if (rc.risc_id == hartid) {
                    tc_slots += rc.config.num_tcs_to_rr;
                    break;
                }
            }
        }
        TT_FATAL(
            active_dfbs <= ::dfb::MAX_ACTIVE_DFBS_TRISC,
            "Neo{} has {} active DFBs, exceeding the compute-thread local-interface limit {}",
            hartid - ::dfb::TENSIX_RISC_OFFSET,
            active_dfbs,
            ::dfb::MAX_ACTIVE_DFBS_TRISC);
        TT_FATAL(
            tc_slots <= ::dfb::MAX_TRISC_TC_SLOTS,
            "Neo{} DFBs require {} compute-thread tile-counter slots, exceeding the shared pool limit {}",
            hartid - ::dfb::TENSIX_RISC_OFFSET,
            tc_slots,
            ::dfb::MAX_TRISC_TC_SLOTS);
    }
}

void verify_dfb_hart_blobs(
    std::span<const uint8_t> config_bytes, const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    (void)dfbs_on_core;
    TT_FATAL(config_bytes.size() >= sizeof(dfb_global_header_t), "DFB config too small for hart blob verify");
    const auto* ghdr = reinterpret_cast<const dfb_global_header_t*>(config_bytes.data());

    for (uint8_t hartid = 0; hartid < ::dfb::NUM_PARTICIPATING_HARTIDS; ++hartid) {
        const uint32_t blob_off = ghdr->hart_blob_offset[hartid];
        const uint8_t num_entries = dfb_hart_participation_count(ghdr->participation_mask[hartid]);
        TT_FATAL(
            blob_off <= config_bytes.size(),
            "hart_blob_offset[{}]={} out of range (config size {})",
            hartid,
            blob_off,
            config_bytes.size());
        const uint32_t blob_end = (hartid + 1u < ::dfb::NUM_PARTICIPATING_HARTIDS) ? ghdr->hart_blob_offset[hartid + 1u]
                                                                                   : ghdr->dfb_signal_region_off;
        TT_FATAL(
            blob_off <= blob_end && blob_end <= config_bytes.size(),
            "hart {} blob [{}, {}) is not an ascending in-range extent (config size {}); DM init derives "
            "its invalidate range from consecutive hart_blob_offset entries",
            hartid,
            blob_off,
            blob_end,
            config_bytes.size());

        if (num_entries == 0) {
            TT_FATAL(blob_off + 4u <= config_bytes.size(), "hart {} minimal blob overflows config", hartid);
            continue;
        }

        TT_FATAL(blob_off % 4u == 0u, "hart {} blob offset {} is not 4B-aligned", hartid, blob_off);

        const uint8_t* blob = config_bytes.data() + blob_off;

        // Walk init entries and verify they are self-consistent with DFB data.
        uint32_t cursor = 0u;
        for (uint8_t e = 0; e < num_entries; e++) {
            TT_FATAL(
                blob_off + cursor + sizeof(dfb_hart_init_entry_t) <= config_bytes.size(),
                "hart {} init entry {} header overflows config",
                hartid,
                e);
            const auto* entry = reinterpret_cast<const dfb_hart_init_entry_t*>(blob + cursor);
            const uint32_t entry_sz = dfb_hart_init_entry_byte_size(entry->num_tcs);
            TT_FATAL(
                blob_off + cursor + entry_sz <= config_bytes.size(),
                "hart {} init entry {} (num_tcs={}) TC arrays overflow config",
                hartid,
                e,
                entry->num_tcs);
            TT_FATAL(
                entry->logical_dfb_id < ::dfb::NUM_DFBS,
                "hart {} init entry {} logical_dfb_id={} out of range (maximum {})",
                hartid,
                e,
                entry->logical_dfb_id,
                ::dfb::NUM_DFBS);
            TT_FATAL(
                (ghdr->participation_mask[hartid] & (1u << entry->logical_dfb_id)) != 0,
                "hart {} init entry {} logical_dfb_id={} not in participation_mask=0x{:x}",
                hartid,
                e,
                entry->logical_dfb_id,
                ghdr->participation_mask[hartid]);
            cursor += entry_sz;
        }
        TT_FATAL(
            blob_off + cursor <= blob_end,
            "hart {} entries span {} bytes but its blob extent is [{}, {}); DM init would invalidate less "
            "than it walks",
            hartid,
            cursor,
            blob_off,
            blob_end);
    }
}

void verify_dfb_global_header_participation(
    const dfb_global_header_t& ghdr, const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core) {
    for (uint8_t hartid = 0; hartid < ::dfb::NUM_PARTICIPATING_HARTIDS; ++hartid) {
        uint32_t expected = 0;
        for (const auto& dfb : dfbs_on_core) {
            if (dfb->risc_mask & (1u << hartid)) {
                expected |= (1u << dfb->device_slot);
            }
        }
        TT_FATAL(
            ghdr.participation_mask[hartid] == expected,
            "participation_mask[{}]=0x{:x} != expected 0x{:x} from risc_mask",
            hartid,
            ghdr.participation_mask[hartid],
            expected);
    }
}

bool has_dm_risc(uint16_t risc_mask);
bool has_tensix_risc(uint16_t risc_mask);

// Entries this side moves in one NoC transaction: its block size when the side is BLOCKED, else 1.
static uint32_t dfb_effective_block_entries(const DataflowBufferImpl& dfb, bool is_producer) {
    const DataflowBufferConfig& config = dfb.config;
    if ((is_producer ? config.pap : config.cap) != ::dfb::AccessPattern::BLOCKED) {
        return 1u;
    }
    return std::max<uint32_t>(is_producer ? config.producer_block_size : config.consumer_block_size, 1u);
}

// DRAM banks of the device.
static uint32_t dfb_num_dram_banks(ContextId context_id) {
    const auto& cluster = MetalContext::instance(context_id).get_cluster();
    const auto chips = cluster.all_chip_ids();
    if (chips.empty()) {
        return 1u;
    }
    return static_cast<uint32_t>(cluster.get_soc_desc(*chips.begin()).get_num_dram_views());
}

// An implicit-sync DM side whose op is a block of more than one entry.
static bool dfb_dm_side_implicit_blocked(const DataflowBufferImpl& dfb, bool is_producer) {
    const DataflowBufferConfig& config = dfb.config;
    const bool implicit_sync =
        is_producer ? config.enable_producer_implicit_sync : config.enable_consumer_implicit_sync;
    const bool has_dm = has_dm_risc(is_producer ? config.producer_risc_mask : config.consumer_risc_mask);
    return implicit_sync && has_dm && dfb_effective_block_entries(dfb, is_producer) > 1u;
}

// NoC packets in one implicit-sync op. Each of its transactions (one per DRAM bank on a bank-major ring, one per
// entry on a side that moves entries, else one) makes its bytes over the HAL's max bytes per packet, rounded up.
// Quasar's overlay splits a transaction into packets of at most that size, and the tiles-to-process
// counters count one per packet, so the ISR threshold must be in packets.
static uint32_t dfb_packets_per_txn(const DataflowBufferImpl& dfb, bool is_producer) {
    const uint32_t max_bytes_in_packet =
        MetalContext::instance(dfb.get_context_id()).hal().get_noc_max_bytes_in_packet();
    TT_ASSERT(max_bytes_in_packet != 0, "HAL does not report the NoC max bytes per packet");
    const uint32_t block = dfb_effective_block_entries(dfb, is_producer);
    const bool entry_transfers = is_producer ? dfb.producer_entry_transfers : dfb.consumer_entry_transfers;
    const uint32_t runs = entry_transfers ? block : ::dfb::bank_major_num_runs(block, dfb.block_banks);
    uint32_t packets = 0;
    for (uint32_t r = 0; r < runs; ++r) {
        packets +=
            tt::div_up(::dfb::bank_major_run_length(block, runs, r) * dfb.config.entry_size, max_bytes_in_packet);
    }
    return std::max<uint32_t>(packets, 1u);
}

// What the tensors bound by an implicit-sync BLOCKED DM side's kernels mean for how it moves a block.
struct DfbSideTensors {
    // Every tensor is DRAM-interleaved with one entry per page, so the ring can be bank-major.
    bool dram_entry_pages = false;
    // Some interleaved tensor has one entry of more than 32 bytes per page and its pages are not back to back.
    bool spread_pages = false;
};
static DfbSideTensors dfb_dm_side_tensors(
    const std::vector<std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>>& kernels,
    const tt::tt_metal::detail::ProgramImpl& program,
    const DataflowBufferImpl& dfb,
    bool is_producer,
    uint32_t num_dram_banks,
    uint32_t entry_size) {
    const auto& hal = MetalContext::instance(dfb.get_context_id()).hal();
    const uint16_t side_mask = is_producer ? dfb.config.producer_risc_mask : dfb.config.consumer_risc_mask;
    // Entries of 32 bytes or less never move one per transaction
    const bool entry_fills_page = 2u * entry_size > hal.get_alignment(HalMemType::DRAM);
    DfbSideTensors side{};
    bool any_kernel = false;
    bool all_dram_entry_pages = true;
    for (const auto& kernels_of_type : kernels) {
        for (const auto& [id, kernel] : kernels_of_type) {
            auto* dm_kernel = dynamic_cast<experimental::quasar::QuasarDataMovementKernel*>(kernel.get());
            if (dm_kernel == nullptr) {
                continue;
            }
            // Device slots repeat across DFBs on disjoint nodes, so only a kernel on this DFB's nodes can bind it.
            if (!kernel->core_range_set().intersects(dfb.core_ranges)) {
                continue;
            }
            uint16_t kernel_mask = 0;
            for (const auto proc : dm_kernel->get_dm_processors()) {
                kernel_mask |= static_cast<uint16_t>(1u << static_cast<uint32_t>(proc));
            }
            if ((kernel_mask & side_mask) == 0) {
                continue;
            }
            bool binds_dfb = false;
            kernel->process_dataflow_buffer_binding_handles(
                [&](const std::string&,
                    uint16_t logical_dfb_id,
                    bool,
                    uint8_t,
                    const std::optional<LLKMetadata>&,
                    uint8_t,
                    uint8_t,
                    uint8_t) { binds_dfb |= logical_dfb_id == dfb.device_slot; });
            if (!binds_dfb) {
                continue;
            }
            any_kernel = true;
            all_dram_entry_pages &= !kernel->tensor_binding_handles().empty();
            for (const auto& binding : kernel->tensor_binding_handles()) {
                const TensorSpec* spec = program.get_tensor_parameter_layout(binding.tensor_parameter_name);
                // A page size set at run time is not known here.
                const bool page_known = spec != nullptr && !binding.runtime_field_is_page_size;
                const bool dram = spec != nullptr && spec->memory_config().buffer_type() == BufferType::DRAM;
                const bool interleaved = spec == nullptr || !spec->memory_config().is_sharded();
                const uint32_t alignment = hal.get_alignment(dram ? HalMemType::DRAM : HalMemType::L1);
                const bool entry_page =
                    page_known && spec->compute_page_size_bytes() <= entry_size &&
                    tt::align(spec->compute_page_size_bytes(), alignment) == tt::align(entry_size, alignment);
                all_dram_entry_pages &= dram && interleaved && entry_page;
                const bool consecutive =
                    dram && num_dram_banks <= 1u && (!page_known || spec->compute_page_size_bytes() % alignment == 0u);
                side.spread_pages |= entry_fills_page && interleaved && (entry_page || !page_known) && !consecutive;
            }
        }
    }
    side.dram_entry_pages = any_kernel && all_dram_entry_pages;
    return side;
}

// Builds a Quasar compute kernel without the bank-major block lookup to save space.
static constexpr const char* DFB_PAGE_ORDER_ONLY_DEFINE = "DFB_PAGE_ORDER_ONLY";

// Picks the ring order and how each implicit-sync BLOCKED DM side moves a block. Bank-major (a block stored one DRAM
// bank chunk after the other, one NoC transaction per bank) only when the host is sure every such side moves
// DRAM-interleaved tensors with one entry per page, on a device with more than one DRAM bank. Anything else keeps
// page order. A side whose kernel binds an interleaved tensor with one entry of more than 32 bytes per page moves one
// entry per transaction, unless its pages sit back to back. Every other side moves a block in one transaction.
static void dfb_choose_block_layout(
    const std::vector<std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>>& kernels,
    const tt::tt_metal::detail::ProgramImpl& program,
    DataflowBufferImpl& dfb,
    uint32_t num_dram_banks,
    uint32_t entry_size) {
    const auto& hal = MetalContext::instance(dfb.get_context_id()).hal();
    const DataflowBufferConfig& config = dfb.config;
    const bool producer_blocked = dfb_dm_side_implicit_blocked(dfb, /*is_producer=*/true);
    const bool consumer_blocked = dfb_dm_side_implicit_blocked(dfb, /*is_producer=*/false);
    const DfbSideTensors producer_tensors =
        producer_blocked ? dfb_dm_side_tensors(kernels, program, dfb, /*is_producer=*/true, num_dram_banks, entry_size)
                         : DfbSideTensors{};
    const DfbSideTensors consumer_tensors =
        consumer_blocked ? dfb_dm_side_tensors(kernels, program, dfb, /*is_producer=*/false, num_dram_banks, entry_size)
                         : DfbSideTensors{};
    // The other end of such a side may be a Tensix side that looks tiles up (not trisc3), or a STRIDED DM side that
    // also moves through implicit sync.
    const auto other_end_supported = [&](bool is_producer) {
        const uint16_t mask = is_producer ? config.producer_risc_mask : config.consumer_risc_mask;
        if (!has_dm_risc(mask)) {
            return has_tensix_risc(mask) && !(is_producer ? config.pack_on_trisc3 : config.unpack_on_trisc3);
        }
        return !has_tensix_risc(mask) && (is_producer ? config.pap : config.cap) == ::dfb::AccessPattern::STRIDED &&
               (is_producer ? config.enable_producer_implicit_sync : config.enable_consumer_implicit_sync);
    };
    const bool ends_supported =
        (producer_blocked || consumer_blocked) && (producer_blocked || other_end_supported(/*is_producer=*/true)) &&
        (consumer_blocked || other_end_supported(/*is_producer=*/false)) &&
        (!producer_blocked || !consumer_blocked || config.producer_block_size == config.consumer_block_size);
    // A ring that borrows a tensor's memory, shares its memory with another DFB or relays a pipe keeps page order.
    const bool bank_major = ends_supported && num_dram_banks > 1u && num_dram_banks <= 0xFFu && !dfb.borrows_memory() &&
                            !dfb.alias_primary_id.has_value() && dfb.alias_secondary_ids.empty() && !config.is_relay &&
                            entry_size % hal.get_alignment(HalMemType::DRAM) == 0u &&
                            (!producer_blocked || producer_tensors.dram_entry_pages) &&
                            (!consumer_blocked || consumer_tensors.dram_entry_pages);
    dfb.block_banks = static_cast<uint8_t>(bank_major ? num_dram_banks : 1u);
    dfb.producer_entry_transfers = !bank_major && producer_tensors.spread_pages;
    dfb.consumer_entry_transfers = !bank_major && consumer_tensors.spread_pages;
    if (bank_major) {
        for (const auto& kernels_of_type : kernels) {
            for (const auto& [id, kernel] : kernels_of_type) {
                TT_FATAL(
                    !kernel->core_range_set().intersects(dfb.core_ranges) ||
                        !kernel->defines().contains(DFB_PAGE_ORDER_ONLY_DEFINE),
                    "DFB {} is bank-major, but kernel {} on its cores is built with {} (no block lookup)",
                    dfb.id,
                    kernel->name(),
                    DFB_PAGE_ORDER_ONLY_DEFINE);
            }
        }
    }
}

// BLOCKED <-> STRIDED rings: every (producer, consumer) pair shares one tile counter.
// Transactions a DM hart does on one counter before moving to the next (0 = split: every
// transaction touches all counters).
static uint32_t dfb_dm_side_counter_share(const DataflowBufferImpl& dfb, bool is_producer) {
    const DataflowBufferConfig& config = dfb.config;
    if (is_producer && config.pap == ::dfb::AccessPattern::STRIDED && config.cap == ::dfb::AccessPattern::BLOCKED) {
        return std::max<uint32_t>(config.consumer_block_size, 1u) / config.num_producers;
    }
    if (!is_producer && config.pap == ::dfb::AccessPattern::BLOCKED) {
        const uint32_t block = std::max<uint32_t>(config.producer_block_size, 1u);
        if (config.cap == ::dfb::AccessPattern::STRIDED) {
            return block / config.num_consumers;
        }
        if (config.cap == ::dfb::AccessPattern::ALL) {
            return block;
        }
    }
    return dfb_dm_side_credits_split(dfb, is_producer) ? 0u : 1u;
}

static void validate_implicit_bank_runs_aligned(const DataflowBufferImpl& dfb) {
    const auto& hal = MetalContext::instance(dfb.get_context_id()).hal();
    TT_FATAL(
        dfb.block_banks <= 1u || dfb.config.entry_size % hal.get_alignment(HalMemType::DRAM) == 0u,
        "DFB {}: entry_size {} is not a multiple of the DRAM alignment ({} B), so the pages of one DRAM bank are "
        "not entry_size apart and an implicit-sync BLOCKED side cannot move a block one bank at a time",
        dfb.id,
        dfb.config.entry_size,
        hal.get_alignment(HalMemType::DRAM));
}

size_t serialize_dfb_config_for_core(
    const CoreCoord& core,
    const std::vector<std::shared_ptr<DataflowBufferImpl>>& dfbs_on_core,
    std::span<uint8_t> out,
    std::vector<DfbConfigAddressWord>* address_words) {
    if (dfbs_on_core.empty()) {
        return 0;
    }
    const ContextId context_id = dfbs_on_core.front()->get_context_id();
    const auto& hal = MetalContext::instance(context_id).hal();
    if (!hal.has_tile_counter_registers()) {
        constexpr size_t config_bytes_per_slot = UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * sizeof(uint32_t);
        size_t bytes_written = 0;
        for (const auto& dfb : dfbs_on_core) {
            TT_FATAL(dfb->configs_finalized, "DFB {} configs not finalized before serialization", dfb->id);
            auto it = dfb->core_lookup_.find(core);
            TT_FATAL(it != dfb->core_lookup_.end(), "DFB {} has no config for core ({}, {})", dfb->id, core.x, core.y);
            const uint32_t alloc_addr = it->second.second;
            validate_borrowed_memory_address(*dfb, alloc_addr);

            const size_t byte_offset = static_cast<size_t>(dfb->device_slot) * config_bytes_per_slot;
            TT_FATAL(
                byte_offset + config_bytes_per_slot <= out.size(),
                "DFB {} (device slot {}) config at byte offset {} does not fit in the {}-byte config payload "
                "sized by finalize_dfbs",
                dfb->id,
                dfb->device_slot,
                byte_offset,
                out.size());
            bytes_written = std::max(bytes_written, byte_offset + config_bytes_per_slot);
        }

        // A core can have gaps in its device slots. Keep those entries zero while placing each
        // config at the slot firmware and kernel accessors use.
        std::fill(out.begin(), out.begin() + bytes_written, uint8_t{0});
        for (const auto& dfb : dfbs_on_core) {
            const size_t byte_offset = static_cast<size_t>(dfb->device_slot) * config_bytes_per_slot;
            const uint32_t alloc_addr = dfb->core_lookup_.at(core).second;
            const uint32_t words[UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG] = {
                alloc_addr,
                dfb->config.entry_size * dfb->config.num_entries,
                dfb->config.num_entries,
                dfb->config.entry_size,
            };
            std::memcpy(out.data() + byte_offset, words, sizeof(words));
            if (address_words != nullptr) {
                address_words->push_back(
                    {.dfb_id = dfb->id,
                     .byte_offset = static_cast<uint32_t>(byte_offset),
                     .address = alloc_addr,
                     .shift = 0});
            }
        }
        return bytes_written;
    }

    // ---------------------------------------------------------------------------
    // 1. Collect per-core risc configs for every DFB (base/limit resolved per core).
    //    Assign producer_signal_bit: per-producer bit position in dfb_signal[logical_dfb_id].
    // ---------------------------------------------------------------------------
    // per_core_configs[dfb_idx] = per-risc configs with base_addr/limit resolved.
    std::vector<std::vector<DFBRiscConfig>> per_core_configs;
    per_core_configs.reserve(dfbs_on_core.size());
    for (const auto& dfb : dfbs_on_core) {
        per_core_configs.push_back(dfb->compute_per_core_risc_configs(core));
    }

    // producer_signal_bit[dfb_idx][hart] = bit position (0-based) in dfb_signal[logical_dfb_id]; 0xFF if consumer.
    // dfb_expected_signal_vals[logical_dfb_id] = OR of all producer bits for that DFB.
    // Every producer gets a unique bit; consumers wait for the full bitmask.
    std::vector<std::array<uint8_t, ::dfb::NUM_PARTICIPATING_HARTIDS>> producer_signal_bit(dfbs_on_core.size());
    for (auto& arr : producer_signal_bit) {
        arr.fill(0xFFu);
    }
    std::array<uint32_t, ::dfb::NUM_DFBS> dfb_expected_signal_vals{};
    dfb_expected_signal_vals.fill(0u);
    std::array<uint8_t, ::dfb::NUM_DFBS> next_producer_bit{};
    next_producer_bit.fill(0u);
    for (size_t di = 0; di < dfbs_on_core.size(); di++) {
        const auto& dfb = dfbs_on_core[di];
        const uint8_t logical_dfb_id = static_cast<uint8_t>(dfb->device_slot);
        for (uint8_t h = 0; h < ::dfb::NUM_PARTICIPATING_HARTIDS; h++) {
            if (!(dfb->risc_mask & (1u << h))) {
                continue;
            }
            const auto& rcs = per_core_configs[di];
            for (const auto& rc : rcs) {
                if (rc.risc_id == h && rc.is_producer) {
                    const uint8_t bit = next_producer_bit[logical_dfb_id]++;
                    TT_FATAL(
                        bit < ::dfb::MAX_PRODUCERS_PER_DFB,
                        "DFB {}: producer signal bit {} exceeds MAX_PRODUCERS_PER_DFB {} "
                        "(signal region stride; DM0/DM1 reserved)",
                        dfb->id,
                        bit,
                        ::dfb::MAX_PRODUCERS_PER_DFB);
                    producer_signal_bit[di][h] = bit;
                    dfb_expected_signal_vals[logical_dfb_id] |= (1u << bit);
                    break;
                }
            }
        }
    }

    // ---------------------------------------------------------------------------
    // 2. Build the header (all offsets computed after blob sizes are known).
    // ---------------------------------------------------------------------------
    dfb_global_header_t ghdr = {};
    populate_dfb_global_header_participation(ghdr, dfbs_on_core);
    verify_dfb_global_header_participation(ghdr, dfbs_on_core);

    // has_dm0_isr: any DFB with implicit-sync txns?
    ghdr.has_dm0_isr = (dm0_isr_blob_region_size(dfbs_on_core) > 0) ? 1u : 0u;
    ghdr.dm0_isr_ready = 0;

    const uint32_t header_size = dfb_config_header_size();  // 96B
    const uint32_t total_dm1_blob_size = dm1_remapper_blob_core_size(dfbs_on_core);
    const uint32_t total_dm0_isr_blob_size = dm0_isr_blob_region_size(dfbs_on_core);

    ghdr.dm1_remapper_blob_offset = header_size;
    ghdr.dm0_isr_blob_offset = ghdr.dm1_remapper_blob_offset + total_dm1_blob_size;
    const uint32_t hart_blobs_base = ghdr.dm0_isr_blob_offset + total_dm0_isr_blob_size;

    // Pre-compute per-hart blob sizes to fill hart_blob_offset[].
    std::array<uint32_t, ::dfb::NUM_PARTICIPATING_HARTIDS> hart_blob_sizes{};
    uint32_t running = hart_blobs_base;
    for (uint8_t h = 0; h < ::dfb::NUM_PARTICIPATING_HARTIDS; h++) {
        uint32_t sz = hart_blob_byte_size(h, dfbs_on_core);
        ghdr.hart_blob_offset[h] = static_cast<uint16_t>(running);
        hart_blob_sizes[h] = sz;
        running += sz;
    }
    ghdr.dfb_signal_region_off = running;

    // ---------------------------------------------------------------------------
    // 3. Emit header.
    // ---------------------------------------------------------------------------
    uint32_t offset = 0;
    TT_FATAL(out.size() >= header_size, "DFB config buffer too small for header");
    std::memcpy(out.data(), &ghdr, sizeof(ghdr));
    offset = header_size;

    // ---------------------------------------------------------------------------
    // 4. Emit DM1 remapper blob (core-wide flat layout).
    // ---------------------------------------------------------------------------
    {
        auto blob = serialize_dm1_remapper_core_blob(core, dfbs_on_core);
        TT_FATAL(offset + blob.size() <= out.size(), "DFB config overflow (DM1 blob)");
        std::memcpy(out.data() + offset, blob.data(), blob.size());
        offset += static_cast<uint32_t>(blob.size());
    }

    // ---------------------------------------------------------------------------
    // 5. Emit DM0 ISR blob (unchanged).
    // ---------------------------------------------------------------------------
    if (total_dm0_isr_blob_size > 0) {
        const auto [producer_mask, consumer_mask] = compute_dm0_isr_blob_core_masks(dfbs_on_core);
        dfb_dm0_isr_blob_core_header_t core_hdr = {
            .producer_txn_id_mask = producer_mask,
            .consumer_txn_id_mask = consumer_mask,
        };
        TT_FATAL(offset + sizeof(core_hdr) <= out.size(), "DFB config overflow (DM0 ISR core hdr)");
        std::memcpy(out.data() + offset, &core_hdr, sizeof(core_hdr));
        offset += sizeof(core_hdr);

        auto txn_hw_pool = serialize_dm0_isr_txn_hw_pool_for_core(dfbs_on_core, producer_mask, consumer_mask);
        if (!txn_hw_pool.empty()) {
            TT_FATAL(offset + txn_hw_pool.size() <= out.size(), "DFB config overflow (DM0 txn hw pool)");
            std::memcpy(out.data() + offset, txn_hw_pool.data(), txn_hw_pool.size());
            offset += static_cast<uint32_t>(txn_hw_pool.size());
        }

        auto desc_pool = serialize_dm0_isr_txn_desc_pool_for_core(core, dfbs_on_core, producer_mask, consumer_mask);
        if (!desc_pool.empty()) {
            TT_FATAL(offset + desc_pool.size() <= out.size(), "DFB config overflow (DM0 txn desc pool)");
            std::memcpy(out.data() + offset, desc_pool.data(), desc_pool.size());
            offset += static_cast<uint32_t>(desc_pool.size());
        }
    }
    TT_FATAL(
        offset == hart_blobs_base,
        "DFB config: offset {} != hart_blobs_base {} after DM0/DM1 blobs",
        offset,
        hart_blobs_base);

    // ---------------------------------------------------------------------------
    // 6. Emit per-hart sequential init blobs (init entries only; no wait entries).
    //    Layout of each blob:
    //      [dfb_hart_init_entry_t × num_entries] (variable, 4B-aligned each)
    //      (4B-padded end)
    //    num_entries = popcount(participation_mask[h]); not stored in the blob.
    // ---------------------------------------------------------------------------
    for (uint8_t h = 0; h < ::dfb::NUM_PARTICIPATING_HARTIDS; h++) {
        const uint32_t blob_start = offset;
        TT_FATAL(
            static_cast<uint16_t>(blob_start) == ghdr.hart_blob_offset[h],
            "hart {} blob offset mismatch: offset {} vs header {}",
            h,
            blob_start,
            ghdr.hart_blob_offset[h]);

        // Count participating DFBs for this hart.
        uint8_t num_entries = 0;
        for (const auto& dfb : dfbs_on_core) {
            if (dfb->risc_mask & (1u << h)) {
                num_entries++;
            }
        }

        if (num_entries == 0) {
            // Minimal 4-byte blob: {0, 0, 0, 0}
            TT_FATAL(offset + 4u <= out.size(), "DFB config overflow (minimal hart blob h={})", h);
            std::memset(out.data() + offset, 0, 4u);
            offset += 4u;
            continue;
        }

        TT_FATAL(blob_start % 4u == 0u, "hart {} blob offset {} is not 4B-aligned", h, blob_start);

        // Init entries: one per participating DFB, variable size.
        for (size_t di = 0; di < dfbs_on_core.size(); di++) {
            const auto& dfb = dfbs_on_core[di];
            if (!(dfb->risc_mask & (1u << h))) {
                continue;
            }
            const auto& rcs = per_core_configs[di];
            const DFBRiscConfig* rc_ptr = nullptr;
            for (const auto& rc : rcs) {
                if (rc.risc_id == h) {
                    rc_ptr = &rc;
                    break;
                }
            }
            TT_FATAL(
                rc_ptr != nullptr, "DFB {}: no risc_config for hart {} on core ({},{})", dfb->id, h, core.x, core.y);
            const DFBRiscConfig& rc = *rc_ptr;
            const bool producer_blocked = dfb->config.pap == ::dfb::AccessPattern::BLOCKED;
            const bool consumer_blocked = dfb->config.cap == ::dfb::AccessPattern::BLOCKED;
            const bool is_dm_hart = h < ::dfb::TENSIX_RISC_OFFSET;
            const uint8_t num_tcs = rc.config.num_tcs_to_rr;
            const uint32_t entry_sz = dfb_hart_init_entry_byte_size(num_tcs);
            TT_FATAL(offset + entry_sz <= out.size(), "DFB config overflow (init entry dfb={} hart={})", dfb->id, h);

            // Header (36B fixed). capacity is uint16 at bytes 26-27 (HW BUFFER_CAPACITY width).
            dfb_hart_init_entry_t entry = {};
            entry.logical_dfb_id = dfb_narrow_field<uint8_t>(dfb->device_slot, dfb->id, "logical_dfb_id");
            entry.num_tcs = num_tcs;

            // Cursor hops for this hart: `stride` between entries, plus on a BLOCKED ring
            // `block_size` and `jump` (entries to skip after each block).
            const uint32_t stride = dfb->stride_in_entries;
            const uint32_t bs = std::max<uint32_t>(dfb->config.producer_block_size, 1u);
            const uint32_t cbs = std::max<uint32_t>(dfb->config.consumer_block_size, 1u);
            const uint32_t P = dfb->config.num_producers;
            const uint32_t C = dfb->config.num_consumers;
            uint32_t block_out = 1u;
            if (producer_blocked) {
                block_out = bs;
            } else if (consumer_blocked) {
                block_out = cbs;
            }
            uint32_t side_stride_entries = stride;
            uint32_t jump_entries = stride;
            if (producer_blocked) {
                if (consumer_blocked) {
                    jump_entries = is_dm_hart ? stride : (stride - 1u) * bs + 1u;
                } else if (rc.is_producer) {
                    if (is_dm_hart) {
                        side_stride_entries = P * stride;
                        jump_entries = side_stride_entries;
                    } else {
                        side_stride_entries = 1u;
                        const uint32_t per_counter =
                            dfb_dm_side_credits_split(*dfb, /*is_producer=*/true) ? bs / C : bs;
                        jump_entries = P * bs - per_counter + 1u;
                    }
                } else {
                    jump_entries = (P - 1u) * bs + stride;
                }
            } else if (consumer_blocked) {
                if (is_dm_hart && !rc.is_producer) {
                    side_stride_entries = C * stride;
                    jump_entries = side_stride_entries;
                } else if (!is_dm_hart && !rc.is_producer) {
                    side_stride_entries = 1u;
                    jump_entries = C * cbs - cbs / P + 1u;
                } else {
                    jump_entries = (C - 1u) * cbs + stride;
                }
            }
            entry.block_size = dfb_narrow_field<uint16_t>(block_out, dfb->id, "block_size");
            // Where in its block this hart's first slot is. Only a bank-major ring looks entries up using it.
            const uint32_t alloc_addr = dfb->core_lookup_.at(core).second;
            const uint32_t first_entry_in_block =
                (block_out > 1u && num_tcs > 0u && dfb->block_banks > 1u)
                    ? ((rc.config.base_addr[0] - alloc_addr) / dfb->config.entry_size) % block_out
                    : 0u;
            entry.split_tc = dfb_dm_side_credits_split(*dfb, rc.is_producer) ? 1u : 0u;
            entry.first_entry_in_block =
                dfb_narrow_field<uint8_t>(first_entry_in_block, dfb->id, "first_entry_in_block");
            // A DM hart of a side that moves entries is told so in place of the bank count.
            const bool entry_transfers =
                is_dm_hart && (rc.is_producer ? dfb->producer_entry_transfers : dfb->consumer_entry_transfers);
            entry.block_banks = entry_transfers ? ::dfb::BLOCK_BANKS_ENTRY_TRANSFERS : dfb->block_banks;
            entry.entries_to_jump = dfb_narrow_field<uint16_t>(jump_entries, dfb->id, "entries_to_jump");
            entry.capacity = rc.is_producer ? dfb_narrow_field<uint16_t>(dfb->capacity, dfb->id, "capacity")
                                            : static_cast<uint16_t>(0);
            entry.entry_size = dfb->config.entry_size;
            entry.num_entries = dfb_narrow_field<uint16_t>(dfb->config.num_entries, dfb->id, "num_entries");
            // Precompute hart-type-specific stride_size so device can copy it directly:
            //   DM harts   (h < TENSIX_RISC_OFFSET): stride_size = entry_size_raw * side stride
            //   TRISC harts (h >= TENSIX_RISC_OFFSET): stride_size = (entry_size_raw >> 4) * side stride
            // kTRISCCbAddrShift == 4 matches the cb_addr_shift constant in dataflow_buffer_init.h.
            constexpr uint32_t kTRISCCbAddrShift = 4u;
            if (is_dm_hart) {
                entry.stride_size_precomp = dfb->config.entry_size * side_stride_entries;
                // stride_size_tiles is TRISC-only (the DM decoder ignores it).
            } else if (producer_blocked && consumer_blocked) {
                entry.stride_size_precomp = dfb->config.entry_size >> kTRISCCbAddrShift;
                entry.stride_size_tiles = 1u;
            } else {
                entry.stride_size_precomp = (dfb->config.entry_size >> kTRISCCbAddrShift) * side_stride_entries;
                entry.stride_size_tiles = dfb_narrow_field<uint8_t>(side_stride_entries, dfb->id, "stride_size_tiles");
            }

            uint8_t flags = 0;
            // Every producer initializes its own TCs and publishes a readiness signal bit.
            if (rc.is_producer) {
                flags |= DFB_HART_FLAG_IS_PRODUCER;
            }
            // Exactly one of these can be set: either DM1 programs this producer's pair and the
            // producer waits on it, or the producer programs the pair itself (intra-tensix dfb case).
            if (dfb->use_remapper) {
                flags |= (dfb->remapper_programmer == RemapperProgrammer::TENSIX_PACKER)
                             ? DFB_HART_FLAG_REMAPPER_SELF_PROG
                             : DFB_HART_FLAG_REMAPPER_WAIT_DM1;
            }
            if (rc.config.broadcast_tc) {
                flags |= DFB_HART_FLAG_BROADCAST_TC;
            }
            flags |= static_cast<uint8_t>(dfb->tensix_trisc_mask & DFB_HART_FLAG_TRISC_MASK);
            entry.flags = flags;

            // Txn descriptor (DM harts 0-7 only; TRISC leaves zero). The 16-bit counts go straight into the DM
            // scalar pack below, not through `entry`.
            uint16_t num_entries_per_txn_id = 0;
            uint16_t num_entries_per_txn_id_per_tc = 0;
            if (is_dm_hart) {
                const dfb_txn_id_descriptor_t& txn =
                    rc.is_producer ? dfb->producer_txn_descriptor : dfb->consumer_txn_descriptor;
                entry.num_txn_ids = txn.num_txn_ids;
                num_entries_per_txn_id = txn.num_entries_per_txn_id;
                num_entries_per_txn_id_per_tc = txn.num_entries_per_txn_id_per_tc;
                for (uint8_t t = 0; t < txn.num_txn_ids && t < ::dfb::NUM_TXN_IDS; t++) {
                    entry.txn_ids[t] = txn.txn_ids[t];
                }
            }
            entry.producer_signal_bit = producer_signal_bit[di][h];
            entry.remapper_pair_index = (dfb->use_remapper && rc.is_producer) ? rc.config.remapper_pair_index : 0xFFu;
            // Only meaningful for self-programming (intra-tensix) producers; DM harts reclaim this byte.
            entry.intra_shadow_tc_id = (dfb->remapper_programmer == RemapperProgrammer::TENSIX_PACKER && rc.is_producer)
                                           ? rc.config.intra_shadow_tc_id
                                           : 0xFFu;

            // Zero the full entry region first (covers padding between packed_tc and next 4B boundary).
            std::memset(out.data() + offset, 0, entry_sz);

            // Write fixed header.
            std::memcpy(out.data() + offset, &entry, sizeof(entry));

            // DM harts: bytes [12,24) carry the txn-id scalars in the layout
            // dfb_unpack_entry_header_dm reads.
            if (is_dm_hart) {
                dfb_write_dm_scalar_pack_to_blob(
                    out.data() + offset,
                    entry.remapper_pair_index,
                    producer_signal_bit[di][h],
                    entry.txn_ids,
                    num_entries_per_txn_id,
                    num_entries_per_txn_id_per_tc,
                    entry.num_txn_ids,
                    static_cast<uint8_t>((flags & DFB_HART_FLAG_BROADCAST_TC) ? 1u : 0u));
            }

            // Write AoP TC tail: dfb_blob_tc_pair_t[num_tcs] immediately after the 36B header,
            // followed by uint8_t packed_tile_counter[num_tcs] padded to 4B.
            // Each pair is {base_addr(4B), limit(4B)} = 8B; ptc bytes are packed contiguously.
            // Total TC section = (num_tcs*9 + 3) & ~3 — identical to original SoA byte count.
            // Device reads: running pair pointer (8B stride, base+limit adjacent per slot) +
            // two preloaded ptc words covering all TCs before the loop (zero in-loop memory traffic).
            uint32_t tc_pairs_off = offset + static_cast<uint32_t>(sizeof(entry));
            for (uint8_t t = 0; t < num_tcs; t++) {
                dfb_blob_tc_pair_t pair = {};
                const uint8_t shift = h >= ::dfb::TENSIX_RISC_OFFSET ? static_cast<uint8_t>(kTRISCCbAddrShift) : 0;
                pair.base_addr = rc.config.base_addr[t] >> shift;
                pair.limit = rc.config.limit[t] >> shift;
                if (address_words != nullptr) {
                    address_words->push_back(
                        {.dfb_id = dfb->id,
                         .byte_offset = tc_pairs_off + static_cast<uint32_t>(offsetof(dfb_blob_tc_pair_t, base_addr)),
                         .address = rc.config.base_addr[t],
                         .shift = shift});
                    address_words->push_back(
                        {.dfb_id = dfb->id,
                         .byte_offset = tc_pairs_off + static_cast<uint32_t>(offsetof(dfb_blob_tc_pair_t, limit)),
                         .address = rc.config.limit[t],
                         .shift = shift});
                }
                std::memcpy(out.data() + tc_pairs_off, &pair, sizeof(pair));
                tc_pairs_off += static_cast<uint32_t>(sizeof(pair));
            }
            // ptc bytes follow all pairs (region already zero-initialised by memset above).
            for (uint8_t t = 0; t < num_tcs; t++) {
                out[tc_pairs_off + t] = rc.config.packed_tile_counter[t];
            }
            offset += entry_sz;
        }

        // Pad blob to 4B boundary.
        const uint32_t blob_end_padded = (offset + 3u) & ~3u;
        if (blob_end_padded > offset) {
            std::memset(out.data() + offset, 0, blob_end_padded - offset);
            offset = blob_end_padded;
        }
    }

    // ---------------------------------------------------------------------------
    // 7. Emit signal region:
    //    [dfb_signal[NUM_DFBS * MAX_PRODUCERS_PER_DFB]] (byte slots, zeroed)
    //    [dfb_expected_signal[NUM_DFBS]] (uint32_t bitmasks, host-computed)
    //
    //    Producer i of DFB d writes byte 1 to slot [d * MAX_PRODUCERS_PER_DFB + i] at runtime.
    //    Consumer polls each set bit in dfb_expected_signal[d].
    // ---------------------------------------------------------------------------
    TT_FATAL(
        offset == ghdr.dfb_signal_region_off,
        "DFB config: offset {} != dfb_signal_region_off {}",
        offset,
        ghdr.dfb_signal_region_off);
    {
        constexpr uint32_t kMaxProd = static_cast<uint32_t>(::dfb::MAX_PRODUCERS_PER_DFB);
        constexpr uint32_t kSlotBytes = static_cast<uint32_t>(::dfb::NUM_DFBS) * kMaxProd;
        constexpr uint32_t kExpectedBytes = static_cast<uint32_t>(::dfb::NUM_DFBS) * sizeof(uint32_t);
        TT_FATAL(offset + kSlotBytes + kExpectedBytes <= out.size(), "DFB config overflow (signal region)");
        // Per-producer byte slots — zeroed; each producer writes 1 via uncached alias at runtime.
        std::memset(out.data() + offset, 0, kSlotBytes);
        offset += kSlotBytes;
        // dfb_expected_signal[NUM_DFBS] — host-computed bitmask of active producer bits per DFB.
        for (uint32_t i = 0; i < static_cast<uint32_t>(::dfb::NUM_DFBS); i++) {
            std::memcpy(out.data() + offset, &dfb_expected_signal_vals[i], sizeof(uint32_t));
            offset += sizeof(uint32_t);
        }
    }

    // ---------------------------------------------------------------------------
    // 8. Verify and pad to transfer alignment.
    // ---------------------------------------------------------------------------
    verify_dfb_hart_blobs(std::span<const uint8_t>(out.data(), offset), dfbs_on_core);

    const uint32_t aligned_size = align_dfb_config_transfer_size(hal, offset);
    TT_FATAL(out.size() >= aligned_size, "DFB config buffer too small for aligned payload");
    if (aligned_size > offset) {
        std::memset(out.data() + offset, 0, aligned_size - offset);
    }
    return aligned_size;
}

}  // namespace tt::tt_metal::experimental::dfb::detail

namespace tt::tt_metal::experimental::dfb {

uint32_t CreateDataflowBuffer(
    Program& program,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const DataflowBufferConfig& config) {
    auto core_range_set = std::visit(
        ttsl::overloaded{
            [](const CoreCoord& core_spec) { return CoreRangeSet(CoreRange(core_spec, core_spec)); },
            [](const CoreRange& core_spec) { return CoreRangeSet(core_spec); },
            [](const CoreRangeSet& core_spec) { return core_spec; },
        },
        core_spec);

    return program.impl().add_dataflow_buffer(core_range_set, config);
}

void BindDataflowBufferToProducerConsumerKernels(
    Program& program, uint32_t dfb_id, KernelHandle producer_kernel_handle, KernelHandle consumer_kernel_handle) {
    auto dfb = program.impl().get_dataflow_buffer(dfb_id);

    TT_FATAL(!dfb->configs_finalized, "Cannot bind kernels to DFB {} after configuration has been finalized", dfb_id);

    // Not great but temporary until we have the updated host APIs
    std::shared_ptr<Kernel> producer_kernel = program.impl().get_kernel(producer_kernel_handle);
    std::shared_ptr<Kernel> consumer_kernel = program.impl().get_kernel(consumer_kernel_handle);

    TT_FATAL(producer_kernel != nullptr, "Producer kernel not found");
    TT_FATAL(consumer_kernel != nullptr, "Consumer kernel not found");

    // --- producer ---
    if (auto compute_producer = std::dynamic_pointer_cast<experimental::quasar::QuasarComputeKernel>(producer_kernel)) {
        TT_FATAL(
            dfb->config.num_producers >= 1 && dfb->config.num_producers <= 4,
            "Tensix producer count must be between 1 and 4, got {}",
            dfb->config.num_producers);
        const auto qc = std::get<experimental::quasar::QuasarComputeConfig>(compute_producer->config());
        TT_FATAL(
            qc.num_threads_per_cluster == dfb->config.num_producers,
            "DFB {}: Quasar compute producer num_threads_per_cluster ({}) must equal config.num_producers ({})",
            dfb_id,
            qc.num_threads_per_cluster,
            dfb->config.num_producers);
        TT_FATAL(
            !dfb->config.pack_on_trisc3 || qc.uses_sfpu_pipeline_dfbs,
            "DFB {}: pack_on_trisc3 is set but the compute producer declares no SFPU-pipeline DFBs, so its "
            "trisc3 image compiles no DFB ops and nothing would ever post this DFB's credit. On Metal 2.0, "
            "list this DFB in the kernel's sfpu_pipeline_produced_dfbs",
            dfb_id);
        dfb->config.producer_risc_mask =
            static_cast<uint16_t>(((1u << dfb->config.num_producers) - 1u) << ::dfb::TENSIX_RISC_OFFSET);
    } else if (
        auto dm_producer = std::dynamic_pointer_cast<experimental::quasar::QuasarDataMovementKernel>(producer_kernel)) {
        TT_FATAL(
            dfb->config.num_producers >= 1 && dfb->config.num_producers <= ::dfb::MAX_PRODUCERS_PER_DFB,
            "DM producer count must be between 1 and {} (DM0/DM1 reserved; signal region stride), got {}",
            ::dfb::MAX_PRODUCERS_PER_DFB,
            dfb->config.num_producers);
        const auto& producer_dm_riscvs = dm_producer->get_dm_processors();
        TT_FATAL(
            producer_dm_riscvs.size() == dfb->config.num_producers,
            "DFB {}: Quasar DM producer processor count ({}) must equal config.num_producers ({})",
            dfb_id,
            producer_dm_riscvs.size(),
            dfb->config.num_producers);
        for (DataMovementProcessor dm : producer_dm_riscvs) {
            dfb->config.producer_risc_mask |= (1u << static_cast<std::underlying_type_t<DataMovementProcessor>>(dm));
        }
    } else if (auto gen1_dm_producer = std::dynamic_pointer_cast<DataMovementKernel>(producer_kernel)) {
        // WH/BH DataMovementKernel: RISCV_0 = BRISC (bit 0), RISCV_1 = NCRISC (bit 1)
        const DataMovementConfig dm_config = std::get<DataMovementConfig>(gen1_dm_producer->config());
        dfb->config.producer_risc_mask |=
            (1u << static_cast<std::underlying_type_t<DataMovementProcessor>>(dm_config.processor));
    } else if (std::dynamic_pointer_cast<ComputeKernel>(producer_kernel)) {
        // WH/BH ComputeKernel: bit 2 = Tensix
        dfb->config.producer_risc_mask |= (1u << 2);
    } else {
        TT_FATAL(false, "Unsupported kernel type for DFB producer");
    }

    // --- consumer ---
    if (auto compute_consumer = std::dynamic_pointer_cast<experimental::quasar::QuasarComputeKernel>(consumer_kernel)) {
        TT_FATAL(
            dfb->config.num_consumers >= 1 && dfb->config.num_consumers <= 4,
            "Tensix consumer count must be between 1 and 4, got {}",
            dfb->config.num_consumers);
        const auto qc = std::get<experimental::quasar::QuasarComputeConfig>(compute_consumer->config());
        TT_FATAL(
            qc.num_threads_per_cluster == dfb->config.num_consumers,
            "DFB {}: Quasar compute consumer num_threads_per_cluster ({}) must equal config.num_consumers ({})",
            dfb_id,
            qc.num_threads_per_cluster,
            dfb->config.num_consumers);
        TT_FATAL(
            !dfb->config.unpack_on_trisc3 || qc.uses_sfpu_pipeline_dfbs,
            "DFB {}: unpack_on_trisc3 is set but the compute consumer declares no SFPU-pipeline DFBs, so its "
            "trisc3 image compiles no DFB ops and nothing would ever ack this DFB's credit. On Metal 2.0, "
            "list this DFB in the kernel's sfpu_pipeline_consumed_dfbs",
            dfb_id);
        dfb->config.consumer_risc_mask =
            static_cast<uint16_t>(((1u << dfb->config.num_consumers) - 1u) << ::dfb::TENSIX_RISC_OFFSET);
    } else if (
        auto dm_consumer = std::dynamic_pointer_cast<experimental::quasar::QuasarDataMovementKernel>(consumer_kernel)) {
        TT_FATAL(
            dfb->config.num_consumers >= 1 && dfb->config.num_consumers <= ::dfb::MAX_PRODUCERS_PER_DFB,
            "DM consumer count must be between 1 and {} (DM0/DM1 reserved), got {}",
            ::dfb::MAX_PRODUCERS_PER_DFB,
            dfb->config.num_consumers);
        const auto& consumer_dm_riscvs = dm_consumer->get_dm_processors();
        TT_FATAL(
            consumer_dm_riscvs.size() == dfb->config.num_consumers,
            "DFB {}: Quasar DM consumer processor count ({}) must equal config.num_consumers ({})",
            dfb_id,
            consumer_dm_riscvs.size(),
            dfb->config.num_consumers);
        for (DataMovementProcessor dm : consumer_dm_riscvs) {
            dfb->config.consumer_risc_mask |= (1u << static_cast<std::underlying_type_t<DataMovementProcessor>>(dm));
        }
    } else if (auto gen1_dm_consumer = std::dynamic_pointer_cast<DataMovementKernel>(consumer_kernel)) {
        // WH/BH DataMovementKernel: RISCV_0 = BRISC (bit 0), RISCV_1 = NCRISC (bit 1)
        const DataMovementConfig dm_config = std::get<DataMovementConfig>(gen1_dm_consumer->config());
        dfb->config.consumer_risc_mask |=
            (1u << static_cast<std::underlying_type_t<DataMovementProcessor>>(dm_config.processor));
    } else if (std::dynamic_pointer_cast<ComputeKernel>(consumer_kernel)) {
        // WH/BH ComputeKernel: bit 2 = Tensix
        dfb->config.consumer_risc_mask |= (1u << 2);
    } else {
        TT_FATAL(false, "Unsupported kernel type for DFB consumer");
    }
}

namespace detail {

::dfb::PackedTileCounter TileCounterAllocator::allocate(const CoreCoord& core, uint8_t tensix_id, bool use_t6_only) {
    TT_FATAL(tensix_id < ::dfb::NUM_TENSIX, "Invalid tensix_id: {}", tensix_id);
    auto& counters = next_tc_id_[core];

    uint8_t tc_id;
    if (use_t6_only) {
        TT_FATAL(
            ::dfb::TC_TENSIX_POOL_START + counters.t6_only_next[tensix_id] < ::dfb::NUM_TILE_COUNTERS_PER_TENSIX,
            "Out of Tensix-only tile counters for tensix {} on core ({}, {})",
            tensix_id,
            core.x,
            core.y);
        tc_id = ::dfb::TC_TENSIX_POOL_START + counters.t6_only_next[tensix_id]++;
    } else {
        TT_FATAL(
            counters.dm_next[tensix_id] < ::dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM,
            "Out of DM-visible tile counters for tensix {} on core ({}, {})",
            tensix_id,
            core.x,
            core.y);
        tc_id = counters.dm_next[tensix_id]++;
    }
    return static_cast<::dfb::PackedTileCounter>((tensix_id << ::dfb::PACKED_TC_COUNTER_ID_BITS) | tc_id);
}

std::pair<::dfb::PackedTileCounter, ::dfb::PackedTileCounter> TileCounterAllocator::allocate_intra_tensix_pair(
    const CoreCoord& core, uint8_t tensix_id) {
    // ClientL + sacrificial ClientR shadow. Remapper can map any two Tensix-only TCs; adjacency is
    // not required — these just happen to come out consecutive because the Tensix-only pool is
    // allocated monotonically.
    auto client_l = allocate(core, tensix_id, /*use_t6_only=*/true);
    auto shadow = allocate(core, tensix_id, /*use_t6_only=*/true);
    return {client_l, shadow};
}

void RemapperIndexAllocator::reserve_packer_ranges(
    const CoreCoord& core_coord, const std::array<uint8_t, ::dfb::NUM_TENSIX>& counts) {
    auto& pools = next_index_[core_coord];
    uint8_t packer_floor = ::dfb::NUM_REMAPPER_PAIRINGS;
    for (uint8_t neo = 0; neo < ::dfb::NUM_TENSIX; neo++) {
        pools.packer_base[neo] = 0xFFu;
        pools.packer_count[neo] = 0;
        pools.packer_next[neo] = 0;
        if (counts[neo] == 0) {
            continue;
        }
        TT_FATAL(
            counts[neo] * ::dfb::TILE_COUNTERS_PER_INTRA_TENSIX_DFB <= ::dfb::NUM_TENSIX_ONLY_TILE_COUNTERS,
            "Neo {} on core ({}, {}) needs {} packer remapper pairs, which would need {} of the {} Tensix-only tile "
            "counters ({} per intra-tensix DFB: ClientL + shadow)",
            neo,
            core_coord.x,
            core_coord.y,
            counts[neo],
            counts[neo] * ::dfb::TILE_COUNTERS_PER_INTRA_TENSIX_DFB,
            ::dfb::NUM_TENSIX_ONLY_TILE_COUNTERS,
            ::dfb::TILE_COUNTERS_PER_INTRA_TENSIX_DFB);
        TT_FATAL(
            packer_floor >= ::dfb::REMAPPER_ONE_TO_ONE_PAIR_START + counts[neo],
            "Out of 1-to-1 remapper pairs on core ({}, {}) while reserving {} packer pairs for Neo {}",
            core_coord.x,
            core_coord.y,
            counts[neo],
            neo);
        packer_floor = static_cast<uint8_t>(packer_floor - counts[neo]);
        pools.packer_base[neo] = packer_floor;
        pools.packer_count[neo] = counts[neo];
    }
    pools.packer_floor = packer_floor;
}

uint8_t RemapperIndexAllocator::allocate(const CoreCoord& core_coord, bool one_to_many) {
    auto& pools = next_index_[core_coord];
    if (one_to_many) {
        TT_FATAL(
            pools.next_one_to_many < ::dfb::NUM_REMAPPER_ONE_TO_MANY_PAIRINGS,
            "Out of 1-to-many remapper pairs for core ({}, {}): only {} of the {} pairs support fan-out",
            core_coord.x,
            core_coord.y,
            ::dfb::NUM_REMAPPER_ONE_TO_MANY_PAIRINGS,
            ::dfb::NUM_REMAPPER_PAIRINGS);
        return pools.next_one_to_many++;
    }
    const uint8_t pair_index = static_cast<uint8_t>(::dfb::REMAPPER_ONE_TO_ONE_PAIR_START + pools.next_one_to_one);
    TT_FATAL(
        pair_index < pools.packer_floor,
        "Out of DM1 1-to-1 remapper pairs for core ({}, {}): bottom-up allocation reached "
        "packer-owned range [{}, {})",
        core_coord.x,
        core_coord.y,
        pools.packer_floor,
        ::dfb::NUM_REMAPPER_PAIRINGS);
    pools.next_one_to_one++;
    return pair_index;
}

uint8_t RemapperIndexAllocator::allocate_for_packer(const CoreCoord& core_coord, uint8_t tensix_id) {
    TT_FATAL(tensix_id < ::dfb::NUM_TENSIX, "Invalid tensix_id: {}", tensix_id);
    auto& pools = next_index_[core_coord];
    TT_FATAL(
        pools.packer_base[tensix_id] != 0xFFu && pools.packer_next[tensix_id] < pools.packer_count[tensix_id],
        "No reserved packer remapper pair left for Neo {} on core ({}, {}): call reserve_packer_ranges first",
        tensix_id,
        core_coord.x,
        core_coord.y);
    return static_cast<uint8_t>(pools.packer_base[tensix_id] + pools.packer_next[tensix_id]++);
}

void RemapperIndexAllocator::reset() { next_index_.clear(); }

std::vector<uint8_t> TxnIdAllocator::allocate(uint8_t count) {
    // DFB pool is [DFB_TXN_ID_BASE, HW_TXN_ID_MAX], allocated top-down so user
    // kernels can keep constexpr trids in [0, USER_TXN_ID_MAX].
    const uint8_t remaining =
        (next_id_ >= DFB_TXN_ID_BASE) ? static_cast<uint8_t>(next_id_ - DFB_TXN_ID_BASE + 1) : static_cast<uint8_t>(0);
    TT_FATAL(
        count <= remaining,
        "TxnIdAllocator exhausted: requested {} IDs but only {} remain in DFB pool [{}, {}] "
        "(user kernels own [0, {}]; id 0 is NOC_OVERLAY_TRID_STATIC)",
        count,
        remaining,
        DFB_TXN_ID_BASE,
        HW_TXN_ID_MAX,
        USER_TXN_ID_MAX);
    // Hand out a contiguous ascending block from the top of the remaining pool. Quasar firmware relies on
    // the ascending order: txn_ids[0] is a side's lowest id, which keys its kernel-exit record.
    const uint8_t first = static_cast<uint8_t>(next_id_ - count + 1);
    std::vector<uint8_t> ids;
    ids.reserve(count);
    for (uint8_t i = 0; i < count; i++) {
        ids.push_back(static_cast<uint8_t>(first + i));
    }
    next_id_ = static_cast<uint8_t>(first - 1);
    return ids;
}

uint8_t ClientTypeAllocator::allocate_for_consumer(uint8_t producer_client_type, uint8_t consumer_risc_id) {
    uint8_t client_type;

    if (consumer_risc_id >= 8) {
        // Tensix RISC: risc_id 8-11 -> clientType 4-7 (NEO_0 to NEO_3).
        // Each Tensix RISC maps to a unique id, so duplicates indicate a bug.
        client_type = 4 + (consumer_risc_id - 8);
        uint8_t bit = client_type - 4;
        TT_FATAL(!(tensix_used_mask_ & (1u << bit)), "Tensix clientType {} already used", client_type);
        tensix_used_mask_ |= (1u << bit);
    } else {
        // DM consumer: clientType must be in [0, 3] (DM TC groups only).
        // clientL != clientR but DM clientR IDs may repeat across consumers
        uint8_t available[4];
        uint8_t count = 0;
        for (uint8_t ct = 0; ct < 4; ct++) {
            if (ct != producer_client_type) {
                available[count++] = ct;
            }
        }
        // count is always > 0: producer_client_type is in [4,7] (Tensix) or one of [0,3] (DM),
        // leaving at least 3 eligible DM groups.
        client_type = available[dm_alloc_count_ % count];
        dm_alloc_count_++;
    }

    return client_type;
}

// Checks an implicit-sync txn-id layout against the rules below. Returns the error message for
// the first rule it breaks, or nothing if the layout is legal (used both to reject a config and
// to search for a legal txn-id count).
static std::optional<std::string> dfb_txn_descriptor_violation(
    uint16_t num_entries,
    uint8_t num_txn_ids,
    uint8_t num_prods_or_cons,
    uint8_t num_tcs_per_risc,
    bool consumes_all,
    uint32_t block_size,
    bool credits_split,
    uint32_t counter_share,
    uint32_t packets_per_txn) {
    const uint32_t required_divisor = consumes_all
                                          ? static_cast<uint32_t>(num_txn_ids) * num_tcs_per_risc
                                          : static_cast<uint32_t>(num_txn_ids) * num_prods_or_cons * num_tcs_per_risc;
    if (required_divisor == 0 || num_entries % required_divisor != 0) {
        return fmt::format(
            "DFB num_entries {} must be divisible by {} to ensure equal credits per TC per ISR cycle",
            num_entries,
            required_divisor);
    }
    const uint32_t per_txn_all = num_entries / num_txn_ids;
    const uint32_t entry_threshold = consumes_all ? (num_prods_or_cons * per_txn_all) : per_txn_all;
    if (block_size == 0 || entry_threshold % block_size != 0) {
        return fmt::format(
            "Implicit-sync BLOCKED DFB: entries per txn ID {} must be divisible by block_size {}. Each NoC "
            "transaction retires a whole block, so the transaction threshold is (entries per txn ID) / "
            "block_size; an inexact division would make the ISR fire early or never.",
            entry_threshold,
            block_size);
    }
    if (entry_threshold / block_size * packets_per_txn > 0xFFFFu || per_txn_all > 0xFFFFu) {
        return fmt::format(
            "Implicit-sync DFB descriptor overflow: threshold {} (NoC packets) / per_txn {} exceed uint16_t "
            "(num_entries {}, num_txn_ids {}, num_prods_or_cons {}). Reduce num_entries or use explicit sync.",
            entry_threshold / block_size * packets_per_txn,
            per_txn_all,
            num_entries,
            num_txn_ids,
            num_prods_or_cons);
    }
    // DM0's finish info stores the op size in one byte (dfb_dm0_finish_info_t::op_entries).
    if (std::max<uint32_t>(block_size, counter_share) > 0xFFu) {
        return fmt::format(
            "Implicit-sync DFB op size overflow: block_size {} / counter_share {} exceed uint8_t. Use explicit "
            "sync on this side or a smaller block.",
            block_size,
            counter_share);
    }
    if (!consumes_all && entry_threshold % num_prods_or_cons != 0) {
        return fmt::format(
            "num_entries_to_process_threshold {} must be divisible by num_prods_or_cons {}",
            entry_threshold,
            num_prods_or_cons);
    }
    const uint32_t per_txn = consumes_all ? per_txn_all : (entry_threshold / num_prods_or_cons);
    if (per_txn % num_tcs_per_risc != 0) {
        return fmt::format(
            "num_entries_per_txn_id {} must be divisible by num_tcs_per_risc {}", per_txn, num_tcs_per_risc);
    }
    // One uncredited batch moves per_tc entries on a counter. prepare_implicit_* and
    // dfb_dm0_flush_side read that gap as a signed 16-bit distance, so it must be below
    // 32768: 32768 is int16's minimum and every larger gap looks non-negative. The wait then
    // returns as if the counter had caught up, and the exit top-up skips the increment and
    // clears the count, so the other side waits forever.
    const uint32_t per_tc = per_txn / num_tcs_per_risc;
    if (per_tc >= 0x8000u) {
        return fmt::format(
            "Implicit-sync DFB per-counter batch {} is at least 32768 entries (num_entries {}, num_txn_ids {}, "
            "num_prods_or_cons {}, num_tcs_per_risc {}). The tile counters are 16-bit and these credit checks are "
            "signed, so an uncredited batch this large is lost. Reduce num_entries so it divides into smaller "
            "batches, or use explicit sync on this side.",
            per_tc,
            num_entries,
            num_txn_ids,
            num_prods_or_cons,
            num_tcs_per_risc);
    }
    if (counter_share > 1 && per_txn % (counter_share * num_tcs_per_risc) != 0) {
        return fmt::format(
            "BLOCKED DFB with implicit sync: num_entries_per_txn_id {} must be divisible by "
            "counter_share * num_tcs_per_risc = {} * {} so each txn window covers whole counter "
            "visits (whole share-sized ops) on every tile counter. Use explicit sync on this side, "
            "or change block_size / thread counts.",
            per_txn,
            counter_share,
            num_tcs_per_risc);
    }
    if (block_size > 1 && credits_split) {
        if (per_txn % block_size != 0 || block_size % num_tcs_per_risc != 0) {
            return fmt::format(
                "BLOCKED DFB with implicit sync (split credits): num_entries_per_txn_id {} must be a "
                "whole number of blocks of {}, and the block must split evenly over {} tile counters.",
                per_txn,
                block_size,
                num_tcs_per_risc);
        }
    } else if (block_size > 1 && per_txn % (block_size * num_tcs_per_risc) != 0) {
        return fmt::format(
            "BLOCKED DFB with implicit sync: num_entries_per_txn_id {} must be divisible by block_size * "
            "num_tcs_per_risc = {} * {}. The ISR credits every tile counter equally, but a BLOCKED endpoint "
            "only advances its counter every block_size entries, so counters would be credited for entries "
            "that were never written. Use explicit sync on this side, or change block_size / thread counts.",
            per_txn,
            block_size,
            num_tcs_per_risc);
    }
    return std::nullopt;
}

// Computes dfb_txn_id_descriptor_t for either the producer or consumer side of a DFB.
static dfb_txn_id_descriptor_t compute_txn_descriptor(
    uint16_t num_entries,
    uint8_t num_producers,
    uint8_t num_consumers,
    bool is_producer,
    const std::vector<uint8_t>& txn_ids,
    uint8_t num_tcs_per_risc,
    ::dfb::AccessPattern access_pattern,
    uint32_t block_size,
    bool credits_split,
    uint32_t counter_share,
    uint32_t packets_per_txn) {
    const uint8_t num_prods_or_cons = is_producer ? num_producers : num_consumers;
    const uint8_t num_txn_ids = static_cast<uint8_t>(txn_ids.size());
    const bool consumes_all = !is_producer && (access_pattern == ::dfb::AccessPattern::ALL);
    const std::optional<std::string> violation = dfb_txn_descriptor_violation(
        num_entries,
        num_txn_ids,
        num_prods_or_cons,
        num_tcs_per_risc,
        consumes_all,
        block_size,
        credits_split,
        counter_share,
        packets_per_txn);
    TT_FATAL(!violation, "{}", *violation);

    // The threshold counts transactions (one per block), credits count entries. ALL consumers
    // share one wr_sent counter, so their threshold covers all num_consumers of them.
    const uint32_t per_txn_all = num_entries / num_txn_ids;
    const uint32_t entry_threshold = consumes_all ? (num_prods_or_cons * per_txn_all) : per_txn_all;

    dfb_txn_id_descriptor_t desc = {};
    desc.num_txn_ids = num_txn_ids;
    // The hardware counts NoC packets, so a transaction larger than one packet counts packets_per_txn times.
    desc.num_entries_to_process_threshold = static_cast<uint16_t>(entry_threshold / block_size * packets_per_txn);
    // Transactions each DM producer/consumer contributes per txn id, and each of its TCs.
    desc.num_entries_per_txn_id = static_cast<uint16_t>(consumes_all ? per_txn_all : per_txn_all / num_prods_or_cons);
    desc.num_entries_per_txn_id_per_tc = static_cast<uint16_t>(desc.num_entries_per_txn_id / num_tcs_per_risc);
    for (uint8_t i = 0; i < num_txn_ids; i++) {
        desc.txn_ids[i] = txn_ids[i];
    }
    return desc;
}

// Returns the smallest n in (1, NUM_TXN_IDS] that compute_txn_descriptor() will accept.
// Falls back to 1 if no n > 1 satisfies the constraint.
// If even n=1 does not satisfy the constraint the configuration is invalid
// and compute_txn_descriptor() will catch it with a TT_FATAL.
static uint8_t compute_optimal_txn_id_count(
    uint16_t num_entries,
    uint8_t num_prods_or_cons,
    uint8_t num_tcs_per_risc,
    bool consumes_all,
    uint32_t block_size,
    bool credits_split,
    uint32_t counter_share,
    uint32_t packets_per_txn) {
    for (uint8_t n = 2; n <= ::dfb::NUM_TXN_IDS; n++) {
        if (!dfb_txn_descriptor_violation(
                num_entries,
                n,
                num_prods_or_cons,
                num_tcs_per_risc,
                consumes_all,
                block_size,
                credits_split,
                counter_share,
                packets_per_txn)) {
            return n;
        }
    }
    return 1;
}

bool has_dm_risc(uint16_t risc_mask) { return (risc_mask & 0xFF) != 0; }

bool has_tensix_risc(uint16_t risc_mask) { return (risc_mask & 0x0F00) != 0; }

// A side with implicit sync gets txn ids unless it is Tensix-only.
static bool dfb_side_uses_txn_ids(const DataflowBufferConfig& config, bool is_producer) {
    const uint16_t mask = is_producer ? config.producer_risc_mask : config.consumer_risc_mask;
    const bool implicit_sync =
        is_producer ? config.enable_producer_implicit_sync : config.enable_consumer_implicit_sync;
    return implicit_sync && (has_dm_risc(mask) || !has_tensix_risc(mask));
}

uint8_t tensix_trisc_mask_for(const DataflowBufferConfig& config) {
    uint8_t mask = 0;
    if (has_tensix_risc(config.producer_risc_mask)) {
        mask |= config.pack_on_trisc3 ? DFB_TRISC_ROLE_PRODUCER_T3 : DFB_TRISC_ROLE_PRODUCER_T2;
    }
    if (has_tensix_risc(config.consumer_risc_mask)) {
        mask |= config.unpack_on_trisc3 ? DFB_TRISC_ROLE_CONSUMER_T3 : DFB_TRISC_ROLE_CONSUMER_T0;
    }
    return mask;
}

static std::pair<uint8_t, uint8_t> get_tc_counts(const DfbGroup& group) {
    uint8_t num_producer_tcs = 0;
    uint8_t num_consumer_tcs = 0;
    for (const auto& rc : group.hw_risc_configs) {
        if (rc.is_producer) {
            num_producer_tcs = std::max(num_producer_tcs, rc.config.num_tcs_to_rr);
        } else {
            num_consumer_tcs = std::max(num_consumer_tcs, rc.config.num_tcs_to_rr);
        }
    }
    return {num_producer_tcs, num_consumer_tcs};
}

// Recompute {capacity, stride_in_entries} from the DFB's num_entries / access pattern. Re-validates the
// num_entries divisibility constraints.
static std::pair<uint16_t, uint32_t> compute_capacity_and_stride(const DataflowBufferImpl& dfb) {
    const DataflowBufferConfig& config = dfb.config;
    TT_FATAL(
        config.producer_block_size <= 0xFFFFu && config.consumer_block_size <= 0xFFFFu,
        "DFB {}: block_size must be <= 65535 to fit the device config blob (uint16_t); got producer_block_size={}, "
        "consumer_block_size={}.",
        dfb.id,
        config.producer_block_size,
        config.consumer_block_size);
    uint32_t capacity = 0;
    uint32_t stride_in_entries = 0;
    switch (config.cap) {
        case ::dfb::AccessPattern::STRIDED:
            if (config.pap == ::dfb::AccessPattern::BLOCKED) {
                const uint32_t block = std::max<uint32_t>(config.producer_block_size, 1u);
                TT_FATAL(
                    config.num_entries % (static_cast<uint64_t>(block) * config.num_producers) == 0,
                    "BLOCKED-producer -> STRIDED DFB {}: num_entries {} must be divisible by "
                    "block_size * num_producers = {} * {} (each producer reads a whole number of blocks)",
                    dfb.id,
                    config.num_entries,
                    block,
                    config.num_producers);
                capacity = config.num_entries / (config.num_producers * config.num_consumers);
                stride_in_entries = config.num_consumers;
                break;
            }
            TT_FATAL(
                config.num_entries % std::max(config.num_producers, config.num_consumers) == 0,
                "DFB {}: num_entries ({}) must be divisible by max(num_producers, num_consumers) = {}",
                dfb.id,
                config.num_entries,
                std::max(config.num_producers, config.num_consumers));
            capacity = config.num_entries / std::max(config.num_producers, config.num_consumers);
            stride_in_entries = std::max(config.num_producers, config.num_consumers);
            break;
        case ::dfb::AccessPattern::ALL:
            TT_FATAL(
                config.num_entries % config.num_producers == 0,
                "DFB {}: num_entries ({}) must be divisible by num_producers = {}",
                dfb.id,
                config.num_entries,
                config.num_producers);
            if (config.producer_block_size > 0) {
                const uint64_t block_span = static_cast<uint64_t>(config.producer_block_size) * config.num_producers;
                TT_FATAL(
                    config.num_entries % block_span == 0,
                    "BLOCKED-producer -> ALL DFB {}: num_entries {} must be divisible by "
                    "block_size * num_producers = {} * {} (each producer must own a whole "
                    "number of blocks)",
                    dfb.id,
                    config.num_entries,
                    config.producer_block_size,
                    config.num_producers);
            }
            capacity = config.num_entries / config.num_producers;
            // Each producer owns num_entries / num_producers slots. Default: one contiguous block per
            // producer. Relay DFBs borrow a PrefetcherPipe / CrossNode ring whose producer h (pipe
            // credit lane h) owns entries h, h+P, ..., so interleave instead (stride P) to keep the
            // TC layout in step with the ring. TC counts are unaffected; consumers still round-robin
            // one TC per producer and now see entries in ring order. A BLOCKED relay producer already
            // owns whole blocks h, h+P, ... (one block per pipe entry), so it keeps the block layout.
            stride_in_entries =
                (config.is_relay && config.pap != ::dfb::AccessPattern::BLOCKED) ? config.num_producers : 1;
            break;
        case ::dfb::AccessPattern::BLOCKED: {
            const uint32_t L = std::lcm(config.num_producers, config.num_consumers);
            const uint32_t block = std::max<uint32_t>(config.consumer_block_size, 1u);
            if (config.pap == ::dfb::AccessPattern::STRIDED) {
                TT_FATAL(
                    config.num_entries % (static_cast<uint64_t>(block) * config.num_consumers) == 0,
                    "STRIDED-producer -> BLOCKED DFB {}: num_entries {} must be divisible by "
                    "block_size * num_consumers = {} * {} (each consumer takes a whole number of blocks)",
                    dfb.id,
                    config.num_entries,
                    block,
                    config.num_consumers);
                capacity = config.num_entries / (config.num_producers * config.num_consumers);
                stride_in_entries = config.num_producers;
                break;
            }
            TT_FATAL(
                config.num_entries % (static_cast<uint64_t>(block) * L) == 0,
                "BLOCKED DFB {} num_entries {} must be divisible by block_size * lcm(P, C) = {} * {} "
                "(so each thread owns a whole number of blocks)",
                dfb.id,
                config.num_entries,
                block,
                L);
            capacity = config.num_entries / L;
            stride_in_entries = L;
            break;
        }
        default: TT_FATAL(false, "Invalid access pattern {}", (uint32_t)config.cap);
    }

    constexpr uint32_t max_capacity = std::numeric_limits<decltype(DataflowBufferImpl::capacity)>::max();
    TT_FATAL(
        capacity <= max_capacity,
        "DFB {}: capacity {} exceeds the maximum {} (HW BUFFER_CAPACITY is 16 bits); reduce num_entries.",
        dfb.id,
        capacity,
        max_capacity);
    log_debug(tt::LogMetal, "DFB {} capacity={} stride_in_entries={}", dfb.id, capacity, stride_in_entries);
    return {static_cast<uint16_t>(capacity), stride_in_entries};
}

static void validate_ring_extent(const DataflowBufferImpl& dfb) {
    const DataflowBufferConfig& config = dfb.config;
    const uint16_t capacity = dfb.capacity;
    const uint32_t stride_in_entries = dfb.stride_in_entries;
    const uint32_t id = dfb.id;
    if (!MetalContext::instance(dfb.get_context_id()).hal().has_tile_counter_registers()) {
        return;
    }
    const bool tensix_on_dfb = has_tensix_risc(config.producer_risc_mask) || has_tensix_risc(config.consumer_risc_mask);
    if (!tensix_on_dfb || capacity == 0) {
        return;
    }
    const uint64_t ring_bytes =
        (config.pap == ::dfb::AccessPattern::BLOCKED || config.cap == ::dfb::AccessPattern::BLOCKED)
            ? static_cast<uint64_t>(config.entry_size) * config.num_entries
            : static_cast<uint64_t>(config.entry_size) * (stride_in_entries * (capacity - 1U) + 1U);
    const auto& hal = MetalContext::instance(dfb.get_context_id()).hal();
    const uint32_t l1_align = hal.get_alignment(HalMemType::L1);
    const uint32_t unreserved_l1_size =
        hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    TT_FATAL(
        ring_bytes % l1_align == 0,
        "DFB {}: ring size in bytes ({}) must be a multiple of L1 alignment ({})",
        id,
        ring_bytes,
        l1_align);
    const uint64_t entry_size_trisc_units = static_cast<uint64_t>(config.entry_size) / l1_align;
    TT_FATAL(
        entry_size_trisc_units <= std::numeric_limits<uint16_t>::max(),
        "DFB {}: TRISC entry_size ({} L1 units of {} bytes) exceeds uint16_t; reduce entry_size",
        id,
        entry_size_trisc_units,
        l1_align);
    const uint64_t stride_size_trisc_units = entry_size_trisc_units * stride_in_entries;
    TT_FATAL(
        stride_size_trisc_units <= std::numeric_limits<uint16_t>::max(),
        "DFB {}: TRISC stride_size ({} L1 units of {} bytes) exceeds uint16_t; reduce entry_size or stride",
        id,
        stride_size_trisc_units,
        l1_align);
    TT_FATAL(
        stride_in_entries <= std::numeric_limits<uint8_t>::max(),
        "DFB {}: stride_in_entries ({}) exceeds uint8_t (TRISC stride_size_tiles); reduce producers/consumers",
        id,
        stride_in_entries);

    const uint64_t ring_trisc_units = ring_bytes / l1_align;
    TT_FATAL(
        ring_trisc_units > 0U,
        "DFB {}: TRISC ring extent is zero L1 units (ring_bytes={}, align={})",
        id,
        ring_bytes,
        l1_align);
    TT_FATAL(
        ring_trisc_units <= std::numeric_limits<uint32_t>::max(),
        "DFB {}: TRISC ring extent ({} L1 units of {} bytes) exceeds uint32_t; reduce capacity, stride, or "
        "entry_size",
        id,
        ring_trisc_units,
        l1_align);
    TT_FATAL(
        ring_bytes <= unreserved_l1_size,
        "DFB {}: ring size ({} bytes) exceeds Tensix unreserved L1 size ({} bytes); reduce capacity, stride, or "
        "entry_size",
        id,
        ring_bytes,
        unreserved_l1_size);
}

static dfb_txn_id_descriptor_t make_txn_descriptor(
    const DataflowBufferImpl& dfb, bool is_producer, const std::vector<uint8_t>& txn_ids, uint8_t num_tcs) {
    const DataflowBufferConfig& config = dfb.config;
    const uint32_t effective_block_size = dfb_effective_block_entries(dfb, is_producer);
    return compute_txn_descriptor(
        config.num_entries,
        config.num_producers,
        config.num_consumers,
        is_producer,
        txn_ids,
        num_tcs,
        is_producer ? config.pap : config.cap,
        effective_block_size,
        dfb_dm_side_credits_split(dfb, is_producer),
        dfb_dm_side_counter_share(dfb, is_producer),
        dfb_packets_per_txn(dfb, is_producer));
}

uint8_t calculate_num_tile_counters(const DataflowBufferConfig& config, bool is_producer) {
    if (config.cap == ::dfb::AccessPattern::ALL) {
        bool producer_has_dm = has_dm_risc(config.producer_risc_mask);
        bool consumer_has_dm = has_dm_risc(config.consumer_risc_mask);
        bool producer_is_tensix_only = !producer_has_dm && has_tensix_risc(config.producer_risc_mask);
        bool consumer_is_tensix_only = !consumer_has_dm && has_tensix_risc(config.consumer_risc_mask);
        bool dm_dm_all = !producer_is_tensix_only && !consumer_is_tensix_only;
        if (is_producer) {
            if (dm_dm_all) {
                return config.num_consumers;
            }
            return 1;
        }
        return config.num_producers;
    }
    if (dfb_is_blocked_strided(config)) {
        return is_producer ? static_cast<uint8_t>(config.num_consumers) : static_cast<uint8_t>(config.num_producers);
    }
    // Strided mode:
    // Producer: num_consumers / num_producers (number of consumers each producer is paired with)
    // Consumer: num_producers / num_consumers (number of producers each consumer is paired with)
    // When the ratio is < 1, use 1 (each pairs with exactly one of the other)
    if (is_producer) {
        if (config.num_consumers >= config.num_producers) {
            TT_FATAL(
                config.num_consumers % config.num_producers == 0,
                "num_consumers {} must be divisible by num_producers {} for strided producer",
                config.num_consumers,
                config.num_producers);
            return config.num_consumers / config.num_producers;
        }
        // More producers than consumers: each producer pairs with 1 consumer
        return 1;
    }

    if (config.num_producers >= config.num_consumers) {
        TT_FATAL(
            config.num_producers % config.num_consumers == 0,
            "num_producers {} must be divisible by num_consumers {} for strided consumer",
            config.num_producers,
            config.num_consumers);
        return config.num_producers / config.num_consumers;
    }
    // More consumers than producers: each consumer pairs with 1 producer
    return 1;
}

// Get tensix_id for allocation when only DM RISCs are used
// Round-robins through 0-3 based on pair index
uint8_t get_dm_tensix_id_for_pair(uint8_t pair_index) { return pair_index % 4; }

// Holds tile counters allocated together for a producer-consumer group
struct TileCounterGroup {
    ::dfb::PackedTileCounter producer_tc{};
    std::vector<::dfb::PackedTileCounter> consumer_tcs;
};

// WH/BH: one 4-word CB-format config per DFB.  Quasar: per-DFB layout folded into per-hart blobs.
static uint32_t dfb_wh_bh_serialized_size() { return 4u * sizeof(uint32_t); }

uint16_t DataflowBufferImpl::dm1_remapper_slot_count() const {
    if (!MetalContext::instance(context_id_).hal().has_tile_counter_registers()) {
        return 0;
    }
    // Intra-tensix pairs are programmed by each Neo's packer, so they contribute no DM1 slots.
    return remapper_programmer == RemapperProgrammer::DM1 ? static_cast<uint16_t>(config.num_producers) : 0;
}

void DataflowBufferImpl::append_dm1_remapper_slots_for_core(const CoreCoord& core, std::vector<uint8_t>& data) const {
    TT_FATAL(this->configs_finalized, "DFB {} configs not finalized before serialization", this->id);
    if (!MetalContext::instance(context_id_).hal().has_tile_counter_registers()) {
        return;
    }

    const uint16_t num_rmp = dm1_remapper_slot_count();
    if (num_rmp == 0) {
        return;
    }

    auto it = this->core_lookup_.find(core);
    TT_FATAL(it != this->core_lookup_.end(), "DFB {} has no config for core ({}, {})", this->id, core.x, core.y);
    const auto& [group_idx, _] = it->second;
    const auto& hw_risc_configs = this->groups[group_idx].hw_risc_configs;

    // Remapper slots: one per producer RISC that uses the remapper, in risc_mask bit order.
    for (int bit = 0; bit < 16; bit++) {
        if (!(this->risc_mask & (1 << bit))) {
            continue;
        }
        const DFBRiscConfig* rc = nullptr;
        for (const auto& c : hw_risc_configs) {
            if (c.risc_id == static_cast<uint8_t>(bit)) {
                rc = &c;
                break;
            }
        }
        if (!rc->is_producer) {
            continue;
        }

        uint8_t num_clientRs = static_cast<uint8_t>(__builtin_popcount(rc->config.remapper_consumer_ids_mask));
        uint8_t producer_client_type = rc->config.producer_client_type;
        uint8_t tc_id = ::dfb::get_counter_id(rc->config.packed_tile_counter[0]);
        uint8_t valid_mask = static_cast<uint8_t>((1u << num_clientRs) - 1);

        uint32_t clientR_val = 0;
        uint8_t mask_remaining = rc->config.remapper_consumer_ids_mask;
        for (uint8_t r = 0; r < num_clientRs && r < ::dfb::MAX_CLIENT_RS; r++) {
            uint8_t id_R = static_cast<uint8_t>(__builtin_ctz(mask_remaining));
            mask_remaining &= mask_remaining - 1;
            uint8_t tc_R = static_cast<uint8_t>((rc->config.consumer_tcs >> (r * 5)) & 0x1F);
            clientR_val |=
                (static_cast<uint32_t>(id_R & 0x7u) << (r * 8)) | (static_cast<uint32_t>(tc_R & 0x1Fu) << (r * 8 + 3));
        }
        uint32_t clientL_val =
            (static_cast<uint32_t>(producer_client_type & 0x7u)) | (static_cast<uint32_t>(tc_id & 0x1Fu) << 3) |
            (static_cast<uint32_t>(valid_mask & 0xFu) << 8) | (1u << 12) |  // clientl_is_producer = 1
            (1u << 13);                                                     // clientr_group = 1, distribute = 0

        dfb_dm1_remapper_slot_t slot = {};
        slot.pair_index = rc->config.remapper_pair_index;
        slot.clientR_val = clientR_val;
        slot.clientL_val = clientL_val;
        const auto* slot_bytes = reinterpret_cast<const uint8_t*>(&slot);
        data.insert(data.end(), slot_bytes, slot_bytes + sizeof(slot));
    }
}

uint32_t DataflowBufferImpl::serialized_size() const {
    if (!MetalContext::instance(context_id_).hal().has_tile_counter_registers()) {
        return dfb_wh_bh_serialized_size();
    }
    // Quasar: per-hart init entry sizes are fixed for a finalized TC assignment.
    TT_FATAL(!groups.empty(), "DFB {} has no groups (configs not finalized?)", id);
    uint32_t sz = 0;
    for (const auto& rc : groups[0].hw_risc_configs) {
        sz += dfb_hart_init_entry_byte_size(rc.config.num_tcs_to_rr);
    }
    return sz;
}

void DataflowBufferImpl::set_configured_address(uint32_t alloc_addr) {
    // Fill alloc_addr per core in each group. All configured cores get the same address,
    // including cores on which the DFB does not reserve backing memory.
    if (core_lookup_.empty() || uniform_alloc_addr() != alloc_addr) {
        ++config_generation_;
    }
    core_lookup_.clear();
    for (size_t gi = 0; gi < groups.size(); gi++) {
        for (auto& [core, addr] : groups[gi].l1_by_core) {
            addr = alloc_addr;
            core_lookup_.emplace(core, std::make_pair(gi, alloc_addr));
        }
    }
}

void DataflowBufferImpl::update_size(std::optional<uint32_t> new_entry_size, std::optional<uint32_t> new_num_entries) {
    if (!new_entry_size.has_value() && !new_num_entries.has_value()) {
        return;
    }

    const uint32_t es = new_entry_size.value_or(config.entry_size);
    const uint32_t ne = new_num_entries.value_or(config.num_entries);
    TT_FATAL(es > 0, "DFB {}: entry_size override must be > 0", id);
    TT_FATAL(ne > 0, "DFB {}: num_entries override must be > 0", id);

    const std::optional<uint32_t> serialized_size_before =
        configs_finalized ? std::optional<uint32_t>(serialized_size()) : std::nullopt;

    if (es != config.entry_size || ne != config.num_entries) {
        ++config_generation_;
    }
    config.entry_size = es;
    config.num_entries = ne;

    std::tie(capacity, stride_in_entries) = compute_capacity_and_stride(*this);
    validate_ring_extent(*this);
    validate_implicit_bank_runs_aligned(*this);

    if (configs_finalized && MetalContext::instance(context_id_).hal().has_tile_counter_registers()) {
        const bool producer_is_tensix_only =
            !has_dm_risc(config.producer_risc_mask) && has_tensix_risc(config.producer_risc_mask);
        const bool consumer_is_tensix_only =
            !has_dm_risc(config.consumer_risc_mask) && has_tensix_risc(config.consumer_risc_mask);
        TT_FATAL(!groups.empty(), "DFB {}: finalized but has no groups; cannot recompute txn descriptors", id);
        const auto [num_producer_tcs, num_consumer_tcs] = get_tc_counts(groups[0]);

        auto check_divisor = [&](bool is_producer, uint8_t num_txn_ids, uint8_t num_tcs) {
            const bool consumes_all = !is_producer && (config.cap == ::dfb::AccessPattern::ALL);
            const uint8_t num_pc = is_producer ? config.num_producers : config.num_consumers;
            const uint32_t divisor = consumes_all ? static_cast<uint32_t>(num_txn_ids) * num_tcs
                                                  : static_cast<uint32_t>(num_txn_ids) * num_pc * num_tcs;
            TT_FATAL(
                divisor > 0 && config.num_entries % divisor == 0,
                "DFB {}: num_entries override {} is not divisible by {} ({} txn_ids x {} {} x {} tcs).",
                id,
                config.num_entries,
                divisor,
                static_cast<uint32_t>(num_txn_ids),
                static_cast<uint32_t>(num_pc),
                is_producer ? "producers" : "consumers",
                static_cast<uint32_t>(num_tcs));
        };

        auto recompute_txn_descriptor = [&](bool is_producer,
                                            dfb_txn_id_descriptor_t& desc,
                                            bool is_tensix_only,
                                            bool implicit_sync_enabled,
                                            uint8_t num_tcs) {
            if (!implicit_sync_enabled || is_tensix_only || desc.num_txn_ids == 0) {
                return;
            }
            const std::vector<uint8_t> txn_ids(desc.txn_ids, desc.txn_ids + desc.num_txn_ids);
            check_divisor(is_producer, desc.num_txn_ids, num_tcs);
            desc = make_txn_descriptor(*this, is_producer, txn_ids, num_tcs);
        };
        recompute_txn_descriptor(
            /*is_producer=*/true,
            producer_txn_descriptor,
            producer_is_tensix_only,
            config.enable_producer_implicit_sync,
            num_producer_tcs);
        recompute_txn_descriptor(
            /*is_producer=*/false,
            consumer_txn_descriptor,
            consumer_is_tensix_only,
            config.enable_consumer_implicit_sync,
            num_consumer_tcs);
    }

    if (configs_finalized && MetalContext::instance(context_id_).hal().has_tile_counter_registers()) {
        log_debug(
            tt::LogMetal,
            "DFB {} size override applied: entry_size={} num_entries={} prod_threshold={} prod_per_tc={} "
            "cons_threshold={} cons_per_tc={}",
            id,
            config.entry_size,
            config.num_entries,
            producer_txn_descriptor.num_entries_to_process_threshold,
            producer_txn_descriptor.num_entries_per_txn_id_per_tc,
            consumer_txn_descriptor.num_entries_to_process_threshold,
            consumer_txn_descriptor.num_entries_per_txn_id_per_tc);
    } else {
        log_debug(
            tt::LogMetal,
            "DFB {} size override applied: entry_size={} num_entries={}",
            id,
            config.entry_size,
            config.num_entries);
    }

    if (serialized_size_before.has_value()) {
        TT_FATAL(
            serialized_size() == *serialized_size_before,
            "DFB {}: size override unexpectedly changed serialized size from {} to {}",
            id,
            *serialized_size_before,
            serialized_size());
    }

    log_debug(
        tt::LogMetal,
        "DFB {} size override applied: entry_size={} num_entries={}",
        id,
        config.entry_size,
        config.num_entries);
}

std::vector<DFBRiscConfig> DataflowBufferImpl::compute_per_core_risc_configs(const CoreCoord& core) const {
    TT_FATAL(this->configs_finalized, "DFB {} configs not finalized before computing per-core risc configs", this->id);

    auto it = this->core_lookup_.find(core);
    TT_FATAL(it != this->core_lookup_.end(), "DFB {} has no config for core ({}, {})", this->id, core.x, core.y);
    const auto& [group_idx, alloc_addr] = it->second;
    validate_borrowed_memory_address(*this, alloc_addr);

    const auto& hw_risc_configs = this->groups[group_idx].hw_risc_configs;

    log_debug(
        tt::LogMetal,
        "DFB {} core ({},{}) {} producers {} consumers risc_mask=0x{:x} use_remapper={}",
        this->id,
        core.x,
        core.y,
        this->config.num_producers,
        this->config.num_consumers,
        this->risc_mask,
        this->use_remapper);

    uint8_t num_producer_tcs = 0, num_consumer_tcs = 0;
    for (const auto& rc : hw_risc_configs) {
        if (rc.is_producer) {
            num_producer_tcs = std::max(num_producer_tcs, rc.config.num_tcs_to_rr);
        } else {
            num_consumer_tcs = std::max(num_consumer_tcs, rc.config.num_tcs_to_rr);
        }
    }

    // Resolve the per-core address arithmetic used by Quasar serialization.
    const uint32_t entry_size = this->config.entry_size;
    const uint32_t effective_stride = this->stride_in_entries;
    const bool producer_blocked = this->config.pap == ::dfb::AccessPattern::BLOCKED;
    const uint32_t block_entries = std::max<uint32_t>(this->config.producer_block_size, 1u);
    uint32_t base_step = this->capacity * entry_size;
    if (producer_blocked) {
        base_step = block_entries * entry_size;
    } else if (effective_stride > 1) {
        base_step = entry_size;
    }

    std::vector<DFBRiscConfig> per_core_rc = hw_risc_configs;
    const uint32_t slot_span = producer_blocked ? (this->config.num_entries * entry_size)
                                                : ((entry_size * effective_stride) * (this->capacity - 1)) + entry_size;
    // Assign base_addr and limit for each RISC's tile counters.  The assignment depends on the access pattern.
    if (!producer_blocked && this->config.cap == ::dfb::AccessPattern::BLOCKED) {
        const uint32_t cblock_entries = std::max<uint32_t>(this->config.consumer_block_size, 1u);
        const uint32_t sb_span = this->config.num_entries * entry_size;
        uint32_t producer_index = 0;
        uint32_t consumer_index = 0;
        for (auto& rc : per_core_rc) {
            const uint32_t index = rc.is_producer ? producer_index++ : consumer_index++;
            for (uint8_t t = 0; t < rc.config.num_tcs_to_rr; t++) {
                const uint32_t block_of_consumer = rc.is_producer ? t : index;
                const uint32_t entry_of_producer = rc.is_producer ? index : t;
                const uint32_t slot_base =
                    alloc_addr + (block_of_consumer * cblock_entries + entry_of_producer) * entry_size;
                rc.config.base_addr[t] = slot_base;
                rc.config.limit[t] = slot_base + sb_span;
            }
        }
    } else if (producer_blocked && this->config.cap == ::dfb::AccessPattern::STRIDED) {
        uint32_t producer_index = 0;
        for (auto& rc : per_core_rc) {
            if (!rc.is_producer) {
                continue;
            }
            for (uint8_t c = 0; c < rc.config.num_tcs_to_rr; c++) {
                const uint32_t slot_base = alloc_addr + (producer_index * block_entries + c) * entry_size;
                rc.config.base_addr[c] = slot_base;
                rc.config.limit[c] = slot_base + slot_span;
            }
            producer_index++;
        }
        uint32_t consumer_index = 0;
        for (auto& rc : per_core_rc) {
            if (rc.is_producer) {
                continue;
            }
            for (uint8_t pp = 0; pp < rc.config.num_tcs_to_rr; pp++) {
                const uint32_t slot_base = alloc_addr + (pp * block_entries + consumer_index) * entry_size;
                rc.config.base_addr[pp] = slot_base;
                rc.config.limit[pp] = slot_base + slot_span;
            }
            consumer_index++;
        }
    } else {
        uint32_t base = alloc_addr;
        for (uint8_t tc = 0; tc < num_producer_tcs; tc++) {
            for (auto& rc : per_core_rc) {
                if (rc.is_producer && tc < rc.config.num_tcs_to_rr) {
                    rc.config.base_addr[tc] = base;
                    rc.config.limit[tc] = base + slot_span;
                    base += base_step;
                }
            }
        }
        base = alloc_addr;
        for (uint8_t tc = 0; tc < num_consumer_tcs; tc++) {
            for (auto& rc : per_core_rc) {
                if (rc.is_producer) {
                    continue;
                }
                rc.config.base_addr[tc] = base;
                rc.config.limit[tc] = base + slot_span;
                if ((this->config.cap == dfb::AccessPattern::STRIDED ||
                     this->config.cap == dfb::AccessPattern::BLOCKED) &&
                    tc < rc.config.num_tcs_to_rr) {
                    base += base_step;
                }
            }
            if (this->config.cap == dfb::AccessPattern::ALL && this->config.num_producers > 1 &&
                tc < num_consumer_tcs) {
                base += base_step;
            }
        }
    }

    // RTL-sim correlation: log producer/consumer TC and txn-id assignments.
    {
        auto fmt_tcs = [](const DFBRiscConfig& rc) {
            std::string s;
            for (uint8_t t = 0; t < rc.config.num_tcs_to_rr; t++) {
                if (t) {
                    s += ",";
                }
                s += fmt::format(
                    "(t{},c{})",
                    ::dfb::get_tensix_id(rc.config.packed_tile_counter[t]),
                    ::dfb::get_counter_id(rc.config.packed_tile_counter[t]));
            }
            return s;
        };
        auto fmt_txn_ids = [](const dfb_txn_id_descriptor_t& desc) -> std::string {
            if (desc.num_txn_ids == 0) {
                return "-";
            }
            std::string s;
            for (uint8_t i = 0; i < desc.num_txn_ids; i++) {
                if (i) {
                    s += ",";
                }
                s += std::to_string(desc.txn_ids[i]);
            }
            return s;
        };
        std::string prod_part, cons_part;
        for (const auto& rc : per_core_rc) {
            if (rc.is_producer) {
                if (!prod_part.empty()) {
                    prod_part += "  ";
                }
                prod_part += fmt::format("r{}:[{}]", rc.risc_id, fmt_tcs(rc));
                if (this->use_remapper) {
                    prod_part += fmt::format("(rmp={})", rc.config.remapper_pair_index);
                }
            } else {
                if (!cons_part.empty()) {
                    cons_part += "  ";
                }
                cons_part += fmt::format("r{}:[{}]", rc.risc_id, fmt_tcs(rc));
            }
        }
        log_debug(
            tt::LogMetal,
            "DFB {} corr: prod_txns=[{}] prod_tcs={{ {} }} | cons_txns=[{}] cons_tcs={{ {} }}",
            this->id,
            fmt_txn_ids(this->producer_txn_descriptor),
            prod_part.empty() ? "-" : prod_part,
            fmt_txn_ids(this->consumer_txn_descriptor),
            cons_part.empty() ? "-" : cons_part);
    }

    return per_core_rc;
}

uint32_t finalize_dfbs(
    uint32_t /*programmable_core_type_index*/,
    std::vector<std::shared_ptr<tt::tt_metal::KernelGroup>>& kernel_groups,
    const std::vector<std::shared_ptr<DataflowBufferImpl>>& dataflow_buffers,
    uint32_t base_offset,
    uint32_t& dfb_offset,
    uint32_t& dfb_size) {
    if (dataflow_buffers.empty()) {
        return base_offset;
    }

    const ContextId context_id = dataflow_buffers.front()->get_context_id();
    const auto& hal = MetalContext::instance(context_id).hal();

    // WH/BH addresses a DFB's config by its device slot (slot N starts at N * serialized_size), so the
    // region has to span the highest slot in use on the kernel group, not just hold one entry per DFB.
    // Quasar uses a single program-wide packed layout sized by compute_dfb_config_serialized_size.
    const bool slot_addressed = !hal.has_tile_counter_registers();

    dfb_offset = base_offset;
    dfb_size = 0;

    for (auto& kg : kernel_groups) {
        auto kernel_config = kg->launch_msg.view().kernel_config();
        kernel_config.local_cb_offset() = base_offset;

        bool kg_has_dfb = false;
        uint32_t max_slot_plus_one = 0;
        for (const auto& dfb : dataflow_buffers) {
            TT_ASSERT(dfb->configs_finalized, "DFB {} configs not finalized before serialization", dfb->id);
            for (const CoreRange& kg_range : kg->core_ranges.ranges()) {
                if (dfb->core_ranges.intersects(kg_range)) {
                    kg_has_dfb = true;
                    if (slot_addressed) {
                        max_slot_plus_one = std::max(max_slot_plus_one, dfb->device_slot + 1);
                    }
                    break;
                }
            }
        }
        // compute_dfb_config_serialized_size covers the full layout: header + DM1/DM0 blobs +
        // per-hart sequential blobs + producer-ready region + alignment padding.
        uint32_t kg_dfb_size = (kg_has_dfb && hal.has_tile_counter_registers())
                                   ? compute_dfb_config_serialized_size(dataflow_buffers)
                                   : 0u;
        if (slot_addressed && kg_has_dfb) {
            // WH/BH: region spans the highest device slot used by DFBs on this kernel group.
            kg_dfb_size = max_slot_plus_one * dfb_wh_bh_serialized_size();
        }

        if (hal.has_tile_counter_registers() && kg_dfb_size > 0) {
            kg_dfb_size = align_dfb_config_transfer_size(hal, kg_dfb_size);
        }
        dfb_size = std::max(dfb_size, kg_dfb_size);
    }

    log_debug(
        tt::LogMetal,
        "Finalize dfb: dfb_offset == base_offset: {}, dfb size: {}, return value: {}",
        base_offset,
        dfb_size,
        tt::align(base_offset + dfb_size, hal.get_alignment(HalMemType::L1)));

    return tt::align(base_offset + dfb_size, hal.get_alignment(HalMemType::L1));
}

}  // namespace detail

}  // namespace tt::tt_metal::experimental::dfb

namespace tt::tt_metal::detail {

using namespace tt::tt_metal::experimental::dfb;
using namespace tt::tt_metal::experimental::dfb::detail;

// Picks the device-facing slot for a DFB whose core_ranges are already set.
//
// The slot is the index firmware and kernel accessors use for this DFB on a core. The only
// constraint is that no core sees two DFBs at the same slot. Two DFBs conflict iff their core
// ranges intersect, so assignment takes the lowest slot not claimed by a conflicting DFB.
// DFBs on disjoint cores reuse low slots, so a core's config table stays as small as its own
// DFB count rather than growing with the number of DFBs elsewhere in the program.
uint32_t ProgramImpl::assign_dfb_device_slot(const DataflowBufferImpl& dfb) const {
    const auto& hal = MetalContext::instance(context_id_).hal();
    const uint32_t max_slots = hal.get_num_dataflow_buffers();

    uint64_t used_slots = 0;
    for (const auto& other : this->dataflow_buffers_) {
        if (other->core_ranges.intersects(dfb.core_ranges)) {
            used_slots |= (uint64_t(1) << other->device_slot);
        }
    }

    const uint64_t free_slots = ~used_slots;
    const uint32_t slot = free_slots ? static_cast<uint32_t>(__builtin_ctzll(free_slots)) : max_slots;
    TT_FATAL(
        slot < max_slots,
        "Cannot create DFB {}: every one of the {} slots this arch supports per core is already taken by a dataflow "
        "buffer sharing a core with it",
        dfb.id,
        max_slots);
    return slot;
}

uint32_t ProgramImpl::add_dataflow_buffer(
    const CoreRangeSet& core_range_set,
    const DataflowBufferConfig& config,
    ttsl::optional_reference<const CoreRangeSet> allocation_core_range_set) {
    TT_FATAL(this->compiled_.empty(), "Cannot add dataflow buffer to an already compiled program {}", this->id);

    TT_FATAL(this->circular_buffers_.empty(), "Cannot add dataflow buffer to a program with circular buffers");

    TT_FATAL(config.entry_size > 0, "Entry size must be > 0");
    TT_FATAL(config.num_entries > 0, "Num entries must be > 0");

    TT_FATAL(config.pap != dfb::AccessPattern::ALL, "ALL producer pattern not supported");

    TT_FATAL(
        config.cap != dfb::AccessPattern::ALL || config.num_consumers <= 4,
        "ALL consumer pattern supports at most 4 consumers, but {} were specified",
        config.num_consumers);

    if (config.tensix_scope.has_value()) {
        TT_FATAL(
            *config.tensix_scope != TensixScope::INTER,
            "Inter-tensix DFBs are not yet supported. Use TensixScope::INTRA for same-Neo packer→unpacker DFBs.");
        // INTRA: each Neo has an independent packer (TRISC2) → unpacker (TRISC0) credit flow, one Tensix-only TC per
        // Neo. Access pattern is always STRIDED producer → STRIDED consumer (no ALL / BLOCKED). The remapper may still
        // be enabled as a HW workaround to alias the Tensix-only ClientL TC away from overlay TCs 0-15; that is
        // not an ALL fan-out remapper path.
        // num_producers == num_consumers == number of Neos (one packer-unpacker pair per Neo).
        TT_FATAL(
            config.num_producers == config.num_consumers,
            "Intra-tensix DFBs require equal producers (packers) and consumers (unpackers), got {} and {}",
            config.num_producers,
            config.num_consumers);
        TT_FATAL(
            config.pap == dfb::AccessPattern::STRIDED && config.cap == dfb::AccessPattern::STRIDED,
            "Intra-tensix DFBs require STRIDED producer → STRIDED consumer access patterns");
        TT_FATAL(
            !config.enable_producer_implicit_sync && !config.enable_consumer_implicit_sync,
            "Intra-tensix DFBs do not support implicit sync (ISR-based credits)");
    }

    auto dfb = std::make_shared<DataflowBufferImpl>();

    dfb->id = static_cast<uint32_t>(this->dataflow_buffers_.size());
    dfb->context_id_ = this->context_id_;

    dfb->core_ranges = core_range_set.merge_ranges();
    if (allocation_core_range_set.has_value()) {
        dfb->allocation_placement = allocation_core_range_set->merge_ranges();
    }
    dfb->config = config;

    dfb->device_slot = this->assign_dfb_device_slot(*dfb);

    log_debug(
        tt::LogMetal,
        "Creating DFB {} (device slot {}) with {} producers and {} consumers",
        dfb->id,
        dfb->device_slot,
        config.num_producers,
        config.num_consumers);

    uint32_t capacity;
    // Compute capacity and stride based on the config. This also validates that the ring fits in L1.
    {
        auto [cap_v, stride_v] = compute_capacity_and_stride(*dfb);
        capacity = cap_v;
        dfb->stride_in_entries = stride_v;
    }
    TT_FATAL(
        capacity <= std::numeric_limits<decltype(DataflowBufferImpl::capacity)>::max(),
        "DFB {}: capacity {} exceeds the maximum {} (HW BUFFER_CAPACITY is 16 bits)",
        dfb->id,
        capacity,
        std::numeric_limits<decltype(DataflowBufferImpl::capacity)>::max());
    dfb->capacity = static_cast<uint16_t>(capacity);
    log_debug(tt::LogMetal, "Capacity: {}", capacity);

    dfb->configs_finalized = false;

    this->dataflow_buffers_.push_back(dfb);
    this->dataflow_buffer_by_id_.insert({dfb->id, dfb});

    for (const CoreRange& core_range : dfb->core_ranges.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                CoreCoord logical_core(x, y);
                per_core_num_dfbs_[logical_core]++;
            }
        }
    }
    if (!dfb->borrows_memory()) {  // borrowed dfb does not need to allocate
        register_ephemeral_allocation(this->dfb_allocation_metadata_, dfb->allocation_core_ranges());
    }

    this->local_dataflow_buffer_allocation_needed_ = true;
    this->compile_and_allocate_needed_ = true;

    return dfb->id;
}

void ProgramImpl::validate_dataflow_buffer_noc_api_version(ContextId device_context_id) const {
    const auto& context = MetalContext::instance(device_context_id);
    // An ATT map selects NOC API v3 whatever the version option says.
    if (!context.hal().has_tile_counter_registers() || context.rtoptions().get_quasar_noc_api_version() != 1 ||
        context.rtoptions().get_noc_att_map().has_value()) {
        return;
    }
    // NOC API v1 sends implicit-sync reads and writes as NIU commands, whose txn id is 4 bits, so a response counts
    // against id & 15. The DFB pool hands out ids from HW_TXN_ID_MAX (31) down, so the ISR never sees a DFB's own
    // ids complete and its kernels hang.
    for (const auto& dfb : this->dataflow_buffers_) {
        TT_FATAL(
            !dfb_side_uses_txn_ids(dfb->config, /*is_producer=*/true) &&
                !dfb_side_uses_txn_ids(dfb->config, /*is_producer=*/false),
            "DFB {} uses implicit sync on a DM side, which TT_METAL_QUASAR_NOC_API_VERSION=1 does not support: "
            "use NOC API v2 (the default) or explicit sync",
            dfb->id);
    }
}

// Allocates TCs and remapper indices, per (dfb, core).
void ProgramImpl::finalize_dataflow_buffer_configs() {
    if (this->dataflow_buffers_.empty()) {
        return;
    }

    // On WH/BH there are no tile counters or remapper hardware.
    // Mark configs finalized and create a single dummy group per DFB so allocate_dataflow_buffers() can fill in the L1
    // address.
    if (!MetalContext::instance(context_id_).hal().has_tile_counter_registers()) {
        for (auto& dfb : this->dataflow_buffers_) {
            if (dfb->configs_finalized) {
                continue;
            }
            TT_FATAL(
                !dfb->config.unpack_on_trisc3 && !dfb->config.pack_on_trisc3,
                "DFB {}: unpack_on_trisc3 / pack_on_trisc3 needs a Quasar device",
                dfb->id);
            dfb->risc_mask = dfb->config.producer_risc_mask | dfb->config.consumer_risc_mask;

            DfbGroup group;
            for (const CoreRange& cr : dfb->core_ranges.ranges()) {
                for (auto x = cr.start_coord.x; x <= cr.end_coord.x; x++) {
                    for (auto y = cr.start_coord.y; y <= cr.end_coord.y; y++) {
                        group.l1_by_core.emplace_back(CoreCoord(x, y), 0u);
                    }
                }
            }
            group.core_ranges = dfb->core_ranges;
            dfb->groups.push_back(std::move(group));
            dfb->configs_finalized = true;
        }
        return;
    }

    // Collect all (dfb, core) pairs that need finalization, grouped by core so that
    // remapper need can be determined per logical core
    std::unordered_map<CoreCoord, std::vector<std::shared_ptr<DataflowBufferImpl>>> dfbs_by_core;
    for (auto& dfb : this->dataflow_buffers_) {
        if (dfb->configs_finalized) {
            continue;
        }
        for (const CoreRange& core_range : dfb->core_ranges.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    dfbs_by_core[CoreCoord(x, y)].push_back(dfb);
                }
            }
        }
    }

    // Process each core's DFBs together
    for (auto& [core, core_dfbs] : dfbs_by_core) {
        bool core_needs_remapper = false;
        std::array<uint8_t, ::dfb::NUM_TENSIX> packer_pair_counts{};
        for (const auto& dfb : core_dfbs) {
            const bool is_intra =
                dfb->config.tensix_scope.has_value() && *dfb->config.tensix_scope == TensixScope::INTRA;
            if (is_intra) {
                // Intra DFBs need remapper HW for the Tensix-only TC alias workaround.
                core_needs_remapper = true;
                for (uint8_t risc_id = ::dfb::TENSIX_RISC_OFFSET;
                     risc_id < ::dfb::TENSIX_RISC_OFFSET + ::dfb::NUM_TENSIX;
                     risc_id++) {
                    if (dfb->config.producer_risc_mask & (1u << risc_id)) {
                        packer_pair_counts[risc_id - ::dfb::TENSIX_RISC_OFFSET]++;
                    }
                }
            } else if (dfb->config.cap == dfb::AccessPattern::ALL) {
                bool dm_dm_all = !has_tensix_risc(dfb->config.producer_risc_mask) &&
                                 !has_tensix_risc(dfb->config.consumer_risc_mask);
                if (!dm_dm_all) {
                    core_needs_remapper = true;
                }
            }
        }
        // Count every INTRA DFB on this core first, then reserve exact contiguous packer remapper
        // blocks per Neo from pair 63 downward. Finalize sees the full core DFB set in one pass —
        // there is no incremental reassignment if more INTRA DFBs are added later in the same program.
        remapper_index_allocator_.reserve_packer_ranges(core, packer_pair_counts);

        log_debug(
            tt::LogMetal,
            "Finalizing {} DFBs on core ({}, {}), core_needs_remapper={}",
            core_dfbs.size(),
            core.x,
            core.y,
            core_needs_remapper);

        for (auto& dfb : core_dfbs) {
            finalize_single_dfb_config(dfb, core, core_needs_remapper);
        }
    }

    for (auto& dfb : this->dataflow_buffers_) {
        if (!dfb->configs_finalized && !dfb->groups.empty()) {
            dfb->configs_finalized = true;
        }
    }
}

void ProgramImpl::finalize_single_dfb_config(
    std::shared_ptr<DataflowBufferImpl>& dfb, const CoreCoord& core, bool core_has_remapper) {
    const auto& config = dfb->config;
    std::vector<DFBRiscConfig> new_hw_risc_configs;
    dfb_choose_block_layout(kernels_, *this, *dfb, dfb_num_dram_banks(context_id_), config.entry_size);

    // Finds the DfbGroup whose hw_risc_configs match new_hw_risc_configs (creating one
    // if none exists), extends its core_ranges to include `core`, and appends an
    // l1_by_core entry. base_addr/limit are not part of the equality check because
    // they are derived per-core during serialization from each core's alloc_addr.
    auto bin_into_group = [&]() {
        auto hw_risc_configs_equal = [](const std::vector<DFBRiscConfig>& a, const std::vector<DFBRiscConfig>& b) {
            if (a.size() != b.size()) {
                return false;
            }
            for (size_t i = 0; i < a.size(); i++) {
                if (a[i].risc_id != b[i].risc_id || a[i].is_producer != b[i].is_producer) {
                    return false;
                }
                const auto& ca = a[i].config;
                const auto& cb = b[i].config;
                if (ca.num_tcs_to_rr != cb.num_tcs_to_rr || ca.broadcast_tc != cb.broadcast_tc ||
                    ca.remapper_pair_index != cb.remapper_pair_index || ca.consumer_tcs != cb.consumer_tcs ||
                    ca.remapper_consumer_ids_mask != cb.remapper_consumer_ids_mask ||
                    ca.producer_client_type != cb.producer_client_type ||
                    ca.intra_shadow_tc_id != cb.intra_shadow_tc_id) {
                    return false;
                }
                for (int j = 0; j < ca.num_tcs_to_rr; j++) {
                    if (ca.packed_tile_counter[j] != cb.packed_tile_counter[j]) {
                        return false;
                    }
                }
            }
            return true;
        };

        DfbGroup* matching_group = nullptr;
        for (auto& grp : dfb->groups) {
            if (hw_risc_configs_equal(grp.hw_risc_configs, new_hw_risc_configs)) {
                matching_group = &grp;
                break;
            }
        }
        if (matching_group == nullptr) {
            DfbGroup new_group;
            new_group.hw_risc_configs = new_hw_risc_configs;
            dfb->groups.push_back(std::move(new_group));
            matching_group = &dfb->groups.back();
        }
        CoreRange core_as_range(core, core);
        if (matching_group->core_ranges.ranges().empty()) {
            matching_group->core_ranges = CoreRangeSet(core_as_range);
        } else {
            matching_group->core_ranges = matching_group->core_ranges.merge(CoreRangeSet(core_as_range));
        }
        matching_group->l1_by_core.emplace_back(core, 0u);
    };

    TT_FATAL(
        config.producer_risc_mask != 0,
        "producer_risc_mask must be set before program launch. Either set it in DataflowBufferConfig or call "
        "BindDataflowBufferToProducerConsumerKernels after creating kernels");
    TT_FATAL(
        config.consumer_risc_mask != 0,
        "consumer_risc_mask must be set before program launch. Either set it in DataflowBufferConfig or call "
        "BindDataflowBufferToProducerConsumerKernels after creating kernels");

    // Quasar-only:
    // Derive tensix_trisc_mask (DFB_TRISC_ROLE_* bits) from the (now-final) risc masks.
    // has_tensix_risc checks bits 8-11 (zero on Gen1 masks).
    TT_FATAL(
        !config.pack_on_trisc3 || has_tensix_risc(config.producer_risc_mask),
        "DFB {}: pack_on_trisc3 needs a Quasar compute producer",
        dfb->id);
    TT_FATAL(
        !config.unpack_on_trisc3 || has_tensix_risc(config.consumer_risc_mask),
        "DFB {}: unpack_on_trisc3 needs a Quasar compute consumer",
        dfb->id);
    TT_FATAL(
        !config.is_relay || !(config.pack_on_trisc3 || config.unpack_on_trisc3),
        "DFB {}: a relay DFB cannot be packed or unpacked on trisc3 (relays run on trisc0 / trisc2 only)",
        dfb->id);
    dfb->tensix_trisc_mask = tensix_trisc_mask_for(config);

    const bool is_intra_tensix = config.tensix_scope.has_value() && *config.tensix_scope == TensixScope::INTRA;

    // Intra-tensix: producer and consumer share the same Neo bit — overlap is intentional.
    if (!is_intra_tensix) {
        TT_FATAL(
            (config.producer_risc_mask & config.consumer_risc_mask) == 0,
            "producer_risc_mask and consumer_risc_mask must not overlap");
    }

    bool producer_has_dm = has_dm_risc(config.producer_risc_mask);
    bool consumer_has_dm = has_dm_risc(config.consumer_risc_mask);
    bool producer_is_tensix_only = !producer_has_dm && has_tensix_risc(config.producer_risc_mask);
    bool consumer_is_tensix_only = !consumer_has_dm && has_tensix_risc(config.consumer_risc_mask);

    if (producer_is_tensix_only && consumer_is_tensix_only) {
        TT_FATAL(
            config.tensix_scope.has_value(),
            "Both producer and consumer are Tensix-only RISCs. Set tensix_scope to INTRA (same Neo) or INTER "
            "(different Neos). Un-scoped Tensix-to-Tensix DFBs are not allowed.");
    }
    if ((config.pap == ::dfb::AccessPattern::BLOCKED || config.cap == ::dfb::AccessPattern::BLOCKED) &&
        (has_tensix_risc(config.producer_risc_mask) || has_tensix_risc(config.consumer_risc_mask))) {
        TT_FATAL(
            std::max(config.producer_block_size, config.consumer_block_size) <= 1023u,
            "DFB {}: BLOCKED with a Tensix endpoint requires block_size <= 1023 (Tensix tile-counter "
            "ops carry a 10-bit tile count); got {}.",
            dfb->id,
            std::max(config.producer_block_size, config.consumer_block_size));
    }

    // TRISC pack/unpack store ring extent in uint32_t L1-aligned units; host rejects rings > L1 / uint32.
    validate_ring_extent(*dfb);

    dfb->risc_mask = config.producer_risc_mask | config.consumer_risc_mask;

    // ---------------------------------------------------------------------------
    // Intra-tensix: packer TRISC2 (producer) → unpacker TRISC0 (consumer) within the same Neo.
    // Each Neo is a fully independent packer→unpacker credit flow backed by one Tensix-only TC on that Neo.
    //
    // HW workaround: a T6 update to a Tensix-only TC aliases into overlay TCs 0-15 unless the
    // remapper routes that TC elsewhere, so each Neo also burns a sacrificial ClientR shadow TC as
    // the remapper target and needs its own 1-to-1 remapper pair. Both packer and unpacker keep using
    // the ClientL TC; nothing ever reads the shadow. ClientL/ClientR need not be adjacent. The pair
    // must be programmed by that Neo's packer — DM1 cannot see the Tensix-only pool, and no Neo can
    // see another Neo's TCs.
    // ---------------------------------------------------------------------------
    if (is_intra_tensix) {
        TT_FATAL(
            core_has_remapper,
            "Intra-tensix DFBs require the remapper to alias the Tensix-only tile counter away from "
            "overlay counters 0-15");
        dfb->use_remapper = true;
        dfb->remapper_programmer = RemapperProgrammer::TENSIX_PACKER;

        for (uint8_t risc_id = ::dfb::TENSIX_RISC_OFFSET; risc_id < ::dfb::TENSIX_RISC_OFFSET + ::dfb::NUM_TENSIX;
             risc_id++) {
            if (!(config.producer_risc_mask & (1u << risc_id))) {
                continue;
            }
            uint8_t tensix_id = risc_id - ::dfb::TENSIX_RISC_OFFSET;

            auto [t6_only_tc, shadow_tc] = tile_counter_allocator_.allocate_intra_tensix_pair(core, tensix_id);
            // Contiguous within this Neo's exact reserved block (see reserve_packer_ranges).
            const uint8_t pair_index = remapper_index_allocator_.allocate_for_packer(core, tensix_id);

            log_debug(
                tt::LogMetal,
                "Intra-tensix DFB {}: Neo{} Tensix-only TC (tensix_id={}, tc_id={}) aliased to shadow tc_id={} "
                "via remapper pair {}",
                dfb->id,
                tensix_id,
                (uint32_t)::dfb::get_tensix_id(t6_only_tc),
                (uint32_t)::dfb::get_counter_id(t6_only_tc),
                (uint32_t)::dfb::get_counter_id(shadow_tc),
                (uint32_t)pair_index);

            DFBRiscConfig risc_config;
            risc_config.risc_id = risc_id;
            risc_config.is_producer = true;
            risc_config.config.packed_tile_counter[0] = t6_only_tc;
            risc_config.config.num_tcs_to_rr = 1;
            risc_config.config.broadcast_tc = false;
            risc_config.config.remapper_pair_index = pair_index;
            risc_config.config.intra_shadow_tc_id = ::dfb::get_counter_id(shadow_tc);
            new_hw_risc_configs.push_back(risc_config);
        }

        bin_into_group();
        return;
    }

    // DM-DM ALL: producer broadcasts to N TCs (one per consumer) instead of using remapper.
    // No Tensix involved on either side.
    bool dm_dm_all = (config.cap == dfb::AccessPattern::ALL) && !producer_is_tensix_only && !consumer_is_tensix_only;

    if (dm_dm_all && config.pap == ::dfb::AccessPattern::BLOCKED) {
        TT_FATAL(
            !config.enable_producer_implicit_sync,
            "BLOCKED DFB {}: a DM<->DM ALL producer broadcasts its credits, which the implicit-sync ISR "
            "cannot express (it credits each counter an equal split). Use explicit sync on the producer.",
            dfb->id);
    }

    // Remapper is needed only for ALL 1-to-many with Tensix
    // Adding a TC to a remapper config entry removes it from the default Tensix<->DM mirror group, even with
    // remapper enabled the default mirroring holds for STRIDED cases
    bool use_remapper = core_has_remapper && (config.cap == dfb::AccessPattern::ALL) && !dm_dm_all;

    uint8_t num_producer_tcs = calculate_num_tile_counters(config, true);
    uint8_t num_consumer_tcs = calculate_num_tile_counters(config, false);

    TT_FATAL(
        num_producer_tcs <= ::dfb::MAX_NUM_TILE_COUNTERS_TO_RR &&
            num_consumer_tcs <= ::dfb::MAX_NUM_TILE_COUNTERS_TO_RR,
        "DFB {}: tile-counter round-robin width exceeds MAX_NUM_TILE_COUNTERS_TO_RR ({}): num_producer_tcs={}, "
        "num_consumer_tcs={} (from {} producers, {} consumers). Reduce the producer/consumer ratio.",
        dfb->id,
        ::dfb::MAX_NUM_TILE_COUNTERS_TO_RR,
        num_producer_tcs,
        num_consumer_tcs,
        config.num_producers,
        config.num_consumers);

    // One risc id per bit of the risc masks: bits 0-7 are DM riscs, bits 8-15 are Tensix riscs.
    constexpr uint8_t num_risc_ids = std::numeric_limits<decltype(config.producer_risc_mask)>::digits;
    std::vector<uint8_t> producer_risc_ids;
    producer_risc_ids.reserve(num_risc_ids);
    std::vector<uint8_t> consumer_risc_ids;
    consumer_risc_ids.reserve(num_risc_ids);
    for (uint8_t risc_id = 0; risc_id < num_risc_ids; risc_id++) {
        if (config.producer_risc_mask & (1 << risc_id)) {
            producer_risc_ids.push_back(risc_id);
        }
        if (config.consumer_risc_mask & (1 << risc_id)) {
            consumer_risc_ids.push_back(risc_id);
        }
    }
    new_hw_risc_configs.reserve(producer_risc_ids.size() + consumer_risc_ids.size());

    // Determine tensix_id based on which RISC in the pair is Tensix
    // Without remapper,Tensix RISCs can only access TCs from their own tensix_id
    // DM RISCs can access any of the 64 TC available to them
    auto get_tensix_id_for_pair =
        [&](uint8_t producer_risc_id, uint8_t consumer_risc_id, uint8_t pair_counter) -> uint8_t {
        if (producer_risc_id >= 8) {
            // Producer is Tensix: must use producer's tensix_id
            return (producer_risc_id - 8) % 4;
        }
        if (consumer_risc_id >= 8) {
            // Consumer is Tensix: must use consumer's tensix_id
            return (consumer_risc_id - 8) % 4;
        }
        // Both DM: round-robin across tensix_ids
        return get_dm_tensix_id_for_pair(pair_counter);
    };

    std::vector<std::vector<TileCounterGroup>> tc_groups;  // [producer_idx][tc_slot]
    tc_groups.resize(producer_risc_ids.size());

    // For remapper mode, pre-allocate clientTypes for each consumer
    // Also allocate producer clientTypes (clientL)
    std::vector<uint8_t> consumer_client_types;
    std::vector<uint8_t> producer_client_types;
    ClientTypeAllocator client_type_allocator;

    if (use_remapper) {
        // First allocate producer clientTypes (clientL)
        for (size_t producer_idx = 0; producer_idx < producer_risc_ids.size(); producer_idx++) {
            uint8_t producer_risc_id = producer_risc_ids[producer_idx];
            // Producer clientType: based on producer's risc_id
            uint8_t producer_client_type;
            if (producer_risc_id >= 8) {
                // Tensix producer: use NEO clientType (4-7)
                producer_client_type = 4 + (producer_risc_id - 8);
            } else {
                // DM producer: use DM clientType (0-3), based on risc_id % 4
                producer_client_type = producer_risc_id % 4;
            }
            producer_client_types.push_back(producer_client_type);
            log_debug(
                tt::LogMetal,
                "Remapper: Producer[{}] (risc_id={}) assigned clientL={}",
                producer_idx,
                producer_risc_id,
                producer_client_type);
        }

        // Then allocate consumer clientTypes (clientR)
        // Pass the producer's actual clientL so DM consumers can avoid it (hardware: clientL != clientR).
        for (size_t consumer_idx = 0; consumer_idx < consumer_risc_ids.size(); consumer_idx++) {
            uint8_t consumer_risc_id = consumer_risc_ids[consumer_idx];
            uint8_t client_type =
                client_type_allocator.allocate_for_consumer(producer_client_types[0], consumer_risc_id);
            consumer_client_types.push_back(client_type);

            log_debug(
                tt::LogMetal,
                "Remapper: Consumer[{}] (risc_id={}) assigned clientR={} (tensix_id={})",
                consumer_idx,
                consumer_risc_id,
                client_type,
                ClientTypeAllocator::get_tensix_id(client_type));
        }
    }

    // For each producer, allocate TC groups (one per TC slot)
    uint8_t pair_counter = 0;  // For round-robin tensix_id when both producer and consumer are DM
    for (size_t producer_idx = 0; producer_idx < producer_risc_ids.size(); producer_idx++) {
        tc_groups[producer_idx].resize(num_producer_tcs);

        for (uint8_t tc_slot = 0; tc_slot < num_producer_tcs; tc_slot++) {
            TileCounterGroup& group = tc_groups[producer_idx][tc_slot];

            // BLOCKED reuses the STRIDED TC pairing.
            if (config.cap == dfb::AccessPattern::STRIDED || config.cap == dfb::AccessPattern::BLOCKED) {
                // Which consumer this producer slot pairs with.
                uint8_t consumer_idx =
                    dfb_is_blocked_strided(config)
                        ? static_cast<uint8_t>(tc_slot)
                        : static_cast<uint8_t>(
                              (producer_idx + tc_slot * producer_risc_ids.size()) % consumer_risc_ids.size());
                uint8_t producer_risc_id = producer_risc_ids[producer_idx];
                uint8_t consumer_risc_id = consumer_risc_ids[consumer_idx];
                uint8_t tensix_id = get_tensix_id_for_pair(producer_risc_id, consumer_risc_id, pair_counter++);

                group.producer_tc = tile_counter_allocator_.allocate(core, tensix_id);

                if (use_remapper) {
                    // With remapper: allocate separate consumer TC
                    uint8_t consumer_tensix_id =
                        ClientTypeAllocator::get_tensix_id(consumer_client_types[consumer_idx]);
                    dfb::PackedTileCounter consumer_tc = tile_counter_allocator_.allocate(core, consumer_tensix_id);
                    group.consumer_tcs.push_back(consumer_tc);
                } else {
                    // Without remapper: shared TC
                    group.consumer_tcs.push_back(group.producer_tc);
                }

                log_trace(
                    tt::LogMetal,
                    "Strided: Producer[{}] (risc_id={}) TC[{}] (tensix_id={}) pairs with Consumer[{}] (risc_id={}) "
                    "use_remapper={}",
                    producer_idx,
                    producer_risc_id,
                    tc_slot,
                    tensix_id,
                    consumer_idx,
                    consumer_risc_id,
                    use_remapper);
            } else if (config.cap == dfb::AccessPattern::ALL) {
                if (dm_dm_all) {
                    // DM-DM ALL: allocate one TC per consumer (tc_slot == consumer_idx).
                    // The TC is shared between producer and consumer i -- no remapper needed.
                    uint8_t tensix_id = get_dm_tensix_id_for_pair(pair_counter++);
                    group.producer_tc = tile_counter_allocator_.allocate(core, tensix_id);
                    group.consumer_tcs.push_back(group.producer_tc);  // shared

                    log_trace(
                        tt::LogMetal,
                        "ALL DM-DM: Producer[{}] TC[{}] (tensix_id={}) shared with Consumer[{}]",
                        producer_idx,
                        tc_slot,
                        tensix_id,
                        tc_slot);
                } else {
                    // Tensix-involved ALL: use remapper for 1-to-many
                    uint8_t producer_tensix_id = producer_risc_ids[producer_idx] % 4;
                    group.producer_tc = tile_counter_allocator_.allocate(core, producer_tensix_id);

                    for (size_t consumer_idx = 0; consumer_idx < consumer_risc_ids.size(); consumer_idx++) {
                        uint8_t consumer_tensix_id =
                            ClientTypeAllocator::get_tensix_id(consumer_client_types[consumer_idx]);
                        dfb::PackedTileCounter consumer_tc = tile_counter_allocator_.allocate(core, consumer_tensix_id);
                        group.consumer_tcs.push_back(consumer_tc);
                    }

                    log_trace(
                        tt::LogMetal,
                        "ALL: Producer[{}] TC[{}] (tensix_id={}) maps to {} consumer TCs via Remapper",
                        producer_idx,
                        tc_slot,
                        producer_tensix_id,
                        group.consumer_tcs.size());
                }
            } else {
                TT_FATAL(false, "Unsupported consumer access pattern");
            }
        }
    }

    // Create producer risc_configs and assign TCs from groups
    for (size_t producer_idx = 0; producer_idx < producer_risc_ids.size(); producer_idx++) {
        uint8_t risc_id = producer_risc_ids[producer_idx];

        DFBRiscConfig risc_config;
        risc_config.risc_id = risc_id;
        risc_config.is_producer = true;

        log_debug(tt::LogMetal, "Producer risc {} uses {} TCs", risc_id, num_producer_tcs);

        for (uint8_t tc = 0; tc < num_producer_tcs; tc++) {
            risc_config.config.packed_tile_counter[tc] = tc_groups[producer_idx][tc].producer_tc;
            log_trace(
                tt::LogMetal,
                "\tAssigned TC[{}]: (0x{:x}, 0x{:x})",
                tc,
                (uint32_t)dfb::get_tensix_id(risc_config.config.packed_tile_counter[tc]),
                (uint32_t)dfb::get_counter_id(risc_config.config.packed_tile_counter[tc]));
        }
        risc_config.config.num_tcs_to_rr = num_producer_tcs;
        risc_config.config.broadcast_tc = dm_dm_all;

        if (use_remapper) {
            risc_config.config.producer_client_type = producer_client_types[producer_idx];

            // Build consumer_tcs packed and consumer_ids_mask for this producer
            const TileCounterGroup& group = tc_groups[producer_idx][0];
            uint32_t packed = 0;
            uint8_t consumer_ids_mask = 0;

            if (config.cap == dfb::AccessPattern::ALL) {
                // ALL: 1-to-many, all consumers
                for (size_t i = 0; i < group.consumer_tcs.size() && i < ::dfb::MAX_NUM_TILE_COUNTERS_TO_RR; i++) {
                    packed |= (dfb::get_counter_id(group.consumer_tcs[i]) & 0x1F) << (i * 5);
                    consumer_ids_mask |= (1u << consumer_client_types[i]);
                }
            } else {
                // STRIDED via remapper: 1-to-1 per tc_slot
                for (uint8_t tc = 0; tc < num_producer_tcs; tc++) {
                    uint8_t consumer_idx = (producer_idx + tc * producer_risc_ids.size()) % consumer_risc_ids.size();
                    packed |= (dfb::get_counter_id(tc_groups[producer_idx][tc].consumer_tcs[0]) & 0x1F) << (tc * 5);
                    consumer_ids_mask |= (1u << consumer_client_types[consumer_idx]);
                }
            }
            risc_config.config.consumer_tcs = packed;
            risc_config.config.remapper_consumer_ids_mask = consumer_ids_mask;

            // The ClientR valid mask decides which pool this pair must come from: fan-out needs one
            // of the 16 grouped-capable pairs, a single consumer can use the plentiful 1-to-1 pairs.
            const bool one_to_many = __builtin_popcount(consumer_ids_mask) > 1;
            risc_config.config.remapper_pair_index = remapper_index_allocator_.allocate(core, one_to_many);

            log_debug(
                tt::LogMetal,
                "Producer[{}] remapper: pair_idx={}, clientL={}, consumer_ids_mask=0x{:02x}",
                producer_idx,
                risc_config.config.remapper_pair_index,
                risc_config.config.producer_client_type,
                risc_config.config.remapper_consumer_ids_mask);
        }

        new_hw_risc_configs.push_back(risc_config);
    }

    // Create consumer risc_configs and assign TCs from groups
    for (size_t consumer_idx = 0; consumer_idx < consumer_risc_ids.size(); consumer_idx++) {
        uint8_t risc_id = consumer_risc_ids[consumer_idx];

        DFBRiscConfig risc_config;
        risc_config.risc_id = risc_id;
        risc_config.is_producer = false;

        log_debug(tt::LogMetal, "Consumer risc {} uses {} TCs", risc_id, num_consumer_tcs);

        for (uint8_t tc = 0; tc < num_consumer_tcs; tc++) {
            // BLOCKED reuses the STRIDED TC pairing.
            if (config.cap == dfb::AccessPattern::STRIDED || config.cap == dfb::AccessPattern::BLOCKED) {
                uint8_t producer_idx;
                uint8_t producer_tc_slot;

                if (dfb_is_blocked_strided(config)) {
                    producer_idx = tc;
                    producer_tc_slot = consumer_idx;
                } else if (producer_risc_ids.size() > consumer_risc_ids.size()) {
                    producer_idx = consumer_idx + tc * consumer_risc_ids.size();
                    producer_tc_slot = 0;
                } else if (consumer_risc_ids.size() > producer_risc_ids.size()) {
                    producer_idx = consumer_idx % producer_risc_ids.size();
                    producer_tc_slot = consumer_idx / producer_risc_ids.size();
                } else {
                    producer_idx = consumer_idx;
                    producer_tc_slot = tc;
                }

                if (use_remapper) {
                    // With remapper: consumer uses its own TC
                    risc_config.config.packed_tile_counter[tc] =
                        tc_groups[producer_idx][producer_tc_slot].consumer_tcs[0];
                } else {
                    // Without remapper: shared TC with producer
                    risc_config.config.packed_tile_counter[tc] = tc_groups[producer_idx][producer_tc_slot].producer_tc;
                }
            } else if (config.cap == dfb::AccessPattern::ALL) {
                if (dm_dm_all) {
                    // DM-DM ALL: consumer[consumer_idx] TC[tc] = shared TC from producer[tc][consumer_idx].
                    // tc iterates over num_consumer_tcs = num_producers.
                    uint8_t producer_idx = tc;
                    risc_config.config.packed_tile_counter[tc] = tc_groups[producer_idx][consumer_idx].consumer_tcs[0];
                } else {
                    // Tensix-involved ALL: consumer gets its remapper-translated TC
                    uint8_t producer_idx = tc;
                    uint8_t producer_tc_slot = 0;
                    risc_config.config.packed_tile_counter[tc] =
                        tc_groups[producer_idx][producer_tc_slot].consumer_tcs[consumer_idx];
                }
            } else {
                TT_FATAL(false, "Unsupported consumer access pattern");
            }
            log_trace(
                tt::LogMetal,
                "\tAssigned TC[{}]: (0x{:x}, 0x{:x})",
                tc,
                (uint32_t)dfb::get_tensix_id(risc_config.config.packed_tile_counter[tc]),
                (uint32_t)dfb::get_counter_id(risc_config.config.packed_tile_counter[tc]));
        }
        risc_config.config.num_tcs_to_rr = num_consumer_tcs;

        new_hw_risc_configs.push_back(risc_config);
    }

    // Allocate transaction IDs and compute ISR descriptor fields when implicit sync is enabled.
    // Only done on the first core processed for this DFB because txn IDs are core-invariant.
    // Producer and consumer sides are checked independently — the underlying hardware mechanism
    // is per-side (separate IE_1/IE_2 masks driving separate ISR handlers).
    if (dfb->groups.empty()) {
        if (dfb_side_uses_txn_ids(config, /*is_producer=*/true)) {
            const uint32_t producer_block_size = dfb_effective_block_entries(*dfb, /*is_producer=*/true);
            const bool producer_credits_split = dfb_dm_side_credits_split(*dfb, /*is_producer=*/true);
            const uint32_t producer_counter_share = dfb_dm_side_counter_share(*dfb, /*is_producer=*/true);
            uint8_t num_prod_txn_ids = compute_optimal_txn_id_count(
                config.num_entries,
                config.num_producers,
                num_producer_tcs,
                /*consumes_all=*/false,
                producer_block_size,
                producer_credits_split,
                producer_counter_share,
                dfb_packets_per_txn(*dfb, /*is_producer=*/true));
            auto producer_txn_ids = txn_id_allocator_.allocate(num_prod_txn_ids);
            dfb->producer_txn_descriptor = compute_txn_descriptor(
                config.num_entries,
                config.num_producers,
                config.num_consumers,
                /*is_producer=*/true,
                producer_txn_ids,
                num_producer_tcs,
                config.pap,
                producer_block_size,
                producer_credits_split,
                producer_counter_share,
                dfb_packets_per_txn(*dfb, /*is_producer=*/true));
            log_debug(
                tt::LogMetal,
                "DFB {} implicit sync: producer txn_ids=[{}] threshold={} per_txn={} per_tc={}",
                dfb->id,
                fmt::join(producer_txn_ids, ","),
                dfb->producer_txn_descriptor.num_entries_to_process_threshold,
                dfb->producer_txn_descriptor.num_entries_per_txn_id,
                dfb->producer_txn_descriptor.num_entries_per_txn_id_per_tc);
        }

        if (dfb_side_uses_txn_ids(config, /*is_producer=*/false)) {
            const bool consumes_all = (config.cap == ::dfb::AccessPattern::ALL);
            const uint32_t consumer_block_size = dfb_effective_block_entries(*dfb, /*is_producer=*/false);
            const bool consumer_credits_split = dfb_dm_side_credits_split(*dfb, /*is_producer=*/false);
            const uint32_t consumer_counter_share = dfb_dm_side_counter_share(*dfb, /*is_producer=*/false);
            uint8_t num_cons_txn_ids = compute_optimal_txn_id_count(
                config.num_entries,
                config.num_consumers,
                num_consumer_tcs,
                /*consumes_all=*/consumes_all,
                consumer_block_size,
                consumer_credits_split,
                consumer_counter_share,
                dfb_packets_per_txn(*dfb, /*is_producer=*/false));
            auto consumer_txn_ids = txn_id_allocator_.allocate(num_cons_txn_ids);
            dfb->consumer_txn_descriptor = compute_txn_descriptor(
                config.num_entries,
                config.num_producers,
                config.num_consumers,
                /*is_producer=*/false,
                consumer_txn_ids,
                num_consumer_tcs,
                config.cap,
                consumer_block_size,
                consumer_credits_split,
                consumer_counter_share,
                dfb_packets_per_txn(*dfb, /*is_producer=*/false));
            log_debug(
                tt::LogMetal,
                "DFB {} implicit sync: consumer txn_ids=[{}] threshold={} per_txn={} per_tc={}",
                dfb->id,
                fmt::join(consumer_txn_ids, ","),
                dfb->consumer_txn_descriptor.num_entries_to_process_threshold,
                dfb->consumer_txn_descriptor.num_entries_per_txn_id,
                dfb->consumer_txn_descriptor.num_entries_per_txn_id_per_tc);
        }
    }

    dfb->use_remapper = use_remapper;
    dfb->remapper_programmer = use_remapper ? RemapperProgrammer::DM1 : RemapperProgrammer::NONE;
    log_debug(
        tt::LogMetal, "DFB {} finalized risc_mask: 0x{:x} use_remapper: {}", dfb->id, dfb->risc_mask, use_remapper);

    bin_into_group();
}

void ProgramImpl::invalidate_dataflow_buffer_allocation() {
    // Scratchpads stack on the DFB allocators, so a DFB re-layout invalidates their addresses too.
    // Clear the guard unconditionally (even on the early-return path) so allocate_scratchpads re-runs.
    this->scratchpads_allocated_ = false;
    this->compile_and_allocate_needed_ = true;
    if (this->local_dataflow_buffer_allocation_needed_) {
        return;
    }
    invalidate_ephemeral_allocation_metadata(this->dfb_allocation_metadata_);
    this->local_dataflow_buffer_allocation_needed_ = true;
}

// Same as allocate_circular_buffers
void ProgramImpl::allocate_dataflow_buffers(const IDevice* device) {
    if (not this->local_dataflow_buffer_allocation_needed_) {
        return;
    }

    for (auto& dfb : this->dataflow_buffers_) {
        // Alias secondaries share the primary's L1 address; skip allocation here
        // and propagate the address inline after the primary is processed below.
        if (dfb->alias_primary_id.has_value()) {
            continue;
        }

        uint32_t alloc_addr;
        if (dfb->borrows_memory()) {
            // Use the address latched by set_borrowed_memory_base_addr()
            alloc_addr = dfb->borrowed_addr_;
        } else {
            const uint64_t computed_addr = allocate_dfb(
                this->dfb_allocation_metadata_,
                dfb->allocation_core_ranges(),
                dfb->total_size(),
                device->allocator()->get_alignment(BufferType::DRAM));
            alloc_addr = static_cast<uint32_t>(computed_addr);
        }
        dfb->set_configured_address(alloc_addr);

        // Propagate this primary's address to all alias secondaries immediately,
        // so they share the same L1 region without an additional allocator call.
        for (uint32_t sec_id : dfb->alias_secondary_ids) {
            this->dataflow_buffers_[sec_id]->set_configured_address(alloc_addr);
        }
    }
    this->local_dataflow_buffer_allocation_needed_ = false;
}

// Same as validate_circular_buffer_region
void ProgramImpl::validate_dataflow_buffer_region(const IDevice* device) {
    std::optional<DeviceAddr> lowest_address =
        device->lowest_occupied_compute_l1_address(this->determine_sub_device_ids(device));
    uint32_t max_l1_size = device->l1_size_per_core();

    for (const auto& dfb_allocator : this->dfb_allocation_metadata_.regions) {
        if (dfb_allocator.l1_regions.empty()) {
            continue;
        }
        uint64_t dfb_region_end = dfb_allocator.l1_regions.back().second;
        if (dfb_region_end > max_l1_size) {
            TT_THROW(
                "Statically allocated dataflow buffers on core range {} grow to {} B which is beyond max L1 size of {} "
                "B",
                dfb_allocator.core_range.str(),
                dfb_region_end,
                max_l1_size);
        }
        if (lowest_address.has_value() and lowest_address.value() < dfb_region_end) {
            TT_THROW(
                "Statically allocated dataflow buffers in program {} clash with L1 buffers on core range {}. L1 buffer "
                "allocated at {} and static dataflow buffer region ends at {}",
                this->id,
                dfb_allocator.core_range.str(),
                lowest_address.value(),
                dfb_region_end);
        }
    }
}

const std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>>&
ProgramImpl::dataflow_buffers() const {
    return dataflow_buffers_;
}

std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl> ProgramImpl::get_dataflow_buffer(
    uint32_t dfb_id) const {
    const auto it = this->dataflow_buffer_by_id_.find(dfb_id);
    TT_FATAL(
        it != this->dataflow_buffer_by_id_.end(),
        "No dataflow buffer with id {} exists in Program {}",
        dfb_id,
        this->id);
    return it->second;
}

void ProgramImpl::apply_dfb_size_overrides(const std::vector<DfbSizeOverride>& overrides) {
    if (overrides.empty()) {
        return;
    }

    std::unordered_map<uint32_t, uint64_t> new_total_by_id;
    new_total_by_id.reserve(overrides.size());
    for (const auto& o : overrides) {
        auto dfb = get_dataflow_buffer(o.dfb_id);
        uint32_t es = o.entry_size.value_or(dfb->config.entry_size);
        uint32_t ne = o.num_entries.value_or(dfb->config.num_entries);
        new_total_by_id[o.dfb_id] = static_cast<uint64_t>(es) * ne;
    }

    for (const auto& o : overrides) {
        auto dfb = get_dataflow_buffer(o.dfb_id);
        bool is_aliased = dfb->alias_primary_id.has_value() || !dfb->alias_secondary_ids.empty();
        if (!is_aliased) {
            continue;
        }
        if (new_total_by_id.at(o.dfb_id) == dfb->total_size()) {
            continue;
        }
        uint32_t primary_id = dfb->alias_primary_id.value_or(o.dfb_id);
        auto primary = get_dataflow_buffer(primary_id);
        std::vector<uint32_t> group;
        group.reserve(primary->alias_secondary_ids.size() + 1);
        group.push_back(primary_id);
        group.insert(group.end(), primary->alias_secondary_ids.begin(), primary->alias_secondary_ids.end());

        std::optional<uint64_t> agreed_total;
        for (uint32_t member_id : group) {
            auto it = new_total_by_id.find(member_id);
            TT_FATAL(
                it != new_total_by_id.end(),
                "Aliased DFB {} was not overridden in alias group with "
                "primary DFB {}. Aliased DFBs must have the same total size (entry_size * num_entries): when "
                "one member is resized, every member of the group must be overridden to the same new total size "
                "in one Program::set_program_run_args call.",
                member_id,
                primary_id);
            if (!agreed_total.has_value()) {
                agreed_total = it->second;
            }
            TT_FATAL(
                it->second == agreed_total.value(),
                "Aliased DFBs in the alias group (primary DFB {}) have different total sizes ({} vs {} bytes) "
                "after the requested override. Aliased DFBs must have the same total size (entry_size * "
                "num_entries): every member of the group must be overridden to the same new total size in one "
                "Program::set_program_run_args call.",
                primary_id,
                agreed_total.value(),
                it->second);
        }
    }

    // update_size writes the new size before the checks that can reject it. Keep what each DFB held, so that a
    // rejected override leaves every DFB as it was, including the ones this call already resized.
    struct PreviousSize {
        std::shared_ptr<experimental::dfb::detail::DataflowBufferImpl> dfb;
        uint32_t entry_size;
        uint32_t num_entries;
        uint16_t capacity;
        uint32_t stride_in_entries;
        dfb_txn_id_descriptor_t producer_txn_descriptor;
        dfb_txn_id_descriptor_t consumer_txn_descriptor;
        uint8_t block_banks;
        bool producer_entry_transfers;
        bool consumer_entry_transfers;
    };
    std::vector<PreviousSize> previous;
    previous.reserve(overrides.size());

    try {
        for (const auto& o : overrides) {
            auto dfb = get_dataflow_buffer(o.dfb_id);
            previous.push_back(
                {dfb,
                 dfb->config.entry_size,
                 dfb->config.num_entries,
                 dfb->capacity,
                 dfb->stride_in_entries,
                 dfb->producer_txn_descriptor,
                 dfb->consumer_txn_descriptor,
                 dfb->block_banks,
                 dfb->producer_entry_transfers,
                 dfb->consumer_entry_transfers});
            if (dfb->configs_finalized) {
                // The block layout depends on entry_size: choose it for the new size before update_size checks the
                // size and recomputes the txn descriptors with it.
                dfb_choose_block_layout(
                    kernels_,
                    *this,
                    *dfb,
                    dfb_num_dram_banks(context_id_),
                    o.entry_size.value_or(dfb->config.entry_size));
            }
            dfb->update_size(o.entry_size, o.num_entries);
        }
    } catch (...) {
        // Newest first, so a DFB overridden twice ends with its oldest values.
        for (auto it = previous.rbegin(); it != previous.rend(); ++it) {
            auto& dfb = *it->dfb;
            dfb.config.entry_size = it->entry_size;
            dfb.config.num_entries = it->num_entries;
            dfb.capacity = it->capacity;
            dfb.stride_in_entries = it->stride_in_entries;
            dfb.producer_txn_descriptor = it->producer_txn_descriptor;
            dfb.consumer_txn_descriptor = it->consumer_txn_descriptor;
            dfb.block_banks = it->block_banks;
            dfb.producer_entry_transfers = it->producer_entry_transfers;
            dfb.consumer_entry_transfers = it->consumer_entry_transfers;
        }
        throw;
    }

    invalidate_dataflow_buffer_allocation();
}

std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>>
ProgramImpl::dataflow_buffers_on_core(const CoreCoord& core) const {
    std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>> dfbs_on_core;
    dfbs_on_core.reserve(dataflow_buffers_.size());
    for (const auto& dfb : dataflow_buffers_) {
        if (dfb->core_ranges.intersects(core)) {
            dfbs_on_core.push_back(dfb);
        }
    }
    return dfbs_on_core;
}

std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>>
ProgramImpl::dataflow_buffers_on_corerange(const CoreRange& cr) const {
    std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>> dfbs_on_core;
    dfbs_on_core.reserve(dataflow_buffers_.size());
    for (const auto& dfb : dataflow_buffers_) {
        if (dfb->core_ranges.intersects(cr)) {
            dfbs_on_core.push_back(dfb);
        }
    }
    return dfbs_on_core;
}

std::vector<CoreRange> ProgramImpl::dataflow_buffers_unique_coreranges() const {
    std::vector<CoreRange> core_ranges;
    size_t max_core_ranges = 0;
    for (const auto& dfb : dataflow_buffers_) {
        max_core_ranges += dfb->core_ranges.ranges().size();
    }
    core_ranges.reserve(max_core_ranges);

    for (const auto& dfb : dataflow_buffers_) {
        for (const CoreRange& core_range : dfb->core_ranges.ranges()) {
            if (std::find(core_ranges.begin(), core_ranges.end(), core_range) == core_ranges.end()) {
                core_ranges.push_back(core_range);
            }
        }
    }

    // Fast path: if no ranges overlap, return as-is.
    bool has_overlap = false;
    for (size_t i = 0; i < core_ranges.size() && !has_overlap; ++i) {
        for (size_t j = i + 1; j < core_ranges.size(); ++j) {
            if (core_ranges[i].intersects(core_ranges[j])) {
                has_overlap = true;
                break;
            }
        }
    }
    if (!has_overlap) {
        return core_ranges;
    }

    // Make ranges non-overlapping so each core is targeted by exactly one multicast
    // during DFB config dispatch.  Same A\B / A∩B / B\A splitting as CBs.
    std::vector<CoreRange> result = std::move(core_ranges);
    size_t i = 0;
    while (i < result.size()) {
        size_t j = i + 1;
        for (; j < result.size(); ++j) {
            if (result[i].intersects(result[j])) {
                break;
            }
        }
        if (j == result.size()) {
            ++i;
            continue;
        }
        CoreRangeSet a_set(result[i]), b_set(result[j]);
        result.erase(result.begin() + j);
        result.erase(result.begin() + i);
        auto a_only = a_set.subtract(b_set);
        auto b_only = b_set.subtract(a_set);
        auto common = a_set.intersection(b_set);
        result.insert(result.end(), a_only.ranges().begin(), a_only.ranges().end());
        result.insert(result.end(), b_only.ranges().begin(), b_only.ranges().end());
        result.insert(result.end(), common.ranges().begin(), common.ranges().end());
        i = 0;
    }
    return result;
}

// A ring is bank-major only if it has a BLOCKED side, so a Quasar compute kernel whose cores hold no such DFB is built
// without the block lookup to save space.
void ProgramImpl::set_dfb_page_order_define(const std::shared_ptr<Kernel>& kernel) const {
    if (dynamic_cast<experimental::quasar::QuasarComputeKernel*>(kernel.get()) == nullptr) {
        return;
    }
    for (const auto& logical_cr : kernel->logical_coreranges()) {
        for (const auto& dfb : this->dataflow_buffers_on_corerange(logical_cr)) {
            if (dfb->config.pap == AccessPattern::BLOCKED || dfb->config.cap == AccessPattern::BLOCKED) {
                return;
            }
        }
    }
    kernel->add_defines({{DFB_PAGE_ORDER_ONLY_DEFINE, "1"}});
}

void ProgramImpl::set_dfb_data_fmt_and_tile(const std::vector<CoreRange>& crs, JitBuildOptions& build_options) const {
    TTZoneScopedD(PROGRAM);
    // Match detail::ProgramImpl::set_cb_data_fmt_and_tile: DFB device slots map to CBIndex slots for HLK unpack/pack.
    for (const auto& logical_cr : crs) {
        const auto& dfbs_on_core = this->dataflow_buffers_on_corerange(logical_cr);
        for (const auto& dfb : dfbs_on_core) {
            const CBIndex cb_index = static_cast<CBIndex>(dfb->device_slot);
            const DataFormat data_format = dfb->config.data_format;
            // Populate this DFB's CB-indexed JIT metadata only when a format was specified.
            // A format-less DFB has no compute consumer, so its JIT slot is intentionally left
            // at the defaults instead of deriving a tile size from DataFormat::Invalid.
            if (data_format == DataFormat::Invalid) {
                continue;
            }
            build_options.set_cb_data_fmt_and_tile(cb_index, data_format, dfb->config.tile);
        }
    }
}

}  // namespace tt::tt_metal::detail
