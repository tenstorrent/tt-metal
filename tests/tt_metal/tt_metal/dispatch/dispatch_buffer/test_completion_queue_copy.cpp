// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Copies buffer pages out of a completion queue in host memory whose data arrives one transfer page at a time.

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <tt-metalium/memory/buffer/buffer_page_mapping.hpp>

#include "impl/buffers/dispatch.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/dispatch/cq_backing.hpp"
#include "impl/dispatch/dispatch_settings.hpp"
#include "impl/dispatch/host_cq.hpp"
#include "impl/dispatch/kernels/cq_commands.hpp"

namespace tt::tt_metal {
namespace {

constexpr uint32_t kTransferPageSize = DispatchSettings::TRANSFER_PAGE_SIZE;
constexpr uint32_t kIssueQueueSize = kTransferPageSize;

class OnePageAtATimeCqBacking final : public CqBacking {
public:
    OnePageAtATimeCqBacking(MetalContext& ctx, std::vector<uint8_t> completion_data) :
        CqBacking(MetalEnvAccessor(ctx.get_env()).impl(), ctx, /*device_id=*/0),
        completion_data_(std::move(completion_data)) {}

    uint32_t completion_queue_wait_front(
        uint8_t, const SystemMemoryCQInterface& cq_interface, std::atomic<bool>&) const override {
        return cq_interface.completion_fifo_rd_ptr + (kTransferPageSize >> 4);
    }

    void read_cq_memory(void* dst, uint32_t size_B, uint32_t cq_addr) const override {
        const uint32_t offset = cq_addr - kIssueQueueSize;
        ASSERT_LE(offset + size_B, completion_data_.size());
        std::memcpy(dst, completion_data_.data() + offset, size_B);
    }

    std::vector<SystemMemoryCQInterface> make_cq_interfaces(uint8_t) const override { return {}; }
    void write_cq_memory(ChipId, uint16_t, const void*, uint32_t, uint32_t) const override {}
    uint32_t read_host_cq_word(uint8_t, uint32_t, bool) const override { return 0; }
    void copy_to_issue_queue(void*, const void*, uint32_t) const override {}
    void issue_queue_pushed(uint8_t, uint32_t, uint32_t, uint32_t) override {}
    void sync_completion_queue(uint8_t, const SystemMemoryCQInterface&) const override {}
    void send_completion_queue_read_ptr(uint8_t, uint32_t) const override {}
    void fetch_queue_reserve_back(uint8_t) override {}
    void fetch_queue_write(uint32_t, uint8_t, bool) override {}

private:
    std::vector<uint8_t> completion_data_;
};

// Puts one page per entry of host_page_ids in the completion queue, in order and padded to padded_page_size, and
// checks that the copy leaves each page where its host page belongs. An empty entry is a page of shard padding.
void test_copy(
    uint32_t page_size,
    uint32_t padded_page_size,
    const std::vector<std::optional<uint32_t>>& host_page_ids,
    bool sharded) {
    const uint32_t num_device_pages = host_page_ids.size();
    std::vector<uint8_t> completion_data(
        sizeof(CQDispatchCmd) + static_cast<size_t>(num_device_pages) * padded_page_size, 0xEE);
    std::vector<uint8_t> expected(static_cast<size_t>(num_device_pages) * page_size, 0);
    BufferCorePageMapping core_page_mapping{.num_pages = num_device_pages};
    for (uint32_t device_page = 0; device_page < num_device_pages; device_page++) {
        if (!host_page_ids[device_page].has_value()) {
            continue;
        }
        const uint32_t host_page = *host_page_ids[device_page];
        core_page_mapping.host_ranges.push_back(
            {.device_page_offset = device_page, .host_page_start = host_page, .num_pages = 1});
        uint8_t* device_data = completion_data.data() + sizeof(CQDispatchCmd) + (device_page * padded_page_size);
        for (uint32_t i = 0; i < page_size; i++) {
            device_data[i] = static_cast<uint8_t>((i % 199) + (31 * device_page));
        }
        std::memcpy(expected.data() + (host_page * page_size), device_data, page_size);
    }

    const uint32_t completion_queue_size =
        ((completion_data.size() / kTransferPageSize) + 2) * kTransferPageSize;  // The copy never wraps.
    OnePageAtATimeCqBacking backing(MetalContext::instance(), std::move(completion_data));
    HostCq cq(
        backing,
        /*cq_id=*/0,
        SystemMemoryCQInterface(/*cq_id=*/0, /*region_offset=*/0, kIssueQueueSize, completion_queue_size));

    std::vector<uint8_t> result(expected.size(), 0);
    std::atomic<bool> exit_condition = false;
    const ReadBufferDescriptor descriptor(
        page_size,
        padded_page_size,
        result.data(),
        /*dst_offset=*/0,
        num_device_pages,
        sharded ? std::make_shared<const BufferPageMapping>() : nullptr,
        sharded ? &core_page_mapping : nullptr);
    buffer_dispatch::copy_completion_queue_data_into_user_space(descriptor, cq, exit_condition);

    for (uint32_t host_page = 0; host_page < num_device_pages; host_page++) {
        EXPECT_EQ(
            std::memcmp(result.data() + (host_page * page_size), expected.data() + (host_page * page_size), page_size),
            0)
            << "host page " << host_page;
    }
}

// After the 16 B command header, each 8168 B page ends 8 B before a transfer page boundary, so the boundary splits its
// 24 B of padding.
constexpr uint32_t kPageSize = 8168;
constexpr uint32_t kPaddedPageSize = 8192;

TEST(CompletionQueueCopyTest, CPU_InterleavedPagePaddingSplitAcrossReads) {
    test_copy(kPageSize, kPaddedPageSize, {0, 1, 2, 3}, /*sharded=*/false);
}

TEST(CompletionQueueCopyTest, CPU_ShardedPagePaddingSplitAcrossReads) {
    test_copy(kPageSize, kPaddedPageSize, {0, 1, 2, 3}, /*sharded=*/true);
    test_copy(kPageSize, kPaddedPageSize, {2, 0, std::nullopt, 1}, /*sharded=*/true);
}

}  // namespace
}  // namespace tt::tt_metal
