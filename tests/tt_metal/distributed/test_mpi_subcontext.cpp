// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MPI sub-context bring-up: dual fabric modes + intra-context DistributedContext + inter-context MPI_COMM_WORLD.
// Dispatch mirrors models/demos/deepseek_v3_b1/docs/example_dual_rankbindings_one_psd.md (PrefillDecodeDisaggregated).
//
// Launch example (from repo root). Use a block comment so shell `\` continuations do not trip -Wcomment on `//`
// lines (GCC treats backslash-newline inside `//` as a multi-line // comment).
/*
 *   tt-run --mock-cluster-rank-binding \
 *     tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_6u_cluster_desc/mock_galaxy_quad_2x4_four_rank_cluster_desc_mapping.yaml
 * \
 *     --rank-bindings-mapping \
 *     tests/tt_metal/distributed/config/mock_galaxy_single_host_subcontext_rank_bindings_mapping.yaml \
 *     --mpi-args "--allow-run-as-root --oversubscribe" \
 *     ./build/test/tt_metal/distributed/distributed_unit_tests \
 *     --gtest_filter="MpiSubContext.*"
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/experimental/distributed_context.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/experimental/mesh_device_ownership.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <llrt/tt_cluster.hpp>
#include "impl/context/metal_context.hpp"
#include <tt-logger/tt-logger.hpp>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <tt_stl/span.hpp>

namespace tt::tt_metal::distributed {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

namespace {

struct SubcontextLocalBinding {
    multihost::SubcontextId subcontext_id;
    multihost::Rank local_rank;
};

constexpr std::size_t kQuad2x4KvSize = 128;
constexpr int kTagPrefillIntra = 10;
constexpr int kTagInterKv = 20;
constexpr int kTagDecodeIntra = 30;

ttsl::Span<std::byte> as_byte_span(std::vector<float>& v) {
    return {reinterpret_cast<std::byte*>(v.data()), v.size() * sizeof(float)};
}

const multihost::SubcontextId kPrefillSubctx{0};
const multihost::SubcontextId kDecodeSubctx{1};

void run_prefill_quad2x4_mock_galaxy() {
    using multihost::Rank;
    using multihost::Tag;

    MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_1D, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    MetalContext::instance().initialize_fabric_config();

    // TODO (https://github.com/tenstorrent/tt-metal/issues/42994): full_world_distributed_context() is misleading —
    // returns the sub-context, not the full world. Rename or remove.
    const auto& ctx = MetalContext::instance().full_world_distributed_context();
    auto world = multihost::DistributedContext::get_world_context();
    const int local_rank = static_cast<int>(*ctx.rank());

    std::vector<float> kv_cache(kQuad2x4KvSize, 0.0f);

    if (local_rank == 0) {
        // Prefill rank 0: generate KV data and send to prefill rank 1 (intra-context).
        for (std::size_t i = 0; i < kQuad2x4KvSize; i++) {
            kv_cache[i] = static_cast<float>(i) * 0.01f;
        }
        ctx.send(as_byte_span(kv_cache), Rank{1}, Tag{kTagPrefillIntra});
    } else {
        // Prefill rank 1: receive KV data from prefill rank 0 (intra-context).
        ctx.recv(as_byte_span(kv_cache), Rank{0}, Tag{kTagPrefillIntra});

        // Verify the intra-context transfer produced the expected data.
        for (std::size_t i = 0; i < kQuad2x4KvSize; i++) {
            float expected = static_cast<float>(i) * 0.01f;
            EXPECT_NEAR(kv_cache[i], expected, 1e-5f) << "Prefill intra-ctx mismatch at index " << i;
        }

        // Translate decode sub-context local rank 0 to a world rank via the API.
        const auto decode_rank0_world = world->local_to_world_rank(kDecodeSubctx, Rank{0});

        // Inter-context send to decode sub-context rank 0 via the world context.
        world->send(as_byte_span(kv_cache), decode_rank0_world, Tag{kTagInterKv});
    }
}

void run_decode_quad2x4_mock_galaxy() {
    using multihost::Rank;
    using multihost::Tag;

    MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    MetalContext::instance().initialize_fabric_config();

    // TODO (https://github.com/tenstorrent/tt-metal/issues/42994): full_world_distributed_context() is misleading —
    // returns the sub-context, not the full world. Rename or remove.
    const auto& ctx = MetalContext::instance().full_world_distributed_context();
    auto world = multihost::DistributedContext::get_world_context();
    const int local_rank = static_cast<int>(*ctx.rank());

    std::vector<float> kv_cache(kQuad2x4KvSize, 0.0f);

    if (local_rank == 0) {
        // Translate prefill sub-context local rank 1 to a world rank via the API.
        const auto prefill_rank1_world = world->local_to_world_rank(kPrefillSubctx, Rank{1});

        // Inter-context recv from prefill sub-context rank 1 via the world context.
        world->recv(as_byte_span(kv_cache), prefill_rank1_world, Tag{kTagInterKv});

        // Verify the inter-context transfer produced the expected data.
        for (std::size_t i = 0; i < kQuad2x4KvSize; i++) {
            float expected = static_cast<float>(i) * 0.01f;
            EXPECT_NEAR(kv_cache[i], expected, 1e-5f) << "Decode inter-ctx recv mismatch at index " << i;
        }

        // Add 1.0 and forward to decode rank 1 (intra-context).
        for (auto& v : kv_cache) {
            v += 1.0f;
        }
        ctx.send(as_byte_span(kv_cache), Rank{1}, Tag{kTagDecodeIntra});
    } else {
        // Decode rank 1: receive from decode rank 0 (intra-context).
        ctx.recv(as_byte_span(kv_cache), Rank{0}, Tag{kTagDecodeIntra});

        // Verify the full pipeline: original value + 1.0f.
        for (std::size_t i = 0; i < kQuad2x4KvSize; i++) {
            float expected = static_cast<float>(i) * 0.01f + 1.0f;
            EXPECT_NEAR(kv_cache[i], expected, 1e-5f) << "Decode intra-ctx mismatch at index " << i;
        }
    }
}

SubcontextLocalBinding world_rank_to_subcontext_local(
    const multihost::DistributedContext& world, multihost::Rank world_rank) {
    const int wr = *world_rank;
    int prefix = 0;
    for (int i = 0; i < world.subcontext_count(); ++i) {
        const int sz = *world.subcontext_size(multihost::SubcontextId{i});
        if (wr >= prefix && wr < prefix + sz) {
            return SubcontextLocalBinding{multihost::SubcontextId{i}, multihost::Rank{wr - prefix}};
        }
        prefix += sz;
    }
    ADD_FAILURE() << "world rank " << wr << " not in layout";
    return SubcontextLocalBinding{multihost::SubcontextId{0}, multihost::Rank{0}};
}

}  // namespace

// Verifies that in a split launch (4 MPI ranks, 2 sub-contexts of 2 ranks each):
//  - get_current_world() returns the split subcommunicator with size 2 and rank in {0,1}
//  - get_world_context() returns the full MPI_COMM_WORLD with size 4 and rank in {0,1,2,3}
//  - subcontext_id() is set and matches the TT_RUN_SUBCONTEXT_ID env
//  - subcontext_count() == 2
//  - subcontext_sizes() == {2, 2}, and subcontext_size(i) matches for each i
//  - local_to_world_rank round-trips correctly against MPI_Comm_rank(MPI_COMM_WORLD)
//  - get_distributed_context_ptr() agrees with get_current_world()
//  - calling get_world_context() twice returns the same handle
TEST(MpiSubContext, CurrentWorldIsSplitSubcommunicator) {
    const auto& rtoptions = MetalContext::instance().rtoptions();
    const auto& cluster = MetalContext::instance().get_cluster();
    if (!rtoptions.has_mock_cluster_desc() && !cluster.is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test runs on mock cluster or UBB Galaxy");
        GTEST_SKIP();
    }

    const char* sub_env = std::getenv("TT_RUN_SUBCONTEXT_ID");
    if (sub_env == nullptr || sub_env[0] == '\0') {
        log_info(
            tt::LogTest,
            "Requires TT_RUN_SUBCONTEXT_ID (launch with tt-run --rank-bindings-mapping "
            "mock_galaxy_single_host_subcontext_rank_bindings_mapping.yaml)");
        GTEST_SKIP();
    }

    auto& metal = MetalContext::instance();

    // --- get_current_world() is the split subcommunicator ---
    // TODO (https://github.com/tenstorrent/tt-metal/issues/42994): full_world_distributed_context() is a misleading
    // name — it actually returns the *sub-context* communicator (post MPI_Comm_split), NOT the full MPI_COMM_WORLD.
    // Rename or remove in favor of get_current_world() / get_distributed_context_ptr().
    const auto& current = metal.full_world_distributed_context();

    // Each sub-context has 2 ranks, so local rank must be 0 or 1.
    EXPECT_GE(*current.rank(), 0);
    EXPECT_LE(*current.rank(), 1);
    // Sub-context size is 2.
    EXPECT_EQ(*current.size(), 2);

    // --- get_world_context() is the unsplit MPI_COMM_WORLD ---
    auto job_world = multihost::DistributedContext::get_world_context();
    ASSERT_NE(job_world, nullptr);

    // World size must be 4 (2 sub-contexts * 2 ranks each).
    EXPECT_EQ(*job_world->size(), 4);
    // World rank must be in {0,1,2,3}.
    EXPECT_GE(*job_world->rank(), 0);
    EXPECT_LE(*job_world->rank(), 3);

    // Cross-check against raw MPI.
    int mpi_rank = 0;
    int mpi_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    EXPECT_EQ(*job_world->size(), mpi_size);
    EXPECT_EQ(*job_world->rank(), mpi_rank);

    // The split subcommunicator must be strictly smaller than the world.
    EXPECT_LT(*current.size(), *job_world->size());

    // --- get_distributed_context_ptr() agrees with full_world_distributed_context() ---
    auto ctx_ptr = metal.get_distributed_context_ptr();
    ASSERT_NE(ctx_ptr, nullptr);
    EXPECT_EQ(*ctx_ptr->size(), *current.size());
    EXPECT_EQ(*ctx_ptr->rank(), *current.rank());

    // --- subcontext_id(): must be present and either 0 or 1 ---
    ASSERT_TRUE(job_world->subcontext_id().has_value());
    const auto this_sub = *job_world->subcontext_id();
    EXPECT_GE(*this_sub, 0);
    EXPECT_LE(*this_sub, 1);

    // --- subcontext_count(): exactly 2 sub-contexts ---
    EXPECT_EQ(job_world->subcontext_count(), 2);

    // --- subcontext_sizes(): both sub-contexts have 2 ranks ---
    auto sizes_span = job_world->subcontext_sizes();
    ASSERT_EQ(sizes_span.size(), 2u);
    EXPECT_EQ(sizes_span[0], 2);
    EXPECT_EQ(sizes_span[1], 2);

    // subcontext_size(i) must agree with subcontext_sizes()[i].
    for (int i = 0; i < job_world->subcontext_count(); ++i) {
        EXPECT_EQ(*job_world->subcontext_size(multihost::SubcontextId{i}), sizes_span[i]);
    }

    // This process's sub-context size must equal the current subcommunicator size.
    EXPECT_EQ(sizes_span[*this_sub], *current.size());

    // Sum of all sub-context sizes must equal world size.
    int total_from_sizes = 0;
    for (int i = 0; i < job_world->subcontext_count(); ++i) {
        total_from_sizes += *job_world->subcontext_size(multihost::SubcontextId{i});
    }
    EXPECT_EQ(total_from_sizes, *job_world->size());

    // --- local_to_world_rank: translating this process's local rank must produce its MPI world rank ---
    const int local = static_cast<int>(*current.rank());
    const auto world_rank = job_world->local_to_world_rank(this_sub, multihost::Rank{local});
    EXPECT_EQ(*world_rank, mpi_rank);

    // Round-trip: world rank -> (subcontext_id, local_rank) must return to where we started.
    const auto back = world_rank_to_subcontext_local(*job_world, world_rank);
    EXPECT_EQ(*back.subcontext_id, *this_sub);
    EXPECT_EQ(*back.local_rank, local);

    // --- get_world_context() called again returns a consistent handle ---
    auto static_job = multihost::DistributedContext::get_world_context();
    ASSERT_NE(static_job, nullptr);
    EXPECT_EQ(*static_job->size(), *job_world->size());
    EXPECT_EQ(*static_job->rank(), *job_world->rank());
}

// Verifies the exact expected layout of the dual sub-context mock galaxy mapping:
//  - subcontext_id is set (0 or 1)
//  - subcontext_count == 2, sizes == {2, 2}
//  - local_to_world_rank(0, 0) == 0, local_to_world_rank(0, 1) == 1   (sub-ctx 0 occupies world ranks 0-1)
//  - local_to_world_rank(1, 0) == 2, local_to_world_rank(1, 1) == 3   (sub-ctx 1 occupies world ranks 2-3)
//  - sub-context size is 2, world size is 4
//  - sub-context local rank is in {0,1}
//  - local_to_world_rank for this process's local rank matches MPI_Comm_rank(MPI_COMM_WORLD)
//  - world_rank_to_subcontext_local round-trips correctly
TEST(MpiSubContext, LauncherMetadataAndTranslationInSplitLaunch) {
    const auto& rtoptions = MetalContext::instance().rtoptions();
    const auto& cluster = MetalContext::instance().get_cluster();
    if (!rtoptions.has_mock_cluster_desc() && !cluster.is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test runs on mock cluster or UBB Galaxy");
        GTEST_SKIP();
    }

    const char* sub_env = std::getenv("TT_RUN_SUBCONTEXT_ID");
    const bool subcontext_mode = (sub_env != nullptr && sub_env[0] != '\0');
    if (!subcontext_mode) {
        log_info(
            tt::LogTest,
            "Requires TT_RUN_SUBCONTEXT_ID (launch with tt-run --rank-bindings-mapping "
            "mock_galaxy_single_host_subcontext_rank_bindings_mapping.yaml)");
        GTEST_SKIP();
    }

    auto& metal = MetalContext::instance();
    // TODO (https://github.com/tenstorrent/tt-metal/issues/42994): full_world_distributed_context() is misleading —
    // returns the sub-context, not the full world. Rename or remove.
    const auto& sub_ctx = metal.full_world_distributed_context();
    auto job_world = multihost::DistributedContext::get_world_context();
    ASSERT_NE(job_world, nullptr);

    // --- subcontext_id must be present (this is a split launch) ---
    ASSERT_TRUE(job_world->subcontext_id().has_value());
    const auto this_sub = *job_world->subcontext_id();

    // --- Exactly 2 sub-contexts ---
    EXPECT_EQ(job_world->subcontext_count(), 2);

    // --- Both sub-contexts have exactly 2 ranks ---
    auto sizes_span = job_world->subcontext_sizes();
    ASSERT_EQ(sizes_span.size(), 2u);
    EXPECT_EQ(sizes_span[0], 2);
    EXPECT_EQ(sizes_span[1], 2);

    // --- Verify the full local_to_world_rank mapping for both sub-contexts ---
    // Sub-context 0: local ranks {0,1} -> world ranks {0,1}
    EXPECT_EQ(*job_world->local_to_world_rank(multihost::SubcontextId{0}, multihost::Rank{0}), 0);
    EXPECT_EQ(*job_world->local_to_world_rank(multihost::SubcontextId{0}, multihost::Rank{1}), 1);
    // Sub-context 1: local ranks {0,1} -> world ranks {2,3}
    EXPECT_EQ(*job_world->local_to_world_rank(multihost::SubcontextId{1}, multihost::Rank{0}), 2);
    EXPECT_EQ(*job_world->local_to_world_rank(multihost::SubcontextId{1}, multihost::Rank{1}), 3);

    // --- Sub-context size is 2, world size is 4 ---
    EXPECT_EQ(*sub_ctx.size(), 2);
    EXPECT_EQ(*job_world->size(), 4);

    // --- Local rank within each sub-context is 0 or 1 ---
    const int local_rank = static_cast<int>(*sub_ctx.rank());
    EXPECT_GE(local_rank, 0);
    EXPECT_LE(local_rank, 1);

    // --- local_to_world_rank for this process must match MPI_Comm_rank(MPI_COMM_WORLD) ---
    int mpi_world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_world_rank);
    const auto computed_world = job_world->local_to_world_rank(this_sub, multihost::Rank{local_rank});
    EXPECT_EQ(*computed_world, mpi_world_rank);

    // --- Round-trip: world rank -> (subcontext_id, local_rank) ---
    const auto back = world_rank_to_subcontext_local(*job_world, multihost::Rank{mpi_world_rank});
    EXPECT_EQ(*back.subcontext_id, *this_sub);
    EXPECT_EQ(*back.local_rank, local_rank);

    // --- Round-trip from the computed world rank should give the same result ---
    const auto back_from_computed = world_rank_to_subcontext_local(*job_world, computed_world);
    EXPECT_EQ(*back_from_computed.subcontext_id, *back.subcontext_id);
    EXPECT_EQ(*back_from_computed.local_rank, *back.local_rank);
}

TEST(MpiSubContext, SingleGalaxySplitContext) {
    const auto& rtoptions = MetalContext::instance().rtoptions();
    const auto& cluster = MetalContext::instance().get_cluster();
    if (!rtoptions.has_mock_cluster_desc() && !cluster.is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test runs on mock cluster or UBB Galaxy");
        GTEST_SKIP();
    }

    // TODO (https://github.com/tenstorrent/tt-metal/issues/42994): full_world_distributed_context() is misleading —
    // returns the sub-context, not the full world. Rename or remove.
    const auto& distributed_context = MetalContext::instance().full_world_distributed_context();
    const int local_size = static_cast<int>(*distributed_context.size());

    const char* sub_env = std::getenv("TT_RUN_SUBCONTEXT_ID");
    const bool subcontext_mode = (sub_env != nullptr && sub_env[0] != '\0');

    if (!subcontext_mode) {
        log_info(
            tt::LogTest,
            "Requires TT_RUN_SUBCONTEXT_ID (launch with tt-run --rank-bindings-mapping "
            "mock_galaxy_single_host_subcontext_rank_bindings_mapping.yaml)");
        GTEST_SKIP();
    }

    const int sub_id = std::stoi(std::string(sub_env));
    auto job_world = multihost::DistributedContext::get_world_context();
    ASSERT_EQ(static_cast<int>(*job_world->subcontext_size(multihost::SubcontextId{sub_id})), 2)
        << "Quad 2×4 mapping uses two ranks per sub-context";
    ASSERT_EQ(local_size, 2) << "MPI_Comm_split should yield communicator size 2 per sub-context";

    if (sub_id == 0) {
        run_prefill_quad2x4_mock_galaxy();
    } else {
        run_decode_quad2x4_mock_galaxy();
    }

    MPI_Barrier(MPI_COMM_WORLD);
}

// Owner ranks are not translated into a sub-context's communicator, so a split job gets a throw rather than ranks in
// another numbering.
TEST(MpiSubContext, OwnerRankRejectsSplitJob) {
    if (!multihost::DistributedContext::get_current_world()->subcontext_id().has_value()) {
        log_info(tt::LogTest, "Requires a split launch (TT_RUN_SUBCONTEXT_ID)");
        GTEST_SKIP();
    }

    auto mesh = MeshDevice::create(MeshDeviceConfig(MetalContext::instance().get_system_mesh().shape()));
    EXPECT_ANY_THROW(experimental::get_owner_rank(*mesh, MeshCoordinate::zero_coordinate(mesh->shape().dims())));
    mesh->close();
}

// The experimental create_sub_context(context, ranks, string_tag): the members agree on the new context under a string
// tag instead of with point-to-point messages under tag 0, so a tag-0 message outstanding between them reaches its
// receiver as sent. These tests need no devices; those that need more ranks, or tagged sub-contexts, skip without them.
TEST(MpiSubContext, CreateSubContextWithTagLeavesPendingMessagesAlone) {
    const auto& world = multihost::DistributedContext::get_current_world();
    if (*world->size() < 2 || !experimental::DistributedContext::supports_tagged_sub_context(*world)) {
        GTEST_SKIP() << "needs two ranks or more, and tagged sub-contexts";
    }
    // Rank 1 sends rank 0 a tag-0 message that rank 0 receives only after both make the sub-context. Made with
    // create_sub_context(ranks), the creation can take that message and leave one of its own in its place.
    const int me = *world->rank();
    std::array<int, 2> members = {0, 1};
    std::array<int, 4> sent = {111, 222, 333, 444};
    std::array<int, 4> received = {0, 0, 0, 0};
    multihost::RequestPtr pending;
    if (me == 1) {
        pending = world->isend(
            ttsl::as_writable_bytes(ttsl::Span<int>(sent.data(), sent.size())), multihost::Rank{0}, multihost::Tag{0});
    }
    if (me < 2) {
        auto sub = experimental::DistributedContext::create_sub_context(
            *world, {members.data(), members.size()}, "tt-metal.test.sub-context-tag");
        EXPECT_EQ(*sub->size(), 2);
        EXPECT_EQ(*sub->rank(), me);
        int one = 1;
        int sum = 0;
        sub->all_reduce(ttsl::Span<int>(&one, 1), ttsl::Span<int>(&sum, 1), multihost::ReduceOp::SUM);
        EXPECT_EQ(sum, 2);
    }
    if (me == 0) {
        world->recv(
            ttsl::as_writable_bytes(ttsl::Span<int>(received.data(), received.size())),
            multihost::Rank{1},
            multihost::Tag{0});
        EXPECT_EQ(received, sent);
    }
    if (pending) {
        (void)pending->wait();
    }
    world->barrier();
}

TEST(MpiSubContext, CreateSubContextWithTagOfSomeRanksOnly) {
    // Only the listed ranks call it: in the job world, ranks 1 and 2 make a context while the others take no part.
    auto job_world = multihost::DistributedContext::get_world_context();
    if (*job_world->size() < 3 || !experimental::DistributedContext::supports_tagged_sub_context(*job_world)) {
        GTEST_SKIP() << "needs three ranks or more, and tagged sub-contexts";
    }
    const int me = *job_world->rank();
    std::array<int, 2> members = {1, 2};
    if (me == 1 || me == 2) {
        auto sub = experimental::DistributedContext::create_sub_context(
            *job_world, {members.data(), members.size()}, "tt-metal.test.sub-context-some");
        EXPECT_EQ(*sub->size(), 2);
        EXPECT_EQ(*sub->rank(), me - 1);
        sub->barrier();
    }
    job_world->barrier();
}

TEST(MpiSubContext, CreateSubContextWithOneTagForGroupsThatShareTheirFirstRank) {
    // One tag for {0, 1} and {0, 2}, made at once on ranks 1 and 2 while rank 0 makes one then the other: Open MPI
    // names a group after its tag, first member and size alone, so without the members in the tag these two would meet
    // under one name and hang.
    auto job_world = multihost::DistributedContext::get_world_context();
    if (*job_world->size() < 3 || !experimental::DistributedContext::supports_tagged_sub_context(*job_world)) {
        GTEST_SKIP() << "needs three ranks or more, and tagged sub-contexts";
    }
    const int me = *job_world->rank();
    for (const int other : {1, 2}) {
        if (me == 0 || me == other) {
            std::array<int, 2> members = {0, other};
            auto sub = experimental::DistributedContext::create_sub_context(
                *job_world, {members.data(), members.size()}, "tt-metal.test.sub-context-share");
            EXPECT_EQ(*sub->size(), 2);
            EXPECT_EQ(*sub->rank(), me == 0 ? 0 : 1);
            sub->barrier();
        }
    }
    job_world->barrier();
}

TEST(MpiSubContext, CreateSubContextWithTagOfThisRankAlone) {
    // Each rank makes a context of itself alone, which needs no agreement with any other rank.
    const auto& world = multihost::DistributedContext::get_current_world();
    std::array<int, 1> self = {*world->rank()};
    auto sub = experimental::DistributedContext::create_sub_context(
        *world, {self.data(), self.size()}, "tt-metal.test.sub-context-alone");
    EXPECT_EQ(*sub->size(), 1);
    EXPECT_EQ(*sub->rank(), 0);
    world->barrier();
}

TEST(MpiSubContext, CreateSubContextWithTagNumbersRanksInListOrder) {
    const auto& world = multihost::DistributedContext::get_current_world();
    const int size = *world->size();
    if (size > 1 && !experimental::DistributedContext::supports_tagged_sub_context(*world)) {
        GTEST_SKIP() << "needs tagged sub-contexts";
    }
    std::vector<int> reversed(size);
    for (int i = 0; i < size; ++i) {
        reversed[i] = size - 1 - i;
    }
    auto sub = experimental::DistributedContext::create_sub_context(
        *world, {reversed.data(), reversed.size()}, "tt-metal.test.sub-context-order");
    EXPECT_EQ(*sub->size(), size);
    EXPECT_EQ(*sub->rank(), size - 1 - *world->rank());
    world->barrier();
}

TEST(MpiSubContext, CreateSubContextWithTagIsSupportedUnderMpirun) {
    // The tagged tests skip where tagged sub-contexts are not supported. Under mpirun (and tt-run, which launches with
    // it), they are supported exactly when the MPI library has MPI_Comm_create_from_group (the implementation's guard),
    // so with it the tagged tests cannot skip unseen, and without it (Open MPI 4, whose mpirun sets the same variable)
    // the support is reported absent.
    const auto& world = multihost::DistributedContext::get_current_world();
    if (std::getenv("OMPI_COMM_WORLD_SIZE") == nullptr) {
        GTEST_SKIP() << "not launched by mpirun";
    }
#if MPI_VERSION >= 4 || (defined(OMPI_MAJOR_VERSION) && OMPI_MAJOR_VERSION >= 5)
    EXPECT_TRUE(experimental::DistributedContext::supports_tagged_sub_context(*world));
#else
    EXPECT_FALSE(experimental::DistributedContext::supports_tagged_sub_context(*world));
#endif
}

TEST(MpiSubContext, CreateSubContextRefusesBadListsBeforeAnyMessage) {
    // Each rank passes lists of its own: a check that sent a message first would leave the ranks waiting.
    const auto& world = multihost::DistributedContext::get_current_world();
    const int me = *world->rank();
    const int size = *world->size();
    std::array<int, 2> repeated = {me, me};
    std::array<int, 2> outside = {me, size};
    std::array<int, 2> negative = {me, -1};
    std::array<int, 1> without_me = {(me + 1) % size};
    const std::string left_out = "leaves out this rank (" + std::to_string(me) + "), which would not be a member";
    for (const bool tagged : {false, true}) {
        auto refused = [&](ttsl::Span<int> ranks, const std::string& problem) {
            EXPECT_THAT(
                [&] {
                    (void)(tagged ? experimental::DistributedContext::create_sub_context(
                                        *world, ranks, "tt-metal.test.sub-context-refused")
                                  : world->create_sub_context(ranks));
                },
                ThrowsMessage<std::invalid_argument>(HasSubstr(problem)))
                << (tagged ? "tagged" : "untagged");
        };
        refused({repeated.data(), repeated.size()}, "repeats rank " + std::to_string(me));
        refused(
            {outside.data(), outside.size()},
            "holds rank " + std::to_string(size) + ", outside this context of " + std::to_string(size) + " ranks");
        refused({negative.data(), negative.size()}, "holds rank -1, outside this context");
        refused(ttsl::Span<int>{}, left_out);
        if (size > 1) {
            refused({without_me.data(), without_me.size()}, left_out);
        }
    }
    world->barrier();
}

TEST(MpiSubContext, CreateSubContextRefusesBadTagsBeforeAnyMessage) {
    // An empty tag, one with a NUL (MPI would read it up to the NUL, so "a\0b" and "a\0c" would be one tag) and one
    // past the limit are refused on every context alike, each rank on its own.
    const auto& world = multihost::DistributedContext::get_current_world();
    std::array<int, 1> self = {*world->rank()};
    const std::string too_long(experimental::DistributedContext::kMaxSubContextTagLength + 1, 'x');
    for (const std::string_view tag : {std::string_view{}, std::string_view("a\0b", 3), std::string_view(too_long)}) {
        EXPECT_THROW(
            (void)experimental::DistributedContext::create_sub_context(*world, {self.data(), self.size()}, tag),
            std::invalid_argument);
    }
    world->barrier();
}

}  // namespace tt::tt_metal::distributed
