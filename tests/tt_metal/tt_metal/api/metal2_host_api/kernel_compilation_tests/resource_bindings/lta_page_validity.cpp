// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile tests for tensor_accessor::is_local_page_valid and are_local_bytes_valid, the device rules for which
// pages of a node's L1 region hold tensor data, and for check_memory_access, the kernel query of that rule. Each kernel
// checks with static_assert, so a wrong answer fails the compile (mock Wormhole or Blackhole).

#include <gtest/gtest.h>
#include <string>
#include <vector>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::MakeShardedTensorParameter;
using test_helpers::ProgramSpecTestBlackhole;
using test_helpers::ProgramSpecTestGen1;

// Test helper (not a public API): a ProgramSpec with one DM kernel of source `source` on node (0, 0).
ProgramSpec MakeOneDMKernelProgramSpec(const char* source) {
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{source};
    return ProgramSpec{
        .name = "lta_page_validity",
        .kernels = {kernel},
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm"})},
    };
}

// 3 x 1 pages in shards of 2 x 1 pages on 2 banks: bank 1 holds pages {2, padding}.
constexpr const char* kPartial1DShardSource = R"(
#include "internal/tensor/lta_layout.h"
using namespace tensor_accessor;
constexpr ShardGeometry kGeometry = make_shard_geometry(
    {.rank = 2, .num_banks = 2, .tensor_shape_in_pages = {3, 1}, .shard_shape_in_pages = {2, 1}});
constexpr LtaLayout kLayout = make_sharded_lta_layout(kGeometry, /*bank_index=*/1);
static_assert(is_local_page_valid(kLayout, 0));
static_assert(!is_local_page_valid(kLayout, 1));
void kernel_main() {}
)";

TEST_F(ProgramSpecTestGen1, CPU_PaddingPageOfAPartial1DShardIsNotValid) {
    // The last page of a partial 1D shard is padding; the pages before it hold data.
    Program program(*mesh_device_, MakeOneDMKernelProgramSpec(kPartial1DShardSource));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

// 3 x 3 pages in shards of 2 x 2 pages on 4 banks: bank 1 holds shard (0, 1), whose second column is padding, so its
// valid pages {0, 2} have a gap.
constexpr const char* kPartial2DShardSource = R"(
#include "internal/tensor/lta_layout.h"
using namespace tensor_accessor;
constexpr ShardGeometry kGeometry = make_shard_geometry(
    {.rank = 2, .num_banks = 4, .tensor_shape_in_pages = {3, 3}, .shard_shape_in_pages = {2, 2}});
constexpr LtaLayout kLayout = make_sharded_lta_layout(kGeometry, /*bank_index=*/1);
static_assert(is_local_page_valid(kLayout, 0));
static_assert(!is_local_page_valid(kLayout, 1));
static_assert(is_local_page_valid(kLayout, 2));
static_assert(!is_local_page_valid(kLayout, 3));
void kernel_main() {}
)";

TEST_F(ProgramSpecTestGen1, CPU_ValidPagesOfAPartial2DShardCanHaveGaps) {
    // In a 2D shard that is partial in its last dim, valid and padding pages alternate.
    Program program(*mesh_device_, MakeOneDMKernelProgramSpec(kPartial2DShardSource));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

// 5 x 1 pages in shards of 1 x 1 page on 2 banks, round-robin: bank 1 holds shards {1, 3} in slots 0 and 1, and its
// slot 2 would hold shard 5, which does not exist.
constexpr const char* kSlotPastTheLastShardSource = R"(
#include "internal/tensor/lta_layout.h"
using namespace tensor_accessor;
constexpr ShardGeometry kGeometry = make_shard_geometry(
    {.rank = 2, .num_banks = 2, .tensor_shape_in_pages = {5, 1}, .shard_shape_in_pages = {1, 1}});
constexpr LtaLayout kLayout = make_sharded_lta_layout(kGeometry, /*bank_index=*/1);
static_assert(is_local_page_valid(kLayout, 0));
static_assert(is_local_page_valid(kLayout, 1));
static_assert(!is_local_page_valid(kLayout, 2));
void kernel_main() {}
)";

TEST_F(ProgramSpecTestGen1, CPU_SlotPastTheLastShardOfABankIsNotValid) {
    // A bank that holds one shard fewer than the others has an empty last slot.
    Program program(*mesh_device_, MakeOneDMKernelProgramSpec(kSlotPastTheLastShardSource));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

// 2 x 3 pages in shards of 1 x 2 pages on 2 banks: shards 1 and 3 are partial (their second page is padding).
// Round-robin, bank 0 holds shards {0, 2}; contiguous, bank 0 holds shards {0, 1}.
constexpr const char* kContiguousVersusRoundRobinSource = R"(
#include "internal/tensor/lta_layout.h"
using namespace tensor_accessor;
constexpr LtaLayout kRoundRobin = make_sharded_lta_layout(
    make_shard_geometry({.rank = 2, .num_banks = 2, .tensor_shape_in_pages = {2, 3}, .shard_shape_in_pages = {1, 2}}),
    /*bank_index=*/0);
constexpr LtaLayout kContiguous = make_sharded_lta_layout(
    make_shard_geometry({.rank = 2, .num_banks = 2, .is_shard_contiguous = true,
                         .tensor_shape_in_pages = {2, 3}, .shard_shape_in_pages = {1, 2}}),
    /*bank_index=*/0);
static_assert(is_local_page_valid(kRoundRobin, 3));
static_assert(!is_local_page_valid(kContiguous, 3));
void kernel_main() {}
)";

TEST_F(ProgramSpecTestGen1, CPU_PageValidityFollowsTheShardDistributionStrategy) {
    // The same local page holds data under round-robin distribution and is padding under contiguous distribution.
    Program program(*mesh_device_, MakeOneDMKernelProgramSpec(kContiguousVersusRoundRobinSource));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

// A node that holds no bank of the tensor has no valid page.
constexpr const char* kNoBankSource = R"(
#include "internal/tensor/lta_layout.h"
#include "api/tensor/tensor_binding_token.h"
using namespace tensor_accessor;
constexpr ShardGeometry kGeometry = make_shard_geometry(
    {.rank = 2, .num_banks = 2, .tensor_shape_in_pages = {2, 1}, .shard_shape_in_pages = {1, 1}});
constexpr LtaLayout kLayout = make_sharded_lta_layout(kGeometry, kNoBankIndex);
static_assert(!is_local_page_valid(kLayout, 0));
void kernel_main() {}
)";

TEST_F(ProgramSpecTestGen1, CPU_NoPageIsValidOnANodeWithoutABank) {
    // A node outside the tensor's shard grid holds no tensor data.
    Program program(*mesh_device_, MakeOneDMKernelProgramSpec(kNoBankSource));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

// An interleaved bank whose first 2 slots hold pages; its next slot is padding.
constexpr const char* kInterleavedSource = R"(
#include "internal/tensor/lta_layout.h"
using namespace tensor_accessor;
constexpr LtaLayout kLayout = make_interleaved_lta_layout(/*num_valid_pages=*/2);
static_assert(is_local_page_valid(kLayout, 0));
static_assert(is_local_page_valid(kLayout, 1));
static_assert(!is_local_page_valid(kLayout, 2));
void kernel_main() {}
)";

TEST_F(ProgramSpecTestGen1, CPU_OnlyTheFirstValidPagesOfAnInterleavedBankAreValid) {
    // On an interleaved bank, the pages after the bank's last page of tensor data are padding.
    Program program(*mesh_device_, MakeOneDMKernelProgramSpec(kInterleavedSource));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

// 3 x 3 pages of 16 bytes in shards of 2 x 2 pages on 4 banks: bank 1 holds shard (0, 1), whose local pages {0, 2}
// hold data and {1, 3} are padding. A byte range passes only when every page it touches holds data. check_local_bytes
// applies the same rule to a range given in 64 bits: a range may end at the last byte of the address space.
constexpr const char* kByteRangeSource = R"(
#include "internal/tensor/lta_layout.h"
using namespace tensor_accessor;
constexpr ShardGeometry kGeometry = make_shard_geometry(
    {.rank = 2, .num_banks = 4, .tensor_shape_in_pages = {3, 3}, .shard_shape_in_pages = {2, 2}});
constexpr LtaLayout kLayout = make_sharded_lta_layout(kGeometry, /*bank_index=*/1);
static_assert(are_local_bytes_valid(kLayout, 16, /*byte_offset=*/0, /*num_bytes=*/16));
static_assert(!are_local_bytes_valid(kLayout, 16, /*byte_offset=*/0, /*num_bytes=*/17));
static_assert(are_local_bytes_valid(kLayout, 16, /*byte_offset=*/36, /*num_bytes=*/12));
static_assert(!are_local_bytes_valid(kLayout, 16, /*byte_offset=*/16, /*num_bytes=*/1));
static_assert(!are_local_bytes_valid(kLayout, 16, /*byte_offset=*/0, /*num_bytes=*/48));
static_assert(!are_local_bytes_valid(kLayout, 16, /*byte_offset=*/64, /*num_bytes=*/1));
static_assert(are_local_bytes_valid(kLayout, 16, /*byte_offset=*/16, /*num_bytes=*/0));
static_assert(are_local_bytes_valid(kLayout, 16, /*byte_offset=*/1000, /*num_bytes=*/0));
static_assert(!are_local_bytes_valid(kLayout, 16, /*byte_offset=*/0xFFFFFFF0u, /*num_bytes=*/32));
constexpr LtaLayout kInterleaved = make_interleaved_lta_layout(/*num_valid_pages=*/2);
static_assert(are_local_bytes_valid(kInterleaved, 16, /*byte_offset=*/8, /*num_bytes=*/24));
static_assert(!are_local_bytes_valid(kInterleaved, 16, /*byte_offset=*/8, /*num_bytes=*/25));
// A bank whose pages of data fill the address space: a range may end at its last byte, but not past it.
constexpr LtaLayout kWholeAddressSpace = make_interleaved_lta_layout(/*num_valid_pages=*/0x10000000u);
constexpr AccessValidity kValid = AccessValidity::Valid;
constexpr AccessValidity kInvalid = AccessValidity::Invalid;
static_assert(are_local_bytes_valid(kWholeAddressSpace, 16, /*byte_offset=*/0xFFFFFFF0u, /*num_bytes=*/16));
static_assert(check_local_bytes(kWholeAddressSpace, 16, /*byte_offset=*/0xFFFFFFF0u, /*num_bytes=*/16) == kValid);
static_assert(check_local_bytes(kWholeAddressSpace, 16, /*byte_offset=*/0, /*num_bytes=*/0x100000000ull) == kValid);
static_assert(check_local_bytes(kWholeAddressSpace, 16, /*byte_offset=*/0xFFFFFFF0u, /*num_bytes=*/17) == kInvalid);
static_assert(check_local_bytes(kWholeAddressSpace, 16, /*byte_offset=*/0x100000000ull, /*num_bytes=*/1) == kInvalid);
void kernel_main() {}
)";

TEST_F(ProgramSpecTestGen1, CPU_AByteRangeIsValidOnlyWhenEveryPageItTouchesHoldsData) {
    // A byte range is valid when every page it touches holds data; an empty range touches no page. A range may end at
    // the last byte of the address space.
    Program program(*mesh_device_, MakeOneDMKernelProgramSpec(kByteRangeSource));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

// Test helper (not a public API): a ProgramSpec that runs `kernel` in LLK debug mode on node (0, 0), with a sharded
// TensorParameter "t" bound as "t".
ProgramSpec MakeLlkDebugProgramSpecBindingT(KernelSpec kernel) {
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    BindTensorParameterToKernel(kernel, "t", "t");
    const std::string kernel_name = kernel.unique_id.get();
    return ProgramSpec{
        .name = "lta_page_check",
        .kernels = {kernel},
        .tensor_parameters = {MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2)},
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {kernel_name})},
    };
}

TEST_F(ProgramSpecTestGen1, CPU_ElementAccessCompilesInLlkDebugMode) {
    // A DM kernel in LLK debug mode compiles element access to a sharded LocalTensorAccessor, with the page check.
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{R"(
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    t[0] = t[1];
}
)"};
    Program program(*mesh_device_, MakeLlkDebugProgramSpecBindingT(kernel));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

TEST_F(ProgramSpecTestGen1, CPU_ScopedLockAndNocTransfersCompileInLlkDebugMode) {
    // A DM kernel in LLK debug mode compiles a scoped lock on a sharded LocalTensorAccessor and NoC transfers to and
    // from it, with the page check.
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{R"(
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    {
        auto lock = t.scoped_lock(0, 2);
    }
    Noc noc;
    noc.async_read(t, t, 64, {.offset_bytes = 0}, {.offset_bytes = 64});
    noc.async_read_barrier();
    noc.async_write(t, t, 64, {.offset_bytes = 64}, {.offset_bytes = 0});
    noc.async_write_barrier();
}
)"};
    Program program(*mesh_device_, MakeLlkDebugProgramSpecBindingT(kernel));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

TEST_F(ProgramSpecTestGen1, CPU_ShardGeometryOfAStaticShardedTensorIsKnownAtCompileTime) {
    // The shard geometry of a sharded tensor whose shapes are compile-time args is a constant expression.
    // "t" is 3 x 1 pages in shards of 2 x 1 pages: 2 shards of 2 pages, and the second shard is partial.
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{R"(
#include <type_traits>
#include "internal/tensor/lta_layout_args.h"
using Args = std::decay_t<decltype(tensor::t)>::args_t;
constexpr tensor_accessor::ShardGeometry kGeometry = tensor_accessor::kShardGeometry<Args>;
static_assert(kGeometry.shard_volume == 2 && kGeometry.num_shards == 2 && kGeometry.has_partial_shards);
void kernel_main() {}
)"};
    Program program(*mesh_device_, MakeLlkDebugProgramSpecBindingT(kernel));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

TEST_F(ProgramSpecTestBlackhole, CPU_LlkOperandOfALocalTensorAccessorCompilesInLlkDebugMode) {
    // A compute kernel in LLK debug mode compiles an LLK op on a LocalTensorAccessor operand, with the page check.
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{R"(
#include "api/compute/common.h"
#include "api/compute/experimental/2_0/eltwise_binary.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    using Op = LLKOperandFrom<tensor::t>;
    compute_kernel_hw_startup(Op{0}, Op{0}, Op{0});
    ckernel::experimental::add_init(Op{0}, /*acc_to_dest=*/false);
    tile_regs_acquire();
    ckernel::experimental::add_tiles(t.operand<Op>(), t.operand<Op>(), 0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    ckernel::experimental::pack_tile(t.operand<Op>(), 0, 0);
    tile_regs_release();
}
)"};
    Program program(*mesh_device_, MakeLlkDebugProgramSpecBindingT(kernel));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

TEST_F(ProgramSpecTestBlackhole, CPU_LlkOperandTileRangeCheckFollowsTheOperandsSource) {
    // In LLK debug mode, an LLK operand checks a range of tiles as the bytes the tiles cover, by the rule of its
    // source. On a LocalTensorAccessor, every byte must be in a page that holds data, so a tile whose first byte is in
    // a data page but whose last byte is in a padding page fails. On a Scratchpad, every byte must be inside the
    // region. An empty range is Valid, a range past the end of the address space is Invalid, and an unchecked operand
    // is Unknown. kGaps is local pages {data, padding, data, padding} (bank 1 of the 2D layout above); kNoGaps is 3
    // data pages. Pages are one tile (kTile) or half a tile (kHalfTile).
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{R"(
#include "api/compute/common.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "internal/tensor/lta_layout.h"
using ckernel::experimental::LLKOperand;
using tensor_accessor::LtaLayout;
using Op = LLKOperand<DataFormat::Float16_b, TensorShape{16, 16, 1, 1}>;
constexpr uint32_t kTile = ckernel::experimental::tile_stride_words(Op::descriptor) * 16;
constexpr uint32_t kHalfTile = kTile / 2;
static_assert(kTile == 512);
constexpr LtaLayout kGaps = tensor_accessor::make_sharded_lta_layout(
    tensor_accessor::make_shard_geometry(
        {.rank = 2, .num_banks = 4, .tensor_shape_in_pages = {3, 3}, .shard_shape_in_pages = {2, 2}}),
    /*bank_index=*/1);
constexpr LtaLayout kNoGaps = tensor_accessor::make_interleaved_lta_layout(/*num_valid_pages=*/3);
static_assert(kGaps.has_gaps && !kNoGaps.has_gaps);
constexpr Op kGapsOp{0, Op::LtaPages{kGaps, kTile, 0}};
constexpr Op kGapsFromPage2Op{0, Op::LtaPages{kGaps, kTile, 2 * kTile}};
constexpr Op kNoGapsOp{0, Op::LtaPages{kNoGaps, kTile, 0}};
constexpr Op kGapsHalfTilePagesOp{0, Op::LtaPages{kGaps, kHalfTile, 0}};
constexpr Op kNoGapsHalfTilePagesOp{0, Op::LtaPages{kNoGaps, kHalfTile, 0}};
constexpr Op kRegionOp{0, Op::RegionBytes{4 * kTile}};
constexpr Op kPartialTileRegionOp{0, Op::RegionBytes{kTile + kHalfTile}};
constexpr Op kUncheckedOp{0, Op::UncheckedPages{}};
constexpr AccessValidity kValid = AccessValidity::Valid;
constexpr AccessValidity kInvalid = AccessValidity::Invalid;
static_assert(check_memory_access(kGapsOp, TileOffset{0}) == kValid);
static_assert(check_memory_access(kGapsOp, TileOffset{2}) == kValid);
static_assert(check_memory_access(kGapsOp, TileOffset{1}) == kInvalid);
static_assert(check_memory_access(kGapsOp, TileOffset{0}, 3) == kInvalid);
static_assert(check_memory_access(kGapsOp, TileOffset{1}, 0) == kValid);
static_assert(check_memory_access(kGapsOp, TileOffset{0x10000000u}) == kInvalid);
static_assert(check_memory_access(kGapsFromPage2Op, TileOffset{0}) == kValid);
static_assert(check_memory_access(kGapsFromPage2Op, TileOffset{0}, 2) == kInvalid);
static_assert(check_memory_access(kNoGapsOp, TileOffset{0}, 3) == kValid);
static_assert(check_memory_access(kNoGapsOp, TileOffset{0}, 4) == kInvalid);
static_assert(check_memory_access(kNoGapsOp, TileOffset{0x10000000u}) == kInvalid);
// Tile 0 starts in data page 0 and ends in padding page 1.
static_assert(check_memory_access(kGapsHalfTilePagesOp, TileOffset{0}) == kInvalid);
static_assert(check_memory_access(kNoGapsHalfTilePagesOp, TileOffset{0}) == kValid);
// Tile 1 starts in data page 2 and ends past the last data page.
static_assert(check_memory_access(kNoGapsHalfTilePagesOp, TileOffset{1}) == kInvalid);
static_assert(check_memory_access(kRegionOp, TileOffset{0}, 4) == kValid);
static_assert(check_memory_access(kRegionOp, TileOffset{3}) == kValid);
static_assert(check_memory_access(kRegionOp, TileOffset{0}, 5) == kInvalid);
static_assert(check_memory_access(kRegionOp, TileOffset{4}) == kInvalid);
static_assert(check_memory_access(kRegionOp, TileOffset{4}, 0) == kValid);
static_assert(check_memory_access(kRegionOp, TileOffset{0x10000000u}) == kInvalid);
static_assert(check_memory_access(kPartialTileRegionOp, TileOffset{0}) == kValid);
static_assert(check_memory_access(kPartialTileRegionOp, TileOffset{1}) == kInvalid);
static_assert(check_memory_access(kUncheckedOp, TileOffset{0}) == AccessValidity::Unknown);
static_assert(check_memory_access(kUncheckedOp, TileOffset{0}, 0) == AccessValidity::Unknown);
void kernel_main() {}
)"};
    Program program(*mesh_device_, MakeLlkDebugProgramSpecBindingT(kernel));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

TEST_F(ProgramSpecTestGen1, CPU_CheckMemoryAccessOfALocalTensorAccessorIsAnUnqualifiedCall) {
    // A kernel checks a range of elements or bytes of a LocalTensorAccessor with an unqualified call, which returns an
    // AccessValidity. The extent defaults to one element or byte, and may be 0.
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{R"(
#include <type_traits>
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    static_assert(std::is_same_v<decltype(check_memory_access(t, ElementOffset{0})), AccessValidity>);
    static_assert(std::is_same_v<decltype(check_memory_access(t, ElementOffset{0}, 4)), AccessValidity>);
    static_assert(std::is_same_v<decltype(check_memory_access(t, ByteOffset{0})), AccessValidity>);
    static_assert(std::is_same_v<decltype(check_memory_access(t, ByteOffset{0}, 0)), AccessValidity>);
}
)"};
    Program program(*mesh_device_, MakeLlkDebugProgramSpecBindingT(kernel));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

TEST_F(ProgramSpecTestBlackhole, CPU_CheckMemoryAccessOfAnLlkOperandIsAnUnqualifiedCall) {
    // A compute kernel checks a range of tiles of an LLK operand with an unqualified call, found through the operand's
    // namespace, which returns an AccessValidity. The extent defaults to one tile.
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{R"(
#include <type_traits>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    using Op = LLKOperandFrom<tensor::t>;
    static_assert(std::is_same_v<decltype(check_memory_access(t.operand<Op>(), TileOffset{0})), AccessValidity>);
    static_assert(
        std::is_same_v<decltype(check_memory_access(t.operand<Op>(), TileOffset{0}, 2)), AccessValidity>);
}
)"};
    Program program(*mesh_device_, MakeLlkDebugProgramSpecBindingT(kernel));

    EXPECT_NO_THROW(program.impl().compile(mesh_device_->impl().get_devices()[0]));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
