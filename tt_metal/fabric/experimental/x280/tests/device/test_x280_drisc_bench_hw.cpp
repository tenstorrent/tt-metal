// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Phase 1 make-or-break microbenchmark: X280 control plane -> DRISC service generic commands.
// Measures on real Blackhole silicon:
//   1. End-to-end correctness (CMD_SINGLE + CMD_BATCH from X280 LIM -> DRISC -> Tensix L1 + ControlPage in LIM)
//   2. Cold round-trip latency (CLINT mtime @ 50 MHz = 20 ns/tick) at Llama / MoE block sizes
//   3. Sustained push bandwidth (1 seat -> 2 seats/bank -> 8 banks / 16 seats across 1 vs 4 X280 harts)
//   4. Multi-client coexistence (Host d-gen 36864 B copies on slot 0 + X280 prefetcher on slot 1, CHUNK_SIZE=24KB)

#include "x280/device/x280_runtime.hpp"
#include "x280_runtime_impl.hpp"
#include "x280_tile_impl.hpp"
#include "x280.h"
#include "x280_drisc_bench_abi.h"
#include "x280_test_images.hpp"

#include "api/internal/drisc_service/client.hpp"
#include "hostdev/drisc_service/abi.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/drisc_service/drisc_core.hpp"
#include "impl/drisc_service/kernel/l1_layout.hpp"
#include "impl/drisc_service/service.hpp"
#include "llrt/tt_cluster.hpp"

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-umd-workload/cluster.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <thread>
#include <vector>

namespace {

using namespace x280;
using namespace std::chrono_literals;
namespace drisc = tt::tt_metal::internal::drisc_service;
namespace dabi = tt::tt_metal::internal::drisc_service::abi;
namespace distributed = tt::tt_metal::distributed;

static_assert(X280_DB_CMD_BYTES == sizeof(dabi::KernelCommand));
static_assert(X280_DB_QUEUE_CAP == dabi::CLIENT_QUEUE_CAPACITY);
static_assert(X280_DB_BATCH_MAX_CMDS == dabi::BATCH_MAX_COMMANDS);

constexpr uint64_t kDramSrcBase = 1ull << 30;  // 1 GiB offset in DRAM (clear of Metal system buffers)
constexpr uint64_t kDramSrcStride = 32768ull;  // 32 KB per block slot (up to 64 slots = 2 MB)
constexpr uint64_t kRecvL1Base = 0x100000ull;  // 1 MiB into Tensix L1 (clear of FW/mailboxes; 512 KB available)
constexpr uint32_t kRecvSentAddr = 0xFF000u;   // 4 KB below ring base for X280 SENT credit word
constexpr uint32_t kRecvRingBlocks = 8u;       // power-of-2 ring depth (8 * 24 KB = 192 KB <= 512 KB)
constexpr uint32_t kX280Slot = 1u;             // Host Client owns slot 0; X280 drives slot 1

// RAII attachment of an X280 LIM-backed client slot on a live DRISC service seat.
class X280SeatAttachment {
public:
    X280SeatAttachment(
        tt::umd::Cluster& cluster,
        tt::ChipId chip,
        const drisc::Seat& seat,
        uint32_t slot,
        uint32_t gen,
        uint64_t lim_ctrl_addr,
        uint16_t l2cpu_noc_xy) :
        core_(cluster, chip, seat.translated), slot_(slot), gen_(gen) {
        const dabi::NocEndpoint ctrl{lim_ctrl_addr, l2cpu_noc_xy};
        core_.write_l1(dabi::L1CommandBlockLayout::control_page_addr(slot_), &ctrl, sizeof(ctrl));
        const uint32_t zero = 0;
        core_.write_l1(dabi::L1CommandBlockLayout::doorbell_addr(slot_), &zero, sizeof(zero));
        core_.write_l1(dabi::L1CommandBlockLayout::exit_mailbox_addr(slot_), &zero, sizeof(zero));
        const uint32_t req = dabi::slot_word(dabi::SLOT_ATTACH, gen_);
        core_.write_l1(dabi::L1CommandBlockLayout::request_addr(slot_), &req, sizeof(req));
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (core_.read_l1_u32(dabi::L1CommandBlockLayout::ack_addr(slot_)) != req) {
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error(fmt::format(
                    "X280 seat attach timed out on DRISC {} slot {} gen {}",
                    seat.translated.str(),
                    slot_,
                    gen_));
            }
            std::this_thread::sleep_for(1ms);
        }
        attached_ = true;
    }

    ~X280SeatAttachment() { detach(); }

    void detach() {
        if (!attached_) {
            return;
        }
        attached_ = false;
        const uint32_t det = dabi::slot_word(dabi::SLOT_DETACH, gen_);
        const uint32_t freed = dabi::slot_word(dabi::SLOT_FREED, gen_);
        core_.write_l1(dabi::L1CommandBlockLayout::exit_mailbox_addr(slot_), &det, sizeof(det));
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (core_.read_l1_u32(dabi::L1CommandBlockLayout::ack_addr(slot_)) != freed) {
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            std::this_thread::sleep_for(1ms);
        }
    }

    X280SeatAttachment(const X280SeatAttachment&) = delete;
    X280SeatAttachment& operator=(const X280SeatAttachment&) = delete;

private:
    drisc::DriscCore core_;
    uint32_t slot_;
    uint32_t gen_;
    bool attached_ = false;
};

struct BenchRunSummary {
    double wall_ms = 0.0;
    double agg_gbps = 0.0;
    double per_seat_gbps = 0.0;
    double avg_rt_us = 0.0;
    double min_rt_us = 0.0;
    double max_rt_us = 0.0;
    uint64_t total_bytes = 0;
    uint32_t total_blocks = 0;
    uint32_t total_cmds = 0;
};

class X280DriscBenchHw : public ::testing::Test {
protected:
    void SetUp() override {
        // Ensure Metal leaves DRAM programmable cores free for drisc_service.
        setenv("TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES", "0", 1);

        mesh_ = distributed::MeshDevice::create_unit_mesh(0);
        auto opened =
            X280Runtime::open(mesh_, RuntimeOpenConfig{.priming_policy = LimEccPrimingPolicy::RequirePrepared});
        if (!opened.runtime) {
            GTEST_SKIP() << "prepared X280 runtime unavailable: " << x280::test::unprepared(opened);
        }
        runtime_ = std::make_unique<X280Runtime>(std::move(*opened.runtime));
        const auto ids = runtime_->tile_ids();
        ASSERT_FALSE(ids.empty());
        tile_id_ = ids.front();
        x280::test::boot_resident_idle(*runtime_, tile_id_);
        runtime_->set_pll(0, 1750);
        tile_ = &runtime_->tile(tile_id_);

        // Pick 64-byte aligned LIM region inside available_lim().
        const auto lim = tile_->available_lim();
        lim_base_ = (lim.begin + 0xFFFull) & ~0xFFFull;
        ASSERT_LE(lim_base_ + X280_DB_TOTAL_LIM_BYTES, lim.end) << "available LIM too small for bench layout";

        image_path_ = x280::test::test_image("X280_DRISC_BENCH_FW_IMAGE", "firmware-drisc-bench.bin");

        // Grab Metal's underlying UMD cluster so we don't double-open the PCIe device.
        umd_cluster_ = tt::tt_metal::MetalContext::instance().get_cluster().get_driver().get();
        ASSERT_NE(umd_cluster_, nullptr);
        chip_ = 0;

        // Discover all 8 DRAM banks and 64 Tensix worker cores.
        const auto soc = drisc::soc_descriptor(*umd_cluster_, chip_);
        num_banks_ = static_cast<uint32_t>(soc.get_num_dram_views());
        ASSERT_GE(num_banks_, 1u);

        std::vector<uint32_t> all_banks(num_banks_);
        for (uint32_t b = 0; b < num_banks_; ++b) {
            all_banks[b] = b;
            const auto pair = drisc::bank_seats(*umd_cluster_, chip_, soc, b);
            seats_.push_back(pair[0]);
            seats_.push_back(pair[1]);
        }

        // Launch DRISC service across all banks via host Client (owns slot 0).
        host_client_ = std::make_unique<drisc::Client>(*umd_cluster_, chip_, all_banks);

        // Resolve L2CPU translated coords for NoC0 and NoC1.
        const auto l2_noc0 = runtime_->virtual_core_from_tile(tile_id_, tt::tt_metal::NOC::NOC_0);
        const auto l2_noc1 = runtime_->virtual_core_from_tile(tile_id_, tt::tt_metal::NOC::NOC_1);
        l2cpu_noc0_x_ = static_cast<uint32_t>(l2_noc0.x());
        l2cpu_noc0_y_ = static_cast<uint32_t>(l2_noc0.y());
        l2cpu_xy_[0] = static_cast<uint16_t>(dabi::noc_xy(l2_noc0.x(), l2_noc0.y()));
        l2cpu_xy_[1] = static_cast<uint16_t>(dabi::noc_xy(l2_noc1.x(), l2_noc1.y()));

        // Topology-aware 64-receiver placement inside compute_with_storage_grid_size() (W>=13, H>=9):
        //   NoC0 routes +X first, then +Y -> each bank gets its own column immediately east of its DRAM (y=1..4).
        //   NoC1 routes -Y first, then -X -> each bank gets its own DISJOINT -Y band near its DRISC's physical Y,
        //   so the 4 NoC1 seats on X=0 (and 4 on X=9) NEVER share a vertical link, and all 64 cores are distinct
        //   and inside compute_with_storage_grid_size() so Metal kernels can run on all 64 simultaneously!
        tensix_translated_.clear();
        tensix_logical_.clear();
        const auto& soc_desc = umd_cluster_->get_soc_descriptor(chip_);
        const auto grid = mesh_->compute_with_storage_grid_size();
        const uint32_t W = static_cast<uint32_t>(grid.x);
        const uint32_t H = static_cast<uint32_t>(grid.y);
        ASSERT_GE(W, 11u);
        ASSERT_GE(H, 10u);
        struct XY { uint32_t x, y; };
        // All 64 cores strictly inside 11x10 compute grid (W>=11, H>=10), 100% distinct,
        // with disjoint NoC1 -Y bands on X=0 and X=9 and disjoint NoC0 +X paths!
        const std::array<std::array<XY, 4>, 8> noc0_quads = {{
            // West NoC0 banks 0..3: cols 0..3, y=1..4
            {{ {0, 1}, {0, 2}, {0, 3}, {0, 4} }},
            {{ {1, 1}, {1, 2}, {1, 3}, {1, 4} }},
            {{ {2, 1}, {2, 2}, {2, 3}, {2, 4} }},
            {{ {3, 1}, {3, 2}, {3, 3}, {3, 4} }},
            // East NoC0 banks 4..7: cols 7..8, grouped near each DRISC's physical Y
            {{ {7, 0}, {8, 0}, {7, 1}, {8, 1} }},
            {{ {7, 8}, {8, 8}, {7, 9}, {8, 9} }},
            {{ {7, 2}, {8, 2}, {7, 3}, {8, 3} }},
            {{ {7, 5}, {8, 5}, {7, 6}, {8, 6} }},
        }};
        const std::array<std::array<XY, 4>, 8> noc1_quads = {{
            // West NoC1 banks 0..3: cols W-1, W-2 (9, 10), disjoint -Y bands
            {{ {W-1, 9}, {W-2, 9}, {W-1, 8}, {W-2, 8} }},  // bank 0 (0,0) -> phys Y={11,10}
            {{ {W-1, 1}, {W-2, 1}, {W-1, 0}, {W-2, 0} }},  // bank 1 (0,3) -> phys Y={3,2}
            {{ {W-1, 6}, {W-2, 6}, {W-1, 5}, {W-2, 5} }},  // bank 2 (0,8) -> phys Y={8,7}
            {{ {W-1, 4}, {W-2, 4}, {W-1, 3}, {W-2, 3} }},  // bank 3 (0,6) -> phys Y={6,5}
            // East NoC1 banks 4..7: cols 5, 4 (left of X=9), disjoint -Y bands
            {{ {5, 9}, {4, 9}, {5, 8}, {4, 8} }},          // bank 4 (9,0) -> phys Y={11,10}
            {{ {5, 0}, {4, 0}, {3, 0}, {2, 0} }},          // bank 5 (9,2) -> phys Y={2} (0 vert hops!)
            {{ {5, 7}, {4, 7}, {5, 6}, {4, 6} }},          // bank 6 (9,9) -> phys Y={9,8}
            {{ {5, 3}, {4, 3}, {5, 2}, {4, 2} }},          // bank 7 (9,5) -> phys Y={5,4}
        }};
        std::set<std::pair<uint32_t, uint32_t>> uniq;
        for (uint32_t b = 0; b < 8; ++b) {
            for (uint32_t r = 0; r < 4; ++r) {
                const auto [cx, cy] = noc0_quads[b][r];
                uniq.insert({cx, cy});
                tensix_logical_.push_back(tt::tt_metal::CoreCoord{cx, cy});
                const tt::umd::CoreCoord logical(cx, cy, tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL);
                tensix_translated_.push_back(soc_desc.translate_coord_to(logical, tt::CoordSystem::TRANSLATED));
            }
            for (uint32_t r = 0; r < 4; ++r) {
                const auto [cx, cy] = noc1_quads[b][r];
                uniq.insert({cx, cy});
                tensix_logical_.push_back(tt::tt_metal::CoreCoord{cx, cy});
                const tt::umd::CoreCoord logical(cx, cy, tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL);
                tensix_translated_.push_back(soc_desc.translate_coord_to(logical, tt::CoordSystem::TRANSLATED));
            }
        }
        ASSERT_EQ(tensix_translated_.size(), 64u);
        ASSERT_EQ(uniq.size(), 64u) << "64 receiver cores must be distinct";
    }

    void TearDown() override {
        host_client_.reset();
        tile_ = nullptr;
        runtime_.reset();
        mesh_.reset();
    }

    // Write whole 64-byte lines to X280 LIM.
    void write_lim_aligned(uint64_t addr, const void* data, size_t bytes) {
        const size_t padded = (bytes + 63u) & ~63u;
        std::vector<uint8_t> buf(padded, 0);
        std::memcpy(buf.data(), data, bytes);
        tile_->write_available_lim(addr, buf);
    }

    BenchRunSummary run_x280_bench(
        uint32_t mode,
        const std::vector<uint32_t>& seat_indices,
        uint32_t num_harts,
        uint32_t block_bytes,
        uint32_t batch_size,
        uint32_t num_iters,
        uint32_t recv_per_seat,
        bool send_credits,
        bool posted_drisc_tlb,
        std::function<void(std::atomic<bool>&)> concurrent_host_fn = nullptr) {
        const uint32_t nseats = static_cast<uint32_t>(seat_indices.size());
        EXPECT_LE(nseats, X280_DB_MAX_SEATS);

        // Zero ControlPage & Result slots in LIM before attaching.
        std::vector<uint8_t> zeros(X280_DB_OFF_BATCH_SLOTS - X280_DB_OFF_CTRL_PAGES, 0);
        tile_->write_available_lim(lim_base_ + X280_DB_OFF_CTRL_PAGES, zeros);

        // Attach X280 slots on every participating DRISC seat.
        std::vector<std::unique_ptr<X280SeatAttachment>> attachments;
        attachments.reserve(nseats);
        const uint32_t gen = ++gen_counter_;

        x280_db_args_t args{};
        args.magic = X280_DB_MAGIC;
        args.mode = mode;
        args.num_seats = nseats;
        args.num_harts = num_harts;
        args.block_bytes = block_bytes;
        args.batch_size = batch_size;
        args.num_iters = num_iters;
        args.send_credits = send_credits ? 1u : 0u;
        args.recv_ring_blocks = kRecvRingBlocks;
        args.recv_sent_l1_addr = kRecvSentAddr;
        args.posted_drisc_tlb = posted_drisc_tlb ? 1u : 0u;
        args.dram_src_base = kDramSrcBase;
        args.dram_src_stride = kDramSrcStride;
        args.recv_l1_base = kRecvL1Base;
        args.lim_base_addr = lim_base_;

        for (uint32_t i = 0; i < nseats; ++i) {
            const drisc::Seat& seat = seats_.at(seat_indices[i]);
            const uint64_t ctrl_addr = lim_base_ + X280_DB_OFF_CTRL_PAGES + i * sizeof(x280_db_ctrl_page_t);
            attachments.push_back(std::make_unique<X280SeatAttachment>(
                *umd_cluster_, chip_, seat, kX280Slot, gen, ctrl_addr, l2cpu_xy_[seat.noc]));

            auto& sd = args.seats[i];
            sd.drisc_tx = static_cast<uint32_t>(seat.translated.x);
            sd.drisc_ty = static_cast<uint32_t>(seat.translated.y);
            sd.slot = kX280Slot;
            sd.noc = seat.noc;
            sd.queue_l1_addr = dabi::L1CommandBlockLayout::command_queue_addr(kX280Slot);
            sd.doorbell_l1_addr = dabi::L1CommandBlockLayout::doorbell_addr(kX280Slot);
            sd.bank_noc_xy = seat.bank_endpoint;
            sd.l2cpu_noc_xy = l2cpu_xy_[seat.noc];
            sd.num_receivers = recv_per_seat;
            sd.hart_owner = i % num_harts;
            sd.initial_doorbell = 0u;

            for (uint32_t r = 0; r < recv_per_seat; ++r) {
                const uint32_t global_r =
                    (recv_per_seat <= 4u)
                        ? ((seat.bank * 2u + seat.noc) * 4u + r)
                        : ((seat.bank * 2u + (r >= 4u ? 1u : 0u)) * 4u + (r & 3u));
                const auto& tc = tensix_translated_[global_r % 64u];
                sd.recv_tx[r] = static_cast<uint32_t>(tc.x);
                sd.recv_ty[r] = static_cast<uint32_t>(tc.y);
                sd.recv_noc_xy[r] = dabi::noc_xy(static_cast<uint32_t>(tc.x), static_cast<uint32_t>(tc.y));
            }
        }

        write_lim_aligned(lim_base_ + X280_DB_OFF_ARGS, &args, sizeof(args));

        std::atomic<bool> stop_host{false};
        std::thread host_thread;
        if (concurrent_host_fn) {
            host_thread = std::thread([&]() { concurrent_host_fn(stop_host); });
            std::this_thread::sleep_for(5ms);
        }

        const uint64_t run_val = ++run_counter_;
        const size_t aligned_args_bytes = (sizeof(args) + 63u) & ~63u;
        const auto enqueued = runtime_->enqueue(
            *tile_,
            ActiveRunRequest{
                .image_path = image_path_,
                .run_value = run_val,
                .args_addr = lim_base_,
                .args_bytes = aligned_args_bytes});
        EXPECT_TRUE(static_cast<bool>(enqueued.session)) << x280::describe(enqueued);
        if (!enqueued.session) {
            stop_host.store(true, std::memory_order_relaxed);
            if (host_thread.joinable()) {
                host_thread.join();
            }
            return {};
        }

        const auto waited = runtime_->session(enqueued.session).wait_until_result_ready(30s);
        stop_host.store(true, std::memory_order_relaxed);
        if (host_thread.joinable()) {
            host_thread.join();
        }
        const auto cleaned = runtime_->cleanup(enqueued.session, 10s);
        EXPECT_TRUE(waited.succeeded()) << x280::describe(waited);
        EXPECT_TRUE(cleaned.cleaned_up()) << x280::describe(cleaned);

        // Detach X280 slots cleanly.
        attachments.clear();

        // Read per-hart results from LIM.
        const auto raw = tile_->read_available_lim(
            lim_base_ + X280_DB_OFF_RESULTS, 4 * sizeof(x280_db_hart_result_t));
        std::array<x280_db_hart_result_t, 4> results{};
        std::memcpy(results.data(), raw.data(), sizeof(results));

        BenchRunSummary sum{};
        uint64_t max_wall_ticks = 0;
        uint64_t min_rt = ~0ULL;
        uint64_t max_rt = 0;
        uint64_t sum_rt = 0;
        for (uint32_t h = 0; h < 4; ++h) {
            EXPECT_EQ(results[h].status, X280_DB_STATUS_OK) << "hart " << h << " status=" << results[h].status;
            if (results[h].seats_driven == 0) {
                continue;
            }
            max_wall_ticks = std::max(max_wall_ticks, results[h].wall_ticks);
            sum.total_bytes += results[h].total_bytes;
            sum.total_blocks += results[h].total_blocks;
            sum.total_cmds += results[h].total_cmds;
            if (results[h].min_rt_ticks > 0) {
                min_rt = std::min(min_rt, results[h].min_rt_ticks);
            }
            max_rt = std::max(max_rt, results[h].max_rt_ticks);
            sum_rt += results[h].sum_rt_ticks;
        }
        const double wall_sec = static_cast<double>(max_wall_ticks) / static_cast<double>(X280_MTIME_HZ);
        sum.wall_ms = wall_sec * 1e3;
        sum.agg_gbps = wall_sec > 0.0 ? (static_cast<double>(sum.total_bytes) / wall_sec / 1e9) : 0.0;
        sum.per_seat_gbps = sum.agg_gbps / static_cast<double>(nseats);
        if (sum.total_cmds > 0 && sum_rt > 0) {
            sum.avg_rt_us = (static_cast<double>(sum_rt) / sum.total_cmds) * 0.02;  // 20 ns/tick -> us
            sum.min_rt_us = static_cast<double>(min_rt) * 0.02;
            sum.max_rt_us = static_cast<double>(max_rt) * 0.02;
        }
        return sum;
    }

    std::shared_ptr<distributed::MeshDevice> mesh_;
    std::unique_ptr<X280Runtime> runtime_;
    TileId tile_id_{};
    X280Tile* tile_ = nullptr;
    uint64_t lim_base_ = 0;
    std::string image_path_;
    tt::umd::Cluster* umd_cluster_ = nullptr;
    tt::ChipId chip_ = 0;
    uint32_t num_banks_ = 0;
    std::vector<drisc::Seat> seats_;  // [2 * bank + noc]
    std::unique_ptr<drisc::Client> host_client_;
    uint32_t l2cpu_noc0_x_ = 0;
    uint32_t l2cpu_noc0_y_ = 0;
    std::array<uint16_t, 2> l2cpu_xy_{};
    std::vector<tt::umd::CoreCoord> tensix_translated_;
    std::vector<tt::tt_metal::CoreCoord> tensix_logical_;
    uint32_t gen_counter_ = 100;
    uint64_t run_counter_ = 0x28000000ull;
};

TEST_F(X280DriscBenchHw, CorrectnessSingleAndBatch) {
    // Write a distinct pattern into DRAM bank 0 (2 blocks of 4352 B), copy via X280 CMD_SINGLE and CMD_BATCH
    // into Tensix L1, verify exact payload bytes AND X280 SENT credit write!
    constexpr uint32_t kSize = 4352u;
    std::vector<uint32_t> pattern0(kSize / 4), pattern1(kSize / 4);
    for (uint32_t w = 0; w < kSize / 4; ++w) {
        pattern0[w] = 0xA1000000u | w;
        pattern1[w] = 0xB2000000u | w;
    }
    const auto soc = drisc::soc_descriptor(*umd_cluster_, chip_);
    const auto gddr_ep = soc.get_preferred_worker_core_for_dram_view(0, 0);
    const tt::umd::CoreCoord dram_core(gddr_ep.x, gddr_ep.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED);
    umd_cluster_->write_to_device(pattern0.data(), kSize, chip_, dram_core, kDramSrcBase);
    umd_cluster_->write_to_device(pattern1.data(), kSize, chip_, dram_core, kDramSrcBase + kDramSrcStride);
    umd_cluster_->l1_membar(chip_, {dram_core});

    // Clear target L1 on receiver 0 and receiver 1.
    std::vector<uint32_t> zeros(kSize / 4, 0);
    for (uint32_t r = 0; r < 2; ++r) {
        umd_cluster_->write_to_device(zeros.data(), kSize, chip_, tensix_translated_[r], kRecvL1Base);
        uint32_t z = 0;
        umd_cluster_->write_to_device(&z, 4, chip_, tensix_translated_[r], kRecvSentAddr);
    }

    // 1. Test CMD_SINGLE via X280 -> DRISC bank 0 NoC0 -> Tensix receiver 0 & 1.
    auto s_single = run_x280_bench(
        X280_DB_MODE_SINGLE_LATENCY, {0}, /*harts=*/1, kSize, /*batch=*/1, /*iters=*/2, /*recv=*/2,
        /*send_credits=*/true, /*posted_drisc_tlb=*/false);
    fmt::print(
        "CORRECTNESS single: cmds={} avg_rt={:.2f} us min={:.2f} us max={:.2f} us\n",
        s_single.total_cmds, s_single.avg_rt_us, s_single.min_rt_us, s_single.max_rt_us);

    std::vector<uint32_t> got(kSize / 4, 0);
    for (uint32_t r = 0; r < 2; ++r) {
        umd_cluster_->read_from_device(got.data(), chip_, tensix_translated_[r], kRecvL1Base, kSize);
        EXPECT_EQ(got, pattern0) << "CMD_SINGLE payload mismatch on receiver " << r;
        uint32_t sent = 0;
        umd_cluster_->read_from_device(&sent, chip_, tensix_translated_[r], kRecvSentAddr, 4);
        EXPECT_EQ(sent, 2u) << "SENT credit mismatch on receiver " << r;
    }

    // 2. Test CMD_BATCH (batch list pulled from X280 LIM!) -> 2 copies to receiver 0 & 1 (block 0 & block 1).
    for (uint32_t r = 0; r < 2; ++r) {
        umd_cluster_->write_to_device(zeros.data(), kSize, chip_, tensix_translated_[r], kRecvL1Base);
        umd_cluster_->write_to_device(zeros.data(), kSize, chip_, tensix_translated_[r], kRecvL1Base + kSize);
    }
    auto s_batch = run_x280_bench(
        X280_DB_MODE_BATCH_LATENCY, {0}, /*harts=*/1, kSize, /*batch=*/4, /*iters=*/1, /*recv=*/2,
        /*send_credits=*/true, /*posted_drisc_tlb=*/false);
    fmt::print(
        "CORRECTNESS batch4: cmds={} avg_rt={:.2f} us min={:.2f} us max={:.2f} us\n",
        s_batch.total_cmds, s_batch.avg_rt_us, s_batch.min_rt_us, s_batch.max_rt_us);

    for (uint32_t r = 0; r < 2; ++r) {
        umd_cluster_->read_from_device(got.data(), chip_, tensix_translated_[r], kRecvL1Base, kSize);
        EXPECT_EQ(got, pattern0) << "CMD_BATCH block0 mismatch on receiver " << r;
        umd_cluster_->read_from_device(got.data(), chip_, tensix_translated_[r], kRecvL1Base + kSize, kSize);
        EXPECT_EQ(got, pattern1) << "CMD_BATCH block1 mismatch on receiver " << r;
    }

    // 3. Also verify NoC1 seat works with X280 LIM ControlPage + CMD_BATCH!
    umd_cluster_->write_to_device(zeros.data(), kSize, chip_, tensix_translated_[4], kRecvL1Base);
    auto s_noc1 = run_x280_bench(
        X280_DB_MODE_BATCH_LATENCY, {1}, /*harts=*/1, kSize, /*batch=*/2, /*iters=*/1, /*recv=*/2,
        /*send_credits=*/true, /*posted_drisc_tlb=*/false);
    fmt::print("CORRECTNESS noc1_batch2: avg_rt={:.2f} us\n", s_noc1.avg_rt_us);
    umd_cluster_->read_from_device(got.data(), chip_, tensix_translated_[4], kRecvL1Base, kSize);
    EXPECT_EQ(got, pattern0) << "NoC1 CMD_BATCH payload mismatch";
}

TEST_F(X280DriscBenchHw, Phase1LatencyAndBandwidthSweep) {
    // 1. Cold round-trip latency (single vs batch) across Llama & MoE block sizes on 1 seat.
    fmt::print("\n=== 1. COLD ROUND-TRIP LATENCY (1 seat, bank 0 NoC0, X280 mtime) ===\n");
    for (uint32_t sz : {2176u, 4352u, 13056u, 15232u, 24576u}) {
        for (bool credits : {false, true}) {
            auto s = run_x280_bench(
                X280_DB_MODE_SINGLE_LATENCY, {0}, 1, sz, 1, 200, 8, credits, false);
            fmt::print(
                "BENCH lat_single size={:5d} credits={} avg_us={:6.2f} min_us={:6.2f} max_us={:6.2f}\n",
                sz, credits ? 1 : 0, s.avg_rt_us, s.min_rt_us, s.max_rt_us);
        }
        for (uint32_t b : {1u, 8u, 16u, 32u}) {
            auto s = run_x280_bench(
                X280_DB_MODE_BATCH_LATENCY, {0}, 1, sz, b, 100, 8, true, false);
            fmt::print(
                "BENCH lat_batch  size={:5d} batch={:2d} credits=1 avg_us={:6.2f} per_blk_us={:5.2f} gbps={:5.2f}\n",
                sz, b, s.avg_rt_us, s.avg_rt_us / b, (double(sz) * b / (s.avg_rt_us * 1e-6)) / 1e9);
        }
    }

    // 2. Single-seat sustained streaming throughput: CMD_SINGLE vs CMD_BATCH(8/16/32/64), credits off vs on.
    fmt::print("\n=== 2. SINGLE-SEAT SUSTAINED STREAMING BW (bank 0 NoC0 -> 8 Tensix receivers) ===\n");
    for (uint32_t sz : {2176u, 4352u, 13056u, 15232u, 24576u}) {
        auto s_single = run_x280_bench(X280_DB_MODE_SINGLE_STREAM, {0}, 1, sz, 1, 4096, 8, true, false);
        fmt::print(
            "BENCH stream_1seat size={:5d} mode=single   credits=1 gbps={:6.2f} ns_per_blk={:6.0f}\n",
            sz, s_single.agg_gbps, (s_single.wall_ms * 1e6) / s_single.total_blocks);

        for (uint32_t b : {8u, 16u, 32u, 64u}) {
            const uint32_t iters = 4096 / b;
            for (bool credits : {false, true}) {
                auto s = run_x280_bench(X280_DB_MODE_BATCH_STREAM, {0}, 1, sz, b, iters, 8, credits, false);
                fmt::print(
                    "BENCH stream_1seat size={:5d} mode=batch{:<2d} credits={} gbps={:6.2f} ns_per_blk={:6.0f}\n",
                    sz, b, credits ? 1 : 0, s.agg_gbps, (s.wall_ms * 1e6) / s.total_blocks);
            }
        }
    }

    // 3. Scaling: 2 seats on 1 bank, 8 seats (8 banks x 1 NoC), 16 seats (8 banks x 2 NoCs) with 1 vs 4 X280 harts.
    fmt::print("\n=== 3. MULTI-SEAT & X280 HART SCALING (batch32, credits=1) ===\n");
    std::vector<uint32_t> seats_1bank_2 = {0, 1};
    std::vector<uint32_t> seats_8banks_1noc, seats_8banks_2noc;
    for (uint32_t b = 0; b < num_banks_; ++b) {
        seats_8banks_1noc.push_back(2 * b);
        seats_8banks_2noc.push_back(2 * b);
        seats_8banks_2noc.push_back(2 * b + 1);
    }
    struct ScaleCfg {
        const char* label;
        const std::vector<uint32_t>* seats;
        uint32_t harts;
        uint32_t recv_per_seat;
    };
    const std::array<ScaleCfg, 5> cfgs = {{
        {"1bank_2seats_1hart", &seats_1bank_2, 1, 4},
        {"8banks_8seats_1hart", &seats_8banks_1noc, 1, 8},
        {"8banks_8seats_4harts", &seats_8banks_1noc, 4, 8},
        {"8banks_16seats_1hart", &seats_8banks_2noc, 1, 4},
        {"8banks_16seats_4harts", &seats_8banks_2noc, 4, 4},
    }};
    for (uint32_t sz : {4352u, 13056u, 15232u, 17408u, 21760u, 24576u}) {
        for (const auto& cfg : cfgs) {
            auto s_dyn = run_x280_bench(
                X280_DB_MODE_BATCH_STREAM, *cfg.seats, cfg.harts, sz, /*batch=*/32, /*iters=*/256,
                cfg.recv_per_seat, /*credits=*/true, /*posted=*/true);
            auto s_pre = run_x280_bench(
                X280_DB_MODE_BATCH_PREBUILT, *cfg.seats, cfg.harts, sz, /*batch=*/32, /*iters=*/256,
                cfg.recv_per_seat, /*credits=*/true, /*posted=*/true);
            const double nb = cfg.seats->size() <= 2 ? 1.0 : static_cast<double>(num_banks_);
            fmt::print(
                "BENCH scale size={:5d} cfg={:<22s} dyn_gbps={:6.2f} ({:5.2f}/bank) pre_gbps={:6.2f} ({:5.2f}/bank)\n",
                sz, cfg.label, s_dyn.agg_gbps, s_dyn.agg_gbps / nb, s_pre.agg_gbps, s_pre.agg_gbps / nb);
            if (sz == 24576u && cfg.seats->size() == 16 && cfg.harts == 4) {
                const auto st_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_SEAT_TICKS, 16 * sizeof(uint64_t));
                std::array<uint64_t, 16> st{};
                std::memcpy(st.data(), st_raw.data(), sizeof(st));
                const double bytes_per_seat = 256.0 * 32.0 * sz;
                for (uint32_t i = 0; i < 16; ++i) {
                    const double sec = static_cast<double>(st[i]) / static_cast<double>(X280_MTIME_HZ);
                    const auto& seat = seats_.at((*cfg.seats)[i]);
                    fmt::print(
                        "  SEAT {:2d} bank={} noc={} drisc={} ms={:5.2f} gbps={:5.2f}\n",
                        i, seat.bank, seat.noc, seat.translated.str(), sec * 1e3,
                        sec > 0 ? bytes_per_seat / sec / 1e9 : 0.0);
                }
            }
        }
    }
}

TEST_F(X280DriscBenchHw, CoexistenceWithHostDgenClient) {
    // Compare solo vs concurrent:
    //   Slot 0 (Host): continuous 36864 B batch64 DRAM->DRAM copies on bank 0 NoC0 (d-gen workload)
    //   Slot 1 (X280): continuous 15232 B (FF1) and 4352 B (WO) batch32 DRAM->Tensix copies on SAME seat!
    fmt::print("\n=== 4. COEXISTENCE ON SAME SEAT (bank 0 NoC0, CHUNK_SIZE=24KB fairness) ===\n");
    auto& host_seat = host_client_->seat(0, 0);
    constexpr uint32_t kDgenSize = 36864u;
    std::vector<drisc::Copy> dgen_batch;
    dgen_batch.reserve(64);
    for (uint32_t j = 0; j < 64; ++j) {
        dgen_batch.push_back(drisc::Copy{
            host_client_->dram(0, kDramSrcBase + j * kDgenSize),
            host_client_->dram(0, (2ull << 30) + j * kDgenSize),
            kDgenSize});
    }

    // Measure solo host d-gen throughput first.
    {
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t batches = 0;
        while (std::chrono::steady_clock::now() - t0 < 500ms) {
            if (host_seat.issue_batch(dgen_batch).has_value()) {
                batches++;
            }
        }
        host_seat.drain(5s);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fmt::print(
            "BENCH coexist_solo_host   dgen_36KB_gbps={:6.2f} batches={}\n",
            static_cast<double>(batches) * 64.0 * kDgenSize / sec / 1e9, batches);
    }

    for (uint32_t x_sz : {4352u, 15232u}) {
        auto solo_x = run_x280_bench(X280_DB_MODE_BATCH_STREAM, {0}, 1, x_sz, 32, 1024, 8, true, false);
        fmt::print("BENCH coexist_solo_x280   size={:5d} x280_gbps={:6.2f}\n", x_sz, solo_x.agg_gbps);

        double host_gbps = 0.0;
        auto conc_x = run_x280_bench(
            X280_DB_MODE_BATCH_STREAM, {0}, 1, x_sz, 32, 1024, 8, true, false,
            [&](std::atomic<bool>& stop_flag) {
                const auto t0 = std::chrono::steady_clock::now();
                uint64_t batches = 0;
                while (!stop_flag.load(std::memory_order_relaxed)) {
                    if (host_seat.issue_batch(dgen_batch).has_value()) {
                        batches++;
                    }
                }
                host_seat.drain(5s);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                host_gbps = static_cast<double>(batches) * 64.0 * kDgenSize / sec / 1e9;
            });
        fmt::print(
            "BENCH coexist_concurrent  size={:5d} x280_gbps={:6.2f} ({:4.1f}% of solo) host_dgen_gbps={:6.2f}\n",
            x_sz, conc_x.agg_gbps, 100.0 * conc_x.agg_gbps / solo_x.agg_gbps, host_gbps);
    }
}

TEST_F(X280DriscBenchHw, PerBankAsymmetryDiag) {
    const auto& soc = umd_cluster_->get_soc_descriptor(chip_);
    constexpr uint32_t kSize = 24576u;
    constexpr uint32_t kBatch = 32u;
    constexpr uint32_t kIters = 256u;
    const double bytes_per_seat = double(kIters) * double(kBatch) * double(kSize);

    fmt::print("\n=== PER-BANK SOLO (1 bank, 2 seats, 24KB prebuilt) ===\n");
    for (uint32_t b = 0; b < num_banks_; ++b) {
        const std::vector<uint32_t> pair = {2 * b, 2 * b + 1};
        auto s = run_x280_bench(X280_DB_MODE_BATCH_PREBUILT, pair, 1, kSize, kBatch, kIters, 4, true, true);
        const auto st_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_SEAT_TICKS, 2 * sizeof(uint64_t));
        std::array<uint64_t, 2> st{};
        std::memcpy(st.data(), st_raw.data(), sizeof(st));
        const auto& s0 = seats_[2 * b];
        const auto& s1 = seats_[2 * b + 1];
        const auto l0 = soc.translate_coord_to(s0.translated, tt::CoordSystem::LOGICAL);
        const auto l1 = soc.translate_coord_to(s1.translated, tt::CoordSystem::LOGICAL);
        const double ms0 = double(st[0]) / double(X280_MTIME_HZ) * 1e3;
        const double ms1 = double(st[1]) / double(X280_MTIME_HZ) * 1e3;
        const double g0 = ms0 > 0 ? bytes_per_seat / (ms0 * 1e-3) / 1e9 : 0.0;
        const double g1 = ms1 > 0 ? bytes_per_seat / (ms1 * 1e-3) / 1e9 : 0.0;
        fmt::print(
            "SOLO bank={} agg={:5.2f} GB/s | noc0={} P{} ({:5.2f}ms {:5.2f}GB/s) | noc1={} P{} ({:5.2f}ms {:5.2f}GB/s)\n",
            b, s.agg_gbps, s0.translated.str(), l0.y + 1, ms0, g0, s1.translated.str(), l1.y + 1, ms1, g1);
    }

    fmt::print("\n=== ALL 8 BANKS (16 seats, 4 harts, 24KB & 15232B & 4352B prebuilt) ===\n");
    std::vector<uint32_t> all16, only_noc0, only_noc1;
    for (uint32_t i = 0; i < 2 * num_banks_; ++i) {
        all16.push_back(i);
        if ((i & 1u) == 0) {
            only_noc0.push_back(i);
        } else {
            only_noc1.push_back(i);
        }
    }
    fmt::print("=== SEAT & RECEIVER PHYSICAL NOC0 COORDS ===\n");
    for (uint32_t i = 0; i < 16; ++i) {
        const auto& s = seats_[i];
        const auto p = soc.translate_coord_to(s.translated, tt::CoordSystem::NOC0);
        std::string rstr;
        for (uint32_t r = 0; r < 4; ++r) {
            const auto rp = soc.translate_coord_to(tensix_translated_[i * 4 + r], tt::CoordSystem::NOC0);
            rstr += fmt::format("({},{}) ", rp.x, rp.y);
        }
        fmt::print("  seat {:2d} bank={} noc={} drisc_noc0=({:2d},{:2d}) -> recvs: {}\n", i, s.bank, s.noc, p.x, p.y, rstr);
    }
    {
        auto s0 = run_x280_bench(X280_DB_MODE_BATCH_PREBUILT, only_noc0, 4, kSize, kBatch, kIters, 4, true, true);
        auto s1 = run_x280_bench(X280_DB_MODE_BATCH_PREBUILT, only_noc1, 4, kSize, kBatch, kIters, 4, true, true);
        fmt::print("8x NOC0 ONLY (24KB): agg={:6.2f} GB/s ({:5.2f}/seat) wall={:5.2f}ms\n", s0.agg_gbps, s0.agg_gbps / 8.0, s0.wall_ms);
        fmt::print("8x NOC1 ONLY (24KB): agg={:6.2f} GB/s ({:5.2f}/seat) wall={:5.2f}ms\n", s1.agg_gbps, s1.agg_gbps / 8.0, s1.wall_ms);
        const auto st_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_SEAT_TICKS, 8 * sizeof(uint64_t));
        std::array<uint64_t, 8> st{};
        std::memcpy(st.data(), st_raw.data(), sizeof(st));
        for (uint32_t b = 0; b < 8; ++b) {
            const double ms = double(st[b]) / double(X280_MTIME_HZ) * 1e3;
            fmt::print("  NOC1-ONLY bank={} {:5.2f}ms ({:5.2f} GB/s)\n", b, ms, bytes_per_seat / (ms * 1e-3) / 1e9);
        }
    }
    for (uint32_t sz : {4352u, 13056u, 15232u, 24576u}) {
        auto s = run_x280_bench(X280_DB_MODE_BATCH_PREBUILT, all16, 4, sz, kBatch, kIters, 4, true, true);
        fmt::print("ALL16 size={:5d} agg={:6.2f} GB/s ({:5.2f}/bank) wall={:5.2f}ms\n", sz, s.agg_gbps, s.agg_gbps / 8.0, s.wall_ms);
        if (sz == 24576u || sz == 15232u) {
            const auto st_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_SEAT_TICKS, 16 * sizeof(uint64_t));
            std::array<uint64_t, 16> st{};
            std::memcpy(st.data(), st_raw.data(), sizeof(st));
            const double bps = double(kIters) * double(kBatch) * double(sz);
            for (uint32_t b = 0; b < num_banks_; ++b) {
                const auto& s0 = seats_[2 * b];
                const auto& s1 = seats_[2 * b + 1];
                const auto l0 = soc.translate_coord_to(s0.translated, tt::CoordSystem::LOGICAL);
                const auto l1 = soc.translate_coord_to(s1.translated, tt::CoordSystem::LOGICAL);
                const double ms0 = double(st[2 * b]) / double(X280_MTIME_HZ) * 1e3;
                const double ms1 = double(st[2 * b + 1]) / double(X280_MTIME_HZ) * 1e3;
                fmt::print(
                    "  bank={} noc0=P{} {:5.2f}ms ({:5.2f}GB/s) | noc1=P{} {:5.2f}ms ({:5.2f}GB/s)\n",
                    b, l0.y + 1, ms0, bps / (ms0 * 1e-3) / 1e9, l1.y + 1, ms1, bps / (ms1 * 1e-3) / 1e9);
            }
        }
    }
}

TEST_F(X280DriscBenchHw, Phase2RealTensixConsumerBench) {
    // Phase 2: Real 64-Tensix credit-paced consumer + X280 control plane + drisc_service generic CMD_BATCH.
    // Compares apples-to-apples against standalone tensor_prefetcher.cpp (test_prefetcher_BH_bw_bench.py):
    //   Llama-3.1-8B ring=64 (8 banks x 8 recv = 16 seats x 4 recv), 100 layers x 64 blocks = 6400 blocks/recv.
    const uint32_t unreserved_l1 =
        static_cast<uint32_t>(mesh_->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
    // Place SENT + ACK scratch 4 KB above unreserved base, and ring buffer 16 KB above (leaves >1.1 MB for 64x15KB!).
    const uint32_t sent_l1_addr = (unreserved_l1 + 0x1FFFu) & ~0xFFFu;
    const uint32_t ack_scratch_addr = sent_l1_addr + 0x1000u;
    const uint32_t ring_l1_base = (ack_scratch_addr + 0x3FFFu) & ~0x3FFFu;
    fmt::print(
        "\n=== PHASE 2: REAL 64-TENSIX CONSUMER (unreserved_l1={:#x} sent={:#x} ring={:#x}) ===\n",
        unreserved_l1, sent_l1_addr, ring_l1_base);

    const std::string kernel_path =
        "tt_metal/fabric/experimental/x280/tests/device/kernels/tensix_tp_consumer.cpp";

    auto run_real_consumer = [&](const char* label,
                                 uint32_t block_bytes,
                                 uint32_t window_blocks,
                                 uint32_t total_blocks,
                                 uint32_t batch_cap,
                                 bool verify,
                                 uint32_t credit_mode) -> BenchRunSummary {
        // 1. If verify, populate DRAM banks 0..7 with known block patterns (64 contiguous blocks).
        if (verify) {
            const uint32_t words_per_blk = block_bytes / 4u;
            std::vector<uint32_t> layer_buf(64u * words_per_blk, 0);
            for (uint32_t blk = 0; blk < 64u; ++blk) {
                layer_buf[blk * words_per_blk + 0] = 0xC0000000u | (blk << 16) | 0u;
                layer_buf[blk * words_per_blk + (words_per_blk >> 1)] =
                    0xC0000000u | (blk << 16) | (words_per_blk >> 1);
                layer_buf[blk * words_per_blk + words_per_blk - 1u] =
                    0xC0000000u | (blk << 16) | (words_per_blk - 1u);
            }
            const auto soc = drisc::soc_descriptor(*umd_cluster_, chip_);
            for (uint32_t b = 0; b < num_banks_; ++b) {
                const auto ep = soc.get_preferred_worker_core_for_dram_view(static_cast<int>(b), 0);
                const tt::umd::CoreCoord dc(ep.x, ep.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED);
                umd_cluster_->write_to_device(layer_buf.data(), layer_buf.size() * 4u, chip_, dc, kDramSrcBase);
                umd_cluster_->l1_membar(chip_, {dc});
            }
        }

        // 2. Zero SENT & ACK scratch on all 64 Tensix cores, and zero RECV_ACKS + CTRL_PAGES in X280 LIM.
        const std::array<uint32_t, 4> zeros4 = {0, 0, 0, 0};
        for (uint32_t i = 0; i < 64u; ++i) {
            umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], sent_l1_addr);
            umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], ack_scratch_addr);
        }
        umd_cluster_->l1_membar(chip_, {tensix_translated_.begin(), tensix_translated_.end()});

        std::vector<uint8_t> ctrl_zeros(X280_DB_OFF_BATCH_SLOTS - X280_DB_OFF_CTRL_PAGES, 0);
        tile_->write_available_lim(lim_base_ + X280_DB_OFF_CTRL_PAGES, ctrl_zeros);
        std::vector<uint8_t> ack_zeros(64u * 64u, 0);
        tile_->write_available_lim(lim_base_ + X280_DB_OFF_RECV_ACKS, ack_zeros);

        // 3. Build & launch 64-core Metal Program (non-blocking).
        std::set<tt::tt_metal::CoreRange> ranges;
        for (const auto& c : tensix_logical_) {
            ranges.insert(tt::tt_metal::CoreRange(c, c));
        }
        const tt::tt_metal::CoreRangeSet core_set(ranges);

        tt::tt_metal::Program program = tt::tt_metal::CreateProgram();
        const std::vector<uint32_t> ct_args = {
            block_bytes,
            window_blocks,
            total_blocks,
            verify ? 1u : 0u,
            0u,  // compute_cycles
            ring_l1_base,
            sent_l1_addr,
            ack_scratch_addr,
        };
        auto k = tt::tt_metal::CreateKernel(
            program,
            kernel_path,
            core_set,
            tt::tt_metal::DataMovementConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt::tt_metal::NOC::RISCV_0_default,
                .compile_args = ct_args});
        for (uint32_t seat_idx = 0; seat_idx < 16u; ++seat_idx) {
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t global_r = seat_idx * 4u + r;
                const uint32_t lim_ack_addr =
                    static_cast<uint32_t>(lim_base_ + X280_DB_OFF_RECV_ACKS + global_r * 64u);
                tt::tt_metal::SetRuntimeArgs(
                    program, k, tensix_logical_[global_r], {lim_ack_addr, global_r, l2cpu_noc0_x_, l2cpu_noc0_y_});
            }
        }
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_->shape()), std::move(program));

        // 4. Attach X280 slots on all 16 DRISC seats and prepare X280 args.
        std::vector<std::unique_ptr<X280SeatAttachment>> attachments;
        attachments.reserve(16);
        const uint32_t gen = ++gen_counter_;

        x280_db_args_t args{};
        args.magic = X280_DB_MAGIC;
        args.mode = X280_DB_MODE_CREDIT_STREAM;
        args.num_seats = 16u;
        args.num_harts = 4u;
        args.block_bytes = block_bytes;
        args.batch_size = batch_cap;
        args.num_iters = total_blocks;
        args.send_credits = credit_mode;
        args.recv_ring_blocks = window_blocks;
        args.recv_sent_l1_addr = sent_l1_addr;
        args.posted_drisc_tlb = 1u;
        args.dram_src_base = kDramSrcBase;
        args.dram_src_stride = block_bytes;
        args.recv_l1_base = ring_l1_base;
        args.lim_base_addr = lim_base_;

        for (uint32_t i = 0; i < 16u; ++i) {
            const drisc::Seat& seat = seats_.at(i);
            const uint64_t ctrl_addr = lim_base_ + X280_DB_OFF_CTRL_PAGES + i * sizeof(x280_db_ctrl_page_t);
            attachments.push_back(std::make_unique<X280SeatAttachment>(
                *umd_cluster_, chip_, seat, kX280Slot, gen, ctrl_addr, l2cpu_xy_[seat.noc]));

            auto& sd = args.seats[i];
            sd.drisc_tx = static_cast<uint32_t>(seat.translated.x);
            sd.drisc_ty = static_cast<uint32_t>(seat.translated.y);
            sd.slot = kX280Slot;
            sd.noc = seat.noc;
            sd.queue_l1_addr = dabi::L1CommandBlockLayout::command_queue_addr(kX280Slot);
            sd.doorbell_l1_addr = dabi::L1CommandBlockLayout::doorbell_addr(kX280Slot);
            sd.bank_noc_xy = seat.bank_endpoint;
            sd.l2cpu_noc_xy = l2cpu_xy_[seat.noc];
            sd.num_receivers = 4u;
            sd.hart_owner = i % 4u;
            sd.initial_doorbell = 0u;
            for (uint32_t r = 0; r < 4u; ++r) {
                const auto& tc = tensix_translated_[i * 4u + r];
                sd.recv_tx[r] = static_cast<uint32_t>(tc.x);
                sd.recv_ty[r] = static_cast<uint32_t>(tc.y);
                sd.recv_noc_xy[r] = dabi::noc_xy(static_cast<uint32_t>(tc.x), static_cast<uint32_t>(tc.y));
            }
        }
        write_lim_aligned(lim_base_ + X280_DB_OFF_ARGS, &args, sizeof(args));

        // 5. Enqueue Tensix consumers first (they park on *sent_ptr > 0), then launch X280!
        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, /*blocking=*/false);
        std::this_thread::sleep_for(5ms);  // let Tensix kernels boot & park on wait_front

        const uint64_t run_val = ++run_counter_;
        const size_t aligned_args_bytes = (sizeof(args) + 63u) & ~63u;
        const auto enqueued = runtime_->enqueue(
            *tile_,
            ActiveRunRequest{
                .image_path = image_path_,
                .run_value = run_val,
                .args_addr = lim_base_,
                .args_bytes = aligned_args_bytes});
        EXPECT_TRUE(static_cast<bool>(enqueued.session)) << x280::describe(enqueued);
        const auto waited = runtime_->session(enqueued.session).wait_until_result_ready(30s);
        const auto cleaned = runtime_->cleanup(enqueued.session, 10s);
        distributed::Finish(mesh_->mesh_command_queue());
        EXPECT_TRUE(waited.succeeded()) << x280::describe(waited);
        EXPECT_TRUE(cleaned.cleaned_up()) << x280::describe(cleaned);
        attachments.clear();

        // 6. Verify 0 payload errors across all 64 Tensix cores when verify=true.
        if (verify) {
            uint32_t total_errs = 0;
            for (uint32_t i = 0; i < 64u; ++i) {
                uint32_t scratch[3] = {0, 0, 0};
                umd_cluster_->read_from_device(scratch, chip_, tensix_translated_[i], ack_scratch_addr, 12);
                EXPECT_EQ(scratch[0], total_blocks) << "core " << i << " did not finish all blocks";
                EXPECT_EQ(scratch[1], 0u) << "core " << i << " payload mismatch errors=" << scratch[1];
                total_errs += scratch[1];
            }
            EXPECT_EQ(total_errs, 0u);
        }

        // 7. Read X280 results & compute aggregate push BW.
        const auto raw = tile_->read_available_lim(
            lim_base_ + X280_DB_OFF_RESULTS, 4 * sizeof(x280_db_hart_result_t));
        std::array<x280_db_hart_result_t, 4> results{};
        std::memcpy(results.data(), raw.data(), sizeof(results));

        BenchRunSummary sum{};
        uint64_t max_wall_ticks = 0;
        for (uint32_t h = 0; h < 4; ++h) {
            EXPECT_EQ(results[h].status, X280_DB_STATUS_OK);
            max_wall_ticks = std::max(max_wall_ticks, results[h].wall_ticks);
            sum.total_bytes += results[h].total_bytes;
            sum.total_blocks += results[h].total_blocks;
            sum.total_cmds += results[h].total_cmds;
        }
        const double wall_sec = static_cast<double>(max_wall_ticks) / static_cast<double>(X280_MTIME_HZ);
        sum.wall_ms = wall_sec * 1e3;
        sum.agg_gbps = wall_sec > 0.0 ? (static_cast<double>(sum.total_bytes) / wall_sec / 1e9) : 0.0;
        fmt::print(
            "PHASE2 {:<22s} blk={:5d} win={:2d} mode={} wall={:6.2f}ms bytes={:5.2f}GB agg_bw={:6.2f} GB/s ({:5.2f}/bank) batches={}\n",
            label, block_bytes, window_blocks, credit_mode,
            sum.wall_ms, double(sum.total_bytes) / 1e9, sum.agg_gbps, sum.agg_gbps / 8.0, sum.total_cmds);
        return sum;
    };

    // 1. End-to-end 64-core payload + credit correctness check (both coalesced WO and FF1).
    run_real_consumer("VERIFY_WO_win4",  4352u, 4u, 128u, 16u, /*verify=*/true, /*mode=*/1u);
    run_real_consumer("VERIFY_FF1_win4", 15232u, 4u, 128u, 16u, /*verify=*/true, /*mode=*/1u);

    // 2. Apples-to-apples Llama-3.1-8B 100-layer BW sweep (6400 blocks/receiver = 6.24 / 5.35 / 1.78 GB).
    constexpr uint32_t kLayers100 = 6400u;
    // Batched (window=64): dynamic vs prebuilt (isolates X280 LIM cmd-build vs credit loop!)
    run_real_consumer("FF1_win64_dyn",     15232u, 64u, kLayers100, 64u, false, 1u);
    run_real_consumer("FF1_win64_pre",     15232u, 64u, kLayers100, 64u, false, 3u);
    run_real_consumer("QKV_win64_dyn",     13056u, 64u, kLayers100, 64u, false, 1u);
    run_real_consumer("QKV_win64_pre",     13056u, 64u, kLayers100, 64u, false, 3u);
    run_real_consumer("WO_win64_dyn",       4352u, 64u, kLayers100, 64u, false, 1u);
    run_real_consumer("WO_win64_pre",       4352u, 64u, kLayers100, 64u, false, 3u);

    // Streaming (window=4): dynamic vs prebuilt
    run_real_consumer("FF1_win4_dyn_b16",  15232u,  4u, kLayers100, 16u, false, 1u);
    run_real_consumer("FF1_win4_pre_b16",  15232u,  4u, kLayers100, 16u, false, 3u);
    run_real_consumer("FF1_win4_pre_b8",   15232u,  4u, kLayers100,  8u, false, 3u);
    run_real_consumer("QKV_win4_pre_b16",  13056u,  4u, kLayers100, 16u, false, 3u);
    run_real_consumer("WO_win4_pre_b16",    4352u,  4u, kLayers100, 16u, false, 3u);

    // Ultra-tight double-buffer (window=2): prebuilt
    run_real_consumer("FF1_win2_pre_b8",   15232u,  2u, kLayers100,  8u, false, 3u);
    run_real_consumer("FF1_win2_pre_b4",   15232u,  2u, kLayers100,  4u, false, 3u);
}

TEST_F(X280DriscBenchHw, Phase2PathBDirectCreditsBench) {
    // Path B: X280 sends 1 CMD_STREAM per seat; 64 Tensix consumers push ACKED credits directly to DRISC L1;
    // DRISC paces transfers on the shared 96 KB BounceArena + 24 KB fairness scheduler and pushes SENT directly!
    const uint32_t unreserved_l1 =
        static_cast<uint32_t>(mesh_->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
    const uint32_t sent_l1_addr = (unreserved_l1 + 0x1FFFu) & ~0xFFFu;
    const uint32_t ack_scratch_addr = sent_l1_addr + 0x1000u;
    const uint32_t ring_l1_base = (ack_scratch_addr + 0x3FFFu) & ~0x3FFFu;
    const std::string kernel_path =
        "tt_metal/fabric/experimental/x280/tests/device/kernels/tensix_tp_consumer.cpp";

    fmt::print("\n=== PHASE 2 PATH B: DIRECT TENSIX <-> DRISC CREDITS (1 CMD_STREAM, SHARED 96KB ARENA) ===\n");

    auto run_path_b = [&](const char* label,
                          uint32_t block_bytes,
                          uint32_t window_blocks,
                          uint32_t total_blocks,
                          uint32_t max_coalesce,
                          bool verify,
                          bool with_host_dgen = false,
                          uint32_t num_streams = 1u,
                          uint32_t max_inflight_streams = 1u) -> BenchRunSummary {
        if (verify) {
            const uint32_t words_per_blk = block_bytes / 4u;
            std::vector<uint32_t> layer_buf(64u * words_per_blk, 0);
            for (uint32_t blk = 0; blk < 64u; ++blk) {
                layer_buf[blk * words_per_blk + 0] = 0xC0000000u | (blk << 16) | 0u;
                layer_buf[blk * words_per_blk + (words_per_blk >> 1)] =
                    0xC0000000u | (blk << 16) | (words_per_blk >> 1);
                layer_buf[blk * words_per_blk + words_per_blk - 1u] =
                    0xC0000000u | (blk << 16) | (words_per_blk - 1u);
            }
            const auto soc = drisc::soc_descriptor(*umd_cluster_, chip_);
            for (uint32_t b = 0; b < num_banks_; ++b) {
                const auto ep = soc.get_preferred_worker_core_for_dram_view(static_cast<int>(b), 0);
                const tt::umd::CoreCoord dc(ep.x, ep.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED);
                umd_cluster_->write_to_device(layer_buf.data(), layer_buf.size() * 4u, chip_, dc, kDramSrcBase);
                umd_cluster_->l1_membar(chip_, {dc});
            }
        }

        const std::array<uint32_t, 4> zeros4 = {0, 0, 0, 0};
        for (uint32_t i = 0; i < 64u; ++i) {
            umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], sent_l1_addr);
            umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], ack_scratch_addr);
        }
        umd_cluster_->l1_membar(chip_, {tensix_translated_.begin(), tensix_translated_.end()});

        std::vector<uint8_t> ctrl_zeros(X280_DB_OFF_BATCH_SLOTS - X280_DB_OFF_CTRL_PAGES, 0);
        tile_->write_available_lim(lim_base_ + X280_DB_OFF_CTRL_PAGES, ctrl_zeros);

        // Build 64-core Tensix consumer writing ACKED directly to its DRISC seat's L1 over NoC0!
        std::set<tt::tt_metal::CoreRange> ranges;
        for (const auto& c : tensix_logical_) {
            ranges.insert(tt::tt_metal::CoreRange(c, c));
        }
        const tt::tt_metal::CoreRangeSet core_set(ranges);
        tt::tt_metal::Program program = tt::tt_metal::CreateProgram();
        const std::vector<uint32_t> ct_args = {
            block_bytes,
            window_blocks,
            total_blocks,
            verify ? 1u : 0u,
            0u,
            ring_l1_base,
            sent_l1_addr,
            ack_scratch_addr,
        };
        auto k = tt::tt_metal::CreateKernel(
            program,
            kernel_path,
            core_set,
            tt::tt_metal::DataMovementConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt::tt_metal::NOC::RISCV_0_default,
                .compile_args = ct_args});
        for (uint32_t seat_idx = 0; seat_idx < 16u; ++seat_idx) {
            const drisc::Seat& seat = seats_.at(seat_idx);
            const uint32_t drisc_x = static_cast<uint32_t>(seat.translated.x);
            const uint32_t drisc_y = static_cast<uint32_t>(seat.translated.y);
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t global_r = seat_idx * 4u + r;
                const uint32_t drisc_ack_addr = l1::stream_ack_addr(kX280Slot, r);
                tt::tt_metal::SetRuntimeArgs(
                    program, k, tensix_logical_[global_r], {drisc_ack_addr, global_r, drisc_x, drisc_y});
            }
        }
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_->shape()), std::move(program));

        std::vector<std::unique_ptr<X280SeatAttachment>> attachments;
        attachments.reserve(16);
        const uint32_t gen = ++gen_counter_;

        x280_db_args_t args{};
        args.magic = X280_DB_MAGIC;
        args.mode = X280_DB_MODE_PATH_B_STREAM;
        args.num_seats = 16u;
        args.num_harts = 4u;
        args.block_bytes = block_bytes;
        args.batch_size = max_coalesce;
        args.num_iters = total_blocks;
        args.send_credits = num_streams;  // Path B: number of back-to-back CMD_STREAM tensors
        args.recv_ring_blocks = window_blocks;
        args.recv_sent_l1_addr = sent_l1_addr;
        args.posted_drisc_tlb = 0u;  // strict ordering: StreamDesc + ack zeroing must land before doorbell!
        args.pad0 = max_inflight_streams;  // Path B: 1 = sequential handoff, 2..4 = pipelined desc ring
        args.dram_src_base = kDramSrcBase;
        args.dram_src_stride = block_bytes;
        args.recv_l1_base = ring_l1_base;
        args.lim_base_addr = lim_base_;

        for (uint32_t i = 0; i < 16u; ++i) {
            const drisc::Seat& seat = seats_.at(i);
            const uint64_t ctrl_addr = lim_base_ + X280_DB_OFF_CTRL_PAGES + i * sizeof(x280_db_ctrl_page_t);
            attachments.push_back(std::make_unique<X280SeatAttachment>(
                *umd_cluster_, chip_, seat, kX280Slot, gen, ctrl_addr, l2cpu_xy_[seat.noc]));

            auto& sd = args.seats[i];
            sd.drisc_tx = static_cast<uint32_t>(seat.translated.x);
            sd.drisc_ty = static_cast<uint32_t>(seat.translated.y);
            sd.slot = kX280Slot;
            sd.noc = seat.noc;
            sd.queue_l1_addr = dabi::L1CommandBlockLayout::command_queue_addr(kX280Slot);
            sd.doorbell_l1_addr = dabi::L1CommandBlockLayout::doorbell_addr(kX280Slot);
            sd.stream_desc_l1_addr = l1::stream_desc_addr(kX280Slot);
            sd.bank_noc_xy = seat.bank_endpoint;
            sd.l2cpu_noc_xy = l2cpu_xy_[seat.noc];
            sd.num_receivers = 4u;
            sd.hart_owner = i % 4u;
            sd.initial_doorbell = 0u;
            for (uint32_t r = 0; r < 4u; ++r) {
                const auto& tc = tensix_translated_[i * 4u + r];
                sd.recv_tx[r] = static_cast<uint32_t>(tc.x);
                sd.recv_ty[r] = static_cast<uint32_t>(tc.y);
                sd.recv_noc_xy[r] = dabi::noc_xy(static_cast<uint32_t>(tc.x), static_cast<uint32_t>(tc.y));
            }
        }
        write_lim_aligned(lim_base_ + X280_DB_OFF_ARGS, &args, sizeof(args));

        // Optional concurrent host d-gen 36.9 KB copies on bank 0 NoC0 (slot 0) sharing the SAME 96 KB arena!
        std::atomic<bool> stop_host{false};
        double host_gbps = 0.0;
        std::thread host_thread;
        if (with_host_dgen) {
            auto& host_seat = host_client_->seat(0, 0);
            constexpr uint32_t kDgenSize = 36864u;
            std::vector<drisc::Copy> dgen_batch;
            dgen_batch.reserve(64);
            for (uint32_t j = 0; j < 64; ++j) {
                dgen_batch.push_back(drisc::Copy{
                    host_client_->dram(0, kDramSrcBase + j * kDgenSize),
                    host_client_->dram(0, (2ull << 30) + j * kDgenSize),
                    kDgenSize});
            }
            host_thread = std::thread([&, dgen_batch]() {
                const auto t0 = std::chrono::steady_clock::now();
                uint64_t batches = 0;
                while (!stop_host.load(std::memory_order_relaxed)) {
                    if (host_seat.issue_batch(dgen_batch).has_value()) {
                        batches++;
                    }
                }
                host_seat.drain(5s);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                host_gbps = static_cast<double>(batches) * 64.0 * kDgenSize / sec / 1e9;
            });
            std::this_thread::sleep_for(3ms);
        }

        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, /*blocking=*/false);
        std::this_thread::sleep_for(5ms);

        const uint64_t run_val = ++run_counter_;
        const size_t aligned_args_bytes = (sizeof(args) + 63u) & ~63u;
        const auto enqueued = runtime_->enqueue(
            *tile_,
            ActiveRunRequest{
                .image_path = image_path_,
                .run_value = run_val,
                .args_addr = lim_base_,
                .args_bytes = aligned_args_bytes});
        EXPECT_TRUE(static_cast<bool>(enqueued.session)) << x280::describe(enqueued);
        const auto waited = runtime_->session(enqueued.session).wait_until_result_ready(3s);
        if (!waited.succeeded()) {
            for (uint32_t s = 0; s < 16u; ++s) {
                const auto cp_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_CTRL_PAGES + s * sizeof(x280_db_ctrl_page_t), 8);
                uint32_t dc = 0;
                std::memcpy(&dc, cp_raw.data(), 4);
                if (dc == 1u) continue;
                fmt::print(stderr, "  STUCK seat {:2d} (b={} n={}) done={}:", s, seats_[s].bank, seats_[s].noc, dc);
                for (uint32_t r = 0; r < 4u; ++r) {
                    uint32_t d_ack = 0, d_sent = 0, r_sent = 0, r_ack = 0;
                    umd_cluster_->read_from_device(&d_ack, chip_, seats_[s].translated, MEM_DRISC_L1_NOC_OFFSET + l1::stream_ack_addr(kX280Slot, r), 4);
                    umd_cluster_->read_from_device(&d_sent, chip_, seats_[s].translated, MEM_DRISC_L1_NOC_OFFSET + l1::stream_sent_scratch_addr(kX280Slot, r), 4);
                    umd_cluster_->read_from_device(&r_sent, chip_, tensix_translated_[s * 4 + r], sent_l1_addr, 4);
                    umd_cluster_->read_from_device(&r_ack, chip_, tensix_translated_[s * 4 + r], ack_scratch_addr, 4);
                    fmt::print(stderr, " r{}(da={} ds={} rs={} ra={})", r, d_ack, d_sent, r_sent, r_ack);
                }
                fmt::print(stderr, "\n");
            }
            std::fflush(stderr);
            runtime_->cleanup(enqueued.session, 5s);
            ADD_FAILURE() << "Path B timed out on " << label;
            return {};
        }
        stop_host.store(true, std::memory_order_relaxed);
        if (host_thread.joinable()) {
            host_thread.join();
        }
        const auto cleaned = runtime_->cleanup(enqueued.session, 10s);
        distributed::Finish(mesh_->mesh_command_queue());
        EXPECT_TRUE(waited.succeeded()) << x280::describe(waited);
        EXPECT_TRUE(cleaned.cleaned_up()) << x280::describe(cleaned);
        attachments.clear();

        if (verify) {
            uint32_t total_errs = 0;
            for (uint32_t i = 0; i < 64u; ++i) {
                uint32_t scratch[3] = {0, 0, 0};
                umd_cluster_->read_from_device(scratch, chip_, tensix_translated_[i], ack_scratch_addr, 12);
                EXPECT_EQ(scratch[0], total_blocks) << "core " << i << " did not finish all blocks";
                EXPECT_EQ(scratch[1], 0u) << "core " << i << " payload mismatch errors=" << scratch[1];
                total_errs += scratch[1];
            }
            EXPECT_EQ(total_errs, 0u);
        }

        const auto raw = tile_->read_available_lim(
            lim_base_ + X280_DB_OFF_RESULTS, 4 * sizeof(x280_db_hart_result_t));
        std::array<x280_db_hart_result_t, 4> results{};
        std::memcpy(results.data(), raw.data(), sizeof(results));

        BenchRunSummary sum{};
        uint64_t max_wall_ticks = 0;
        for (uint32_t h = 0; h < 4; ++h) {
            EXPECT_EQ(results[h].status, X280_DB_STATUS_OK);
            max_wall_ticks = std::max(max_wall_ticks, results[h].wall_ticks);
            sum.total_bytes += results[h].total_bytes;
            sum.total_blocks += results[h].total_blocks;
            sum.total_cmds += results[h].total_cmds;
        }
        const double wall_sec = static_cast<double>(max_wall_ticks) / static_cast<double>(X280_MTIME_HZ);
        sum.wall_ms = wall_sec * 1e3;
        sum.agg_gbps = wall_sec > 0.0 ? (static_cast<double>(sum.total_bytes) / wall_sec / 1e9) : 0.0;

        // Also read seat 0 completion time for coexistence reporting.
        const auto st_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_SEAT_TICKS, 16 * sizeof(uint64_t));
        std::array<uint64_t, 16> st{};
        std::memcpy(st.data(), st_raw.data(), sizeof(st));
        const double s0_sec = static_cast<double>(st[0]) / static_cast<double>(X280_MTIME_HZ);
        const double s0_gbps = s0_sec > 0 ? (double(total_blocks) * 4.0 * block_bytes / s0_sec / 1e9) : 0.0;

        if (with_host_dgen) {
            fmt::print(
                "PATH_B {:<22s} blk={:5d} win={:2d} wall={:6.2f}ms agg={:6.2f} GB/s | seat0_stream={:5.2f} GB/s + host_dgen={:5.2f} GB/s\n",
                label, block_bytes, window_blocks, sum.wall_ms, sum.agg_gbps, s0_gbps, host_gbps);
        } else {
            uint32_t pf[16] = {};
            umd_cluster_->read_from_device(pf, chip_, seats_[0].translated, MEM_DRISC_L1_NOC_OFFSET + l1::PROF_BLOCK_ADDR, 64);
            const double tx = pf[3] ? double(pf[3]) : 1.0;
            fmt::print(
                "PATH_B {:<18s} blk={:5d} win={:2d} agg={:6.2f}GB/s | cyc={:4.0f} | ret={:3.0f}(poll={:2.0f} at={:2.0f}) acc={:3.0f}(carve={:3.0f} dma={:3.0f}) iss={:3.0f}(dpoll={:2.0f} wr={:2.0f})\n",
                label, block_bytes, window_blocks, sum.agg_gbps,
                pf[1] / tx,
                pf[4] / tx, pf[12] / tx, pf[5] / tx,
                pf[6] / tx, pf[9] / tx, pf[8] / tx,
                pf[7] / tx, pf[10] / tx, pf[11] / tx);
        }
        return sum;
    };

    // 1. 64-core adversarial credit-vs-data ordering & payload verification (0xDEADBEEF poison + tail-word-first):
    //    - Single-packet tight window (FF1 15.2 KB win=2, 2048 blks/core = 131k blocks)
    //    - Multi-packet >16 KB coalesced posted write (WO 4x4.35 KB = 17.4 KB win=4 c4, 131k blocks)
    //    - Same-seat coexistence under host d-gen NIU contention (FF1 15.2 KB win=4, 131k blocks)
    run_path_b("VERIFY_RACE_WO_c4",   4352u, 4u, 2048u, 4u, /*verify=*/true);
    if (HasFailure()) return;
    run_path_b("VERIFY_RACE_FF1_w2", 15232u, 2u, 2048u, 0u, /*verify=*/true);
    if (HasFailure()) return;
    run_path_b("VERIFY_RACE_COEX",   15232u, 4u, 2048u, 0u, /*verify=*/true, /*with_host_dgen=*/true);
    if (HasFailure()) return;

    // 2. Llama-3.1-8B 100-layer apples-to-apples BW sweep (6400 blocks/recv = 6.24 / 5.35 / 1.78 GB)
    constexpr uint32_t kLayers100 = 6400u;
    // Batched (win=64): compare directly vs standalone TP (467.4 / 463.9 / 449.7 GB/s)
    run_path_b("FF1_batched_win64", 15232u, 64u, kLayers100, 0u, false);
    run_path_b("QKV_batched_win64", 13056u, 64u, kLayers100, 0u, false);
    run_path_b("WO_batched_win64",   4352u, 64u, kLayers100, 0u, false);

    // Streaming (win=4): compare directly vs standalone TP streaming (426.7 / 420.4 / 299.3 GB/s)
    run_path_b("FF1_stream_win4",   15232u,  4u, kLayers100, 0u, false);
    run_path_b("QKV_stream_win4",   13056u,  4u, kLayers100, 0u, false);
    run_path_b("WO_stream_win4_c2",  4352u,  4u, kLayers100, 2u, false);
    run_path_b("WO_stream_win4_c4",  4352u,  4u, kLayers100, 4u, false);
    run_path_b("WO_stream_win4_c1",  4352u,  4u, kLayers100, 1u, false);

    // Ultra-tight double-buffer (win=2)
    run_path_b("FF1_stream_win2",   15232u,  2u, kLayers100, 0u, false);
    run_path_b("QKV_stream_win2",   13056u,  2u, kLayers100, 0u, false);
    run_path_b("WO_stream_win2_c1",  4352u,  2u, kLayers100, 1u, false);

    // Coexistence on SAME seat (bank 0 NoC0): Path B FF1 streaming + Host d-gen 36.9 KB copies!
    run_path_b("COEXIST_FF1_win4",  15232u,  4u, kLayers100, 0u, false, /*with_host_dgen=*/true);

    // 3. Back-to-back multi-tensor CMD_STREAM transition latency (100 tensors x 64 blocks = 6400 total blocks):
    //    Compare 1x6400 baseline vs 100x64 sequential (wait done_count) vs 100x64 pipelined (4-deep desc ring)!
    run_path_b("VERIFY_100x64_pipe", 15232u, 4u, kLayers100, 0u, /*verify=*/true, false, 100u, 4u);
    if (HasFailure()) return;
    const auto ff1_1cmd = run_path_b("FF1_1x6400_ref",  15232u, 4u, kLayers100, 0u, false, false, 1u, 1u);
    const auto ff1_seq  = run_path_b("FF1_100x64_seq",  15232u, 4u, kLayers100, 0u, false, false, 100u, 1u);
    const auto ff1_pipe = run_path_b("FF1_100x64_pipe", 15232u, 4u, kLayers100, 0u, false, false, 100u, 4u);
    const auto wo_1cmd  = run_path_b("WO_1x6400_ref",    4352u, 4u, kLayers100, 4u, false, false, 1u, 1u);
    const auto wo_seq   = run_path_b("WO_100x64_seq",    4352u, 4u, kLayers100, 4u, false, false, 100u, 1u);
    const auto wo_pipe  = run_path_b("WO_100x64_pipe",   4352u, 4u, kLayers100, 4u, false, false, 100u, 4u);
    fmt::print(
        "\n=== MULTI-TENSOR CMD_STREAM TRANSITION SUMMARY (99 transitions over 100 tensors) ===\n"
        "  FF1 (15.2 KB, win=4): 1-cmd={:.2f}ms ({:.1f} GB/s) | seq={:.2f}ms ({:.1f} GB/s, {:.2f} us/trans) | pipe4={:.2f}ms ({:.1f} GB/s, {:.2f} us/trans)\n"
        "  WO  ( 4.4 KB, w4c4 ): 1-cmd={:.2f}ms ({:.1f} GB/s) | seq={:.2f}ms ({:.1f} GB/s, {:.2f} us/trans) | pipe4={:.2f}ms ({:.1f} GB/s, {:.2f} us/trans)\n",
        ff1_1cmd.wall_ms, ff1_1cmd.agg_gbps,
        ff1_seq.wall_ms, ff1_seq.agg_gbps, (ff1_seq.wall_ms - ff1_1cmd.wall_ms) * 1e3 / 99.0,
        ff1_pipe.wall_ms, ff1_pipe.agg_gbps, (ff1_pipe.wall_ms - ff1_1cmd.wall_ms) * 1e3 / 99.0,
        wo_1cmd.wall_ms, wo_1cmd.agg_gbps,
        wo_seq.wall_ms, wo_seq.agg_gbps, (wo_seq.wall_ms - wo_1cmd.wall_ms) * 1e3 / 99.0,
        wo_pipe.wall_ms, wo_pipe.agg_gbps, (wo_pipe.wall_ms - wo_1cmd.wall_ms) * 1e3 / 99.0);
}

TEST_F(X280DriscBenchHw, Phase3MoeUnifiedStreamBench) {
    // Option 1: Unified CMD_STREAM + indirect loads[] + contiguous scatter (fan=1/2/4) inside drisc_service,
    // sharing the 96 KB BounceArena & 24 KB fairness scheduler across all 16 seats / 64 Tensix gate/up cores.
    const uint32_t unreserved_l1 =
        static_cast<uint32_t>(mesh_->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
    const uint32_t sent_l1_addr = (unreserved_l1 + 0x1FFFu) & ~0xFFFu;
    const uint32_t ack_scratch_addr = sent_l1_addr + 0x1000u;
    const uint32_t ring_l1_base = (ack_scratch_addr + 0x3FFFu) & ~0x3FFFu;
    const std::string kernel_path =
        "tt_metal/fabric/experimental/x280/tests/device/kernels/tensix_tp_consumer.cpp";

    struct MoeModelSpec {
        const char* name;
        uint32_t blk_bytes;
        uint32_t per_e;
        uint32_t n_load;
        uint32_t window_blocks;
    };
    // Exact Galaxy 8x4 per-chip gate/up geometry from moe-glx (BFP4 576B/tile, kKBlk=8, 8 cores/bank = 4/seat):
    const std::array<MoeModelSpec, 3> models = {{
        {"glm53_flash",  9216u, 16u,  9u, 32u},  // H=4096, I=2048, E=288/32=9,  144 chunks/seat, 84.93 MB/chip
        {"glm53",        9216u, 24u,  8u, 48u},  // H=6144, I=2048, E=256/32=8,  192 chunks/seat, 113.25 MB/chip
        {"k3",          13824u, 14u, 28u, 28u},  // H=3584, I=3072, E=896/32=28, 392 chunks/seat, 346.82 MB/chip
    }};

    auto make_loads = [](uint32_t n_load, bool pinned) {
        std::vector<uint32_t> loads(n_load);
        for (uint32_t l = 0; l < n_load; ++l) {
            // Bijective non-sequential permutation (gcd(5, 9)=gcd(5, 8)=gcd(5, 28)=1) simulating dynamic routing order.
            const uint32_t exp_id = (l * 5u + 3u) % n_load;
            const uint32_t reg = pinned ? (l == 0u ? 0u : 1u) : (l & 1u);
            loads[l] = (exp_id & 0xFFu) | ((reg & 0xFFu) << 8);
        }
        return loads;
    };

    auto init_moe_dram = [&](const MoeModelSpec& m) {
        const uint32_t chunk_stride = 8u * m.blk_bytes;
        const uint32_t total_chunks = m.n_load * m.per_e;
        const uint32_t bank_bytes = total_chunks * chunk_stride;
        const uint32_t words_per_blk = m.blk_bytes / 4u;
        std::vector<uint32_t> buf(bank_bytes / 4u, 0u);
        for (uint32_t e = 0; e < m.n_load; ++e) {
            for (uint32_t ce = 0; ce < m.per_e; ++ce) {
                const uint32_t chunk_word_base = (e * m.per_e + ce) * (chunk_stride / 4u);
                for (uint32_t r = 0; r < 8u; ++r) {
                    const uint32_t wbase = chunk_word_base + r * words_per_blk;
                    const uint32_t tag =
                        0xA0000000u | ((e & 0x3Fu) << 22) | ((ce & 0x1Fu) << 17) | ((r & 0x7u) << 14);
                    buf[wbase + 0u] = tag | 0u;
                    buf[wbase + (words_per_blk >> 1)] = tag | ((words_per_blk >> 1) & 0x3FFFu);
                    buf[wbase + words_per_blk - 1u] = tag | ((words_per_blk - 1u) & 0x3FFFu);
                }
            }
        }
        const auto soc = drisc::soc_descriptor(*umd_cluster_, chip_);
        for (uint32_t b = 0; b < num_banks_; ++b) {
            const auto ep = soc.get_preferred_worker_core_for_dram_view(static_cast<int>(b), 0);
            const tt::umd::CoreCoord dc(ep.x, ep.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED);
            umd_cluster_->write_to_device(buf.data(), buf.size() * 4u, chip_, dc, kDramSrcBase);
            umd_cluster_->l1_membar(chip_, {dc});
        }
    };

    fmt::print("\n=== PHASE 3 OPTION 1: UNIFIED CMD_STREAM + LOADS[] + SCATTER (MoE Flash / GLM / K3) ===\n");

    auto run_moe = [&](const char* label,
                       const MoeModelSpec& m,
                       uint32_t fan,
                       uint32_t num_calls,
                       bool verify,
                       bool pinned = false,
                       uint32_t num_harts = 4u,
                       bool with_host_dgen = false,
                       bool steady_state_desc = false) {
        const auto loads = make_loads(m.n_load, pinned);
        const uint32_t window = pinned ? m.per_e : m.window_blocks;
        const uint32_t chunks_per_call = m.n_load * m.per_e;
        const uint32_t total_blocks = num_calls * chunks_per_call;
        const uint32_t chunk_stride = 8u * m.blk_bytes;

        const std::array<uint32_t, 4> zeros4 = {0, 0, 0, 0};
        for (uint32_t i = 0; i < 64u; ++i) {
            umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], sent_l1_addr);
            umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], ack_scratch_addr);
        }
        umd_cluster_->l1_membar(chip_, {tensix_translated_.begin(), tensix_translated_.end()});

        std::vector<uint8_t> ctrl_zeros(X280_DB_OFF_BATCH_SLOTS - X280_DB_OFF_CTRL_PAGES, 0);
        tile_->write_available_lim(lim_base_ + X280_DB_OFF_CTRL_PAGES, ctrl_zeros);

        std::set<tt::tt_metal::CoreRange> ranges;
        for (const auto& c : tensix_logical_) {
            ranges.insert(tt::tt_metal::CoreRange(c, c));
        }
        const tt::tt_metal::CoreRangeSet core_set(ranges);
        tt::tt_metal::Program program = tt::tt_metal::CreateProgram();
        const std::vector<uint32_t> ct_args = {
            m.blk_bytes,
            window,
            total_blocks,
            verify ? 2u : 0u,
            0u,
            ring_l1_base,
            sent_l1_addr,
            ack_scratch_addr,
        };
        auto k = tt::tt_metal::CreateKernel(
            program,
            kernel_path,
            core_set,
            tt::tt_metal::DataMovementConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt::tt_metal::NOC::RISCV_0_default,
                .compile_args = ct_args});
        for (uint32_t seat_idx = 0; seat_idx < 16u; ++seat_idx) {
            const drisc::Seat& seat = seats_.at(seat_idx);
            const uint32_t drisc_x = static_cast<uint32_t>(seat.translated.x);
            const uint32_t drisc_y = static_cast<uint32_t>(seat.translated.y);
            const uint32_t half_off = (seat.noc != 0u) ? 4u : 0u;
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t global_r = seat_idx * 4u + r;
                const uint32_t drisc_ack_addr = l1::stream_ack_addr(kX280Slot, r);
                std::vector<uint32_t> rt = {drisc_ack_addr, global_r, drisc_x, drisc_y};
                if (verify) {
                    rt.push_back(m.per_e);
                    rt.push_back(m.n_load);
                    rt.push_back(half_off + r);
                    for (uint32_t lv : loads) {
                        rt.push_back(lv);
                    }
                }
                tt::tt_metal::SetRuntimeArgs(program, k, tensix_logical_[global_r], rt);
            }
        }
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_->shape()), std::move(program));

        std::vector<std::unique_ptr<X280SeatAttachment>> attachments;
        attachments.reserve(16);
        const uint32_t gen = ++gen_counter_;

        x280_db_args_t args{};
        args.magic = X280_DB_MAGIC;
        args.mode = X280_DB_MODE_MOE_STREAM;
        args.num_seats = 16u;
        args.num_harts = num_harts;
        args.block_bytes = m.blk_bytes;
        args.batch_size = 0u;
        args.num_iters = chunks_per_call;
        args.send_credits = steady_state_desc ? 1u : 0u;
        args.recv_ring_blocks = window;
        args.recv_sent_l1_addr = sent_l1_addr;
        args.posted_drisc_tlb = 0u;
        args.dram_src_base = kDramSrcBase;
        args.dram_src_stride = chunk_stride;
        args.recv_l1_base = ring_l1_base;
        args.lim_base_addr = lim_base_;
        args.moe_per_e = m.per_e;
        args.moe_n_load = m.n_load;
        args.moe_scatter_fan = fan;
        args.moe_num_calls = num_calls;
        for (uint32_t l = 0; l < m.n_load; ++l) {
            args.moe_loads[l] = loads[l];
        }

        for (uint32_t i = 0; i < 16u; ++i) {
            const drisc::Seat& seat = seats_.at(i);
            const uint64_t ctrl_addr = lim_base_ + X280_DB_OFF_CTRL_PAGES + i * sizeof(x280_db_ctrl_page_t);
            attachments.push_back(std::make_unique<X280SeatAttachment>(
                *umd_cluster_, chip_, seat, kX280Slot, gen, ctrl_addr, l2cpu_xy_[seat.noc]));

            auto& sd = args.seats[i];
            sd.drisc_tx = static_cast<uint32_t>(seat.translated.x);
            sd.drisc_ty = static_cast<uint32_t>(seat.translated.y);
            sd.slot = kX280Slot;
            sd.noc = seat.noc;
            sd.queue_l1_addr = dabi::L1CommandBlockLayout::command_queue_addr(kX280Slot);
            sd.doorbell_l1_addr = dabi::L1CommandBlockLayout::doorbell_addr(kX280Slot);
            sd.stream_desc_l1_addr = l1::stream_desc_addr(kX280Slot);
            sd.bank_noc_xy = seat.bank_endpoint;
            sd.l2cpu_noc_xy = l2cpu_xy_[seat.noc];
            sd.num_receivers = 4u;
            sd.hart_owner = (num_harts > 1u) ? (i % num_harts) : 0u;
            sd.initial_doorbell = 0u;
            for (uint32_t r = 0; r < 4u; ++r) {
                const auto& tc = tensix_translated_[i * 4u + r];
                sd.recv_tx[r] = static_cast<uint32_t>(tc.x);
                sd.recv_ty[r] = static_cast<uint32_t>(tc.y);
                sd.recv_noc_xy[r] = dabi::noc_xy(static_cast<uint32_t>(tc.x), static_cast<uint32_t>(tc.y));
            }
        }
        write_lim_aligned(lim_base_ + X280_DB_OFF_ARGS, &args, sizeof(args));

        std::atomic<bool> stop_host{false};
        double host_gbps = 0.0;
        std::thread host_thread;
        if (with_host_dgen) {
            auto& host_seat = host_client_->seat(0, 0);
            constexpr uint32_t kDgenSize = 36864u;
            std::vector<drisc::Copy> dgen_batch;
            dgen_batch.reserve(64);
            for (uint32_t j = 0; j < 64; ++j) {
                dgen_batch.push_back(drisc::Copy{
                    host_client_->dram(0, kDramSrcBase + j * kDgenSize),
                    host_client_->dram(0, (2ull << 30) + j * kDgenSize),
                    kDgenSize});
            }
            host_thread = std::thread([&, dgen_batch]() {
                const auto t0 = std::chrono::steady_clock::now();
                uint64_t batches = 0;
                while (!stop_host.load(std::memory_order_relaxed)) {
                    if (host_seat.issue_batch(dgen_batch).has_value()) {
                        batches++;
                    }
                }
                host_seat.drain(5s);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                host_gbps = static_cast<double>(batches) * 64.0 * kDgenSize / sec / 1e9;
            });
            std::this_thread::sleep_for(3ms);
        }

        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, /*blocking=*/false);
        std::this_thread::sleep_for(5ms);

        const uint64_t run_val = ++run_counter_;
        const size_t aligned_args_bytes = (sizeof(args) + 63u) & ~63u;
        const auto enqueued = runtime_->enqueue(
            *tile_,
            ActiveRunRequest{
                .image_path = image_path_,
                .run_value = run_val,
                .args_addr = lim_base_,
                .args_bytes = aligned_args_bytes});
        EXPECT_TRUE(static_cast<bool>(enqueued.session)) << x280::describe(enqueued);
        const auto waited = runtime_->session(enqueued.session).wait_until_result_ready(3s);
        if (!waited.succeeded()) {
            uint32_t hb0 = 0, hb1 = 0, cmdw[6] = {}, descw[16] = {}, loadw[4] = {};
            umd_cluster_->read_from_device(&hb0, chip_, seats_[0].translated, MEM_DRISC_L1_NOC_OFFSET + dabi::L1CommandBlockLayout::heartbeat_addr, 4);
            std::this_thread::sleep_for(2ms);
            umd_cluster_->read_from_device(&hb1, chip_, seats_[0].translated, MEM_DRISC_L1_NOC_OFFSET + dabi::L1CommandBlockLayout::heartbeat_addr, 4);
            umd_cluster_->read_from_device(cmdw, chip_, seats_[0].translated, MEM_DRISC_L1_NOC_OFFSET + dabi::L1CommandBlockLayout::command_queue_addr(kX280Slot), 24);
            umd_cluster_->read_from_device(descw, chip_, seats_[0].translated, MEM_DRISC_L1_NOC_OFFSET + l1::stream_desc_addr(kX280Slot), 64);
            umd_cluster_->read_from_device(loadw, chip_, seats_[0].translated, MEM_DRISC_L1_NOC_OFFSET + l1::stream_loads_addr(kX280Slot), 16);
            fmt::print(stderr, "  SEAT0 hb={}->{} cmd=[{:#x},{:#x},{:#x},{:#x},{:#x},{:#x}]\n",
                hb0, hb1, cmdw[0], cmdw[1], cmdw[2], cmdw[3], cmdw[4], cmdw[5]);
            fmt::print(stderr, "  SEAT0 desc: src={:#x} stride={} layer={} l1={:#x} sent={:#x} blk={} win={} tot={} nrecv_mc={:#x} per_nload={:#x} fan={:#x} loads=[{:#x},{:#x}]\n",
                descw[0], descw[2], descw[3], descw[4], descw[5], descw[6], descw[7], descw[8], descw[9], descw[14], descw[15], loadw[0], loadw[1]);
            const auto hraw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_RESULTS, 4 * sizeof(x280_db_hart_result_t));
            std::array<x280_db_hart_result_t, 4> hres{};
            std::memcpy(hres.data(), hraw.data(), sizeof(hres));
            fmt::print(stderr, "  HARTS: ");
            for (uint32_t h = 0; h < 4u; ++h) {
                fmt::print(stderr, "h{}(st={} seats={}) ", h, hres[h].status, hres[h].seats_driven);
            }
            fmt::print(stderr, "\n");
            for (uint32_t s = 0; s < 16u; ++s) {
                const auto cp_raw = tile_->read_available_lim(
                    lim_base_ + X280_DB_OFF_CTRL_PAGES + s * sizeof(x280_db_ctrl_page_t), 8);
                uint32_t dc = 0, db = 0, st_w = 0;
                std::memcpy(&dc, cp_raw.data(), 4);
                if (dc >= num_calls) continue;
                umd_cluster_->read_from_device(&db, chip_, seats_[s].translated, MEM_DRISC_L1_NOC_OFFSET + dabi::L1CommandBlockLayout::doorbell_addr(kX280Slot), 4);
                umd_cluster_->read_from_device(&st_w, chip_, seats_[s].translated, MEM_DRISC_L1_NOC_OFFSET + dabi::L1CommandBlockLayout::state_addr, 4);
                fmt::print(stderr, "  STUCK seat {:2d} (b={} n={}) done={}/{} db={} st={:#x}:", s, seats_[s].bank, seats_[s].noc, dc, num_calls, db, st_w);
                for (uint32_t r = 0; r < 4u; ++r) {
                    uint32_t d_ack = 0, r_sent = 0, r_ack = 0;
                    umd_cluster_->read_from_device(&d_ack, chip_, seats_[s].translated, MEM_DRISC_L1_NOC_OFFSET + l1::stream_ack_addr(kX280Slot, r), 4);
                    umd_cluster_->read_from_device(&r_sent, chip_, tensix_translated_[s * 4 + r], sent_l1_addr, 4);
                    umd_cluster_->read_from_device(&r_ack, chip_, tensix_translated_[s * 4 + r], ack_scratch_addr, 4);
                    fmt::print(stderr, " r{}(da={} rs={} ra={})", r, d_ack, r_sent, r_ack);
                }
                fmt::print(stderr, "\n");
            }
            std::fflush(stderr);
            // Unblock any waiting Tensix consumers so MeshDevice teardown finishes cleanly.
            const uint32_t unblock = 0x7FFFFFFFu;
            for (uint32_t i = 0; i < 64u; ++i) {
                umd_cluster_->write_to_device(&unblock, 4, chip_, tensix_translated_[i], sent_l1_addr);
            }
            umd_cluster_->l1_membar(chip_, {tensix_translated_.begin(), tensix_translated_.end()});
            stop_host.store(true, std::memory_order_relaxed);
            if (host_thread.joinable()) host_thread.join();
            runtime_->cleanup(enqueued.session, 5s);
            distributed::Finish(mesh_->mesh_command_queue());
            ADD_FAILURE() << "MoE Option 1 timed out on " << label;
            return;
        }
        stop_host.store(true, std::memory_order_relaxed);
        if (host_thread.joinable()) {
            host_thread.join();
        }
        const auto cleaned = runtime_->cleanup(enqueued.session, 10s);
        distributed::Finish(mesh_->mesh_command_queue());
        EXPECT_TRUE(waited.succeeded()) << x280::describe(waited);
        EXPECT_TRUE(cleaned.cleaned_up()) << x280::describe(cleaned);
        attachments.clear();

        if (verify) {
            uint32_t total_errs = 0;
            for (uint32_t i = 0; i < 64u; ++i) {
                uint32_t scratch[3] = {0, 0, 0};
                umd_cluster_->read_from_device(scratch, chip_, tensix_translated_[i], ack_scratch_addr, 12);
                EXPECT_EQ(scratch[0], total_blocks) << label << " core " << i << " incomplete";
                EXPECT_EQ(scratch[1], 0u) << label << " core " << i << " verify errors=" << scratch[1];
                total_errs += scratch[1];
            }
            EXPECT_EQ(total_errs, 0u);
        }

        const auto raw = tile_->read_available_lim(
            lim_base_ + X280_DB_OFF_RESULTS, 4 * sizeof(x280_db_hart_result_t));
        std::array<x280_db_hart_result_t, 4> results{};
        std::memcpy(results.data(), raw.data(), sizeof(results));

        const auto st_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_SEAT_TICKS, 16 * sizeof(uint64_t));
        std::array<uint64_t, 16> st{};
        std::memcpy(st.data(), st_raw.data(), sizeof(st));

        const auto pt_raw = tile_->read_available_lim(lim_base_ + X280_DB_OFF_PREP_TICKS, 4 * sizeof(uint64_t));
        std::array<uint64_t, 4> pt{};
        std::memcpy(pt.data(), pt_raw.data(), sizeof(pt));

        uint64_t total_bytes = 0;
        uint64_t max_prep_ticks = 0;
        for (uint32_t h = 0; h < num_harts; ++h) {
            EXPECT_EQ(results[h].status, X280_DB_STATUS_OK);
            total_bytes += results[h].total_bytes;
            max_prep_ticks = std::max(max_prep_ticks, pt[h]);
        }
        const double tick_us = 1e6 / static_cast<double>(X280_MTIME_HZ);
        const double call_avg_us = (static_cast<double>(results[0].sum_rt_ticks) / num_calls) * tick_us;
        const double call_min_us = static_cast<double>(results[0].min_rt_ticks) * tick_us;
        const double call_max_us = static_cast<double>(results[0].max_rt_ticks) * tick_us;
        const double prep_avg_us = (static_cast<double>(max_prep_ticks) / num_calls) * tick_us;

        std::array<double, 16> seat_us{};
        for (uint32_t s = 0; s < 16u; ++s) {
            seat_us[s] = (static_cast<double>(st[s]) / num_calls) * tick_us;
        }
        const double s0_us = seat_us[0];
        auto sorted = seat_us;
        std::sort(sorted.begin(), sorted.end());
        const double seat_min = sorted[0];
        const double seat_med = 0.5 * (sorted[7] + sorted[8]);
        const double seat_max = sorted[15];

        const double bytes_per_call = static_cast<double>(total_bytes) / num_calls;
        const double agg_gbps = call_avg_us > 0.0 ? (bytes_per_call / (call_avg_us * 1e-6) / 1e9) : 0.0;

        if (with_host_dgen) {
            const double s0_gbps = s0_us > 0.0 ? ((bytes_per_call / 16.0) / (s0_us * 1e-6) / 1e9) : 0.0;
            fmt::print(
                "MOE_OPT1 {:<22s} fan={} h={} | call={:6.1f}us (min={:5.1f} max={:5.1f}) | seat0={:5.1f}us ({:5.2f} GB/s) + host_dgen={:5.2f} GB/s | agg={:6.1f} GB/s\n",
                label, fan, num_harts, call_avg_us, call_min_us, call_max_us, s0_us, s0_gbps, host_gbps, agg_gbps);
        } else {
            fmt::print(
                "MOE_OPT1 {:<22s} fan={} h={} | call={:6.1f}us (min={:5.1f} max={:5.1f}) | seat min/med/max={:5.1f}/{:5.1f}/{:5.1f}us | prep={:4.1f}us | agg={:6.1f} GB/s{}\n",
                label, fan, num_harts, call_avg_us, call_min_us, call_max_us,
                seat_min, seat_med, seat_max, prep_avg_us, agg_gbps,
                verify ? " [VERIFIED 0 errs]" : "");
        }
    };

    // 1. 64-core adversarial verification (permuted loads[], tail-word-first 0xDEADBEEF check) across all 3 models:
    init_moe_dram(models[0]);
    run_moe("VERIFY_flash_f1", models[0], 1u, 1u, /*verify=*/true);
    if (HasFailure()) return;
    run_moe("VERIFY_flash_f2", models[0], 2u, 1u, /*verify=*/true);
    if (HasFailure()) return;
    run_moe("VERIFY_flash_f4", models[0], 4u, 1u, /*verify=*/true);
    if (HasFailure()) return;
    run_moe("VERIFY_flash_pin_f4", models[0], 4u, 1u, /*verify=*/true, /*pinned=*/true);
    if (HasFailure()) return;
    run_moe("VERIFY_flash_coex_f2", models[0], 2u, 2u, /*verify=*/true, /*pinned=*/false, 4u, /*with_host_dgen=*/true);
    if (HasFailure()) return;

    init_moe_dram(models[1]);
    run_moe("VERIFY_glm_f2", models[1], 2u, 1u, /*verify=*/true);
    if (HasFailure()) return;
    run_moe("VERIFY_glm_f4", models[1], 4u, 1u, /*verify=*/true);
    if (HasFailure()) return;

    init_moe_dram(models[2]);
    run_moe("VERIFY_k3_f1", models[2], 1u, 1u, /*verify=*/true);
    if (HasFailure()) return;
    run_moe("VERIFY_k3_f2", models[2], 2u, 1u, /*verify=*/true);
    if (HasFailure()) return;

    // 2. Full steady-state perf sweep (30 calls/config) across Flash, GLM, K3 x fan={1, 2, 4}:
    constexpr uint32_t kPerfCalls = 30u;
    for (const auto& m : models) {
        for (uint32_t fan : {1u, 2u, 4u}) {
            const std::string tag = fmt::format("{}_f{}", m.name, fan);
            run_moe(tag.c_str(), m, fan, kPerfCalls, /*verify=*/false, /*pinned=*/false, 4u);
        }
    }

    // 3. Steady-state dynamic-only prep (static StreamDesc programmed once; per-call writes loads[] + dynamic counts + doorbell):
    run_moe("flash_dynprep_f2", models[0], 2u, kPerfCalls, false, false, 4u, false, /*steady_state_desc=*/true);
    run_moe("glm_dynprep_f2",   models[1], 2u, kPerfCalls, false, false, 4u, false, /*steady_state_desc=*/true);
    run_moe("k3_dynprep_f2",    models[2], 2u, kPerfCalls, false, false, 4u, false, /*steady_state_desc=*/true);

    // 4. Single X280 hart driving all 16 seats vs 4 harts (Flash fan=2 & fan=4):
    run_moe("flash_1hart_f2", models[0], 2u, kPerfCalls, false, false, 1u);
    run_moe("flash_1hart_f4", models[0], 4u, kPerfCalls, false, false, 1u);
    run_moe("flash_1h_dyn_f2", models[0], 2u, kPerfCalls, false, false, 1u, false, /*steady_state_desc=*/true);

    // 5. Same-seat host d-gen 36.9 KB coexistence during MoE Flash (50 calls):
    run_moe("COEX_flash_f2", models[0], 2u, 50u, false, false, 4u, /*with_host_dgen=*/true);
    run_moe("COEX_flash_f4", models[0], 4u, 50u, false, false, 4u, /*with_host_dgen=*/true);
}

}  // namespace
