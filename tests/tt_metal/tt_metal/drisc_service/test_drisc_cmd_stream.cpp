// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Standalone Blackhole hardware correctness test for drisc_service's CMD_STREAM scatter path
// (Lead Tensix -> drisc_service CMD_STREAM + loads[] + contiguous scatter, 16 seats / 64 Tensix cores).
//
// Exercises:
//   - window == 0: direct cumulative GRANT mode
//   - window > 0:  ring-ACK mode
//   - descriptor dma_read_cap (3 and default 0 -> 4)
//   - scatter fan factors: explicit (1, 2, 4) and auto (0 -> clamp(CHUNK_SIZE / blk, 1, min(4, nrecv)))
//
// Requires Blackhole silicon with TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0 (set automatically
// by the fixture if unset) so Metal does not hold exclusive DRISC seat locks.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <llrt/tt_cluster.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "impl/allocator/allocator.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "hostdev/drisc_service/abi.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/drisc_service/kernel/l1_layout.hpp"
#include "impl/drisc_service/service.hpp"

namespace {

namespace drisc = tt::tt_metal::internal::drisc_service;
namespace abi = drisc::abi;

constexpr uint64_t kDramSrcBase = 0x10000000ull;  // 256 MB offset in each GDDR bank

struct ScatterGeomSpec {
    const char* name;
    uint32_t blk_bytes;
    uint32_t per_e;
    uint32_t n_load;
    uint32_t window_blocks;
};

constexpr std::array<ScatterGeomSpec, 3> kScatterGeoms = {{
    {"blk9k_l9", 9216u, 16u, 9u, 32u},
    {"blk9k_l8", 9216u, 24u, 8u, 48u},
    {"blk13k_l28", 13824u, 14u, 28u, 28u},
}};

class DriscCmdStreamTest : public ::testing::Test {
protected:
    void SetUp() override {
        setenv("TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES", "0", 1);
        auto& ctx = tt::tt_metal::MetalContext::instance();
        if (ctx.get_cluster().arch() != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "Blackhole-only DRISC CMD_STREAM test";
        }
        mesh_ = tt::tt_metal::distributed::MeshDevice::create_unit_mesh(0);
        device_ = mesh_->get_devices().at(0);
        chip_ = device_->id();
        umd_cluster_ = ctx.get_cluster().get_driver().get();
        ASSERT_NE(umd_cluster_, nullptr);

        const auto soc = drisc::soc_descriptor(*umd_cluster_, chip_);
        num_banks_ = static_cast<uint32_t>(soc.get_num_dram_views());
        ASSERT_EQ(num_banks_, 8u);

        const auto& rt_opts = drisc::runtime_options();
        const std::string elf0_path = rt_opts.get_root_dir() + "runtime/hw/lib/blackhole/drisc_service_noc0.elf";
        const std::string elf1_path = rt_opts.get_root_dir() + "runtime/hw/lib/blackhole/drisc_service_noc1.elf";
        elf0_ = std::make_unique<ll_api::ElfFile>();
        elf1_ = std::make_unique<ll_api::ElfFile>();
        elf0_->ReadImage(elf0_path);
        elf1_->ReadImage(elf1_path);

        seats_.reserve(num_banks_ * 2u);
        clients_.reserve(num_banks_ * 2u);
        dev_slots_.resize(num_banks_ * 2u, 1u);
        for (uint32_t b = 0; b < num_banks_; ++b) {
            const auto pair = drisc::bank_seats(*umd_cluster_, chip_, soc, b);
            for (uint32_t n = 0; n < 2u; ++n) {
                seats_.push_back(pair[n]);
                clients_.push_back(std::make_unique<drisc::SeatClientImpl>(
                    *umd_cluster_, pair[n], n == 0u ? *elf0_ : *elf1_, drisc::IssuePath::Window));
                const uint32_t host_slot = clients_.back()->slot();
                const uint32_t dslot = (host_slot == 0u) ? 1u : 0u;
                dev_slots_[b * 2u + n] = dslot;
                // Attach dedicated device slot for Lead Tensix CMD_STREAM submissions.
                const uint32_t zero = 0u;
                const uint32_t gen = 1u;
                const uint32_t req = abi::slot_word(abi::SLOT_ATTACH, gen);
                umd_cluster_->write_to_device(
                    &zero, sizeof(zero), chip_, pair[n].translated, abi::L1CommandBlockLayout::doorbell_addr(dslot));
                umd_cluster_->write_to_device(
                    &zero,
                    sizeof(zero),
                    chip_,
                    pair[n].translated,
                    abi::L1CommandBlockLayout::exit_mailbox_addr(dslot));
                const abi::NocEndpoint dummy_cp{
                    l1::SCRATCH + 32u, static_cast<uint16_t>((pair[n].translated.y << 6) | pair[n].translated.x)};
                umd_cluster_->write_to_device(
                    &dummy_cp,
                    sizeof(dummy_cp),
                    chip_,
                    pair[n].translated,
                    abi::L1CommandBlockLayout::control_page_addr(dslot));
                umd_cluster_->write_to_device(
                    &req, sizeof(req), chip_, pair[n].translated, abi::L1CommandBlockLayout::request_addr(dslot));
                uint32_t ack = 0u;
                do {
                    umd_cluster_->read_from_device(
                        &ack, chip_, pair[n].translated, abi::L1CommandBlockLayout::ack_addr(dslot), sizeof(ack));
                } while (ack != req);
            }
        }

        // Topology-aware 64-receiver placement: disjoint NoC0 (+X then +Y) and NoC1 (-Y then -X) paths
        // across all 8 DRAM banks so all 16 DRISC seats run without vertical-link contention.
        const auto grid = device_->compute_with_storage_grid_size();
        const uint32_t W = static_cast<uint32_t>(grid.x);
        const uint32_t H = static_cast<uint32_t>(grid.y);
        ASSERT_GE(W, 11u);
        ASSERT_GE(H, 10u);
        struct XY {
            uint32_t x, y;
        };
        const std::array<std::array<XY, 4>, 8> noc0_quads = {{
            {{{0, 1}, {0, 2}, {0, 3}, {0, 4}}},
            {{{1, 1}, {1, 2}, {1, 3}, {1, 4}}},
            {{{2, 1}, {2, 2}, {2, 3}, {2, 4}}},
            {{{3, 1}, {3, 2}, {3, 3}, {3, 4}}},
            {{{7, 0}, {8, 0}, {7, 1}, {8, 1}}},
            {{{7, 8}, {8, 8}, {7, 9}, {8, 9}}},
            {{{7, 2}, {8, 2}, {7, 3}, {8, 3}}},
            {{{7, 5}, {8, 5}, {7, 6}, {8, 6}}},
        }};
        const std::array<std::array<XY, 4>, 8> noc1_quads = {{
            {{{W - 1, 9}, {W - 2, 9}, {W - 1, 8}, {W - 2, 8}}},
            {{{W - 1, 1}, {W - 2, 1}, {W - 1, 0}, {W - 2, 0}}},
            {{{W - 1, 6}, {W - 2, 6}, {W - 1, 5}, {W - 2, 5}}},
            {{{W - 1, 4}, {W - 2, 4}, {W - 1, 3}, {W - 2, 3}}},
            {{{5, 9}, {4, 9}, {5, 8}, {4, 8}}},
            {{{5, 0}, {4, 0}, {3, 0}, {2, 0}}},
            {{{5, 7}, {4, 7}, {5, 6}, {4, 6}}},
            {{{5, 3}, {4, 3}, {5, 2}, {4, 2}}},
        }};
        for (uint32_t b = 0; b < 8u; ++b) {
            for (const auto& q : {noc0_quads[b], noc1_quads[b]}) {
                for (uint32_t r = 0; r < 4u; ++r) {
                    const tt::tt_metal::CoreCoord lc{q[r].x, q[r].y};
                    const auto vc = device_->worker_core_from_logical_core(lc);
                    tensix_logical_.push_back(lc);
                    tensix_translated_.emplace_back(vc.x, vc.y, tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED);
                }
            }
        }
        ASSERT_EQ(tensix_logical_.size(), 64u);
    }

    void TearDown() override {
        for (uint32_t s = 0; s < seats_.size(); ++s) {
            const uint32_t dslot = dev_slots_[s];
            const uint32_t det = abi::slot_word(abi::SLOT_DETACH, 1u);
            const uint32_t freed = abi::slot_word(abi::SLOT_FREED, 1u);
            umd_cluster_->write_to_device(
                &det, sizeof(det), chip_, seats_[s].translated, abi::L1CommandBlockLayout::exit_mailbox_addr(dslot));
            uint32_t ack = 0u;
            do {
                umd_cluster_->read_from_device(
                    &ack, chip_, seats_[s].translated, abi::L1CommandBlockLayout::ack_addr(dslot), sizeof(ack));
            } while (ack != freed);
        }
        clients_.clear();
        if (mesh_) {
            mesh_->close();
            mesh_.reset();
        }
    }

    void init_dram_pattern(const ScatterGeomSpec& m) {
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
                    const uint32_t tag = 0xA0000000u | ((e & 0x3Fu) << 22) | ((ce & 0x1Fu) << 17) | ((r & 0x7u) << 14);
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
    }

    uint32_t run_verify_case(
        const ScatterGeomSpec& m,
        uint32_t fan,
        uint32_t num_calls,
        bool grant_mode,
        uint32_t dma_read_cap,
        uint32_t num_receivers = 4u) {
        const uint32_t unreserved_l1 =
            static_cast<uint32_t>(mesh_->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
        const uint32_t sent_l1_addr = (unreserved_l1 + 0x1FFFu) & ~0xFFFu;
        const uint32_t staging_l1_addr = sent_l1_addr + 0x1000u;
        const uint32_t results_l1_addr = staging_l1_addr + 0x1000u;
        const uint32_t ring_l1_base = (results_l1_addr + 0x3FFFu) & ~0x3FFFu;

        std::vector<uint32_t> loads(m.n_load);
        for (uint32_t l = 0; l < m.n_load; ++l) {
            const uint32_t exp_id = (l * 5u + 3u) % m.n_load;
            const uint32_t reg = l & 1u;  // double-buffered 2 regions of per_e blocks each
            loads[l] = (exp_id & 0xFFu) | ((reg & 0xFFu) << 8);
        }

        // Zero Tensix SENT / results and DRISC ACK/GRANT slots before launch.
        const std::array<uint32_t, 4> zeros4 = {0, 0, 0, 0};
        for (uint32_t s = 0; s < 16u; ++s) {
            for (uint32_t r = 0; r < num_receivers; ++r) {
                const uint32_t i = s * 4u + r;
                umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], sent_l1_addr);
                umd_cluster_->write_to_device(zeros4.data(), 16, chip_, tensix_translated_[i], results_l1_addr);
            }
        }
        umd_cluster_->l1_membar(chip_, {tensix_translated_.begin(), tensix_translated_.end()});

        std::vector<uint32_t> init_doorbells(16u, 0u);
        for (uint32_t s = 0; s < 16u; ++s) {
            const auto& seat = seats_[s];
            const uint32_t slot = dev_slots_[s];
            for (uint32_t r = 0; r < 4u; ++r) {
                umd_cluster_->write_to_device(zeros4.data(), 16, chip_, seat.translated, l1::stream_ack_addr(slot, r));
            }
            umd_cluster_->read_from_device(
                &init_doorbells[s],
                chip_,
                seat.translated,
                abi::L1CommandBlockLayout::doorbell_addr(slot),
                sizeof(uint32_t));
        }

        std::set<tt::tt_metal::CoreRange> ranges;
        for (uint32_t s = 0; s < 16u; ++s) {
            for (uint32_t r = 0; r < num_receivers; ++r) {
                const auto& c = tensix_logical_[s * 4u + r];
                ranges.insert(tt::tt_metal::CoreRange(c, c));
            }
        }
        const tt::tt_metal::CoreRangeSet core_set(ranges);

        tt::tt_metal::Program program = tt::tt_metal::CreateProgram();
        const uint32_t window_arg = grant_mode ? 0u : m.window_blocks;
        const std::vector<uint32_t> ct_args = {
            m.blk_bytes,
            window_arg,
            m.per_e,
            m.n_load,
            num_calls,
            fan,
            1u,  // verify
            ring_l1_base,
            sent_l1_addr,
            staging_l1_addr,
            results_l1_addr,
            dma_read_cap,
            num_receivers,
        };
        auto k = tt::tt_metal::CreateKernel(
            program,
            "tests/tt_metal/tt_metal/drisc_service/kernels/moe_stream_consumer.cpp",
            core_set,
            tt::tt_metal::DataMovementConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt::tt_metal::NOC::RISCV_0_default,
                .compile_args = ct_args});

        const uint32_t chunk_stride = 8u * m.blk_bytes;
        for (uint32_t s = 0; s < 16u; ++s) {
            const auto& seat = seats_[s];
            const uint32_t slot = dev_slots_[s];
            const uint32_t half_off = (seat.noc != 0u) ? 4u : 0u;
            const uint32_t dram_src = static_cast<uint32_t>(kDramSrcBase + half_off * m.blk_bytes);
            std::array<uint32_t, 4> xy_packed{};
            for (uint32_t r = 0; r < 4u; ++r) {
                const auto& tc = tensix_translated_[s * 4u + r];
                xy_packed[r] = (static_cast<uint32_t>(tc.y) << 6) | static_cast<uint32_t>(tc.x);
            }
            for (uint32_t r = 0; r < num_receivers; ++r) {
                std::vector<uint32_t> rt = {
                    l1::stream_ack_addr(slot, r),
                    static_cast<uint32_t>(seat.translated.x),
                    static_cast<uint32_t>(seat.translated.y),
                    r == 0u ? 1u : 0u,
                    half_off + r,
                    2u * m.per_e,  // double-buffered region depth in blocks
                    dram_src,
                    chunk_stride,
                    l1::stream_desc_addr(slot, 0),
                    l1::stream_loads_addr(slot),
                    abi::L1CommandBlockLayout::command_queue_addr(slot),
                    abi::L1CommandBlockLayout::doorbell_addr(slot),
                    init_doorbells[s],
                    xy_packed[0],
                    xy_packed[1],
                    xy_packed[2],
                    xy_packed[3],
                };
                for (uint32_t lv : loads) {
                    rt.push_back(lv);
                }
                tt::tt_metal::SetRuntimeArgs(program, k, tensix_logical_[s * 4u + r], rt);
            }
        }

        tt::tt_metal::distributed::MeshWorkload workload;
        workload.add_program(
            tt::tt_metal::distributed::MeshCoordinateRange(tt::tt_metal::distributed::MeshCoordinate(0, 0)),
            std::move(program));
        tt::tt_metal::distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, true);

        // Wait until every DRISC seat's control page done_count reflects all posted CMD_STREAM calls.
        for (uint32_t s = 0; s < 16u; ++s) {
            const uint32_t target = init_doorbells[s] + num_calls;
            uint32_t done = 0u;
            do {
                umd_cluster_->read_from_device(&done, chip_, seats_[s].translated, l1::SCRATCH + 32u, sizeof(done));
            } while (static_cast<int32_t>(done - target) < 0);
        }

        uint32_t total_errs = 0u;
        const uint32_t expected_consumed = num_calls * m.n_load * m.per_e;
        for (uint32_t s = 0; s < 16u; ++s) {
            for (uint32_t r = 0; r < num_receivers; ++r) {
                std::array<uint32_t, 4> out{};
                umd_cluster_->read_from_device(out.data(), chip_, tensix_translated_[s * 4u + r], results_l1_addr, 16);
                total_errs += out[2];
                EXPECT_EQ(out[3], expected_consumed) << "seat=" << s << " r=" << r;
            }
        }
        return total_errs;
    }

    // Proves DRISC resolved scatter_fan=0 to `expected_fan` via credit coupling on seat 0:
    //   1. Grant receivers [0, expected_fan - 1) -> receiver 0 must stay at SENT=0 (proves fan >= expected_fan).
    //   2. Grant receiver expected_fan - 1       -> receivers [0, expected_fan) must reach SENT=1 while
    //      [expected_fan, num_receivers) stay at SENT=0 (proves fan <= expected_fan).
    //   3. Grant remaining receivers and confirm stream drains cleanly.
    void verify_auto_fan_resolution(uint32_t blk_bytes, uint32_t num_receivers, uint32_t expected_fan) {
        const auto& seat = seats_[0];
        const uint32_t slot = dev_slots_[0];
        const uint32_t unreserved_l1 =
            static_cast<uint32_t>(mesh_->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
        const uint32_t sent_l1_addr = (unreserved_l1 + 0x1FFFu) & ~0xFFFu;
        const uint32_t ring_l1_base = (sent_l1_addr + 0x5FFFu) & ~0x3FFFu;

        const uint32_t zero = 0u;
        for (uint32_t r = 0; r < num_receivers; ++r) {
            umd_cluster_->write_to_device(&zero, sizeof(zero), chip_, tensix_translated_[r], sent_l1_addr);
            umd_cluster_->write_to_device(&zero, sizeof(zero), chip_, seat.translated, l1::stream_ack_addr(slot, r));
        }
        umd_cluster_->l1_membar(chip_, {tensix_translated_.begin(), tensix_translated_.begin() + num_receivers});

        uint32_t seq = 0u;
        umd_cluster_->read_from_device(
            &seq, chip_, seat.translated, abi::L1CommandBlockLayout::doorbell_addr(slot), sizeof(seq));

        const uint32_t desc_addr = l1::stream_desc_addr(slot, seq & 3u);
        const uint32_t loads_addr = l1::stream_loads_addr(slot);
        const uint32_t q_addr = abi::L1CommandBlockLayout::command_queue_addr(slot) + (seq & 7u) * 24u;

        abi::StreamDesc sd{};
        sd.dram_src_base = kDramSrcBase;
        sd.dram_recv_stride = 8u * blk_bytes;
        sd.dram_layer_blocks = loads_addr;
        sd.recv_l1_base = ring_l1_base;
        sd.recv_sent_l1_addr = sent_l1_addr;
        sd.block_bytes = blk_bytes;
        sd.window_blocks = 0u;  // GRANT mode
        sd.total_blocks = 1u;
        sd.num_receivers = static_cast<uint16_t>(num_receivers);
        for (uint32_t r = 0; r < num_receivers; ++r) {
            sd.recv_noc_xy[r] =
                static_cast<uint16_t>((tensix_translated_[r].y << 6) | tensix_translated_[r].x);
        }
        sd.per_e = 1u;
        sd.n_load = 1u;
        sd.scatter_fan = 0u;  // auto
        sd.dma_read_cap = 3u;

        abi::KernelCommand kc{};
        kc.src_addr = desc_addr;
        kc.dst_addr = 0u;  // init_seq = 0
        kc.dst_noc_xy_addr = static_cast<uint16_t>(static_cast<uint32_t>(abi::CMD_STREAM) << abi::CMD_KIND_SHIFT);

        const uint32_t load0 = 0u;
        umd_cluster_->write_to_device(&load0, sizeof(load0), chip_, seat.translated, loads_addr);
        umd_cluster_->write_to_device(&sd, sizeof(sd), chip_, seat.translated, desc_addr);
        umd_cluster_->write_to_device(&kc, sizeof(kc), chip_, seat.translated, q_addr);
        umd_cluster_->l1_membar(chip_, {seat.translated});
        const uint32_t next_seq = seq + 1u;
        umd_cluster_->write_to_device(
            &next_seq, sizeof(next_seq), chip_, seat.translated, abi::L1CommandBlockLayout::doorbell_addr(slot));

        const uint32_t grant1 = 1u;
        // Step 1: grant strictly fewer than expected_fan receivers -> none should fire yet.
        for (uint32_t r = 0; r + 1u < expected_fan; ++r) {
            umd_cluster_->write_to_device(&grant1, sizeof(grant1), chip_, seat.translated, l1::stream_ack_addr(slot, r));
        }
        if (expected_fan > 1u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            uint32_t sent0 = 0u;
            umd_cluster_->read_from_device(&sent0, chip_, tensix_translated_[0], sent_l1_addr, sizeof(sent0));
            EXPECT_EQ(sent0, 0u) << "blk=" << blk_bytes << " nrecv=" << num_receivers
                                 << " expected_fan=" << expected_fan << " fired before full group granted";
        }

        // Step 2: grant receiver (expected_fan - 1) -> [0, expected_fan) must all fire, rest remain 0.
        umd_cluster_->write_to_device(
            &grant1, sizeof(grant1), chip_, seat.translated, l1::stream_ack_addr(slot, expected_fan - 1u));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        for (uint32_t r = 0; r < expected_fan; ++r) {
            uint32_t sent = 0u;
            do {
                umd_cluster_->read_from_device(&sent, chip_, tensix_translated_[r], sent_l1_addr, sizeof(sent));
            } while (sent < 1u && std::chrono::steady_clock::now() < deadline);
            EXPECT_EQ(sent, 1u) << "blk=" << blk_bytes << " nrecv=" << num_receivers
                                << " expected_fan=" << expected_fan << " r=" << r;
        }
        for (uint32_t r = expected_fan; r < num_receivers; ++r) {
            uint32_t sent = 0u;
            umd_cluster_->read_from_device(&sent, chip_, tensix_translated_[r], sent_l1_addr, sizeof(sent));
            EXPECT_EQ(sent, 0u) << "blk=" << blk_bytes << " nrecv=" << num_receivers
                                << " expected_fan=" << expected_fan << " unexpected send to r=" << r;
        }

        // Step 3: grant remaining receivers and wait for done_count to advance.
        for (uint32_t r = expected_fan; r < num_receivers; ++r) {
            umd_cluster_->write_to_device(&grant1, sizeof(grant1), chip_, seat.translated, l1::stream_ack_addr(slot, r));
        }
        uint32_t done = 0u;
        do {
            umd_cluster_->read_from_device(&done, chip_, seat.translated, l1::SCRATCH + 32u, sizeof(done));
        } while (static_cast<int32_t>(done - next_seq) < 0 && std::chrono::steady_clock::now() < deadline);
        EXPECT_GE(static_cast<int32_t>(done - next_seq), 0)
            << "blk=" << blk_bytes << " nrecv=" << num_receivers << " failed to drain";
    }

    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    tt::tt_metal::IDevice* device_ = nullptr;
    tt::ChipId chip_ = 0;
    tt::umd::Cluster* umd_cluster_ = nullptr;
    uint32_t num_banks_ = 0;
    std::unique_ptr<ll_api::ElfFile> elf0_;
    std::unique_ptr<ll_api::ElfFile> elf1_;
    std::vector<drisc::Seat> seats_;
    std::vector<uint32_t> dev_slots_;
    std::vector<std::unique_ptr<drisc::SeatClientImpl>> clients_;
    std::vector<tt::tt_metal::CoreCoord> tensix_logical_;
    std::vector<tt::umd::CoreCoord> tensix_translated_;
};

TEST_F(DriscCmdStreamTest, ScatterAndCreditModesVerify) {
    for (const auto& m : kScatterGeoms) {
        init_dram_pattern(m);

        // Verify byte-exact payloads across GRANT0/RING modes and descriptor dma_read_cap (3 and default 0 -> 4).
        for (const uint32_t cap : {3u, 0u}) {
            for (const bool grant_mode : {true, false}) {
                const uint32_t vfan = (m.blk_bytes > 10000u) ? 1u : 2u;
                const uint32_t errs = run_verify_case(m, vfan, /*num_calls=*/2u, grant_mode, cap);
                EXPECT_EQ(errs, 0u) << m.name << " grant_mode=" << grant_mode << " cap=" << cap;
            }
        }

        // Verify all contiguous scatter fan factors (1, 2, 4) in GRANT0 mode with dma_read_cap=3.
        for (const uint32_t fan : {1u, 2u, 4u}) {
            const uint32_t errs = run_verify_case(m, fan, /*num_calls=*/2u, /*grant_mode=*/true, /*dma_read_cap=*/3u);
            EXPECT_EQ(errs, 0u) << m.name << " fan=" << fan;
        }
    }
}

TEST_F(DriscCmdStreamTest, AutoScatterFanResolutionAndVerify) {
    struct AutoCase {
        ScatterGeomSpec geom;
        uint32_t num_receivers;
        uint32_t expected_fan;
    };
    const std::array<AutoCase, 4> cases = {{
        {{"auto_9k", 9216u, 8u, 4u, 16u}, 4u, 2u},       // floor(24 KB / 9 KB) = 2
        {{"auto_13k5", 13824u, 8u, 4u, 16u}, 4u, 1u},    // floor(24 KB / 13.5 KB) = 1
        {{"auto_2k_r3", 2048u, 8u, 4u, 16u}, 3u, 3u},    // capped by num_receivers = 3
        {{"auto_28k", 28672u, 4u, 4u, 8u}, 4u, 1u},      // block > 24 KB -> 1
    }};

    for (const auto& c : cases) {
        init_dram_pattern(c.geom);
        verify_auto_fan_resolution(c.geom.blk_bytes, c.num_receivers, c.expected_fan);
        const uint32_t errs = run_verify_case(
            c.geom, /*fan=*/0u, /*num_calls=*/2u, /*grant_mode=*/true, /*dma_read_cap=*/3u, c.num_receivers);
        EXPECT_EQ(errs, 0u) << c.geom.name << " nrecv=" << c.num_receivers;
    }
}

}  // namespace
