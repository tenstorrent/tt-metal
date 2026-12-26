// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Opt-in Blackhole X280 control plane driving drisc_service CMD_STREAM (TT_METAL_TP_X280_SERVICE=1).
// Keeps the default standalone DRISC kernel path (TT_METAL_TP_X280_SERVICE unset/0) 100% intact for A/B testing.

#include "impl/buffers/tensor_prefetcher_manager.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/buffers/dram_sender_topology.hpp"
#include "impl/buffers/drisc_l1_arena.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"

#if defined(TT_METAL_BUILD_X280)
#include <tt-umd/driver_atomics.hpp>
#include <tt-umd/io_window/io_window.hpp>
#include <tt-umd/types/noc_id.hpp>

#include "api/internal/drisc_service/client.hpp"
#include "hostdev/drisc_service/abi.hpp"
#include "impl/drisc_service/drisc_core.hpp"
#include "impl/drisc_service/kernel/l1_layout.hpp"
#include "impl/drisc_service/seat_lock.hpp"
#include "impl/drisc_service/service.hpp"
#include "x280/device/x280_runtime.hpp"
#include "x280_tensor_prefetcher_abi.h"
#endif

namespace tt::tt_metal::distributed {

#if defined(TT_METAL_BUILD_X280)

namespace {

namespace drisc = tt::tt_metal::internal::drisc_service;
namespace dabi = tt::tt_metal::internal::drisc_service::abi;
using namespace std::chrono_literals;

constexpr uint32_t kX280SignalSlotsL1Addr = l1::TP_SIGNAL_SLOTS_START;
constexpr std::chrono::milliseconds kX280SeatGateTimeout{4 * dabi::BOOT_TIMEOUT_MS};

std::atomic<uint64_t> g_x280_tp_run_val{1u};

std::string resolve_x280_image(const char* env_var, const char* filename) {
    if (const char* path = std::getenv(env_var); path != nullptr && *path != '\0') {
        return path;
    }
    return std::string(X280_IMAGE_DIR) + "/" + filename;
}

// Lock- and gate-safe attachment of an X280-driven client slot to an already-running drisc_service seat.
// Coordinates with concurrent host drisc::Client processes via SeatGate, dynamic free-slot discovery,
// SeatGate::next_gen(), and KMD ExitWrite crash cleanup.
class X280DriscSeatAttachment {
public:
    X280DriscSeatAttachment(
        tt::umd::Cluster& cluster,
        tt::ChipId chip,
        const drisc::Seat& seat,
        uint64_t lim_ctrl_addr,
        uint16_t l2cpu_noc_xy) :
        core_(cluster, chip, seat.translated), seat_id_(seat.id) {
        drisc::SeatGate gate(seat_id_, kX280SeatGateTimeout);
        const auto find_deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(dabi::ATTACH_TIMEOUT_MS);
        bool found = false;
        while (!found) {
            for (uint32_t s = 0; s < dabi::MAX_CLIENTS; ++s) {
                if (dabi::slot_word_type(core_.read_l1_u32(dabi::L1CommandBlockLayout::ack_addr(s))) !=
                    dabi::SLOT_ATTACH) {
                    slot_ = s;
                    found = true;
                    break;
                }
            }
            if (!found) {
                TT_FATAL(
                    std::chrono::steady_clock::now() < find_deadline,
                    "X280 TP seat attach: all {} client slots on DRISC {} are in use",
                    dabi::MAX_CLIENTS,
                    seat.translated.str());
                std::this_thread::sleep_for(1ms);
            }
        }

        gen_ = gate.next_gen(dabi::SLOT_GEN_MASK);
        exit_write_ = std::make_unique<drisc::ExitWrite>(
            core_, dabi::L1CommandBlockLayout::exit_mailbox_addr(slot_), dabi::slot_word(dabi::SLOT_DETACH, gen_));

        const dabi::NocEndpoint ctrl{lim_ctrl_addr, l2cpu_noc_xy};
        core_.write_l1(dabi::L1CommandBlockLayout::control_page_addr(slot_), &ctrl, sizeof(ctrl));
        core_.write_l1_u32(dabi::L1CommandBlockLayout::mpfe_weights_addr(slot_), 0u);
        core_.write_l1_u32(dabi::L1CommandBlockLayout::doorbell_addr(slot_), 0u);
        tt_driver_atomics::sfence();
        const uint32_t req = dabi::slot_word(dabi::SLOT_ATTACH, gen_);
        core_.write_l1_u32(dabi::L1CommandBlockLayout::request_addr(slot_), req);

        const auto ack_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(dabi::ATTACH_TIMEOUT_MS);
        while (core_.read_l1_u32(dabi::L1CommandBlockLayout::ack_addr(slot_)) != req) {
            if (std::chrono::steady_clock::now() >= ack_deadline) {
                core_.write_l1_u32(
                    dabi::L1CommandBlockLayout::request_addr(slot_), dabi::slot_word(dabi::SLOT_FREE, 0));
                tt_driver_atomics::sfence();
                core_.write_l1_u32(
                    dabi::L1CommandBlockLayout::exit_mailbox_addr(slot_), dabi::slot_word(dabi::SLOT_DETACH, gen_));
                exit_write_.reset();
                TT_THROW(
                    "X280 TP seat attach timed out on DRISC {} slot {} gen {}", seat.translated.str(), slot_, gen_);
            }
            std::this_thread::sleep_for(1ms);
        }
        attached_ = true;
    }

    ~X280DriscSeatAttachment() { detach(); }

    uint32_t slot() const { return slot_; }

    void detach() {
        if (!attached_) {
            return;
        }
        attached_ = false;
        const uint32_t det = dabi::slot_word(dabi::SLOT_DETACH, gen_);
        const uint32_t att = dabi::slot_word(dabi::SLOT_ATTACH, gen_);
        try {
            drisc::SeatGate gate(seat_id_, kX280SeatGateTimeout);
            core_.write_l1_u32(dabi::L1CommandBlockLayout::exit_mailbox_addr(slot_), det);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(dabi::DETACH_TIMEOUT_MS);
            while (core_.read_l1_u32(dabi::L1CommandBlockLayout::ack_addr(slot_)) == att) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    log_warning(tt::LogMetal, "X280 TP seat detach timed out on slot {} gen {}", slot_, gen_);
                    break;
                }
                std::this_thread::sleep_for(1ms);
            }
            exit_write_.reset();
        } catch (const std::exception& e) {
            log_warning(tt::LogMetal, "X280 TP seat detach failed on slot {} gen {}: {}", slot_, gen_, e.what());
            exit_write_.reset();
        }
    }

    X280DriscSeatAttachment(const X280DriscSeatAttachment&) = delete;
    X280DriscSeatAttachment& operator=(const X280DriscSeatAttachment&) = delete;

private:
    drisc::DriscCore core_;
    drisc::SeatId seat_id_{};
    uint32_t slot_ = 0;
    uint32_t gen_ = 0;
    bool attached_ = false;
    std::unique_ptr<drisc::ExitWrite> exit_write_;
};

}  // namespace

struct TensorPrefetcherManager::X280ServiceState {
    std::unique_ptr<x280::X280Runtime> runtime;
    x280::TileId tile_id{};
    x280::X280Tile* tile = nullptr;
    tt::Cluster* cluster = nullptr;
    tt_cxy_pair l2cpu_target{};
    std::unique_ptr<tt::umd::IoWindow> lim_window;
    uint64_t lim_window_base = 0;
    uint64_t lim_base = 0;
    x280::SessionId session{};
    bool session_live = false;
    std::unique_ptr<drisc::Client> drisc_client;
    std::vector<std::unique_ptr<X280DriscSeatAttachment>> attachments;
    uint32_t host_wr = 0;
    uint32_t cached_min_rd = 0;
};

void TensorPrefetcherManager::X280ServiceStateDeleter::operator()(X280ServiceState* ptr) const { delete ptr; }

bool TensorPrefetcherManager::on_x280_service() const {
    const char* env = std::getenv("TT_METAL_TP_X280_SERVICE");
    return env != nullptr && env[0] == '1' && env[1] == '\0' && mesh_device_->arch() == ARCH::BLACKHOLE &&
           !on_dispatch_engine();
}

void TensorPrefetcherManager::start_on_x280_service(const std::optional<MpfePolicy>& mpfe_policy) {
    TT_FATAL(
        devices_.size() == 1,
        "TT_METAL_TP_X280_SERVICE=1 currently supports a 1-device Blackhole mesh, got {} devices",
        devices_.size());
    TT_FATAL(
        num_senders_ <= X280_TP_MAX_SEATS,
        "TT_METAL_TP_X280_SERVICE=1 supports up to {} DRISC seats, got {}",
        X280_TP_MAX_SEATS,
        num_senders_);

    IDevice* device = devices_.front();
    const ChipId chip = device->id();
    const auto& hal = mesh_device_->impl().metal_env().get_hal();
    const uint32_t l1_alignment = hal.get_alignment(HalMemType::L1);

    // Preserve stage_ring_size_ / ring_half_ / stage_third_ so compute_tensor_layout_* produce valid geometry.
    auto& arena = mesh_device_->impl().drisc_l1_arena();
    set_stage_ring_size(arena.kernel_working_region_size(), l1_alignment);

    // Signal slot table sits at [l1::TP_SIGNAL_SLOTS_START, l1::PROF_BLOCK_ADDR), above DriscL1Arena.
    signal_slot_stride_ = l1_alignment;
    signal_slots_l1_addr_ = kX280SignalSlotsL1Addr;
    const uint32_t signal_slots_bytes = kNumSignalSlots * signal_slot_stride_;
    TT_FATAL(
        signal_slots_bytes <= l1::TP_SIGNAL_SLOTS_SIZE,
        "X280 TP signal slot table ({} B) exceeds l1::TP_SIGNAL_SLOTS_SIZE ({} B)",
        signal_slots_bytes,
        l1::TP_SIGNAL_SLOTS_SIZE);
    const std::vector<std::byte> zero_slots(signal_slots_bytes, std::byte{0});
    for (const CoreCoord& sender : sender_logical_cores_) {
        write_dram_sender_l1(*mesh_device_, device, sender, signal_slots_l1_addr_, zero_slots);
    }
    mesh_device_->impl().metal_env().get_cluster().l1_barrier(chip);
    op_signal_waits_.fill(0);

    auto state = std::unique_ptr<X280ServiceState, X280ServiceStateDeleter>(new X280ServiceState());

    // Open X280 runtime bound to this MeshDevice (requires pre-primed LIM ECC).
    auto opened = x280::X280Runtime::open(
        mesh_device_->shared_from_this(),
        x280::RuntimeOpenConfig{.priming_policy = x280::LimEccPrimingPolicy::RequirePrepared});
    TT_FATAL(opened.ready() && opened.runtime.has_value(), "X280Runtime::open failed: {}", opened.diagnostic);
    state->runtime = std::make_unique<x280::X280Runtime>(std::move(*opened.runtime));

    const auto ids = state->runtime->tile_ids();
    TT_FATAL(!ids.empty(), "X280Runtime exposed no enabled L2CPU tiles");
    state->tile_id = ids.front();
    state->tile = &state->runtime->tile(state->tile_id);

    // Boot resident idle if this tile is not already running it.
    const auto tile_state = state->tile->inspect();
    TT_FATAL(tile_state.observation_valid, "X280 tile inspect invalid: {}", tile_state.invalid_reason);
    if (!tile_state.resident_idle_live) {
        x280::MultiTileBootRequest boot_req{
            .tiles = {state->tile_id},
            .idle_image_path = resolve_x280_image("X280_IDLE_FW_IMAGE", "firmware-lim-idle.bin"),
            .allow_reset_release = true,
        };
        const auto booted = state->runtime->boot_tiles(boot_req);
        TT_FATAL(booted.ready(), "X280 resident idle boot failed: {}", booted.diagnostic);
    }
    state->runtime->set_pll(chip, 1750);

    const auto lim = state->tile->available_lim();
    state->lim_base = (lim.begin + 0xFFFull) & ~0xFFFull;
    TT_FATAL(
        state->lim_base + X280_TP_TOTAL_LIM_BYTES <= lim.end,
        "X280 available LIM [{:#x}, {:#x}) too small for TP control plane ({} B)",
        lim.begin,
        lim.end,
        X280_TP_TOTAL_LIM_BYTES);

    // Launch / join drisc_service across all DRAM banks via pure standard drisc::Client so TP strictly honors
    // the host drisc::Client coexistence contract (drisc_service_noc0.elf on pair[0], drisc_service_noc1.elf on
    // pair[1]).
    tt::umd::Cluster* umd_cluster = mesh_device_->impl().metal_env().get_cluster().get_driver().get();
    TT_FATAL(umd_cluster != nullptr, "X280 TP requires a silicon UMD cluster");
    const auto soc = drisc::soc_descriptor(*umd_cluster, chip);

    std::vector<uint32_t> all_banks(num_banks_);
    std::vector<drisc::Seat> seats_by_sender(num_senders_);
    for (uint32_t b = 0; b < num_banks_; ++b) {
        all_banks[b] = b;
        const auto pair = drisc::bank_seats(*umd_cluster, chip, soc, b);
        // sender 2*b + 0 = pair[1] (free_core, both NIU0 and NIU1 in stream mode, runs drisc_service_noc1.elf)
        // sender 2*b + 1 = pair[0] (noc1_core, NIU0 in stream mode, runs drisc_service_noc0.elf)
        seats_by_sender[2u * b + 0u] = pair[1];
        seats_by_sender[2u * b + 1u] = pair[0];
    }
    for (uint32_t s = 0; s < num_senders_; ++s) {
        const CoreCoord expected_virt =
            device->virtual_core_from_logical_core(sender_logical_cores_[s], CoreType::DRAM);
        TT_FATAL(
            seats_by_sender[s].translated.x == expected_virt.x && seats_by_sender[s].translated.y == expected_virt.y,
            "X280 TP sender {} coordinate mismatch: drisc_service seat ({}, {}) vs Metal virtual ({}, {})",
            s,
            seats_by_sender[s].translated.x,
            seats_by_sender[s].translated.y,
            expected_virt.x,
            expected_virt.y);
    }

    drisc::MpfeWeights mpfe_weights{};
    if (mpfe_policy.has_value()) {
        mpfe_weights = {
            mpfe_policy->active.noc1_sender,
            mpfe_policy->active.free_sender,
            mpfe_policy->active.ordinary,
        };
    }
    state->drisc_client =
        std::make_unique<drisc::Client>(*umd_cluster, chip, all_banks, drisc::IssuePath::Shared, mpfe_weights);

    // Resolve L2CPU translated coords for NoC0 and NoC1 so DRISC seats write ControlPages into X280 LIM.
    const auto l2_noc0 = state->runtime->virtual_core_from_tile(state->tile_id, NOC::NOC_0);
    const auto l2_noc1 = state->runtime->virtual_core_from_tile(state->tile_id, NOC::NOC_1);
    state->cluster = &mesh_device_->impl().metal_env().get_cluster();
    state->l2cpu_target = tt_cxy_pair(chip, l2_noc0.x(), l2_noc0.y());
    if (!state->cluster->is_mock_or_emulated()) {
        try {
            auto win = umd_cluster->create_io_window(
                chip,
                state->cluster->get_soc_desc(chip).get_coord_at(
                    CoreCoord(l2_noc0.x(), l2_noc0.y()), CoordSystem::TRANSLATED),
                state->lim_base,
                {.mapping = tt::umd::HostMemoryCaching::WC, .size = X280_TP_TOTAL_LIM_BYTES},
                tt::umd::IoOrdering::Posted,
                /*core_end=*/std::nullopt,
                tt::umd::WindowFlags::UnicastWrite,
                tt::umd::NocId::NOC0);
            if (win != nullptr) {
                const uint64_t wbase = win->get_target_config().addr;
                if (state->lim_base >= wbase && state->lim_base + X280_TP_TOTAL_LIM_BYTES <= wbase + win->get_size()) {
                    state->lim_window_base = wbase;
                    state->lim_window = std::move(win);
                }
            }
        } catch (const std::runtime_error& e) {
            log_warning(
                tt::LogMetal,
                "X280 TP: no static WC TLB window for L2CPU LIM; falling back to write_core: {}",
                e.what());
        }
    }
    const std::array<uint16_t, 2> l2cpu_xy = {
        static_cast<uint16_t>(dabi::noc_xy(l2_noc0.x(), l2_noc0.y())),
        static_cast<uint16_t>(dabi::noc_xy(l2_noc1.x(), l2_noc1.y())),
    };

    // Zero ControlPages, host_wr, hart_rd[0..3], and status[0..3] in LIM before attaching DRISC seats.
    {
        const std::vector<uint8_t> zeros(X280_TP_OFF_RING - X280_TP_OFF_CTRL_PAGES, 0);
        state->tile->write_available_lim(state->lim_base + X280_TP_OFF_CTRL_PAGES, zeros);
    }

    // Attach an X280 client slot on every DRISC seat under SeatGate and populate x280_tp_args_t.
    x280_tp_args_t args{};
    args.magic = X280_TP_MAGIC;
    args.num_seats = num_senders_;
    args.signal_slots_l1_addr = signal_slots_l1_addr_;
    args.signal_slot_stride = signal_slot_stride_;
    args.ring_slots = X280_TP_RING_SLOTS;

    state->attachments.reserve(num_senders_);
    for (uint32_t s = 0; s < num_senders_; ++s) {
        const drisc::Seat& seat = seats_by_sender[s];
        const uint64_t ctrl_lim_addr = state->lim_base + X280_TP_OFF_CTRL_PAGES + s * sizeof(x280_tp_ctrl_page_t);
        auto att =
            std::make_unique<X280DriscSeatAttachment>(*umd_cluster, chip, seat, ctrl_lim_addr, l2cpu_xy[seat.noc]);
        const uint32_t x280_slot = att->slot();
        state->attachments.push_back(std::move(att));

        x280_tp_seat_t& dst = args.seats[s];
        dst.drisc_tx = static_cast<uint32_t>(seat.translated.x);
        dst.drisc_ty = static_cast<uint32_t>(seat.translated.y);
        dst.slot = x280_slot;
        dst.noc = seat.noc;
        dst.queue_l1_addr = dabi::L1CommandBlockLayout::command_queue_addr(x280_slot);
        dst.doorbell_l1_addr = dabi::L1CommandBlockLayout::doorbell_addr(x280_slot);
        dst.stream_desc_l1_addr = l1::stream_desc_addr(x280_slot, 0);
        dst.initial_doorbell = 0u;
        // Bank mod 4 balances all 4 harts evenly in both single-sender (8 seats) and dual-sender (16 seats).
        dst.hart_owner = (s >> 1) & 3u;
        // Free sender (even s) forwards op signal counts to its bank's NOC1-endpoint partner (s + 1).
        if ((s & 1u) == 0u && s + 1u < num_senders_) {
            const drisc::Seat& partner = seats_by_sender[s + 1u];
            dst.op_signal_forward_xy = dabi::noc_xy(partner.translated.x, partner.translated.y);
        } else {
            dst.op_signal_forward_xy = 0u;
        }
        // Route CMD_STREAM writes, SENT atomics, and WAIT_SIGNAL forwards over NIU0 (NOC0 +X-first routing)
        // on free_core (drisc_service_noc1.elf, where both NIU0 and NIU1 are in stream mode) to avoid NOC1 -Y
        // vertical ring congestion while keeping host CMD_SINGLE/CMD_BATCH untouched on NOC1.
        dst.stream_opts = X280_TP_STREAM_OPT_NOC0;
        dst.pad = 0u;
    }

    {
        const size_t padded = (sizeof(args) + 63u) & ~63u;
        std::vector<uint8_t> buf(padded, 0);
        std::memcpy(buf.data(), &args, sizeof(args));
        state->tile->write_available_lim(state->lim_base + X280_TP_OFF_ARGS, buf);
    }

    const uint64_t run_val = g_x280_tp_run_val.fetch_add(1u, std::memory_order_relaxed);
    const std::string fw_path = resolve_x280_image("X280_TP_FW_IMAGE", "firmware-tensor-prefetcher.bin");
    const auto enqueued = state->runtime->enqueue(
        *state->tile,
        x280::ActiveRunRequest{
            .image_path = fw_path,
            .run_value = run_val,
            .args_addr = state->lim_base + X280_TP_OFF_ARGS,
            .args_bytes = X280_TP_TOTAL_LIM_BYTES,
        });
    TT_FATAL(static_cast<bool>(enqueued.session), "X280 TP enqueue failed ({}): {}", fw_path, x280::describe(enqueued));
    state->session = enqueued.session;
    state->session_live = true;

    const auto running = state->runtime->session(state->session).wait_until_running(5s);
    TT_FATAL(running.succeeded(), "X280 TP firmware failed to enter RUNNING: {}", x280::describe(running));

    x280_state_ = std::move(state);
    stop_requested_.store(false);
    host_worker_ = std::thread(&TensorPrefetcherManager::worker_loop_x280_service, this);
    ++run_id_;
    active_ = true;
}

void TensorPrefetcherManager::worker_loop_x280_service() {
    auto& st = *x280_state_;
    const tt::umd::NocIdSwitcher noc0(tt::umd::NocId::NOC0);
    const uint32_t all_senders_mask = (1u << num_senders_) - 1u;

    std::array<uint8_t, 4u * 64u> hart_rd_bytes{};
    const auto refresh_min_rd = [&]() {
        st.cluster->read_core(
            hart_rd_bytes.data(), hart_rd_bytes.size(), st.l2cpu_target, st.lim_base + X280_TP_OFF_HART_RD);
        uint32_t min_rd = st.host_wr;
        for (uint32_t h = 0; h < 4u; ++h) {
            uint32_t r = 0u;
            std::memcpy(&r, hart_rd_bytes.data() + h * 64u, sizeof(r));
            if (static_cast<int32_t>(r - min_rd) < 0) {
                min_rd = r;
            }
        }
        st.cached_min_rd = min_rd;
    };

    std::array<uint8_t, 64> wr_line{};
    const auto flush_batch = [&](std::vector<x280_tp_req_t>& batch) {
        size_t pos = 0;
        while (pos < batch.size()) {
            uint32_t free_slots = X280_TP_RING_SLOTS - (st.host_wr - st.cached_min_rd);
            while (free_slots == 0u) {
                refresh_min_rd();
                free_slots = X280_TP_RING_SLOTS - (st.host_wr - st.cached_min_rd);
                if (free_slots == 0u) {
                    std::this_thread::yield();
                }
            }
            const uint32_t ring_idx = st.host_wr & (X280_TP_RING_SLOTS - 1u);
            const uint32_t to_wrap = X280_TP_RING_SLOTS - ring_idx;
            const uint32_t chunk = static_cast<uint32_t>(
                std::min<size_t>({batch.size() - pos, static_cast<size_t>(free_slots), static_cast<size_t>(to_wrap)}));
            const uint64_t dst_addr =
                st.lim_base + X280_TP_OFF_RING + static_cast<uint64_t>(ring_idx) * sizeof(x280_tp_req_t);
            const auto* raw = reinterpret_cast<const uint8_t*>(batch.data() + pos);
            const uint32_t payload_bytes = static_cast<uint32_t>(chunk * sizeof(x280_tp_req_t));
            st.host_wr += chunk;
            std::memcpy(wr_line.data(), &st.host_wr, sizeof(st.host_wr));
            const uint64_t host_wr_addr = st.lim_base + X280_TP_OFF_HOST_WR;
            if (st.lim_window != nullptr) {
                // Static WC + Posted + single-VC UnicastWrite window: sfence orders CPU WC buffers before HOST_WR,
                // the static unicast VC orders payload before HOST_WR on the NoC, and the trailing sfence flushes
                // HOST_WR out of the CPU WC buffer immediately.
                st.lim_window->write_block(dst_addr - st.lim_window_base, raw, payload_bytes);
                tt_driver_atomics::sfence();
                st.lim_window->write_block(host_wr_addr - st.lim_window_base, wr_line.data(), wr_line.size());
                tt_driver_atomics::sfence();
            } else {
                st.cluster->write_core(raw, payload_bytes, st.l2cpu_target, dst_addr);
                st.cluster->write_core(
                    wr_line.data(), static_cast<uint32_t>(wr_line.size()), st.l2cpu_target, host_wr_addr);
            }
            pos += chunk;
        }
        batch.clear();
    };

    std::deque<std::shared_ptr<const Request>> incoming;
    std::vector<x280_tp_req_t> batch;
    batch.reserve(16);

    while (true) {
        const bool starting_idle = incoming.empty();
        if (starting_idle || has_pending_.load()) {
            std::unique_lock<std::mutex> lk(queue_mu_);
            if (starting_idle) {
                queue_cv_.wait(lk, [&] { return !pending_.empty() || stop_requested_.load(); });
                if (pending_.empty()) {
                    return;
                }
                incoming.swap(pending_);
            } else {
                std::ranges::move(pending_, std::back_inserter(incoming));
                pending_.clear();
            }
            has_pending_.store(false);
        }

        // When waking from idle (e.g. trace replay burst), publish the first request immediately so
        // X280 + DRISCs start matmul 0 without waiting for the rest of the burst's PCIe writes.
        const size_t max_take = starting_idle ? 1u : 8u;
        size_t taken = 0u;
        while (!incoming.empty() && taken < max_take) {
            ++taken;
            std::shared_ptr<const Request> req_ptr = std::move(incoming.front());
            incoming.pop_front();
            add_op_signal_wait_page(req_ptr);
            const Request& req = *req_ptr;
            TT_FATAL(!req.sender_pages.empty(), "X280 TP worker received request with no pages");

            const auto* hdr0 = reinterpret_cast<const TensorPrefetcherRequestHeader*>(req.sender_pages.front().data());
            const uint8_t cmd_id = hdr0->base.cmd_id;

            if (cmd_id == DRAM_PREFETCHER_CMD_STOP) {
                x280_tp_req_t r{};
                r.op = X280_TP_OP_STOP;
                r.seat_mask = all_senders_mask;
                batch.push_back(r);
            } else if (cmd_id == DRAM_PREFETCHER_CMD_WAIT_SIGNAL) {
                x280_tp_req_t r{};
                r.op = X280_TP_OP_WAIT_SIGNAL;
                if (req.target_sender_indices.empty()) {
                    r.seat_mask = all_senders_mask;
                } else {
                    for (uint32_t s : req.target_sender_indices) {
                        r.seat_mask |= (1u << s);
                    }
                }
                r.block_bytes = hdr0->wait_signal.wait_value;
                r.krow_row_bytes = hdr0->wait_signal.slot_index;
                batch.push_back(r);
            } else if (cmd_id == DRAM_PREFETCHER_CMD_DRAIN) {
                const bool broadcast = req.target_sender_indices.empty();
                const size_t n_pages = broadcast ? num_senders_ : req.target_sender_indices.size();
                uint32_t max_targets = 0u;
                for (size_t p = 0; p < n_pages; ++p) {
                    const auto& sp = req.sender_pages[req.sender_pages.size() == 1 ? 0u : p];
                    const auto* sh = reinterpret_cast<const TensorPrefetcherRequestHeader*>(sp.data());
                    max_targets = std::max<uint32_t>(max_targets, sh->drain.num_targets);
                }
                for (uint32_t t = 0; t < max_targets; ++t) {
                    x280_tp_req_t r{};
                    r.op = X280_TP_OP_DRAIN;
                    for (size_t p = 0; p < n_pages; ++p) {
                        const uint32_t s = broadcast ? static_cast<uint32_t>(p) : req.target_sender_indices[p];
                        const auto& sp = req.sender_pages[req.sender_pages.size() == 1 ? 0u : p];
                        const auto* sh = reinterpret_cast<const TensorPrefetcherRequestHeader*>(sp.data());
                        if (t < sh->drain.num_targets) {
                            uint32_t cfg_addr = 0u;
                            std::memcpy(
                                &cfg_addr,
                                sp.data() + sizeof(TensorPrefetcherRequestHeader) + t * sizeof(uint32_t),
                                sizeof(cfg_addr));
                            r.seat_mask |= (1u << s);
                            r.config_page_addr[s] = cfg_addr;
                        }
                    }
                    if (r.seat_mask != 0u) {
                        batch.push_back(r);
                    }
                }
            } else if (cmd_id == DRAM_PREFETCHER_CMD_PREFETCH) {
                const uint32_t num_entries = hdr0->prefetch.num_entries;
                const bool broadcast = req.target_sender_indices.empty();
                const size_t n_senders = broadcast ? num_senders_ : req.target_sender_indices.size();
                const auto& page0 = req.sender_pages.front();
                const auto* entries0 = reinterpret_cast<const TensorPrefetcherEntry*>(
                    page0.data() + sizeof(TensorPrefetcherRequestHeader));

                for (uint32_t e = 0; e < num_entries; ++e) {
                    const TensorPrefetcherEntry& ent = entries0[e];
                    TT_FATAL(
                        ent.selector_mode == TENSOR_PREFETCHER_SELECTOR_NONE,
                        "TT_METAL_TP_X280_SERVICE=1 does not yet support dynamic group selectors");
                    TensorPrefetcherTensorLayout lay{};
                    std::memcpy(&lay, page0.data() + ent.layout_offset, sizeof(lay));

                    const bool is_krow =
                        (lay.layout_mode == static_cast<uint32_t>(TensorPrefetcherLayoutMode::KRowMajor));
                    const bool is_stream = (lay.streaming != 0u);
                    const uint32_t flags = X280_TP_PIPE_ENABLE | (is_stream ? X280_TP_PIPE_STREAMING : 0u) |
                                           (is_krow ? X280_TP_PIPE_KROW : 0u);
                    const uint32_t krow_row_bytes = is_krow ? (lay.coalesced_num_pages * lay.coalesced_page_size) : 0u;
                    const uint32_t dram_stride =
                        is_krow ? (lay.sub_stride_bytes / lay.rows_per_sub) : lay.recv_stride_bytes;

                    for (uint32_t g = 0; g < ent.num_groups; ++g) {
                        x280_tp_req_t r{};
                        r.op = X280_TP_OP_PREFETCH;
                        r.dram_src_base = static_cast<uint64_t>(ent.bank_local_base) +
                                          static_cast<uint64_t>(g) * lay.group_stride_bytes;
                        r.dram_recv_stride = dram_stride;
                        r.block_bytes = lay.page_bytes_per_recv;
                        r.total_blocks = lay.block_count;
                        r.flags = flags;
                        r.krow_row_bytes = krow_row_bytes;
                        r.krow_block_stride = is_krow ? lay.block_stride_bytes : 0u;

                        for (size_t p = 0; p < n_senders; ++p) {
                            const uint32_t s = broadcast ? static_cast<uint32_t>(p) : req.target_sender_indices[p];
                            const auto& sp = req.sender_pages[req.sender_pages.size() == 1 ? 0u : p];
                            const auto* sh = reinterpret_cast<const TensorPrefetcherRequestHeader*>(sp.data());
                            TensorPrefetcherTensorLayout slay{};
                            std::memcpy(&slay, sp.data() + ent.layout_offset, sizeof(slay));
                            r.seat_mask |= (1u << s);
                            r.config_page_addr[s] = sh->prefetch.target_config_page_addr;
                            r.slab_byte_offset[s] = is_krow ? 0u : (slay.recv_index_base * lay.recv_stride_bytes);
                            if (is_stream) {
                                const uint32_t rot_off = ent.layout_offset + sizeof(TensorPrefetcherTensorLayout);
                                const uint32_t avail_words =
                                    (rot_off < kRequestPageBytes)
                                        ? ((kRequestPageBytes - rot_off) / static_cast<uint32_t>(sizeof(uint32_t)))
                                        : 0u;
                                const uint32_t nrot = std::min<uint32_t>(X280_TP_MAX_RECV_PER_SEAT, avail_words);
                                for (uint32_t ri = 0; ri < nrot; ++ri) {
                                    uint32_t rv = 0u;
                                    std::memcpy(&rv, sp.data() + rot_off + ri * sizeof(uint32_t), sizeof(rv));
                                    r.rotation[s][ri] = static_cast<uint16_t>(rv);
                                }
                            }
                        }
                        batch.push_back(r);
                    }
                }
            }
        }

        if (!batch.empty()) {
            flush_batch(batch);
        }
    }
}

void TensorPrefetcherManager::stop_on_x280_service() {
    if (!x280_state_) {
        return;
    }
    auto state = std::move(x280_state_);
    if (state->session_live && state->runtime) {
        const auto res = state->runtime->session(state->session).wait_until_result_ready(30s);
        if (!res.succeeded()) {
            log_warning(
                tt::LogMetal, "X280 TP wait_until_result_ready did not complete cleanly: {}", x280::describe(res));
        }
        const auto cleaned = state->runtime->cleanup(state->session, 5s);
        if (!cleaned.cleaned_up()) {
            log_warning(tt::LogMetal, "X280 TP cleanup failed: {}", x280::describe(cleaned));
        }
        state->session_live = false;
    }
    state->attachments.clear();
    state->drisc_client.reset();
    state->tile = nullptr;
    state->runtime.reset();
}

#else  // !TT_METAL_BUILD_X280

struct TensorPrefetcherManager::X280ServiceState {};
void TensorPrefetcherManager::X280ServiceStateDeleter::operator()(X280ServiceState* ptr) const { delete ptr; }
bool TensorPrefetcherManager::on_x280_service() const {
    const char* env = std::getenv("TT_METAL_TP_X280_SERVICE");
    return env != nullptr && env[0] == '1' && env[1] == '\0' && !on_dispatch_engine();
}
void TensorPrefetcherManager::start_on_x280_service(const std::optional<MpfePolicy>& /*mpfe_policy*/) {
    TT_THROW("TT_METAL_TP_X280_SERVICE=1 requires a build with -DTT_METAL_BUILD_X280=ON");
}
void TensorPrefetcherManager::worker_loop_x280_service() {}
void TensorPrefetcherManager::stop_on_x280_service() {}

#endif  // TT_METAL_BUILD_X280

}  // namespace tt::tt_metal::distributed
