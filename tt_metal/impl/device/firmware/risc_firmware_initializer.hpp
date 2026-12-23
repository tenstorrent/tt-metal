// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <set>
#include <vector>

#include "dispatch/kernel_config/fd_kernel.hpp"
#include "firmware_initializer.hpp"
#include "llrt/hal/generated/dev_msgs.hpp"

namespace tt::tt_fabric {
class ControlPlane;
}  // namespace tt::tt_fabric

namespace tt::tt_metal {

class dispatch_core_manager;
namespace internal {
class DeviceEventListener;
}  // namespace internal

// TT_METAL_QUASAR_PARK_WORKER: the stub every DM of the parked worker runs from the DM firmware base. It stores
// kQuasarParkPostcode ("PARK" in L1 byte order) at the base + kQuasarParkPostcodeOffset, then spins.
inline constexpr std::array<uint32_t, 5> kQuasarParkStub = {
    0x00400297,   // auipc t0, 0x400: the base's uncached alias
    0x4B524337,   // lui t1, 0x4B524
    0x15030313,   // addi t1, t1, 0x150
    0x0462A023,   // sw t1, 0x40(t0)
    0x0000006F};  // jal x0, 0
inline constexpr uint32_t kQuasarParkPostcode = 0x4B524150;
inline constexpr uint32_t kQuasarParkPostcodeOffset = 0x40;

class RiscFirmwareInitializer : public FirmwareInitializer {
public:
    static constexpr InitializerKey key = InitializerKey::Risc;

    ~RiscFirmwareInitializer() override;

    // ControlPlane may change from init to teardown. use a getter function to always get the latest ControlPlane.
    RiscFirmwareInitializer(
        std::shared_ptr<const ContextDescriptor> descriptor,
        const GetControlPlaneFn& get_control_plane,
        dispatch_core_manager& dispatch_core_manager);

    void init(const std::vector<Device*>& devices, const std::unordered_set<InitializerKey>& init_done) override;
    void configure() override;
    void teardown(std::unordered_set<InitializerKey>& init_done) override;
    bool is_initialized() const override;

    void run_async_build_phase(const std::set<tt::ChipId>& device_ids);
    void run_launch_phase(const std::set<tt::ChipId>& device_ids);

private:
    void clear_l1_state(tt::ChipId device_id);
    void clear_dram_state(tt::ChipId device_id);
    void clear_launch_messages_on_eth_cores(tt::ChipId device_id);
    // Take the cores out of reset state. This should be called after setting the correct program counter for execution.
    void reset_cores(tt::ChipId device_id);

    void terminate_active_ethernet_cores_on_all_chips();
    void assert_active_ethernet_cores_to_reset(tt::ChipId device_id);
    void assert_tensix_workers_impl(tt::ChipId device_id);
    void assert_inactive_ethernet_cores(tt::ChipId device_id);
    void assert_dram_cores(tt::ChipId device_id);
    void assert_dispatch_cores(tt::ChipId device_id);

    CoreCoord virtual_noc0_coordinate(tt::ChipId device_id, uint8_t noc_index, CoreCoord coord);
    // NoC coord (`noc_x`, `noc_y`) packed the way the firmware's bank-to-NoC tables hold one.
    uint32_t pack_bank_noc_xy(uint32_t noc_x, uint32_t noc_y) const;
    void generate_device_bank_to_noc_tables(tt::ChipId device_id);
    void generate_device_bank_to_noc_tables(
        tt::ChipId device_id,
        std::vector<int32_t>& dram_bank_offset_map,
        std::vector<int32_t>& l1_bank_offset_map,
        std::vector<uint16_t>& dram_bank_to_noc_xy,
        std::vector<uint16_t>& l1_bank_to_noc_xy);
    void generate_worker_logical_to_virtual_map(tt::ChipId device_id);
    void generate_worker_logical_to_virtual_map(
        tt::ChipId device_id,
        std::vector<uint8_t>& worker_logical_col_to_virtual_col,
        std::vector<uint8_t>& worker_logical_row_to_virtual_row);
    // tensor_prefetcher_signal_noc_xy for `device_id` (firmware_common.h): for each of the `num_dram_banks` banks
    // of the bank tables, the coords of the core that holds the bank's Tensor prefetcher op signal counters (its
    // DRISC, or the dispatch engine that runs the prefetcher), or zeros where the device runs no prefetcher.
    void generate_tensor_prefetcher_signal_table(
        tt::ChipId device_id, size_t num_dram_banks, std::vector<uint32_t>& tensor_prefetcher_signal_noc_xy) const;
    void initialize_device_bank_to_noc_tables(
        tt::ChipId device_id,
        const HalProgrammableCoreType& core_type,
        CoreCoord virtual_core,
        std::optional<CoreCoord> end_core);
    void initialize_worker_logical_to_virtual_tables(
        tt::ChipId device_id, const HalProgrammableCoreType& core_type, CoreCoord start_core, CoreCoord end_core);
    void initialize_firmware(
        tt::ChipId device_id,
        const HalProgrammableCoreType& core_type,
        CoreCoord virtual_core,
        dev_msgs::launch_msg_t::View launch_msg,
        dev_msgs::go_msg_t::ConstView go_msg,
        std::optional<CoreCoord> end_core = std::nullopt);
    void initialize_and_launch_firmware(tt::ChipId device_id);
    // An emulated device has no firmware to load or start; this writes the L1 state firmware launch leaves.
    void initialize_emulated_firmware_state(tt::ChipId device_id);
    dev_msgs::core_info_msg_t populate_core_info_msg(
        tt::ChipId device_id, HalProgrammableCoreType programmable_core_type) const;
    uint32_t get_active_erisc_launch_flag_addr();
    bool erisc_app_still_running(tt::ChipId device_id, CoreCoord virtual_core);
    void erisc_send_exit_signal(tt::ChipId device_id, CoreCoord virtual_core, bool is_idle_eth);

    // Wait for base FW to reach a terminal postcode (PASS/FAIL/SKIP). Idle eth only —
    // any terminal state, as long as we don't assert/deassert during that process
    bool wait_for_eth_fw_ready(tt::ChipId device_id, const CoreCoord& virtual_core, int timeout_ms = 20000);

    // Zero all ETH RISC interrupt-mode registers on core. No-op on archs that don't
    // expose this (num_interrupt_vecs == 0)
    void disable_eth_interrupts(tt::ChipId device_id, const CoreCoord& virtual_core);

    void assert_cores(tt::ChipId device_id);
    void teardown_simulator_ethernet_cores();

    GetControlPlaneFn get_control_plane_;
    dispatch_core_manager& dispatch_core_manager_;
    uint8_t num_hw_cqs_;
    size_t worker_l1_unreserved_start_;

    std::unordered_map<tt::ChipId, std::vector<int32_t>> dram_bank_offset_map_;
    std::unordered_map<tt::ChipId, std::vector<int32_t>> l1_bank_offset_map_;
    std::unordered_map<tt::ChipId, std::vector<uint16_t>> dram_bank_to_noc_xy_;
    std::unordered_map<tt::ChipId, std::vector<uint16_t>> l1_bank_to_noc_xy_;
    std::unordered_map<tt::ChipId, std::vector<uint8_t>> worker_logical_col_to_virtual_col_;
    std::unordered_map<tt::ChipId, std::vector<uint8_t>> worker_logical_row_to_virtual_row_;
    std::unordered_map<tt::ChipId, std::vector<uint32_t>> tensor_prefetcher_signal_noc_xy_;

    // Reads device events while the firmware runs; started before launch, stopped first at teardown.
    std::unique_ptr<internal::DeviceEventListener> device_events_;

    bool initialized_ = false;
};

}  // namespace tt::tt_metal
