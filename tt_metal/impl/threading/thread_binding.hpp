// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

namespace tt::tt_metal::thread_binding {

// Picks the CPU for a pool's next worker from its NUMA node's CPUs: one the pool does not hold yet, then the
// least-used, round robin from `next` among ties. Counts the pick in workers_per_cpu and moves `next` past it.
uint32_t pick_cpu(
    const std::vector<uint32_t>& node_cpus,
    const std::vector<uint32_t>& pool_cpus,
    std::unordered_map<uint32_t, uint32_t>& workers_per_cpu,
    size_t& next);

// The CPUs of a node set aside for one of the host's devices on that node: the node's CPUs split into num_slots equal
// blocks in device order, of which this device gets block `slot`. Processes that share a host and each open only some
// of its devices therefore pick disjoint CPUs without coordinating. With more devices than CPUs, a device gets the one
// CPU at its slot modulo the CPU count.
std::vector<uint32_t> device_cpu_block(const std::vector<uint32_t>& node_cpus, size_t slot, size_t num_slots);

// Each device's slot among the host's devices on its NUMA node, and how many devices that node has, from the NUMA node
// of every device on the host keyed by its PCIe device number. Devices with an unknown node (-1) get no slot.
struct DeviceSlot {
    int numa_node;
    size_t slot;
    size_t num_slots;
};
std::unordered_map<int, DeviceSlot> device_slots(const std::map<int, int>& numa_node_per_pcie_device);

// Counts a pool's CPUs as free again. Once no CPU is taken, picks restart at the front of each node's CPUs.
void release_cpus(
    const std::vector<uint32_t>& cpus,
    std::unordered_map<uint32_t, uint32_t>& workers_per_cpu,
    std::unordered_map<int, size_t>& next_per_node);

}  // namespace tt::tt_metal::thread_binding
