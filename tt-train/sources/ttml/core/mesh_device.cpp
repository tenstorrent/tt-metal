// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mesh_device.hpp"

#include "hostdevcommon/common_values.hpp"
#include "ttnn/device.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/distributed/types.hpp"

namespace ttml::core {

MeshDevice::MeshDevice(
    const tt::tt_metal::distributed::MeshShape& shape,
    const std::vector<int>& device_ids,
    std::size_t num_command_queues) :
    m_mesh_device(ttnn::distributed::open_mesh_device(
        shape,
        DEFAULT_L1_SMALL_SIZE,
        DEFAULT_TRACE_REGION_SIZE,
        num_command_queues,
        // The type ttnn.open_mesh_device picks: ETH on N300 and T3K, where WORKER runs out of dispatch cores for
        // two command queues.
        tt::tt_metal::DispatchCoreConfig{ttnn::device::create_cluster_aware_dispatch_config().get_dispatch_core_type()},
        /*offset=*/std::nullopt,
        /*physical_device_ids=*/device_ids)) {
    assert(m_mesh_device);
}

[[nodiscard]] ttnn::distributed::MeshDevice& MeshDevice::get_device() {
    assert(m_mesh_device);
    return *m_mesh_device;
}

[[nodiscard]] std::shared_ptr<ttnn::distributed::MeshDevice> MeshDevice::get_device_ptr() const {
    return m_mesh_device;
}

MeshDevice::~MeshDevice() {
    assert(m_mesh_device);
    ttnn::distributed::close_mesh_device(m_mesh_device);
}

}  // namespace ttml::core
