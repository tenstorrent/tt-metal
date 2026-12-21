// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Triage hang app that dispatches a TTNN-level operation which intentionally hangs.
// Exercises the dispatcher op-id -> Inspector operationName/parameters decode path
// in tools/triage/dump_running_operations.py.

#include <csignal>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/prctl.h>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>

#include "add_integers_hang_op.hpp"
#include "stop_simulation_on_termination.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/types.hpp"

int main() {
    // Killed while hung -- which is the whole point of this app -- we still have to release the
    // simulator, so exit rather than die on SIGTERM.
    tt::tt_metal::triage_hang_apps::stop_simulation_on_termination();
    if (std::getenv("TT_TRIAGE_HANG_APP_STAY_ALIVE")) {
        // If the test process dies without stopping us, die with it instead of holding the card forever.
        ::prctl(PR_SET_PDEATHSIG, SIGKILL);
    }

    auto mesh_device = tt::tt_metal::distributed::MeshDevice::create_unit_mesh(0);

    constexpr uint32_t M = tt::constants::TILE_HEIGHT;
    constexpr uint32_t N = tt::constants::TILE_WIDTH;
    std::vector<bfloat16> a_data(M * N, bfloat16(1.0f));
    std::vector<bfloat16> b_data(M * N, bfloat16(2.0f));

    tt::tt_metal::TensorLayout tile_layout(
        ttnn::DataType::BFLOAT16,
        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
        ttnn::MemoryConfig(tt::tt_metal::BufferType::DRAM));
    tt::tt_metal::TensorSpec spec(ttnn::Shape({M, N}), tile_layout);

    ttnn::Tensor a = ttnn::Tensor::from_vector<bfloat16>(a_data, spec, mesh_device.get());
    ttnn::Tensor b = ttnn::Tensor::from_vector<bfloat16>(b_data, spec, mesh_device.get());

    // Read by dump_semaphores, same as in add_2_integers_hang.
    auto global_semaphore =
        ttnn::global_semaphore::create_global_semaphore(mesh_device.get(), ttnn::CoreRange({0, 0}, {0, 0}), 3);
    auto incremented_semaphore =
        ttnn::global_semaphore::create_global_semaphore(mesh_device.get(), ttnn::CoreRange({0, 0}, {0, 0}), 5);

    try {
        // When test_triage.py starts this app on a simulator, it reads the device only after this line; in attach
        // mode, whoever started the app waits for it. Until device init is done the Tensix tile is held in reset, and
        // on the Quasar emulator a read of its debug registers never completes.
        std::cout << "[hang-app] launching the workload that hangs." << std::endl;
        ttnn::Tensor result = triage_hang_apps::add_integers_hang(
            a, b, static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(incremented_semaphore)));
        // Force the dispatch to actually complete (which it won't — the kernel hangs).
        // Reading back will block until the op finishes or times out.
        std::cout << "Number of elements: " << result.to_vector<bfloat16>().size() << std::endl;
    } catch (const std::runtime_error& e) {
        // Being torn down: teardown has closed the link to the simulator, so this failure is the
        // expected end of the wait, not a fault to report.
        if (tt::tt_metal::triage_hang_apps::termination_requested()) {
            tt::tt_metal::triage_hang_apps::park_until_process_exits();
        }
        std::string error_msg = e.what();
        if (error_msg.find("device timeout") != std::string::npos || error_msg.find("Timeout (") != std::string::npos) {
            std::cout << "Device timeout detected as expected." << std::endl;  // test_triage.py waits for this line
            if (std::getenv("TT_TRIAGE_HANG_APP_STAY_ALIVE")) {
                // Stay alive so triage reads this process's Inspector RPC; test_hang_report.py needs the exit.
                for (;;) {
                    ::pause();
                }
            }
            std::_Exit(0);
        }
        throw;
    }

    mesh_device->close();
    return 0;
}
