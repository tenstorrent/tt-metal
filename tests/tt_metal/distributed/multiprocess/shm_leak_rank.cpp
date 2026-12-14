// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Rank program for tests/scripts/multihost/repro_mpi_shm_leak.sh. Every rank creates the DistributedContext, opens
// a MeshDevice (the devices go through UMD), prints the /dev/shm files it has mapped, and then either faults or
// holds the devices open before closing them normally.
//
// Usage: shm_leak_rank <rows> <cols> <fault_rank> <hold_seconds>
//   fault_rank: this rank dereferences a null pointer after the open; -1 means no rank faults.

#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>

#include <unistd.h>

using namespace tt::tt_metal::distributed;
using tt::tt_metal::distributed::multihost::DistributedContext;

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <rows> <cols> <fault_rank> <hold_seconds>\n", argv[0]);
        return 2;
    }
    const int rows = std::stoi(argv[1]);
    const int cols = std::stoi(argv[2]);
    const int fault_rank = std::stoi(argv[3]);
    const int hold_seconds = std::stoi(argv[4]);

    DistributedContext::create(argc, argv);
    const auto& ctx = *DistributedContext::get_current_world();
    const int rank = *ctx.rank();
    const int pid = static_cast<int>(::getpid());

    auto mesh = MeshDevice::create(MeshDeviceConfig(MeshShape(rows, cols)));
    ctx.barrier();

    std::ifstream maps("/proc/self/maps");
    std::string line;
    std::string last;
    while (std::getline(maps, line)) {
        const auto at = line.find("/dev/shm/");
        if (at != std::string::npos && line.compare(at, std::string::npos, last) != 0) {
            last = line.substr(at);
            std::printf("rank %d pid %d maps %s\n", rank, pid, last.c_str());
        }
    }
    std::printf("rank %d pid %d ready\n", rank, pid);
    std::fflush(stdout);
    ctx.barrier();

    if (rank == fault_rank) {
        std::printf("rank %d pid %d dereferencing a null pointer\n", rank, pid);
        std::fflush(stdout);
        volatile int* null_pointer = nullptr;
        *null_pointer = 1;
    }

    std::this_thread::sleep_for(std::chrono::seconds(hold_seconds));
    mesh->close();
    mesh.reset();
    std::printf("rank %d pid %d closed the mesh\n", rank, pid);
    std::fflush(stdout);
    ctx.barrier();
    return 0;
}
