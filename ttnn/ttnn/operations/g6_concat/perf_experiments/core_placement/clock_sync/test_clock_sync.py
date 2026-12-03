# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Is the per-position kernel-start skew real (cores start later) or a per-core timer offset?

One NCRISC kernel on all worker cores. Core (0,0) waits WAIT_CYCLES after its start (longer than any
start skew), then multicasts a semaphore to every other core (two rectangles, virtual coords) and
everyone - waiting on the semaphore - records zone SYNC the moment it sees it. The multicast lands
within NoC hop latency (tens of cycles) everywhere, so:
  - SYNC offsets ~flat while KERNEL-start offsets show the ~600-cycle pattern -> the start skew is real;
  - SYNC offsets repeat the KERNEL-start pattern -> it is a timer offset (an artifact of the clocks).
Analyse with sync_offsets.py on the run's profile_log_device.csv.
"""
import pytest
import ttnn

WAIT_CYCLES = 4000
LAUNCHES = 6

KERNEL = r"""
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
void kernel_main() {
    constexpr uint32_t sem_id = get_compile_time_arg_val(0);
    const uint32_t is_master = get_arg_val<uint32_t>(0);
    const uint32_t sem_addr = get_semaphore(sem_id);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    if (is_master) {
        riscv_wait(get_compile_time_arg_val(1));
        *sem = 1;
        noc_semaphore_set_multicast(sem_addr,
            get_noc_multicast_addr(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3),
                                   get_arg_val<uint32_t>(4), sem_addr), get_arg_val<uint32_t>(5));
        noc_semaphore_set_multicast(sem_addr,
            get_noc_multicast_addr(get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8),
                                   get_arg_val<uint32_t>(9), sem_addr), get_arg_val<uint32_t>(10));
        { DeviceZoneScopedN("SYNC"); }
        noc_async_write_barrier();
    } else {
        while (*sem == 0) {
        }
        { DeviceZoneScopedN("SYNC"); }
    }
    *sem = 0;
}
"""


def _rects(device, grid):
    """Maximal runs of contiguous virtual x (same virtual y span) -> multicast rectangles."""
    vx = [device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(grid.x)]
    vy = [device.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(grid.y)]
    assert vy == list(range(vy[0], vy[0] + grid.y))
    runs, start = [], 0
    for i in range(1, grid.x + 1):
        if i == grid.x or vx[i] != vx[i - 1] + 1:
            runs.append((vx[start], vx[i - 1], i - start))
            start = i
    return [(x0, vy[0], x1, vy[-1], n * grid.y) for x0, x1, n in runs]


@pytest.fixture
def device():
    # Own device: this file runs with its own pytest.ini (rootdir = this folder) so pytest does not import
    # the ttnn source tree a second time as a package; the repo conftest and its fixture stay out.
    dev = ttnn.open_device(device_id=0)
    yield dev
    ttnn.ReadDeviceProfiler(dev)
    ttnn.close_device(dev)


@pytest.mark.parametrize("right_first", [False, True])
def test_clock_sync(device, right_first):
    grid = device.compute_with_storage_grid_size()
    rects = _rects(device, grid)
    assert len(rects) == 2, rects
    master = ttnn.CoreCoord(0, 0)
    mv = device.worker_core_from_logical_core(master)
    args = []
    for x0, y0, x1, y1, n in rects[::-1] if right_first else rects:
        inside = x0 <= mv.x <= x1 and y0 <= mv.y <= y1
        args += [x0, y0, x1, y1, n - 1 if inside else n]
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    rt = ttnn.RuntimeArgs()
    for y in range(grid.y):
        for x in range(grid.x):
            rt[x][y] = ([1] + args) if (x, y) == (0, 0) else [0] + [0] * 10
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=[0, WAIT_CYCLES],
        runtime_args=rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=all_cores, initial_value=0)]
    t = ttnn.from_torch(__import__("torch").zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    for _ in range(LAUNCHES):
        desc = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=sems, cbs=[])
        ttnn.generic_op([t, t], desc)
        ttnn.synchronize_device(device)
    print("CLOCK_SYNC rects", rects, "master virtual", (mv.x, mv.y))
