# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn._ttnn.drisc_service: a Client's seats, the page layout constants, and the commands a Tensix core posts.

Moves no data: the C++ tests (unit_tests_drisc_service) drive the seats. Run with
TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0, which leaves the DRISCs to the service.
"""

import gc
import os

import pytest
import ttnn

from tt_py_test_utils_common.utility_functions import run_for_blackhole

pytestmark = [
    run_for_blackhole("the DRISC service is Blackhole-only"),
    pytest.mark.skipif(
        os.environ.get("TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES") != "0",
        reason="metal may hold the DRISCs; set TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0",
    ),
]

BANK = 0
NOCS = (0, 1)
#: The kernel and its lists address DRAM and PCIe memory in 64 B units.
NOC_ALIGNMENT = 64
COMMAND_WORDS = 6
FIRST_MULTICAST_VC = 4


def test_client_seats_and_commands(device, expect_error):
    ds = ttnn._ttnn.drisc_service
    assert (ds.PAGE_DONE_WORD, ds.PAGE_HOLDS_ACKED_WORD, ds.PAGE_RETIRED_WORD) == (0, 2, 3)

    core = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    pages = -(-base // ds.PAGE_BYTES) * ds.PAGE_BYTES
    client = ds.Client(
        device,
        device.get_device_ids()[0],
        [BANK],
        lambda bank, noc: (pages + noc * ds.PAGE_BYTES, core.x, core.y),
        [FIRST_MULTICAST_VC - 1],
    )
    seats = [client.seat(BANK, noc) for noc in NOCS]
    assert len({(seat.drisc_x, seat.drisc_y) for seat in seats}) == len(NOCS)
    for noc, seat in zip(NOCS, seats):
        assert (
            len({seat.command_queue_addr, seat.doorbell_addr, seat.run_addr, seat.holds_addr, seat.discard_addr}) == 5
        )
        assert client.run_count(BANK, noc) == 0
        copy = ds.bank_copy_command(seat, 0, core.x, core.y, pages, NOC_ALIGNMENT)
        assert len(copy) == COMMAND_WORDS
        assert len(ds.bank_list_command(seat, 0, ds.MAX_LIST_COPIES)) == COMMAND_WORDS
        for count in (0, ds.MAX_LIST_COPIES + 1):
            with expect_error(RuntimeError, "a list runs 1 to"):
                ds.bank_list_command(seat, 0, count)
        with expect_error(RuntimeError, "runs past the"):
            ds.bank_copy_command(seat, 1 << 40, core.x, core.y, pages, NOC_ALIGNMENT)
    with expect_error(RuntimeError, "not one of this client's banks"):
        client.seat(BANK + 1, 0)
    with expect_error(ValueError, "one VC per bank"):
        ds.Client(device, device.get_device_ids()[0], [BANK], lambda bank, noc: (pages, core.x, core.y), [])

    with expect_error(RuntimeError, f"bank {BANK} NoC1 seat cannot write on NoC0 VC {FIRST_MULTICAST_VC}"):
        # The VCs follow the banks as given.
        ds.Client(
            device,
            device.get_device_ids()[0],
            [BANK + 1, BANK],
            lambda bank, noc: (pages, core.x, core.y),
            [0, FIRST_MULTICAST_VC],
        )
    with expect_error(ValueError, "repeats a bank"):
        ds.Client(device, device.get_device_ids()[0], [BANK, BANK], lambda bank, noc: (pages, core.x, core.y))
    other_chip = max(device.get_device_ids()) + 1
    with expect_error(ValueError, "not one of the mesh's chips"):
        ds.Client(device, other_chip, [BANK], lambda bank, noc: (pages, core.x, core.y))
    with expect_error(RuntimeError, "must be 16 B aligned"):
        ds.Client(device, device.get_device_ids()[0], [BANK], lambda bank, noc: (pages + 8, core.x, core.y))
    with expect_error(RuntimeError, "is not a NoC coordinate"):
        ds.Client(device, device.get_device_ids()[0], [BANK], lambda bank, noc: (pages, 1 << 6, core.y))

    assert client.detach()
    assert client.detach(), "a second detach differs"
    with expect_error(RuntimeError, "seat is detached"):
        client.seat(BANK, 0)
    del client
    gc.collect()
