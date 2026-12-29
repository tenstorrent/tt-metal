# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""UMD simulation host that all test processes attach to; run by SimulationServer.

Prints READY_MARKER and the server directory once serving, then serves until "exit"
on stdin, stdin EOF or SIGTERM. Exits with SIMULATOR_EXITED_CODE if the simulator
process it started exits first.

Usage: sim_host.py <RTL simulator build directory>
"""

import os
import select
import signal
import sys
from pathlib import Path

import tt_umd

READY_MARKER = "SIM_HOST_READY"
SIMULATOR_EXITED_CODE = 3
CHILD_POLL_S = 0.5


def _park_tensix_cores(arch, devices) -> None:
    """Same RTL bring-up tt-exalens does as host: release every Tensix onto a harmless loop."""
    for device in devices.values():
        soc_descriptor = device.get_soc_descriptor()
        for core in soc_descriptor.get_cores(tt_umd.CoreType.TENSIX):
            if arch == tt_umd.ARCH.BLACKHOLE:
                core_noc0 = soc_descriptor.translate_coord_to(
                    core, tt_umd.CoordSystem.NOC0
                )
                # jal x0, 0
                device.noc_write32(core_noc0.x, core_noc0.y, 0, 0x6F)
                device.deassert_risc_reset(core, tt_umd.RiscType.BRISC)
            elif arch == tt_umd.ARCH.QUASAR:
                device.deassert_risc_reset(core, tt_umd.RiscType.ALL)


def _has_child() -> bool:
    try:
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False
    return True


def _reap_exited_child():
    """Status of a child that has exited (reaped here), or None while all children run."""
    try:
        return os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG)
    except ChildProcessError:
        return "reaped elsewhere"


def _serve(watch_child: bool):
    """Block until "exit" or EOF on stdin (returns None), or a child exits (returns its status)."""
    stdin_fd = sys.stdin.fileno()
    pending = b""
    while True:
        if watch_child:
            status = _reap_exited_child()
            if status is not None:
                return status
        readable, _, _ = select.select(
            [stdin_fd], [], [], CHILD_POLL_S if watch_child else None
        )
        if not readable:
            continue
        chunk = os.read(stdin_fd, 4096)
        if not chunk:
            return None
        *lines, pending = (pending + chunk).split(b"\n")
        if any(line.strip() == b"exit" for line in lines):
            return None


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2

    # SystemExit runs the finally below, which releases the emulator.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))

    options = tt_umd.SimulationConnectorOptions()
    options.simulator_directory = Path(sys.argv[1])
    options.serve_over_sockets = True
    connection, devices, _ = tt_umd.SimulationConnector.discover(options)
    try:
        if connection.role != tt_umd.SimulationConnector.Role.HOST:
            print(
                f"{sys.argv[1]} is the directory of a running simulation server, "
                "not a simulator build",
                file=sys.stderr,
            )
            return 1
        if connection.backend == tt_umd.SimulationBackendType.RTL:
            _park_tensix_cores(connection.arch, devices)

        print(f"{READY_MARKER} {connection.server_directory}", flush=True)
        # UMD starts the RTL simulator as our child and never waits on it.
        child_status = _serve(watch_child=_has_child())
        if child_status is not None:
            print(
                f"Simulator process exited while serving ({child_status}); stopping.",
                file=sys.stderr,
                flush=True,
            )
            sys.stdout.flush()
            # Teardown would send the exit command to a simulator that is gone and can block
            # forever, and a client request in flight may hold the device; nothing is left to release.
            os._exit(SIMULATOR_EXITED_CODE)
    finally:
        devices.clear()
    return 0


if __name__ == "__main__":
    sys.exit(main())
