# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the parent/observer chip-lock wait from tt-metal#60854 on an idle hardware host.

Run with TTNN installed: python tests/scripts/single_card/repro_observer_chip_lock.py
Requires a UMD build that reports the owner PID in its CHIP_IN_USE contention warning.
"""

import os
import re
import signal
import subprocess
import sys

# This is the call the observer used to make indirectly during gtest registration.
QUERY = "import sys, ttnn; sys.exit(0 if ttnn.GetNumAvailableDevices() > 0 else 1)"


def hold_chip_and_wait_for_observer():
    import ttnn

    if ttnn.GetNumAvailableDevices() == 0:
        raise RuntimeError("This reproducer needs a visible Tenstorrent device")
    print(f"Parent {os.getpid()} owns the chip. Starting observer.", flush=True)
    try:
        result = subprocess.run(
            [sys.executable, "-c", QUERY], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10
        )
    except subprocess.TimeoutExpired as error:
        # run() has killed and reaped our own observer. A timeout by itself proves nothing.
        log = (error.stdout or b"").decode(errors="replace")
        print(log, flush=True)
        warning = rf"Waiting for lock 'CHIP_IN_USE_\d+_PCIe'[^\n]*\bPID: {os.getpid()}\b"
        if not re.search(warning, log):
            raise RuntimeError("Observer timed out without identifying this parent as the chip owner") from error
        print("Reproduced contention. Observer reaped. Parent will now exit normally.", flush=True)
        return
    raise RuntimeError(
        f"Observer exited before the deadline (status {result.returncode}):\n{result.stdout.decode(errors='replace')}"
    )


def main():
    # Keep the controller device-free so a fresh process can verify release after the parent exits.
    with subprocess.Popen([sys.executable, __file__, "--holder"], start_new_session=True) as parent:
        try:
            if parent.wait(timeout=60) != 0:
                raise RuntimeError("Holder failed to reproduce the expected contention")
        finally:
            if parent.poll() is None:
                os.killpg(parent.pid, signal.SIGKILL)
                parent.wait()
    subprocess.run([sys.executable, "-c", QUERY], check=True, timeout=60)
    print("PASS: fresh process acquired the device after parent exit.", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--holder"]:
        hold_chip_and_wait_for_observer()
    elif len(sys.argv) == 1:
        main()
    else:
        sys.exit(f"Usage: {sys.executable} {sys.argv[0]}")
