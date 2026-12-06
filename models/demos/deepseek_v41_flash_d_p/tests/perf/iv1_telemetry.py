# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IV.1 (OV-128): the chips' telemetry sampled from the kernel driver's sysfs (tt_aiclk, hwmon temp1 / power1 /
curr1) in a SEPARATE process (no GIL shared with the measured process, no device command queue touched: the driver
serves these from the ARC telemetry table, ~2.5 us a read).

    python3 -I iv1_telemetry.py <out.bin> <period_ms> [<pid>]

Reads single bytes from stdin: b"1" starts sampling, b"0" pauses it, EOF ends the process. One record a sample:
int64 CLOCK_MONOTONIC ns (= time.perf_counter's clock on Linux), then per device (sorted /sys/class/tenstorrent
entries, the order of ``devices`` in <out.bin>.json) uint16 aiclk MHz, int32 temp m°C, uint32 power uW, uint32 current
mA; then the host counters ``HOST`` (int64 each: /proc/vmstat direct-reclaim / compaction / fault / swap counters and
the /proc/pressure memory / cpu stall totals in us), ``SYS`` (the TLB shootdown interrupts summed over CPUs, /proc/stat's
cpu user / system / idle / irq / softirq ticks and procs_running); with <pid>: ``THREAD`` (its main thread's state (ord), utime and
stime ticks, the CPU it last ran on and that CPU's scaling_cur_freq kHz; the process's threads in state R). Standard
library only."""

import glob
import json
import os
import select
import struct
import sys
import time

HOST = (
    "allocstall",  # vmstat allocstall_normal + allocstall_movable (direct reclaim entries)
    "compact_stall",
    "pgmajfault",
    "pgscan_direct",
    "pswpin",
    "psi_mem_some_us",
    "psi_mem_full_us",
    "psi_cpu_some_us",
)


SYS = ("tlb_shootdowns", "call_ipis", "cpu_user", "cpu_system", "cpu_idle", "cpu_irq", "cpu_softirq", "procs_running")


def _read_all(fd) -> str:
    os.lseek(fd, 0, 0)
    parts = []
    while True:
        b = os.read(fd, 1 << 16)
        if not b:
            break
        parts.append(b)
    return b"".join(parts).decode(errors="replace")


def _sys(intr_fd, stat_fd) -> list:
    tlb = cal = 0
    try:
        for line in _read_all(intr_fd).splitlines():
            h = line.lstrip()
            if h.startswith("TLB:"):
                tlb = sum(int(x) for x in line.split()[1:] if x.isdigit())
            elif h.startswith("CAL:"):
                cal = sum(int(x) for x in line.split()[1:] if x.isdigit())
    except OSError:
        pass
    cpu, run = [0] * 5, 0
    try:
        for line in os.pread(stat_fd, 1 << 16, 0).decode().splitlines():
            if line.startswith("cpu "):
                f = [int(x) for x in line.split()[1:]]
                cpu = [f[0] + f[1], f[2], f[3], f[5], f[6]]
            elif line.startswith("procs_running"):
                run = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return [tlb, cal] + cpu + [run]


THREAD = ("main_state", "main_utime", "main_stime", "main_cpu", "main_cpu_khz", "threads_running")


def _thread(pid, freq_fds) -> list:
    def stat(path):
        try:
            with open(path, "rb") as f:
                b = f.read()
            return b[b.rindex(b")") + 2 :].split()
        except (OSError, ValueError):
            return None

    m = stat(f"/proc/{pid}/task/{pid}/stat")
    if m is None:
        return [0] * len(THREAD)
    cpu = int(m[36])
    try:
        khz = int(os.pread(freq_fds[cpu], 32, 0)) if 0 <= cpu < len(freq_fds) and freq_fds[cpu] >= 0 else 0
    except (OSError, ValueError):
        khz = 0
    run = 0
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            s = stat(f"/proc/{pid}/task/{t}/stat")
            run += 1 if s is not None and s[0] == b"R" else 0
    except OSError:
        pass
    return [m[0][0], int(m[11]), int(m[12]), cpu, khz, run]


def _host_counters(vm_fd, pm_fd, pc_fd) -> list:
    v = {}
    try:
        for line in os.pread(vm_fd, 1 << 16, 0).decode().splitlines():
            k, _, x = line.partition(" ")
            v[k] = x
    except OSError:
        pass

    def g(k):
        try:
            return int(v.get(k, 0))
        except ValueError:
            return 0

    def psi(fd, kind):
        try:
            for line in os.pread(fd, 512, 0).decode().splitlines():
                if line.startswith(kind):
                    return int(line.rsplit("total=", 1)[1])
        except (OSError, ValueError, IndexError):
            pass
        return 0

    return [
        g("allocstall_normal") + g("allocstall_movable"),
        g("compact_stall"),
        g("pgmajfault"),
        g("pgscan_direct"),
        g("pswpin"),
        psi(pm_fd, "some"),
        psi(pm_fd, "full"),
        psi(pc_fd, "some"),
    ]


def main(out: str, period_ms: float, pid: int = 0) -> None:
    devs = sorted(glob.glob("/sys/class/tenstorrent/tenstorrent!*"), key=lambda d: int(d.rsplit("!", 1)[1]))
    fds = []
    for d in devs:
        hw = (glob.glob(d + "/device/hwmon/*") or [None])[0]

        def op(p):
            try:
                return os.open(p, os.O_RDONLY)
            except OSError:
                return -1

        fds.append(
            (
                op(d + "/tt_aiclk"),
                op(hw + "/temp1_input") if hw else -1,
                op(hw + "/power1_input") if hw else -1,
                op(hw + "/curr1_input") if hw else -1,
            )
        )
    with open(out + ".json", "w") as f:
        cols = list(HOST) + list(SYS) + (list(THREAD) if pid else [])
        json.dump({"devices": [os.path.basename(d) for d in devs], "period_ms": period_ms, "host": cols}, f)
    fmt = "<q" + "HiII" * len(devs) + "q" * len(cols)
    ncpu = os.cpu_count() or 0
    freq_fds = []
    for c in range(ncpu):
        try:
            freq_fds.append(os.open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq", os.O_RDONLY))
        except OSError:
            freq_fds.append(-1)

    def opn(p):
        try:
            return os.open(p, os.O_RDONLY)
        except OSError:
            return -1

    vm_fd, pm_fd, pc_fd = opn("/proc/vmstat"), opn("/proc/pressure/memory"), opn("/proc/pressure/cpu")
    intr_fd, stat_fd = opn("/proc/interrupts"), opn("/proc/stat")

    def rd(fd):
        if fd < 0:
            return 0
        try:
            return int(os.pread(fd, 32, 0))
        except (OSError, ValueError):
            return 0

    on = False
    period = period_ms / 1e3
    with open(out, "wb", buffering=1 << 20) as f:
        nxt = time.monotonic()
        while True:
            wait = max(0.0, nxt - time.monotonic()) if on else None
            r, _, _ = select.select([sys.stdin], [], [], wait)
            if r:
                b = os.read(sys.stdin.fileno(), 64)
                if not b:
                    break
                for c in b:
                    if c in (ord("0"), ord("1")):
                        on = c == ord("1")
                if on:
                    nxt = time.monotonic()
                else:
                    f.flush()
                continue
            if not on:
                continue
            t = time.monotonic_ns()
            vals = []
            for a, tm, pw, cu in fds:
                vals += [min(rd(a), 65535), rd(tm), min(rd(pw), 2**32 - 1), min(rd(cu), 2**32 - 1)]
            vals += _host_counters(vm_fd, pm_fd, pc_fd)
            vals += _sys(intr_fd, stat_fd)
            if pid:
                vals += _thread(pid, freq_fds)
            f.write(struct.pack(fmt, t, *vals))
            nxt += period
            if nxt < time.monotonic():
                nxt = time.monotonic()


def load(path: str):
    """(offline) -> (devices, [(t_ns, [(aiclk, temp_mC, power_uW, curr_mA)] per device, {host counter: value})])."""
    with open(path + ".json") as f:
        meta = json.load(f)
    n = len(meta["devices"])
    host = meta.get("host", [])
    fmt = "<q" + "HiII" * n + "q" * len(host)
    sz = struct.calcsize(fmt)
    rows = []
    with open(path, "rb") as f:
        data = f.read()
    for o in range(0, len(data) - sz + 1, sz):
        v = struct.unpack_from(fmt, data, o)
        rows.append((v[0], [tuple(v[1 + 4 * i : 5 + 4 * i]) for i in range(n)], dict(zip(host, v[1 + 4 * n :]))))
    return meta["devices"], rows


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
