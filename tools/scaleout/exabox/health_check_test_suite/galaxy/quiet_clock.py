#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""quiet_clock.py: the clock check at every quiet.

Every quiet (the burst's cold half and its open-mesh idle, the after-sustained step's quiet, the sustained stage's lead quiet and
the quiet after each chunk) first asks every live chip for its idle clock (AICLK_GO_LONG_IDLE, ARC 0x54, as
ub0_repro.py's end-of-run go_long_idle does) and polls every chip's tt_aiclk until all read <= 800 MHz: the quiet counts
only from there. The wait is capped at 5 min (healthy chips: under 1 s, go_long_idle's 0.34-0.39 s for
32 chips). A chip still above 800 MHz then is one QUIET WARN line (a finding, a WARN in the report) naming it by BDF and tray 1-4 with its last
reading; the quiet and the run go on without it, and later quiets of the same process do not wait for it again.
With the mesh open, tt-umd holds this process's max-clock vote in the driver (the power state ioctl on its device fds),
and the firmware keeps a chip at full clock while any vote stands, whatever 0x54 says. So the idle request first drops
that vote (kmd_vote), as tt-umd's own idle clock state does.
After a quiet taken with the mesh open, busy() puts the vote back (AICLK_GO_BUSY, ARC 0x52, to a chip with no vote to
restore and not named stuck), so the next load runs at full clock, and logs every chip's clock at the load start.
Nothing here reads or changes a power limit: only the max-clock vote, the two clock-state messages and sysfs clock reads.
"""
import fcntl
import json
import os
import struct
import subprocess
import sys
import time

from chunk_sched import tray_of  # noqa: E402  the one tray_of, bus & 0xF0 -> tray 1-4

IDLE_MHZ = 800  # cold idle AICLK (ub0_repro.IDLE_MHZ)
LOST_AICLK = 100000  # tt_aiclk reads 0xFFFFFFFF (or fails) once a chip is gone
MSG_GO_BUSY, MSG_GO_LONG_IDLE = 0x52, 0x54
CAP_S = float(os.environ.get("TRAY_QUIET_CLK_CAP_S") or 300)  # 5 min, then a FINDING
RESEND_S = 30.0  # a chip still above idle gets the idle request again this often
SAY_S = 30.0  # a progress line naming the chips still above idle (the broker reaps 300 s of silence)
POLL_S = 0.25
BUSY_WAIT_S = 5.0  # after GO_BUSY: wait at most this long for the clocks to rise, then log them
SEND_TIMEOUT_S = 60.0
STOP_POLL_S = 0.25  # how often a running idle send looks at the stop request
SET_POWER_STATE = (0xFA << 8) | 15  # _IO(TENSTORRENT_IOCTL_MAGIC, 15)
POWER_BUSY, POWER_IDLE = 0xF, 0xE  # tt-umd's 4 power flags: max AI clock, MRISC PHY, Tensix, L2CPU; idle drops max
DEV_DIR = os.path.join("/dev", "tenstorrent")


def sysfs_aiclk(cid):
    try:
        with open(
            os.path.join(
                os.environ.get("UB0_SYS_ROOT", "/sys"), "class", "tenstorrent", f"tenstorrent!{cid}", "tt_aiclk"
            )
        ) as f:
            return int(f.read().strip() or "0")
    except (OSError, ValueError):
        return None


def send_batch(cids, code):
    """The sender arc_send starts (quiet_clock.py send): ARC message `code` (no args) to each chip, each through its own
    short-lived tt-umd device (go_long_idle's way), one 'ARC {json}' line per chip as it goes."""
    import tt_umd

    for c in cids:
        r = dict(chip=c)
        try:
            d = tt_umd.TTDevice.create(c)
            d.init_tt_device()
            rc = d.arc_msg(code, True, [], 1000)
            del d
            if rc[0]:
                r["error"] = f"exit code {rc[0]:#x}"
        except Exception as e:  # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        print("ARC " + json.dumps(r), flush=True)


def kmd_vote(cids, busy):
    """Set this process's max-clock vote on each chip, as tt-umd's clock state does: the power state ioctl on each of
    its read-write DEV_DIR/<chip> fds (tt-umd's device fds; its read-only ones carry no vote). Returns the chips set; a
    chip with no such fd, or a driver without the ioctl, is left out."""
    want, done = set(cids), set()
    arg = struct.pack("<IIBBH14H", 40, 0, 0, 4, POWER_BUSY if busy else POWER_IDLE, *[0] * 14)
    for fd in os.listdir("/proc/self/fd"):
        try:
            dev = os.readlink(f"/proc/self/fd/{fd}")
            name = os.path.basename(dev)
            if os.path.dirname(dev) != DEV_DIR or not name.isdigit() or int(name) not in want:
                continue
            with open(f"/proc/self/fdinfo/{fd}") as f:
                mode = next(int(line.split()[1], 8) for line in f if line.startswith("flags:")) & os.O_ACCMODE
            if mode == os.O_RDWR:
                fcntl.ioctl(int(fd), SET_POWER_STATE, arg)
                done.add(int(name))
        except (OSError, StopIteration, ValueError):
            continue
    return done


def arc_send(cids, code, timeout_s=SEND_TIMEOUT_S, python=None, stop=None):
    """ARC message `code` (no args) to each chip (send_batch) in a child process of `python` (default: this one), under
    a timeout: a chip that stops answering never blocks the quiet. A sender past the timeout, or still running once the
    `stop` event is set (checked every STOP_POLL_S), is killed and reaped before this returns, so none of its requests
    can reach a chip after the next one (a late GO_LONG_IDLE after busy()'s GO_BUSY). Returns dict(sent, failed[,
    error]); the chips the sender reported before an error are counted."""
    rec = dict(sent=0, failed=[])
    argv = [python or sys.executable, os.path.realpath(__file__), "send", str(code), *map(str, cids)]
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            try:
                out, err = p.communicate(timeout=max(0.01, min(STOP_POLL_S, deadline - time.monotonic())))
                break
            except subprocess.TimeoutExpired:
                stopped = stop is not None and stop.is_set()
                if not stopped and time.monotonic() < deadline:
                    continue
                p.kill()
                out, err = p.communicate()
                rec["error"] = (
                    f"stopped: ARC {code:#x} was cut short by the stop request"
                    if stopped
                    else f"timeout: ARC {code:#x} did not finish within {timeout_s:g} s; the sender was stopped"
                )
                break
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    for line in out.splitlines():
        if line.startswith("ARC "):
            r = json.loads(line[4:])
            if "error" in r:
                rec["failed"].append(r)
            else:
                rec["sent"] += 1
    if p.returncode and "error" not in rec:
        rec["error"] = f"sender exit code {p.returncode}: {err.strip()[-200:]}"
    return rec


def alive(mhz):
    return mhz is not None and 0 < mhz < LOST_AICLK


def chip_list(cs):
    out = []
    for c in sorted(cs):
        if out and c == out[-1][1] + 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def grouped(clocks):
    """{chip: MHz} -> '1350 MHz chips 0-31' or '800 MHz chips 0-3; 1350 MHz chips 4-31' (ub0_repro.clocks_line's shape)."""
    by = {}
    for c, v in clocks.items():
        by.setdefault(f"{v} MHz" if alive(v) else "lost", []).append(c)
    return "; ".join(f"{k} chips {chip_list(cs)}" for k, cs in sorted(by.items(), key=lambda kv: min(kv[1])))


class QuietClock:
    """ids: {chip id: PCI address}. read(chip) -> MHz or None; send(chips, code) -> dict; vote(chips, busy) -> chips
    set (kmd_vote); say(line) logs one line;
    tick(what), if given, is called on each poll (a heartbeat for the stage's watchdog). Each settle() is one dict in
    self.log (the result JSON / rows keep it)."""

    def __init__(
        self,
        ids,
        read=sysfs_aiclk,
        send=arc_send,
        vote=kmd_vote,
        say=print,
        tick=None,
        cap_s=CAP_S,
        clock=time.monotonic,
        sleep=time.sleep,
    ):
        self.ids, self.read, self.send, self.vote, self.say, self.tick = dict(ids), read, send, vote, say, tick
        self.cap_s, self.clock, self.sleep = cap_s, clock, sleep
        self.stuck = {}  # chip -> its last MHz: named in a QUIET WARN, not waited for again
        self.log = []

    def name(self, c, mhz=None):
        pci = self.ids.get(c)
        return f"{pci} (tray {tray_of(pci) or '?'}) chip {c}" + (f" {mhz} MHz" if mhz is not None else "")

    def clocks(self):
        return {c: self.read(c) for c in self.ids}

    def hot(self, clocks):
        return sorted(c for c, v in clocks.items() if alive(v) and v > IDLE_MHZ and c not in self.stuck)

    def settle(self, label):
        """Idle request to every live chip, then poll until every chip reads <= IDLE_MHZ (capped at cap_s).
        Returns the record; its 'settle_s' is the time to idle clock, from which the caller counts the quiet."""
        t0 = self.clock()
        # the vote off every chip, named stuck too, before the first read: busy() puts it back on each chip on the bus
        self.vote(list(self.ids), False)
        clocks = self.clocks()
        hot = self.hot(clocks)
        # every live chip, not only the hot ones: a chip still throttled at this read rises later
        live = [c for c, v in clocks.items() if alive(v) and c not in self.stuck]
        rec = dict(label=label, chips=len(self.ids), requested=len(live), cap_s=self.cap_s)
        if live:
            r = self.send(live, MSG_GO_LONG_IDLE)
            if r.get("failed") or r.get("error"):
                rec["send"] = r
        last_send = last_say = t0
        while hot:
            clocks = self.clocks()
            hot = self.hot(clocks)
            now = self.clock()
            if not hot or now - t0 >= self.cap_s:
                break
            if self.tick:
                self.tick(f"quiet clock {label}")
            if now - last_send >= RESEND_S:
                last_send = now
                self.send(hot, MSG_GO_LONG_IDLE)
            if now - last_say >= SAY_S:
                last_say = now
                self.say(
                    f"QUIET CLOCK {label}: {now - t0:.0f} s, still above {IDLE_MHZ} MHz: "
                    + ", ".join(self.name(c, clocks[c]) for c in hot)
                )
            self.sleep(POLL_S)
        el = self.clock() - t0
        never = {c: clocks[c] for c in hot}
        lost = sorted(c for c, v in clocks.items() if not alive(v))
        earlier = sorted(c for c in self.stuck if alive(clocks.get(c)) and clocks[c] > IDLE_MHZ)
        rec.update(
            settle_s=round(el, 2),
            at_idle=sum(1 for v in clocks.values() if alive(v) and v <= IDLE_MHZ),
            never=[dict(chip=c, pci=self.ids.get(c), tray=tray_of(self.ids.get(c)), mhz=v) for c, v in never.items()],
            still_above_named_earlier=earlier,
            lost=lost,
        )
        self.stuck.update(never)
        self.say(
            f"QUIET CLOCK {label}: {rec['at_idle']}/{len(self.ids)} chips at <= {IDLE_MHZ} MHz after {el:.1f} s"
            + (f"; lost {chip_list(lost)}" if lost else "")
            + (
                f"; still above, named in an earlier quiet: {', '.join(self.name(c, clocks[c]) for c in earlier)}"
                if earlier
                else ""
            )
            + "; quiet counts from here"
        )
        if never:
            self.say(fail_line(label, [(self.ids.get(c), c, v) for c, v in never.items()], el, self.cap_s))
        self.log.append(rec)
        return rec

    def busy(self, label):
        """After a quiet with the mesh open: the max-clock vote back on every chip still on the bus, the busy request
        to a chip with no vote to restore and not named stuck (the next load runs at full clock), a short wait for the
        clocks to rise, then every chip's clock at the load start, logged."""
        on = [c for c, v in self.clocks().items() if alive(v)]
        voted = self.vote(on, True)
        rest = [c for c in on if c not in voted and c not in self.stuck]  # no busy request holds a chip named stuck
        r = self.send(rest, MSG_GO_BUSY) if rest else dict(sent=0, failed=[])
        t0 = self.clock()
        while True:
            clocks = self.clocks()
            if (
                all(not alive(v) or v > IDLE_MHZ or c in self.stuck for c, v in clocks.items())
                or self.clock() - t0 >= BUSY_WAIT_S
            ):
                break
            self.sleep(POLL_S)
        self.say(
            f"AICLK at load start ({label}): {grouped(clocks)}"
            + (f"; busy request: {r}" if r.get("failed") or r.get("error") else "")
        )
        if self.log and self.log[-1].get("label") == label:
            self.log[-1]["load_start_aiclk"] = clocks
        return clocks


def fail_line(label, never, waited_s, cap_s=CAP_S):
    """never: [(pci, chip, MHz)]. The finding: every chip by BDF and tray 1-4 with its last reading."""
    return (
        f"QUIET WARN {label}: chip(s) not at idle clock (<= {IDLE_MHZ} MHz) after {waited_s:.0f} s (cap "
        f"{cap_s:.0f} s): "
        + ", ".join(f"{p} (tray {tray_of(p) or '?'}) chip {c} at {v} MHz" for p, c, v in never)
        + "; the quiet went on without them"
    )


if __name__ == "__main__":
    # quiet_clock.py send <code> <chip>...: arc_send's sender
    if len(sys.argv) < 4 or sys.argv[1] != "send":
        sys.exit("usage: quiet_clock.py send <code> <chip>...")
    send_batch([int(c) for c in sys.argv[3:]], int(sys.argv[2], 0))
