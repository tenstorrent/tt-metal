#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fastd.py (the dispatcher of the fast server) against a stand-in worker: no device, no ttnn, no lock of the board.

    python3 test_fast_host.py        (standard library only; also collectable by pytest)

Each test starts a fastd of its own in a temporary directory (socket, logs, LIFE file, lock file, marker) with short
times: the queue's order by priority, a window's reuse and its close when idle, the answers during a serving life,
the BOARD DOWN marker after a reported timeout / a worker that died with the device open / a worker that does not
answer (never killed), ONE SIGTERM (the request in the worker finishes, the rest is answered "stopping"), and the
yield to another line's job that has the lock file open.
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FASTD = os.path.join(HERE, "..", "fastd.py")
RUN_BASE = f"/run/user/{os.getuid()}" if os.path.isdir(f"/run/user/{os.getuid()}") else "/tmp"


class Daemon:
    def __init__(self, **env):
        self.dir = tempfile.mkdtemp(prefix="hy4fast_test_")
        self.life = os.path.join(self.dir, "LIFE.txt")
        self.lock = os.path.join(self.dir, "galaxy.lock")
        self.down = os.path.join(self.dir, "BOARD_DOWN")
        with open(self.life, "w") as f:
            f.write("LIFE: none\n")
        open(self.lock, "w").close()
        window = os.path.join(self.dir, "window.sh")
        with open(window, "w") as f:
            f.write(f'#!/bin/bash\nexec /usr/bin/python3 {HERE}/fake_worker.py "$2"\n')
        os.chmod(window, 0o755)
        self.env = dict(
            PATH=os.environ["PATH"],
            HOME=os.environ.get("HOME", "/tmp"),
            HY4_FAST_RUN=tempfile.mkdtemp(prefix="hy4fast_t", dir=RUN_BASE),  # (a socket path is at most 107 bytes)
            HY4_FAST_LOGS=self.dir,
            HY4_FAST_LOCK=self.lock,
            HY4_FAST_LIFE=self.life,
            HY4_FAST_DOWN=self.down,
            HY4_FAST_DIRTY=os.path.join(self.dir, "dirty"),
            HY4_FAST_WINDOW=window,
            HY4_FAST_IDLE="1",
            HY4_FAST_CAP="2",
            HY4_FAST_HOLD="3",
            HY4_FAST_BUDGET="2",
            HY4_FAST_SWITCH="1",
            HY4_FAST_SNAP=os.path.join(self.dir, "snap"),  # (prune.py's stores: none here)
            HY4_FAST_JIT=os.path.join(self.dir, "jit"),
            HY4_FAST_CPUS=",".join(str(c) for c in sorted(os.sched_getaffinity(0))),
        )
        self.env.update(env)
        self.sock = os.path.join(self.env["HY4_FAST_RUN"], "fastd.sock")
        self.proc = subprocess.Popen(
            [sys.executable, FASTD], env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
        )
        for _ in range(100):
            if os.path.exists(self.sock):
                break
            time.sleep(0.05)
        assert os.path.exists(self.sock), "fastd did not come up"

    def ask(self, timeout=30, **msg):
        s = socket.socket(socket.AF_UNIX)
        s.connect(self.sock)
        s.sendall((json.dumps(msg) + "\n").encode())
        s.settimeout(timeout)
        buf = b""
        try:
            while True:
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    reply = json.loads(line)
                    if reply.get("event") != "started":  # (fastd's note that the request left the queue)
                        return reply
                data = s.recv(65536)
                if not data:
                    return None
                buf += data
        finally:
            s.close()

    def run(self, **opts):
        prio = opts.pop("prio", 2)
        return self.ask(op="run", cell="fake", root="/", mode="check", prio=prio, opts=opts)

    def status(self):
        return self.ask(op="status")

    def later(self, results, key, **opts):
        t = threading.Thread(target=lambda: results.__setitem__(key, self.run(**opts)))
        t.start()
        return t

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        rc = self.proc.wait(timeout=20)
        shutil.rmtree(self.env["HY4_FAST_RUN"], ignore_errors=True)
        return rc


def test_window_reuse_and_idle():
    d = Daemon()
    try:
        a, b = d.run(tag="a"), d.run(tag="b")
        assert a["status"] == b["status"] == "ok" and (a["window"], b["window"]) == (1, 1), (a, b)
        assert (a["window_served"], b["window_served"]) == (1, 2)
        time.sleep(2.0)  # (idle 1 s: the window closes)
        st = d.status()
        assert st["window"] is None and st["last_window"]["rc"] == 0 and st["down"] is None, st
        c = d.run(tag="c")
        assert c["window"] == 2 and c["window_served"] == 1, c
    finally:
        assert d.stop() == 0


def test_priority_order():
    d = Daemon()
    try:
        results, order = {}, []
        first = d.later(results, "slow", sleep=1.0, tag="slow")
        time.sleep(0.4)  # (the slow one is in the worker; the next three wait in the queue)
        threads = []
        for prio in (3, 2, 1):
            threads.append(d.later(results, prio, prio=prio, tag=str(prio)))
            time.sleep(0.1)
        for t in [first] + threads:
            t.join()
        order = sorted((1, 2, 3), key=lambda p: results[p]["window_served"])
        assert order == [1, 2, 3], {p: results[p]["window_served"] for p in (1, 2, 3)}
    finally:
        assert d.stop() == 0


def test_life():
    d = Daemon()
    try:
        results = {}
        slow = d.later(results, "slow", sleep=1.0)
        time.sleep(0.4)
        queued = d.later(results, "queued")
        time.sleep(0.1)
        with open(d.life, "a") as f:
            f.write("LIFE: a serving life\n")
        slow.join(), queued.join()
        assert results["slow"]["status"] == "ok", results["slow"]  # (the request in the worker is finished)
        assert results["queued"]["status"] == "life", results["queued"]
        assert d.run()["status"] == "life"
        time.sleep(0.6)
        assert d.status()["window"] is None  # (closed at once, not after the idle time)
        with open(d.life, "a") as f:
            f.write("LIFE: none\n")
        assert d.run()["status"] == "ok"
    finally:
        assert d.stop() == 0


def test_hang_marks_down():
    d = Daemon()
    try:
        r = d.run(behave="hang")
        assert r["status"] == "hang", r
        time.sleep(0.5)
        assert os.path.exists(d.down) and "device timeout in request" in open(d.down).read()
        assert d.run()["status"] == "board_down"
        os.unlink(d.down)
        assert d.run()["status"] == "ok"  # (the marker is the only memory of it: removed by hand after the reset)
    finally:
        assert d.stop() == 0


def test_died_with_device_open():
    d = Daemon()
    try:
        r = d.run(behave="die")
        assert r["status"] == "error" and "exited" in r["error"]["message"], r
        assert "without closing the device" in open(d.down).read()
        assert d.run()["status"] == "board_down"
    finally:
        assert d.stop() == 0


def test_no_answer_is_not_killed():
    d = Daemon()
    try:
        r = d.run(behave="stuck")  # (budget 2 s)
        assert r["status"] == "hang", r
        st = d.status()
        pid = st["window"]["pid"]
        assert "has not answered request" in open(d.down).read()
        os.kill(pid, 0)  # (alive: fastd did not kill it)
        assert d.stop() == 0  # (fastd leaves; the worker stays)
        os.kill(pid, 0)
        os.kill(pid, signal.SIGKILL)  # (the stand-in only)
    finally:
        d.stop()


def test_sigterm_finishes_the_request():
    d = Daemon()
    results = {}
    slow = d.later(results, "slow", sleep=1.0)
    time.sleep(0.4)
    queued = d.later(results, "queued")
    time.sleep(0.1)
    d.proc.send_signal(signal.SIGTERM)
    slow.join(), queued.join()
    assert results["slow"]["status"] == "ok", results["slow"]
    assert results["queued"]["status"] == "stopping", results["queued"]
    assert d.proc.wait(timeout=20) == 0
    assert not os.path.exists(d.sock) and not os.path.exists(d.down)
    d.stop()


def test_a_window_of_its_own():
    """A request that names a window (a tree, its Python's hash, an environment) is served only by a window started
    for exactly that; the next request with another key closes it and gets one of its own."""
    d = Daemon()
    try:
        ask = lambda **w: d.ask(op="run", cell="fake", root="/", mode="check", opts={}, **({"window": w} if w else {}))
        a = ask(tree="/tmp", py="1", env={"HY4_X": "1"})
        b = ask(tree="/tmp", py="1", env={"HY4_X": "1"})
        c = ask(tree="/tmp", py="2", env={"HY4_X": "1"})
        e = ask(tree="/tmp", py="2", env={"HY4_X": "2"})
        f = ask()
        assert [r["status"] for r in (a, b, c, e, f)] == ["ok"] * 5, (a, b, c, e, f)
        assert [r["window"] for r in (a, b, c, e, f)] == [1, 1, 2, 3, 4], [r["window"] for r in (a, b, c, e, f)]
    finally:
        assert d.stop() == 0


def test_a_stream_keeps_its_window():
    """Requests of the open window's kind keep coming one at a time (a kernel-agent burst) while a request that
    needs ANOTHER window waits: the stream is served in ONE window; the other gets its window when the stream stops."""
    d = Daemon(HY4_FAST_IDLE="30", HY4_FAST_SWITCH="2")
    try:
        assert d.run(prio=1)["window"] == 1
        results = {}
        other = threading.Thread(
            target=lambda: results.__setitem__(
                "o",
                d.ask(
                    op="run", cell="fake", root="/", mode="check", prio=2, opts={}, window={"tree": "/tmp", "py": "1"}
                ),
            )
        )
        other.start()
        time.sleep(0.2)
        windows = []
        for _ in range(10):  # (one command at a time, half a second between two)
            windows.append(d.run(prio=1)["window"])
            time.sleep(0.5)
        assert windows == [1] * 10 and "o" not in results, (windows, results)
        other.join()
        assert results["o"]["status"] == "ok" and results["o"]["window"] == 2, results
    finally:
        assert d.stop() == 0


def test_the_client_says_waiting_or_running():
    """client.py's own time limit: a request that never left the queue ends as timeout_waiting, one that was in the
    worker as timeout_running; both exit 75 (not the candidate's fault), never 1."""
    d = Daemon(HY4_FAST_BUDGET="30")
    env = dict(os.environ, HY4_FAST_RUN=d.env["HY4_FAST_RUN"])
    client = [
        sys.executable,
        "-B",
        os.path.join(HERE, "..", "client.py"),
        "--cell",
        "fake",
        "--root",
        "/",
        "--timeout",
        "1.5",
    ]
    try:
        slow = d.later({}, "slow", sleep=4.0)  # (in the worker for 4 s)
        time.sleep(0.5)
        waiting = subprocess.run(client, env=env, capture_output=True, text=True)  # (queued behind it)
        assert waiting.returncode == 75 and "timeout_waiting" in waiting.stdout, (waiting.returncode, waiting.stdout)
        slow.join()
        running = subprocess.run(client + ["--opt", "sleep=4"], env=env, capture_output=True, text=True)
        assert running.returncode == 75 and "timeout_running" in running.stdout, (running.returncode, running.stdout)
        time.sleep(3.0)
    finally:
        assert d.stop() == 0


def test_leak_ends_the_window():
    d = Daemon()
    try:
        a = d.run(behave="leak")
        b = d.run()
        assert a["status"] == "ok" and a["window"] == 1 and b["window"] == 2, (a, b)
    finally:
        assert d.stop() == 0


def LADDER(lock):
    """A stand-in for a job in tools/galaxy_lock.sh's ladder: a SHELL with the lock file open, holding no lock."""
    return ["/bin/bash", "-c", f'exec 9>>"{lock}"; while :; do sleep 0.5; done']


def IDLE(lock):
    """A stand-in for the kernel agent's own process: not a shell, the lock file open for its whole run, no lock."""
    return [sys.executable, "-c", f"import time; f = open({lock!r}, 'a'); time.sleep(120)"]


def test_an_idle_opener_is_no_waiter():
    """A process that merely has the lock file open (the kernel agent's run_tt_opt.py) neither keeps a window from
    starting nor closes it at the cap; it only bounds the window's age (HY4_FAST_MAXAGE)."""
    d = Daemon(HY4_FAST_IDLE="30", HY4_FAST_MAXAGE="9")
    opener = subprocess.Popen(IDLE(d.lock), start_new_session=True)
    try:
        time.sleep(0.3)
        t0 = time.time()
        first = d.run(prio=2)
        assert first["status"] == "ok" and first["window"] == 1 and time.time() - t0 < 2.0, (first, time.time() - t0)
        while time.time() - t0 < 7.5:  # (cap 2 s, a look every 5 s: a waiter would have closed it by now)
            assert d.run(prio=2)["window"] == 1
            time.sleep(0.3)
        while time.time() - t0 < 20 and d.status()["window"] is not None:
            d.run(prio=2)
            time.sleep(0.3)
        st = d.status()
        assert "old and pid" in st["last_window"]["why"] and st["last_window"]["age_s"] >= 9.0, st
    finally:
        opener.kill()
        assert d.stop() == 0


def test_an_old_request_enters_the_ladder():
    """A job waits for the lock and an ordinary request arrives: no window in front of the waiter, until the request
    has waited HY4_FAST_ENTER s; then its window starts all the same (it enters the ladder like any job)."""
    d = Daemon(HY4_FAST_ENTER="6")
    waiter = subprocess.Popen(LADDER(d.lock), start_new_session=True)
    try:
        time.sleep(0.3)
        results = {}
        t0 = time.time()
        held = d.later(results, "r", prio=2)
        time.sleep(4.0)
        assert "r" not in results and d.status()["window"] is None, d.status()
        held.join()
        took = time.time() - t0
        assert results["r"]["status"] == "ok" and results["r"]["window"] == 1 and 6.0 <= took < 14.0, (results, took)
    finally:
        waiter.kill()
        assert d.stop() == 0


def test_yield_to_a_waiting_job():
    """Another job WAITS for the lock (a shell with the lock file open that holds no lock: the ladder's form): after
    the cap the window closes whatever keeps coming; then no window is started for an ordinary request while that job
    waits, but one is for a kernel-agent request (priority 1)."""
    d = Daemon(HY4_FAST_IDLE="30")
    waiter = None
    try:
        assert d.run()["window"] == 1
        waiter = subprocess.Popen(LADDER(d.lock), start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 25:
            try:  # (requests keep the window busy: it must close all the same; the one that meets it is held back)
                assert (
                    d.ask(timeout=3, op="run", cell="fake", root="/", mode="check", prio=2, opts={})["status"] == "ok"
                )
            except socket.timeout:
                break
            time.sleep(0.2)
        st = d.status()
        assert st["last_window"]["why"].startswith("yield") and st["last_window"]["rc"] == 0, st
        assert 2.0 <= st["last_window"]["age_s"] < 14.0, st  # (cap 2 s, the look every 5 s)
        results = {}
        held = d.later(results, "short", prio=2)  # (an ordinary request: no window while the other job is there)
        time.sleep(2.0)
        assert "short" not in results and d.status()["window"] is None, d.status()
        ka = d.run(prio=1)  # (the kernel agent's: a window all the same, the other job has waited under KA_OVER)
        assert ka["status"] == "ok" and ka["window"] == 2, ka
        held.join()
        assert results["short"]["status"] == "ok" and results["short"]["window"] == 2, results["short"]
    finally:
        if waiter is not None:
            waiter.kill()
        assert d.stop() == 0


def test_a_blocked_waiter_ends_the_window():
    """A request for the lock that is BLOCKED in flock (the ladder's job that has waited its limit): the window
    closes at the next request boundary."""
    d = Daemon(HY4_FAST_IDLE="30", HY4_FAST_CAP="600")
    holder = waiter = None
    try:
        # (the stand-in window takes no lock: someone else holds it here, so that the waiter blocks)
        holder = subprocess.Popen(
            ["/bin/bash", "-c", f'exec 9>>"{d.lock}"; flock 9; exec sleep 60'], start_new_session=True
        )
        time.sleep(0.3)
        assert d.run(prio=1)["window"] == 1  # (priority 1: started although the holder has the file open)
        waiter = subprocess.Popen(
            ["/bin/bash", "-c", f'exec 9>>"{d.lock}"; flock 9; exec sleep 60'], start_new_session=True
        )
        t0 = time.time()
        while time.time() - t0 < 10 and d.status()["window"] is not None:
            time.sleep(0.2)
        st = d.status()
        assert st["window"] is None and "blocked in flock" in st["last_window"]["why"], st
    finally:
        for p in (holder, waiter):
            if p is not None:
                p.kill()
        assert d.stop() == 0


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASSED {name} ({time.time() - t0:.1f} s)")
            except Exception as e:  # noqa: BLE001
                failed += 1
                import traceback

                traceback.print_exc()
                print(f"FAILED {name}: {e!r}")
    print(f"{'FAILED' if failed else 'ALL PASSED'}: {failed} failed")
    sys.exit(1 if failed else 0)
