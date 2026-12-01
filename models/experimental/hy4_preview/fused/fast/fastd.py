#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fastd: the DISPATCHER of the Hy4 fast server. Standard library only; it never touches the device.

It listens on a UNIX socket, queues the clients' requests and runs the device in WINDOWS: when a request is pending
(and no serving life runs, and the board is not marked down) it starts ``window.sh``, which takes the Galaxy lock by
priority and becomes ``worker.py``, the process with the device open. Requests are served back to back, the kernel
agent's first (priority 1, then 2, then 3; in arrival order within a priority). The window closes, and with it the
lock is released, when

    idle        no request for HY4_FAST_IDLE s (20)
    yield       another job has WAITED for the lock for HY4_FAST_CAP s (60), or a request for the lock is BLOCKED
                in flock (tools/galaxy_lock.sh v2: a job that has waited its limit): the window closes after the
                request it is in; so it does when it is HY4_FAST_MAXAGE s (600) old and a process that is no
                waiter merely has the lock file open (the kernel agent's: it may be polling). No window is started
                in front of a job that waits, unless a kernel-agent request (priority 1) waits here and that job
                has waited under HY4_FAST_KA_OVER s (300), or the request in front has waited HY4_FAST_ENTER s
                (600) here: its window then enters the ladder like any tier-2 job. A WAITER is a request blocked
                in flock or a shell that has the lock file open without holding the lock (lock_others)
    life        goal50/LIFE.txt's last line is not "LIFE: none": pending requests are answered "life"
    stop        ONE SIGTERM to fastd: the request in the worker is finished, the device closed, the lock released,
                queued requests answered "stopping", fastd exits

The worker is never killed. If it does not answer a request within the request's budget (HY4_FAST_BUDGET s, 300;
a request may ask for more), or reports a device timeout, or exits without having closed the device, fastd writes the
BOARD DOWN marker (HY4_FAST_DOWN) with the request that did it, and answers every request "board_down" until someone
removes the marker (after the capture, the reset and a health pair). The kernel agent's dirty flag (HY4_FAST_DIRTY)
is looked at by window.sh once the lock is ours (the tool writes it while a job of its runs): there it means a job
of the tool died or hung, the window does not open and the queue is answered "board_down".

Why a daemon and not a server started by the first client: the kernel agent SIGKILLs every descendant of a job when
the job ends (same session or process group, its token in the environment, or re-parented to the tool), and that
would be a kill of a process with the device open. fastd is started by hand, outside any tool's process tree, and
gives the window a clean environment and a session of its own.

    fastd.py            run in the foreground (use fast.sh start for the detached form)
    HY4_MOCK=1          the mock Galaxy: no lock, a socket directory of its own

Nothing of fastd stays open under /mnt/data while no window is open (socket and pid file under HY4_FAST_RUN,
default /run/user/<uid>/hy4-fast-<uid>; the log is opened for every line).
"""

from __future__ import annotations

import heapq
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MOCK = os.environ.get("HY4_MOCK", "0") == "1"
_BASE = f"/run/user/{os.getuid()}" if os.path.isdir(f"/run/user/{os.getuid()}") else "/tmp"
INSTANCE = os.environ.get("HY4_FAST_INSTANCE", "")
RUN = os.environ.get(
    "HY4_FAST_RUN", f"{_BASE}/hy4-fast-{os.getuid()}" + ("-mock" if MOCK else "") + (f"-{INSTANCE}" if INSTANCE else "")
)
# (the unnamed instance on the default socket is the kernel agent's: it takes no request that needs a window of its own)
DEFAULT = not INSTANCE and "HY4_FAST_RUN" not in os.environ
LOGS = os.environ.get("HY4_FAST_LOGS", "/mnt/data/zni/hy4/logs")
LOCK = os.environ.get("HY4_FAST_LOCK", LOGS + "/galaxy.lock")
LIFE = os.environ.get("HY4_FAST_LIFE", "/mnt/data/zni/hy4/kernel/goal50/LIFE.txt")
DOWN = os.environ.get("HY4_FAST_DOWN", LOGS + "/g50fast.BOARD_DOWN")
DIRTY = os.environ.get("HY4_FAST_DIRTY", LOGS + "/galaxy.kagent.dirty")
IDLE = float(os.environ.get("HY4_FAST_IDLE", "20"))
CAP = float(os.environ.get("HY4_FAST_CAP", "60"))
KA_OVER = float(os.environ.get("HY4_FAST_KA_OVER", "300"))
ENTER = float(os.environ.get("HY4_FAST_ENTER", "600"))
MAXAGE = float(os.environ.get("HY4_FAST_MAXAGE", "600"))
SWITCH = float(os.environ.get("HY4_FAST_SWITCH", "5"))
HOLD = float(os.environ.get("HY4_FAST_HOLD", "45"))
BUDGET = float(os.environ.get("HY4_FAST_BUDGET", "300"))
CPUS = os.environ.get("HY4_FAST_CPUS", "48-55")
WINDOW = os.environ.get("HY4_FAST_WINDOW", os.path.join(HERE, "window.sh"))
SOCK, PID = os.path.join(RUN, "fastd.sock"), os.path.join(RUN, "fastd.pid")
NAME = (
    "g50fast"
    + ("_mock" if MOCK else "")
    + (f"_{INSTANCE}" if INSTANCE else "")
    + (
        "_" + os.path.basename(RUN).replace("hy4-fast-", "")
        if not INSTANCE and os.environ.get("HY4_FAST_NAMED")
        else ""
    )
)
PASS_ENV = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "HY4_MOCK", "HY4_KBUILD")


def log(line: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    try:
        with open(os.path.join(LOGS, NAME + "_d.log"), "a") as f:
            f.write(f"{stamp} {line}\n")
    except OSError:
        pass
    print(f"{stamp} {line}", flush=True)


def life():
    """None when no serving life runs; else the line (an unreadable file counts as a life: fail closed)."""
    try:
        with open(LIFE) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except OSError as e:
        return f"{LIFE}: {e}"
    return None if lines and lines[-1] == "LIFE: none" else (lines[-1] if lines else "LIFE.txt is empty")


def down():
    """None when the board is not marked down; else what the marker says."""
    for path in (DOWN,):
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return f"{path}: {f.read(600).strip()}"
            except OSError:
                return path
    return None


def lock_key():
    st = os.stat(LOCK)
    return "%02x:%02x:%d" % ((st.st_dev >> 8) & 0xFFF, (st.st_dev & 0xFF) | ((st.st_dev >> 12) & 0xFFF00), st.st_ino)


def lock_holders() -> set:
    """The pids /proc/locks names as holders of a flock on the lock file (blocked requests do not count)."""
    out = set()
    try:
        key = lock_key()
        with open("/proc/locks") as f:
            for ln in f:
                parts = ln.split()
                if "->" in parts or "FLOCK" not in parts or key not in parts:
                    continue
                out.add(int(parts[parts.index(key) - 1]))
    except (OSError, ValueError):
        pass
    return out


def lock_blocked() -> bool:
    """True when a request for the lock is BLOCKED in flock (a "->" line of /proc/locks): the ladder's job that has
    waited its limit (tools/galaxy_lock.sh v2) and takes the lock at the very next release."""
    try:
        key = lock_key()
        with open("/proc/locks") as f:
            return any("->" in ln.split() and "FLOCK" in ln and key in ln.split() for ln in f)
    except OSError:
        return False


def session_of(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[3])
    except (OSError, ValueError, IndexError):
        return -1


SHELLS = ("bash", "sh", "dash")


def lock_others(own_session: int):
    """(waiters, idle): the pids outside the window's session that have the lock file open and do NOT hold the lock.

    A WAITER is one of them that is a shell: the ladder (tools/galaxy_lock.sh galaxy_lock_take) is a shell function,
    so a job that waits for the board is the shell of its wrapper with the lock file open on a descriptor that holds
    no lock. Whether a descriptor holds a lock is in /proc/<pid>/fdinfo/<fd> (a "lock:" line: the holder and whoever
    inherited its descriptor). IDLE is every other one: the kernel agent's own process keeps the file open for its
    whole run and polls with flock -n; between two polls nothing tells whether it wants the board, so it is no
    waiter (it is tier 1: it has the lock in front of a window whenever the lock is free) and only bounds a window's
    age (MAXAGE)."""
    try:
        want = os.stat(LOCK)
    except OSError:
        return [], []
    waiters, idle = [], []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            fds = os.listdir(f"/proc/{name}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                st = os.stat(f"/proc/{name}/fd/{fd}")
                if st.st_ino != want.st_ino or st.st_dev != want.st_dev:
                    continue
                with open(f"/proc/{name}/fdinfo/{fd}") as f:
                    holds = any(ln.startswith("lock:") for ln in f)
                with open(f"/proc/{name}/comm") as f:
                    comm = f.read().strip()
            except OSError:
                continue
            if not holds and session_of(int(name)) != own_session:
                (waiters if comm in SHELLS else idle).append(int(name))
            break
    return waiters, idle


class Client:
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""
        self.req = None


class Fastd:
    def __init__(self):
        self.sel = selectors.DefaultSelector()
        self.queue = []
        self.seq = 0
        self.worker = None
        self.inflight = None
        self.stopping = False
        self.windows = 0
        self.served = 0
        self.t0 = time.time()
        self.hold_until = 0.0
        self.waiter_since = None
        self.idle_openers = []
        self.waiter_seen = 0.0
        self.scan_at = 0.0
        self.empty_since = time.monotonic()
        self.last_window = {}
        self.pruned = 0.0

    # ------------------------------------------------------------------------------------------- clients
    def reply(self, client: Client, obj: dict) -> None:
        try:
            client.sock.sendall((json.dumps(obj) + "\n").encode())
        except OSError:
            pass
        self.drop(client)

    def drop(self, client: Client) -> None:
        try:
            self.sel.unregister(client.sock)
        except (KeyError, ValueError):
            pass
        try:
            client.sock.close()
        except OSError:
            pass

    def status(self) -> dict:
        w = self.worker
        return dict(
            status="status",
            pid=os.getpid(),
            mock=MOCK,
            up_s=round(time.time() - self.t0, 1),
            life=life(),
            down=down(),
            stopping=self.stopping,
            queued=len(self.queue),
            inflight=self.inflight["req"]["id"] if self.inflight else None,
            window=None
            if w is None
            else dict(
                n=self.windows,
                pid=w["proc"].pid,
                state=w["state"],
                tier=w["tier"],
                age_s=round(time.monotonic() - w["t0"], 1),
                served=w["served"],
                device_open=w["device_open"],
                log=w["log"],
            ),
            windows=self.windows,
            served=self.served,
            last_window=self.last_window,
        )

    def on_client(self, client: Client) -> None:
        try:
            data = client.sock.recv(1 << 16)
        except OSError:
            data = b""
        if not data:
            if client.req is not None:
                client.req["gone"] = True  # (queued: skipped at its turn; in the worker: finished, the answer dropped)
            self.drop(client)
            return
        if client.req is not None:
            return
        client.buf += data
        if b"\n" not in client.buf:
            return
        line = client.buf.split(b"\n", 1)[0]
        try:
            msg = json.loads(line)
            assert isinstance(msg, dict)
        except (ValueError, AssertionError):
            return self.reply(client, dict(status="error", error=dict(message="not a JSON object")))
        op = msg.get("op", "run")
        if op == "status":
            return self.reply(client, self.status())
        if op != "run":
            return self.reply(client, dict(status="error", error=dict(message=f"op {op!r}")))
        refusal = self.refusal()
        if refusal:
            return self.reply(client, refusal)
        if DEFAULT and not MOCK and msg.get("window"):
            # one instance has ONE window: a request that needs another window than the kernel agent's would close
            # and reopen it between the tool's commands (board, 12-01 09:49 and 11:01)
            text = (
                "a request that needs a window of its own tree goes to an instance of its own: HY4_FAST_INSTANCE=tree "
                "(client.py --tree does it; start that instance: HY4_FAST_INSTANCE=tree fast.sh start)"
            )
            return self.reply(client, dict(status="error", error=dict(message=text)))
        self.seq += 1
        prio = min(3, max(1, int(msg.get("prio", 2))))
        req = dict(id=self.seq, msg=msg, prio=prio, client=client, t_in=time.monotonic(), gone=False)
        client.req = req
        heapq.heappush(self.queue, (prio, self.seq, req))
        log(
            f"request {self.seq} queued: cell={msg.get('cell')} mode={msg.get('mode')} prio={prio} root={msg.get('root')}"
        )

    def refusal(self):
        if self.stopping:
            return dict(status="stopping", message="fastd is stopping")
        d = down()
        if d:
            return dict(status="board_down", message=d)
        lf = life()
        if lf:
            return dict(status="life", message=lf)
        return None

    @staticmethod
    def key_of(req) -> str:
        """The window a request needs: "" = the server's own tree; else the tree, the hash of its Python and the
        environment the window must start with (a request's ``window``), as one string."""
        w = req["msg"].get("window")
        return "" if not w else json.dumps([w.get("tree"), w.get("py"), sorted((w.get("env") or {}).items())])

    def flush(self, obj: dict) -> None:
        while self.queue:
            _, _, req = heapq.heappop(self.queue)
            if not req["gone"]:
                self.reply(req["client"], dict(obj, id=req["id"]))

    # ------------------------------------------------------------------------------------------- the window
    def spawn(self) -> None:
        tier = min(req["prio"] for _, _, req in self.queue)
        head = self.queue[0][2]
        key, want = self.key_of(head), head["msg"].get("window") or {}
        ours, theirs = socket.socketpair()
        self.windows += 1
        logname = os.path.join(LOGS, f"{NAME}_w{time.strftime('%m%d_%H%M%S', time.gmtime())}_{self.windows}.log")
        env = {k: os.environ[k] for k in PASS_ENV if k in os.environ}
        env.update({k: v for k, v in os.environ.items() if k.startswith("HY4_FAST_")})
        if want:
            env.update({str(k): str(v) for k, v in (want.get("env") or {}).items()})
            env["HY4_FAST_TREE"] = str(want["tree"])
            env["HY4_FAST_PY"] = str(want.get("py") or "")
        cmd = ["nice", "-n", "19", "taskset", "-c", CPUS, WINDOW, str(tier), str(theirs.fileno())]
        with open(logname, "ab") as out:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                pass_fds=[theirs.fileno()],
                start_new_session=True,
                cwd="/",
                env=env,
            )
        theirs.close()
        ours.setblocking(False)
        self.worker = dict(
            proc=proc,
            chan=ours,
            buf=b"",
            state="locking",
            key=key,
            tier=tier,
            t0=time.monotonic(),
            t_ready=None,
            served=0,
            device_open=False,
            opened=False,
            closing=None,
            log=logname,
            last=time.monotonic(),
            termed=False,
        )
        self.sel.register(ours, selectors.EVENT_READ, ("worker", None))
        self.waiter_since = None
        log(
            f"window {self.windows} started: pid {proc.pid}, tier {tier}, log {logname}"
            + (f", tree {want.get('tree')}" if want else "")
        )

    def send_worker(self, obj: dict) -> None:
        try:
            self.worker["chan"].sendall((json.dumps(obj) + "\n").encode())
        except OSError as e:
            log(f"window {self.windows}: the worker's socket: {e}")

    def close_window(self, why: str) -> None:
        w = self.worker
        if w is None or w["closing"]:
            return
        w["closing"] = why
        if w["state"] == "ready":
            self.send_worker({"op": "close"})
        elif not w["termed"]:
            # still waiting for the lock (or starting Python): it has not opened the device. ONE SIGTERM.
            w["termed"] = True
            try:
                w["proc"].send_signal(signal.SIGTERM)
            except OSError:
                pass
        log(f"window {self.windows} closing: {why}")

    def mark_down(self, why: str) -> None:
        try:
            with open(DOWN, "x") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC fastd pid {os.getpid()}: {why}\n")
        except FileExistsError:
            pass
        except OSError as e:
            log(f"could not write {DOWN}: {e}")
        log(f"BOARD DOWN: {why}")
        self.flush(dict(status="board_down", message=why))

    def on_worker(self) -> None:
        w = self.worker
        try:
            data = w["chan"].recv(1 << 20)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            try:
                self.sel.unregister(w["chan"])
            except (KeyError, ValueError):
                pass
            return
        w["buf"] += data
        while b"\n" in w["buf"]:
            line, w["buf"] = w["buf"].split(b"\n", 1)
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            self.on_event(msg)

    def on_event(self, msg: dict) -> None:
        w, event = self.worker, msg.get("event")
        if event == "hello":
            w["state"], w["t_ready"], w["last"] = "ready", time.monotonic(), time.monotonic()
            log(
                f"window {self.windows}: the lock is ours after {w['t_ready'] - w['t0']:.1f} s, worker pid {msg.get('pid')}"
            )
            if w["closing"] and not w["termed"]:
                self.send_worker({"op": "close"})
        elif event == "opened":
            w["device_open"] = w["opened"] = True
            log(f"window {self.windows}: device open ({msg.get('profile')}) in {msg.get('s')} s")
        elif event == "closed":
            w["device_open"] = False
        elif event == "final":
            w["final"] = msg.get("baseline")
            log(f"window {self.windows}: at its close, program cache cleared, the allocator at its floor: {w['final']}")
        elif event == "reply" and self.inflight is not None:
            req, sent = self.inflight["req"], self.inflight["sent"]
            self.inflight = None
            w["served"] += 1
            self.served += 1
            w["last"] = time.monotonic()
            msg.pop("event", None)
            msg.update(
                id=req["id"],
                queued_s=round(sent - req["t_in"], 3),
                total_s=round(time.monotonic() - req["t_in"], 3),
                window=self.windows,
                window_served=w["served"],
                window_log=w["log"],
            )
            log(
                f"request {req['id']} answered: status={msg.get('status')} equal={msg.get('equal')} "
                f"wall={msg.get('wall_s')} total={msg['total_s']} queued={msg['queued_s']}"
            )
            if not req["gone"]:
                self.reply(req["client"], msg)
            if msg.get("status") == "hang":
                why = (msg.get("error") or {}).get("message", "")[-300:]
                self.mark_down(
                    f"device timeout in request {req['id']} (cell {req['msg'].get('cell')}, root "
                    f"{req['msg'].get('root')}, mode {req['msg'].get('mode')}); window log {w['log']}; {why}"
                )
                w["closing"] = "hang"
            elif msg.get("window_end"):
                self.close_window(str(msg["window_end"]))

    def reap(self) -> None:
        w = self.worker
        rc = w["proc"].poll()
        if rc is None:
            return
        try:
            self.sel.unregister(w["chan"])
        except (KeyError, ValueError):
            pass
        # whatever is still in the socket (the last events) before judging the exit
        try:
            w["chan"].setblocking(False)
            while True:
                data = w["chan"].recv(1 << 20)
                if not data:
                    break
                w["buf"] += data
        except OSError:
            pass
        while b"\n" in w["buf"]:
            line, w["buf"] = w["buf"].split(b"\n", 1)
            try:
                self.on_event(json.loads(line))
            except ValueError:
                pass
        w["chan"].close()
        self.worker = None
        age = time.monotonic() - w["t0"]
        self.last_window = dict(
            n=self.windows,
            rc=rc,
            served=w["served"],
            age_s=round(age, 1),
            why=w["closing"],
            log=w["log"],
            final=w.get("final"),
        )
        log(f"window {self.windows} ended: rc {rc}, {w['served']} requests, {age:.1f} s, why: {w['closing']}")
        self.prune()
        if self.inflight is not None:
            req, self.inflight = self.inflight["req"], None
            if not req["gone"]:
                self.reply(
                    req["client"],
                    dict(
                        status="error",
                        id=req["id"],
                        error=dict(message=f"the worker exited (rc {rc}) during the request; log {w['log']}"),
                    ),
                )
        if w["device_open"]:
            self.mark_down(
                f"the worker (window {self.windows}, pid {w['proc'].pid}) exited with rc {rc} without closing the "
                f"device; log {w['log']}: a health pair is needed before the next board job"
            )
        elif rc == 76:
            # (the tool writes that file while one of its jobs runs; left behind with the lock free it means a job of
            # its died or hung: window.sh looks only once the lock is ours)
            self.flush(
                dict(status="board_down", message=f"{DIRTY} exists while the Galaxy lock is free; log {w['log']}")
            )
        elif rc == 75:
            self.flush(dict(status="busy", message=f"the Galaxy is in use by another user; log {w['log']}"))
        elif rc not in (0, 76) and not w["termed"] and w["closing"] != "hang":
            self.flush(dict(status="error", error=dict(message=f"the window did not start (rc {rc}); log {w['log']}")))

    def look(self, now: float, own_session: int) -> None:
        """Who else is at the lock (every 5 s): ``waiter_since`` = since when a job WAITS (a ladder waiter, lock_others;
        a request blocked in flock), None when none for 10 s; ``idle_openers``: others that merely have the file open.
        """
        if now - self.scan_at < 5:
            return
        self.scan_at = now
        waiters, self.idle_openers = lock_others(own_session)
        if waiters or lock_blocked():
            self.waiter_seen = now
            if self.waiter_since is None:
                self.waiter_since = now
                log(
                    f"another job waits for the lock (pids {waiters[:5]}{', a request blocked in flock' if lock_blocked() else ''})"
                )
        elif self.waiter_since is not None and now - self.waiter_seen > 10:
            self.waiter_since = None

    def prune(self) -> None:
        """The clean-up rule of the snapshots and the JIT cache (prune.py), detached, at most every 6 hours."""
        if time.monotonic() - self.pruned < 6 * 3600 and self.pruned:
            return
        self.pruned = time.monotonic()
        env = {k: v for k, v in os.environ.items() if k in PASS_ENV or k.startswith("HY4_FAST_")}
        try:
            with open(os.path.join(LOGS, NAME + "_prune.log"), "ab") as out:
                subprocess.Popen(
                    ["nice", "-n", "19", sys.executable, os.path.join(HERE, "prune.py")],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd="/",
                    env=env,
                )
        except OSError as e:
            log(f"prune: {e}")

    # ------------------------------------------------------------------------------------------- the loop
    def tick(self) -> None:
        now = time.monotonic()
        if self.worker is not None:
            self.reap()
        w = self.worker
        if self.queue and any(item[2]["gone"] for item in self.queue):
            self.queue = [item for item in self.queue if not item[2]["gone"]]
            heapq.heapify(self.queue)
        if self.queue:
            self.empty_since = None
            refusal = self.refusal()
            if refusal:
                self.flush(refusal)
        elif self.empty_since is None:
            self.empty_since = now
        lf = life()
        if w is not None and not w["closing"]:
            if self.stopping:
                if self.inflight is None:
                    self.close_window("stop")
            elif lf:
                if self.inflight is None:
                    self.close_window(f"life ({lf})")
            elif w["state"] == "ready" and self.inflight is None and not self.queue and now - w["last"] > IDLE:
                self.close_window(f"idle {IDLE:.0f} s")
            elif w["state"] == "locking" and not self.queue and self.empty_since and now - self.empty_since > 3:
                self.close_window("nobody waits any more")
            elif w["state"] == "ready" and not MOCK:
                self.look(now, session_of(w["proc"].pid))
                if self.inflight is None and lock_blocked():
                    self.close_window("yield: a job is blocked in flock (it has waited its limit)")
                elif self.inflight is None and self.waiter_since is not None and now - self.waiter_since > CAP:
                    self.close_window(f"yield: another job has waited for the lock for {now - self.waiter_since:.0f} s")
                elif self.inflight is None and self.idle_openers and w["t_ready"] and now - w["t_ready"] > MAXAGE:
                    # (a process that merely has the lock file open, the kernel agent's, may be polling for the board)
                    self.close_window(
                        f"yield: the window is {now - w['t_ready']:.0f} s old and pid {self.idle_openers[0]} has the lock file open"
                    )
        if self.inflight is not None and w is not None and now - self.inflight["sent"] > self.inflight["budget"]:
            if not self.inflight.get("overdue"):
                self.inflight["overdue"] = True
                req = self.inflight["req"]
                self.mark_down(
                    f"the worker (pid {w['proc'].pid}) has not answered request {req['id']} (cell "
                    f"{req['msg'].get('cell')}, root {req['msg'].get('root')}) for {self.inflight['budget']:.0f} s; "
                    f"NOT killed; window log {w['log']}"
                )
                if not req["gone"]:
                    req["gone"] = True
                    self.reply(
                        req["client"],
                        dict(status="hang", id=req["id"], message="no answer from the worker within the budget"),
                    )
        # hand the next request to a ready worker
        w = self.worker
        if w is not None and w["state"] == "ready" and not w["closing"] and self.inflight is None and not self.stopping:
            while self.queue:
                if self.queue[0][2]["gone"]:
                    heapq.heappop(self.queue)
                    continue
                pick = 0
                if self.key_of(self.queue[0][2]) != w["key"]:
                    # The request in front needs ANOTHER window (its tree, its Python, its form). A window is not
                    # closed under a stream of its own requests: one of this window's key is served first unless the
                    # one in front has a higher priority, and with none queued the window waits SWITCH s for the
                    # stream's next (a kernel-agent burst sends one command at a time) before it gives way. (An
                    # instance has ONE window: requests that need a window of their own, a model cell's, belong in
                    # an instance of their own (HY4_FAST_RUN), where their window waits in the ladder like a cold job
                    # and never stands between the kernel agent's requests. Board 11:01: forcing the switch for a
                    # request that had waited 600 s gave every kernel-agent request a window of its own again.)
                    head = self.queue[0][2]
                    own = [
                        i
                        for i, item in enumerate(self.queue)
                        if not item[2]["gone"] and self.key_of(item[2]) == w["key"]
                    ]
                    own = [i for i in own if self.queue[i][2]["prio"] <= head["prio"]]
                    if own:
                        pick = min(own, key=lambda i: self.queue[i][:2])
                    elif now - w["last"] > SWITCH:
                        self.close_window("the next request needs another window (its tree, its Python or its form)")
                        break
                    else:
                        break
                if pick:
                    item = self.queue.pop(pick)
                    heapq.heapify(self.queue)
                    req = item[2]
                else:
                    _, _, req = heapq.heappop(self.queue)
                msg = dict(req["msg"], op="run", id=req["id"])
                budget = max(BUDGET, float(req["msg"].get("budget_s", 0) or 0))
                self.inflight = dict(req=req, sent=time.monotonic(), budget=budget)
                self.send_worker(msg)
                try:  # (the client learns that its request left the queue: a later time-out of its own is "running")
                    req["client"].sock.sendall((json.dumps({"event": "started", "id": req["id"]}) + "\n").encode())
                except OSError:
                    pass
                break
        # a new window
        if self.worker is None and self.queue and not self.stopping:
            if not MOCK:
                # While another job WAITS for the lock (look) no window is started in front of it, unless (1) a
                # kernel-agent request waits here and that job has waited under KA_OVER s (the kernel agent goes first,
                # but starves nobody), or (2) the request in front has waited ENTER s here: the window then enters the
                # ladder like any job (window.sh: galaxy_lock_take, 6 s of free lock, blocking after its limit), so a
                # request of the server is never worse off than a cold job. A process that merely has the lock file
                # open (the kernel agent's, for its whole run) is no waiter and stops nothing.
                self.look(now, -2)
                if self.waiter_since is not None:
                    live = [item[2] for item in self.queue if not item[2]["gone"]]
                    ka = any(req["prio"] == 1 for req in live) and now - self.waiter_since < KA_OVER
                    old = bool(live) and now - min(req["t_in"] for req in live) >= ENTER
                    if not (ka or old):
                        return
            self.queue = [item for item in self.queue if not item[2]["gone"]]
            heapq.heapify(self.queue)
            if self.queue:
                self.spawn()

    def run(self) -> int:
        os.makedirs(RUN, mode=0o700, exist_ok=True)
        if os.path.exists(SOCK):
            probe = socket.socket(socket.AF_UNIX)
            try:
                probe.connect(SOCK)
                print(f"fastd: another fastd answers on {SOCK}", file=sys.stderr)
                return 2
            except OSError:
                os.unlink(SOCK)
            finally:
                probe.close()
        server = socket.socket(socket.AF_UNIX)
        server.bind(SOCK)
        os.chmod(SOCK, 0o600)
        server.listen(64)
        server.setblocking(False)
        self.sel.register(server, selectors.EVENT_READ, ("server", None))
        with open(PID, "w") as f:
            f.write(f"{os.getpid()}\n")

        def on_term(signum, frame):
            self.stopping = True

        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        os.chdir("/")
        log(f"fastd up: pid {os.getpid()}, socket {SOCK}, mock {MOCK}, idle {IDLE:.0f} s, cap {CAP:.0f} s, cpus {CPUS}")
        said = False
        self.prune()
        while True:
            for key, _ in self.sel.select(timeout=0.2):
                kind, client = key.data
                if kind == "server":
                    try:
                        conn, _ = server.accept()
                    except OSError:
                        continue
                    conn.setblocking(False)
                    c = Client(conn)
                    self.sel.register(conn, selectors.EVENT_READ, ("client", c))
                elif kind == "client":
                    self.on_client(client)
                elif kind == "worker" and self.worker is not None:
                    self.on_worker()
            if self.stopping and not said:
                said = True
                log("SIGTERM: stopping (the request in the worker is finished first)")
                self.flush(dict(status="stopping", message="fastd is stopping"))
            self.tick()
            if self.stopping and self.worker is None:
                break
            if self.stopping and self.inflight is not None and self.inflight.get("overdue"):
                log(f"fastd leaves: the worker pid {self.worker['proc'].pid} does not answer and is NOT killed")
                break
        server.close()
        for path in (SOCK, PID):
            try:
                os.unlink(path)
            except OSError:
                pass
        log(f"fastd down: {self.windows} windows, {self.served} requests")
        return 0


if __name__ == "__main__":
    sys.exit(Fastd().run())
