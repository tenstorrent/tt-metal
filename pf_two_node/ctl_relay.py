"""P control-socket relay (pfrate 12-01, pf2P [M]: D's engine thread blocked 12-35 s in sendall of a PREFILL_REQ to P while P computed; 8x ~176 s of full-decode stall per window).

A tiny child process (no imports beyond the stdlib, its own GIL) owns the READ side of P's control socket: one thread recv()s everything into memory the moment it arrives, another writes it
to a pipe that P's reader thread consumes. So D's send never waits for P's Python threads (a GIL-busy P process, a long C call, a slow consumer): the kernel socket buffer is always drained.
P keeps writing its own control frames on the same socket (sending is unaffected). The child exits when the socket closes (D gone, or P's close() shuts it down).

``start(sock)`` -> PipeSock with ``recv_into`` (what frames.recv_exact uses) + ``close``; ``P_CTL_RELAY=0`` turns it off (P reads the socket itself, the old way)."""
import os
import subprocess
import sys

CHILD = r"""
import os, select, socket, sys, threading, collections
fd, ppid = int(sys.argv[1]), int(sys.argv[2])
try:  # die with P (PR_SET_PDEATHSIG = SIGKILL): a relay must never keep P's control socket open for a dead P (D would not see the FIN)
    import ctypes
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, 9)
except Exception:
    pass
if os.getppid() != ppid:
    os._exit(0)
s = socket.socket(fileno=fd)  # (NO settimeout / setblocking here: O_NONBLOCK lives on the open file description P shares; P's own blocking sendall must stay blocking)
q, cv, done = collections.deque(), threading.Condition(), [False]
def rx():
    try:
        while True:
            r, _, _ = select.select([s], [], [], 1.0)
            if not r:
                if os.getppid() != ppid:
                    break
                continue
            b = s.recv(1 << 20)
            if not b:
                break
            with cv:
                q.append(b)
                cv.notify()
    except OSError:
        pass
    with cv:
        done[0] = True
        cv.notify()
threading.Thread(target=rx, daemon=True).start()
out = sys.stdout.buffer
while True:
    with cv:
        while not q and not done[0]:
            cv.wait()
        if not q and done[0]:
            break
        items = list(q)
        q.clear()
    try:
        for b in items:
            out.write(b)
        out.flush()
    except (BrokenPipeError, OSError):
        break
os._exit(0)
"""


class PipeSock:
    """the read end of the relay pipe with the socket API frames.recv_exact needs"""

    def __init__(self, proc):
        self.proc = proc
        self.fd = proc.stdout.fileno()

    def recv_into(self, mv, n=0):
        n = n or len(mv)
        return os.readv(self.fd, [mv[:n]])

    def close(self):
        try:
            self.proc.stdout.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def enabled():
    return os.environ.get("P_CTL_RELAY", "1") == "1"


def start(sock):
    """start the relay child on ``sock`` (it reads; the caller keeps sending on ``sock``) -> PipeSock"""
    fd = sock.fileno()
    proc = subprocess.Popen([sys.executable, "-I", "-S", "-c", CHILD, str(fd), str(os.getpid())], pass_fds=[fd], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=0)
    return PipeSock(proc)
