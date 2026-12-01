"""CPU: P's control-socket relay (pf_two_node/ctl_relay.py, pfrate 12-01). pf2P [M]: D's engine thread sat 12-35 s in sendall of a PREFILL_REQ while P computed.
Slow-compute fake: P's main thread holds the GIL (a C call through ctypes.PyDLL keeps it) for HOLD s while 'D' (another PROCESS, its own GIL) sends a 6 MB control frame
through small socket buffers. Without the relay D's sendall waits for P's Python reader (~HOLD s); with it the relay child drains the socket and D returns at once; the frame
arrives intact through the pipe."""
import ctypes
import os
import socket
import subprocess
import sys
import threading
import time

import pytest

from pf_two_node import ctl_relay as CR
from pf_two_node import frames as F

HOLD = 3.0
D_WRITER = r"""
import os, socket, sys, time
s = socket.socket(fileno=int(sys.argv[1]))
s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
frame = open(sys.argv[2], "rb").read()
time.sleep(0.5)  # (P is inside its GIL hold by now)
t0 = time.perf_counter()
s.sendall(frame)
print(f"{time.perf_counter() - t0:.3f}", flush=True)
"""


def _frame(nbytes):
    import json

    body = json.dumps({"x": 1}).encode()
    return F.pack_frame(F.T_PREFILL_REQ, body + os.urandom(nbytes), 77)


def _run(tmp_path, relay):
    a, b = socket.socketpair()
    a.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
    fr = _frame(6 << 20)
    fp = tmp_path / "frame.bin"
    fp.write_bytes(fr)
    src = CR.start(a) if relay else a
    got = {}

    def reader():  # P's reader thread (needs the GIL between recv calls)
        got["frame"] = F.read_frame(src)
        got["t"] = time.perf_counter()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    d = subprocess.Popen([sys.executable, "-I", "-S", "-c", D_WRITER, str(b.fileno()), str(fp)], pass_fds=[b.fileno()], stdout=subprocess.PIPE, text=True)
    b.close()
    time.sleep(0.2)
    ctypes.PyDLL(None).usleep(int(HOLD * 1e6))  # (P "computes" with the GIL held: no Python thread of P runs)
    out, _ = d.communicate(timeout=60)
    th.join(30)
    a.shutdown(socket.SHUT_RDWR)
    a.close()
    if relay:
        src.close()
    t, rid, p = got["frame"]
    assert t == F.T_PREFILL_REQ and rid == 77 and len(p) == len(fr) - 32  # (read_frame checked the payload crc)
    return float(out.strip())


def test_relay_keeps_D_send_fast_under_a_gil_hold(tmp_path):
    slow = _run(tmp_path, relay=False)
    fast = _run(tmp_path, relay=True)
    print(f"\nD sendall of a 6 MB control frame while P holds the GIL {HOLD:.0f} s: without relay {slow:.2f} s, with relay {fast:.2f} s")
    assert slow > HOLD * 0.6, slow  # (the control: the old in-process reader cannot drain while the GIL is held)
    assert fast < 1.0, fast


def test_relay_eof_and_child_exit():
    a, b = socket.socketpair()
    src = CR.start(a)
    b.sendall(F.pack_frame(F.T_ABORT, b"{}", 5))
    t, rid, _ = F.read_frame(src)
    assert (t, rid) == (F.T_ABORT, 5)
    b.close()  # (D closes: the child sees EOF, the pipe ends)
    with pytest.raises(ConnectionError):
        F.read_frame(src)
    src.proc.wait(timeout=5)
    assert src.proc.returncode == 0
    a.close()


def test_relay_off_switch(monkeypatch):
    monkeypatch.setenv("P_CTL_RELAY", "0")
    assert not CR.enabled()
    monkeypatch.setenv("P_CTL_RELAY", "1")
    assert CR.enabled()
