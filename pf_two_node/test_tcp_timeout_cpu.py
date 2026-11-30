"""CPU/loopback: tune_socket sets TCP_USER_TIMEOUT + keepalive on every PSender socket; a blocked sendall to a non-reading peer fails within the user timeout, not the 60 s socket timeout."""
import socket
import time

from pf_two_node.sender import PSender, RefReceiver, tune_socket


def test_options_applied_to_session_sockets():
    rx = RefReceiver(ns=2)
    ps = PSender("127.0.0.1", rx.port, 2, timeout=10)
    for s in [ps.s0] + ps.data:
        assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 6000
        assert s.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
        assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 5
        assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL) == 2
        assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT) == 3


def test_env_override_and_off(monkeypatch):
    monkeypatch.setenv("P_TCP_THIN", "0")
    a, b = socket.socket(), socket.socket()
    monkeypatch.setenv("P_TCP_USER_TIMEOUT_MS", "1500")
    assert tune_socket(a)["user_timeout_ms"] == 1500 and a.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 1500
    monkeypatch.setenv("P_TCP_USER_TIMEOUT_MS", "0")
    assert tune_socket(b) == {}
    a.close()
    b.close()


def test_stalled_peer_fails_fast():
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(1)
    c = socket.create_connection(ls.getsockname(), timeout=60)
    srv, _ = ls.accept()  # never reads
    tune_socket(c, user_timeout_ms=1000, keepidle=1, keepintvl=1, keepcnt=2)
    c.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
    t0 = time.time()
    err = None
    try:
        while time.time() - t0 < 30:
            c.sendall(b"x" * (1 << 20))
    except OSError as e:  # noqa
        err = e
    dt = time.time() - t0
    srv.close()
    c.close()
    ls.close()
    assert err is not None, "sender never failed"
    assert dt < 20, dt
    print(f"stalled peer: sender failed after {dt:.1f} s with {err!r}")


def test_thin_linear_timeouts_on_by_default():
    """pf2X 11-30: .45's NIC flaps; the control stream must not wait out exponential RTO backoff (13-53 s late PREFILL_REQs)"""
    a = socket.socket()
    try:
        assert tune_socket(a).get("thin_linear_timeouts") == 1
        assert a.getsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_THIN_LINEAR_TIMEOUTS", 16)) == 1
    finally:
        a.close()
