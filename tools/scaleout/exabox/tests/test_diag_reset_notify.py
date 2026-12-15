#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for announcing resets to UMD warm-reset listeners, against real
Unix sockets in a scratch listener directory."""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag import reset_notify  # noqa: E402


class Listener:
    """What UMD's Monitor does: accept, read one byte per connection."""

    def __init__(self, directory: Path, pid: int) -> None:
        self.received: list[bytes] = []
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(directory / f"client_{pid}.sock"))
        self.sock.listen(8)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                self.received.append(conn.recv(1))

    def close(self) -> None:
        self.sock.close()


class NotifyTest(unittest.TestCase):
    def setUp(self) -> None:
        # Short: a Unix socket path must fit in about 100 bytes.
        tmp = tempfile.TemporaryDirectory(dir="/tmp", prefix="rn")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def listener(self, pid: int) -> Listener:
        lst = Listener(self.dir, pid)
        self.addCleanup(lst.close)
        return lst

    def wait_for(self, cond, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cond():
                return True
            time.sleep(0.01)
        return cond()

    def test_every_listener_but_this_process_hears_it(self) -> None:
        a, b = self.listener(101), self.listener(202)
        me = self.listener(os.getpid())
        # A crashed listener leaves its socket file behind with nobody on it.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
            stale.bind(str(self.dir / "client_303.sock"))
        (self.dir / "client_404.sock.tmp").write_text("")
        (self.dir / "notes.txt").write_text("")

        self.assertEqual(reset_notify.notify(reset_notify.PRE_RESET, self.dir), [101, 202])
        self.assertTrue(self.wait_for(lambda: a.received and b.received))
        self.assertEqual((a.received, b.received, me.received), ([b"\x01"], [b"\x01"], []))

    def test_announced_wraps_a_glx_reset_even_when_it_fails(self) -> None:
        a = self.listener(101)
        with self.assertRaises(RuntimeError):
            with reset_notify.announced("-glx_reset", True, self.dir, grace_s=0.05) as told:
                self.assertEqual(told, [101])
                self.assertTrue(self.wait_for(lambda: a.received == [b"\x01"]))
                raise RuntimeError("tt-smi failed")
        self.assertTrue(self.wait_for(lambda: a.received == [b"\x01", b"\x02"]))

    def test_nothing_is_sent_for_a_reset_tt_smi_announces_itself_or_when_disabled(self) -> None:
        a = self.listener(101)
        for flag, enabled in (("-r", True), ("-glx_reset", False)):
            with self.subTest(flag=flag, enabled=enabled):
                with reset_notify.announced(flag, enabled, self.dir, grace_s=0.05) as told:
                    self.assertIsNone(told)
        time.sleep(0.1)
        self.assertEqual(a.received, [])

    def test_no_listener_directory_means_no_listeners(self) -> None:
        self.assertEqual(reset_notify.notify(reset_notify.PRE_RESET, self.dir / "missing"), [])
        t0 = time.monotonic()
        with reset_notify.announced("-glx_reset", True, self.dir / "missing", grace_s=5.0) as told:
            self.assertEqual(told, [])
        self.assertLess(time.monotonic() - t0, 1.0)


if __name__ == "__main__":
    unittest.main()
