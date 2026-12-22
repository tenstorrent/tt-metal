#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the time limits on the runs CSV upload."""

from __future__ import annotations

import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "health_check_test_suite" / "test_infrastructure"))

from utils import sftp_upload  # noqa: E402


class UploadDeadlineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        (Path(self._tmp.name) / "runs.csv").write_text("a,b\n1,2\n")
        key = mock.patch.object(sftp_upload, "_load_sftp_pkey", return_value=object())
        key.start()
        self.addCleanup(key.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _upload(self, **kwargs) -> float:
        started = time.monotonic()
        sftp_upload.upload_csv_sftp(self._tmp.name, "user", "sftp.invalid", **kwargs)
        return time.monotonic() - started

    def test_deadline_bounds_the_whole_upload(self) -> None:
        class HangingTransport:
            def __init__(self, sock) -> None:
                self.sock = sock

            def connect(self, **kwargs) -> None:
                time.sleep(30)

            def close(self) -> None:
                pass

        with mock.patch.object(sftp_upload.socket, "create_connection", return_value=None), mock.patch.object(
            sftp_upload.paramiko, "Transport", HangingTransport
        ), self.assertLogs(sftp_upload.log, "WARNING") as logs:
            elapsed = self._upload(timeout_s=30, deadline_s=1)
        self.assertLess(elapsed, 3)
        self.assertIn("did not finish within 1 s", "\n".join(logs.output))

    def test_silent_server_fails_within_the_deadline(self) -> None:
        # Accepts the TCP connection and never sends an SSH banner.
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        self.addCleanup(server.close)
        port = server.getsockname()[1]
        real_connect = socket.create_connection

        def connect_local(address, timeout=None):
            return real_connect(("127.0.0.1", port), timeout=timeout)

        with mock.patch.object(sftp_upload.socket, "create_connection", connect_local), self.assertLogs(
            sftp_upload.log, "WARNING"
        ):
            elapsed = self._upload(timeout_s=30, deadline_s=1)
        self.assertLess(elapsed, 3)


if __name__ == "__main__":
    unittest.main()
