# SPDX-License-Identifier: Apache-2.0
"""Signal handling on a CPU-only stand-in process in its own session."""

import signal
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from .. import job


class Stop(unittest.TestCase):
    def test_normal_shutdown(self):
        before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        script = """
import signal, sys
signal.signal(signal.SIGINT, lambda signum, frame: sys.exit(0))
print("ready", flush=True)
signal.pause()
"""
        with subprocess.Popen(
            [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, start_new_session=True
        ) as child:
            try:
                self.assertEqual(child.stdout.readline(), "ready\n")
                with job.stop_requests() as expired:
                    self.assertFalse(expired(child))
                    signal.raise_signal(signal.SIGTERM)
                    self.assertFalse(expired(child))
                    self.assertEqual(child.wait(timeout=5), 0)
            finally:
                if child.poll() is None:
                    child.kill()
        for sig, handler in before.items():
            self.assertIs(signal.getsignal(sig), handler)

    def test_timeout(self):
        child = Mock()
        with job.stop_requests() as expired, patch.object(job.time, "monotonic", return_value=100) as clock:
            signal.raise_signal(signal.SIGINT)
            self.assertFalse(expired(child))
            clock.return_value = 189
            signal.raise_signal(signal.SIGTERM)
            self.assertFalse(expired(child))
            clock.return_value = 190
            self.assertTrue(expired(child))
            child.send_signal.assert_called_once_with(signal.SIGINT)
