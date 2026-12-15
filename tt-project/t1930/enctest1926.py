"""t1926: run the tree's own device test under the job's stop. usage: enctest1926.py <pytest arguments>

The test carries a pytest-timeout mark, which owns SIGALRM, and a background job of a shell ignores SIGINT: so the stop is
a timer thread that interrupts the main thread (KeyboardInterrupt at the next bytecode; pytest then closes the device).
Stopped at the limit: `warmstop-enctest` and code 0, and the job is sent again.
"""

import _thread
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

root = Path(os.environ["T1908_ROOT"])
hit = []


def _limit():
    hit.append("limit")
    _thread.interrupt_main()


def _term(*_):
    hit.append("term")
    raise KeyboardInterrupt("t1926: SIGTERM")


signal.signal(signal.SIGINT, signal.default_int_handler)
signal.signal(signal.SIGTERM, _term)
timer = threading.Timer(max(1, int(os.environ["T1908_SELFSTOP"]) - int(time.time())), _limit)
timer.daemon = True
timer.start()
try:
    rc = int(pytest.main(sys.argv[1:]))
except KeyboardInterrupt:  # the stop came outside a test (start-up, collection)
    rc = 2
timer.cancel()
if hit == ["limit"]:
    (root / "warmstop-enctest").touch()
    rc = 0
if rc == 0:
    (root / "done-enctest").touch()
sys.exit(rc)
