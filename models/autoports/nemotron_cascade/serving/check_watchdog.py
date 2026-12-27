# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the launcher idle clock with a silent 1024-chunk prefill."""

import os
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from ..job import progress


def main():
    with TemporaryDirectory() as root:
        log = Path(root) / "job.log"
        data = log.with_name("prefill_timing.bin")
        log.touch()
        start = 1700000000
        os.utime(log, (start, start))
        state = progress(log, start, 0)
        assert state == (start, 0)

        def publish(raw, now):
            data.write_bytes(raw)
            os.utime(data, (now, now))

        for raw in (b"", b"x" * 15, b"x" * 17, struct.pack("<QQ", 0, 1)):
            publish(raw, start + 8)
            assert progress(log, *state) == state

        for i in range(1, 1025):
            now = start + 2 * i
            publish(struct.pack("<QQ", i, i * 2_000_000_000), now)
            state = progress(log, *state)
            assert state == (now, i)
            assert now < state[0] + 600
        # No progress on timestamp-only rewrites or a counter decrease.
        for count in (1024, 1023):
            publish(struct.pack("<QQ", count, 0), now + 590)
            assert progress(log, *state) == state
        assert now + 601 > state[0] + 600
        os.utime(log, (now + 610, now + 610))
        assert progress(log, *state) == (now + 610, 1024)
    print("Launcher counted real prefill advances and rejected missing, malformed, stale and repeated records")


if __name__ == "__main__":
    main()
