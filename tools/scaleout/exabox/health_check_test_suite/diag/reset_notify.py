# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Announce a reset to the processes that follow UMD's warm-reset protocol.

`tt-smi -r` resets through UMD's WarmReset, which tells every listener in
/tmp/tt_umd_listeners before and after. `tt-smi -glx_reset` does not, so a
telemetry collector keeps reading chips that went away and never opens them
again. Around a -glx_reset the suite sends the same two messages itself: one
byte to each client_<PID>.sock, 0x01 before and 0x02 after.
"""
from __future__ import annotations

import os
import re
import socket
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

LISTENER_DIR = Path("/tmp/tt_umd_listeners")
PRE_RESET = b"\x01"
POST_RESET = b"\x02"
# What UMD gives its listeners between the announcement and the reset.
PRE_RESET_GRACE_S = 2.0
CONNECT_TIMEOUT_S = 0.5
# The resets tt-smi does not announce itself.
UNANNOUNCED_FLAGS = ("-glx_reset",)

_SOCKET_RE = re.compile(r"client_(\d+)\.sock")


def notify(message: bytes, listener_dir: Path = LISTENER_DIR) -> list[int]:
    """Send ``message`` to every listener but this process. Returns the PIDs that
    took it; sockets nobody listens on any more are skipped."""
    try:
        entries = sorted(listener_dir.iterdir())
    except OSError:
        return []
    taken = []
    for entry in entries:
        m = _SOCKET_RE.fullmatch(entry.name)
        if not m or int(m.group(1)) == os.getpid():
            continue
        try:
            if not stat.S_ISSOCK(entry.stat().st_mode):
                continue
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(CONNECT_TIMEOUT_S)
                s.connect(str(entry))
                s.sendall(message)
        except OSError:
            continue
        taken.append(int(m.group(1)))
    return taken


@contextmanager
def announced(
    flag: str, enabled: bool, listener_dir: Path = LISTENER_DIR, grace_s: float = PRE_RESET_GRACE_S
) -> Iterator[list[int] | None]:
    """Around a tt-smi reset: announce it when tt-smi will not, and say it is over
    even when tt-smi fails. Yields the PIDs told, or None when nothing was sent."""
    if not enabled or flag not in UNANNOUNCED_FLAGS:
        yield None
        return
    told = notify(PRE_RESET, listener_dir)
    if told:
        time.sleep(grace_s)
    try:
        yield told
    finally:
        notify(POST_RESET, listener_dir)
