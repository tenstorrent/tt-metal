# SPDX-License-Identifier: Apache-2.0
"""Own one localhost server for the duration of a serialized device job."""

import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib.request import urlopen

from ..reference.fp32 import snapshot_path
from .probe_standin import probe


@contextmanager
def server(flags, *, ready_timeout, stats, launcher="launch"):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            __package__ + "." + launcher,
            *flags,
            "--port",
            str(port),
            "--path",
            str(snapshot_path()),
            "--stats",
            str(stats),
        ]
    )
    try:
        deadline = time.monotonic() + ready_timeout
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(base + "/health", timeout=3) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"Server failed to start, exit code {proc.poll()}")
        yield base
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        code = proc.wait(timeout=90)
        print("Server exit", code, flush=True)
    if code:
        raise subprocess.CalledProcessError(code, proc.args)


def main():
    flags = ["--standin", "--context", "4096", "--users", "16", "--kv-tokens", "16384", "--chunk", "128"]
    with server(flags, ready_timeout=240, stats="stats.jsonl") as base:
        probe(base)


if __name__ == "__main__":
    main()
