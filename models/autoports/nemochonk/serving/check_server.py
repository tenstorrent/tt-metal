# SPDX-License-Identifier: Apache-2.0
"""Start the TT worker with the stand-in and exercise the live scheduler."""

import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from ..reference.fp32 import snapshot_path
from .probe_standin import probe


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            __package__ + ".launch",
            "--standin",
            "--context",
            "4096",
            "--users",
            "16",
            "--kv-tokens",
            "16384",
            "--chunk",
            "128",
            "--port",
            str(port),
            "--path",
            str(snapshot_path()),
            "--stats",
            "stats.jsonl",
        ]
    )
    try:
        deadline = time.monotonic() + 240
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
        probe(base)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        code = proc.wait(timeout=90)
        print("Server exit", code)


if __name__ == "__main__":
    main()
