# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Private token socket for the opt-in GLM demo. Only the runner touches the device."""

import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_stage_device import CHUNK


def _sanity(chat):
    prompt = chat.prompt("France")
    answer = []
    for _ in range(16):
        token = yield prompt + answer, 0
        answer.append(token)
        if chat.complete(answer):
            break
    assert "Paris" in chat.tokenizer.decode(answer)
    print(f"{datetime.now(timezone.utc).isoformat()} GLM54 sanity passed (Paris)", flush=True)


def requests(chat):
    """Yield one complete prompt at a time. Each send resumes with its greedy token."""
    directory = Path(os.environ["GLM54_SERVER_DIR"])
    assert directory.is_dir() and directory.stat().st_mode & 0o077 == 0
    path = directory / "worker.sock"
    stop = directory / "stop"
    yield from _sanity(chat)
    due = time.monotonic() + 1800
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        try:
            server.listen(1)
            server.settimeout(1)
            print(f"{datetime.now(timezone.utc).isoformat()} GLM54 worker ready", flush=True)
            while not stop.exists():
                if time.monotonic() >= due:
                    yield from _sanity(chat)
                    due = time.monotonic() + 1800
                try:
                    client, _ = server.accept()
                except socket.timeout:
                    continue
                with client, client.makefile("rb") as stream:
                    client.settimeout(10)
                    try:
                        while not stop.exists():
                            line = stream.readline(10 * CHUNK)
                            if not line:
                                break
                            ids = json.loads(line)
                            if not (
                                isinstance(ids, list)
                                and 0 < len(ids) <= CHUNK
                                and all(type(i) is int and 0 <= i < chat.head.shape[0] for i in ids)
                            ):
                                break
                            token = yield ids, 0
                            client.sendall(f"{token}\n".encode())
                    except (ConnectionError, socket.timeout, json.JSONDecodeError):
                        # A browser may cancel in the middle of a forward.
                        continue
        finally:
            path.unlink(missing_ok=True)
