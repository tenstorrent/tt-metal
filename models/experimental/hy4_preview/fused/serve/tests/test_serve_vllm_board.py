# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""serve_vllm_board.sh, the board launcher of `vllm serve`, in its DRY form (HY4_VLLM_DRY=scripted: the mock Galaxy,
the scripted model, the device nodes hidden) with a lock file, a log directory and a quiet check of the test's own.
The real Galaxy lock is never taken and no device is opened. What is held: the lock belongs to the launcher until
the API server AND the engine process are gone; a board that is not quiet means nothing starts; SIGTERM to the
launcher drains the request in flight, the engine closes the mesh itself and is never force-killed; with vLLM's
default --shutdown-timeout 0 it IS force-killed (why the launcher sets it). Runs only with HY4_VLLM_SERVE=1."""

import fcntl
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("HY4_VLLM_SERVE") != "1", reason="set HY4_VLLM_SERVE=1 (starts vllm serve on the mock)"
)
LAUNCH = Path(__file__).resolve().parents[1] / "serve_vllm_board.sh"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def lock_is_free(path) -> bool:
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(f, fcntl.LOCK_UN)
        return True


class Board:
    def __init__(self, tmp, quiet=True):
        self.tmp, self.lock, self.port = Path(tmp), Path(tmp) / "galaxy.lock", free_port()
        self.quiet = self.tmp / "quiet.sh"
        text = (
            'echo "quiet at test"; exit 0'
            if quiet
            else 'echo "NOT QUIET at test: (a) pid 1 holds /dev/tenstorrent"; exit 75'
        )
        self.quiet.write_text(f"#!/bin/bash\n{text}\n")
        self.quiet.chmod(0o755)

    def start(self, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and k != "HY4_DEVICE_HIDDEN"}
        e.update(HY4_LOGS=str(self.tmp), HY4_LOCK=str(self.lock), HY4_QUIET_CMD=str(self.quiet), HY4_VLLM_DRY="scripted",
                 HTTPS_PROXY="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9", NO_PROXY="127.0.0.1,localhost")  # fmt: skip
        e.update(env)
        return subprocess.Popen(
            [str(LAUNCH), "srv", str(self.port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e
        )

    def log(self):
        p = self.tmp / "srv.log"
        return p.read_text(errors="replace") if p.exists() else ""

    def wait_healthy(self, proc, seconds=300):
        deadline = time.time() + seconds
        while time.time() < deadline:
            assert proc.poll() is None, f"the launcher ended: {proc.stdout.read()}\n{self.log()[-3000:]}"
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=2, trust_env=False).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(1)
        raise AssertionError("not healthy in time\n" + self.log()[-3000:])


def engine_pid(log: str) -> int:
    return int(log.split("(EngineCore pid=")[1].split(")")[0])


def test_lock_drain_and_the_engine_closes_the_mesh_itself(tmp_path):
    board = Board(tmp_path)
    proc = board.start(HY4_VLLM_MODEL_ARGS='{"rows": 8, "pass_s": 0.02}')
    try:
        board.wait_healthy(proc)
        assert not lock_is_free(board.lock)
        engine = engine_pid(board.log())
        got = {}

        def ask():  # 250 tokens at 20 ms a pass: in flight for about 5 s
            r = httpx.post(f"http://127.0.0.1:{board.port}/v1/completions", timeout=120, trust_env=False,
                           json={"model": "tencent/Hy4-preview", "prompt": "never mind", "max_tokens": 250, "temperature": 0})  # fmt: skip
            got["status"], got["usage"] = r.status_code, r.json().get("usage")

        t = threading.Thread(target=ask)
        t.start()
        time.sleep(1.5)
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.5)
        proc.send_signal(signal.SIGTERM)  # impatience: must change nothing
        out, _ = proc.communicate(timeout=300)
        t.join(60)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(300)
    log = board.log()
    assert proc.returncode == 0, out
    assert got["status"] == 200 and got["usage"]["completion_tokens"] == 250  # drained: it ran to its end
    assert "stop asked: SIGTERM to the API server" in out and "already stopping" in out
    assert "force killing" not in log and "mode=drain" in log
    assert (
        "HYV4ForCausalLM released in" in log
        and "(the main thread)" in log.split("HYV4ForCausalLM released in")[1].splitlines()[0]
    )
    assert (
        log.index("HYV4ForCausalLM released in")
        < log.index("Closing user mode device drivers")
        < log.index("Cluster destructor completed")
    )
    assert "the API server and every process it started are gone; the lock is released" in out
    assert lock_is_free(board.lock)
    with pytest.raises(ProcessLookupError):
        os.kill(engine, 0)  # the engine process was gone before the launcher gave the lock back
    assert "DRY RUN on the mock: scripted" in log and "Currently using mock cluster descriptor" in log


def test_not_quiet_and_dry_run_without_its_own_lock(tmp_path):
    board = Board(tmp_path, quiet=False)
    proc = board.start()
    out, _ = proc.communicate(timeout=120)
    assert proc.returncode == 75 and "the board is not quiet; not starting" in out and "NOT QUIET at test" in out
    assert lock_is_free(board.lock) and board.log() == ""
    # a dry run that would take the Galaxy's own lock is refused before anything else
    e = {k: v for k, v in os.environ.items() if k not in ("HY4_LOCK", "HY4_DEVICE_HIDDEN")}
    e.update(HY4_VLLM_DRY="scripted", HY4_LOGS=str(tmp_path))
    p = subprocess.run([str(LAUNCH), "srv2", str(board.port)], capture_output=True, text=True, env=e, timeout=60)
    assert p.returncode == 2 and "needs a lock file of its own" in p.stdout and not (tmp_path / "srv2.log").exists()


def test_vllms_default_shutdown_timeout_kills_the_engine(tmp_path):
    """--shutdown-timeout 0 (vLLM's default, what the MiMo launches on this host run with): the API server
    force-kills the engine process at once; the engine never closes the mesh. The launcher still waits for the
    engine to be gone before it frees the lock."""
    board = Board(tmp_path)
    proc = board.start(HY4_SHUTDOWN_TIMEOUT="0")
    try:
        board.wait_healthy(proc)
        httpx.post(f"http://127.0.0.1:{board.port}/v1/completions", timeout=60, trust_env=False,
                   json={"model": "tencent/Hy4-preview", "prompt": "x", "max_tokens": 3, "temperature": 0})  # fmt: skip
        mark = len(board.log())
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=300)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(300)
    tail = board.log()[mark:]
    assert "force killing remaining process EngineCore" in tail and "mode=abort timeout=0s" in tail
    # (the engine had begun its teardown when it was killed: the class may have released the model; the cluster
    # was not closed by the process)
    assert "Cluster destructor completed" not in tail and "Closing user mode device drivers" not in tail
    assert lock_is_free(board.lock)
    (tmp_path / "tail.txt").write_text(tail)
    print(
        "\n"
        + "\n".join(
            line[:170] for line in tail.splitlines() if "shutdown]" in line or "HYV4" in line or "[vllm]" in line
        )
    )
