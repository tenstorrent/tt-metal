# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""serve_board.sh, the board start wrapper, on the SCRIPTED model with a lock file, a log directory and a quiet check
of the test's own (HY4_LOCK, HY4_LOGS, HY4_QUIET_CMD): the real Galaxy lock is never taken and no device is opened.
What is held: the lock is held for the server's lifetime and free afterwards; a board that is not quiet or a lock
that is taken means nothing is started; SIGTERM lets the pass in flight finish, ends the requests, and the model is
closed by the server process itself on the device-owner thread, also when the signal comes twice."""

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

WRAPPER = Path(__file__).resolve().parents[1] / "serve_board.sh"
# the finder of the serving loop (the plugin): a test that starts a server in a process of its own is skipped where
# the finder does not find it, exactly when that server could not import the loop
PLUGIN = "models.experimental.hy4_preview.fused.serve._plugin"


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
    """A directory that stands for the board's shared state: lock, logs, the quiet check's answer."""

    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.lock = self.tmp / "galaxy.lock"
        self.quiet = self.tmp / "quiet.sh"
        self.set_quiet(True)
        self.port = free_port()
        self.marker = self.tmp / "closed.txt"

    def set_quiet(self, ok: bool):
        text = (
            'echo "quiet at test ($1)"; exit 0'
            if ok
            else 'echo "NOT QUIET at test: (a) pid 1 holds /dev/tenstorrent"; exit 75'
        )
        self.quiet.write_text(f"#!/bin/bash\n{text}\n")
        self.quiet.chmod(0o755)

    def start(self, name="srv", model_args=(), **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        e.update(HY4_LOGS=str(self.tmp), HY4_LOCK=str(self.lock), HY4_QUIET_CMD=str(self.quiet), **env)
        args = [str(WRAPPER), name, "scripted", str(self.port), "--model-arg", f"close_marker={self.marker}"]
        for a in model_args:
            args += ["--model-arg", a]
        # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
        # bearer:disable python_lang_os_command_injection
        return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e)

    def wait_healthy(self, proc, seconds=60):
        deadline = time.time() + seconds
        while time.time() < deadline:
            assert proc.poll() is None, f"the server ended: {proc.stdout.read()}\n{self.log()}"
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=2).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        raise AssertionError("not healthy in time\n" + self.log())

    def log(self, name="srv"):
        p = self.tmp / f"{name}.log"
        return p.read_text() if p.exists() else ""


@pytest.fixture
def board(tmp_path):
    return Board(tmp_path)


def test_lock_held_for_the_servers_life_and_clean_stop(board):
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    proc = board.start(model_args=["pass_s=0.02", "max_positions=100000"])
    try:
        board.wait_healthy(proc)
        assert not lock_is_free(board.lock)  # held by the server process itself
        # the pid the wrapper printed is the server's: the wrapper exec'd it
        first = proc.stdout.readline() + proc.stdout.readline()
        assert f"pid={proc.pid} model=scripted" in first and "quiet at test" in first
        # a request in flight when the signal comes
        got = {}

        def stream():
            body = {"prompt": "never ends", "max_tokens": 50000, "stream": True}
            try:
                with httpx.stream("POST", f"http://127.0.0.1:{board.port}/v1/completions", json=body, timeout=60) as r:
                    got["lines"] = sum(1 for line in r.iter_lines() if line)
            except httpx.TransportError as e:  # the stream of a request that ended in an error is cut
                got["cut"] = type(e).__name__

        t = threading.Thread(target=stream)
        t.start()
        while httpx.get(f"http://127.0.0.1:{board.port}/stats", timeout=5).json()["generated"] < 20:
            time.sleep(0.05)
        t0 = time.time()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(60) == 0
        took = time.time() - t0
        t.join(30)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(60)
    assert took < 20 and got  # the request did not keep the server alive
    closed = board.marker.read_text().splitlines()
    assert (
        len(closed) == 1 and f"pid={proc.pid} thread=MainThread" in closed[0]
    )  # closed once, by the thread that built it: the main one
    assert int(closed[0].split("passes=")[1]) >= 20
    assert lock_is_free(board.lock)
    log = board.log()
    assert "SIGTERM: shutting down" in log and "the model is closed" in log
    assert "exit: device thread ended, model closed: True" in log and "serve_board.sh pid=" in log
    assert log.index("the model is closed") < log.index("exit: device thread ended")


def test_not_quiet_means_nothing_starts(board):
    board.set_quiet(False)
    proc = board.start()
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 75 and "the board is not quiet; not starting" in out and "NOT QUIET at test" in out
    assert lock_is_free(board.lock) and not board.marker.exists() and board.log() == ""
    with pytest.raises(httpx.TransportError):  # allow-pytest.raises: nothing listens; the text is the platform's
        httpx.get(f"http://127.0.0.1:{board.port}/health", timeout=2)


def test_lock_taken_waits_or_refuses(board):
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    holder = open(board.lock, "a")
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        # HY4_LOCK_WAIT=0: refuse at once
        proc = board.start(HY4_LOCK_WAIT="0")
        out, _ = proc.communicate(timeout=60)
        assert proc.returncode == 75 and "another Hy4 device job holds the Galaxy; not waiting" in out
        assert not board.marker.exists()
        # default: wait; nothing is started while another job holds the board
        proc = board.start()
        assert "waiting for the lock" in proc.stdout.readline()
        time.sleep(1.5)
        assert proc.poll() is None and board.log() == ""
        with pytest.raises(httpx.TransportError):  # allow-pytest.raises: nothing listens; the text is the platform's
            httpx.get(f"http://127.0.0.1:{board.port}/health", timeout=1)
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        holder.close()
    try:
        board.wait_healthy(proc)  # the other job is gone: it starts
        assert not lock_is_free(board.lock)
    finally:
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(60) == 0
    assert lock_is_free(board.lock) and board.marker.exists()


def test_a_second_signal_does_not_cut_the_close_short(board):
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    proc = board.start(model_args=["close_s=3"])
    try:
        board.wait_healthy(proc)
        assert (
            httpx.post(
                f"http://127.0.0.1:{board.port}/v1/completions", json={"prompt": "x", "max_tokens": 3}
            ).status_code
            == 200
        )
        t0 = time.time()
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.7)
        proc.send_signal(signal.SIGTERM)  # impatience, while the model is closing
        time.sleep(0.3)
        proc.send_signal(signal.SIGINT)
        assert proc.wait(60) == 0
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(60)
    assert time.time() - t0 >= 3.0  # it waited for the close
    assert board.marker.read_text().count("closed pid=") == 1
    log = board.log()
    assert "SIGTERM again: already shutting down" in log and "SIGINT again: already shutting down" in log
    assert lock_is_free(board.lock)


def test_stop_while_the_model_is_still_being_built(board):
    """SIGTERM during the factory (a device model loads for minutes): the factory finishes, the model is closed."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    proc = board.start(model_args=["load_s=3"])
    try:
        deadline = time.time() + 30
        while "decode-only server on" not in board.log() and time.time() < deadline:
            time.sleep(0.1)
        time.sleep(0.5)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(60) == 0
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(60)
    assert board.marker.read_text().count("closed pid=") == 1 and "passes=0" in board.marker.read_text()
    assert lock_is_free(board.lock)


def test_environment_of_a_board_job(board, tmp_path):
    """The variables run_in_ktree.sh gives a board job reach the server process."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    proc = board.start()
    try:
        board.wait_healthy(proc)
        env = dict(kv.split("=", 1) for kv in Path(f"/proc/{proc.pid}/environ").read_text().split("\0") if "=" in kv)
    finally:
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(60) == 0
    build = os.environ["HY4_HOST_ROOT"] + "/hy4/kernel/tt-metal"
    tree = str(WRAPPER.resolve().parents[5])
    assert (
        env["TT_METAL_OPERATION_TIMEOUT_SECONDS"] == "120"
        and env["TT_METAL_HOME"] == build == env["TT_METAL_RUNTIME_ROOT"]
    )
    assert (
        env["PYTHONPATH"] == f"{tree}:{build}/ttnn:{build}/tools"
        and env["TT_METAL_CACHE"] == os.environ["HY4_HOST_ROOT"] + "/hy4/kernel/jit-cache"
    )
    assert (
        env["HY4_HF_MODEL"] == os.environ["HY4_HOST_ROOT"] + "/models/Hy4-preview"
        and env["HY4_ROPE_PAIRING"] == "interleaved"
    )
    assert env["PREFILL_TTNN_CACHE"] == os.environ["HY4_HOST_ROOT"] + "/hy4/prefill-cache/weights"
    assert "TT_METAL_MOCK_CLUSTER_DESC_PATH" not in env and "HY4_DEVICE_OK" not in env  # set for the device model only
