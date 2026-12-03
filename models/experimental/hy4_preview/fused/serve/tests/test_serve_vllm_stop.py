# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""serve_vllm.sh's ONE SIGTERM, with a stand-in for ``vllm`` (no vLLM, no device, no lock: HY4_VLLM_MOCK=1).

vLLM 0.33 loses a SIGTERM that arrives while its front waits for the engine to start (its start-up handler raises
KeyboardInterrupt and ``zmq_socket_ctx``, inside which ``launch_core_engines`` waits, catches it): the stand-in does
the same, it notes an early SIGTERM and goes on. The wrapper must therefore HOLD a SIGTERM that arrives before
/health answers and deliver it when the server is ready; one that arrives later goes through at once.
"""

from __future__ import annotations

import os
import signal
import socket
import stat
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "serve_vllm.sh"

FAKE_VLLM = """#!/usr/bin/env python3
import http.server, os, signal, sys, threading, time
port = int(sys.argv[sys.argv.index("--port") + 1])
log = open(os.environ["FAKE_LOG"], "a", buffering=1)
signal.signal(signal.SIGTERM, lambda *_: log.write("TERM before ready: lost\\n"))  # (as vLLM's start-up does)
end = time.time() + float(os.environ["FAKE_BUILD_S"])
while time.time() < end:
    time.sleep(0.05)
class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *a):
        pass
server = http.server.HTTPServer(("127.0.0.1", port), Health)
def stop(*_):
    log.write("TERM when ready: stopping\\n")
    threading.Thread(target=server.shutdown).start()
signal.signal(signal.SIGTERM, stop)
log.write("ready\\n")
server.serve_forever()
log.write("exit\\n")
"""


@pytest.fixture
def launch(tmp_path):
    build = tmp_path / "build"
    (build / "python_env" / "bin").mkdir(parents=True)
    (build / "python_env" / "bin" / "activate").write_text("")
    vllm = build / "python_env" / "bin" / "vllm"
    vllm.write_text(FAKE_VLLM)
    vllm.chmod(vllm.stat().st_mode | stat.S_IXUSR)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    started = []

    def start(build_s: float, **more):
        env = dict(
            os.environ, HY4_KBUILD=str(build), HY4_LOGS=str(tmp_path), HY4_VLLM_MOCK="1", HY4_VLLM_CLASS="sched",
            FAKE_LOG=str(tmp_path / "fake.log"), FAKE_BUILD_S=str(build_s), HY4_HF_MODEL=str(tmp_path),
        )  # fmt: skip
        env.pop("HY4_PLUGIN", None)
        env.update({k: v for k, v in more.items() if v is not None})
        for k in [k for k, v in more.items() if v is None]:  # (None: the variable is NOT set for the script)
            env.pop(k, None)
        proc = subprocess.Popen(
            ["bash", str(SCRIPT), "stoptest", str(port)], env=env, stdout=subprocess.PIPE, text=True
        )
        started.append(proc)
        return proc, tmp_path / "fake.log", tmp_path / "stoptest.log"

    yield start
    for proc in started:
        if proc.poll() is None:  # (a failed test: the stand-in holds no device)
            proc.kill()


def lines(path: Path) -> list:
    return path.read_text().splitlines() if path.exists() else []


def wait_for(what, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(0.05)
    return False


def test_a_sigterm_before_ready_is_held_and_delivered_when_ready(launch):
    proc, fake, log = launch(build_s=4.0)
    time.sleep(1.0)  # (the stand-in is "building": /health does not answer)
    proc.send_signal(signal.SIGTERM)
    time.sleep(1.0)
    assert proc.poll() is None, "the wrapper waits for the server's own end"
    assert lines(fake) == [], "nothing was sent to the front while it builds (it would have been lost)"
    assert proc.wait(timeout=30) == 0
    assert lines(fake) == ["ready", "TERM when ready: stopping", "exit"]
    text = log.read_text()
    assert "SIGTERM received before the server is ready: held" in text
    assert "the held SIGTERM goes to the front process" in text and "every process of the server is gone" in text


def test_a_sigterm_when_ready_goes_through_at_once(launch):
    proc, fake, log = launch(build_s=0.5)
    assert wait_for(lambda: lines(fake) == ["ready"], 15)
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    assert lines(fake) == ["ready", "TERM when ready: stopping", "exit"]
    text = log.read_text()
    assert "held" not in text and "SIGTERM to the front process" in text


def test_a_second_sigterm_changes_nothing(launch):
    proc, fake, log = launch(build_s=3.0)
    time.sleep(0.8)
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.5)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    assert lines(fake) == ["ready", "TERM when ready: stopping", "exit"]
    assert log.read_text().count("the held SIGTERM goes to the front process") == 1


LOCK_HELPER = Path(os.environ.get("HY4_HOST_ROOT", "") + "/hy4/tools/galaxy_lock.sh")


@pytest.mark.skipif(not LOCK_HELPER.is_file(), reason="the host's lock helper (tools/galaxy_lock.sh) is not here")
def test_the_board_path_takes_the_lock_by_priority(launch, tmp_path):
    """Off the mock the wrapper takes the Galaxy lock through tools/galaxy_lock.sh as a long job (tier 3): only after
    it has SEEN the lock free for the tier's grace time, never as a blocked flock that jumps the queue. A lock file
    of the test's own, a quiet check that says yes, the stand-in for vllm: no device."""
    lock = tmp_path / "test.lock"
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    holder = subprocess.Popen(["flock", str(lock), "sleep", "3"])
    time.sleep(0.5)
    t0 = time.time()
    proc, fake, log = launch(
        build_s=0.3,
        HY4_VLLM_MOCK="0",
        HY4_LOCK=str(lock),
        HY4_QUIET_CMD="true",
        HY4_LOCK_GRACE3="2",
        HY4_LOCK_GRACE2="1",
    )
    assert wait_for(lambda: lines(fake) == ["ready"], 30), (
        proc.stdout.read() if proc.poll() is not None else lines(fake)
    )
    waited = time.time() - t0
    holder.wait()
    assert (
        waited >= 2.5 + 2.0 - 0.6
    ), f"started {waited:.1f} s after the launch: the holder's 3 s and the grace of 2 s first"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    out = proc.stdout.read()
    assert "the Galaxy is held; waiting (tier 3" in out and "the Galaxy is ours after" in out


def test_the_default_class_is_the_engine_the_plugins_loop_drives(launch):
    """Without HY4_VLLM_CLASS the script loads generator_vllm_board.HYV4BoardEngine, the class the plugin registers
    for the model ("sched": the plugin's loop decides every device pass), with that class's vLLM arguments."""
    proc, fake, log = launch(build_s=0.2, HY4_VLLM_CLASS=None)
    assert wait_for(lambda: lines(fake) == ["ready"], 30)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    text = log.read_text()
    assert "class=models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine" in text
    (command,) = [line for line in text.splitlines() if line.startswith("vllm serve ")]
    assert "--no-async-scheduling" in command and "--max-num-seqs 64" in command
    assert "--enable-prefix-caching" not in command and "--block-size" not in command
