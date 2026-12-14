# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""serve_vllm.sh's ONE SIGTERM, with a stand-in for ``vllm`` (no vLLM, no device, no lock: HY4_VLLM_MOCK=1).

Off the mock, a SIGTERM while the expert files are built (prepare_on_start.py, before the Galaxy lock) ends the
builders and the script, serve_vllm.sh's and serve_engine_board.sh's: a tree of the test's own with a stand-in for
the tools that make the files.

vLLM 0.33 loses a SIGTERM that arrives while its front waits for the engine to start (its start-up handler raises
KeyboardInterrupt and ``zmq_socket_ctx``, inside which ``launch_core_engines`` waits, catches it): the stand-in does
the same, it notes an early SIGTERM and goes on. The wrapper must therefore HOLD a SIGTERM that arrives before
/health answers and deliver it when the server is ready; one that arrives later goes through at once.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from models.experimental.hy4_preview.fused.serve import prepare_on_start as P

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
    # (the checkpoint's config.json as far as the script reads it: the name and the architecture, the preview's)
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["HYV4ForCausalLM"], "num_nextn_predict_layers": 1})
    )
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
    # (the expert files' step off the mock is not what this test is about: roots of its own with the switch off, and
    # a stand-in model, which reads no expert file, so the step checks nothing and the host's roots are not touched)
    weights = Path(os.environ["HY4_HOST_ROOT"]) / "hy4" / "kernel" / "weights"
    default_roots = [weights / r for r in ("moe", "moe_shared", "moe_mtp_shared")]  # (the script's defaults)
    before = [(r / P.LOCK).exists() for r in default_roots]
    roots = {name: str(tmp_path / "weights" / name.lower()) for name in P.ENVS.values()}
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
        HY4_PREPARE_EXPERTS="0",
        HY4_VLLM_MODEL="models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel",
        PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",  # (the step's `python`, an env not activated)
        **roots,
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
    assert "HY4_PREPARE nothing checked: a stand-in model" in log.read_text()
    assert [(r / P.LOCK).exists() for r in default_roots] == before and not (tmp_path / "weights").exists()


def test_the_default_class_is_the_engine_the_plugins_loop_drives(launch):
    """Without HY4_VLLM_CLASS the script loads generator_vllm_board.HYV4BoardEngine, the class the plugin registers
    for the model ("sched": the plugin's loop decides every device pass), with that class's vLLM arguments."""
    proc, fake, log = launch(build_s=0.2, HY4_VLLM_CLASS=None)
    assert wait_for(lambda: lines(fake) == ["ready"], 30)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    text = log.read_text()
    assert "class=models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine" in text
    assert (
        "override=TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine"
        in text
    )
    (command,) = [line for line in text.splitlines() if line.startswith("vllm serve ")]
    assert f"vllm serve {log.parent} --served-model-name tencent/Hy4-preview --port " in command
    assert "--no-async-scheduling" in command and "--max-num-seqs 64" in command
    assert "--enable-prefix-caching" not in command and "--block-size" not in command


def test_the_served_name_and_the_override_are_the_checkpoints(launch, tmp_path):
    """The served name and the class override's key come from the checkpoint's config.json (checkpoint.py
    model_name, the TT-prefixed architecture): tencent/Hy4 for its config; one that names no checkpoint of this engine
    ends the start (status 2) before any server."""
    hy4 = {"architectures": ["HYV4VLForConditionalGeneration"], "text_config": {"num_nextn_predict_layers": 0, "dfly_num_hidden_layers": 5}}  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(hy4))
    proc, fake, log = launch(build_s=0.2)
    assert wait_for(lambda: lines(fake) == ["ready"], 30)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    text = log.read_text()
    (command,) = [line for line in text.splitlines() if line.startswith("vllm serve ")]
    assert "--served-model-name tencent/Hy4 --port" in command
    assert "override=TTHYV4VLForConditionalGeneration=models.experimental.hy4_preview" in text
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    proc, fake, log = launch(build_s=0.2)
    assert proc.wait(timeout=60) == 2
    assert "does not name a checkpoint this engine and this vLLM serve" in proc.stdout.read()


# a stand-in for vLLM's Python side (where it is installed the launcher asks its registries): the plugin registers the
# preview's TT architecture, vLLM has a config class for hy_v4 only; its import writes to stderr, which must not reach
# the served name
FAKE_VLLM_PACKAGE = {
    "vllm/__init__.py": "import sys\nprint('a warning of the import', file=sys.stderr)\n",
    "vllm/plugins.py": "def load_general_plugins():\n    pass\n",
    "vllm/transformers_utils/__init__.py": "",
    "vllm/transformers_utils/config.py": "_CONFIG_REGISTRY = {'hy_v4': 'HYV4Config'}\n",
    "vllm/model_executor/__init__.py": "",
    "vllm/model_executor/models.py": (
        "class ModelRegistry:\n    @staticmethod\n    def get_supported_archs():\n"
        "        return ['HYV4ForCausalLM', 'TTHYV4ForCausalLM']\n"
    ),
    "vllm_tt_plugin/__init__.py": "",
}


def test_a_checkpoint_this_vllm_does_not_register_is_refused(launch, tmp_path):
    """Where vLLM is installed: tencent/Hy4 (an architecture the plugin does not register, model_type hy_v4_vl) ends
    the start with status 2 before any server, naming agentx/serve_hy4.sh; the preview is served under its name, and
    what the lookup writes to stderr is not part of it."""
    plugin = tmp_path / "plugin"
    for name, text in FAKE_VLLM_PACKAGE.items():
        (plugin / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (plugin / "src" / name).write_text(text)
    hy4 = {"architectures": ["HYV4VLForConditionalGeneration"], "model_type": "hy_v4_vl", "text_config": {"num_nextn_predict_layers": 0, "dfly_num_hidden_layers": 5}}  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(hy4))
    proc, fake, log = launch(build_s=0.2, HY4_PLUGIN=str(plugin))
    assert proc.wait(timeout=60) == 2
    out = proc.stdout.read()
    assert "serve it with agentx/serve_hy4.sh" in out and "TTHYV4VLForConditionalGeneration" in out, out
    assert not lines(fake) and "vllm serve " not in log.read_text()
    preview = {"architectures": ["HYV4ForCausalLM"], "model_type": "hy_v4", "num_nextn_predict_layers": 1}
    (tmp_path / "config.json").write_text(json.dumps(preview))
    proc, fake, log = launch(build_s=0.2, HY4_PLUGIN=str(plugin))
    assert wait_for(lambda: lines(fake) == ["ready"], 30)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    text = log.read_text()
    (command,) = [line for line in text.splitlines() if line.startswith("vllm serve ")]
    assert "--served-model-name tencent/Hy4-preview --port" in command and "a warning of the import" in text


# a stand-in for fused/moe/prepare.py in a tree of the test's own: a layer's build runs until it is stopped, with a
# process of its own beside it; on a SIGTERM it takes a second to end (the script must wait for it)
STANDIN_PREPARE = """
import os, signal, subprocess, time


def _run(layer):
    child = subprocess.Popen(["sleep", "120"])
    signal.signal(signal.SIGTERM, lambda *_: (time.sleep(1.0), os._exit(143)))
    with open(os.path.join(os.environ["STANDIN_PIDS"], f"{layer}.pids"), "w") as f:
        f.write(f"{os.getpid()} {child.pid}\\n")
    time.sleep(120)


def prepare_layer(out, layer, split, dense=False):
    _run(layer)


def prepare_shared_layer(out, layer, split, kinds=()):
    _run(layer)
"""


def gone(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return True
    return status == "Z"  # (ended; its parent has not collected it yet)


def standin_tree(tmp_path: Path):
    """A tt-metal tree of the test's own (the module under test, a stand-in for fused/moe/prepare.py), a build with the
    simulated cluster descriptor, a checkpoint index: (tree, build, directory of the builders' pids)."""
    tree = tmp_path / "tree"
    package = tree / "models" / "experimental" / "hy4_preview" / "fused"
    for d in (package / "serve", package / "moe"):
        d.mkdir(parents=True)
    for d in [package.parents[2], package.parents[1], package.parents[0], package, package / "serve", package / "moe"]:
        (d / "__init__.py").write_text("")
    (tree / "conftest.py").write_text("")
    shutil.copy(P.__file__, package / "serve" / "prepare_on_start.py")  # (the module under test, as it is)
    (package / "moe" / "prepare.py").write_text(STANDIN_PREPARE)
    build = tmp_path / "build"
    (build / P.MOCK_DESC).parent.mkdir(parents=True, exist_ok=True)
    (build / P.MOCK_DESC).write_text("")
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    pids = tmp_path / "pids"
    pids.mkdir()
    return tree, build, pids


def ended_cleanly(pids: Path, tmp_path: Path, lock: Path) -> None:
    """After the script's end: no builder, nor a process of its own, left; nothing installed; no Galaxy lock file."""
    every = [int(pid) for path in pids.glob("*.pids") for pid in path.read_text().split()]
    assert len(every) == 6 and all(gone(pid) for pid in every), "no builder, nor a process of its own, is left"
    weights = tmp_path / "weights"
    assert not list(weights.glob("*/layer*")) and not list(weights.glob(f"*/{P.TMP}"))  # (nothing installed)
    assert not lock.exists()  # (no Galaxy lock taken)


def test_a_sigterm_while_the_expert_files_are_built_ends_the_build(launch, tmp_path):
    """Off the mock the script builds missing expert files BEFORE it takes the Galaxy lock. Its ONE SIGTERM then
    ends the builders (and their own processes) and the script: no layer directory, no staging directory, no lock
    file, no server; a second SIGTERM changes nothing."""
    tree, _, pids = standin_tree(tmp_path)
    roots = {name: str(tmp_path / "weights" / name.lower()) for name in P.ENVS.values()}
    lock = tmp_path / "galaxy.lock"
    proc, fake, log = launch(
        build_s=0.3,
        HY4_VLLM_MOCK="0",
        HY4_KTREE=str(tree),
        HY4_HOST_ROOT=str(tmp_path),
        HY4_LOCK=str(lock),
        HY4_QUIET_CMD="true",
        HY4_MTP_STREAMS=str(tmp_path / "weights" / "moe_mtp"),
        HY4_VLLM_MODEL_ARGS=json.dumps({"layers": 4, "shared_layers": [1]}),  # (layer 0 and MoE layers 1 .. 3)
        PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        STANDIN_PIDS=str(pids),
        **roots,
    )

    def running():
        return len(list(pids.glob("*.pids"))) == 3

    end = time.time() + 90
    while not running() and proc.poll() is None and time.time() < end:
        time.sleep(0.1)
    assert running(), (proc.stdout.read() if proc.poll() is not None else "") + log.read_text()
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=90) == 143
    out = proc.stdout.read()
    assert "stopped while the expert files were checked or built; nothing was started" in out, out
    ended_cleanly(pids, tmp_path, lock)
    assert lines(fake) == []  # (no server started)
    assert "SIGTERM: ending the builders" in log.read_text()


def test_a_sigterm_while_the_standalone_server_builds_ends_the_build(tmp_path):
    """serve_engine_board.sh (the standalone server's script) the same: its ONE SIGTERM during the build, before the
    Galaxy lock, ends the builders and the script; a second one changes nothing; no server is started."""
    tree, build, pids = standin_tree(tmp_path)
    host = tmp_path / "host"
    activate = host / "hy4" / "tt-metal" / "python_env" / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    # (the script's `python` runs the expert files' step and nothing else: no server can start from this test)
    python = activate.parent / "python"
    python.write_text(
        f'#!/bin/sh\ncase "$*" in *prepare_on_start*) exec "{sys.executable}" "$@" ;; esac\n'
        'echo "stand-in python: not started: $*"; exit 99\n'
    )
    python.chmod(0o755)
    activate.write_text(f'export PATH="{activate.parent}:$PATH"\n')
    lock = tmp_path / "galaxy.lock"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = {k: v for k, v in os.environ.items() if not k.startswith(("HY4_", "TT_METAL_MOCK", "PYTHON"))}
    script = Path(P.__file__).parent / "serve_engine_board.sh"
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    proc = subprocess.Popen(
        ["bash", str(script), "stoptest", str(port), "--engine-arg", "layers=4", "--engine-arg=shared_layers=[1]"],
        env={
            **base,
            "HY4_HOST_ROOT": str(host),
            "HY4_KTREE": str(tree),
            "HY4_KBUILD": str(build),
            "HY4_HF_MODEL": str(tmp_path),
            "HY4_LOGS": str(tmp_path),
            "HY4_LOCK": str(lock),
            "HY4_QUIET_CMD": "true",
            "STANDIN_PIDS": str(pids),
            **{name: str(tmp_path / "weights" / name.lower()) for name in P.ENVS.values()},
        },
        stdout=subprocess.PIPE,
        text=True,
    )
    log = tmp_path / "stoptest.log"
    try:
        end = time.time() + 90
        while len(list(pids.glob("*.pids"))) < 3 and proc.poll() is None and time.time() < end:
            time.sleep(0.1)
        assert len(list(pids.glob("*.pids"))) == 3, (proc.stdout.read() if proc.poll() is not None else "") + (
            log.read_text() if log.exists() else ""
        )
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=90) == 143
    finally:
        if proc.poll() is None:
            proc.kill()
    out = proc.stdout.read()
    assert "[serve] stopped while the expert files were checked or built; nothing was started" in out, out
    ended_cleanly(pids, tmp_path, lock)
    assert "SIGTERM: ending the builders" in log.read_text() and "stand-in python: not started" not in out
