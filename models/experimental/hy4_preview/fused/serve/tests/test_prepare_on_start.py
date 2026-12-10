# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The expert files built at the start (serve/prepare_on_start.py), on the host: no device, no checkpoint, no build.
A stand-in builder writes small files of the real names with the real container stamps.

test_plan                   the items of the serving form's arguments (layer 0, the draft layer, MoE layers 1 .. 77),
                            fewer for fewer layers; without shared layers layer 0 and the MoE layers in the paired
                            order of mlp_split under HY4_MOE_STREAMS; none on the simulated mesh or with no variable
                            set (a line says so)
test_state                  missing (no directory, an empty one as the launcher creates it), incomplete (tensors
                            without a manifest, a file missing, sizes that do not add up), stale (another container's
                            stamp, the manifest of another layer), complete
test_all_present_is_a_noop  everything complete: no builder started, nothing written (no lock file)
test_builds_what_is_missing an empty root and a half-written layer: only those built; a staging directory left by an
                            interrupted build is removed and never read as a layer
test_interrupted_install    an install that stops between files leaves no manifest: the layer is not complete
test_lock                   two starts at once: the second waits for the first's lock and builds nothing
test_off_switch             HY4_PREPARE_EXPERTS=0: an error that names the variables, the paths, the layers and the
                            commands; nothing built
test_failed_builder         a builder that fails: an error naming the layer; the layers that finished stay complete
test_checks_before_building no checkpoint, not enough space: an error before any builder starts
test_pre_table_fallback     HY4_MLP2_PRE on and HY4_MLP2_PRE_TABLE unset: the guesses of the tree's pre_table.pt,
                            the same as with the variable naming that file; unset with HY4_MLP2_PRE off: none
test_stale_is_left_alone    a layer of another container's stamp, or of none: an error naming the root, the layer and
                            the difference, every byte left as it was, nothing built (with the switch off too: the
                            stale layers with their difference, the command only for the others);
                            HY4_PREPARE_EXPERTS=rebuild builds it again
test_check_only             BoardEngine.open's call: the off switch's error with the command that builds them; nothing
                            written; BoardEngine.open passes check_only
test_the_standalone_server_checks_before_the_lock
                            serve_engine_board.sh: the check of the --engine-arg model, and its error, before the lock;
                            without --engine-arg the server's default model, not HY4_VLLM_MODEL_ARGS
test_builder_time_limit     a builder past HY4_PREPARE_LAYER_TIMEOUT_S: its process group ended, an error, nothing
                            installed
test_a_stop_ends_the_builders
                            SIGTERM / SIGINT / SIGHUP to the process that runs ``ensure``: no builder left (nor a
                            process of its own), no layer directory, no staging directory, the lock free
test_a_stop_while_a_builder_starts
                            a SIGTERM the moment a builder exists, before it is recorded: that builder is ended too
test_install_checks_the_staged_layer_first
                            a staged layer that is not complete: an error, the installed layer untouched
test_install_moves_what_the_tool_wrote
                            every file of the staged directory moved, the manifest last; older JSON files of the format
                            that the new build did not write removed, the other format's kept
test_lock_wait_is_bounded   a lock held past HY4_PREPARE_LOCK_TIMEOUT_S: an error naming the variable and the file
test_lock_errors_name_the_path
                            no lock service, a read-only parent: an error that names the lock file
test_space_per_file_system  the roots on one file system are summed; the leftovers of an interrupted build are removed
                            before the free space is read
test_check_says_it_checked_nothing
                            --check on the simulated mesh says that nothing was checked
test_bad_values_are_errors  a variable that is not a number, an --engine-arg without "=": an error that names it
test_on_import              off unless HY4_PREPARE_ON_IMPORT=1 (nothing created), on with it, skipped in vLLM's
                            inspection process; a failure (any exception): one line "HY4_PREPARE error: ..." on
                            stderr, then raised
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from models.experimental.hy4_preview.fused.serve import prepare_on_start as P

SPEC_ARGS = {"layers": 78, "shared_layers": list(range(1, 46)), "draft_steps": 2}


class Done:
    """A builder process that has finished (or fails: rc)."""

    def __init__(self, rc=0, after=0.0):
        self.rc, self.end = rc, time.time() + after

    def poll(self):
        return self.rc if time.time() >= self.end else None


def write_layer(item, root=None, size=8, manifest=True, stamp=None):
    """Files of the real names, ``size`` bytes each, and the manifest the real tools write (stamp, bytes)."""
    d = item.directory(root)
    d.mkdir(parents=True, exist_ok=True)
    for name in item.files():
        (d / name).write_bytes(b"x" * size)
    if manifest:
        info = {"layer": item.layer, "bytes": size * len(item.files()), "stamp": stamp or item.stamp()}
        (d / item.marker).write_text(json.dumps(info))


class Builder:
    """Stand-in for ``_spawn``: stages the layer and installs it as build_one does."""

    def __init__(self, delay=0.0, fail=()):
        self.built, self.delay, self.fail = [], delay, set(fail)

    def __call__(self, item, env):
        assert env["TT_METAL_MOCK_CLUSTER_DESC_PATH"].endswith("blackhole_galaxy.yaml")
        self.built.append(item)
        if item.layer in self.fail:
            return Done(rc=1)
        staged = Path(item.root) / P.TMP / f"{item.kind}-layer{item.layer}-test"
        write_layer(item, staged)
        P.install(item, staged)
        return Done(after=self.delay)


@pytest.fixture
def env(tmp_path):
    home = tmp_path / "tt-metal"
    (home / P.MOCK_DESC).parent.mkdir(parents=True)
    (home / P.MOCK_DESC).write_text("")
    model = tmp_path / "checkpoint"
    model.mkdir()
    (model / "model.safetensors.index.json").write_text("{}")
    return {
        "TT_METAL_HOME": str(home),
        "HY4_HF_MODEL": str(model),
        "HY4_MOE_STREAMS": str(tmp_path / "weights" / "moe"),
        "HY4_SHARED_STREAMS": str(tmp_path / "weights" / "moe_shared"),
        "HY4_MTP_SHARED_STREAMS": str(tmp_path / "weights" / "moe_mtp_shared"),
    }


SMALL = {"layers": 4, "shared_layers": [1], "draft_steps": 2}  # (layer 0, the draft layer, MoE layers 1 .. 3)


def test_plan(env, capsys):
    items = P.plan(SPEC_ARGS, env)
    assert [i.kind for i in items[:2]] == ["dense", "mtp"] and items[1].layer == 78
    assert [i.layer for i in items if i.kind == "shared"] == list(range(1, 78))
    assert {i.root for i in items if i.kind == "shared"} == {env["HY4_SHARED_STREAMS"]}
    assert len(P.plan(SMALL, env)) == 5
    paired = P.plan({"layers": 78}, env)  # (no shared layers: DecodeModel's expert_order "present", format 1)
    assert [i.kind for i in paired] == ["dense"] + ["moe"] * 77 and [i.layer for i in paired[1:]] == list(range(1, 78))
    assert {(i.root, i.split, i.marker) for i in paired[1:]} == {(env["HY4_MOE_STREAMS"], "tp8g4", "manifest.json")}
    assert paired[1].files()[:2] == ["chip00.gate_up.tensorbin", "chip00.down.tensorbin"]
    assert paired[1].stamp() == __import__(
        "models.experimental.hy4_preview.fused.moe.prepare", fromlist=["container_stamp"]
    ).container_stamp("tp8g4")
    assert {i.split for i in P.plan({"layers": 6, "mlp_split": "tp32"}, env)[1:]} == {"tp32"}
    assert [i.kind for i in P.plan({**SPEC_ARGS, "draft_steps": None}, env)].count("mtp") == 0
    assert P.plan(SPEC_ARGS, {}) == []  # (no variable set: nothing looked at)
    assert P.ensure(SPEC_ARGS, env={"HY4_HF_MODEL": env["HY4_HF_MODEL"]}, build=Builder()) == []
    assert "HY4_PREPARE nothing checked: none of HY4_MOE_STREAMS, HY4_SHARED_STREAMS" in capsys.readouterr().out
    assert P.ensure(SPEC_ARGS, env={**env, "TT_METAL_MOCK_CLUSTER_DESC_PATH": "x"}, build=Builder()) == []
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    assert P.MTP_LAYER == MW.MTP_LAYER


def test_state(env):
    dense, shared = P.plan(SMALL, env)[0], P.plan(SMALL, env)[2]
    assert P.state(shared) == "missing"
    Path(shared.root).mkdir(parents=True)  # (as the launcher creates a directory of tt_cache_dir_envs)
    assert P.state(shared) == "missing"
    write_layer(shared, manifest=False)
    assert P.state(shared) == "incomplete: no manifest"
    write_layer(shared)
    assert P.state(shared) == "complete"
    (shared.directory() / "chip07.down.shared.tensorbin").unlink()
    assert P.state(shared).startswith("incomplete: no chip07.down")
    write_layer(shared)
    (shared.directory() / "chip31.gate_up.shared.tensorbin").write_bytes(b"x" * 3)  # (a file cut short)
    assert P.state(shared).startswith("incomplete: the gate_up files differ")
    write_layer(shared, size=4)
    info = json.loads((shared.directory() / shared.marker).read_text())
    (shared.directory() / shared.marker).write_text(json.dumps({**info, "bytes": info["bytes"] + 1}))
    assert P.state(shared).startswith("incomplete:") and "the manifest says" in P.state(shared)
    (shared.directory() / shared.marker).write_text(json.dumps({**info, "layer": 5}))  # (another layer's manifest)
    assert P.state(shared) == "stale: {'layer': (5, 1)}"
    write_layer(dense, stamp={**dense.stamp(), "shared_group": 1})
    assert P.state(dense).startswith("stale:")
    write_layer(dense)
    assert P.state(dense) == "complete"


def test_all_present_is_a_noop(env):
    for item in P.plan(SMALL, env):
        write_layer(item)
    builder = Builder()
    before = sorted(str(p) for p in Path(env["HY4_SHARED_STREAMS"]).parent.rglob("*"))
    assert P.ensure(SMALL, env=env, build=builder) == [] and builder.built == []
    assert sorted(str(p) for p in Path(env["HY4_SHARED_STREAMS"]).parent.rglob("*")) == before  # (no lock file)


def test_builds_what_is_missing(env):
    items = P.plan(SMALL, env)
    dense, mtp, one, two, three = items
    write_layer(dense)
    write_layer(mtp)
    write_layer(two, manifest=False)  # (half written: tensors, no manifest)
    stale = Path(one.root) / P.TMP / "shared-layer1-999" / "layer1" / "tp8g4"
    stale.mkdir(parents=True)  # (what an interrupted build left: never read as a layer)
    builder = Builder()
    built = P.ensure(SMALL, env={**env, P.WORKERS: "2"}, build=builder)
    assert sorted(i.layer for i in built) == [1, 2, 3] and sorted(i.layer for i in builder.built) == [1, 2, 3]
    assert all(P.state(i) == "complete" for i in items)
    assert not (Path(one.root) / P.TMP / "shared-layer1-999").exists()


def test_interrupted_install(env, monkeypatch):
    item = P.plan(SMALL, env)[2]
    write_layer(item)  # (a complete layer that is built again: a stale one with HY4_PREPARE_EXPERTS=rebuild)
    staged = Path(item.root) / P.TMP / "x"
    write_layer(item, staged, size=16)
    real, calls = os.replace, []

    def stop_after_ten(src, dst):
        calls.append(dst)
        if len(calls) > 10:
            raise KeyboardInterrupt("killed")
        real(src, dst)

    monkeypatch.setattr(P.os, "replace", stop_after_ten)
    try:
        P.install(item, staged)
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(P.os, "replace", real)
    assert P.state(item) == "incomplete: no manifest"
    assert P.ensure(SMALL, env=env, build=Builder()) and P.state(item) == "complete"


def test_lock(env):
    builders, out = [Builder(delay=1.0), Builder()], {}

    def start(n):
        out[n] = P.ensure(SMALL, env=env, build=builders[n])

    first = threading.Thread(target=start, args=(0,))
    first.start()
    while not builders[0].built:
        time.sleep(0.01)
    second = threading.Thread(target=start, args=(1,))
    second.start()
    first.join()
    second.join()
    assert len(out[0]) == 5 and out[1] == [] and builders[1].built == []
    assert all(P.state(i) == "complete" for i in P.plan(SMALL, env))


def test_off_switch(env, expect_error):
    write_layer(P.plan(SMALL, env)[0])
    builder = Builder()
    with expect_error(P.PrepareError, "HY4_PREPARE_EXPERTS=0") as error:
        P.ensure(SMALL, env={**env, P.SWITCH: "0"}, build=builder)
    text = str(error.value)
    assert f"HY4_SHARED_STREAMS={env['HY4_SHARED_STREAMS']}: layers 1 .. 3 (missing)" in text
    assert "--layers 1 2 3 --split tp8g4 --order shared --kinds gate_up down" in text
    assert f"HY4_MTP_SHARED_STREAMS={env['HY4_MTP_SHARED_STREAMS']}: layer 78" in text
    assert "prepare_mtp_shared.py" in text and "HY4_MOE_STREAMS" not in text  # (layer 0 is complete)
    assert builder.built == [] and not Path(env["HY4_SHARED_STREAMS"]).exists()


def test_failed_builder(env, expect_error):
    builder = Builder(fail={2})
    with expect_error(P.PrepareError, "layer 2 \\(HY4_SHARED_STREAMS, status 1\\)"):
        P.ensure(SMALL, env={**env, P.WORKERS: "1"}, build=builder)
    states = {i.layer: P.state(i) for i in P.plan(SMALL, env)}
    assert states[0] == states[78] == states[1] == "complete" and states[2] == "missing"


def test_checks_before_building(env, monkeypatch, expect_error):
    builder = Builder()
    with expect_error(P.PrepareError, "holds none"):
        P.ensure(SMALL, env={**env, "HY4_HF_MODEL": env["HY4_HF_MODEL"] + "-not-there"}, build=builder)
    monkeypatch.setattr(P.shutil, "disk_usage", lambda root: type("U", (), {"free": 10**9})())
    with expect_error(P.PrepareError, "not enough space .* GB needed, 1.0 GB free"):
        P.ensure(SMALL, env=env, build=builder)
    assert builder.built == []


def test_pre_table_fallback(monkeypatch):
    from models.experimental.hy4_preview.fused.layer_mlp import program

    assert Path(program.PRE_TABLE).is_file()
    monkeypatch.setenv("HY4_MLP2_PRE_TABLE", program.PRE_TABLE)
    monkeypatch.setenv("HY4_MLP2_PRE", "6")
    named = [program.pre_guesses(layer) for layer in range(78)]
    monkeypatch.delenv("HY4_MLP2_PRE_TABLE")
    assert [program.pre_guesses(layer) for layer in range(78)] == named and named[5] is not None
    monkeypatch.setenv("HY4_MLP2_PRE", "0")
    assert program.pre_guesses(5) is None


def snapshot(directory: Path) -> dict:
    """Every file of a directory: its bytes, its inode and its time of change."""
    return {p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in sorted(directory.iterdir())}


def test_stale_is_left_alone(env, expect_error):
    dense, mtp, one, two, three = P.plan(SMALL, env)
    write_layer(two, stamp={**two.stamp(), "format": 1})  # (another container)
    write_layer(three)
    info = json.loads((three.directory() / three.marker).read_text())
    del info["stamp"]  # (files from before the format had a stamp)
    (three.directory() / three.marker).write_text(json.dumps(info))
    stale = {item.layer: P.state(item) for item in (two, three)}
    assert stale[2] == "stale: {'format': (1, 2)}" and stale[3].startswith("stale: {'stamp': (None,")
    before = {item.layer: snapshot(item.directory()) for item in (two, three)}
    builder = Builder()
    with expect_error(P.PrepareError, "not built again in place unless HY4_PREPARE_EXPERTS=rebuild") as error:
        P.ensure(SMALL, env=env, build=builder)
    text = str(error.value)
    assert f"HY4_SHARED_STREAMS={two.root}: layer 2: {stale[2]}" in text
    assert f"HY4_SHARED_STREAMS={three.root}: layer 3: {stale[3]}" in text
    assert builder.built == [] and {item.layer: snapshot(item.directory()) for item in (two, three)} == before
    assert not (Path(two.root) / P.LOCK).exists() and not dense.directory().exists()  # (nothing else built either)
    with expect_error(P.PrepareError, "HY4_PREPARE_EXPERTS=0") as off:
        P.ensure(SMALL, env={**env, P.SWITCH: "0"}, build=builder)
    text = str(off.value)
    assert f"HY4_SHARED_STREAMS={two.root}: layer 2: {stale[2]}" in text and "HY4_PREPARE_EXPERTS=rebuild" in text
    assert f"HY4_SHARED_STREAMS={one.root}: layer 1 (missing); made by: " in text and "--layers 1 --split" in text
    assert builder.built == [] and {item.layer: snapshot(item.directory()) for item in (two, three)} == before
    built = P.ensure(SMALL, env={**env, P.SWITCH: "rebuild"}, build=Builder())
    assert sorted(item.layer for item in built) == [0, 1, 2, 3, 78]
    assert all(P.state(item) == "complete" for item in P.plan(SMALL, env))
    assert snapshot(two.directory()) != before[2]


def test_check_only(env, expect_error):
    write_layer(P.plan(SMALL, env)[0])
    builder = Builder()
    with expect_error(P.PrepareError, "this call only checks") as checked:
        P.ensure(SMALL, env=env, build=builder, check_only=True)
    with expect_error(P.PrepareError, "this call only checks"):
        P.ensure(SMALL, env={**env, P.SWITCH: "rebuild"}, build=builder, check_only=True)
    with expect_error(P.PrepareError, "HY4_PREPARE_EXPERTS=0") as off:
        P.ensure(SMALL, env={**env, P.SWITCH: "0"}, build=builder)
    why = "this call only checks (BoardEngine.open never builds)"
    assert str(checked.value).replace(why, "HY4_PREPARE_EXPERTS=0") == str(off.value)
    roots = f"HY4_MTP_SHARED_STREAMS={env['HY4_MTP_SHARED_STREAMS']} HY4_SHARED_STREAMS={env['HY4_SHARED_STREAMS']}"
    command = f"HY4_PREPARE_EXPERTS=1 {roots} python -m {P.MODULE} --model-args '{json.dumps(SMALL)}'"
    assert command in str(off.value) and "prepare_on_start must run WITHOUT it" in str(off.value)
    assert builder.built == [] and not Path(env["HY4_SHARED_STREAMS"]).exists()
    for item in P.plan(SMALL, env):
        write_layer(item)
    assert P.ensure(SMALL, env=env, build=builder, check_only=True) == [] and builder.built == []


def test_board_engine_open_only_checks(monkeypatch):
    from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine

    calls = []

    class Checked(Exception):
        pass

    def ensure(args, **kwargs):
        calls.append((args, kwargs))
        raise Checked

    monkeypatch.setattr(P, "ensure", ensure)
    with pytest.raises(Checked):  # allow-pytest.raises: a host assertion, no device
        BoardEngine.open(layers=4, shared_layers=[1])
    assert calls == [({"layers": 4, "shared_layers": [1]}, {"check_only": True})]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_standalone_server_checks_before_the_lock(env, tmp_path):
    """serve_engine_board.sh off the mock: the expert files of the model its --engine-arg arguments describe are
    checked BEFORE the Galaxy lock is taken; with the switch off and nothing on disk the start ends there (status 2)
    with the error, the lock file never opened and no server started. Without --engine-arg the model is the server's
    default, whatever HY4_VLLM_MODEL_ARGS of the environment says (the standalone server does not read it)."""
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
    (tmp_path / "logs").mkdir()
    lock = tmp_path / "galaxy.lock"
    base = {k: v for k, v in os.environ.items() if not k.startswith(("HY4_", "TT_METAL_MOCK", "PYTHON"))}
    script = Path(P.__file__).parent / "serve_engine_board.sh"

    def start(name, *more):
        # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
        # bearer:disable python_lang_os_command_injection
        run = subprocess.run(
            ["bash", str(script), name, str(free_port()), *more, "--set", "policy=guard"],
            env={
                **base,
                **env,
                "HY4_HOST_ROOT": str(host),
                "HY4_KBUILD": env["TT_METAL_HOME"],
                "HY4_LOGS": str(tmp_path / "logs"),
                "HY4_LOCK": str(lock),
                "HY4_QUIET_CMD": "true",
                "HY4_VLLM_MODEL_ARGS": json.dumps(SPEC_ARGS),  # (serve_vllm.sh's; not the standalone server's)
                P.SWITCH: "0",
            },
            capture_output=True,
            text=True,
            timeout=120,
        )
        log = (tmp_path / "logs" / f"{name}.log").read_text()
        assert run.returncode == 2 and "the expert files are not ready; not starting" in run.stdout, run.stdout + log
        assert "HY4_PREPARE error" in run.stdout and not lock.exists()  # (the error shown, no lock taken)
        assert "serve_engine_board.sh pid=" not in log  # (no server)
        return log

    log = start("prep", "--engine-arg", "layers=4", "--engine-arg", "shared_layers=[1]", "--engine-arg=draft_steps=2")
    assert f"HY4_SHARED_STREAMS={env['HY4_SHARED_STREAMS']}: layers 1 .. 3 (missing)" in log
    assert f"HY4_MTP_SHARED_STREAMS={env['HY4_MTP_SHARED_STREAMS']}: layer 78 (missing)" in log
    log = start("default")  # (the server's default model: layers 78, no shared layers, so layer 0 alone)
    assert f"HY4_MOE_STREAMS={env['HY4_MOE_STREAMS']}: layer 0 (missing)" in log
    assert "HY4_SHARED_STREAMS" not in log and "HY4_MTP_SHARED_STREAMS" not in log


STANDIN_BUILDER = """
import os, subprocess, sys, time
# a stand-in for one layer's builder: a process of its own beside it, both running until they are stopped
child = subprocess.Popen(["sleep", "120"])
layer = sys.argv[sys.argv.index("--layer") + 1]
with open(os.path.join(os.environ["STANDIN_PIDS"], layer + ".pids"), "w") as f:
    f.write(f"{os.getpid()} {child.pid}\\n")
time.sleep(120)
"""


@pytest.fixture
def standin(tmp_path, env):
    """The real _spawn with a stand-in builder module: (environment for ensure, directory of the builders' pids)."""
    code = tmp_path / "standin"
    code.mkdir()
    (code / "hy4_standin_builder.py").write_text(STANDIN_BUILDER)
    pids = tmp_path / "pids"
    pids.mkdir()
    return {**env, "PYTHONPATH": str(code), "STANDIN_PIDS": str(pids)}, pids


def gone(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return True
    return status == "Z"  # (ended; its parent has not collected it yet)


def pids_of(directory: Path) -> list:
    return [int(pid) for path in directory.glob("*.pids") for pid in path.read_text().split()]


def wait_for(what, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(0.05)
    return False


def lock_is_free(root) -> bool:
    with open(Path(root) / P.LOCK, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def nothing_installed(env) -> bool:
    items = P.plan(SMALL, env)
    return not any(item.directory().exists() for item in items) and not any(
        (Path(item.root) / P.TMP).exists() for item in items
    )


def test_builder_time_limit(standin, monkeypatch, expect_error):
    env, pids = standin
    monkeypatch.setattr(P, "MODULE", "hy4_standin_builder")
    t0 = time.time()
    with expect_error(P.PrepareError, "no end after 2 s \\(HY4_PREPARE_LAYER_TIMEOUT_S\\): ended"):
        P.ensure(SMALL, env={**env, P.LAYER_TIMEOUT: "2", P.WORKERS: "2"}, build=None)
    assert time.time() - t0 < 60
    assert len(pids_of(pids)) == 4 and all(gone(pid) for pid in pids_of(pids))  # (2 builders, a process each)
    assert nothing_installed(env) and all(lock_is_free(root) for root in {i.root for i in P.plan(SMALL, env)})


PARENT = """
import json, sys
from models.experimental.hy4_preview.fused.serve import prepare_on_start as P
P.MODULE = "hy4_standin_builder"
P.ensure(json.loads(sys.argv[1]), env=json.loads(sys.argv[2]))
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_stop_ends_the_builders(standin, sig):
    env, pids = standin
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    parent = subprocess.Popen(
        [sys.executable, "-c", PARENT, json.dumps(SMALL), json.dumps(env)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert wait_for(lambda: len(pids_of(pids)) == 6, 60), "three builders, each with a process of its own"
        parent.send_signal(sig)
        assert parent.wait(timeout=60) == 128 + sig
    finally:
        if parent.poll() is None:
            parent.kill()
    out = parent.stdout.read()
    assert f"{signal.Signals(sig).name}: ending the builders" in out, out
    assert all(gone(pid) for pid in pids_of(pids)), "no builder outlives the process that started it"
    assert nothing_installed(env) and all(lock_is_free(root) for root in {i.root for i in P.plan(SMALL, env)})


PARENT_AT_SPAWN = """
import json, os, signal, sys
from models.experimental.hy4_preview.fused.serve import prepare_on_start as P
P.MODULE = "hy4_standin_builder"
real = P._spawn


def spawn(item, env, locks=()):
    proc = real(item, env, locks=locks)
    with open(sys.argv[3], "a") as f:
        f.write(f"{proc.pid}\\n")
    os.kill(os.getpid(), signal.SIGTERM)  # (the stop arrives the moment the builder exists, before it is recorded)
    return proc


P._spawn = spawn
P.ensure(json.loads(sys.argv[1]), env=json.loads(sys.argv[2]))
"""


def test_a_stop_while_a_builder_starts(standin, tmp_path):
    """A SIGTERM that arrives while a builder is being started is held until the builder is recorded, then ends the
    build as any other: that builder is ended too, nothing is installed, the locks are free."""
    env, pids = standin
    spawned = tmp_path / "spawned"
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    parent = subprocess.Popen(
        [sys.executable, "-c", PARENT_AT_SPAWN, json.dumps(SMALL), json.dumps(env), str(spawned)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert parent.wait(timeout=60) == 128 + signal.SIGTERM
        started = [int(pid) for pid in spawned.read_text().split()]
        # (before the output is read: a builder left running would hold the pipe open)
        assert len(started) == 1 and all(gone(pid) for pid in started + pids_of(pids)), "the builder is gone too"
        out = parent.stdout.read()
        assert "SIGTERM: ending the builders" in out, out
        assert nothing_installed(env) and all(lock_is_free(root) for root in {i.root for i in P.plan(SMALL, env)})
    finally:
        if parent.poll() is None:
            parent.kill()
        for pid in [int(pid) for pid in spawned.read_text().split()] if spawned.exists() else []:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)  # (a failed test: the stand-in would otherwise run for two minutes)


def test_install_checks_the_staged_layer_first(env, expect_error):
    item = P.plan(SMALL, env)[2]
    write_layer(item)
    before = snapshot(item.directory())
    staged = Path(item.root) / P.TMP / "x"
    write_layer(item, staged, size=16)
    (item.directory(staged) / "chip05.down.shared.tensorbin").unlink()
    with expect_error(P.PrepareError, "is not complete \\(incomplete: no chip05.down.shared.tensorbin\\)"):
        P.install(item, staged)
    write_layer(item, staged, size=16)
    (item.directory(staged) / "chip05.down.shared.tensorbin").write_bytes(b"x" * 3)  # (a file cut short)
    with expect_error(P.PrepareError, "is not complete \\(incomplete: the down files differ in size\\)"):
        P.install(item, staged)
    assert snapshot(item.directory()) == before and P.state(item) == "complete"


def test_install_moves_what_the_tool_wrote(env, monkeypatch):
    item = P.plan(SMALL, env)[2]
    write_layer(item)
    d = item.directory()
    (d / "files.shared.json").write_text("old")  # (written again by the new build)
    (d / "checksums.shared.json").write_text("old")  # (of the format, NOT written by the new build: removed)
    (d / "files.json").write_text("format 1")  # (the other container's: kept)
    (d / "notes.txt").write_text("kept")
    staged = Path(item.root) / P.TMP / "x"
    write_layer(item, staged, size=16)
    (item.directory(staged) / "files.shared.json").write_text("new")
    moved, real = [], os.replace

    def replace(src, dst):
        moved.append(Path(dst).name)
        real(src, dst)

    monkeypatch.setattr(P.os, "replace", replace)
    P.install(item, staged)
    monkeypatch.setattr(P.os, "replace", real)
    assert len(moved) == 66 and moved[-1] == item.marker and "files.shared.json" in moved
    assert (d / "files.shared.json").read_text() == "new" and not (d / "checksums.shared.json").exists()
    assert (d / "files.json").read_text() == "format 1" and (d / "notes.txt").read_text() == "kept"
    assert P.state(item) == "complete" and list(item.directory(staged).iterdir()) == []


def test_lock_wait_is_bounded(env, expect_error):
    root = Path(env["HY4_SHARED_STREAMS"])
    root.mkdir(parents=True)
    builder = Builder()
    with open(root / P.LOCK, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # (another start's)
        with expect_error(P.PrepareError, "is still held by another start after 1 s \\(HY4_PREPARE_LOCK_TIMEOUT_S\\)"):
            P.ensure(SMALL, env={**env, P.LOCK_TIMEOUT: "1"}, build=builder)
    assert builder.built == [] and all(lock_is_free(r) for r in (env["HY4_MOE_STREAMS"], env["HY4_SHARED_STREAMS"]))


def test_lock_errors_name_the_path(env, monkeypatch, expect_error, tmp_path):
    def no_locks(fd, operation):
        raise OSError(errno.ENOLCK, "No locks available")

    with monkeypatch.context() as m:
        m.setattr(P.fcntl, "flock", no_locks)
        with expect_error(P.PrepareError, "cannot lock .*/weights/moe/\\.hy4-prepare\\.lock: .*No locks available"):
            P.ensure(SMALL, env=env, build=Builder())
    read_only = tmp_path / "read-only"
    read_only.mkdir()
    read_only.chmod(0o555)
    try:
        with expect_error(P.PrepareError, "cannot create the lock file .*/read-only/moe/\\.hy4-prepare\\.lock"):
            P.ensure(SMALL, env={**env, "HY4_MOE_STREAMS": str(read_only / "moe")}, build=Builder())
    finally:
        read_only.chmod(0o755)


def test_space_per_file_system(env, monkeypatch, expect_error):
    need = P.BYTES["dense"] + P.BYTES["mtp"] + 3 * P.BYTES["shared"]  # (all of SMALL; three roots, one file system)
    free = int(need * 0.95)
    assert 3 * P.BYTES["shared"] * 1.02 < free  # (each root alone would fit)
    leftover = Path(env["HY4_SHARED_STREAMS"]) / P.TMP / "shared-layer1-999"
    leftover.mkdir(parents=True)

    def usage(space):
        # (an interrupted build's leftovers hold the space until they are removed)
        return lambda root: types.SimpleNamespace(free=0 if leftover.exists() else space)

    builder = Builder()
    monkeypatch.setattr(P.shutil, "disk_usage", usage(free))
    with expect_error(P.PrepareError, "\\(one file system\\): 22.8 GB needed") as error:
        P.ensure(SMALL, env=env, build=builder)
    roots = sorted(env[k] for k in ("HY4_MOE_STREAMS", "HY4_SHARED_STREAMS", "HY4_MTP_SHARED_STREAMS"))
    assert f"under {', '.join(roots)} (one file system)" in str(error.value)
    assert builder.built == [] and not leftover.exists()
    leftover.mkdir(parents=True)
    monkeypatch.setattr(P.shutil, "disk_usage", usage(2 * need))
    assert len(P.ensure(SMALL, env=env, build=builder)) == 5


def test_check_says_it_checked_nothing(monkeypatch, capsys):
    monkeypatch.setenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", "blackhole_galaxy.yaml")
    assert P.main(["--check"]) == 0
    assert "HY4_PREPARE nothing checked: the simulated mesh" in capsys.readouterr().out


def test_bad_values_are_errors(env, monkeypatch, capsys, expect_error):
    for name, value in ((P.LOCK_TIMEOUT, "abc"), (P.LAYER_TIMEOUT, "1800s"), (P.WORKERS, "three")):
        with expect_error(P.PrepareError, f"{name}='{value}' is not a number"):
            P.ensure(SMALL, env={**env, name: value}, build=Builder())
    empty = {P.LOCK_TIMEOUT: "", P.LAYER_TIMEOUT: "", P.WORKERS: ""}  # (set to nothing: the defaults)
    assert len(P.ensure(SMALL, env={**env, **empty}, build=Builder())) == 5
    for name in ("TT_METAL_MOCK_CLUSTER_DESC_PATH", "HY4_VLLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert P.main(["--engine-arg", "layers"]) == 2
    assert "HY4_PREPARE error: --engine-arg takes KEY=VALUE, not ['layers']" in capsys.readouterr().err


def test_on_import(env, monkeypatch, capsys):
    for name in ("TT_METAL_MOCK_CLUSTER_DESC_PATH", "HY4_VLLM_MODEL", "HY4_VLLM_MODEL_ARGS", P.ON_IMPORT, P.SWITCH):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        if name != "TT_METAL_HOME":  # (the mock descriptor is found in the build the tests run with)
            monkeypatch.setenv(name, value)
    builder = Builder()
    monkeypatch.setattr(P, "_spawn", lambda item, cenv, locks=(): builder(item, cenv))
    dense = P.plan({}, os.environ)[0]
    P.on_import()  # (not set: nothing at all)
    assert builder.built == [] and not Path(dense.root).exists()
    monkeypatch.setenv(P.ON_IMPORT, "1")
    main = types.SimpleNamespace(__spec__=types.SimpleNamespace(name="vllm.model_executor.models.registry"))
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "__main__", main)  # (vLLM's inspection of the model class: a process of its own)
        P.on_import()
    assert builder.built == [] and not Path(dense.root).exists()
    monkeypatch.setenv(P.SWITCH, "0")
    with pytest.raises(P.PrepareError):  # allow-pytest.raises: a host assertion, no device
        P.on_import()
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("HY4_PREPARE error: prepared expert files are missing"), err
    assert f"HY4_MOE_STREAMS={dense.root}: layer 0 (missing)" in err[0]
    monkeypatch.setenv("HY4_VLLM_MODEL_ARGS", "{not json")
    with pytest.raises(ValueError):  # allow-pytest.raises: a host assertion, no device
        P.on_import()  # (any failure, not only PrepareError: vLLM's registry would swallow it as well)
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("HY4_PREPARE error: JSONDecodeError: "), err
    monkeypatch.setenv("HY4_VLLM_MODEL_ARGS", json.dumps({"layers": 2}))  # (layer 0 and MoE layer 1, paired)
    monkeypatch.delenv(P.SWITCH)
    P.on_import()
    one = P.plan({"layers": 2}, os.environ)[1]
    assert builder.built == [dense, one] and P.state(dense) == P.state(one) == "complete"


HY4_ID = {"family": "hy4", "name": "tencent/Hy4", "revision": "r-hy4", "fingerprint": "f-hy4"}
PREVIEW_ID = {"family": "preview", "name": "tencent/Hy4-preview", "revision": "r-pv", "fingerprint": "f-pv"}


def stand_in_checkpoint(monkeypatch, ident, mtp_layers):
    """checkpoint_info as for a checkpoint with a config.json: its identity and MTP layer count."""
    ck = types.SimpleNamespace(name=ident["name"], mtp_layers=mtp_layers, stamp=lambda: dict(ident))
    monkeypatch.setattr(P, "checkpoint_info", lambda env=None: ck)


def record(item, ident):
    """The model record the tools write beside the stamp (fused/moe/prepare.py model_record)."""
    path = item.directory() / item.marker
    path.write_text(json.dumps({**json.loads(path.read_text()), "model": {**ident, "written": "conversion"}}))


def test_no_draft_layer_without_an_mtp_layer(env, monkeypatch, capsys):
    """A checkpoint without an MTP layer (tencent/Hy4: CheckpointInfo.mtp_layers 0) has no draft layer's files:
    HY4_MTP_SHARED_STREAMS is not looked at even with draft_steps (the model's build refuses those); a checkpoint
    with one plans it as before; a directory without config.json (no checkpoint) as before."""
    assert P.checkpoint_info(env) is None and [i.kind for i in P.plan(SMALL, env)].count("mtp") == 1
    stand_in_checkpoint(monkeypatch, HY4_ID, 0)
    items = P.plan(SMALL, env)
    assert [i.kind for i in items] == ["dense", "shared", "shared", "shared"]
    assert "HY4_MTP_SHARED_STREAMS not looked at: tencent/Hy4 has no MTP layer" in capsys.readouterr().out
    stand_in_checkpoint(monkeypatch, PREVIEW_ID, 1)
    assert [i.kind for i in P.plan(SMALL, env)] == ["dense", "mtp", "shared", "shared", "shared"]


def test_the_model_record(env, monkeypatch, expect_error):
    """With a checkpoint the files' model record must name it (the loaders' model="backbone"): its own record is
    complete; another checkpoint's is "foreign" and never built over, not even with HY4_PREPARE_EXPERTS=rebuild or
    by BoardEngine.open's check; no record is stale. Equal stamps and sizes do not make another checkpoint's
    files complete."""
    stand_in_checkpoint(monkeypatch, HY4_ID, 0)
    items = P.plan(SMALL, env)
    for item in items:
        write_layer(item)
        record(item, HY4_ID)
    assert all(P.state(item, HY4_ID) == "complete" for item in items)
    builder = Builder()
    assert P.ensure(SMALL, env=env, build=builder) == [] and builder.built == []
    assert P.ensure(SMALL, env=env, build=builder, check_only=True) == []
    dense, one, two, three = items
    record(two, {**HY4_ID, "revision": None})  # (a record without a revision: name and fingerprint decide)
    assert P.state(two, HY4_ID) == "complete"
    record(two, PREVIEW_ID)  # (the preview's files, same stamp and sizes)
    assert P.state(two) == "complete" and P.state(two, HY4_ID).startswith("foreign: {'name': ('tencent/Hy4-preview'")
    before = snapshot(two.directory())
    for switch, check_only in (("1", False), ("rebuild", False), ("0", False), ("1", True)):
        with expect_error(P.PrepareError, "are never built over, not even with HY4_PREPARE_EXPERTS=rebuild") as error:
            P.ensure(SMALL, env={**env, P.SWITCH: switch}, build=builder, check_only=check_only)
        assert f"HY4_SHARED_STREAMS={two.root}: layer 2: foreign:" in str(error.value)
    assert builder.built == [] and snapshot(two.directory()) == before
    record(two, HY4_ID)
    info = json.loads((three.directory() / three.marker).read_text())
    del info["model"]
    (three.directory() / three.marker).write_text(json.dumps(info))
    assert P.state(three, HY4_ID) == "stale: no model record" and P.state(three) == "complete"
    with expect_error(P.PrepareError, "not built again in place unless HY4_PREPARE_EXPERTS=rebuild"):
        P.ensure(SMALL, env=env, build=builder)
    assert builder.built == []


def test_the_record_comes_first(env, monkeypatch, expect_error):
    """Another checkpoint's layer that ALSO has another container stamp or layer number is foreign, not stale: not
    built over with HY4_PREPARE_EXPERTS=rebuild either. install() never replaces an installed layer of another
    checkpoint. A record that differs in the revision alone has its own message (HY4_HF_REVISION). A layer without
    a record names the adoption command beside the rebuild."""
    stand_in_checkpoint(monkeypatch, HY4_ID, 0)
    dense, one, two, three = P.plan(SMALL, env)
    write_layer(two, stamp={**two.stamp(), "format": 1})  # (another container's stamp AND another checkpoint)
    record(two, PREVIEW_ID)
    assert P.state(two) == "stale: {'format': (1, 2)}" and P.state(two, HY4_ID).startswith("foreign: {'name'")
    write_layer(three)
    record(three, PREVIEW_ID)
    info = json.loads((three.directory() / three.marker).read_text())
    (three.directory() / three.marker).write_text(json.dumps({**info, "layer": 9}))  # (and another layer's number)
    assert P.state(three, HY4_ID).startswith("foreign: {'name'")
    before = {item.layer: snapshot(item.directory()) for item in (two, three)}
    builder = Builder()
    with expect_error(P.PrepareError, "never built over, not even with HY4_PREPARE_EXPERTS=rebuild") as error:
        P.ensure(SMALL, env={**env, P.SWITCH: "rebuild"}, build=builder)
    assert "layer 2: foreign:" in str(error.value) and "layer 3: foreign:" in str(error.value)
    assert builder.built == [] and {item.layer: snapshot(item.directory()) for item in (two, three)} == before
    # install(): the staged layer of this checkpoint does not replace the installed layer of another
    staged = Path(two.root) / P.TMP / "x"
    write_layer(two, staged, size=16)
    marker = two.directory(staged) / two.marker
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "model": dict(HY4_ID)}))
    with expect_error(P.PrepareError, "holds the files of another checkpoint than the staged layer's"):
        P.install(two, staged)
    assert snapshot(two.directory()) == before[2]
    # the revision alone
    for item in (two, three):
        write_layer(item)
        record(item, HY4_ID)
    record(two, {**HY4_ID, "revision": "r-other"})
    assert P.state(two, HY4_ID) == "foreign: another revision: {'revision': ('r-other', 'r-hy4')}"
    with expect_error(P.PrepareError, "another revision of .* set HY4_HF_REVISION to their revision") as error:
        P.ensure(SMALL, env={**env, P.SWITCH: "rebuild"}, build=builder)
    assert "never built over" not in str(error.value) and builder.built == []
    # no record: the adoption command
    record(two, HY4_ID)
    for item in (two, three):
        info = json.loads((item.directory() / item.marker).read_text())
        del info["model"]
        (item.directory() / item.marker).write_text(json.dumps(info))
    for switch in ("1", "0"):
        with expect_error(P.PrepareError, "rebuild") as error:
            P.ensure(SMALL, env={**env, P.SWITCH: switch}, build=builder)
        adopt = (
            "python -m models.experimental.hy4_preview.fused.model.convert --order shared --adopt-model --split tp8g4 "
            f"--layers 2-3 --out {two.root}"
        )
        assert adopt in str(error.value), str(error.value)
    assert builder.built == []
