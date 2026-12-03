# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The line between the plugin (the serving loop) and this tree (the model), held on the host.

1. ONE copy of every rule: each module that moved is, under its old name here, the plugin's module itself (so the
   standalone server, the simulators and every script that imports ``fused.serve.<name>`` run the plugin's code).
2. This tree keeps no scheduling: the files left in fused/serve that are the model's side import nothing of the
   loop but the interface's own types.
3. The store's numbers are stated on both sides: the plugin's (its books are kept in them) are the device's
   (kv_store/frames.py, the kernels' address arithmetic).
4. BoardEngine has every step the interface names.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from models.experimental.hy4_preview.fused.serve import _plugin

SERVE = Path(__file__).resolve().parents[1]
MOVED = ["policy", "config", "engine", "scheduler", "prompt", "server", "pass_shape", "sim_policy", "sim_blocks",
         "summarize", "analyze_run", "bench_host", "vllm_renderer"]  # fmt: skip


@pytest.mark.parametrize("name", MOVED)
def test_the_old_name_is_the_plugins_module(name):
    if (
        name in ("sim_policy", "sim_blocks", "summarize")
        and not Path("generated/hy4_preview/agentx_model/sim.py").is_file()
    ):
        pytest.skip("the simulators' base model is not on this host")
    # (SAST: the name comes from a fixed list in this file; no outside input reaches it)
    # bearer:disable python_lang_code_injection
    old = importlib.import_module(f"models.experimental.hy4_preview.fused.serve.{name}")
    # bearer:disable python_lang_code_injection
    new = importlib.import_module(f"vllm_tt_plugin.hy4.{name}")
    assert old is new and Path(new.__file__).is_relative_to(_plugin.SRC)
    shim = (SERVE / f"{name}.py").read_text()
    assert len(shim.splitlines()) < 12 and "_plugin.moved(__name__" in shim, "a shim holds no code of its own"


def test_the_store_is_the_plugins_with_the_devices_tables():
    from models.experimental.hy4_preview.fused.kv_store import frames as fr
    from models.experimental.hy4_preview.fused.kv_store import manager
    from vllm_tt_plugin.hy4 import scheduler, store

    assert issubclass(manager.KvStore, store.KvStore) and manager.PrefixIndex is store.PrefixIndex
    assert manager.FramePool is store.FramePool and manager.Conversation is store.Conversation
    assert (store.PERIOD, store.FRAME_TOKENS, store.TABLE_FRAMES, store.UNMAPPED) == (
        fr.PERIOD,
        fr.FRAME_TOKENS,
        fr.TABLE_FRAMES,
        fr.UNMAPPED,
    )
    assert (
        store.FRAME_BANK_BYTES == fr.Geometry.pool(fr.LATENT).frame_base(1) >= fr.Geometry.pool(fr.INDEX).frame_base(1)
    )
    # the pool's bound as it was computed here before the move (the offset of the last frame fits a table entry)
    lo, hi = 1, 1 << 20
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if all(fr.Geometry.pool(kind).frame_base(mid - 1) < fr.UNMAPPED for kind in fr.KINDS):
            lo = mid
        else:
            hi = mid
    assert scheduler.max_pool_frames() == lo == 2445
    # the loop's store hands an engine the frame lists; the device's byte tables are this tree's addition
    plain, here = store.KvStore(4, rows=2), manager.KvStore(4, rows=2)
    for s in (plain, here):
        s.begin("a", 9000)
        s.bind(0, "a")
    assert plain.tables() == {"frames": [[0, 1], []]} and here.tables()["frames"] == [[0, 1], []]
    assert list(here.tables()["latent"][:3]) == [0, fr.Geometry.pool(fr.LATENT).frame_base(1), fr.UNMAPPED]
    assert here.pool_bytes_per_chip() == 4 * sum(k.frame_bytes_per_chip for k in fr.KINDS)


def imports_of(path: Path) -> set:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            out |= {f"{node.module}.{a.name}" for a in node.names} | {node.module}
        elif isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
    return out


def test_the_models_side_imports_only_the_interface():
    """board_engine.py, the vLLM engine class, the pass clock and the spin wait: of the plugin they import the
    interface's result type and the measured pass cost (ServeConfig), nothing that schedules."""
    loop = {"scheduler", "policy", "prompt", "server", "sim_policy", "sim_blocks", "vllm_renderer"}
    for name in ("board_engine", "generator_vllm_board", "pass_clock", "spin_wait"):
        got = imports_of(SERVE / f"{name}.py")
        bad = {
            i for i in got for m in loop if i.endswith(f"fused.serve.{m}") or i.endswith(f"hy4.{m}") or f"hy4.{m}." in i
        }
        assert not bad, (name, bad)
    assert not (SERVE / "generator_vllm_sched.py").exists(), "the class that held the Scheduler here is gone"


def top_level_imports(path: Path) -> set:
    out = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ImportFrom) and node.module:
            out |= {f"{node.module}.{a.name}" for a in node.names} | {node.module}
        elif isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
    return out


def test_the_model_builds_without_the_plugin():
    """What the model itself imports (fused/model, fused/mtp, and the kv_store modules it reaches: engine.py for
    StackPrefill, device.py, copy.py, frames.py) names none of the modules that moved, at module level or inside a
    function: tt-metal's model is built with no plugin on the path. (board_engine.py is the one place the two meet.)"""
    fused = SERVE.parent
    moved = [f"fused.serve.{m}" for m in MOVED] + ["fused.kv_store.manager", "fused.serve._plugin", "vllm_tt_plugin"]
    files = [p for d in ("model", "mtp") for p in (fused / d).glob("*.py")]
    files += [fused / "kv_store" / n for n in ("engine.py", "device.py", "copy.py", "frames.py", "patch.py")]
    for path in files:
        names = top_level_imports(path) if path.name == "engine.py" else imports_of(path)
        bad = sorted(i for i in names if any(m in i for m in moved))
        assert not bad, (str(path.relative_to(fused)), bad)


def test_the_board_engine_has_the_interfaces_steps():
    from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
    from vllm_tt_plugin.config import TT_DEVICE_STEP_ENGINE_METHODS
    from vllm_tt_plugin.hy4 import engine as iface

    protocol = [n for n, v in vars(iface.Engine).items() if callable(v) and not n.startswith("_")]
    assert set(TT_DEVICE_STEP_ENGINE_METHODS) - {"close"} == set(protocol), (protocol, TT_DEVICE_STEP_ENGINE_METHODS)
    for step in list(TT_DEVICE_STEP_ENGINE_METHODS) + list(iface.OPTIONAL_STEPS):
        assert hasattr(BoardEngine, step), step


def test_the_engine_names_the_plugins_commit():
    """The line BoardEngine writes at its build: where the serving loop in this process was imported from and, for a
    git checkout, its commit (so a server's log names the plugin's commit as it names this tree's)."""
    import subprocess

    import vllm_tt_plugin
    from models.experimental.hy4_preview.fused.serve.board_engine import serving_loop_revision

    line = serving_loop_revision()
    src = Path(vllm_tt_plugin.__file__).resolve().parents[1]
    assert line.startswith(f"vllm_tt_plugin from {src}")
    # (SAST: the command is git with fixed arguments in the plugin's own directory; no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    git = subprocess.run(["git", "-C", str(src), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
    if git.returncode == 0:
        assert f"at commit {git.stdout.strip()}" in line
    else:
        assert "not a git checkout" in line
