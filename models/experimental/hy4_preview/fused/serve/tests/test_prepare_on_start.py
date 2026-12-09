# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The expert files built at the start (serve/prepare_on_start.py), on the host: no device, no checkpoint, no build.
A stand-in builder writes small files of the real names with the real container stamps.

test_plan                   the items of the serving form's arguments (layer 0, the draft layer, MoE layers 1 .. 77),
                            fewer for fewer layers, none without shared layers but layer 0, none on the simulated mesh
test_state                  missing (no directory, an empty one as the launcher creates it), incomplete (tensors
                            without a manifest, a file missing, sizes that do not add up), stale (another
                            container's stamp), complete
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
"""

from __future__ import annotations

import json
import os
import threading
import time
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


def test_plan(env):
    items = P.plan(SPEC_ARGS, env)
    assert [i.kind for i in items[:2]] == ["dense", "mtp"] and items[1].layer == 78
    assert [i.layer for i in items if i.kind == "shared"] == list(range(1, 78))
    assert {i.root for i in items if i.kind == "shared"} == {env["HY4_SHARED_STREAMS"]}
    assert len(P.plan(SMALL, env)) == 5
    assert [i.kind for i in P.plan({"layers": 78}, env)] == ["dense"]  # (no shared layers: format 1, not built here)
    assert [i.kind for i in P.plan({**SPEC_ARGS, "draft_steps": None}, env)].count("mtp") == 0
    assert P.plan(SPEC_ARGS, {}) == []  # (no variable set: nothing looked at)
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
    write_layer(item)  # (a complete layer that is built again, e.g. after a stamp change)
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
