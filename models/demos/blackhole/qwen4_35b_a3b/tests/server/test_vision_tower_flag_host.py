# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: the V3 flag (``QWEN4_VISION_TOWER=device`` / ``launch --vlm --vision-tower=device``) is OFF by default and touches nothing else.

* the default image entry builds the HOST tower exactly as before (the device module is never imported); ``device`` builds the device tower from the plugin's mesh and hands ``encode`` + ``vision.build`` to the adapter;
* the launch of every other entry is byte-identical; the device variant adds exactly two exports (the flag and the SDPA chunk lever that keeps the tower's windowed SDPA under the decode L1 floor, audit F1).
Run from the repo root (serving venv or python_env, mock cluster, ``--confcutdir=.../tests``)."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import launch, levers  # noqa: E402

VD_NAME = "models.demos.blackhole.qwen4_35b_a3b.vision_device"
VE_NAME = "models.demos.blackhole.qwen4_35b_a3b.vision_encoder"


class Img(ad.Qwen4MTPForCausalLM):
    VISION = True


def test_default_builds_the_host_tower_and_never_imports_the_device_one(monkeypatch):
    class Poison:  # importing / using the device module with the flag unset would be a regression
        def __getattr__(self, name):
            raise AssertionError(f"vision_device.{name} touched with QWEN4_VISION_TOWER unset")

    host = SimpleNamespace(encode=lambda pv, g: "host features")
    seen = []
    monkeypatch.setitem(sys.modules, VD_NAME, Poison())
    monkeypatch.setattr(
        __import__(VE_NAME, fromlist=["VisionEncoder"]).VisionEncoder,
        "load",
        classmethod(lambda cls, root, **kw: seen.append((root, kw)) or host),
    )
    monkeypatch.setenv("QWEN4_VISION_ROOT", "snap")
    monkeypatch.delenv("QWEN4_VISION_TOWER", raising=False)
    for mesh in (None, object()):  # the mesh is ignored by the host tower
        v = Img._make_vision(mesh)
        assert v.encode(None, None) == "host features"
    assert seen == [("snap", {"dtype": __import__("torch").bfloat16, "threads": 2})] * 2
    monkeypatch.setenv("QWEN4_VISION_TOWER", "host")
    assert Img._make_vision(None).encode(None, None) == "host features"


def test_a_text_entry_has_no_vision_whatever_the_flag(monkeypatch):
    monkeypatch.setenv("QWEN4_VISION_TOWER", "device")
    assert ad.Qwen4MTPForCausalLM._make_vision(object()) is None


def test_device_flag_builds_the_device_tower_from_the_plugin_mesh(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b import vision

    seen = []
    mesh = object()
    fake_enc = SimpleNamespace(encode=lambda pv, g: "device features")
    fake_mod = SimpleNamespace(
        DeviceVisionEncoder=SimpleNamespace(load=lambda m, root: seen.append((m, root)) or fake_enc)
    )
    monkeypatch.setitem(sys.modules, VD_NAME, fake_mod)
    monkeypatch.setenv("QWEN4_VISION_ROOT", "snap")
    monkeypatch.setenv("QWEN4_VISION_TOWER", "device")
    v = Img._make_vision(mesh)
    assert seen == [(mesh, "snap")] and v.encode(None, None) == "device features" and v.build is vision.build


DEVICE_EXPORTS = {"QWEN4_VISION_TOWER": "device", "QWEN4_VISION_SDPA_CHUNK": "128"}


def test_the_device_launch_differs_from_the_host_launch_by_two_exports_and_everything_else_is_unchanged():
    base, host, dev = (
        launch.serve_env(4),
        launch.serve_env(4, vlm=True),
        launch.serve_env(4, vlm=True, vision_tower="device"),
    )
    assert launch.serve_env(4, vlm=True, vision_tower="host") == host and "QWEN4_VISION_TOWER" not in host
    assert {k for k in dev if dev[k] != host.get(k)} == set(DEVICE_EXPORTS) and {
        k: dev[k] for k in DEVICE_EXPORTS
    } == DEVICE_EXPORTS
    assert "QWEN4_VISION_SDPA_CHUNK" not in host and launch.VISION_DEVICE_SDPA_CHUNK == "128"
    assert launch.serve_env(4, vision_tower="device") == base  # only the image entry has a tower
    assert levers.check_levers(4, dev) == []
    lines = launch.shell_lines(4, vlm=True, vision_tower="device")
    mine = {f"export {k}={v}" for k, v in DEVICE_EXPORTS.items()}
    assert mine <= set(lines) and lines[-1] == launch.shell_lines(4, vlm=True)[-1]
    assert [x for x in lines if x not in mine] == launch.shell_lines(4, vlm=True)
    assert launch.shell_lines(4) == launch.shell_lines(4, vision_tower="host")


def test_a_wrong_tower_name_is_refused(expect_error):
    with expect_error(ValueError, match="'host' .* or 'device'"):
        launch.serve_env(4, vlm=True, vision_tower="gpu")


def test_the_shipped_device_chunk_keeps_the_tower_sdpa_under_the_decode_l1_floor():
    """Audit F1: PINS the windowed-SDPA (hd 96) static-CB ends per q / k chunk that the audit measured on the mock P150 (it reproduces the silicon CB numbers to the byte) against the decode persistent L1 floor (mock 872,448; silicon 873,216 B/bank): the shipped
    value must be one of the two that fit.  The stock 256 / 256 (rows >= 2048) ends at 1,239,040 B and TT_THROWs at the prewarm of bucket 2048, i.e. at boot.  This is a table, NOT a measurement (it cannot notice a change of the tower's SDPA config): the
    regression check is `v3_cell.py --mock --chunk 128` (T0 / T3 true, exit 1 by construction) and `--chunk 256` (exit 8 with the clash message), see V3_DEVICE_TOWER.md.
    """
    floor = 872_448
    ends = {"64": 305_152, "128": 550_912, "256": 1_239_040}
    assert ends[launch.serve_env(4, vlm=True, vision_tower="device")["QWEN4_VISION_SDPA_CHUNK"]] < floor <= ends["256"]
    assert ends["64"] < ends["128"] < floor  # 64 is the documented fallback
